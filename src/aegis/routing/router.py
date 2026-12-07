"""The router: resolve a model name to a model group, then execute the request against its deployments with
retries, cross-group fallbacks, request hedging and a whole-request deadline.

Retry policy
* a *client* error (bad request) is returned immediately - retrying cannot help;
* any other failure moves on to the next deployment in the strategy's order without delay; repeated attempts
  on the same deployment back off with decorrelated jitter (capped, never past the deadline);
* 429s put the deployment in a ``Retry-After`` cooldown; deployment-level failures feed its circuit breaker;
* when a group is exhausted, its ``fallbacks`` groups are tried in order (e.g. ``opus -> sonnet``).

Streaming requests are only retried before the first chunk reaches the client: an attempt is "committed"
once its first chunk arrives (bounded by ``ttft_timeout_s``). Hedging (``hedge_after_ms``) starts a second
deployment if the first has not produced its first chunk/response in time and keeps whichever answers
first, cancelling the other - trading a little extra load for much better tail latency (Dean & Barroso,
"The Tail at Scale").
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from aegis.config import DeploymentConfig, GatewayConfig, ModelGroupConfig
from aegis.core.types import ChatResult, EmbeddingResult, StreamState
from aegis.errors import (
    GatewayError,
    NoHealthyDeploymentError,
    ProviderError,
    RateLimitError,
    UpstreamError,
    UpstreamTimeoutError,
)
from aegis.providers.base import Provider
from aegis.routing.health import HealthRegistry
from aegis.routing.pricing import PriceBook
from aegis.routing.strategies import order_deployments


@dataclass
class Attempt:
    deployment: str
    provider: str
    outcome: str  # ok | error kind | cancelled
    latency_ms: float
    error: str | None = None


@dataclass
class RouteResult:
    result: Any  # ChatResult | EmbeddingResult
    group: str
    deployment: DeploymentConfig
    attempts: list[Attempt]
    fallback_used: bool = False
    hedged: bool = False


@dataclass
class RoutedStream:
    """A committed upstream stream: the first chunk is already received, the rest is pending."""

    first: dict[str, Any]
    rest: AsyncIterator[dict[str, Any]]
    state: StreamState
    deployment: DeploymentConfig
    provider: Provider
    group: str
    attempts: list[Attempt]
    started: float
    health: Any
    fallback_used: bool = False
    hedged: bool = False
    _closed: bool = field(default=False, repr=False)

    async def finish(self, error: ProviderError | None = None) -> None:
        """Release the deployment slot and report the outcome of the stream (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self.health.in_flight -= 1
        if error is not None:
            self.health.record_failure(error, time.monotonic())
        with contextlib.suppress(Exception):
            await self.rest.aclose()  # type: ignore[attr-defined]


class Router:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider],
        health: HealthRegistry,
        prices: PriceBook,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.providers = providers
        self.health = health
        self.prices = prices
        self.rng = rng or random.Random()
        self.groups: dict[str, ModelGroupConfig] = {}
        for group in config.models:
            for name in (group.name, *group.aliases):
                self.groups[name] = group

    # ------------------------------------------------------------------------------------------ lookup
    def resolve(self, model: str) -> ModelGroupConfig | None:
        return self.groups.get(model)

    def chain(self, group: ModelGroupConfig) -> list[ModelGroupConfig]:
        """The group followed by its fallbacks (transitively, breadth-first, without cycles)."""
        out: list[ModelGroupConfig] = []
        seen: set[str] = set()
        queue = [group]
        while queue:
            g = queue.pop(0)
            if g.name in seen:
                continue
            seen.add(g.name)
            out.append(g)
            queue.extend(self.groups[f] for f in g.fallbacks if f in self.groups)
        return out

    def plan(
        self, group: ModelGroupConfig, prompt_tokens: int = 0, output_tokens: int = 0
    ) -> list[DeploymentConfig]:
        def cost(dep: DeploymentConfig) -> float:
            return self.prices.estimate(dep, prompt_tokens, output_tokens)

        return order_deployments(group.strategy, group.deployments, self.health, rng=self.rng, cost=cost)

    # ------------------------------------------------------------------------------------------ public API
    async def chat(
        self, body: dict[str, Any], group: ModelGroupConfig, *, deadline: float, est: tuple[int, int] = (0, 0)
    ) -> RouteResult:
        result: RouteResult = await self._execute(body, group, "chat", deadline, est)
        return result

    async def chat_stream(
        self, body: dict[str, Any], group: ModelGroupConfig, *, deadline: float, est: tuple[int, int] = (0, 0)
    ) -> RoutedStream:
        stream: RoutedStream = await self._execute(body, group, "stream", deadline, est)
        return stream

    async def embeddings(
        self, body: dict[str, Any], group: ModelGroupConfig, *, deadline: float
    ) -> RouteResult:
        result: RouteResult = await self._execute(body, group, "embed", deadline, (0, 0))
        return result

    # ------------------------------------------------------------------------------------------ execution
    async def _execute(
        self, body: dict[str, Any], group: ModelGroupConfig, kind: str, deadline: float, est: tuple[int, int]
    ) -> Any:
        attempts: list[Attempt] = []
        errors: list[ProviderError] = []
        for depth, current in enumerate(self.chain(group)):
            plan = self.plan(current, *est)
            budget = current.retries + 1
            tried: Counter[str] = Counter()
            i = 0
            while i < budget:
                if time.monotonic() >= deadline:
                    raise UpstreamTimeoutError(
                        f"no response within {group.timeout_s:.0f}s ({len(attempts)} attempts)"
                    )
                dep = plan[i % len(plan)]
                if tried[dep.key]:
                    await self._backoff(tried[dep.key], deadline)
                hedge = self._hedge_partner(current, plan, dep, i, budget)
                made_before = len(attempts)
                try:
                    if hedge is not None:
                        outcome, hedged = await self._hedged(
                            dep, hedge, current, body, kind, deadline, attempts
                        )
                    else:
                        outcome, hedged = (
                            await self._attempt(dep, current, body, kind, deadline, attempts),
                            False,
                        )
                except ProviderError as err:
                    errors.append(err)
                    if err.is_client_error:
                        raise err.to_gateway_error() from err
                    made = attempts[made_before:] or [Attempt(dep.key, dep.provider, err.kind, 0.0)]
                    for attempt in made:  # a fired hedge consumed two attempts
                        tried[attempt.deployment] += 1
                    i += len(made)
                    continue
                if isinstance(outcome, RoutedStream):
                    outcome.group, outcome.fallback_used, outcome.hedged = current.name, depth > 0, hedged
                    return outcome
                return RouteResult(
                    outcome, current.name, self._deployment_of(outcome, current), attempts, depth > 0, hedged
                )
        raise self._final_error(errors, attempts)

    @staticmethod
    def _deployment_of(result: ChatResult | EmbeddingResult, group: ModelGroupConfig) -> DeploymentConfig:
        return next((d for d in group.deployments if d.key == result.deployment), group.deployments[0])

    def _hedge_partner(
        self,
        group: ModelGroupConfig,
        plan: list[DeploymentConfig],
        dep: DeploymentConfig,
        i: int,
        budget: int,
    ) -> DeploymentConfig | None:
        if not group.hedge_after_ms or i + 1 >= budget or len(plan) < 2:
            return None
        partner = plan[(i + 1) % len(plan)]
        return partner if partner.key != dep.key else None

    async def _backoff(self, previous_tries: int, deadline: float) -> None:
        base, cap = 0.1, 2.0
        delay = min(cap, self.rng.uniform(base, base * 3**previous_tries))  # decorrelated jitter
        await asyncio.sleep(max(min(delay, deadline - time.monotonic() - 0.05), 0))

    async def _attempt(
        self,
        dep: DeploymentConfig,
        group: ModelGroupConfig,
        body: dict[str, Any],
        kind: str,
        deadline: float,
        attempts: list[Attempt],
    ) -> ChatResult | EmbeddingResult | RoutedStream:
        provider = self.providers[dep.provider]
        health = self.health.get(dep.key)
        start = time.monotonic()
        if not health.breaker.begin(start):
            attempts.append(Attempt(dep.key, dep.provider, "circuit_open", 0.0))
            raise ProviderError("circuit open", kind="unavailable", retryable=True, deployment=dep.key)
        remaining = max(deadline - start, 0.001)
        health.in_flight += 1
        committed = False
        try:
            if kind == "stream":
                state = StreamState()
                agen = provider.chat_stream(body, dep, state, timeout=remaining)
                first_deadline = min(remaining, group.ttft_timeout_s or remaining)
                try:
                    async with asyncio.timeout(first_deadline):
                        first = await anext(agen)
                except StopAsyncIteration as exc:
                    raise ProviderError(
                        "upstream closed the stream without data", kind="stream", retryable=True
                    ) from exc
                except BaseException:
                    with contextlib.suppress(Exception):
                        await agen.aclose()  # type: ignore[attr-defined]
                    raise
                latency = (time.monotonic() - start) * 1000
                health.record_success(latency, time.monotonic())
                attempts.append(Attempt(dep.key, dep.provider, "ok", latency))
                committed = True  # the stream now owns the in-flight slot (released by RoutedStream.finish)
                return RoutedStream(first, agen, state, dep, provider, group.name, attempts, start, health)
            async with asyncio.timeout(remaining):
                if kind == "embed":
                    result: ChatResult | EmbeddingResult = await provider.embeddings(
                        body, dep, timeout=remaining
                    )
                else:
                    result = await provider.chat(body, dep, timeout=remaining)
            latency = (time.monotonic() - start) * 1000
            health.record_success(latency, time.monotonic())
            attempts.append(Attempt(dep.key, dep.provider, "ok", latency))
            return result
        except TimeoutError as exc:
            err = ProviderError("deadline exceeded", kind="timeout", retryable=True, deployment=dep.key)
            self._fail(health, err, dep, start, attempts)
            raise err from exc
        except ProviderError as err:
            err.deployment = dep.key
            self._fail(health, err, dep, start, attempts)
            raise
        except asyncio.CancelledError:
            health.breaker.release_probe()
            attempts.append(Attempt(dep.key, dep.provider, "cancelled", (time.monotonic() - start) * 1000))
            raise
        finally:
            if not committed:
                health.in_flight -= 1

    @staticmethod
    def _fail(
        health: Any, err: ProviderError, dep: DeploymentConfig, start: float, attempts: list[Attempt]
    ) -> None:
        health.record_failure(err, time.monotonic())
        attempts.append(
            Attempt(dep.key, dep.provider, err.kind, (time.monotonic() - start) * 1000, err.message[:200])
        )

    async def _hedged(
        self,
        primary: DeploymentConfig,
        secondary: DeploymentConfig,
        group: ModelGroupConfig,
        body: dict[str, Any],
        kind: str,
        deadline: float,
        attempts: list[Attempt],
    ) -> tuple[Any, bool]:
        """Returns (outcome, hedge_fired)."""
        first = asyncio.create_task(self._attempt(primary, group, body, kind, deadline, attempts))
        done, _ = await asyncio.wait({first}, timeout=(group.hedge_after_ms or 0) / 1000)
        if first in done:
            return first.result(), False  # raises the primary's error, if any
        second = asyncio.create_task(self._attempt(secondary, group, body, kind, deadline, attempts))
        pending: set[asyncio.Task[Any]] = {first, second}
        last_error: BaseException | None = None
        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task.exception() is None:
                        await self._cancel_losers(pending)
                        return task.result(), True
                    last_error = task.exception()
        finally:
            await self._cancel_losers(pending)
        assert last_error is not None
        raise last_error

    @staticmethod
    async def _cancel_losers(tasks: set[asyncio.Task[Any]]) -> None:
        for task in tasks:
            task.cancel()
        for outcome in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(outcome, RoutedStream):  # finished in the same instant as the winner
                await outcome.finish()

    def _final_error(self, errors: list[ProviderError], attempts: list[Attempt]) -> GatewayError:
        if not errors:
            return NoHealthyDeploymentError("no deployment could take the request")
        if all(e.kind == "rate_limit" for e in errors):
            waits = [e.retry_after for e in errors if e.retry_after]
            headers = {"retry-after": str(max(1, int(min(waits))))} if waits else {}
            return RateLimitError(
                "all deployments are rate limited upstream", code="upstream_rate_limited", headers=headers
            )
        if all(e.kind in ("unavailable", "rate_limit") for e in errors):
            return NoHealthyDeploymentError(f"no healthy deployment ({len(attempts)} attempts)")
        last = errors[-1]
        if last.kind == "timeout":
            return UpstreamTimeoutError(f"upstream timed out after {len(attempts)} attempts: {last.message}")
        return UpstreamError(f"all {len(attempts)} attempts failed; last error ({last.kind}): {last.message}")
