"""The request pipeline.

    resolve model -> authorise -> input guardrails -> admission (rate limits + budget reservation)
      -> cache (exact, then semantic) -> route (retries / hedging / fallbacks, LLM judge in parallel)
      -> output guardrails -> settle limits -> usage ledger + metrics + cache store

Everything derived from the YAML config lives in a :class:`Runtime` that is swapped atomically on reload;
in-flight requests keep the runtime they started with.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import anyio
import orjson

from aegis.cache.response_cache import CacheHit, ExactCache, SemanticCache
from aegis.config import GatewayConfig, ModelGroupConfig
from aegis.core.sse import DONE, encode_event
from aegis.core.tokens import estimate_prompt_tokens, estimate_text_tokens, requested_output_tokens
from aegis.core.types import Usage
from aegis.errors import (
    GatewayError,
    GuardrailError,
    InvalidRequestError,
    ModelNotFoundError,
    PermissionDeniedError,
    ProviderError,
)
from aegis.guardrails.engine import GuardrailEngine, GuardReport
from aegis.guardrails.injection import JUDGE_SYSTEM_PROMPT
from aegis.limits.service import Admission, LimitsService
from aegis.observability import metrics
from aegis.observability.tracing import genai_attributes, tracer
from aegis.providers.base import Provider
from aegis.routing.router import RoutedStream, Router, RouteResult
from aegis.storage.keys import Principal
from aegis.storage.usage import UsageEvent, UsageWriter

log = logging.getLogger("aegis.gateway")


@dataclass
class Runtime:
    config: GatewayConfig
    router: Router
    guardrails: GuardrailEngine
    providers: dict[str, Provider]
    exact_cache: ExactCache | None = None
    semantic_cache: SemanticCache | None = None


@dataclass
class JSONOutcome:
    body: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)
    status: int = 200


@dataclass
class StreamOutcome:
    stream: AsyncIterator[bytes]
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class _Ctx:
    request_id: str
    principal: Principal
    group: ModelGroupConfig
    endpoint: str
    started: float
    stream: bool = False
    admission: Admission | None = None
    report: GuardReport | None = None
    headers: dict[str, str] = field(default_factory=dict)


def _strip_internal(body: dict[str, Any]) -> list[str]:
    internal = body.pop("_aegis", None) or {}
    return list(internal.get("dropped_params") or [])


class Gateway:
    def __init__(self, runtime: Runtime, limits: LimitsService, usage: UsageWriter | None) -> None:
        self.runtime = runtime
        self.limits = limits
        self.usage = usage

    # ------------------------------------------------------------------------------------------ helpers
    def _resolve(self, rt: Runtime, principal: Principal, model: Any, mode: str) -> ModelGroupConfig:
        if not isinstance(model, str) or not model:
            raise InvalidRequestError("`model` is required", param="model")
        group = rt.router.resolve(model)
        if group is None:
            raise ModelNotFoundError(
                f"the model `{model}` does not exist or is not served by this gateway", param="model"
            )
        if group.mode != mode:
            raise InvalidRequestError(f"`{model}` is a {group.mode} model", param="model")
        if not principal.may_use(group.name, model):
            raise PermissionDeniedError(f"this API key may not use `{model}`")
        return group

    def _record(self, ctx: _Ctx, status: int, **kw: Any) -> None:
        latency = (time.perf_counter() - ctx.started) * 1000
        metrics.REQUESTS.labels(ctx.endpoint, ctx.group.name, str(status), kw.get("cache", "miss")).inc()
        metrics.REQUEST_LATENCY.labels(ctx.endpoint, ctx.group.name).observe(latency / 1000)
        if self.usage is not None:
            self.usage.submit(
                UsageEvent(
                    request_id=ctx.request_id,
                    tenant_id=ctx.principal.tenant_id,
                    key_id=ctx.principal.key_id,
                    endpoint=ctx.endpoint,
                    model=ctx.group.name,
                    status=status,
                    stream=ctx.stream,
                    latency_ms=latency,
                    **kw,
                )
            )

    def _account(
        self, rt: Runtime, ctx: _Ctx, routed: RouteResult | RoutedStream, usage: Usage, served_model: str
    ) -> float:
        price = rt.router.prices.lookup(routed.deployment, served_model)
        if price is None:
            metrics.UNPRICED.labels(routed.deployment.key).inc()
        cost = rt.router.prices.cost(price, usage)
        model = routed.group
        metrics.COST.labels(model).inc(cost)
        for kind, value in (
            ("input", usage.input_tokens),
            ("output", usage.output_tokens),
            ("cache_read", usage.cache_read_tokens),
            ("cache_write", usage.cache_write_tokens + usage.cache_write_1h_tokens),
        ):
            if value:
                metrics.TOKENS.labels(model, kind).inc(value)
        for attempt in routed.attempts:
            metrics.UPSTREAM.labels(attempt.provider, attempt.deployment, attempt.outcome).inc()
            if attempt.outcome == "ok":
                metrics.UPSTREAM_LATENCY.labels(attempt.deployment).observe(attempt.latency_ms / 1000)
        if routed.fallback_used:
            metrics.FALLBACKS.labels(ctx.group.name, routed.group).inc()
        return cost

    @staticmethod
    def _route_headers(routed: RouteResult | RoutedStream, dropped: list[str]) -> dict[str, str]:
        headers = {
            "x-aegis-model-group": routed.group,
            "x-aegis-deployment": routed.deployment.key,
            "x-aegis-provider": routed.deployment.provider,
            "x-aegis-attempts": str(len(routed.attempts)),
        }
        if routed.fallback_used:
            headers["x-aegis-fallback"] = "true"
        if routed.hedged:
            headers["x-aegis-hedged"] = "true"
        if dropped:
            headers["x-aegis-dropped-params"] = ",".join(dropped)
        return headers

    @staticmethod
    def _guard_headers(report: GuardReport) -> dict[str, str]:
        headers: dict[str, str] = {}
        if report.flagged:
            headers["x-aegis-guardrail"] = "flagged:" + ",".join(report.injection.reasons)[:200]
        if report.pii_counts:
            headers["x-aegis-pii"] = ",".join(f"{k}={v}" for k, v in sorted(report.pii_counts.items()))
        return headers

    async def _admit(self, rt: Runtime, ctx: _Ctx, body: dict[str, Any], prompt_tokens: int) -> Admission:
        out_tokens = (
            requested_output_tokens(body, rt.config.limits.default_max_output_tokens)
            if ctx.endpoint == "chat"
            else 0
        )
        estimate = max(
            (rt.router.prices.estimate(d, prompt_tokens, out_tokens) for d in ctx.group.deployments),
            default=0.0,
        )
        admission = await self.limits.admit(ctx.principal, prompt_tokens + out_tokens, estimate)
        ctx.admission = admission
        ctx.headers.update(admission.headers())
        return admission

    async def _settle(self, ctx: _Ctx, tokens: int, cost: float) -> None:
        if ctx.admission is not None:
            try:
                await self.limits.settle(ctx.admission, tokens=tokens, cost_usd=cost)
            except Exception:  # never fail a request because the limiter is unreachable after the fact
                log.exception("failed to settle limits")

    # ------------------------------------------------------------------------------------------ chat
    async def chat(
        self, principal: Principal, body: dict[str, Any], headers: dict[str, str], request_id: str
    ) -> JSONOutcome | StreamOutcome:
        rt = self.runtime
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise InvalidRequestError("`messages` must be a non-empty array", param="messages")
        group = self._resolve(rt, principal, body.get("model"), "chat")
        ctx = _Ctx(request_id, principal, group, "chat", time.perf_counter(), stream=bool(body.get("stream")))
        try:
            report = rt.guardrails.inspect_request(body)
        except GuardrailError as err:
            metrics.GUARDRAIL.labels("input", err.code or "blocked").inc()
            self._record(ctx, err.status, error_code=err.code)
            raise
        ctx.report = report
        for entity, count in report.pii_counts.items():
            metrics.PII.labels(entity).inc(count)
        if report.flagged:
            metrics.GUARDRAIL.labels("injection", "flagged").inc()
        ctx.headers.update(self._guard_headers(report))

        try:
            await self._admit(rt, ctx, body, report.prompt_tokens)
        except GatewayError as err:
            self._record(ctx, err.status, error_code=err.code)
            raise

        upstream = report.body
        try:
            hit = await self._cache_get(rt, ctx, upstream, headers)
            if hit is not None:
                return await self._serve_hit(rt, ctx, body, hit)
            if ctx.stream:
                return await self._chat_stream(rt, ctx, body, upstream)
            return await self._chat_once(rt, ctx, body, upstream, headers)
        except GatewayError as err:
            await self._settle(ctx, 0, 0.0)
            self._record(ctx, err.status, error_code=err.code)
            raise
        except Exception:
            await self._settle(ctx, 0, 0.0)
            self._record(ctx, 500, error_code="internal_error")
            raise

    async def _cache_get(
        self, rt: Runtime, ctx: _Ctx, upstream: dict[str, Any], headers: dict[str, str]
    ) -> CacheHit | None:
        tenant = ctx.principal.tenant_id
        if rt.exact_cache is not None and rt.exact_cache.applicable(upstream, headers):
            try:
                hit = await rt.exact_cache.get(upstream, tenant, ctx.group.name)
            except Exception:
                log.exception("exact cache lookup failed")
                hit = None
            metrics.CACHE.labels("exact", "hit" if hit else "miss").inc()
            if hit is not None:
                return hit
        if rt.semantic_cache is not None and rt.semantic_cache.applicable(
            upstream, headers, ctx.group.semantic_cache
        ):
            try:
                hit = await rt.semantic_cache.get(upstream, tenant, ctx.group.name)
            except Exception:
                log.exception("semantic cache lookup failed")
                hit = None
            metrics.CACHE.labels("semantic", "hit" if hit else "miss").inc()
            return hit
        return None

    async def _cache_put(
        self,
        rt: Runtime,
        ctx: _Ctx,
        upstream: dict[str, Any],
        headers: dict[str, str],
        response: dict[str, Any],
    ) -> None:
        tenant = ctx.principal.tenant_id
        stored = False
        try:
            if rt.exact_cache is not None and rt.exact_cache.applicable(upstream, headers):
                stored = await rt.exact_cache.put(upstream, tenant, ctx.group.name, response)
                metrics.CACHE.labels("exact", "store").inc(int(stored))
            if rt.semantic_cache is not None and rt.semantic_cache.applicable(
                upstream, headers, ctx.group.semantic_cache
            ):
                stored = await rt.semantic_cache.put(upstream, tenant, ctx.group.name, response)
                metrics.CACHE.labels("semantic", "store").inc(int(stored))
        except Exception:
            log.exception("cache store failed")

    async def _serve_hit(
        self, rt: Runtime, ctx: _Ctx, body: dict[str, Any], hit: CacheHit
    ) -> JSONOutcome | StreamOutcome:
        assert ctx.report is not None
        await self._settle(ctx, 0, 0.0)
        cached = copy.deepcopy(hit.response)
        cached["id"] = f"chatcmpl-{uuid.uuid4().hex}"
        cached["created"] = int(time.time())
        response = rt.guardrails.process_response(cached, ctx.report)
        ctx.headers["x-aegis-cache"] = f"hit-{hit.kind}"
        if hit.kind == "semantic":
            ctx.headers["x-aegis-cache-similarity"] = str(hit.similarity)
        usage = Usage.from_openai(response.get("usage"))
        self._record(
            ctx,
            200,
            cache=hit.kind,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            served_model=str(response.get("model") or ""),
        )
        if not ctx.stream:
            return JSONOutcome(response, ctx.headers)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return StreamOutcome(_replay(response, include_usage), ctx.headers)

    # ------------------------------------------------------------------------------------------ judge
    def _start_judge(self, rt: Runtime, ctx: _Ctx, upstream: dict[str, Any]) -> asyncio.Task[float] | None:
        inj = rt.config.guardrails.injection
        if inj.mode == "off" or inj.judge is None:
            return None
        judge_group = rt.router.resolve(inj.judge.model)
        if judge_group is None:
            return None
        texts = []
        for message in upstream.get("messages") or []:
            if message.get("role") in inj.roles:
                content = message.get("content")
                texts.append(
                    content
                    if isinstance(content, str)
                    else " ".join(str(p.get("text", "")) for p in content or [] if isinstance(p, dict))
                )
        payload = {
            "model": judge_group.name,
            "max_tokens": 64,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": "<content>\n" + "\n---\n".join(texts)[-6000:] + "\n</content>"},
            ],
        }

        timeout_s = inj.judge.timeout_s

        async def classify() -> float:
            routed = await rt.router.chat(payload, judge_group, deadline=time.monotonic() + timeout_s)
            text = ((routed.result.body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            match = re.search(r"\{.*\}", text, re.DOTALL)
            verdict = orjson.loads(match.group(0)) if match else {}
            confidence = float(verdict.get("confidence", 1.0))
            return confidence if verdict.get("injection") else 0.0

        return asyncio.create_task(classify())

    async def _check_judge(self, rt: Runtime, ctx: _Ctx, task: asyncio.Task[float] | None) -> None:
        if task is None:
            return
        judge = rt.config.guardrails.injection.judge
        assert judge is not None
        try:
            score = await asyncio.wait_for(task, timeout=judge.timeout_s)
        except (TimeoutError, GatewayError, ProviderError, ValueError, orjson.JSONDecodeError) as exc:
            metrics.GUARDRAIL.labels("judge", "error").inc()
            if judge.fail_open:
                return
            raise GuardrailError(
                "the content safety check is unavailable", code="guardrail_unavailable"
            ) from exc
        if score >= judge.threshold:
            if rt.config.guardrails.injection.mode == "block":
                metrics.GUARDRAIL.labels("judge", "blocked").inc()
                raise GuardrailError(
                    "possible prompt injection (classifier)", code="prompt_injection_detected"
                )
            metrics.GUARDRAIL.labels("judge", "flagged").inc()
            ctx.headers["x-aegis-guardrail"] = "flagged:judge"

    # ------------------------------------------------------------------------------------------ non-streaming
    async def _chat_once(
        self, rt: Runtime, ctx: _Ctx, body: dict[str, Any], upstream: dict[str, Any], headers: dict[str, str]
    ) -> JSONOutcome:
        assert ctx.report is not None
        est = (
            ctx.report.prompt_tokens,
            requested_output_tokens(body, rt.config.limits.default_max_output_tokens),
        )
        deadline = time.monotonic() + ctx.group.timeout_s
        judge = self._start_judge(rt, ctx, upstream)
        with tracer.start_as_current_span(
            f"chat {ctx.group.name}", attributes=genai_attributes("chat", None, ctx.group.name)
        ) as span:
            route_task = asyncio.create_task(rt.router.chat(upstream, ctx.group, deadline=deadline, est=est))
            try:
                await self._check_judge(rt, ctx, judge)  # usually done long before the model answers
                routed = await route_task
            except BaseException:
                route_task.cancel()
                with contextlib.suppress(BaseException):
                    await route_task
                raise
            result = routed.result
            dropped = _strip_internal(result.body)
            cost = self._account(rt, ctx, routed, result.usage, result.model)
            span.set_attributes(
                genai_attributes(
                    "chat",
                    routed.deployment.provider,
                    ctx.group.name,
                    **{
                        "gen_ai.response.model": result.model,
                        "gen_ai.usage.input_tokens": result.usage.prompt_tokens,
                        "gen_ai.usage.output_tokens": result.usage.output_tokens,
                        "aegis.cost_usd": cost,
                        "aegis.attempts": len(routed.attempts),
                        "aegis.deployment": routed.deployment.key,
                    },
                )
            )
        await self._settle(ctx, result.usage.total_tokens, cost)
        await self._cache_put(rt, ctx, upstream, headers, result.body)
        response = rt.guardrails.process_response(copy.deepcopy(result.body), ctx.report)
        ctx.headers.update(self._route_headers(routed, dropped))
        ctx.headers["x-aegis-cache"] = "miss"
        ctx.headers["x-aegis-cost-usd"] = f"{cost:.6f}"
        upstream_ms = sum(a.latency_ms for a in routed.attempts)
        metrics.OVERHEAD.labels("chat").observe(
            max((time.perf_counter() - ctx.started) * 1000 - upstream_ms, 0) / 1000
        )
        if routed.hedged:
            metrics.HEDGES.labels(ctx.group.name).inc()
        u = result.usage
        self._record(
            ctx,
            200,
            served_model=result.model,
            deployment=routed.deployment.key,
            provider=routed.deployment.provider,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_tokens,
            cache_write_tokens=u.cache_write_tokens + u.cache_write_1h_tokens,
            cost_usd=cost,
            attempts=len(routed.attempts),
            fallback=routed.fallback_used,
        )
        return JSONOutcome(response, ctx.headers)

    # ------------------------------------------------------------------------------------------ streaming
    async def _chat_stream(
        self, rt: Runtime, ctx: _Ctx, body: dict[str, Any], upstream: dict[str, Any]
    ) -> StreamOutcome:
        assert ctx.report is not None
        est = (
            ctx.report.prompt_tokens,
            requested_output_tokens(body, rt.config.limits.default_max_output_tokens),
        )
        deadline = time.monotonic() + ctx.group.timeout_s
        judge = self._start_judge(rt, ctx, upstream)
        try:
            routed = await rt.router.chat_stream(upstream, ctx.group, deadline=deadline, est=est)
        except BaseException:
            if judge is not None:
                judge.cancel()
            raise
        dropped = list(routed.state.extra.get("dropped_params") or [])
        ctx.headers.update(self._route_headers(routed, dropped))
        ctx.headers["x-aegis-cache"] = "miss"
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        headers = dict(ctx.headers)
        return StreamOutcome(
            self._relay(rt, ctx, routed, upstream, headers, include_usage, judge), ctx.headers
        )

    async def _relay(
        self,
        rt: Runtime,
        ctx: _Ctx,
        routed: RoutedStream,
        upstream: dict[str, Any],
        request_headers: dict[str, str],
        include_usage: bool,
        judge: asyncio.Task[float] | None,
    ) -> AsyncIterator[bytes]:
        assert ctx.report is not None
        restorer = rt.guardrails.stream_restorer(ctx.report)
        text_parts: list[str] = []
        tool_calls: dict[int, dict[str, Any]] = {}
        finish: str | None = None
        error: ProviderError | None = None
        status = 200
        first_token_at: float | None = None
        last: dict[str, Any] = routed.first
        try:
            await self._check_judge(rt, ctx, judge)  # nothing reaches the client before the verdict
            chunk: dict[str, Any] | None = routed.first
            iterator = aiter(routed.rest)
            while chunk is not None:
                last = chunk
                choices = chunk.get("choices") or []
                if not choices:  # upstream usage-only chunk: we emit our own below
                    chunk = await anext(iterator, None)
                    continue
                delta = choices[0].get("delta")
                if not isinstance(delta, dict):  # (an empty dict is falsy: never use `or {}` here)
                    delta = choices[0]["delta"] = {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    text_parts.append(piece)
                    if restorer is not None:
                        delta["content"] = restorer.feed(piece)
                for call in delta.get("tool_calls") or []:
                    slot = tool_calls.setdefault(
                        int(call.get("index", 0)),
                        {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    slot["id"] = call.get("id") or slot["id"]
                    fn = call.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
                    if restorer is not None:
                        delta["content"] = (delta.get("content") or "") + restorer.flush()
                if (
                    restorer is not None
                    and delta.get("content") == ""
                    and set(delta) <= {"content"}
                    and not choices[0].get("finish_reason")
                ):
                    chunk = await anext(iterator, None)
                    continue
                yield encode_event(chunk)
                chunk = await anext(iterator, None)
            if include_usage:
                usage = routed.state.usage or Usage()
                yield encode_event(
                    {
                        "id": last.get("id"),
                        "object": "chat.completion.chunk",
                        "created": last.get("created"),
                        "model": last.get("model"),
                        "choices": [],
                        "usage": usage.to_openai(),
                    }
                )
            yield DONE
        except ProviderError as err:  # failure after the first byte: report in-band, then end the stream
            error, status = err, 502
            yield encode_event(
                {
                    "error": {
                        "message": f"upstream stream failed: {err.message}",
                        "type": "api_error",
                        "code": "upstream_stream_error",
                    }
                }
            )
            yield DONE
        except GuardrailError as err:
            status = err.status
            yield encode_event(err.to_body())
            yield DONE
        except Exception:
            log.exception("stream relay failed")
            status = 500
            yield encode_event(
                {
                    "error": {
                        "message": "internal gateway error",
                        "type": "api_error",
                        "code": "internal_error",
                    }
                }
            )
            yield DONE
        finally:
            with anyio.CancelScope(shield=True):  # runs even when the client disconnected (cancellation)
                await self._finish_stream(
                    rt,
                    ctx,
                    routed,
                    upstream,
                    request_headers,
                    text_parts,
                    tool_calls,
                    finish,
                    error,
                    status,
                    first_token_at,
                )

    async def _finish_stream(
        self,
        rt: Runtime,
        ctx: _Ctx,
        routed: RoutedStream,
        upstream: dict[str, Any],
        request_headers: dict[str, str],
        text_parts: list[str],
        tool_calls: dict[int, dict[str, Any]],
        finish: str | None,
        error: ProviderError | None,
        status: int,
        first_token_at: float | None,
    ) -> None:
        completed = finish is not None and error is None
        if not completed and error is None and status == 200:
            status = 499  # client went away
        await routed.finish(error)
        usage = routed.state.usage
        if usage is None:  # interrupted before the provider reported usage: estimate what was produced
            produced = "".join(text_parts) + "".join(c["function"]["arguments"] for c in tool_calls.values())
            usage = Usage(
                input_tokens=ctx.report.prompt_tokens if ctx.report else 0,
                output_tokens=estimate_text_tokens(produced),
            )
        cost = self._account(rt, ctx, routed, usage, routed.state.model)
        await self._settle(ctx, usage.total_tokens, cost)
        ttft_ms = (first_token_at - ctx.started) * 1000 if first_token_at else None
        if ttft_ms is not None:
            metrics.TTFT.labels(ctx.group.name).observe(ttft_ms / 1000)
        if completed:
            message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_parts) or (None if tool_calls else ""),
            }
            if tool_calls:
                message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
            response = {
                "id": routed.state.response_id or f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": routed.state.model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
                "usage": usage.to_openai(),
            }
            await self._cache_put(rt, ctx, upstream, request_headers, response)
        self._record(
            ctx,
            status,
            served_model=routed.state.model,
            deployment=routed.deployment.key,
            provider=routed.deployment.provider,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens + usage.cache_write_1h_tokens,
            cost_usd=cost,
            ttft_ms=ttft_ms,
            attempts=len(routed.attempts),
            fallback=routed.fallback_used,
            error_code="upstream_stream_error"
            if error
            else ("client_disconnected" if status == 499 else None),
        )

    # ------------------------------------------------------------------------------------------ embeddings
    async def embeddings(self, principal: Principal, body: dict[str, Any], request_id: str) -> JSONOutcome:
        rt = self.runtime
        inputs = body.get("input")
        if not inputs or not isinstance(inputs, str | list):
            raise InvalidRequestError("`input` must be a string or an array", param="input")
        group = self._resolve(rt, principal, body.get("model"), "embeddings")
        ctx = _Ctx(request_id, principal, group, "embeddings", time.perf_counter())
        try:
            await self._admit(rt, ctx, body, estimate_prompt_tokens(body))
            routed = await rt.router.embeddings(body, group, deadline=time.monotonic() + group.timeout_s)
        except GatewayError as err:
            await self._settle(ctx, 0, 0.0)
            self._record(ctx, err.status, error_code=err.code)
            raise
        result = routed.result
        cost = self._account(rt, ctx, routed, result.usage, result.model)
        await self._settle(ctx, result.usage.total_tokens, cost)
        ctx.headers.update(self._route_headers(routed, []))
        ctx.headers["x-aegis-cost-usd"] = f"{cost:.6f}"
        self._record(
            ctx,
            200,
            served_model=result.model,
            deployment=routed.deployment.key,
            provider=routed.deployment.provider,
            input_tokens=result.usage.input_tokens,
            cost_usd=cost,
            attempts=len(routed.attempts),
        )
        return JSONOutcome(result.body, ctx.headers)

    async def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        """Internal embeddings (semantic cache ``route`` embedder): no auth, limits or ledger."""
        rt = self.runtime
        group = rt.router.resolve(model)
        if group is None:
            raise ModelNotFoundError(f"embedding model `{model}` not configured")
        routed = await rt.router.embeddings(
            {"model": model, "input": texts}, group, deadline=time.monotonic() + group.timeout_s
        )
        data = sorted(routed.result.body.get("data") or [], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]


async def _replay(response: dict[str, Any], include_usage: bool) -> AsyncIterator[bytes]:
    """Serve a cached completion as an SSE stream."""
    base = {
        "id": response.get("id"),
        "object": "chat.completion.chunk",
        "created": response.get("created"),
        "model": response.get("model"),
    }
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}

    def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
        return encode_event(
            {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}]}
        )

    yield chunk({"role": "assistant", "content": ""})
    content = message.get("content") or ""
    for start in range(0, len(content), 64):
        yield chunk({"content": content[start : start + 64]})
    for i, call in enumerate(message.get("tool_calls") or []):
        yield chunk(
            {
                "tool_calls": [
                    {"index": i, "id": call.get("id"), "type": "function", "function": call.get("function")}
                ]
            }
        )
    yield chunk({}, choice.get("finish_reason") or "stop")
    if include_usage:
        yield encode_event({**base, "choices": [], "usage": response.get("usage")})
    yield DONE
