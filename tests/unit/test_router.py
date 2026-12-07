"""Routing: strategies, failover, circuit breaking, cooldowns, hedging, fallbacks, deadlines, streams."""

from __future__ import annotations

import random
import time
from collections import Counter
from typing import Any

import pytest

from aegis.config import DeploymentConfig
from aegis.errors import (
    InvalidRequestError,
    ProviderError,
    RateLimitError,
    UpstreamError,
    UpstreamTimeoutError,
)
from aegis.providers.registry import build_providers
from aegis.routing.health import BreakerState, CircuitBreaker, HealthRegistry
from aegis.routing.pricing import PriceBook
from aegis.routing.router import Router
from aegis.routing.strategies import order_deployments
from tests.helpers import config


def make_router(yaml_text: str, seed: int = 0) -> Router:
    cfg = config(yaml_text)
    return Router(
        cfg, build_providers(cfg), HealthRegistry(), PriceBook(cfg.pricing), rng=random.Random(seed)
    )


def body(text: str = "hello", **kw: Any) -> dict[str, Any]:
    return {"model": "m", "messages": [{"role": "user", "content": text}], **kw}


def deadline(seconds: float = 10.0) -> float:
    return time.monotonic() + seconds


TWO = """
providers:
  a: {type: mock, mock: {ttft_ms: 0, itl_ms: 0, output_tokens: 4}}
  b: {type: mock, mock: {ttft_ms: 0, itl_ms: 0, output_tokens: 4}}
models:
  - name: m
    deployments: [{provider: a, model: x, id: a/x}, {provider: b, model: y, id: b/y, priority: 1}]
    retries: 2
"""


def test_breaker_opens_half_opens_and_closes() -> None:
    br = CircuitBreaker(window_s=10, min_requests=3, failure_ratio=0.5, open_s=5)
    for t in range(3):
        br.record(False, float(t))
    assert br.state == BreakerState.OPEN and not br.available(3.0)
    assert br.available(8.0)  # open period elapsed: one probe allowed
    assert br.begin(8.0) and not br.begin(8.0)  # second concurrent probe refused
    br.record(False, 8.5)
    assert br.state == BreakerState.OPEN and br.open_for == 10.0  # exponential backoff
    assert br.begin(19.0)
    br.record(True, 19.5)
    assert br.state == BreakerState.CLOSED


async def test_failover_to_the_next_deployment() -> None:
    router = make_router(TWO.replace("output_tokens: 4}}\n  b", "output_tokens: 4, error_rate: 1.0}}\n  b"))
    result = await router.chat(body(), router.resolve("m"), deadline=deadline())  # type: ignore[arg-type]
    assert result.deployment.key == "b/y"
    assert [a.outcome for a in result.attempts] == ["server", "ok"]


async def test_client_errors_are_not_retried() -> None:
    router = make_router(TWO)
    with pytest.raises(InvalidRequestError):
        await router.chat(body("[mock:error:400]"), router.resolve("m"), deadline=deadline())  # type: ignore[arg-type]


async def test_exhausted_retries_raise_upstream_error_and_open_circuits() -> None:
    router = make_router(TWO)
    group = router.resolve("m")
    for _ in range(3):
        with pytest.raises(UpstreamError):
            await router.chat(body("[mock:error:500]"), group, deadline=deadline())  # type: ignore[arg-type]
    snapshot = {s["deployment"]: s for s in router.health.snapshot()}
    assert snapshot["a/x"]["failures"] >= 3
    # a breaker with enough failures opens; requests then go to the healthy deployment first
    router.health.get("a/x").breaker._open(time.monotonic(), 60)
    plan = router.plan(group)  # type: ignore[arg-type]
    assert [d.key for d in plan] == ["b/y"]


async def test_rate_limited_deployments_cool_down() -> None:
    router = make_router(TWO)
    group = router.resolve("m")
    with pytest.raises(RateLimitError) as err:
        await router.chat(body("[mock:error:429]"), group, deadline=deadline())  # type: ignore[arg-type]
    assert "all deployments are rate limited" in err.value.message
    assert not router.health.get("a/x").healthy(time.monotonic())  # in Retry-After cooldown


async def test_fallback_group_is_used_when_the_primary_group_fails() -> None:
    router = make_router("""
providers:
  bad: {type: mock, mock: {ttft_ms: 0, itl_ms: 0, error_rate: 1.0, error_status: 502}}
  good: {type: mock, mock: {ttft_ms: 0, itl_ms: 0}}
models:
  - name: m
    deployments: [{provider: bad, model: x}]
    retries: 1
    fallbacks: [backup]
  - name: backup
    deployments: [{provider: good, model: y}]
""")
    result = await router.chat(body(), router.resolve("m"), deadline=deadline())  # type: ignore[arg-type]
    assert result.group == "backup" and result.fallback_used
    assert len(result.attempts) == 3


async def test_hedging_returns_the_fast_deployment() -> None:
    router = make_router("""
providers:
  slow: {type: mock, mock: {ttft_ms: 600, itl_ms: 0, output_tokens: 3}}
  fast: {type: mock, mock: {ttft_ms: 10, itl_ms: 0, output_tokens: 3}}
models:
  - name: m
    strategy: priority
    hedge_after_ms: 50
    deployments: [{provider: slow, model: s, priority: 0}, {provider: fast, model: f, priority: 1}]
""")
    started = time.perf_counter()
    result = await router.chat(body(), router.resolve("m"), deadline=deadline())  # type: ignore[arg-type]
    assert result.hedged and result.deployment.provider == "fast"
    assert time.perf_counter() - started < 0.4
    assert any(a.outcome == "cancelled" for a in result.attempts)
    assert router.health.get("slow/s").in_flight == 0  # the loser released its slot


async def test_deadline_is_enforced() -> None:
    router = make_router(
        TWO.replace(
            "ttft_ms: 0, itl_ms: 0, output_tokens: 4}}\n  b",
            "ttft_ms: 500, itl_ms: 0, output_tokens: 4}}\n  b",
        )
    )
    with pytest.raises(UpstreamTimeoutError):
        await router.chat(body("[mock:delay:2000]"), router.resolve("m"), deadline=deadline(0.3))  # type: ignore[arg-type]


async def test_streams_fail_over_before_the_first_chunk() -> None:
    router = make_router(TWO.replace("output_tokens: 4}}\n  b", "output_tokens: 4, error_rate: 1.0}}\n  b"))
    stream = await router.chat_stream(body(stream=True), router.resolve("m"), deadline=deadline())  # type: ignore[arg-type]
    chunks = [stream.first] + [c async for c in stream.rest]
    await stream.finish()
    assert stream.deployment.key == "b/y"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert stream.state.usage is not None and stream.state.usage.output_tokens == 4
    assert router.health.get("b/y").in_flight == 0


async def test_ttft_timeout_moves_to_the_next_deployment() -> None:
    router = make_router("""
providers:
  slow: {type: mock, mock: {ttft_ms: 800, itl_ms: 0}}
  fast: {type: mock, mock: {ttft_ms: 0, itl_ms: 0}}
models:
  - name: m
    ttft_timeout_s: 0.1
    deployments: [{provider: slow, model: s}, {provider: fast, model: f, priority: 1}]
""")
    stream = await router.chat_stream(body(stream=True), router.resolve("m"), deadline=deadline())  # type: ignore[arg-type]
    await stream.finish()
    assert stream.deployment.provider == "fast"
    assert stream.attempts[0].outcome == "timeout"


def _deps(*specs: tuple[str, float, int]) -> list[DeploymentConfig]:
    return [
        DeploymentConfig(provider="p", model=name, id=name, weight=w, priority=prio)
        for name, w, prio in specs
    ]


def test_weighted_strategy_respects_weights() -> None:
    deps = _deps(("heavy", 9.0, 0), ("light", 1.0, 0))
    rng = random.Random(1)
    firsts = Counter(
        order_deployments("weighted", deps, HealthRegistry(), rng=rng)[0].key for _ in range(4000)
    )
    assert 0.85 < firsts["heavy"] / 4000 < 0.95


def test_least_latency_prefers_fast_but_explores_unsampled() -> None:
    deps = _deps(("fast", 1, 0), ("slow", 1, 0), ("new", 1, 0))
    health = HealthRegistry()
    now = time.monotonic()
    for _ in range(5):
        health.get("fast").record_success(50, now)
        health.get("slow").record_success(900, now)
    rng = random.Random(3)
    picks = Counter(order_deployments("least-latency", deps, health, rng=rng)[0].key for _ in range(300))
    assert (
        picks["slow"] == 0
    )  # power of two choices never picks the worst of three when the others are sampled
    assert picks["new"] > 0 and picks["fast"] > 0


def test_least_cost_and_priority_orders() -> None:
    deps = _deps(("pricey", 1, 0), ("cheap", 1, 1))
    prices = {"pricey": 10.0, "cheap": 1.0}
    ordered = order_deployments(
        "least-cost", deps, HealthRegistry(), rng=random.Random(), cost=lambda d: prices[d.key]
    )
    assert [d.key for d in ordered] == ["cheap", "pricey"]
    assert [d.key for d in order_deployments("priority", deps, HealthRegistry(), rng=random.Random())] == [
        "pricey",
        "cheap",
    ]


def test_panic_mode_uses_unhealthy_deployments_when_none_are_healthy() -> None:
    deps = _deps(("a", 1, 0), ("b", 1, 1))
    health = HealthRegistry()
    for d in deps:
        health.get(d.key).breaker._open(time.monotonic(), 60)
    assert len(order_deployments("priority", deps, health, rng=random.Random())) == 2


def test_provider_error_classification() -> None:
    from aegis.providers.base import error_from_status, parse_retry_after

    assert error_from_status(429, "x", headers={"retry-after": "7"}).retry_after == 7.0
    assert parse_retry_after({"retry-after-ms": "1500"}) == 1.5
    assert error_from_status(401, "x").kind == "auth" and error_from_status(401, "x").retryable
    assert error_from_status(422, "x").is_client_error
    assert error_from_status(529, "x").kind == "server"
    err = ProviderError("boom", kind="timeout")
    assert err.to_gateway_error().status == 504
