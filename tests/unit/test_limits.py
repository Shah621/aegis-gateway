"""Rate limits and budgets - the same behavioural tests run against the in-process limiter and the Redis Lua
implementation (fakeredis with a real Lua interpreter)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import fakeredis
import pytest

from aegis.config import LimitsConfig
from aegis.errors import BudgetExceededError, RateLimitError
from aegis.limits.limiter import (
    BucketSpec,
    BudgetSpec,
    MemoryLimiter,
    RedisLimiter,
    period_bounds,
    period_key,
    to_micros,
)
from aegis.limits.service import LimitsService
from aegis.storage.keys import Principal


@pytest.fixture(params=["memory", "redis"])
async def limiter(request: pytest.FixtureRequest) -> AsyncIterator[Any]:
    if request.param == "memory":
        yield MemoryLimiter()
        return
    client = fakeredis.FakeAsyncRedis()
    yield RedisLimiter(client)
    await client.aclose()


async def test_bucket_allows_burst_then_denies_with_retry_after(limiter: Any) -> None:
    bucket = BucketSpec.per_minute("key:requests", "rl:k1", 3, 1)
    for _ in range(3):
        decision = await limiter.acquire([bucket], [])
        assert decision.allowed
    assert decision.remaining["key:requests"] == 0
    denied = await limiter.acquire([bucket], [])
    assert not denied.allowed and denied.failed == "key:requests"
    assert 0 < denied.retry_after_s <= 20.5  # one request refills in 60/3 s


async def test_multi_scope_admission_is_all_or_nothing(limiter: Any) -> None:
    key = BucketSpec.per_minute("key:tokens", "rl:key", 1000, 600)
    tenant = BucketSpec.per_minute("tenant:tokens", "rl:tenant", 1000, 600)
    assert (await limiter.acquire([key, tenant], [])).allowed
    tenant_only = BucketSpec.per_minute("tenant:tokens", "rl:tenant", 1000, 600)
    fresh_key = BucketSpec.per_minute("key:tokens", "rl:other-key", 1000, 600)
    denied = await limiter.acquire([fresh_key, tenant_only], [])
    assert not denied.allowed and denied.failed == "tenant:tokens"
    # the fresh key bucket was not charged by the failed attempt
    ok = await limiter.acquire([BucketSpec.per_minute("key:tokens", "rl:other-key", 1000, 1000)], [])
    assert ok.allowed


async def test_budget_reservation_and_settlement(limiter: Any) -> None:
    budget = BudgetSpec("key:budget", "spend:k1", limit_micros=1_000_000, amount_micros=400_000, ttl_s=3600)
    assert (await limiter.acquire([], [budget])).allowed
    assert (await limiter.acquire([], [budget])).allowed
    assert not (await limiter.acquire([], [budget])).allowed  # 1.2 USD > 1.0 USD
    await limiter.adjust([], [(budget, -700_000)])  # actual cost was lower: refund
    assert await limiter.spent("spend:k1") == 100_000
    assert (await limiter.acquire([], [budget])).allowed


async def test_token_debt_delays_following_requests(limiter: Any) -> None:
    bucket = BucketSpec.per_minute("key:tokens", "rl:debt", 1000, 100)
    assert (await limiter.acquire([bucket], [])).allowed
    await limiter.adjust([(bucket, -1500.0)], [])  # used far more than reserved
    denied = await limiter.acquire([bucket], [])
    assert not denied.allowed and denied.retry_after_s > 30


def test_periods() -> None:
    from datetime import UTC, datetime

    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    assert (
        period_key("daily", now) == "20261205"
        and period_key("monthly", now) == "202612"
        and period_key("total", now) == "total"
    )
    start, ttl = period_bounds("monthly", now)
    assert start == datetime(2026, 12, 1, tzinfo=UTC) and ttl > 27 * 86400
    assert to_micros(0.0000015) == 2


def _principal(**kw: Any) -> Principal:
    return Principal(key_id="k1", key_name="n", key_prefix="ag-", tenant_id="t1", tenant_name="t", **kw)


async def test_limits_service_errors_and_headers() -> None:
    service = LimitsService(MemoryLimiter(), None, LimitsConfig)
    p = _principal(key_rpm=2, key_tpm=10_000)
    admission = await service.admit(p, 100, 0.0)
    assert admission.headers()["x-ratelimit-limit-requests"] == "2"
    assert admission.headers()["x-ratelimit-remaining-requests"] == "1"
    await service.admit(p, 100, 0.0)
    with pytest.raises(RateLimitError) as err:
        await service.admit(p, 100, 0.0)
    assert int(err.value.headers["retry-after"]) >= 1

    budgeted = _principal(key_budget_usd=0.01)
    await service.admit(budgeted, 10, 0.006)
    with pytest.raises(BudgetExceededError):
        await service.admit(budgeted, 10, 0.006)


async def test_settle_refunds_unused_reservation() -> None:
    limiter = MemoryLimiter()
    service = LimitsService(limiter, None, LimitsConfig)
    p = _principal(key_tpm=1000, key_budget_usd=1.0)
    admission = await service.admit(p, 900, 0.5)
    await service.settle(admission, tokens=100, cost_usd=0.1)
    await service.settle(admission, tokens=100, cost_usd=0.1)  # idempotent
    await service.admit(p, 800, 0.5)  # fits: only 100 tokens / $0.10 of the first reservation were used
    assert await limiter.spent(admission.budgets[0].key) == to_micros(0.6)
