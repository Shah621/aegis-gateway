"""Distributed rate limits (requests and tokens per minute) and USD spend budgets.

Every request is admitted by ONE atomic operation over all of its scopes (API key and tenant): token buckets
for RPM and TPM plus budget counters. Either everything is reserved or nothing is, so concurrent requests can
never overshoot a limit (no check-then-act race). In Redis this is a Lua script using the server clock (no
skew between gateway replicas); all keys of a request share the tenant hash tag, so it also works on Redis
Cluster. Without Redis an in-process implementation with the same semantics is used (single replica).

Tokens and cost are unknown until the response ends, so admission *reserves* an estimate (prompt estimate +
requested ``max_tokens``; budget at list price) and reconciliation afterwards refunds or charges the difference
(the token bucket may go into debt, which delays the next requests - exactly the right back-pressure).
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

_ACQUIRE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local nb = tonumber(ARGV[1])
local ng = tonumber(ARGV[2])
local states = {}
local remaining = {}
local a = 3
for i = 1, nb do
  local cap, rate, cost = tonumber(ARGV[a]), tonumber(ARGV[a + 1]), tonumber(ARGV[a + 2])
  a = a + 3
  local h = redis.call('HMGET', KEYS[i], 'tokens', 'ts')
  local tokens, ts = tonumber(h[1]), tonumber(h[2])
  if tokens == nil then tokens = cap; ts = now end
  tokens = math.min(cap, tokens + math.max(0, now - ts) * rate)
  if tokens < cost then
    return {0, i, math.ceil((cost - tokens) / rate)}
  end
  states[i] = {tokens - cost, cap, rate}
  remaining[i] = math.floor(tokens - cost)
end
for j = 1, ng do
  local limit, amount = tonumber(ARGV[a]), tonumber(ARGV[a + 1])
  a = a + 3
  local spent = tonumber(redis.call('GET', KEYS[nb + j]) or '0')
  if spent + amount > limit then
    return {0, nb + j, -1}
  end
end
for i = 1, nb do
  local s = states[i]
  redis.call('HSET', KEYS[i], 'tokens', s[1], 'ts', now)
  redis.call('PEXPIRE', KEYS[i], math.ceil(s[2] / s[3]) + 60000)
end
a = 3 + nb * 3
for j = 1, ng do
  local amount, ttl = tonumber(ARGV[a + 1]), tonumber(ARGV[a + 2])
  a = a + 3
  redis.call('INCRBY', KEYS[nb + j], amount)
  if redis.call('TTL', KEYS[nb + j]) < 0 then redis.call('EXPIRE', KEYS[nb + j], ttl) end
end
local out = {1, 0, 0}
for i = 1, nb do out[#out + 1] = remaining[i] end
return out
"""

_ADJUST = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local nb = tonumber(ARGV[1])
local ng = tonumber(ARGV[2])
local a = 3
for i = 1, nb do
  local cap, rate, delta = tonumber(ARGV[a]), tonumber(ARGV[a + 1]), tonumber(ARGV[a + 2])
  a = a + 3
  local h = redis.call('HMGET', KEYS[i], 'tokens', 'ts')
  local tokens, ts = tonumber(h[1]), tonumber(h[2])
  if tokens == nil then tokens = cap; ts = now end
  tokens = math.min(cap, tokens + math.max(0, now - ts) * rate + delta)
  redis.call('HSET', KEYS[i], 'tokens', tokens, 'ts', now)
  redis.call('PEXPIRE', KEYS[i], math.ceil(cap / rate) + 60000)
end
for j = 1, ng do
  local delta, ttl = tonumber(ARGV[a]), tonumber(ARGV[a + 1])
  a = a + 2
  redis.call('INCRBY', KEYS[nb + j], delta)
  if redis.call('TTL', KEYS[nb + j]) < 0 then redis.call('EXPIRE', KEYS[nb + j], ttl) end
end
return 1
"""


@dataclass
class BucketSpec:
    name: str  # e.g. "key:requests" (used in errors / headers)
    key: str
    capacity: float
    refill_per_ms: float
    cost: float

    @classmethod
    def per_minute(cls, name: str, key: str, limit: int, cost: float) -> BucketSpec:
        return cls(name, key, float(limit), limit / 60_000.0, min(float(cost), float(limit)))


@dataclass
class BudgetSpec:
    name: str  # e.g. "key:budget"
    key: str
    limit_micros: int
    amount_micros: int
    ttl_s: int


@dataclass
class Decision:
    allowed: bool
    failed: str | None = None
    retry_after_s: float | None = None
    remaining: dict[str, float] = field(default_factory=dict)


class Limiter(Protocol):
    async def acquire(self, buckets: list[BucketSpec], budgets: list[BudgetSpec]) -> Decision: ...

    async def adjust(
        self, buckets: list[tuple[BucketSpec, float]], budgets: list[tuple[BudgetSpec, int]]
    ) -> None: ...

    async def spent(self, key: str) -> int: ...

    async def seed_spend(self, key: str, micros: int, ttl_s: int) -> None: ...


class RedisLimiter:
    def __init__(self, redis: Any) -> None:
        self.redis = redis
        self._acquire = redis.register_script(_ACQUIRE)
        self._adjust = redis.register_script(_ADJUST)

    async def acquire(self, buckets: list[BucketSpec], budgets: list[BudgetSpec]) -> Decision:
        if not buckets and not budgets:
            return Decision(True)
        args: list[Any] = [len(buckets), len(budgets)]
        for b in buckets:
            args += [b.capacity, b.refill_per_ms, b.cost]
        for g in budgets:
            args += [g.limit_micros, g.amount_micros, g.ttl_s]
        reply = await self._acquire(keys=[b.key for b in buckets] + [g.key for g in budgets], args=args)
        ok, index, wait_ms = int(reply[0]), int(reply[1]), int(reply[2])
        if ok:
            remaining = {b.name: float(r) for b, r in zip(buckets, reply[3:], strict=False)}
            return Decision(True, remaining=remaining)
        scopes = [b.name for b in buckets] + [g.name for g in budgets]
        return Decision(
            False, failed=scopes[index - 1], retry_after_s=wait_ms / 1000 if wait_ms >= 0 else None
        )

    async def adjust(
        self, buckets: list[tuple[BucketSpec, float]], budgets: list[tuple[BudgetSpec, int]]
    ) -> None:
        if not buckets and not budgets:
            return
        args: list[Any] = [len(buckets), len(budgets)]
        for b, delta in buckets:
            args += [b.capacity, b.refill_per_ms, delta]
        for g, delta in budgets:
            args += [delta, g.ttl_s]
        await self._adjust(keys=[b.key for b, _ in buckets] + [g.key for g, _ in budgets], args=args)

    async def spent(self, key: str) -> int:
        return int(await self.redis.get(key) or 0)

    async def seed_spend(self, key: str, micros: int, ttl_s: int) -> None:
        await self.redis.set(key, micros, ex=ttl_s, nx=True)


class MemoryLimiter:
    """Same semantics in-process (one gateway replica, tests, local development)."""

    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, ts_ms)
        self._spend: dict[str, tuple[int, float]] = {}  # key -> (micros, expires_at)
        self._lock = asyncio.Lock()

    @staticmethod
    def _now_ms() -> float:
        return time.monotonic() * 1000

    def _level(self, b: BucketSpec, now: float) -> float:
        tokens, ts = self._buckets.get(b.key, (b.capacity, now))
        return min(b.capacity, tokens + max(0.0, now - ts) * b.refill_per_ms)

    def _spent(self, key: str) -> int:
        micros, expires = self._spend.get(key, (0, math.inf))
        if time.time() >= expires:
            self._spend.pop(key, None)
            return 0
        return micros

    async def acquire(self, buckets: list[BucketSpec], budgets: list[BudgetSpec]) -> Decision:
        async with self._lock:
            now = self._now_ms()
            levels = {}
            for b in buckets:
                level = self._level(b, now)
                if level < b.cost:
                    return Decision(
                        False,
                        failed=b.name,
                        retry_after_s=math.ceil((b.cost - level) / b.refill_per_ms) / 1000,
                    )
                levels[b.key] = level
            for g in budgets:
                if self._spent(g.key) + g.amount_micros > g.limit_micros:
                    return Decision(False, failed=g.name)
            for b in buckets:
                self._buckets[b.key] = (levels[b.key] - b.cost, now)
            for g in budgets:
                expires = self._spend.get(g.key, (0, time.time() + g.ttl_s))[1]
                self._spend[g.key] = (self._spent(g.key) + g.amount_micros, expires)
            return Decision(True, remaining={b.name: math.floor(levels[b.key] - b.cost) for b in buckets})

    async def adjust(
        self, buckets: list[tuple[BucketSpec, float]], budgets: list[tuple[BudgetSpec, int]]
    ) -> None:
        async with self._lock:
            now = self._now_ms()
            for b, delta in buckets:
                self._buckets[b.key] = (min(b.capacity, self._level(b, now) + delta), now)
            for g, delta in budgets:
                expires = self._spend.get(g.key, (0, time.time() + g.ttl_s))[1]
                self._spend[g.key] = (self._spent(g.key) + delta, expires)

    async def spent(self, key: str) -> int:
        return self._spent(key)

    async def seed_spend(self, key: str, micros: int, ttl_s: int) -> None:
        if key not in self._spend:
            self._spend[key] = (micros, time.time() + ttl_s)


# ------------------------------------------------------------------------------------------------ periods
def period_key(period: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    if period == "daily":
        return now.strftime("%Y%m%d")
    if period == "monthly":
        return now.strftime("%Y%m")
    return "total"


def period_bounds(period: str, now: datetime | None = None) -> tuple[datetime | None, int]:
    """Start of the current period (None = all time) and a counter TTL that outlives it."""
    now = now or datetime.now(UTC)
    if period == "daily":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, int((start + timedelta(days=2) - now).total_seconds())
    if period == "monthly":
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return start, int((start + timedelta(days=33) - now).total_seconds())
    return None, 400 * 86_400


def to_micros(usd: float) -> int:
    return round(usd * 1_000_000)
