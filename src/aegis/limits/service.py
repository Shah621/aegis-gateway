"""Admission control: builds the limiter scopes of a request (key + tenant), reserves, and settles."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegis.config import LimitsConfig
from aegis.errors import BudgetExceededError, RateLimitError
from aegis.limits.limiter import BucketSpec, BudgetSpec, Limiter, period_bounds, period_key, to_micros
from aegis.observability import metrics
from aegis.storage.keys import Principal
from aegis.storage.usage import spend_since


@dataclass
class Admission:
    buckets: list[BucketSpec] = field(default_factory=list)
    budgets: list[BudgetSpec] = field(default_factory=list)
    remaining: dict[str, float] = field(default_factory=dict)
    reserved_tokens: int = 0
    reserved_micros: int = 0
    settled: bool = False

    def headers(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for scope in ("key", "tenant"):
            for kind, suffix in (("requests", "requests"), ("tokens", "tokens")):
                bucket = next((b for b in self.buckets if b.name == f"{scope}:{kind}"), None)
                if bucket is not None and f"x-ratelimit-limit-{suffix}" not in out:
                    out[f"x-ratelimit-limit-{suffix}"] = str(int(bucket.capacity))
                    out[f"x-ratelimit-remaining-{suffix}"] = str(
                        max(int(self.remaining.get(bucket.name, 0)), 0)
                    )
        return out


class LimitsService:
    SEED_TTL_S = 300.0

    def __init__(
        self,
        limiter: Limiter,
        sessions: async_sessionmaker[AsyncSession] | None,
        config: Callable[[], LimitsConfig],
    ) -> None:
        self.limiter = limiter
        self.sessions = sessions
        self.config = config
        self._seeded: dict[str, float] = {}

    async def _seed(self, spec: BudgetSpec, *, tenant_id: str, key_id: str | None, period: str) -> None:
        """After a restart (or Redis eviction) the spend counter is rebuilt from the usage ledger."""
        now = time.monotonic()
        if self.sessions is None or self._seeded.get(spec.key, 0.0) > now:
            return
        start, _ = period_bounds(period)
        spent = await spend_since(
            self.sessions, since=start, tenant_id=None if key_id else tenant_id, key_id=key_id
        )
        await self.limiter.seed_spend(spec.key, to_micros(spent), spec.ttl_s)
        self._seeded[spec.key] = now + self.SEED_TTL_S

    async def admit(self, principal: Principal, tokens: int, cost_usd: float) -> Admission:
        cfg = self.config()
        tag = "{t:" + principal.tenant_id + "}"  # Redis Cluster hash tag: one slot per tenant
        buckets: list[BucketSpec] = []
        key_rpm = principal.key_rpm or cfg.default_key_rpm
        key_tpm = principal.key_tpm or cfg.default_key_tpm
        if key_rpm:
            buckets.append(
                BucketSpec.per_minute("key:requests", f"aegis:rl:{tag}:k:{principal.key_id}:rpm", key_rpm, 1)
            )
        if key_tpm:
            buckets.append(
                BucketSpec.per_minute(
                    "key:tokens", f"aegis:rl:{tag}:k:{principal.key_id}:tpm", key_tpm, tokens
                )
            )
        if principal.tenant_rpm:
            buckets.append(
                BucketSpec.per_minute("tenant:requests", f"aegis:rl:{tag}:rpm", principal.tenant_rpm, 1)
            )
        if principal.tenant_tpm:
            buckets.append(
                BucketSpec.per_minute("tenant:tokens", f"aegis:rl:{tag}:tpm", principal.tenant_tpm, tokens)
            )

        budgets: list[BudgetSpec] = []
        micros = to_micros(cost_usd)
        for scope, limit, period, key_id in (
            ("key", principal.key_budget_usd, principal.key_budget_period, principal.key_id),
            ("tenant", principal.tenant_budget_usd, principal.tenant_budget_period, None),
        ):
            if limit is None:
                continue
            _, ttl = period_bounds(period)
            suffix = f"k:{key_id}" if key_id else "t"
            spec = BudgetSpec(
                f"{scope}:budget",
                f"aegis:spend:{tag}:{suffix}:{period_key(period)}",
                to_micros(limit),
                micros,
                ttl,
            )
            await self._seed(spec, tenant_id=principal.tenant_id, key_id=key_id, period=period)
            budgets.append(spec)

        decision = await self.limiter.acquire(buckets, budgets)
        if not decision.allowed:
            scope = decision.failed or "unknown"
            metrics.LIMITED.labels(scope=scope).inc()
            if scope.endswith(":budget"):
                raise BudgetExceededError(f"{scope.split(':')[0]} spend budget exhausted for this period")
            retry = max(decision.retry_after_s or 1.0, 0.001)
            raise RateLimitError(
                f"rate limit exceeded ({scope.replace(':', ' ')} per minute); retry in {retry:.1f}s",
                headers={"retry-after": str(max(1, round(retry + 0.4)))},
            )
        return Admission(buckets, budgets, decision.remaining, tokens, micros)

    async def settle(self, admission: Admission, *, tokens: int, cost_usd: float) -> None:
        """Replace the reservation with what was actually used (refund or extra charge)."""
        if admission.settled:
            return
        admission.settled = True
        # per bucket: what it actually reserved (a reservation is capped at the bucket's capacity) minus actual use
        bucket_deltas = [
            (b, b.cost - tokens) for b in admission.buckets if b.name.endswith(":tokens") and b.cost != tokens
        ]
        spend_delta = to_micros(cost_usd) - admission.reserved_micros
        budget_deltas = [(g, spend_delta) for g in admission.budgets if spend_delta]
        if bucket_deltas or budget_deltas:
            await self.limiter.adjust(bucket_deltas, budget_deltas)
