"""Per-deployment health: circuit breaker, rate-limit cooldown, latency EWMA and in-flight counts.

The breaker is a sliding-window failure-rate breaker (as in Resilience4j / Envoy outlier detection): it opens
when at least ``min_requests`` attempts in the window failed at a rate >= ``failure_ratio``; after ``open_s``
one probe is let through (half-open); success closes it, failure re-opens it with exponential backoff.
Only failures that say something about the deployment count (timeouts, 5xx, connection, auth) - not bad
requests, and not 429s, which instead put the deployment in a cooldown that honours ``Retry-After``.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

from aegis.errors import ProviderError


class BreakerState(IntEnum):
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


@dataclass
class CircuitBreaker:
    window_s: float = 30.0
    min_requests: int = 5
    failure_ratio: float = 0.5
    open_s: float = 15.0
    max_open_s: float = 300.0
    state: BreakerState = BreakerState.CLOSED
    opened_at: float = 0.0
    open_for: float = 0.0
    probe_in_flight: bool = False
    events: deque[tuple[float, bool]] = field(default_factory=deque)

    def available(self, now: float) -> bool:
        """Pure check used for planning (does not reserve the half-open probe)."""
        if self.state == BreakerState.CLOSED:
            return True
        if self.state == BreakerState.OPEN:
            return now >= self.opened_at + self.open_for
        return not self.probe_in_flight

    def begin(self, now: float) -> bool:
        """Called right before an attempt; reserves the probe slot when half-open."""
        if self.state == BreakerState.OPEN and now >= self.opened_at + self.open_for:
            self.state = BreakerState.HALF_OPEN
            self.probe_in_flight = False
        if self.state == BreakerState.HALF_OPEN:
            if self.probe_in_flight:
                return False
            self.probe_in_flight = True
            return True
        return self.state == BreakerState.CLOSED

    def record(self, ok: bool, now: float) -> None:
        if self.state == BreakerState.HALF_OPEN:
            self.probe_in_flight = False
            if ok:
                self.state, self.open_for = BreakerState.CLOSED, 0.0
                self.events.clear()
            else:
                self._open(now, min(max(self.open_for * 2, self.open_s), self.max_open_s))
            return
        if self.state == BreakerState.OPEN:
            return
        self.events.append((now, ok))
        while self.events and self.events[0][0] < now - self.window_s:
            self.events.popleft()
        failures = sum(1 for _, good in self.events if not good)
        if failures >= self.min_requests and failures / len(self.events) >= self.failure_ratio:
            self._open(now, self.open_s)

    def release_probe(self) -> None:
        """An attempt that ended without a verdict (cancelled hedge loser) frees the probe slot."""
        self.probe_in_flight = False

    def _open(self, now: float, duration: float) -> None:
        self.state, self.opened_at, self.open_for = BreakerState.OPEN, now, duration
        self.events.clear()


@dataclass
class DeploymentHealth:
    key: str
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    ewma_latency_ms: float | None = None  # time to first token (streams) / total latency
    in_flight: int = 0
    cooldown_until: float = 0.0
    successes: int = 0
    failures: int = 0
    last_error: str | None = None
    alpha: float = 0.3

    def healthy(self, now: float) -> bool:
        return now >= self.cooldown_until and self.breaker.available(now)

    def record_success(self, latency_ms: float, now: float) -> None:
        self.successes += 1
        self.ewma_latency_ms = (
            latency_ms
            if self.ewma_latency_ms is None
            else (self.alpha * latency_ms + (1 - self.alpha) * self.ewma_latency_ms)
        )
        self.breaker.record(True, now)

    def record_failure(self, error: ProviderError, now: float) -> None:
        self.failures += 1
        self.last_error = f"{error.kind}: {error.message}"[:300]
        if error.kind == "rate_limit":
            self.cooldown_until = max(self.cooldown_until, now + min(error.retry_after or 1.0, 60.0))
            self.breaker.release_probe()
        elif error.counts_against_health:
            self.breaker.record(False, now)
        else:
            self.breaker.release_probe()

    def snapshot(self, now: float) -> dict[str, object]:
        return {
            "deployment": self.key,
            "state": self.breaker.state.name.lower(),
            "healthy": self.healthy(now),
            "cooldown_s": round(max(self.cooldown_until - now, 0.0), 3),
            "ewma_latency_ms": round(self.ewma_latency_ms, 2) if self.ewma_latency_ms is not None else None,
            "in_flight": self.in_flight,
            "successes": self.successes,
            "failures": self.failures,
            "last_error": self.last_error,
        }


class HealthRegistry:
    """Health state keyed by deployment id; survives config reloads."""

    def __init__(self, breaker_factory: type[CircuitBreaker] = CircuitBreaker) -> None:
        self._items: dict[str, DeploymentHealth] = {}
        self._factory = breaker_factory

    def get(self, key: str) -> DeploymentHealth:
        item = self._items.get(key)
        if item is None:
            item = self._items[key] = DeploymentHealth(key, breaker=self._factory())
        return item

    def snapshot(self) -> list[dict[str, object]]:
        now = time.monotonic()
        return [h.snapshot(now) for h in self._items.values()]
