"""Load-balancing strategies: order a model group's deployments for one request.

* ``priority``      - lowest ``priority`` first; weighted-random among equals (primary/secondary failover).
* ``weighted``      - weighted random permutation (Efraimidis-Spirakis), e.g. 90/10 canaries.
* ``least-latency`` - power-of-two-choices on an EWMA latency score inflated by in-flight load; unsampled
                      deployments score 0 so they get explored. P2C avoids the herd behaviour of always picking
                      the global minimum (Mitzenmacher 2001; Finagle/Envoy).
* ``least-cost``    - cheapest estimated cost for this request first.
* ``least-busy``    - fewest in-flight requests relative to ``max_concurrency``.

Unhealthy deployments (open circuit, rate-limit cooldown, at ``max_concurrency``) are skipped; if *none* is
healthy every deployment is tried anyway ("panic mode") rather than failing the request outright.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from aegis.config import DeploymentConfig, Strategy
from aegis.routing.health import HealthRegistry


def _weighted_shuffle(deps: list[DeploymentConfig], rng: random.Random) -> list[DeploymentConfig]:
    return sorted(deps, key=lambda d: rng.random() ** (1.0 / d.weight), reverse=True)


def order_deployments(
    strategy: Strategy,
    deployments: list[DeploymentConfig],
    health: HealthRegistry,
    *,
    rng: random.Random,
    cost: Callable[[DeploymentConfig], float] | None = None,
) -> list[DeploymentConfig]:
    now = time.monotonic()

    def eligible(dep: DeploymentConfig) -> bool:
        h = health.get(dep.key)
        return h.healthy(now) and (dep.max_concurrency is None or h.in_flight < dep.max_concurrency)

    pool = [d for d in deployments if eligible(d)] or list(deployments)
    if len(pool) == 1:
        return pool

    if strategy == "weighted":
        return _weighted_shuffle(pool, rng)
    if strategy == "least-busy":

        def load(d: DeploymentConfig) -> float:
            inflight = health.get(d.key).in_flight
            return inflight / d.max_concurrency if d.max_concurrency else float(inflight)

        return sorted(_weighted_shuffle(pool, rng), key=load)
    if strategy == "least-cost" and cost is not None:
        return sorted(_weighted_shuffle(pool, rng), key=cost)
    if strategy == "least-latency":

        def score(d: DeploymentConfig) -> float:
            h = health.get(d.key)
            return (h.ewma_latency_ms or 0.0) * (1 + h.in_flight)

        a, b = rng.sample(pool, 2)
        first = a if score(a) <= score(b) else b
        rest = sorted((d for d in pool if d is not first), key=score)
        return [first, *rest]
    # priority (default)
    shuffled = _weighted_shuffle(pool, rng)
    return sorted(shuffled, key=lambda d: d.priority)
