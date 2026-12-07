"""Prometheus metrics. Label sets are bounded (model groups, deployments, providers - never tenants or keys;
per-tenant spend lives in the usage ledger)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

_LAT = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
_OVERHEAD = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25)

REQUESTS = Counter("aegis_requests_total", "Requests handled", ["endpoint", "model", "status", "cache"])
REQUEST_LATENCY = Histogram(
    "aegis_request_duration_seconds", "End-to-end request latency", ["endpoint", "model"], buckets=_LAT
)
TTFT = Histogram(
    "aegis_time_to_first_token_seconds", "Streaming time to first token", ["model"], buckets=_LAT
)
OVERHEAD = Histogram(
    "aegis_gateway_overhead_seconds",
    "Time spent in the gateway itself (total minus upstream time)",
    ["endpoint"],
    buckets=_OVERHEAD,
)
UPSTREAM = Counter(
    "aegis_upstream_attempts_total", "Upstream attempts", ["provider", "deployment", "outcome"]
)
UPSTREAM_LATENCY = Histogram(
    "aegis_upstream_latency_seconds",
    "Upstream attempt latency (to first token when streaming)",
    ["deployment"],
    buckets=_LAT,
)
TOKENS = Counter("aegis_tokens_total", "Tokens processed", ["model", "kind"])
COST = Counter("aegis_cost_usd_total", "Spend in USD", ["model"])
UNPRICED = Counter(
    "aegis_unpriced_requests_total", "Requests served by deployments without a price", ["deployment"]
)
CACHE = Counter("aegis_cache_events_total", "Response cache lookups and stores", ["kind", "result"])
LIMITED = Counter("aegis_rate_limited_total", "Requests rejected by limits", ["scope"])
GUARDRAIL = Counter("aegis_guardrail_events_total", "Guardrail detections and actions", ["guard", "action"])
PII = Counter("aegis_pii_detections_total", "PII entities detected in requests", ["entity"])
FALLBACKS = Counter(
    "aegis_fallbacks_total", "Requests served by a fallback model group", ["from_model", "to_model"]
)
HEDGES = Counter("aegis_hedged_requests_total", "Requests where a hedge request was fired", ["model"])
CIRCUIT = Gauge(
    "aegis_circuit_state", "Circuit breaker state (0 closed, 1 half-open, 2 open)", ["deployment"]
)
IN_FLIGHT = Gauge("aegis_in_flight_requests", "Requests being processed")
USAGE_DROPPED = Counter(
    "aegis_usage_records_dropped_total", "Usage records dropped because the ledger queue was full"
)
CONFIG_RELOADS = Counter("aegis_config_reloads_total", "Gateway config reloads", ["result"])
