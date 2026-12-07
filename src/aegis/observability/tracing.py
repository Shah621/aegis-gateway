"""OpenTelemetry tracing with the GenAI semantic conventions (``gen_ai.*`` attributes).

FastAPI 0.165+ creates the HTTP server span itself once a tracer provider is configured; the gateway adds a
``chat <model>`` span per request and a child span per upstream attempt, so retries, hedges and fallbacks are
visible in the trace.
"""

from __future__ import annotations

import logging
from typing import Any

from opentelemetry import trace

log = logging.getLogger("aegis.tracing")
tracer = trace.get_tracer("aegis-gateway")


def setup_tracing(service_name: str, endpoint: str | None) -> bool:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:  # pragma: no cover
        log.warning("opentelemetry SDK not installed; tracing disabled")
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    exporter = (
        OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces") if endpoint else OTLPSpanExporter()
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return True


def genai_attributes(operation: str, provider: str | None, model: str, **extra: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = {"gen_ai.operation.name": operation, "gen_ai.request.model": model}
    if provider:
        attrs["gen_ai.provider.name"] = provider
    attrs.update({k: v for k, v in extra.items() if v is not None})
    return attrs
