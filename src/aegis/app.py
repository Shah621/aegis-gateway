"""Application factory: wires storage, limits, caches, the router and the HTTP API together."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import orjson
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException

from aegis import __version__
from aegis.admin.routes import router as admin_router
from aegis.api.openai_routes import router as openai_router
from aegis.cache.response_cache import MemoryVectorIndex, RedisVectorIndex
from aegis.cache.store import MemoryKV, RedisKV
from aegis.config import GatewayConfig, load_config
from aegis.core.gateway import Gateway, Runtime
from aegis.errors import GatewayError
from aegis.limits.limiter import MemoryLimiter, RedisLimiter
from aegis.limits.service import LimitsService
from aegis.observability import metrics
from aegis.observability.logging import request_id_var, setup_logging
from aegis.observability.tracing import setup_tracing
from aegis.routing.health import HealthRegistry
from aegis.runtime import build_runtime
from aegis.settings import Settings, get_settings
from aegis.storage.db import create_engine, create_schema, migrate, session_factory
from aegis.storage.keys import KeyStore
from aegis.storage.usage import UsageWriter

log = logging.getLogger("aegis")
INVALIDATION_CHANNEL = "aegis:keys:invalidate"


def _error_response(err: GatewayError, request_id: str | None) -> Response:
    headers = dict(err.headers)
    if request_id:
        headers["x-request-id"] = request_id
    return Response(
        orjson.dumps(err.to_body()), status_code=err.status, media_type="application/json", headers=headers
    )


class RequestContextMiddleware:
    """Pure ASGI (no response buffering): request id propagation, in-flight gauge and one access-log line per
    request - measured until the *last* byte, which matters for streams."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")[:128]
        request_id = incoming or f"req_{uuid.uuid4().hex}"
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)
        status = 500
        started = time.perf_counter()

        async def send_with_id(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                if "x-request-id" not in headers:
                    headers.append("x-request-id", request_id)
            await send(message)

        metrics.IN_FLIGHT.inc()
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            metrics.IN_FLIGHT.dec()
            if scope["path"].startswith("/v1/"):
                log.info(
                    "request",
                    extra={
                        "fields": {
                            "method": scope["method"],
                            "path": scope["path"],
                            "status": status,
                            "ms": round((time.perf_counter() - started) * 1000, 2),
                        }
                    },
                )
            request_id_var.reset(token)


def create_app(
    settings: Settings | None = None,
    *,
    config: GatewayConfig | None = None,
    redis: Any = None,
    transports: dict[str, Any] | None = None,
) -> FastAPI:
    """``config``/``redis``/``transports`` are injection points for tests and embedding."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level, settings.log_json)
        if settings.otel_enabled:
            setup_tracing(settings.service_name, settings.otel_endpoint)

        engine = create_engine(settings.database_url)
        if ":memory:" in settings.database_url:
            await create_schema(engine)
        elif settings.migrate_on_startup:
            await migrate(settings.database_url)
        sessions = session_factory(engine)
        keys = KeyStore(sessions, settings.key_pepper.get_secret_value(), settings.key_cache_ttl_s)
        if settings.bootstrap_api_key is not None and await keys.ensure_bootstrap(
            settings.bootstrap_api_key.get_secret_value(), settings.bootstrap_tenant
        ):
            log.info("created the bootstrap API key for tenant %r", settings.bootstrap_tenant)

        client = redis
        owns_redis = False
        if client is None and settings.redis_url:
            import redis.asyncio as aioredis

            client, owns_redis = aioredis.from_url(settings.redis_url), True
        limiter: Any = RedisLimiter(client) if client is not None else MemoryLimiter()
        kv: Any = RedisKV(client) if client is not None else MemoryKV()
        index: Any = RedisVectorIndex(client) if client is not None else MemoryVectorIndex()

        health = HealthRegistry()
        usage = UsageWriter(sessions, settings.usage_flush_interval_s, settings.usage_queue_size)
        await usage.start()
        gateway = Gateway(runtime=None, limits=None, usage=usage)  # type: ignore[arg-type]

        def build(cfg: GatewayConfig) -> Runtime:
            return build_runtime(
                cfg, health=health, kv=kv, index=index, embed_route=gateway.embed_texts, transports=transports
            )

        gateway.runtime = build(config or load_config(settings.config_path))
        gateway.limits = LimitsService(limiter, sessions, lambda: gateway.runtime.config.limits)

        closing: set[asyncio.Task[None]] = set()

        async def close_later(old: Runtime, delay: float) -> None:
            await asyncio.sleep(delay)  # let in-flight requests on the old runtime finish
            for provider in old.providers.values():
                with contextlib.suppress(Exception):
                    await provider.aclose()

        async def reload_config() -> None:
            new_config = load_config(settings.config_path)  # raises on invalid config: nothing changes
            old, gateway.runtime = gateway.runtime, build(new_config)
            task = asyncio.create_task(close_later(old, 120.0))
            closing.add(task)
            task.add_done_callback(closing.discard)
            metrics.CONFIG_RELOADS.labels("ok").inc()
            log.info("gateway config reloaded (%d model groups)", len(new_config.models))

        async def watch() -> None:
            path = settings.config_path
            last = path.stat().st_mtime_ns if path.exists() else 0
            while True:
                await asyncio.sleep(settings.config_reload_interval_s)
                try:
                    current = path.stat().st_mtime_ns
                except FileNotFoundError:
                    continue
                if current != last:
                    last = current
                    try:
                        await reload_config()
                    except Exception as exc:
                        metrics.CONFIG_RELOADS.labels("rejected").inc()
                        log.error("config reload rejected, keeping the running config: %s", exc)

        async def listen_invalidations() -> None:
            pubsub = client.pubsub()
            await pubsub.subscribe(INVALIDATION_CHANNEL)
            async for message in pubsub.listen():
                if message.get("type") == "message":
                    keys.invalidate()

        async def publish_invalidation() -> None:
            if client is not None:
                await client.publish(INVALIDATION_CHANNEL, b"*")

        background: list[asyncio.Task[None]] = []
        if config is None and settings.config_reload_interval_s > 0:
            background.append(asyncio.create_task(watch(), name="aegis-config-watch"))
        if client is not None:
            background.append(asyncio.create_task(listen_invalidations(), name="aegis-key-invalidation"))

        app.state.settings = settings
        app.state.keys = keys
        app.state.sessions = sessions
        app.state.engine = engine
        app.state.limiter = limiter
        app.state.health = health
        app.state.gateway = gateway
        app.state.redis = client
        app.state.usage = usage
        app.state.reload_config = reload_config
        app.state.publish_invalidation = publish_invalidation if client is not None else None
        log.info(
            "aegis-gateway %s ready: %d model groups, redis=%s",
            __version__,
            len(gateway.runtime.config.models),
            client is not None,
        )
        try:
            yield
        finally:
            for task in background:
                task.cancel()
            await usage.stop()
            for provider in gateway.runtime.providers.values():
                with contextlib.suppress(Exception):
                    await provider.aclose()
            if owns_redis:
                await client.aclose()
            await engine.dispose()

    app = FastAPI(
        title="aegis-gateway",
        version=__version__,
        lifespan=lifespan,
        telemetry={"metrics": False, "logs": False},  # tracing only; metrics are Prometheus
    )
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(GatewayError)
    async def gateway_error(request: Request, err: GatewayError) -> Response:
        return _error_response(err, getattr(request.state, "request_id", None))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, err: RequestValidationError) -> Response:
        first = err.errors()[0] if err.errors() else {}
        message = f"{'.'.join(str(p) for p in first.get('loc', []))}: {first.get('msg', 'invalid request')}"
        return _error_response(
            GatewayError(message, status=400, code="invalid_request"),
            getattr(request.state, "request_id", None),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, err: StarletteHTTPException) -> Response:
        gerr = GatewayError(
            str(err.detail),
            status=err.status_code,
            code="not_found" if err.status_code == 404 else "http_error",
        )
        return _error_response(gerr, getattr(request.state, "request_id", None))

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(request: Request) -> Response:
        checks: dict[str, str] = {}
        try:
            async with request.app.state.sessions() as session:
                await session.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except Exception as exc:
            checks["database"] = f"error: {type(exc).__name__}"
        if request.app.state.redis is not None:
            try:
                await request.app.state.redis.ping()
                checks["redis"] = "ok"
            except Exception as exc:
                checks["redis"] = f"error: {type(exc).__name__}"
        ok = all(v == "ok" for v in checks.values())
        return Response(
            orjson.dumps({"status": "ok" if ok else "degraded", "checks": checks}),
            status_code=200 if ok else 503,
            media_type="application/json",
        )

    @app.get("/metrics", include_in_schema=False)
    async def prometheus(request: Request) -> Response:
        for snap in request.app.state.health.snapshot():
            metrics.CIRCUIT.labels(snap["deployment"]).set(
                {"closed": 0, "half_open": 1, "open": 2}[str(snap["state"])]
            )
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(openai_router)
    app.include_router(admin_router)
    return app
