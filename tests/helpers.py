"""Test harness: a running gateway (lifespan included) behind an in-process HTTP client, with mock upstreams."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anthropic
import httpx
import httpx2
import yaml

from aegis.app import create_app
from aegis.config import GatewayConfig, MockSettings, parse_config
from aegis.mock.server import create_mock_app
from aegis.settings import Settings

KEY = "ag-test-" + "k" * 40
ADMIN = "admin-secret-for-tests"


def config(text_or_dict: str | dict[str, Any]) -> GatewayConfig:
    text = text_or_dict if isinstance(text_or_dict, str) else yaml.safe_dump(text_or_dict)
    return parse_config(text, env={})


def settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": f"sqlite+aiosqlite:///{tmp_path / 'aegis.db'}",
        "bootstrap_api_key": KEY,
        "admin_api_key": ADMIN,
        "config_reload_interval_s": 0,
        "usage_flush_interval_s": 0.05,
        "log_json": False,
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(**values)


def mock_upstream(**mock: Any) -> tuple[Any, httpx.ASGITransport, httpx2.ASGITransport]:
    """One mock server app reachable through both HTTP stacks (httpx for OpenAI-compatible providers, httpx2
    for the Anthropic SDK)."""
    app = create_mock_app(MockSettings(ttft_ms=0, itl_ms=0, **mock))
    return app, httpx.ASGITransport(app=app), httpx2.ASGITransport(app=app)


def anthropic_client(transport: httpx2.ASGITransport) -> anthropic.DefaultAsyncHttpxClient:
    return anthropic.DefaultAsyncHttpxClient(transport=transport)


@asynccontextmanager
async def gateway(
    tmp_path: Path,
    cfg: GatewayConfig,
    *,
    redis: Any = None,
    transports: dict[str, Any] | None = None,
    **overrides: Any,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    app = create_app(settings(tmp_path, **overrides), config=cfg, redis=redis, transports=transports)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://gateway",
            headers={"authorization": f"Bearer {KEY}"},
            timeout=30,
        ) as client:
            yield client, app


def sse(text: str) -> list[Any]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def stream_text(events: list[Any]) -> str:
    return "".join(
        (c["choices"][0]["delta"].get("content") or "")
        for c in events
        if isinstance(c, dict) and c.get("choices")
    )


MOCK_ONLY = """
providers:
  a: {type: mock, mock: {ttft_ms: 0, itl_ms: 0, output_tokens: 8}}
  b: {type: mock, mock: {ttft_ms: 0, itl_ms: 0, output_tokens: 8}}
models:
  - name: m
    aliases: [m-alias]
    deployments: [{provider: a, model: ma, id: a/ma}, {provider: b, model: mb, id: b/mb, priority: 1}]
    retries: 2
  - name: e
    mode: embeddings
    deployments: [{provider: a, model: embed, id: a/embed}]
pricing:
  a/ma: {input: 1.0, output: 2.0}
  b/mb: {input: 1.0, output: 2.0}
"""
