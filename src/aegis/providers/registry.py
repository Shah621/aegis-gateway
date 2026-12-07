"""Instantiate provider clients from the config."""

from __future__ import annotations

from typing import Any

from aegis.config import GatewayConfig
from aegis.providers.anthropic import AnthropicProvider
from aegis.providers.base import Provider
from aegis.providers.mock import MockProvider
from aegis.providers.openai_compat import OpenAICompatProvider


def build_providers(config: GatewayConfig, transports: dict[str, Any] | None = None) -> dict[str, Provider]:
    """``transports`` optionally injects an HTTP transport / client per provider name (tests, in-process mocks)."""
    transports = transports or {}
    providers: dict[str, Provider] = {}
    for name, cfg in config.providers.items():
        if cfg.type == "openai":
            providers[name] = OpenAICompatProvider(name, cfg, transport=transports.get(name))
        elif cfg.type == "anthropic":
            providers[name] = AnthropicProvider(name, cfg, http_client=transports.get(name))
        else:
            providers[name] = MockProvider(name, cfg)
    return providers
