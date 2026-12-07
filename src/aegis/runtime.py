"""Build a :class:`~aegis.core.gateway.Runtime` (everything derived from one config version)."""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aegis.cache.embedders import Embedder, HashingEmbedder, Model2VecEmbedder, RouteEmbedder
from aegis.cache.response_cache import ExactCache, SemanticCache, VectorIndex
from aegis.cache.store import KVStore
from aegis.config import EmbedderConfig, GatewayConfig
from aegis.core.gateway import Runtime
from aegis.guardrails.engine import GuardrailEngine
from aegis.providers.registry import build_providers
from aegis.routing.health import HealthRegistry
from aegis.routing.pricing import PriceBook
from aegis.routing.router import Router

log = logging.getLogger("aegis.runtime")


def make_embedder(
    cfg: EmbedderConfig, embed_route: Callable[[str, list[str]], Awaitable[list[list[float]]]] | None
) -> Embedder | None:
    if cfg.type == "hashing":
        return HashingEmbedder(cfg.dimensions)
    if cfg.type == "route":
        if embed_route is None:
            return None
        model = cfg.model
        return RouteEmbedder(lambda texts: embed_route(model, texts))
    if importlib.util.find_spec("model2vec") is None:
        log.warning(
            "semantic cache disabled: install the `semantic` extra (model2vec) or use embedder type `hashing`/`route`"
        )
        return None
    return Model2VecEmbedder(cfg.model)


def build_runtime(
    config: GatewayConfig,
    *,
    health: HealthRegistry,
    kv: KVStore,
    index: VectorIndex,
    embed_route: Callable[[str, list[str]], Awaitable[list[list[float]]]] | None = None,
    transports: dict[str, Any] | None = None,
) -> Runtime:
    providers = build_providers(config, transports)
    router = Router(config, providers, health, PriceBook(config.pricing))
    exact = ExactCache(kv, config.cache.exact) if config.cache.exact.enabled else None
    semantic = None
    if config.cache.semantic.enabled:
        embedder = make_embedder(config.cache.semantic.embedder, embed_route)
        if embedder is not None:
            semantic = SemanticCache(kv, index, embedder, config.cache.semantic)
    for name, provider in config.providers.items():
        if provider.type != "mock" and provider.api_key is None and not provider.base_url:
            log.warning("provider %r has no api_key configured", name)
    return Runtime(config, router, GuardrailEngine(config.guardrails), providers, exact, semantic)
