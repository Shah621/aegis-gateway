"""The gateway configuration (YAML): providers, model groups (virtual models) with their deployments and routing
policy, pricing, caching, guardrails and default limits.

``${VAR}`` / ``${VAR:-default}`` in any string value is replaced from the environment, so secrets never live in
the file. The file is validated as a whole (dangling provider/fallback references, duplicate names) and can be
hot-reloaded: a new config replaces the running one only if it validates.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MockSettings(_Model):
    """Knobs of the built-in mock provider (tests, demos, load tests)."""

    ttft_ms: float = 20.0
    itl_ms: float = 2.0
    output_tokens: int = 24
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    error_status: int = 503
    seed: int | None = None


class ProviderConfig(_Model):
    type: Literal["openai", "anthropic", "mock"]
    base_url: str | None = None
    api_key: SecretStr | None = None
    api_key_header: str = "Authorization"  # e.g. "api-key" for Azure OpenAI
    headers: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = 600.0
    connect_timeout_s: float = 10.0
    max_connections: int = 256
    mock: MockSettings = Field(default_factory=MockSettings)

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_key_is_none(cls, value: Any) -> Any:
        return None if value in ("", None) else value


class DeploymentConfig(_Model):
    provider: str
    model: str  # the provider's model id
    id: str | None = None  # defaults to "<provider>/<model>"
    weight: float = Field(default=1.0, gt=0)
    priority: int = 0  # lower is preferred (strategy "priority")
    max_concurrency: int | None = Field(default=None, gt=0)  # per gateway instance
    max_output_tokens: int | None = Field(default=None, gt=0)
    refusal_fallback: Literal["auto", "default", "off"] = "auto"  # Anthropic server-side refusal fallback
    price: str | None = None  # pricing key override

    @property
    def key(self) -> str:
        return self.id or f"{self.provider}/{self.model}"


Strategy = Literal["priority", "weighted", "least-latency", "least-cost", "least-busy"]


class ModelGroupConfig(_Model):
    name: str
    aliases: list[str] = Field(default_factory=list)
    mode: Literal["chat", "embeddings"] = "chat"
    description: str = ""
    strategy: Strategy = "priority"
    deployments: list[DeploymentConfig] = Field(min_length=1)
    fallbacks: list[str] = Field(default_factory=list)  # other model groups, tried in order when all fail
    retries: int = Field(default=2, ge=0, le=10)  # extra attempts within the group
    timeout_s: float = Field(default=600.0, gt=0)  # whole-request deadline
    ttft_timeout_s: float | None = Field(default=None, gt=0)  # per attempt, streaming: first chunk deadline
    hedge_after_ms: float | None = Field(default=None, gt=0)  # race a second deployment after this delay
    semantic_cache: bool = False


class PriceConfig(_Model):
    """USD per million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_read: float | None = Field(default=None, ge=0)  # default 0.1 x input
    cache_write: float | None = Field(default=None, ge=0)  # 5-minute TTL writes; default 1.25 x input
    cache_write_1h: float | None = Field(default=None, ge=0)  # default 2 x input
    long_context_threshold: int | None = None  # prompt tokens above which the long-context rates apply
    long_input: float | None = None
    long_output: float | None = None


class ExactCacheConfig(_Model):
    enabled: bool = True
    mode: Literal["deterministic", "always", "opt-in"] = "deterministic"
    ttl_s: int = 3600
    max_entry_bytes: int = 512 * 1024


class EmbedderConfig(_Model):
    type: Literal["model2vec", "hashing", "route"] = "model2vec"
    model: str = "minishlab/potion-base-8M"  # model2vec model id, or a model group name for type "route"
    dimensions: int = 256  # hashing embedder only


class SemanticCacheConfig(_Model):
    enabled: bool = False
    threshold: float = Field(default=0.95, gt=0, le=1)  # cosine similarity
    ttl_s: int = 86_400
    max_entries_per_namespace: int = 50_000
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)


class CacheConfig(_Model):
    exact: ExactCacheConfig = Field(default_factory=ExactCacheConfig)
    semantic: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)


PiiEntity = Literal[
    "email",
    "phone",
    "credit_card",
    "iban",
    "us_ssn",
    "ip_address",
    "aws_access_key",
    "api_key",
    "jwt",
    "private_key",
]


def _yaml_off(value: Any) -> Any:
    """YAML 1.1 reads an unquoted ``off`` as ``false``."""
    return "off" if value is False else value


class PiiConfig(_Model):
    mode: Literal["off", "log", "redact", "pseudonymize", "block"] = "off"
    _off = field_validator("mode", mode="before")(_yaml_off)
    entities: list[PiiEntity] | None = None  # None = all
    scan_output: bool = True  # redact PII/secrets in model output (pseudonyms are restored instead)


class JudgeConfig(_Model):
    """LLM-as-guard: a (cheap) model group classifies the input concurrently with the main request."""

    model: str
    threshold: float = Field(default=0.5, ge=0, le=1)
    timeout_s: float = 5.0
    fail_open: bool = True


_DEFAULT_ROLES: tuple[Literal["user", "tool", "system", "assistant"], ...] = ("user", "tool")


class InjectionConfig(_Model):
    mode: Literal["off", "flag", "block"] = "flag"
    _off = field_validator("mode", mode="before")(_yaml_off)
    threshold: float = Field(default=0.75, ge=0, le=1)
    roles: list[Literal["user", "tool", "system", "assistant"]] = Field(
        default_factory=lambda: list(_DEFAULT_ROLES)
    )
    judge: JudgeConfig | None = None


class GuardrailsConfig(_Model):
    pii: PiiConfig = Field(default_factory=PiiConfig)
    injection: InjectionConfig = Field(default_factory=InjectionConfig)
    max_input_tokens: int | None = Field(default=None, gt=0)
    blocked_terms: list[str] = Field(default_factory=list)


class LimitsConfig(_Model):
    """Defaults for keys/tenants without explicit limits (None = unlimited)."""

    default_key_rpm: int | None = Field(default=None, gt=0)
    default_key_tpm: int | None = Field(default=None, gt=0)
    default_max_output_tokens: int = Field(default=4096, gt=0)  # assumed for TPM/budget reservations


class GatewayConfig(_Model):
    # at least one of each: an empty or truncated file must never hot-reload into an empty routing table
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    models: list[ModelGroupConfig] = Field(min_length=1)
    pricing: dict[str, PriceConfig] = Field(default_factory=dict)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)

    @model_validator(mode="after")
    def _check_references(self) -> GatewayConfig:
        names: set[str] = set()
        for group in self.models:
            for name in (group.name, *group.aliases):
                if name in names:
                    raise ValueError(f"duplicate model name or alias {name!r}")
                names.add(name)
        dep_ids: set[str] = set()
        for group in self.models:
            for dep in group.deployments:
                if dep.provider not in self.providers:
                    raise ValueError(f"model {group.name!r}: unknown provider {dep.provider!r}")
                provider = self.providers[dep.provider]
                if group.mode == "embeddings" and provider.type == "anthropic":
                    raise ValueError(f"model {group.name!r}: the anthropic provider has no embeddings API")
                if dep.key in dep_ids:
                    raise ValueError(f"duplicate deployment id {dep.key!r} (set a unique `id`)")
                dep_ids.add(dep.key)
            for fallback in group.fallbacks:
                if fallback not in names:
                    raise ValueError(f"model {group.name!r}: unknown fallback {fallback!r}")
        judge = self.guardrails.injection.judge
        if judge is not None and judge.model not in names:
            raise ValueError(f"guardrails.injection.judge: unknown model {judge.model!r}")
        embedder = self.cache.semantic.embedder
        if self.cache.semantic.enabled and embedder.type == "route" and embedder.model not in names:
            raise ValueError(f"cache.semantic.embedder: unknown model {embedder.model!r}")
        return self


def interpolate_env(value: Any, env: dict[str, str] | None = None) -> Any:
    """Recursively expand ``${VAR}`` / ``${VAR:-default}`` in strings."""
    env = dict(os.environ) if env is None else env
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: env.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, list):
        return [interpolate_env(v, env) for v in value]
    if isinstance(value, dict):
        return {k: interpolate_env(v, env) for k, v in value.items()}
    return value


def parse_config(text: str, env: dict[str, str] | None = None) -> GatewayConfig:
    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise ValueError("the gateway config must be a YAML mapping")
    return GatewayConfig.model_validate(interpolate_env(raw, env))


def load_config(path: str | Path, env: dict[str, str] | None = None) -> GatewayConfig:
    return parse_config(Path(path).read_text(encoding="utf-8"), env)
