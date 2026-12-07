"""Process-level settings (12-factor: environment variables prefixed ``AEGIS_`` or a ``.env`` file).

Routing, models, pricing, caching and guardrails live in the YAML gateway config (``AEGIS_CONFIG_PATH``), which
is hot-reloadable; these settings cover infrastructure and secrets.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_PEPPER = "aegis-dev-pepper-do-not-use-in-production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AEGIS_", env_file=".env", extra="ignore")

    environment: Literal["dev", "prod"] = "dev"
    config_path: Path = Path("configs/gateway.yaml")
    config_reload_interval_s: float = Field(default=5.0, ge=0)  # 0 disables file watching

    host: str = "0.0.0.0"
    port: int = 8080
    max_request_bytes: int = 8 * 1024 * 1024
    cors_origins: list[str] = Field(default_factory=list)

    database_url: str = "sqlite+aiosqlite:///./aegis.db"
    migrate_on_startup: bool = True  # `aegis serve` migrates once before forking workers, then disables this
    redis_url: str | None = None  # None: in-process limiter/caches (single instance only)

    admin_api_key: SecretStr | None = None  # bearer token for /admin/*; admin API disabled when unset
    key_pepper: SecretStr = SecretStr(DEV_PEPPER)  # HMAC secret for API-key hashes
    bootstrap_api_key: SecretStr | None = None  # created on first start if the key table is empty
    bootstrap_tenant: str = "default"
    key_cache_ttl_s: float = 30.0

    usage_flush_interval_s: float = 1.0
    usage_queue_size: int = 50_000

    log_level: str = "INFO"
    log_json: bool = True
    otel_enabled: bool = False
    otel_endpoint: str | None = None  # OTLP/HTTP base URL, e.g. http://otel-collector:4318
    service_name: str = "aegis-gateway"

    @model_validator(mode="after")
    def _production_guards(self) -> Settings:
        if self.environment == "prod" and self.key_pepper.get_secret_value() == DEV_PEPPER:
            raise ValueError("AEGIS_KEY_PEPPER must be set to a random secret when AEGIS_ENVIRONMENT=prod")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
