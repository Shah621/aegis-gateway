"""The provider interface. Bodies in and out are OpenAI Chat Completions / Embeddings dicts; a provider that
speaks a different protocol translates at this boundary."""

from __future__ import annotations

import email.utils
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from typing import Any

from aegis.config import DeploymentConfig, ProviderConfig
from aegis.core.types import ChatResult, EmbeddingResult, StreamState
from aegis.errors import ProviderError

# gateway-only request fields that must never reach an upstream
GATEWAY_FIELDS = ("aegis",)


class Provider(ABC):
    type: str = "abstract"

    def __init__(self, name: str, config: ProviderConfig) -> None:
        self.name = name
        self.config = config

    @abstractmethod
    async def chat(
        self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float
    ) -> ChatResult: ...

    @abstractmethod
    def chat_stream(
        self, body: dict[str, Any], deployment: DeploymentConfig, state: StreamState, *, timeout: float
    ) -> AsyncIterator[dict[str, Any]]:
        """An async generator of OpenAI ``chat.completion.chunk`` dicts; fills ``state`` as it goes."""

    async def embeddings(
        self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float
    ) -> EmbeddingResult:
        raise ProviderError(f"provider {self.name!r} does not support embeddings", kind="client", status=400)

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release connection pools."""


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """``retry-after-ms`` (OpenAI), ``retry-after`` in seconds or as an HTTP date."""
    value = headers.get("retry-after-ms")
    if value:
        try:
            return max(float(value) / 1000.0, 0.0)
        except ValueError:
            pass
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        parsed = email.utils.parsedate_to_datetime(value) if value else None
        return max(parsed.timestamp() - time.time(), 0.0) if parsed else None


def error_from_status(
    status: int, message: str, *, headers: Mapping[str, str] | None = None, body: dict[str, Any] | None = None
) -> ProviderError:
    """Classify an upstream HTTP error. Deployment-level failures (auth, unknown model, 5xx) are retryable on
    another deployment; malformed requests are the caller's problem and are returned as-is."""
    retry_after = parse_retry_after(headers or {})
    if status == 429:
        return ProviderError(
            message, kind="rate_limit", status=status, retryable=True, retry_after=retry_after, body=body
        )
    if status in (401, 403):
        return ProviderError(message, kind="auth", status=status, retryable=True, body=body)
    if status == 404:
        return ProviderError(message, kind="not_found", status=status, retryable=True, body=body)
    if status in (408, 504):
        return ProviderError(message, kind="timeout", status=status, retryable=True, body=body)
    if status >= 500:
        return ProviderError(
            message, kind="server", status=status, retryable=True, retry_after=retry_after, body=body
        )
    return ProviderError(message, kind="client", status=status, retryable=False, body=body)


def upstream_message(body: Any, fallback: str) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if body.get("message"):
            return str(body["message"])
    return fallback
