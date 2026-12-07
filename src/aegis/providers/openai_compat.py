"""OpenAI-compatible upstreams over pooled HTTP/1.1 keep-alive connections: OpenAI, Azure OpenAI (v1 API),
vLLM, SGLang, TGI, tachyon-serve, Ollama, Groq, Together, Mistral, Gemini's OpenAI endpoint, ...

The request body is forwarded as-is (unknown fields included), with the model replaced by the deployment's.
Streams always ask for usage (``stream_options.include_usage``) so every request can be metered; the pipeline
strips that final usage chunk again if the client did not ask for it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import orjson

from aegis.config import DeploymentConfig, ProviderConfig
from aegis.core.sse import iter_sse
from aegis.core.types import ChatResult, EmbeddingResult, StreamState, Usage
from aegis.errors import ProviderError
from aegis.providers.base import GATEWAY_FIELDS, Provider, error_from_status, upstream_message


class OpenAICompatProvider(Provider):
    type = "openai"

    def __init__(
        self, name: str, config: ProviderConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        super().__init__(name, config)
        headers = dict(config.headers)
        if config.api_key is not None:
            key = config.api_key.get_secret_value()
            if config.api_key_header.lower() == "authorization":
                headers["Authorization"] = f"Bearer {key}"
            else:
                headers[config.api_key_header] = key
        base = (config.base_url or "https://api.openai.com/v1").rstrip("/") + "/"
        self.client = httpx.AsyncClient(
            base_url=base,
            headers=headers,
            timeout=httpx.Timeout(config.timeout_s, connect=config.connect_timeout_s),
            limits=httpx.Limits(
                max_connections=config.max_connections, max_keepalive_connections=config.max_connections
            ),
            transport=transport,
        )

    @staticmethod
    def _payload(body: dict[str, Any], deployment: DeploymentConfig, **overrides: Any) -> dict[str, Any]:
        payload = {k: v for k, v in body.items() if k not in GATEWAY_FIELDS}
        payload["model"] = deployment.model
        if deployment.max_output_tokens:
            for key in ("max_completion_tokens", "max_tokens"):
                if isinstance(payload.get(key), int):
                    payload[key] = min(payload[key], deployment.max_output_tokens)
        payload.update(overrides)
        return payload

    async def _raise_for(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        await response.aread()
        try:
            data = response.json()
        except ValueError:
            data = None
        message = upstream_message(data, response.text[:500] or response.reason_phrase)
        raise error_from_status(response.status_code, message, headers=response.headers, body=data)

    async def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        try:
            response = await self.client.post(
                path,
                content=orjson.dumps(payload),
                headers={"content-type": "application/json"},
                timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{type(exc).__name__}", kind="timeout", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}", kind="connection", retryable=True) from exc
        await self._raise_for(response)
        try:
            data: dict[str, Any] = response.json()
        except ValueError as exc:
            raise ProviderError(
                "upstream returned invalid JSON", kind="server", status=response.status_code, retryable=True
            ) from exc
        return data

    async def chat(self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float) -> ChatResult:
        payload = self._payload(body, deployment, stream=False)
        payload.pop("stream_options", None)
        data = await self._post("chat/completions", payload, timeout)
        return ChatResult(
            body=data,
            usage=Usage.from_openai(data.get("usage")),
            model=str(data.get("model") or deployment.model),
            deployment=deployment.key,
            provider=self.name,
        )

    async def chat_stream(
        self, body: dict[str, Any], deployment: DeploymentConfig, state: StreamState, *, timeout: float
    ) -> AsyncIterator[dict[str, Any]]:
        payload = self._payload(body, deployment, stream=True, stream_options={"include_usage": True})
        request = self.client.build_request(
            "POST",
            "chat/completions",
            content=orjson.dumps(payload),
            headers={"content-type": "application/json"},
            timeout=timeout,
        )
        try:
            response = await self.client.send(request, stream=True)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{type(exc).__name__}", kind="timeout", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}", kind="connection", retryable=True) from exc
        try:
            await self._raise_for(response)
            state.model = deployment.model
            async for _event, data in iter_sse(response.aiter_lines()):
                if data.strip() == "[DONE]":
                    break
                chunk = orjson.loads(data)
                if isinstance(chunk, dict) and chunk.get("error"):
                    raise ProviderError(
                        upstream_message(chunk, "stream error"), kind="stream", retryable=True
                    )
                state.model = str(chunk.get("model") or state.model)
                state.response_id = state.response_id or chunk.get("id")
                if chunk.get("usage"):
                    state.usage = Usage.from_openai(chunk["usage"])
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        state.finish_reason = choice["finish_reason"]
                yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{type(exc).__name__} while streaming", kind="timeout", retryable=True
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                f"{type(exc).__name__} while streaming: {exc}", kind="stream", retryable=True
            ) from exc
        finally:
            await response.aclose()

    async def embeddings(
        self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float
    ) -> EmbeddingResult:
        data = await self._post("embeddings", self._payload(body, deployment), timeout)
        usage = data.get("usage") or {}
        tokens = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
        return EmbeddingResult(
            body=data,
            usage=Usage(input_tokens=tokens),
            model=str(data.get("model") or deployment.model),
            deployment=deployment.key,
            provider=self.name,
        )

    async def aclose(self) -> None:
        await self.client.aclose()
