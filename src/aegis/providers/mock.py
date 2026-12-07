"""In-process mock provider (no network): deterministic answers, configurable latency and fault injection."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import orjson

from aegis.config import DeploymentConfig, ProviderConfig
from aegis.core.types import ChatResult, EmbeddingResult, StreamState, Usage
from aegis.mock.generator import embed_text, plan_response, split_text
from aegis.providers.base import Provider, error_from_status


class MockProvider(Provider):
    type = "mock"

    def __init__(self, name: str, config: ProviderConfig) -> None:
        super().__init__(name, config)
        self.settings = config.mock
        self.rng = random.Random(self.settings.seed)
        self.calls = 0

    def _plan(self, body: dict[str, Any]) -> Any:
        self.calls += 1
        s = self.settings
        return plan_response(
            body,
            default_tokens=s.output_tokens,
            error_rate=s.error_rate,
            error_status=s.error_status,
            rng=self.rng,
        )

    async def chat(self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float) -> ChatResult:
        plan = self._plan(body)
        await asyncio.sleep(
            (self.settings.ttft_ms + plan.extra_delay_ms + self.settings.itl_ms * plan.output_tokens) / 1000
        )
        if plan.error_status:
            raise error_from_status(plan.error_status, f"mock failure {plan.error_status}")
        message: dict[str, Any] = {"role": "assistant", "content": plan.text}
        finish = "stop"
        if plan.tool_call:
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            args = orjson.dumps(plan.tool_call["arguments"]).decode()
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": plan.tool_call["name"], "arguments": args},
                    }
                ],
            }
            finish = "tool_calls"
        usage = Usage(input_tokens=plan.prompt_tokens, output_tokens=plan.output_tokens)
        body_out = {
            "id": f"chatcmpl-mock{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": deployment.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
            "usage": usage.to_openai(),
        }
        return ChatResult(
            body=body_out, usage=usage, model=deployment.model, deployment=deployment.key, provider=self.name
        )

    async def chat_stream(
        self, body: dict[str, Any], deployment: DeploymentConfig, state: StreamState, *, timeout: float
    ) -> AsyncIterator[dict[str, Any]]:
        plan = self._plan(body)
        await asyncio.sleep((self.settings.ttft_ms + plan.extra_delay_ms) / 1000)
        if plan.error_status:
            raise error_from_status(plan.error_status, f"mock failure {plan.error_status}")
        chunk_id, created = f"chatcmpl-mock{uuid.uuid4().hex[:16]}", int(time.time())
        state.model, state.response_id = deployment.model, chunk_id

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": deployment.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}],
            }

        yield chunk({"role": "assistant", "content": ""})
        if plan.tool_call:
            args = orjson.dumps(plan.tool_call["arguments"]).decode()
            yield chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": plan.tool_call["name"], "arguments": ""},
                        }
                    ]
                }
            )
            yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": args}}]})
            state.finish_reason = "tool_calls"
        else:
            for piece in split_text(plan.text):
                if self.settings.itl_ms:
                    await asyncio.sleep(self.settings.itl_ms / 1000)
                yield chunk({"content": piece})
            state.finish_reason = "stop"
        state.usage = Usage(input_tokens=plan.prompt_tokens, output_tokens=plan.output_tokens)
        yield chunk({}, state.finish_reason)

    async def embeddings(
        self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float
    ) -> EmbeddingResult:
        await asyncio.sleep(self.settings.ttft_ms / 1000)
        inputs = body.get("input")
        texts = [inputs] if isinstance(inputs, str) else [str(x) for x in inputs or []]
        dims = int(body.get("dimensions") or 64)
        data = [
            {"object": "embedding", "index": i, "embedding": embed_text(t, dims)} for i, t in enumerate(texts)
        ]
        tokens = sum(max(len(t) // 4, 1) for t in texts)
        out = {
            "object": "list",
            "data": data,
            "model": deployment.model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        return EmbeddingResult(
            body=out,
            usage=Usage(input_tokens=tokens),
            model=deployment.model,
            deployment=deployment.key,
            provider=self.name,
        )
