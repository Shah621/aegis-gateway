"""A protocol-faithful mock LLM server: OpenAI Chat Completions / Embeddings AND the Anthropic Messages API
(including its SSE event sequence, tool use, refusals and error envelopes).

Uses: offline demos (``docker compose`` runs it as the "upstream"), load tests (k6 measures pure gateway
overhead against a predictable upstream), and the test suite, which drives the *real* OpenAI HTTP adapter and
the *real* Anthropic SDK against it in-process. Like API version 2026-10-21, ``/v1/messages`` rejects
``temperature`` / ``top_p`` / ``top_k`` - which proves the gateway's translation drops them.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from aegis.config import MockSettings
from aegis.core.sse import DONE, encode_event
from aegis.mock.generator import MockPlan, embed_text, plan_response, split_text

_ANTHROPIC_ERRORS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
    500: "api_error",
    503: "api_error",
    529: "overloaded_error",
}


def _anthropic_to_openai(body: dict[str, Any]) -> dict[str, Any]:
    """Enough of a translation to reuse the shared planner."""
    messages = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(
                str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text"
            )
        messages.append({"role": message.get("role"), "content": content or ""})
    tools = [{"type": "function", "function": {"name": t.get("name")}} for t in body.get("tools") or []]
    choice = (body.get("tool_choice") or {}).get("type")
    return {
        "messages": messages,
        "tools": tools,
        "tool_choice": "required" if choice in ("any", "tool") else "auto",
        "max_tokens": body.get("max_tokens"),
    }


def create_mock_app(settings: MockSettings | None = None) -> FastAPI:
    settings = settings or MockSettings()
    rng = random.Random(settings.seed)
    app = FastAPI(title="aegis mock LLM", docs_url=None, redoc_url=None)
    app.state.requests = []  # recorded request bodies (tests assert on translations)

    def plan(body: dict[str, Any]) -> MockPlan:
        return plan_response(
            body,
            default_tokens=settings.output_tokens,
            error_rate=settings.error_rate,
            error_status=settings.error_status,
            rng=rng,
        )

    async def wait(ms: float) -> None:
        if ms > 0:
            await asyncio.sleep(ms / 1000)

    # ---------------------------------------------------------------------------------------- OpenAI
    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        body = await request.json()
        app.state.requests.append(("openai", body))
        p = plan(body)
        await wait(settings.ttft_ms + p.extra_delay_ms)
        if p.error_status:
            headers = {"retry-after": "1"} if p.error_status == 429 else {}
            return JSONResponse(
                {"error": {"message": f"mock failure {p.error_status}", "type": "server_error"}},
                p.error_status,
                headers,
            )
        model, cid, created = body.get("model", "mock"), f"chatcmpl-{uuid.uuid4().hex[:20]}", int(time.time())
        usage = {
            "prompt_tokens": p.prompt_tokens + p.cached_tokens,
            "completion_tokens": p.output_tokens,
            "total_tokens": p.prompt_tokens + p.cached_tokens + p.output_tokens,
            "prompt_tokens_details": {"cached_tokens": p.cached_tokens},
        }
        if not body.get("stream"):
            message: dict[str, Any] = {"role": "assistant", "content": p.text}
            finish = "stop"
            if p.tool_call:
                args = json.dumps(p.tool_call["arguments"])
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_mock",
                            "type": "function",
                            "function": {"name": p.tool_call["name"], "arguments": args},
                        }
                    ],
                }
                finish = "tool_calls"
            return JSONResponse(
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage,
                }
            )

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def events() -> AsyncIterator[bytes]:
            def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
                return encode_event(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                )

            yield chunk({"role": "assistant", "content": ""})
            if p.tool_call:
                args = json.dumps(p.tool_call["arguments"])
                yield chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_mock",
                                "type": "function",
                                "function": {"name": p.tool_call["name"], "arguments": ""},
                            }
                        ]
                    }
                )
                yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": args}}]})
                finish = "tool_calls"
            else:
                for i, piece in enumerate(split_text(p.text)):
                    if p.stream_error and i == 3:
                        yield encode_event(
                            {"error": {"message": "mock stream failure", "type": "server_error"}}
                        )
                        return
                    await wait(settings.itl_ms)
                    yield chunk({"content": piece})
                finish = "stop"
            yield chunk({}, finish)
            if include_usage:
                yield encode_event(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": usage,
                    }
                )
            yield DONE

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Response:
        body = await request.json()
        app.state.requests.append(("openai-embeddings", body))
        await wait(settings.ttft_ms)
        inputs = body.get("input")
        texts = [inputs] if isinstance(inputs, str) else [str(x) for x in inputs or []]
        dims = int(body.get("dimensions") or 64)
        tokens = sum(max(len(t) // 4, 1) for t in texts)
        return JSONResponse(
            {
                "object": "list",
                "model": body.get("model", "mock-embed"),
                "data": [
                    {"object": "embedding", "index": i, "embedding": embed_text(t, dims)}
                    for i, t in enumerate(texts)
                ],
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            }
        )

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "mock-1", "object": "model", "owned_by": "mock"}]}

    # ---------------------------------------------------------------------------------------- Anthropic
    def anthropic_error(status: int, message: str) -> JSONResponse:
        kind = _ANTHROPIC_ERRORS.get(status, "api_error")
        headers = {"retry-after": "1"} if status == 429 else {}
        return JSONResponse({"type": "error", "error": {"type": kind, "message": message}}, status, headers)

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        body = await request.json()
        app.state.requests.append(("anthropic", body))
        for banned in ("temperature", "top_p", "top_k"):
            if banned in body:
                return anthropic_error(400, f"{banned}: Extra inputs are not permitted")
        if not isinstance(body.get("max_tokens"), int) or not body.get("messages"):
            return anthropic_error(400, "max_tokens and messages are required")
        p = plan(_anthropic_to_openai(body))
        await wait(settings.ttft_ms + p.extra_delay_ms)
        if p.error_status:
            return anthropic_error(p.error_status, f"mock failure {p.error_status}")
        msg_id, model = f"msg_{uuid.uuid4().hex[:24]}", body.get("model", "claude-mock")
        stop_reason = "refusal" if p.refusal else ("tool_use" if p.tool_call else "end_turn")
        usage = {
            "input_tokens": p.prompt_tokens,
            "output_tokens": 0 if p.refusal else p.output_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": p.cached_tokens,
        }
        if p.refusal:
            content: list[dict[str, Any]] = []
        elif p.tool_call:
            content = [
                {
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex[:20]}",
                    "name": p.tool_call["name"],
                    "input": p.tool_call["arguments"],
                }
            ]
        else:
            content = [{"type": "text", "text": p.text}]
        stop_details = (
            {"type": "refusal", "category": "cyber", "explanation": "mock refusal"} if p.refusal else None
        )

        if not body.get("stream"):
            return JSONResponse(
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": content,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "stop_details": stop_details,
                    "usage": usage,
                }
            )

        async def events() -> AsyncIterator[bytes]:
            start_usage = {**usage, "output_tokens": 1}
            yield encode_event(
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": start_usage,
                    },
                },
                "message_start",
            )
            for index, block in enumerate(content):
                if block["type"] == "text":
                    yield encode_event(
                        {
                            "type": "content_block_start",
                            "index": index,
                            "content_block": {"type": "text", "text": ""},
                        },
                        "content_block_start",
                    )
                    yield encode_event({"type": "ping"}, "ping")
                    for i, piece in enumerate(split_text(block["text"])):
                        if p.stream_error and i == 3:
                            yield encode_event(
                                {
                                    "type": "error",
                                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                                },
                                "error",
                            )
                            return
                        await wait(settings.itl_ms)
                        yield encode_event(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {"type": "text_delta", "text": piece},
                            },
                            "content_block_delta",
                        )
                else:
                    start = {**block, "input": {}}
                    yield encode_event(
                        {"type": "content_block_start", "index": index, "content_block": start},
                        "content_block_start",
                    )
                    payload = json.dumps(block["input"])
                    for cut in range(0, len(payload), 8):
                        yield encode_event(
                            {
                                "type": "content_block_delta",
                                "index": index,
                                "delta": {"type": "input_json_delta", "partial_json": payload[cut : cut + 8]},
                            },
                            "content_block_delta",
                        )
                yield encode_event({"type": "content_block_stop", "index": index}, "content_block_stop")
            yield encode_event(
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": None,
                        "stop_details": stop_details,
                    },
                    "usage": {"output_tokens": usage["output_tokens"]},
                },
                "message_delta",
            )
            yield encode_event({"type": "message_stop"}, "message_stop")

        return StreamingResponse(events(), media_type="text/event-stream")

    return app
