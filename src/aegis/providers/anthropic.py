"""Anthropic Messages API behind the OpenAI Chat Completions schema, via the official ``anthropic`` SDK.

Request translation (OpenAI -> Messages):
* leading ``system``/``developer`` messages -> top-level ``system``; later ones become mid-conversation system
  messages on models that support them (in valid positions), otherwise they are folded into ``system``;
* ``tool`` messages -> ``tool_result`` blocks, consecutive results merged into ONE user turn (parallel tool use);
* images (data or http URLs) and PDF ``file`` parts -> ``image`` / ``document`` blocks;
* ``tools`` -> ``input_schema`` tools (``strict`` kept; non-strict tools stream their input eagerly);
* ``tool_choice`` -> auto/none/any/tool. Models that reject forced tool choice (Opus 5.5, Sonnet 5.5, Fable 5.1+)
  get ``auto`` plus an explicit operator instruction instead of a 400;
* ``response_format: json_schema`` -> ``output_config.format``; ``reasoning_effort`` -> ``output_config.effort``;
* ``stop`` -> ``stop_sequences``; ``user`` -> ``metadata.user_id``;
* ``temperature`` / ``top_p`` / ``top_k`` are dropped: API version 2026-10-21 (anthropic SDK >= 2.0) rejects
  them on every model. Dropped parameters are reported to the client in ``x-aegis-dropped-params``.

Responses (and stream events) are translated back; ``thinking`` / ``fallback`` blocks are not part of the
OpenAI schema and are omitted. Usage maps cache reads/writes onto ``prompt_tokens_details``. On models that
support it, Anthropic's server-side refusal fallback (``fallbacks: "default"``) is enabled unless the
deployment sets ``refusal_fallback: off``.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

import anthropic
import orjson

from aegis.config import DeploymentConfig, ProviderConfig
from aegis.core.tokens import requested_output_tokens
from aegis.core.types import ChatResult, StreamState, Usage
from aegis.errors import InvalidRequestError, ProviderError
from aegis.providers.base import Provider, error_from_status, parse_retry_after

FALLBACK_BETA = "server-side-fallback-2026-07-01"

# capability tables (exact first-party model ids)
NO_FORCED_TOOL_CHOICE = frozenset(
    {
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    }
)
MID_CONVERSATION_SYSTEM = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    }
)
REFUSAL_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)

DEFAULT_MAX_TOKENS = 16_000  # non-streaming (keeps responses under HTTP timeouts)
DEFAULT_MAX_TOKENS_STREAM = 64_000
_EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
_DROPPED = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "service_tier",
    "store",
    "prediction",
    "modalities",
)
_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


# ------------------------------------------------------------------------------------------- request translation
def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in ("text", "input_text", "refusal"):
            parts.append(str(part.get("text") or part.get("refusal") or ""))
    return "".join(parts)


def _data_url(url: str) -> tuple[str, str] | None:
    if not url.startswith("data:") or ";base64," not in url:
        return None
    header, data = url[5:].split(";base64,", 1)
    return header or "application/octet-stream", data


def _user_content(content: Any) -> str | list[dict[str, Any]]:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    blocks: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "input_text"):
            blocks.append({"type": "text", "text": str(part.get("text", ""))})
        elif kind == "image_url":
            url = str((part.get("image_url") or {}).get("url", ""))
            decoded = _data_url(url)
            source: dict[str, Any] = (
                {"type": "base64", "media_type": decoded[0], "data": decoded[1]}
                if decoded
                else {"type": "url", "url": url}
            )
            blocks.append({"type": "image", "source": source})
        elif kind == "file":
            file = part.get("file") or {}
            decoded = _data_url(str(file.get("file_data", "")))
            if decoded is None or decoded[0] != "application/pdf":
                raise InvalidRequestError(
                    "only base64 PDF files are supported for Anthropic models", param="messages"
                )
            blocks.append(
                {
                    "type": "document",
                    "source": {"type": "base64", "media_type": decoded[0], "data": decoded[1]},
                }
            )
        else:
            raise InvalidRequestError(
                f"content part type {kind!r} is not supported for Anthropic models", param="messages"
            )
    return blocks


def _tool_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = orjson.loads(arguments or "{}")
    except orjson.JSONDecodeError as exc:
        raise InvalidRequestError(
            "tool_calls[].function.arguments must be a JSON object", param="messages"
        ) from exc
    if not isinstance(parsed, dict):
        raise InvalidRequestError("tool_calls[].function.arguments must be a JSON object", param="messages")
    return parsed


def _messages(body: dict[str, Any], model: str) -> tuple[list[str], list[dict[str, Any]]]:
    system: list[str] = []
    out: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    started = False

    def flush() -> None:
        if tool_results:
            out.append({"role": "user", "content": list(tool_results)})
            tool_results.clear()

    for message in body.get("messages") or []:
        role = message.get("role")
        if role in ("system", "developer"):
            text = _text_of(message.get("content"))
            if started:
                flush()
                out.append({"role": "system", "content": text})
            else:
                system.append(text)
            continue
        started = True
        if role == "tool":
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": str(message.get("tool_call_id") or ""),
                    "content": _text_of(message.get("content")),
                }
            )
            continue
        flush()
        if role == "user":
            out.append({"role": "user", "content": _user_content(message.get("content"))})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = _text_of(message.get("content"))
            if text:
                blocks.append({"type": "text", "text": text})
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id"),
                        "name": fn.get("name"),
                        "input": _tool_input(fn.get("arguments")),
                    }
                )
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        else:
            raise InvalidRequestError(f"unsupported message role {role!r}", param="messages")
    flush()

    # a mid-conversation system message must follow a user turn and be last or followed by an assistant turn
    final: list[dict[str, Any]] = []
    for i, msg in enumerate(out):
        if msg["role"] == "system":
            prev_ok = bool(final) and final[-1]["role"] == "user"
            next_ok = i == len(out) - 1 or out[i + 1]["role"] == "assistant"
            if not (model in MID_CONVERSATION_SYSTEM and prev_ok and next_ok):
                system.append(msg["content"])
                continue
        final.append(msg)
    if not final or final[0]["role"] != "user":
        raise InvalidRequestError("the conversation must start with a user message", param="messages")
    return system, final


def to_anthropic_params(
    body: dict[str, Any], deployment: DeploymentConfig
) -> tuple[dict[str, Any], list[str]]:
    """Translate an OpenAI chat request into ``messages.create`` keyword arguments (+ dropped parameter names)."""
    model = deployment.model
    stream = bool(body.get("stream"))
    if int(body.get("n") or 1) != 1:
        raise InvalidRequestError("n > 1 is not supported for Anthropic models", param="n")
    if body.get("audio") or "audio" in (body.get("modalities") or []):
        raise InvalidRequestError("audio output is not supported for Anthropic models", param="modalities")
    dropped = [name for name in _DROPPED if body.get(name) is not None]
    system, messages = _messages(body, model)

    default_max = DEFAULT_MAX_TOKENS_STREAM if stream else DEFAULT_MAX_TOKENS
    max_tokens = requested_output_tokens(body, default_max)
    if deployment.max_output_tokens:
        max_tokens = min(max_tokens, deployment.max_output_tokens)
    params: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}

    tools = []
    for tool in body.get("tools") or []:
        if tool.get("type") != "function":
            raise InvalidRequestError("only function tools are supported", param="tools")
        fn = tool.get("function") or {}
        spec: dict[str, Any] = {
            "name": fn.get("name"),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        if fn.get("description"):
            spec["description"] = fn["description"]
        if fn.get("strict"):
            spec["strict"] = True
        elif stream:
            spec["eager_input_streaming"] = True  # tool arguments stream as they are generated
        tools.append(spec)
    if tools:
        params["tools"] = tools

    choice = body.get("tool_choice")
    forced: str | None = None
    tool_choice: dict[str, Any] | None = None
    if choice == "none":
        tool_choice = {"type": "none"}
    elif choice == "required":
        forced = ""
    elif isinstance(choice, dict) and choice.get("type") == "function":
        forced = str((choice.get("function") or {}).get("name") or "")
        if not forced:
            raise InvalidRequestError("tool_choice.function.name is required", param="tool_choice")
    if forced is not None and tools:
        if model in NO_FORCED_TOOL_CHOICE:
            tool_choice = {"type": "auto"}
            instruction = (
                f"Respond by calling the `{forced}` tool."
                if forced
                else "Respond by calling one of the provided tools."
            )
            if model in MID_CONVERSATION_SYSTEM and messages[-1]["role"] == "user":
                messages.append({"role": "system", "content": instruction})
            else:
                system.append(instruction)
            dropped.append("tool_choice")
        else:
            tool_choice = {"type": "tool", "name": forced} if forced else {"type": "any"}
    if tools and body.get("parallel_tool_calls") is False:
        tool_choice = tool_choice or {"type": "auto"}
        if tool_choice["type"] != "none":
            tool_choice["disable_parallel_tool_use"] = True
    if tool_choice is not None and tools:
        params["tool_choice"] = tool_choice

    output_config: dict[str, Any] = {}
    effort = body.get("reasoning_effort")
    if effort is not None:
        if effort in _EFFORT:
            output_config["effort"] = _EFFORT[effort]
        else:
            dropped.append("reasoning_effort")
    fmt = body.get("response_format") or {}
    if fmt.get("type") == "json_schema":
        schema = (fmt.get("json_schema") or {}).get("schema")
        if not isinstance(schema, dict):
            raise InvalidRequestError(
                "response_format.json_schema.schema is required", param="response_format"
            )
        output_config["format"] = {"type": "json_schema", "schema": schema}
    elif fmt.get("type") == "json_object":
        system.append("Respond with a single valid JSON object and nothing else.")
    if output_config:
        params["output_config"] = output_config

    stop = body.get("stop")
    if stop:
        params["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    user = body.get("safety_identifier") or body.get("user")
    if user:
        params["metadata"] = {"user_id": str(user)}
    if system:
        params["system"] = "\n\n".join(s for s in system if s)
    return params, dropped


def use_refusal_fallback(deployment: DeploymentConfig) -> bool:
    if deployment.refusal_fallback == "off":
        return False
    return deployment.refusal_fallback == "default" or deployment.model in REFUSAL_FALLBACK_MODELS


# ------------------------------------------------------------------------------------------ response translation
def usage_from_anthropic(usage: Any) -> Usage:
    if usage is None:
        return Usage()
    cache_write_5m = cache_write_1h = 0
    breakdown = getattr(usage, "cache_creation", None)
    total_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
    if breakdown is not None:
        cache_write_5m = int(getattr(breakdown, "ephemeral_5m_input_tokens", 0) or 0)
        cache_write_1h = int(getattr(breakdown, "ephemeral_1h_input_tokens", 0) or 0)
        cache_write_5m += max(total_write - cache_write_5m - cache_write_1h, 0)
    else:
        cache_write_5m = total_write
    details = getattr(usage, "output_tokens_details", None)
    return Usage(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        cache_write_tokens=cache_write_5m,
        cache_write_1h_tokens=cache_write_1h,
        reasoning_tokens=int(getattr(details, "thinking_tokens", 0) or 0) if details is not None else 0,
    )


def finish_reason(stop_reason: str | None) -> str | None:
    return _FINISH.get(stop_reason, "stop") if stop_reason else None


def to_openai_response(message: Any) -> tuple[dict[str, Any], Usage]:
    text: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in message.content or []:
        if block.type == "text":
            text.append(block.text)
        elif block.type == "tool_use":
            arguments = orjson.dumps(block.input).decode()
            tool_calls.append(
                {"id": block.id, "type": "function", "function": {"name": block.name, "arguments": arguments}}
            )
    out_message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text) if text or not tool_calls else None,
    }
    if tool_calls:
        out_message["tool_calls"] = tool_calls
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        out_message["refusal"] = (
            getattr(details, "explanation", None) if details else None
        ) or "The model declined to respond."
    usage = usage_from_anthropic(message.usage)
    body = {
        "id": f"chatcmpl-{message.id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": message.model,
        "choices": [
            {
                "index": 0,
                "message": out_message,
                "finish_reason": finish_reason(message.stop_reason),
                "logprobs": None,
            }
        ],
        "usage": usage.to_openai(),
    }
    return body, usage


def map_sdk_error(exc: Exception) -> ProviderError:
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError("request timed out", kind="timeout", retryable=True)
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError(f"connection error: {exc}", kind="connection", retryable=True)
    if isinstance(exc, anthropic.APIStatusError):
        body = exc.body if isinstance(exc.body, dict) else None
        message = str(getattr(exc, "message", "") or exc)
        status = exc.status_code
        if status == 200:  # error event in the middle of a stream (e.g. overloaded)
            return ProviderError(message, kind="stream", retryable=True, body=body)
        err = error_from_status(status, message, headers=exc.response.headers, body=body)
        if err.retry_after is None:
            err.retry_after = parse_retry_after(exc.response.headers)
        return err
    return ProviderError(f"{type(exc).__name__}: {exc}", kind="server", retryable=True)


# ------------------------------------------------------------------------------------------------ provider
class AnthropicProvider(Provider):
    type = "anthropic"

    def __init__(
        self, name: str, config: ProviderConfig, http_client: anthropic.DefaultAsyncHttpxClient | None = None
    ) -> None:
        super().__init__(name, config)
        kwargs: dict[str, Any] = {
            "max_retries": 0,  # the gateway owns retries, fallbacks and deadlines
            "timeout": anthropic.Timeout(config.timeout_s, connect=config.connect_timeout_s),
            "default_headers": dict(config.headers),
        }
        if config.api_key is not None:
            kwargs["api_key"] = config.api_key.get_secret_value()
        if config.base_url:
            kwargs["base_url"] = config.base_url
        if http_client is not None:
            kwargs["http_client"] = http_client
        self._init_error: str | None = None
        self.client: anthropic.AsyncAnthropic | None = None
        try:
            self.client = anthropic.AsyncAnthropic(**kwargs)
        except anthropic.AnthropicError as exc:  # no credentials anywhere: fail requests, not startup
            self._init_error = str(exc)

    def _client(self) -> anthropic.AsyncAnthropic:
        if self.client is None:
            raise ProviderError(
                f"anthropic client unavailable: {self._init_error}", kind="auth", retryable=True
            )
        return self.client

    async def _create(
        self, params: dict[str, Any], deployment: DeploymentConfig, *, timeout: float, stream: bool
    ) -> Any:
        client = self._client().with_options(timeout=timeout)
        if use_refusal_fallback(deployment):
            return await client.beta.messages.create(
                **params, betas=[FALLBACK_BETA], fallbacks="default", stream=stream
            )
        return await client.messages.create(**params, stream=stream)

    async def chat(self, body: dict[str, Any], deployment: DeploymentConfig, *, timeout: float) -> ChatResult:
        params, dropped = to_anthropic_params({**body, "stream": False}, deployment)
        try:
            message = await self._create(params, deployment, timeout=timeout, stream=False)
        except anthropic.AnthropicError as exc:
            raise map_sdk_error(exc) from exc
        out, usage = to_openai_response(message)
        result = ChatResult(
            body=out, usage=usage, model=str(message.model), deployment=deployment.key, provider=self.name
        )
        if dropped:
            result.body.setdefault("_aegis", {})["dropped_params"] = dropped
        return result

    async def chat_stream(
        self, body: dict[str, Any], deployment: DeploymentConfig, state: StreamState, *, timeout: float
    ) -> AsyncIterator[dict[str, Any]]:
        params, dropped = to_anthropic_params({**body, "stream": True}, deployment)
        state.extra["dropped_params"] = dropped
        try:
            stream = await self._create(params, deployment, timeout=timeout, stream=True)
        except anthropic.AnthropicError as exc:
            raise map_sdk_error(exc) from exc

        created = int(time.time())
        chunk_id = "chatcmpl-pending"
        tool_index: dict[int, int] = {}  # content block index -> OpenAI tool_calls index
        usage = Usage()

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": state.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}],
            }

        try:
            async for event in stream:
                kind = event.type
                if kind == "message_start":
                    msg = event.message
                    chunk_id, state.model, state.response_id = f"chatcmpl-{msg.id}", str(msg.model), msg.id
                    usage = usage_from_anthropic(msg.usage)
                    yield chunk({"role": "assistant", "content": ""})
                elif kind == "content_block_start":
                    block = event.content_block
                    if block.type == "tool_use":
                        tool_index[event.index] = len(tool_index)
                        call = {
                            "index": tool_index[event.index],
                            "id": block.id,
                            "type": "function",
                            "function": {"name": block.name, "arguments": ""},
                        }
                        yield chunk({"tool_calls": [call]})
                    elif block.type == "text" and getattr(block, "text", ""):
                        yield chunk({"content": block.text})
                elif kind == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        yield chunk({"content": delta.text})
                    elif delta.type == "input_json_delta" and event.index in tool_index:
                        yield chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tool_index[event.index],
                                        "function": {"arguments": delta.partial_json},
                                    }
                                ]
                            }
                        )
                elif kind == "message_delta":
                    usage.output_tokens = int(getattr(event.usage, "output_tokens", 0) or usage.output_tokens)
                    for field, attr in (
                        ("input_tokens", "input_tokens"),
                        ("cache_read_tokens", "cache_read_input_tokens"),
                    ):
                        value = getattr(event.usage, attr, None)
                        if value:
                            setattr(usage, field, max(getattr(usage, field), int(value)))
                    state.finish_reason = finish_reason(event.delta.stop_reason)
                    state.usage = usage
                elif kind == "message_stop":
                    state.usage = usage
                    yield chunk({}, state.finish_reason or "stop")
        except anthropic.AnthropicError as exc:
            raise map_sdk_error(exc) from exc
        finally:
            await stream.close()
