"""Provider adapters against the protocol-faithful mock server: the real OpenAI HTTP adapter (httpx) and the
real Anthropic SDK (httpx2), in-process via ASGI transports."""

from __future__ import annotations

import json
from typing import Any

import pytest

from aegis.config import DeploymentConfig, ProviderConfig
from aegis.core.types import StreamState
from aegis.errors import InvalidRequestError, ProviderError
from aegis.providers.anthropic import AnthropicProvider, to_anthropic_params, usage_from_anthropic
from aegis.providers.openai_compat import OpenAICompatProvider
from tests.helpers import anthropic_client, mock_upstream


def chat(text: str, **kw: Any) -> dict[str, Any]:
    return {"model": "alias", "messages": [{"role": "user", "content": text}], **kw}


# ------------------------------------------------------------------------------------------ translation unit tests
def dep(model: str = "claude-opus-5-5", **kw: Any) -> DeploymentConfig:
    return DeploymentConfig(provider="anthropic", model=model, **kw)


def test_messages_translation() -> None:
    body = {
        "model": "x",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "developer", "content": [{"type": "text", "text": "Use metric units."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Weather?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "Paris"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "Oslo"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "21C"},
            {"role": "tool", "tool_call_id": "c2", "content": "3C"},
            {"role": "user", "content": "Thanks"},
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "seed": 4,
        "stop": "END",
        "user": "u-42",
        "max_tokens": 500,
    }
    params, dropped = to_anthropic_params(body, dep())
    assert params["system"] == "Be terse.\n\nUse metric units."
    assert params["max_tokens"] == 500 and params["stop_sequences"] == ["END"]
    assert params["metadata"] == {"user_id": "u-42"}
    assert set(dropped) == {"temperature", "top_p", "seed"} and "temperature" not in params
    msgs = params["messages"]
    assert msgs[0]["content"][1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    }
    assert [b["input"] for b in msgs[1]["content"]] == [{"city": "Paris"}, {"city": "Oslo"}]
    # both tool results in ONE user turn (parallel tool use), followed by the next user message
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["c1", "c2"]
    assert msgs[3] == {"role": "user", "content": "Thanks"}


def test_tools_choice_format_and_effort() -> None:
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup", "description": "Find", "parameters": {"type": "object"}},
        },
        {
            "type": "function",
            "function": {"name": "strict_tool", "strict": True, "parameters": {"type": "object"}},
        },
    ]
    body = chat(
        "hi",
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "lookup"}},
        stream=True,
        reasoning_effort="minimal",
        parallel_tool_calls=False,
        response_format={"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}}},
    )
    # a model that accepts forced tool choice
    params, _ = to_anthropic_params(body, dep("claude-opus-4-8"))
    assert params["tool_choice"] == {"type": "tool", "name": "lookup", "disable_parallel_tool_use": True}
    assert (
        params["tools"][0]["eager_input_streaming"] is True
        and "eager_input_streaming" not in params["tools"][1]
    )
    assert params["tools"][1]["strict"] is True
    assert params["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    # Opus 5.5 rejects forced tool choice: auto + an operator instruction as a mid-conversation system message
    params, dropped = to_anthropic_params(body, dep("claude-opus-5-5"))
    assert params["tool_choice"]["type"] == "auto" and "tool_choice" in dropped
    assert params["messages"][-1] == {"role": "system", "content": "Respond by calling the `lookup` tool."}
    # Sonnet 5 has neither forced-choice restrictions nor mid-conversation system messages
    params, _ = to_anthropic_params(chat("hi", tools=tools, tool_choice="required"), dep("claude-sonnet-5"))
    assert params["tool_choice"] == {"type": "any"}


def test_misplaced_system_messages_fold_into_system_and_bad_input_is_rejected() -> None:
    body = {
        "model": "x",
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "system", "content": "late note"},
            {"role": "user", "content": "c"},
        ],
    }
    params, _ = to_anthropic_params(body, dep())
    assert params["system"] == "late note" and all(m["role"] != "system" for m in params["messages"])
    with pytest.raises(InvalidRequestError, match="n > 1"):
        to_anthropic_params(chat("x", n=2), dep())
    with pytest.raises(InvalidRequestError, match="start with a user"):
        to_anthropic_params({"messages": [{"role": "assistant", "content": "hi"}]}, dep())
    with pytest.raises(InvalidRequestError, match="arguments must be a JSON object"):
        to_anthropic_params(
            {
                "messages": [
                    {"role": "user", "content": "q"},
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "not json"}}],
                    },
                ]
            },
            dep(),
        )


def test_usage_mapping_with_cache_breakdown() -> None:
    class B:
        ephemeral_5m_input_tokens, ephemeral_1h_input_tokens = 100, 50

    class U:
        input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens = 10, 20, 1000, 150
        cache_creation = B()
        output_tokens_details = None

    usage = usage_from_anthropic(U())
    assert (usage.cache_write_tokens, usage.cache_write_1h_tokens, usage.prompt_tokens) == (100, 50, 1160)
    assert usage.to_openai()["prompt_tokens_details"] == {"cached_tokens": 1000}


# ------------------------------------------------------------------------------------------ Anthropic SDK end to end
@pytest.fixture
def anthropic_setup() -> tuple[Any, AnthropicProvider]:
    app, _, transport2 = mock_upstream(output_tokens=6)
    provider = AnthropicProvider(
        "anthropic",
        ProviderConfig(type="anthropic", api_key="sk-test", base_url="http://mock"),
        anthropic_client(transport2),
    )
    return app, provider


async def test_anthropic_non_streaming_round_trip(anthropic_setup: tuple[Any, AnthropicProvider]) -> None:
    app, provider = anthropic_setup
    result = await provider.chat(
        chat("Hello [mock:cached:40]", temperature=0.7, max_tokens=64), dep(), timeout=10
    )
    sent = app.state.requests[-1][1]
    assert "temperature" not in sent and sent["max_tokens"] == 64
    assert sent["fallbacks"] == "default"  # refusal fallback enabled for Opus 5.5 by default
    assert result.body["choices"][0]["finish_reason"] == "stop"
    assert len(result.body["choices"][0]["message"]["content"].split()) == 6
    assert result.usage.output_tokens == 6 and result.usage.cache_read_tokens == 40
    assert result.body["_aegis"]["dropped_params"] == ["temperature"]


async def test_anthropic_stream_text_and_tool_use(anthropic_setup: tuple[Any, AnthropicProvider]) -> None:
    _, provider = anthropic_setup
    state = StreamState()
    chunks = [
        c
        async for c in provider.chat_stream(
            chat("Stream please", stream=True), dep("claude-haiku-5-5"), state, timeout=10
        )
    ]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert len(text.split()) == 6 and chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant" and state.usage.output_tokens == 6

    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    state = StreamState()
    chunks = [
        c
        async for c in provider.chat_stream(
            chat("[mock:tool] find it", stream=True, tools=tools), dep(), state, timeout=10
        )
    ]
    calls = [
        c["choices"][0]["delta"]["tool_calls"][0]
        for c in chunks
        if c["choices"][0]["delta"].get("tool_calls")
    ]
    assert calls[0]["function"]["name"] == "search" and calls[0]["id"].startswith("toolu_")
    assert json.loads("".join(c["function"].get("arguments", "") for c in calls)) == {
        "query": "[mock:tool] find it"
    }
    assert state.finish_reason == "tool_calls"


async def test_anthropic_refusal_and_errors(anthropic_setup: tuple[Any, AnthropicProvider]) -> None:
    _, provider = anthropic_setup
    refused = await provider.chat(chat("[mock:refusal] something"), dep(), timeout=10)
    choice = refused.body["choices"][0]
    assert choice["finish_reason"] == "content_filter" and choice["message"]["refusal"] == "mock refusal"

    with pytest.raises(ProviderError) as overloaded:
        await provider.chat(chat("[mock:error:529]"), dep(), timeout=10)
    assert overloaded.value.kind == "server" and overloaded.value.retryable
    with pytest.raises(ProviderError) as limited:
        await provider.chat(chat("[mock:error:429]"), dep(), timeout=10)
    assert limited.value.kind == "rate_limit" and limited.value.retry_after == 1.0
    with pytest.raises(ProviderError) as bad:
        await provider.chat(chat("[mock:error:400]"), dep(), timeout=10)
    assert bad.value.is_client_error

    state = StreamState()
    with pytest.raises(ProviderError) as broken:
        async for _ in provider.chat_stream(
            chat("[mock:stream_error] go", stream=True), dep(), state, timeout=10
        ):
            pass
    assert broken.value.kind == "stream"


async def test_refusal_fallback_can_be_disabled(anthropic_setup: tuple[Any, AnthropicProvider]) -> None:
    app, provider = anthropic_setup
    await provider.chat(chat("hi"), dep(refusal_fallback="off"), timeout=10)
    assert "fallbacks" not in app.state.requests[-1][1]
    await provider.chat(chat("hi"), dep("claude-haiku-5-5"), timeout=10)  # not a fallback-capable model
    assert "fallbacks" not in app.state.requests[-1][1]


# ------------------------------------------------------------------------------------------ OpenAI-compatible adapter
@pytest.fixture
def openai_setup() -> tuple[Any, OpenAICompatProvider]:
    app, transport, _ = mock_upstream(output_tokens=5)
    cfg = ProviderConfig(type="openai", base_url="http://mock/v1", api_key="sk-x", headers={"x-team": "ml"})
    return app, OpenAICompatProvider("openai", cfg, transport=transport)


async def test_openai_round_trip_stream_and_errors(openai_setup: tuple[Any, OpenAICompatProvider]) -> None:
    app, provider = openai_setup
    d = DeploymentConfig(provider="openai", model="gpt-real", max_output_tokens=50)
    result = await provider.chat(chat("hi", max_tokens=500, custom_field=1), d, timeout=10)
    sent = app.state.requests[-1][1]
    assert (
        sent["model"] == "gpt-real" and sent["max_tokens"] == 50 and sent["custom_field"] == 1
    )  # unknown fields pass through
    assert result.usage.output_tokens == 5

    state = StreamState()
    chunks = [c async for c in provider.chat_stream(chat("hi", stream=True), d, state, timeout=10)]
    assert app.state.requests[-1][1]["stream_options"] == {"include_usage": True}
    assert state.usage is not None and state.usage.output_tokens == 5 and state.finish_reason == "stop"
    assert chunks[-1]["choices"] == []  # the usage chunk is forwarded to the pipeline, which decides

    with pytest.raises(ProviderError) as limited:
        await provider.chat(chat("[mock:error:429]"), d, timeout=10)
    assert limited.value.kind == "rate_limit" and limited.value.retry_after == 1.0
    with pytest.raises(ProviderError) as broken:
        async for _ in provider.chat_stream(
            chat("[mock:stream_error] go", stream=True), d, StreamState(), timeout=10
        ):
            pass
    assert broken.value.kind == "stream"

    emb = await provider.embeddings({"model": "e", "input": ["a", "b"]}, d, timeout=10)
    assert len(emb.body["data"]) == 2 and emb.usage.input_tokens == 2
