"""Config validation and interpolation; token estimation; SSE parsing."""

from __future__ import annotations

import pytest

from aegis.config import interpolate_env, parse_config
from aegis.core.sse import iter_sse
from aegis.core.tokens import estimate_prompt_tokens, estimate_text_tokens, requested_output_tokens

BASE = """
providers:
  p: {type: mock}
models:
  - name: a
    deployments: [{provider: p, model: x}]
"""


def test_env_interpolation_with_defaults() -> None:
    env = {"KEY": "secret"}
    assert interpolate_env({"a": "${KEY}", "b": ["${MISSING:-fallback}", "x${MISSING}y"]}, env) == {
        "a": "secret",
        "b": ["fallback", "xy"],
    }
    cfg = parse_config(
        BASE + "\n  - name: b\n    deployments: [{provider: p, model: '${MODEL:-m1}'}]\n", env={}
    )
    assert cfg.models[1].deployments[0].model == "m1"


@pytest.mark.parametrize(
    ("snippet", "message"),
    [
        ("\n  - name: c\n    deployments: [{provider: nope, model: x}]\n", "unknown provider"),
        ("\n  - name: a\n    deployments: [{provider: p, model: y}]\n", "duplicate model name"),
        (
            "\n  - name: c\n    fallbacks: [zzz]\n    deployments: [{provider: p, model: y}]\n",
            "unknown fallback",
        ),
        ("\n  - name: c\n    deployments: [{provider: p, model: x}]\n", "duplicate deployment id"),
    ],
)
def test_invalid_configs_are_rejected(snippet: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_config(BASE + snippet, env={})


def test_anthropic_cannot_serve_embeddings_and_yaml_off_is_accepted() -> None:
    text = """
providers:
  claude: {type: anthropic, api_key: x}
models:
  - name: e
    mode: embeddings
    deployments: [{provider: claude, model: m}]
"""
    with pytest.raises(ValueError, match="no embeddings API"):
        parse_config(text, env={})
    cfg = parse_config(BASE + "guardrails: {pii: {mode: off}, injection: {mode: off}}\n", env={})
    assert cfg.guardrails.pii.mode == "off" and cfg.guardrails.injection.mode == "off"


def test_empty_api_key_becomes_none() -> None:
    cfg = parse_config(
        "providers: {o: {type: openai, api_key: '${NOPE}'}}\nmodels: [{name: a, deployments: [{provider: o, model: x}]}]",
        env={},
    )
    assert cfg.providers["o"].api_key is None


def test_token_estimates() -> None:
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("abcd" * 25) == 25
    assert estimate_text_tokens("東京東京東京") == 4  # non-ASCII is denser
    body = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "x"}}],
            }
        ]
    }
    assert estimate_prompt_tokens(body) > 1600
    assert estimate_prompt_tokens({"input": ["aaaa", "bbbbbbbb"]}) == 3
    assert requested_output_tokens({"max_completion_tokens": 7, "max_tokens": 9}, 100) == 7
    assert requested_output_tokens({}, 100) == 100


async def test_sse_parser_handles_events_comments_and_multiline() -> None:
    lines = [
        "event: message_start",
        'data: {"a": 1}',
        "",
        ": keep-alive",
        "data: line1",
        "data: line2",
        "",
        "data: [DONE]",
    ]

    async def gen():  # type: ignore[no-untyped-def]
        for line in lines:
            yield line

    events = [e async for e in iter_sse(gen())]
    assert events == [("message_start", '{"a": 1}'), (None, "line1\nline2"), (None, "[DONE]")]
