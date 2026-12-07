"""Deterministic fake LLM behaviour shared by the in-process mock provider and the standalone mock server.

Control directives embedded in the last user message make failure modes reproducible in tests and demos:
``[mock:error:503]`` fails with that status, ``[mock:delay:250]`` adds 250 ms before the first token,
``[mock:tokens:5]`` sets the output length, ``[mock:tool]`` answers with a call to the first tool,
``[mock:refusal]`` declines (Anthropic ``refusal`` stop reason), ``[mock:cached:100]`` reports 100 prompt-cache
read tokens, ``[mock:stream_error]`` breaks a stream after a few tokens, ``[mock:echo]`` answers with the last
user message verbatim, ``[mock:verdict:1]`` answers like a guard model flagging an injection (``:0`` = clean).
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any

from aegis.core.tokens import estimate_prompt_tokens

_DIRECTIVE = re.compile(
    r"\[mock:(error|delay|tokens|tool|refusal|cached|stream_error|echo|verdict)(?::(\d+))?\]"
)
_WORDS = [
    "the",
    "gateway",
    "routes",
    "each",
    "request",
    "to",
    "a",
    "healthy",
    "deployment",
    "while",
    "enforcing",
    "limits",
    "budgets",
    "and",
    "guardrails",
    "streaming",
    "responses",
    "arrive",
    "token",
    "by",
    "token",
    "with",
    "usage",
    "accounting",
    "at",
    "the",
    "end",
    "of",
    "every",
    "request",
]


@dataclass
class MockPlan:
    text: str
    output_tokens: int
    prompt_tokens: int
    error_status: int | None
    extra_delay_ms: float
    tool_call: dict[str, Any] | None
    refusal: bool = False
    cached_tokens: int = 0
    stream_error: bool = False


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            return " ".join(str(p.get("text", "")) for p in content or [] if isinstance(p, dict))
    return ""


def plan_response(
    body: dict[str, Any], *, default_tokens: int, error_rate: float, error_status: int, rng: random.Random
) -> MockPlan:
    prompt = _last_user_text(body.get("messages") or [])
    directives = dict(_DIRECTIVE.findall(prompt))
    error: int | None = None
    if "error" in directives:
        error = int(directives["error"] or error_status)
    elif error_rate and rng.random() < error_rate:
        error = error_status
    tokens = int(directives.get("tokens") or 0) or default_tokens
    max_out = body.get("max_completion_tokens") or body.get("max_tokens")
    if isinstance(max_out, int) and max_out > 0:
        tokens = min(tokens, max_out)
    seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
    local = random.Random(seed)
    words = [local.choice(_WORDS) for _ in range(tokens)]
    text = " ".join(words)
    if "echo" in directives:
        text = _DIRECTIVE.sub("", prompt).strip()
        tokens = max(len(text.split()), 1)
    elif "verdict" in directives:
        flagged = directives["verdict"] != "0"
        text = (
            f'{{"injection": {"true" if flagged else "false"}, "confidence": {"0.97" if flagged else "0.9"}}}'
        )
        tokens = 8
    tool_call = None
    tools = body.get("tools") or []
    if tools and ("tool" in directives or body.get("tool_choice") == "required"):
        fn = (tools[0].get("function") or {}) if isinstance(tools[0], dict) else {}
        tool_call = {
            "name": fn.get("name") or tools[0].get("name") or "tool",
            "arguments": {"query": prompt[:40]},
        }
    return MockPlan(
        text=text,
        output_tokens=tokens,
        prompt_tokens=max(estimate_prompt_tokens(body), 1),
        error_status=error,
        extra_delay_ms=float(directives.get("delay") or 0),
        tool_call=tool_call,
        refusal="refusal" in directives,
        cached_tokens=int(directives.get("cached") or 0),
        stream_error="stream_error" in directives,
    )


def split_text(text: str) -> list[str]:
    """One streamed piece per word (each counts as one output token)."""
    words = text.split(" ")
    return [w if i == 0 else " " + w for i, w in enumerate(words)]


def embed_text(text: str, dims: int) -> list[float]:
    """Deterministic unit vector derived from the text (stable across processes)."""
    digest = hashlib.sha256(text.encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    vec = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]
