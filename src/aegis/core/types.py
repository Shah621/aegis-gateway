"""Internal value types shared by providers, the router and the request pipeline.

The canonical wire format is the OpenAI Chat Completions schema (the de-facto lingua franca): providers that
speak another protocol (Anthropic Messages) translate to and from it at the edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Usage:
    input_tokens: int = 0  # uncached prompt tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0  # 5-minute TTL cache writes (or unspecified)
    cache_write_1h_tokens: int = 0
    reasoning_tokens: int = 0  # informational; already included in output_tokens

    @property
    def prompt_tokens(self) -> int:
        return (
            self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.cache_write_1h_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    def to_openai(self) -> dict[str, Any]:
        usage: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "prompt_tokens_details": {"cached_tokens": self.cache_read_tokens},
        }
        if self.reasoning_tokens:
            usage["completion_tokens_details"] = {"reasoning_tokens": self.reasoning_tokens}
        return usage

    @classmethod
    def from_openai(cls, data: dict[str, Any] | None) -> Usage:
        if not data:
            return cls()
        prompt = int(data.get("prompt_tokens") or 0)
        cached = int(((data.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        reasoning = int(((data.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        return cls(
            input_tokens=max(prompt - cached, 0),
            output_tokens=int(data.get("completion_tokens") or 0),
            cache_read_tokens=cached,
            reasoning_tokens=reasoning,
        )


@dataclass
class ChatResult:
    """A complete (non-streaming) chat completion in OpenAI format plus accounting data."""

    body: dict[str, Any]
    usage: Usage
    model: str  # the model that actually served the request
    deployment: str = ""
    provider: str = ""


@dataclass
class StreamState:
    """Filled in by a provider while its stream is consumed (usage usually arrives last)."""

    model: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddingResult:
    body: dict[str, Any]
    usage: Usage
    model: str
    deployment: str = ""
    provider: str = ""
