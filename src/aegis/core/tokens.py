"""Fast prompt-size estimation for admission control (TPM limits, budgets, ``max_input_tokens``).

Exact counts need each provider's tokenizer (and an API call for some), which a gateway cannot afford on the hot
path. This estimator is deliberately simple and slightly conservative: ~4 characters per token for ASCII text,
~1.5 for other scripts (CJK, emoji, ...), plus per-message and per-image overheads. Real usage reported by the
provider reconciles every reservation afterwards, so estimation error only affects how early a limit bites.
"""

from __future__ import annotations

import math
from typing import Any

MESSAGE_OVERHEAD = 4
IMAGE_TOKENS = 1600  # roughly a ~1 megapixel image
DOCUMENT_TOKENS = 3000


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return math.ceil(ascii_chars / 4 + other / 1.5)


def _content_tokens(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return estimate_text_tokens(content)
    total = 0
    for part in content if isinstance(content, list) else [content]:
        if not isinstance(part, dict):
            total += estimate_text_tokens(str(part))
            continue
        kind = part.get("type")
        if kind == "text":
            total += estimate_text_tokens(str(part.get("text", "")))
        elif kind in {"image_url", "input_image", "image"}:
            total += IMAGE_TOKENS
        elif kind in {"file", "document", "input_file"}:
            total += DOCUMENT_TOKENS
        else:
            total += estimate_text_tokens(str(part))
    return total


def estimate_prompt_tokens(body: dict[str, Any]) -> int:
    """Estimated prompt tokens of an OpenAI-style chat or embeddings request body."""
    if "messages" in body:
        total = 3
        for message in body.get("messages") or []:
            if not isinstance(message, dict):
                continue
            total += MESSAGE_OVERHEAD + _content_tokens(message.get("content"))
            for call in message.get("tool_calls") or []:
                fn = (call or {}).get("function") or {}
                total += estimate_text_tokens(str(fn.get("name", ""))) + estimate_text_tokens(
                    str(fn.get("arguments", ""))
                )
        for tool in body.get("tools") or []:
            total += estimate_text_tokens(str(tool))
        return total
    inputs = body.get("input")
    if isinstance(inputs, str):
        return estimate_text_tokens(inputs)
    if isinstance(inputs, list):
        return sum(
            estimate_text_tokens(x) if isinstance(x, str) else len(x) if isinstance(x, list) else 0
            for x in inputs
        )
    return 0


def requested_output_tokens(body: dict[str, Any], default: int) -> int:
    for key in ("max_completion_tokens", "max_tokens"):
        value = body.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return default
