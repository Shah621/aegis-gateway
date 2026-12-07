"""Cache keys. Entries are always scoped by tenant (no cross-tenant leakage) and model group."""

from __future__ import annotations

import hashlib
from typing import Any

import orjson

# fields that do not change the answer
_IGNORED = frozenset(
    {"stream", "stream_options", "user", "safety_identifier", "metadata", "aegis", "store", "service_tier"}
)


def canonical(value: Any) -> bytes:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS)


def exact_key(body: dict[str, Any], tenant: str, group: str) -> str:
    material = {k: v for k, v in body.items() if k not in _IGNORED and k != "model"}
    digest = hashlib.sha256(canonical(material)).hexdigest()
    return f"aegis:cache:exact:{tenant}:{group}:{digest}"


def is_deterministic(body: dict[str, Any]) -> bool:
    temperature = body.get("temperature")
    return (temperature is not None and float(temperature) == 0.0) or body.get("seed") is not None


def last_user_text(body: dict[str, Any]) -> str | None:
    messages = body.get("messages") or []
    if not messages or messages[-1].get("role") != "user":
        return None
    content = messages[-1].get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return "\n".join(str(p.get("text", "")) for p in content)
    return None  # images/files: not semantically cacheable


def semantic_namespace(body: dict[str, Any], tenant: str, group: str) -> str | None:
    """Namespace = everything except the last user message (system prompt, history, tools, output format,
    sampling). Entries are only compared within one namespace, which keeps semantic caching safe for
    multi-turn conversations: only the final question may vary."""
    if last_user_text(body) is None:
        return None
    context = {k: v for k, v in body.items() if k not in _IGNORED and k not in ("model", "messages")}
    context["history"] = (body.get("messages") or [])[:-1]
    digest = hashlib.sha256(canonical(context)).hexdigest()[:32]
    return f"aegis:sem:{tenant}:{group}:{digest}"
