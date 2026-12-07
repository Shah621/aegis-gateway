"""Exact and semantic response caches.

Exact: SHA-256 of the canonical request (minus fields that don't change the answer), per tenant and model
group. By default only *deterministic* requests are cached (``temperature: 0`` or a ``seed``); ``always`` and
``opt-in`` modes exist, and clients can always bypass with ``x-aegis-cache: off`` / ``Cache-Control: no-cache``.

Semantic: the last user message is embedded and compared with earlier questions *in the same context
namespace* (tenant, model group, system prompt, history, tools, output format). Candidates come from an ANN
index - Redis 8 vector sets (``VADD``/``VSIM``) or an in-process matrix - and are then verified with the exact
cosine similarity of the stored float32 vector, so index quantisation never produces a false hit.
"""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import orjson

from aegis.cache.embedders import Embedder
from aegis.cache.keys import exact_key, is_deterministic, last_user_text, semantic_namespace
from aegis.cache.store import KVStore
from aegis.config import ExactCacheConfig, SemanticCacheConfig


@dataclass
class CacheHit:
    kind: str  # exact | semantic
    response: dict[str, Any]
    similarity: float = 1.0


def _directive(headers: dict[str, str]) -> str | None:
    value = headers.get("x-aegis-cache", "").lower()
    if value in {"off", "no", "false", "bypass"} or "no-cache" in headers.get("cache-control", "").lower():
        return "off"
    if value in {"on", "yes", "true"}:
        return "on"
    if value == "semantic":
        return "semantic"
    return None


class ExactCache:
    def __init__(self, store: KVStore, config: ExactCacheConfig) -> None:
        self.store = store
        self.config = config

    def applicable(self, body: dict[str, Any], headers: dict[str, str]) -> bool:
        directive = _directive(headers)
        if not self.config.enabled or directive == "off":
            return False
        if self.config.mode == "always" or directive in ("on", "semantic"):
            return True
        return self.config.mode == "deterministic" and is_deterministic(body)

    async def get(self, body: dict[str, Any], tenant: str, group: str) -> CacheHit | None:
        raw = await self.store.get(exact_key(body, tenant, group))
        return CacheHit("exact", orjson.loads(raw)) if raw else None

    async def put(self, body: dict[str, Any], tenant: str, group: str, response: dict[str, Any]) -> bool:
        payload = orjson.dumps(response)
        if len(payload) > self.config.max_entry_bytes:
            return False
        await self.store.set(exact_key(body, tenant, group), payload, self.config.ttl_s)
        return True


class VectorIndex(Protocol):
    async def search(self, namespace: str, vector: np.ndarray, k: int) -> list[str]: ...

    async def add(
        self, namespace: str, item: str, vector: np.ndarray, ttl_s: int, max_entries: int
    ) -> list[str]: ...

    async def remove(self, namespace: str, item: str) -> None: ...


class MemoryVectorIndex:
    def __init__(self) -> None:
        self._spaces: dict[str, tuple[list[str], list[np.ndarray]]] = {}

    async def search(self, namespace: str, vector: np.ndarray, k: int) -> list[str]:
        ids, vecs = self._spaces.get(namespace, ([], []))
        if not ids:
            return []
        scores = np.stack(vecs) @ vector
        return [ids[i] for i in np.argsort(-scores)[:k]]

    async def add(
        self, namespace: str, item: str, vector: np.ndarray, ttl_s: int, max_entries: int
    ) -> list[str]:
        ids, vecs = self._spaces.setdefault(namespace, ([], []))
        evicted: list[str] = []
        if item in ids:
            vecs[ids.index(item)] = vector
            return evicted
        ids.append(item)
        vecs.append(vector)
        while len(ids) > max_entries:  # oldest first
            evicted.append(ids.pop(0))
            vecs.pop(0)
        return evicted

    async def remove(self, namespace: str, item: str) -> None:
        ids, vecs = self._spaces.get(namespace, ([], []))
        if item in ids:
            i = ids.index(item)
            ids.pop(i)
            vecs.pop(i)


class RedisVectorIndex:
    """Redis 8 vector sets: one set per namespace (HNSW inside Redis, int8-quantised by default)."""

    def __init__(self, redis: Any) -> None:
        self.redis = redis

    async def search(self, namespace: str, vector: np.ndarray, k: int) -> list[str]:
        try:
            reply = await self.redis.execute_command(
                "VSIM", namespace, "FP32", vector.astype("<f4").tobytes(), "COUNT", k
            )
        except Exception as exc:
            if "key" in str(exc).lower() or "no such" in str(exc).lower():
                return []
            raise
        return [x.decode() if isinstance(x, bytes) else str(x) for x in reply or []]

    async def add(
        self, namespace: str, item: str, vector: np.ndarray, ttl_s: int, max_entries: int
    ) -> list[str]:
        await self.redis.execute_command("VADD", namespace, "FP32", vector.astype("<f4").tobytes(), item)
        await self.redis.expire(namespace, ttl_s)
        evicted: list[str] = []
        while int(await self.redis.execute_command("VCARD", namespace) or 0) > max_entries:
            victim = await self.redis.execute_command("VRANDMEMBER", namespace)
            if not victim:
                break
            victim_id = victim.decode() if isinstance(victim, bytes) else str(victim)
            await self.redis.execute_command("VREM", namespace, victim_id)
            evicted.append(victim_id)
        return evicted

    async def remove(self, namespace: str, item: str) -> None:
        await self.redis.execute_command("VREM", namespace, item)


class SemanticCache:
    def __init__(
        self, store: KVStore, index: VectorIndex, embedder: Embedder, config: SemanticCacheConfig
    ) -> None:
        self.store = store
        self.index = index
        self.embedder = embedder
        self.config = config

    def applicable(self, body: dict[str, Any], headers: dict[str, str], group_enabled: bool) -> bool:
        directive = _directive(headers)
        if not self.config.enabled or directive == "off":
            return False
        return (group_enabled or directive == "semantic") and last_user_text(body) is not None

    @staticmethod
    def _payload_key(item: str) -> str:
        return f"aegis:semp:{item}"

    async def get(self, body: dict[str, Any], tenant: str, group: str) -> CacheHit | None:
        namespace = semantic_namespace(body, tenant, group)
        query = last_user_text(body)
        if namespace is None or query is None:
            return None
        vector = (await self.embedder.embed([query]))[0]
        for item in await self.index.search(namespace, vector, 3):
            raw = await self.store.get(self._payload_key(item))
            if raw is None:  # expired payload: drop the dangling vector lazily
                await self.index.remove(namespace, item)
                continue
            entry = orjson.loads(raw)
            stored = np.frombuffer(base64.b64decode(entry["v"]), dtype="<f4")
            similarity = float(stored @ vector)
            if similarity >= self.config.threshold:
                return CacheHit("semantic", entry["r"], round(similarity, 4))
        return None

    async def put(self, body: dict[str, Any], tenant: str, group: str, response: dict[str, Any]) -> bool:
        namespace = semantic_namespace(body, tenant, group)
        query = last_user_text(body)
        if namespace is None or query is None:
            return False
        vector = (await self.embedder.embed([query]))[0]
        item = hashlib.sha256(f"{namespace}\x00{query}".encode()).hexdigest()[:32]
        entry = {
            "r": response,
            "v": base64.b64encode(vector.astype("<f4").tobytes()).decode(),
            "q": query[:500],
        }
        await self.store.set(self._payload_key(item), orjson.dumps(entry), self.config.ttl_s)
        for victim in await self.index.add(
            namespace, item, vector, self.config.ttl_s, self.config.max_entries_per_namespace
        ):
            await self.store.delete(self._payload_key(victim))
        return True
