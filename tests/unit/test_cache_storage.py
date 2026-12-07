"""Response caches (exact + semantic), the KV store, and the storage layer (keys, usage ledger, migrations)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from aegis.cache.embedders import HashingEmbedder
from aegis.cache.keys import exact_key, semantic_namespace
from aegis.cache.response_cache import ExactCache, MemoryVectorIndex, SemanticCache
from aegis.cache.store import MemoryKV
from aegis.config import ExactCacheConfig, SemanticCacheConfig
from aegis.storage.db import create_engine, migrate, session_factory
from aegis.storage.keys import KeyStore, generate_key, hash_key
from aegis.storage.usage import UsageEvent, UsageWriter, spend_since, usage_report


def req(text: str, **kw: object) -> dict:
    return {
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": text}],
        **kw,
    }


def test_exact_keys_ignore_transport_fields_and_isolate_tenants() -> None:
    a = exact_key(req("hi", temperature=0, stream=True, user="u1"), "t1", "m")
    assert a == exact_key(req("hi", temperature=0, user="u2"), "t1", "m")
    assert a != exact_key(req("hi", temperature=0), "t2", "m")
    assert a != exact_key(req("hi!", temperature=0), "t1", "m")
    assert semantic_namespace(req("a"), "t", "m") == semantic_namespace(req("totally different"), "t", "m")
    assert semantic_namespace(req("a"), "t", "m") != semantic_namespace(
        {**req("a"), "tools": [{"x": 1}]}, "t", "m"
    )
    assert semantic_namespace({"messages": [{"role": "assistant", "content": "x"}]}, "t", "m") is None


async def test_exact_cache_modes() -> None:
    cache = ExactCache(MemoryKV(), ExactCacheConfig(mode="deterministic"))
    assert cache.applicable(req("x", temperature=0), {})
    assert not cache.applicable(req("x"), {})
    assert cache.applicable(req("x"), {"x-aegis-cache": "on"})
    assert not cache.applicable(req("x", temperature=0), {"cache-control": "no-cache"})
    await cache.put(req("x", temperature=0), "t", "m", {"choices": [1]})
    hit = await cache.get(req("x", temperature=0, stream=True), "t", "m")
    assert hit is not None and hit.response == {"choices": [1]}
    assert not await ExactCache(MemoryKV(), ExactCacheConfig(max_entry_bytes=10)).put(
        req("x"), "t", "m", {"big": "y" * 100}
    )


async def test_memory_kv_expiry_and_lru() -> None:
    kv = MemoryKV(max_entries=2)
    await kv.set("a", b"1", 60)
    await kv.set("b", b"2", 60)
    await kv.get("a")  # a becomes most recently used
    await kv.set("c", b"3", 60)
    assert await kv.get("b") is None and await kv.get("a") == b"1"
    await kv.set("d", b"4", 0)
    assert await kv.get("d") is None


async def test_semantic_cache_matches_paraphrases_within_a_namespace() -> None:
    kv = MemoryKV()
    cache = SemanticCache(
        kv, MemoryVectorIndex(), HashingEmbedder(512), SemanticCacheConfig(enabled=True, threshold=0.8)
    )
    question = "how do I reset my account password on the web portal"
    await cache.put(req(question), "t1", "m", {"answer": "click forgot password"})
    hit = await cache.get(req("how do I reset my account password on the web portal please"), "t1", "m")
    assert (
        hit is not None
        and hit.kind == "semantic"
        and hit.response == {"answer": "click forgot password"}
        and hit.similarity >= 0.8
    )
    assert await cache.get(req("what is the refund policy for annual plans"), "t1", "m") is None
    assert await cache.get(req(question), "t2", "m") is None  # other tenant
    other_context = {
        "model": "m",
        "messages": [{"role": "system", "content": "other"}, {"role": "user", "content": question}],
    }
    assert await cache.get(other_context, "t1", "m") is None  # other system prompt


async def test_semantic_cache_eviction_and_lazy_expiry() -> None:
    kv = MemoryKV()
    index = MemoryVectorIndex()
    cache = SemanticCache(
        kv,
        index,
        HashingEmbedder(256),
        SemanticCacheConfig(enabled=True, threshold=0.99, max_entries_per_namespace=2),
    )
    for i in range(3):
        await cache.put(req(f"question number {i} about billing"), "t", "m", {"i": i})
    assert await cache.get(req("question number 0 about billing"), "t", "m") is None  # evicted (oldest)
    assert (await cache.get(req("question number 2 about billing"), "t", "m")).response == {"i": 2}  # type: ignore[union-attr]
    ns = semantic_namespace(req("x"), "t", "m")
    ids, _ = index._spaces[ns]  # type: ignore[index]
    await kv.delete(f"aegis:semp:{ids[-1]}")  # payload expired
    assert await cache.get(req("question number 2 about billing"), "t", "m") is None
    assert len(index._spaces[ns][0]) == 1  # type: ignore[index]  # dangling vector removed


async def test_hashing_embedder_is_normalised_and_deterministic() -> None:
    emb = HashingEmbedder(64)
    a, b = await emb.embed(["Hello world"]), await emb.embed(["hello   WORLD"])
    assert np.allclose(a, b) and abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5


@pytest.fixture
async def sessions(tmp_path: Path):  # type: ignore[no-untyped-def]
    url = f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}"
    await migrate(url)  # the real Alembic migration
    engine = create_engine(url)
    yield session_factory(engine)
    await engine.dispose()


async def test_key_lifecycle(sessions) -> None:  # type: ignore[no-untyped-def]
    store = KeyStore(sessions, pepper="p", cache_ttl_s=60)
    tenant = await store.create_tenant("acme", rpm=100)
    raw, key = await store.create_key(tenant.id, "ci", allowed_models=["m"], tpm=1000)
    assert raw.startswith("ag-live-") and key.key_hash == hash_key(raw, "p") and raw not in key.key_hash
    principal = await store.authenticate(raw)
    assert principal is not None and principal.tenant_rpm == 100 and principal.key_tpm == 1000
    assert principal.may_use("m") and not principal.may_use("other")
    assert await store.authenticate(generate_key()) is None
    assert await store.authenticate("not-a-key") is None
    await store.revoke_key(key.id)  # invalidates the local cache
    assert await store.authenticate(raw) is None
    raw2, _ = await store.create_key(tenant.id, "old", expires_at=datetime.now(UTC) - timedelta(seconds=1))
    assert await store.authenticate(raw2) is None
    await store.update_tenant(tenant.id, disabled=True)
    raw3, _ = await store.create_key(tenant.id, "x")
    assert await store.authenticate(raw3) is None
    assert await store.ensure_bootstrap("ag-dev-" + "a" * 40, "boot") is False  # keys already exist


async def test_usage_writer_and_reports(sessions) -> None:  # type: ignore[no-untyped-def]
    writer = UsageWriter(sessions, flush_interval_s=0.02)
    await writer.start()
    for i in range(5):
        writer.submit(
            UsageEvent(
                request_id=f"r{i}",
                tenant_id="t1",
                key_id="k1" if i < 3 else "k2",
                endpoint="chat",
                model="m" if i % 2 else "n",
                status=200,
                input_tokens=10,
                output_tokens=5,
                cost_usd=0.01,
            )
        )
    for _ in range(100):
        if writer.queue.empty():
            break
        await asyncio.sleep(0.02)
    await writer.stop()
    assert round(await spend_since(sessions, since=None, tenant_id="t1"), 6) == 0.05
    assert round(await spend_since(sessions, since=None, key_id="k1"), 6) == 0.03
    rows = {r["group"]: r for r in await usage_report(sessions, group_by="model")}
    assert rows["m"]["requests"] == 2 and rows["n"]["requests"] == 3 and rows["n"]["prompt_tokens"] == 30
    days = await usage_report(sessions, group_by="day")
    assert len(days) == 1 and days[0]["cost_usd"] == 0.05
