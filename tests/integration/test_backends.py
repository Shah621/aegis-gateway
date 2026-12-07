"""Against real Redis 8 and PostgreSQL (CI service containers / ``docker compose up redis postgres``).

    AEGIS_TEST_REDIS_URL=redis://localhost:6379/15 AEGIS_TEST_DATABASE_URL=postgresql+asyncpg://aegis:aegis@localhost:5432/aegis \
        uv run --no-sync pytest -m integration
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aegis.cache.embedders import HashingEmbedder
from aegis.cache.response_cache import RedisVectorIndex, SemanticCache
from aegis.cache.store import RedisKV
from aegis.config import SemanticCacheConfig
from aegis.limits.limiter import BucketSpec, BudgetSpec, RedisLimiter
from aegis.storage.db import create_engine, migrate, session_factory
from aegis.storage.usage import UsageEvent, UsageWriter, usage_report
from tests.helpers import MOCK_ONLY, config, gateway

pytestmark = pytest.mark.integration
REDIS_URL = os.environ.get("AEGIS_TEST_REDIS_URL")
DATABASE_URL = os.environ.get("AEGIS_TEST_DATABASE_URL")


@pytest.fixture
async def redis() -> AsyncIterator[Any]:
    if not REDIS_URL:
        pytest.skip("AEGIS_TEST_REDIS_URL not set")
    import redis.asyncio as aioredis

    client = aioredis.from_url(REDIS_URL)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


async def test_lua_limiter_on_real_redis(redis: Any) -> None:
    limiter = RedisLimiter(redis)
    bucket = BucketSpec.per_minute("key:requests", "{t:x}:rpm", 2, 1)
    assert (await limiter.acquire([bucket], [])).allowed
    assert (await limiter.acquire([bucket], [])).allowed
    denied = await limiter.acquire([bucket], [])
    assert not denied.allowed and denied.retry_after_s and denied.retry_after_s > 0
    budget = BudgetSpec("key:budget", "{t:x}:spend", 1000, 600, 60)
    assert (await limiter.acquire([], [budget])).allowed
    assert not (await limiter.acquire([], [budget])).allowed
    await limiter.adjust([], [(budget, -500)])
    assert await limiter.spent("{t:x}:spend") == 100
    assert 0 < await redis.ttl("{t:x}:spend") <= 60


async def test_vector_sets_index(redis: Any) -> None:
    index = RedisVectorIndex(redis)
    rng = np.random.default_rng(0)
    vectors = {
        f"id{i}": (v / np.linalg.norm(v)).astype(np.float32) for i, v in enumerate(rng.normal(size=(5, 32)))
    }
    assert await index.search("aegis:sem:test", vectors["id0"], 3) == []  # missing key
    for item, vec in vectors.items():
        await index.add("aegis:sem:test", item, vec, ttl_s=60, max_entries=10)
    assert (await index.search("aegis:sem:test", vectors["id3"], 2))[0] == "id3"
    evicted = await index.add("aegis:sem:test", "id9", vectors["id0"], ttl_s=60, max_entries=4)
    assert len(evicted) == 2 and int(await redis.execute_command("VCARD", "aegis:sem:test")) == 4


async def test_semantic_cache_on_redis(redis: Any) -> None:
    cache = SemanticCache(
        RedisKV(redis),
        RedisVectorIndex(redis),
        HashingEmbedder(256),
        SemanticCacheConfig(enabled=True, threshold=0.8),
    )
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "how to rotate the api signing keys safely"}],
    }
    await cache.put(body, "t", "m", {"answer": 42})
    near = {
        "model": "m",
        "messages": [{"role": "user", "content": "how to rotate the api signing keys safely please"}],
    }
    hit = await cache.get(near, "t", "m")
    assert hit is not None and hit.response == {"answer": 42}


async def test_postgres_migrations_and_reports() -> None:
    if not DATABASE_URL:
        pytest.skip("AEGIS_TEST_DATABASE_URL not set")
    await migrate(DATABASE_URL)
    await migrate(DATABASE_URL)  # idempotent
    engine = create_engine(DATABASE_URL)
    sessions = session_factory(engine)
    writer = UsageWriter(sessions)
    tenant = f"t-{uuid.uuid4().hex[:8]}"
    for i in range(3):
        writer.submit(
            UsageEvent(
                request_id=f"r{i}",
                tenant_id=tenant,
                key_id="k",
                endpoint="chat",
                model="m",
                status=200 if i else 500,
                cost_usd=0.5,
                cache="exact" if i == 2 else "miss",
            )
        )
    await writer.flush()
    rows = await usage_report(sessions, group_by="day", tenant_id=tenant)
    assert (
        rows[0]["requests"] == 3
        and rows[0]["errors"] == 1
        and rows[0]["cache_hits"] == 1
        and rows[0]["cost_usd"] == 1.5
    )
    await engine.dispose()


async def test_gateway_on_redis_and_postgres(tmp_path: Path, redis: Any) -> None:
    db = DATABASE_URL or f"sqlite+aiosqlite:///{tmp_path / 'db.sqlite'}"
    async with gateway(tmp_path, config(MOCK_ONLY), redis=redis, database_url=db) as (client, _):
        first = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]},
        )
        second = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert first.status_code == 200 and second.headers["x-aegis-cache"] == "hit-exact"
        ready = (await client.get("/readyz")).json()
        assert ready["checks"] == {"database": "ok", "redis": "ok"}
