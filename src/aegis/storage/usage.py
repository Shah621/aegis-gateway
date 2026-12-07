"""The usage ledger: a bounded queue drained by a background task that batch-inserts records.

Requests never wait on the database: ``submit`` is non-blocking, and if the database is slow or down the
queue absorbs the backlog (records are dropped - and counted - only when it is full). The ledger is the
source of truth for spend; Redis budget counters are seeded from it after a restart.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import case, func, insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegis.observability import metrics
from aegis.storage.models import UsageRecord, utcnow

log = logging.getLogger("aegis.usage")


@dataclass
class UsageEvent:
    request_id: str
    tenant_id: str
    key_id: str
    endpoint: str
    model: str
    status: int
    served_model: str | None = None
    deployment: str | None = None
    provider: str | None = None
    cache: str = "miss"
    stream: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    attempts: int = 1
    fallback: bool = False
    error_code: str | None = None
    created_at: datetime = field(default_factory=utcnow)


class UsageWriter:
    BATCH = 500

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        flush_interval_s: float = 1.0,
        queue_size: int = 50_000,
    ) -> None:
        self.sessions = sessions
        self.flush_interval_s = flush_interval_s
        self.queue: asyncio.Queue[UsageEvent] = asyncio.Queue(maxsize=queue_size)
        self._task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._in_flight = 0  # batches taken from the queue by the background task but not yet committed

    def submit(self, event: UsageEvent) -> None:
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            metrics.USAGE_DROPPED.inc()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="aegis-usage-writer")

    async def stop(self) -> None:
        self._stopping.set()
        if self._task is not None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._task, timeout=15)
        await self.flush()  # anything that arrived during shutdown

    async def flush(self) -> int:
        """Persist everything submitted so far (including a batch the background task is writing)."""
        batch: list[UsageEvent] = []
        while not self.queue.empty():
            batch.append(self.queue.get_nowait())
        if batch:
            await self._insert(batch)
        for _ in range(1000):  # wait (bounded) for the background task's in-flight batch
            if not self._in_flight:
                break
            await asyncio.sleep(0.01)
        return len(batch)

    async def _insert(self, batch: list[UsageEvent]) -> None:
        async with self.sessions() as session, session.begin():
            await session.execute(insert(UsageRecord), [asdict(e) for e in batch])

    async def _run(self) -> None:
        while not self._stopping.is_set():
            batch: list[UsageEvent] = []
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), timeout=self.flush_interval_s))
            except TimeoutError:
                continue
            while len(batch) < self.BATCH and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            self._in_flight += 1
            try:
                await self._insert(batch)
            except Exception:
                log.exception("usage flush failed; retrying %d records later", len(batch))
                for event in batch:  # keep them, best effort
                    self.submit(event)
                await asyncio.sleep(min(self.flush_interval_s * 5, 10))
            finally:
                self._in_flight -= 1


async def spend_since(
    sessions: async_sessionmaker[AsyncSession],
    *,
    since: datetime | None,
    tenant_id: str | None = None,
    key_id: str | None = None,
) -> float:
    query = select(func.coalesce(func.sum(UsageRecord.cost_usd), 0.0))
    if since is not None:
        query = query.where(UsageRecord.created_at >= since)
    if tenant_id is not None:
        query = query.where(UsageRecord.tenant_id == tenant_id)
    if key_id is not None:
        query = query.where(UsageRecord.key_id == key_id)
    async with sessions() as session:
        return float((await session.execute(query)).scalar_one())


_GROUPS = {
    "key": UsageRecord.key_id,
    "model": UsageRecord.model,
    "tenant": UsageRecord.tenant_id,
    "deployment": UsageRecord.deployment,
}


async def usage_report(
    sessions: async_sessionmaker[AsyncSession],
    *,
    group_by: str = "model",
    since: datetime | None = None,
    until: datetime | None = None,
    tenant_id: str | None = None,
) -> list[dict[str, Any]]:
    column: Any = (
        func.date(UsageRecord.created_at) if group_by == "day" else _GROUPS.get(group_by, UsageRecord.model)
    )
    query = (
        select(
            column.label("group"),
            func.count().label("requests"),
            func.sum(
                UsageRecord.input_tokens + UsageRecord.cache_read_tokens + UsageRecord.cache_write_tokens
            ).label("prompt_tokens"),
            func.sum(UsageRecord.output_tokens).label("completion_tokens"),
            func.sum(UsageRecord.cost_usd).label("cost_usd"),
            func.avg(UsageRecord.latency_ms).label("avg_latency_ms"),
            func.sum(case((UsageRecord.cache != "miss", 1), else_=0)).label("cache_hits"),
            func.sum(case((UsageRecord.status >= 400, 1), else_=0)).label("errors"),
        )
        .group_by(column)
        .order_by(column)
    )
    if since is not None:
        query = query.where(UsageRecord.created_at >= since)
    if until is not None:
        query = query.where(UsageRecord.created_at < until)
    if tenant_id is not None:
        query = query.where(UsageRecord.tenant_id == tenant_id)
    async with sessions() as session:
        rows = (await session.execute(query)).mappings().all()
    return [
        {
            "group": str(r["group"]),
            "requests": int(r["requests"]),
            "prompt_tokens": int(r["prompt_tokens"] or 0),
            "completion_tokens": int(r["completion_tokens"] or 0),
            "cost_usd": round(float(r["cost_usd"] or 0), 6),
            "avg_latency_ms": round(float(r["avg_latency_ms"] or 0), 2),
            "cache_hits": int(r["cache_hits"] or 0),
            "errors": int(r["errors"] or 0),
        }
        for r in rows
    ]
