"""API keys and tenants.

Keys look like ``ag-live-<40 base62 chars>`` (~238 bits). Only an HMAC-SHA256 of the key (with a server-side
pepper) is stored, so a database leak does not leak usable keys; the plaintext is shown exactly once, at
creation. Lookups are cached in-process for a few seconds (positive and negative) so authentication costs no
database round trip on the hot path; revocations invalidate the cache locally and, through Redis pub/sub,
on every other gateway replica.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import string
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegis.storage.models import ApiKey, Tenant

_ALPHABET = string.ascii_letters + string.digits
KEY_PREFIX = "ag-"


def generate_key(env: str = "live") -> str:
    return f"{KEY_PREFIX}{env}-" + "".join(secrets.choice(_ALPHABET) for _ in range(40))


def hash_key(key: str, pepper: str) -> str:
    return hmac.new(pepper.encode(), key.encode(), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class Principal:
    key_id: str
    key_name: str
    key_prefix: str
    tenant_id: str
    tenant_name: str
    allowed_models: tuple[str, ...] | None = None
    key_rpm: int | None = None
    key_tpm: int | None = None
    key_budget_usd: float | None = None
    key_budget_period: str = "monthly"
    tenant_rpm: int | None = None
    tenant_tpm: int | None = None
    tenant_budget_usd: float | None = None
    tenant_budget_period: str = "monthly"
    metadata: dict[str, Any] = field(default_factory=dict)

    def may_use(self, *names: str) -> bool:
        return self.allowed_models is None or any(n in self.allowed_models for n in names)


def _principal(key: ApiKey, tenant: Tenant) -> Principal:
    return Principal(
        key_id=key.id,
        key_name=key.name,
        key_prefix=key.prefix,
        tenant_id=tenant.id,
        tenant_name=tenant.name,
        allowed_models=tuple(key.allowed_models) if key.allowed_models is not None else None,
        key_rpm=key.rpm,
        key_tpm=key.tpm,
        key_budget_usd=key.budget_usd,
        key_budget_period=key.budget_period,
        tenant_rpm=tenant.rpm,
        tenant_tpm=tenant.tpm,
        tenant_budget_usd=tenant.budget_usd,
        tenant_budget_period=tenant.budget_period,
        metadata=dict(key.meta or {}),
    )


def key_to_dict(key: ApiKey) -> dict[str, Any]:
    return {
        "id": key.id,
        "tenant_id": key.tenant_id,
        "name": key.name,
        "prefix": key.prefix,
        "allowed_models": key.allowed_models,
        "rpm": key.rpm,
        "tpm": key.tpm,
        "budget_usd": key.budget_usd,
        "budget_period": key.budget_period,
        "metadata": key.meta or {},
        "expires_at": key.expires_at.isoformat() if key.expires_at else None,
        "revoked_at": key.revoked_at.isoformat() if key.revoked_at else None,
        "created_at": key.created_at.isoformat() if key.created_at else None,
    }


def tenant_to_dict(tenant: Tenant) -> dict[str, Any]:
    return {
        "id": tenant.id,
        "name": tenant.name,
        "rpm": tenant.rpm,
        "tpm": tenant.tpm,
        "budget_usd": tenant.budget_usd,
        "budget_period": tenant.budget_period,
        "disabled": tenant.disabled,
        "created_at": tenant.created_at.isoformat() if tenant.created_at else None,
    }


class KeyStore:
    NEGATIVE_TTL_S = 5.0

    def __init__(
        self, sessions: async_sessionmaker[AsyncSession], pepper: str, cache_ttl_s: float = 30.0
    ) -> None:
        self.sessions = sessions
        self.pepper = pepper
        self.cache_ttl_s = cache_ttl_s
        self._cache: dict[str, tuple[Principal | None, float]] = {}

    # ------------------------------------------------------------------------------------------ hot path
    async def authenticate(self, raw_key: str) -> Principal | None:
        if not raw_key.startswith(KEY_PREFIX) or not 20 <= len(raw_key) <= 128:
            return None
        digest = hash_key(raw_key, self.pepper)
        now = time.monotonic()
        cached = self._cache.get(digest)
        if cached is not None and cached[1] > now:
            return cached[0]
        principal = await self._load(digest)
        ttl = self.cache_ttl_s if principal is not None else self.NEGATIVE_TTL_S
        if len(self._cache) > 100_000:
            self._cache.clear()
        self._cache[digest] = (principal, now + ttl)
        return principal

    async def _load(self, digest: str) -> Principal | None:
        async with self.sessions() as session:
            row = (
                await session.execute(
                    select(ApiKey, Tenant)
                    .join(Tenant, ApiKey.tenant_id == Tenant.id)
                    .where(ApiKey.key_hash == digest)
                )
            ).first()
        if row is None:
            return None
        key, tenant = row
        now = datetime.now(UTC)
        if key.revoked_at is not None or tenant.disabled:
            return None
        if key.expires_at is not None and _aware(key.expires_at) <= now:
            return None
        return _principal(key, tenant)

    def invalidate(self) -> None:
        self._cache.clear()

    # ------------------------------------------------------------------------------------------ management
    async def create_tenant(self, name: str, **fields: Any) -> Tenant:
        async with self.sessions() as session, session.begin():
            tenant = Tenant(name=name, **{k: v for k, v in fields.items() if v is not None})
            session.add(tenant)
        return tenant

    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        async with self.sessions() as session:
            return await session.get(Tenant, tenant_id)

    async def tenant_by_name(self, name: str) -> Tenant | None:
        async with self.sessions() as session:
            return (await session.execute(select(Tenant).where(Tenant.name == name))).scalar_one_or_none()

    async def list_tenants(self) -> list[Tenant]:
        async with self.sessions() as session:
            return list((await session.execute(select(Tenant).order_by(Tenant.created_at))).scalars())

    async def update_tenant(self, tenant_id: str, **fields: Any) -> Tenant | None:
        async with self.sessions() as session, session.begin():
            tenant = await session.get(Tenant, tenant_id)
            if tenant is None:
                return None
            for name, value in fields.items():
                setattr(tenant, name, value)
        self.invalidate()
        return tenant

    async def create_key(
        self, tenant_id: str, name: str, *, raw_key: str | None = None, **fields: Any
    ) -> tuple[str, ApiKey]:
        raw = raw_key or generate_key()
        async with self.sessions() as session, session.begin():
            if await session.get(Tenant, tenant_id) is None:
                raise LookupError(f"tenant {tenant_id} not found")
            key = ApiKey(
                tenant_id=tenant_id,
                name=name,
                prefix=raw[:14],
                key_hash=hash_key(raw, self.pepper),
                **{k: v for k, v in fields.items() if v is not None},
            )
            session.add(key)
        return raw, key

    async def list_keys(self, tenant_id: str | None = None) -> list[ApiKey]:
        async with self.sessions() as session:
            query = select(ApiKey).order_by(ApiKey.created_at)
            if tenant_id:
                query = query.where(ApiKey.tenant_id == tenant_id)
            return list((await session.execute(query)).scalars())

    async def update_key(self, key_id: str, **fields: Any) -> ApiKey | None:
        async with self.sessions() as session, session.begin():
            key = await session.get(ApiKey, key_id)
            if key is None:
                return None
            for name, value in fields.items():
                setattr(key, name, value)
        self.invalidate()
        return key

    async def revoke_key(self, key_id: str) -> ApiKey | None:
        return await self.update_key(key_id, revoked_at=datetime.now(UTC))

    async def ensure_bootstrap(self, raw_key: str, tenant_name: str) -> bool:
        """Create ``tenant_name`` and ``raw_key`` if no key exists yet (first start of a demo/dev stack)."""
        async with self.sessions() as session:
            if (await session.execute(select(ApiKey.id).limit(1))).first() is not None:
                return False
        try:
            tenant = await self.tenant_by_name(tenant_name) or await self.create_tenant(tenant_name)
            await self.create_key(tenant.id, "bootstrap", raw_key=raw_key)
        except IntegrityError:  # another worker/replica bootstrapped concurrently
            return False
        return True


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
