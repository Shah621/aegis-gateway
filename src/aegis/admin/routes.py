"""Control-plane API (``/admin/*``, bearer ``AEGIS_ADMIN_API_KEY``): tenants, API keys, usage reports,
deployment health and config reloads."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from aegis.errors import AuthenticationError, InvalidRequestError
from aegis.limits.limiter import period_bounds, period_key
from aegis.storage.keys import key_to_dict, tenant_to_dict
from aegis.storage.usage import spend_since, usage_report

Period = Literal["daily", "monthly", "total"]


async def require_admin(request: Request) -> None:
    expected = request.app.state.settings.admin_api_key
    if expected is None:
        raise HTTPException(status_code=404, detail="the admin API is disabled (set AEGIS_ADMIN_API_KEY)")
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
    if not hmac.compare_digest(token.encode(), expected.get_secret_value().encode()):
        raise AuthenticationError("invalid admin API key")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class TenantIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    rpm: int | None = Field(default=None, gt=0)
    tpm: int | None = Field(default=None, gt=0)
    budget_usd: float | None = Field(default=None, ge=0)
    budget_period: Period = "monthly"


class TenantPatch(BaseModel):
    rpm: int | None = Field(default=None, gt=0)
    tpm: int | None = Field(default=None, gt=0)
    budget_usd: float | None = Field(default=None, ge=0)
    budget_period: Period | None = None
    disabled: bool | None = None


class KeyIn(BaseModel):
    tenant_id: str | None = None
    tenant: str | None = None  # tenant name (alternative to tenant_id)
    name: str = Field(min_length=1, max_length=200)
    allowed_models: list[str] | None = None
    rpm: int | None = Field(default=None, gt=0)
    tpm: int | None = Field(default=None, gt=0)
    budget_usd: float | None = Field(default=None, ge=0)
    budget_period: Period = "monthly"
    expires_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class KeyPatch(BaseModel):
    name: str | None = None
    allowed_models: list[str] | None = None
    rpm: int | None = Field(default=None, gt=0)
    tpm: int | None = Field(default=None, gt=0)
    budget_usd: float | None = Field(default=None, ge=0)
    budget_period: Period | None = None
    expires_at: datetime | None = None


async def _broadcast_invalidation(request: Request) -> None:
    request.app.state.keys.invalidate()
    publisher = getattr(request.app.state, "publish_invalidation", None)
    if publisher is not None:
        await publisher()


@router.get("/tenants")
async def list_tenants(request: Request) -> dict[str, Any]:
    return {"data": [tenant_to_dict(t) for t in await request.app.state.keys.list_tenants()]}


@router.post("/tenants", status_code=201)
async def create_tenant(request: Request, payload: TenantIn) -> dict[str, Any]:
    keys = request.app.state.keys
    if await keys.tenant_by_name(payload.name) is not None:
        raise InvalidRequestError(f"tenant {payload.name!r} already exists", code="conflict")
    tenant = await keys.create_tenant(**payload.model_dump())
    return tenant_to_dict(tenant)


@router.patch("/tenants/{tenant_id}")
async def update_tenant(request: Request, tenant_id: str, payload: TenantPatch) -> dict[str, Any]:
    tenant = await request.app.state.keys.update_tenant(tenant_id, **payload.model_dump(exclude_unset=True))
    if tenant is None:
        raise HTTPException(status_code=404, detail="tenant not found")
    await _broadcast_invalidation(request)
    return tenant_to_dict(tenant)


@router.get("/keys")
async def list_keys(request: Request, tenant_id: str | None = None) -> dict[str, Any]:
    return {"data": [key_to_dict(k) for k in await request.app.state.keys.list_keys(tenant_id)]}


@router.post("/keys", status_code=201)
async def create_key(request: Request, payload: KeyIn) -> dict[str, Any]:
    keys = request.app.state.keys
    tenant_id = payload.tenant_id
    if tenant_id is None and payload.tenant:
        tenant = await keys.tenant_by_name(payload.tenant) or await keys.create_tenant(payload.tenant)
        tenant_id = tenant.id
    if tenant_id is None:
        raise InvalidRequestError("tenant_id or tenant is required", param="tenant_id")
    fields = payload.model_dump(exclude={"tenant_id", "tenant", "name", "metadata"})
    try:
        raw, key = await keys.create_key(tenant_id, payload.name, meta=payload.metadata, **fields)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**key_to_dict(key), "key": raw, "note": "store this key now - it cannot be shown again"}


@router.patch("/keys/{key_id}")
async def update_key(request: Request, key_id: str, payload: KeyPatch) -> dict[str, Any]:
    key = await request.app.state.keys.update_key(key_id, **payload.model_dump(exclude_unset=True))
    if key is None:
        raise HTTPException(status_code=404, detail="key not found")
    await _broadcast_invalidation(request)
    return key_to_dict(key)


@router.post("/keys/{key_id}/revoke")
async def revoke_key(request: Request, key_id: str) -> dict[str, Any]:
    key = await request.app.state.keys.revoke_key(key_id)
    if key is None:
        raise HTTPException(status_code=404, detail="key not found")
    await _broadcast_invalidation(request)
    return key_to_dict(key)


@router.get("/usage")
async def usage(
    request: Request,
    group_by: Literal["model", "key", "tenant", "deployment", "day"] = "model",
    since: datetime | None = None,
    until: datetime | None = None,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    rows = await usage_report(
        request.app.state.sessions, group_by=group_by, since=since, until=until, tenant_id=tenant_id
    )
    return {"group_by": group_by, "data": rows}


@router.get("/spend")
async def spend(
    request: Request,
    tenant_id: str,
    key_id: str | None = None,
    period: Period = Query(default="monthly"),
) -> dict[str, Any]:
    start, _ = period_bounds(period)
    ledger = await spend_since(
        request.app.state.sessions, since=start, tenant_id=None if key_id else tenant_id, key_id=key_id
    )
    tag = "{t:" + tenant_id + "}"
    counter_key = f"aegis:spend:{tag}:{'k:' + key_id if key_id else 't'}:{period_key(period)}"
    live = await request.app.state.limiter.spent(counter_key) / 1_000_000
    return {
        "tenant_id": tenant_id,
        "key_id": key_id,
        "period": period,
        "since": start.isoformat() if start else None,
        "ledger_usd": round(ledger, 6),
        "live_counter_usd": round(live, 6),
    }


@router.get("/deployments")
async def deployments(request: Request) -> dict[str, Any]:
    return {"data": request.app.state.health.snapshot(), "at": datetime.now(UTC).isoformat()}


@router.post("/config/reload")
async def reload_config(request: Request) -> dict[str, Any]:
    try:
        await request.app.state.reload_config()
    except (OSError, ValueError) as exc:
        raise InvalidRequestError(
            f"config rejected, the running config is unchanged: {exc}", code="invalid_config"
        ) from exc
    runtime = request.app.state.gateway.runtime
    return {"status": "reloaded", "models": [g.name for g in runtime.config.models]}
