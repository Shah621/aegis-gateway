"""OpenAI-compatible endpoints: chat completions (streaming and not), embeddings, models."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response

from aegis.api.deps import authenticate, lower_headers, read_json, render
from aegis.storage.keys import Principal

router = APIRouter()


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, principal: Principal = Depends(authenticate)) -> Response:
    body = await read_json(request, request.app.state.settings.max_request_bytes)
    outcome = await request.app.state.gateway.chat(
        principal, body, lower_headers(request), request.state.request_id
    )
    return render(outcome, request.state.request_id)


@router.post("/v1/embeddings")
async def embeddings(request: Request, principal: Principal = Depends(authenticate)) -> Response:
    body = await read_json(request, request.app.state.settings.max_request_bytes)
    outcome = await request.app.state.gateway.embeddings(principal, body, request.state.request_id)
    return render(outcome, request.state.request_id)


@router.get("/v1/models")
async def models(request: Request, principal: Principal = Depends(authenticate)) -> dict[str, Any]:
    runtime = request.app.state.gateway.runtime
    created = int(time.time())
    data = []
    for group in runtime.config.models:
        for name in (group.name, *group.aliases):
            if principal.may_use(group.name, name):
                data.append(
                    {
                        "id": name,
                        "object": "model",
                        "created": created,
                        "owned_by": "aegis-gateway",
                        "aegis": {
                            "group": group.name,
                            "mode": group.mode,
                            "deployments": len(group.deployments),
                        },
                    }
                )
    return {"object": "list", "data": data}
