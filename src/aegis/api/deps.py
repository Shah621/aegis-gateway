"""Request helpers: authentication, bounded JSON bodies, responses."""

from __future__ import annotations

from typing import Any

import orjson
from fastapi import Request
from fastapi.responses import Response, StreamingResponse

from aegis.core.gateway import JSONOutcome, StreamOutcome
from aegis.errors import AuthenticationError, InvalidRequestError, PayloadTooLargeError
from aegis.storage.keys import Principal


def extract_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


async def authenticate(request: Request) -> Principal:
    key = extract_key(request)
    if not key:
        raise AuthenticationError("missing API key: send `Authorization: Bearer <key>`")
    principal = await request.app.state.keys.authenticate(key)
    if principal is None:
        raise AuthenticationError("invalid, expired or revoked API key")
    request.state.principal = principal
    return principal


async def read_json(request: Request, max_bytes: int) -> dict[str, Any]:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise PayloadTooLargeError(f"request body exceeds {max_bytes} bytes")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise PayloadTooLargeError(f"request body exceeds {max_bytes} bytes")
        chunks.append(chunk)
    try:
        body = orjson.loads(b"".join(chunks))
    except orjson.JSONDecodeError as exc:
        raise InvalidRequestError(f"invalid JSON body: {exc}") from exc
    if not isinstance(body, dict):
        raise InvalidRequestError("the request body must be a JSON object")
    return body


def lower_headers(request: Request) -> dict[str, str]:
    return {k.lower(): v for k, v in request.headers.items()}


def render(outcome: JSONOutcome | StreamOutcome, request_id: str) -> Response:
    headers = {**outcome.headers, "x-request-id": request_id}
    if isinstance(outcome, StreamOutcome):
        headers.update({"cache-control": "no-cache", "x-accel-buffering": "no"})
        return StreamingResponse(outcome.stream, media_type="text/event-stream", headers=headers)
    return Response(
        orjson.dumps(outcome.body), status_code=outcome.status, media_type="application/json", headers=headers
    )
