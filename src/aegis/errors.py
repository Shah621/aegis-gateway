"""Gateway errors, rendered in the OpenAI error format: ``{"error": {"message", "type", "param", "code"}}``."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    status: int = 500
    type: str = "api_error"
    code: str | None = None

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status is not None:
            self.status = status
        if code is not None:
            self.code = code
        self.param = param
        self.headers = headers or {}

    def to_body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code}}


class InvalidRequestError(GatewayError):
    status, type, code = 400, "invalid_request_error", "invalid_request"


class AuthenticationError(GatewayError):
    status, type, code = 401, "authentication_error", "invalid_api_key"


class PermissionDeniedError(GatewayError):
    status, type, code = 403, "permission_error", "model_not_allowed"


class ModelNotFoundError(GatewayError):
    status, type, code = 404, "invalid_request_error", "model_not_found"


class PayloadTooLargeError(GatewayError):
    status, type, code = 413, "invalid_request_error", "payload_too_large"


class GuardrailError(GatewayError):
    status, type, code = 400, "invalid_request_error", "guardrail_violation"


class RateLimitError(GatewayError):
    status, type, code = 429, "rate_limit_error", "rate_limit_exceeded"


class BudgetExceededError(GatewayError):
    status, type, code = 429, "insufficient_quota", "budget_exceeded"


class UpstreamError(GatewayError):
    status, type, code = 502, "api_error", "upstream_error"


class UpstreamTimeoutError(GatewayError):
    status, type, code = 504, "api_error", "upstream_timeout"


class NoHealthyDeploymentError(GatewayError):
    status, type, code = 503, "api_error", "no_healthy_deployment"


class ProviderError(Exception):
    """A normalised failure from an upstream provider. ``retryable`` failures move on to the next deployment;
    client errors (bad request) are returned to the caller as-is."""

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        status: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
        body: dict[str, Any] | None = None,
        deployment: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind  # rate_limit | timeout | connection | server | client | auth | not_found | stream
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.body = body
        self.deployment = deployment

    @property
    def is_client_error(self) -> bool:
        return self.kind == "client"

    @property
    def counts_against_health(self) -> bool:
        """Failures that say something about the deployment (not about the request or a quota)."""
        return self.kind in {"timeout", "connection", "server", "auth", "not_found", "stream"}

    def to_gateway_error(self) -> GatewayError:
        if self.kind == "client":
            err: GatewayError = InvalidRequestError(f"upstream rejected the request: {self.message}")
            err.status = self.status or 400
            return err
        if self.kind == "timeout":
            return UpstreamTimeoutError(f"upstream timed out: {self.message}")
        if self.kind == "rate_limit":
            headers = {"retry-after": str(int(self.retry_after))} if self.retry_after else {}
            return RateLimitError(
                f"upstream rate limit: {self.message}", code="upstream_rate_limited", headers=headers
            )
        return UpstreamError(f"upstream error ({self.kind}): {self.message}")
