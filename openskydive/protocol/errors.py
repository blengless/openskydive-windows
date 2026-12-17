"""OpenSkydive wire protocol v1/v2 error codes and exceptions."""

from __future__ import annotations

from typing import Any

AUTH_FAILED = "auth_failed"
BAD_MESSAGE = "bad_message"
INVALID_FRAME = "invalid_frame"
FRAME_TOO_LARGE = "frame_too_large"
UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
INVALID_ACTION = "invalid_action"
UNSUPPORTED_ACTION = "unsupported_action"
UNSUPPORTED_CAPABILITY = "unsupported_capability"
STALE_OBSERVATION = "stale_observation"
TURN_IN_PROGRESS = "turn_in_progress"
MODEL_UNAVAILABLE = "model_unavailable"
RATE_LIMITED = "rate_limited"
QUOTA_EXCEEDED = "quota_exceeded"
CANCELLED = "cancelled"
SESSION_EXPIRED = "session_expired"
INTERNAL = "internal"

ALL_ERROR_CODES = {
    AUTH_FAILED,
    BAD_MESSAGE,
    INVALID_FRAME,
    FRAME_TOO_LARGE,
    UNSUPPORTED_MEDIA_TYPE,
    INVALID_ACTION,
    UNSUPPORTED_ACTION,
    UNSUPPORTED_CAPABILITY,
    STALE_OBSERVATION,
    TURN_IN_PROGRESS,
    MODEL_UNAVAILABLE,
    RATE_LIMITED,
    QUOTA_EXCEEDED,
    CANCELLED,
    SESSION_EXPIRED,
    INTERNAL,
}


class ProtocolError(ValueError):
    """Structured error matching openskydive.gateway.v1 error envelopes."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        request_id: str | None = None,
        turn_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code if code in ALL_ERROR_CODES else INTERNAL
        self.message = message
        self.retryable = bool(retryable)
        self.request_id = request_id
        self.turn_id = turn_id

    def to_payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        payload: dict[str, Any] = {"type": "error", "error": err}
        if self.request_id:
            payload["request_id"] = self.request_id
        if self.turn_id:
            payload["turn_id"] = self.turn_id
        return payload

    def to_error_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
