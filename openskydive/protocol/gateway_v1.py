"""openskydive.gateway.v1 — WebSocket gateway wire message builders and constants."""

from __future__ import annotations

import platform
import time
from typing import Any

from .. import __version__
from .actions_v2 import ACTIONS_SCHEMA_VERSION, CANONICAL_ACTION_TYPES, COORDINATE_SPACE
from .vision_v1 import (
    AUDIO_CHANNELS,
    AUDIO_CODEC_PCM16,
    AUDIO_SAMPLE_RATE,
    DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_MAX_MESSAGE_BYTES,
    DEFAULT_MAX_WIDTH,
)

GATEWAY_PROTOCOL_VERSION = 1
GATEWAY_SUBPROTOCOL = "openskydive.gateway.v1"
GATEWAY_WS_PATH = "/gateway/v1/ws"
DEFAULT_HEARTBEAT_MS = 15000
DEFAULT_RESUME_WINDOW_S = 60.0


def now_ms() -> int:
    return int(time.time() * 1000)


def build_hello(
    *,
    client_name: str = "openskydive-desktop",
    client_version: str = __version__,
    client_platform: str | None = None,
    max_width: int = DEFAULT_MAX_WIDTH,
    resume: dict[str, Any] | None = None,
    audio: bool = True,
) -> dict[str, Any]:
    plat = client_platform or platform.system().lower() or "unknown"
    caps: dict[str, Any] = {
        "coordinate_space": COORDINATE_SPACE,
        "actions": list(CANONICAL_ACTION_TYPES),
        "video": {"formats": ["image/jpeg", "image/webp"], "max_width": max_width},
    }
    if audio:
        caps["audio"] = {
            "codec": AUDIO_CODEC_PCM16,
            "sample_rate": AUDIO_SAMPLE_RATE,
            "channels": AUDIO_CHANNELS,
        }
    msg: dict[str, Any] = {
        "type": "hello",
        "v": GATEWAY_PROTOCOL_VERSION,
        "client": {"name": client_name, "version": client_version, "platform": plat},
        "capabilities": caps,
    }
    if resume:
        msg["resume"] = resume
    return msg


def build_welcome(
    connection_id: str,
    *,
    modes: list[str] | None = None,
    temporal_frames: int = 2,
    streaming_actions: bool = True,
    max_fps: int = 15,
    heartbeat_ms: int = DEFAULT_HEARTBEAT_MS,
    resumed_session_id: str | None = None,
    replayed_events: int = 0,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "type": "welcome.resume" if resumed_session_id else "welcome",
        "v": GATEWAY_PROTOCOL_VERSION,
        "connection_id": connection_id,
        "server_time_ms": now_ms(),
        "heartbeat_ms": heartbeat_ms,
        "limits": {
            "max_frame_bytes": DEFAULT_MAX_FRAME_BYTES,
            "max_fps": max_fps,
            "max_message_bytes": DEFAULT_MAX_MESSAGE_BYTES,
        },
        "capabilities": {
            "coordinate_space": COORDINATE_SPACE,
            "action_schema": ACTIONS_SCHEMA_VERSION,
            "modes": modes or ["step", "realtime"],
            "temporal_frames": temporal_frames,
            "streaming_actions": streaming_actions,
        },
    }
    if resumed_session_id:
        msg["session_id"] = resumed_session_id
        msg["replayed_events"] = replayed_events
    return msg


def build_session_create(
    *,
    request_id: str,
    task: str,
    mode: str = "step",
    instructions: str = "",
    profile: str = "auto",
    vision: bool = True,
    temporal_frames: int = 2,
    streaming_actions: bool = True,
    audio: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "type": "session.create",
        "request_id": request_id,
        "mode": mode,
        "task": task,
        "instructions": instructions,
        "profile": profile,
        "requirements": {
            "vision": vision,
            "temporal_frames": temporal_frames,
            "streaming_actions": streaming_actions,
            "audio": audio,
        },
    }
    if metadata:
        msg["metadata"] = metadata
    return msg


def build_turn_request(
    *,
    session_id: str,
    turn_id: str,
    obs_seq: int,
    step: int,
    include_prev: bool = True,
    history: list[dict[str, Any]] | None = None,
    user_messages: list[str] | None = None,
    memories: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "type": "turn.request",
        "session_id": session_id,
        "turn_id": turn_id,
        "obs_seq": int(obs_seq),
        "step": int(step),
        "include_prev": bool(include_prev),
        "history": list(history or []),
        "user_messages": list(user_messages or []),
        "memories": list(memories or []),
    }
    if metadata:
        msg["metadata"] = metadata
    return msg


def build_action_result(
    *,
    session_id: str,
    turn_id: str,
    action_id: str,
    ok: bool,
    detail: str,
    latency_ms: float = 0.0,
    denied: bool = False,
    blocked: bool = False,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "type": "action.result",
        "session_id": session_id,
        "turn_id": turn_id,
        "action_id": action_id,
        "ok": bool(ok),
        "detail": detail,
        "latency_ms": round(float(latency_ms), 2),
    }
    if denied:
        msg["denied"] = True
    if blocked:
        msg["blocked"] = True
    return msg
