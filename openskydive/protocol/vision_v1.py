"""openskydive.vision.v1 — visual frame envelope, geometric validation, and audio stream framing."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image

from .errors import (
    FRAME_TOO_LARGE,
    INVALID_FRAME,
    UNSUPPORTED_MEDIA_TYPE,
    ProtocolError,
)

VISION_SCHEMA_VERSION = "openskydive.vision.v1"
ALLOWED_MIMES = {"image/jpeg", "image/webp", "image/png"}
DEFAULT_MAX_FRAME_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_MAX_MESSAGE_BYTES = 8 * 1024 * 1024  # 8 MiB
DEFAULT_MAX_WIDTH = 1920  # 1080p working frame; larger screens downscale uniformly
DEFAULT_JPEG_QUALITY = 72
MAX_ASPECT_RATIO_ERROR = 0.01  # 1% max tolerance per openskydive.vision.v1 §1.3

AUDIO_CODEC_PCM16 = "pcm_s16le"
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1


@dataclass
class FramePacket:
    session_id: str
    frame_seq: int
    capture_ts_ms: int
    mime: str
    width: int
    height: int
    screen_width: int
    screen_height: int
    data: bytes
    quality: int | None = None
    prev_frame_seq: int | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_pil(self) -> Image.Image:
        img = Image.open(BytesIO(self.data))
        img.load()
        return img.convert("RGB")

    def to_base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ProtocolError(INVALID_FRAME, f"Frame field '{name}' must be a positive integer")
    return val


def check_aspect_ratio(width: int, height: int, screen_width: int, screen_height: int) -> None:
    """Enforce openskydive.vision.v1 §1.3 uniform scaling (≤1% aspect error)."""
    frame_ratio = width / float(height)
    screen_ratio = screen_width / float(screen_height)
    rel_err = abs(frame_ratio - screen_ratio) / screen_ratio
    if rel_err > MAX_ASPECT_RATIO_ERROR:
        raise ProtocolError(
            INVALID_FRAME,
            f"Frame aspect ratio {width}x{height} ({frame_ratio:.4f}) deviates from logical screen "
            f"{screen_width}x{screen_height} ({screen_ratio:.4f}) by {rel_err * 100:.2f}% (> 1%)",
        )


def encode_frame_message(
    image: Image.Image,
    *,
    session_id: str,
    frame_seq: int,
    screen_size: tuple[int, int],
    capture_ts_ms: int | None = None,
    max_width: int = DEFAULT_MAX_WIDTH,
    quality: int = DEFAULT_JPEG_QUALITY,
    mime: str = "image/jpeg",
    prev_frame_seq: int | None = None,
    telemetry: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Scale uniformly (no crop/letterbox), encode, and build a vision.v1 ``frame`` message."""
    if mime not in ALLOWED_MIMES:
        raise ProtocolError(UNSUPPORTED_MEDIA_TYPE, f"Unsupported frame mime '{mime}'")
    screen_w, screen_h = int(screen_size[0]), int(screen_size[1])
    if screen_w <= 0 or screen_h <= 0:
        raise ProtocolError(INVALID_FRAME, "screen_size dimensions must be positive")

    t0 = time.perf_counter()
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if max_width > 0 and rgb.width > max_width:
        scale = max_width / float(rgb.width)
        target_w = max_width
        target_h = max(1, int(round(rgb.height * scale)))
        # BOX area-averaging is both faster than BILINEAR on 4K downscales and avoids
        # thin-stroke text aliasing on Chinese/small UI labels.
        rgb = rgb.resize((target_w, target_h), Image.BOX)

    check_aspect_ratio(rgb.width, rgb.height, screen_w, screen_h)

    buf = BytesIO()
    fmt = {"image/jpeg": "JPEG", "image/webp": "WEBP", "image/png": "PNG"}[mime]
    save_kwargs: dict[str, Any] = {}
    if fmt in {"JPEG", "WEBP"}:
        save_kwargs["quality"] = max(10, min(95, int(quality)))
    rgb.save(buf, format=fmt, **save_kwargs)
    raw_bytes = buf.getvalue()
    encode_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    merged_telemetry = dict(telemetry or {})
    merged_telemetry.setdefault("encode_ms", encode_ms)

    msg: dict[str, Any] = {
        "type": "frame",
        "session_id": session_id,
        "frame_seq": int(frame_seq),
        "capture_ts_ms": int(capture_ts_ms if capture_ts_ms is not None else time.time() * 1000),
        "mime": mime,
        "width": rgb.width,
        "height": rgb.height,
        "screen_width": screen_w,
        "screen_height": screen_h,
        "quality": quality if fmt in {"JPEG", "WEBP"} else None,
        "data": base64.b64encode(raw_bytes).decode("ascii"),
        "telemetry": merged_telemetry,
    }
    if msg["quality"] is None:
        msg.pop("quality")
    if prev_frame_seq is not None:
        msg["prev_frame_seq"] = int(prev_frame_seq)
    return msg, raw_bytes


def validate_frame_message(
    msg: dict[str, Any],
    *,
    expected_session_id: str | None = None,
    last_frame_seq: int | None = None,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> FramePacket:
    """Validate an inbound ``openskydive.vision.v1`` frame message on the gateway."""
    if not isinstance(msg, dict) or msg.get("type") != "frame":
        raise ProtocolError(INVALID_FRAME, "Expected a frame message")
    session_id = msg.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ProtocolError(INVALID_FRAME, "frame.session_id must be a non-empty string")
    if expected_session_id is not None and session_id != expected_session_id:
        raise ProtocolError(INVALID_FRAME, f"Unknown or mismatched session_id '{session_id}'")

    frame_seq = msg.get("frame_seq")
    if isinstance(frame_seq, bool) or not isinstance(frame_seq, int) or frame_seq < 0:
        raise ProtocolError(INVALID_FRAME, "frame.frame_seq must be a non-negative integer")
    if last_frame_seq is not None and frame_seq <= last_frame_seq:
        raise ProtocolError(
            INVALID_FRAME,
            f"frame_seq must be strictly increasing (got {frame_seq} <= {last_frame_seq})",
        )

    capture_ts_ms = _require_pos_int(msg.get("capture_ts_ms"), "capture_ts_ms")
    width = _require_pos_int(msg.get("width"), "width")
    height = _require_pos_int(msg.get("height"), "height")
    screen_width = _require_pos_int(msg.get("screen_width"), "screen_width")
    screen_height = _require_pos_int(msg.get("screen_height"), "screen_height")

    mime = msg.get("mime")
    if not isinstance(mime, str) or mime not in ALLOWED_MIMES:
        raise ProtocolError(UNSUPPORTED_MEDIA_TYPE, f"Unsupported frame mime '{mime}'")

    check_aspect_ratio(width, height, screen_width, screen_height)

    data_b64 = msg.get("data")
    if not isinstance(data_b64, str) or not data_b64:
        raise ProtocolError(INVALID_FRAME, "frame.data must be a non-empty base64 string")
    # Quick base64 byte-size upper bound check before decoding.
    estimated_bytes = (len(data_b64) * 3) // 4
    if estimated_bytes > max_frame_bytes + 4:
        raise ProtocolError(
            FRAME_TOO_LARGE,
            f"Frame size exceeds limit of {max_frame_bytes} bytes",
        )
    try:
        raw_bytes = base64.b64decode(data_b64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(INVALID_FRAME, f"frame.data is not valid base64: {exc}") from exc

    if len(raw_bytes) > max_frame_bytes:
        raise ProtocolError(
            FRAME_TOO_LARGE,
            f"Decoded frame size {len(raw_bytes)} exceeds limit {max_frame_bytes}",
        )

    # Verify decoded image header matches declared mime and pixel dimensions (openskydive.vision.v1 §1.3).
    expected_fmt = {"image/jpeg": "JPEG", "image/webp": "WEBP", "image/png": "PNG"}[mime]
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            actual_fmt = (probe.format or "").upper()
            actual_w, actual_h = probe.size
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(INVALID_FRAME, f"frame.data is not a valid image: {exc}") from exc

    if actual_fmt != expected_fmt:
        raise ProtocolError(
            UNSUPPORTED_MEDIA_TYPE,
            f"Decoded image format '{actual_fmt or 'unknown'}' does not match declared mime '{mime}'",
        )
    if actual_w * actual_h > 16_777_216:
        raise ProtocolError(FRAME_TOO_LARGE, f"Image dimensions {actual_w}x{actual_h} exceed pixel limit")
    if actual_w != width or actual_h != height:
        raise ProtocolError(
            INVALID_FRAME,
            f"Decoded image dimensions {actual_w}x{actual_h} do not match declared {width}x{height}",
        )

    prev_seq = msg.get("prev_frame_seq")
    if prev_seq is not None:
        if isinstance(prev_seq, bool) or not isinstance(prev_seq, int) or prev_seq < 0:
            raise ProtocolError(INVALID_FRAME, "frame.prev_frame_seq must be a non-negative integer")
        if prev_seq >= frame_seq:
            raise ProtocolError(
                INVALID_FRAME,
                f"frame.prev_frame_seq ({prev_seq}) must be strictly less than frame_seq ({frame_seq})",
            )

    quality = msg.get("quality")
    if quality is not None and (isinstance(quality, bool) or not isinstance(quality, int)):
        quality = None
    telemetry = msg.get("telemetry") if isinstance(msg.get("telemetry"), dict) else {}

    return FramePacket(
        session_id=session_id,
        frame_seq=frame_seq,
        capture_ts_ms=capture_ts_ms,
        mime=mime,
        width=width,
        height=height,
        screen_width=screen_width,
        screen_height=screen_height,
        data=raw_bytes,
        quality=quality,
        prev_frame_seq=prev_seq,
        telemetry=dict(telemetry),
    )


def audio_start_message(
    session_id: str,
    *,
    codec: str = AUDIO_CODEC_PCM16,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    channels: int = AUDIO_CHANNELS,
) -> dict[str, Any]:
    return {
        "type": "audio.start",
        "session_id": session_id,
        "codec": codec,
        "sample_rate": sample_rate,
        "channels": channels,
    }


def audio_end_message(session_id: str) -> dict[str, Any]:
    return {"type": "audio.end", "session_id": session_id}
