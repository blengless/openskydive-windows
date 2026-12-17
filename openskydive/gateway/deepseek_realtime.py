"""DeepSeek multimodal / simulated full-duplex realtime adapter (openskydive.gateway.v1).

Purpose
-------
Supports both native multimodal DeepSeek endpoints (e.g. ``deepseek-flash``)
and text-only DeepSeek endpoints (e.g. ``deepseek-chat``) behind the unified
``openskydive.gateway.v1`` realtime interface:

* Accepts continuous 1–10 FPS ``frame`` streams and binary PCM16 audio streams
  in memory (zero disk persistence).
* Sends current (+ optional previous) desktop frames via OpenAI-compatible
  ``image_url`` blocks by default; if an endpoint rejects images or
  ``response_format`` with HTTP 400/422, caches the discovered capability on
  the session and falls back cleanly without repeating failed probes.
* Strictly enforces ``openskydive.actions.v2`` ``norm1000`` bounds (rejecting
  out-of-range, non-finite, or boolean coordinates rather than silently clamping).
"""

from __future__ import annotations

import array
import asyncio
import codecs
import json
import logging
import math
import time
from collections import deque
from typing import Any, AsyncIterator

import aiohttp
from PIL import Image

from ..actions import TYPE_ALIASES, _extract_json_object
from ..json_stream import JsonObjectStream
from ..protocol import (
    COORDINATE_SPACE,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    RATE_LIMITED,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    canonicalize_key_chord,
    validate_norm1000_action,
)
from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
)

logger = logging.getLogger("openskydive.gateway.deepseek")

DEEPSEEK_NORM1000_SYSTEM_PROMPT = """\
You are OpenSkydive, a real-time computer-use assistant connected to a live desktop stream.
You MUST reply with a single valid json object and nothing else.
Example json response:
{"thought":"Click the Notes icon to open Notes","message":"Opening Notes now.","action":{"type":"click","x":60,"y":95,"label":"Notes icon"}}

Batched 2-step example json response:
{"thought":"Focus note and type text","message":"Typing your note.","actions":[{"type":"click","x":360,"y":280,"label":"Notes editor"},{"type":"type","text":"hello"}]}

All coordinates MUST use norm1000 integers in [0, 999] (0,0 = top-left, 999,999 = bottom-right, 500,500 = screen center).
Allowed canonical action types (openskydive.actions.v2):
- {"type":"click","x":0..999,"y":0..999,"label":"<target description>"}
- {"type":"double_click","x":0..999,"y":0..999,"label":"<target>"}
- {"type":"right_click","x":0..999,"y":0..999,"label":"<target>"}
- {"type":"move","x":0..999,"y":0..999}
- {"type":"drag","x":0..999,"y":0..999,"to_x":0..999,"to_y":0..999,"label":"<target>"}
- {"type":"scroll","amount":int(-50..50 non-zero),"x":0..999,"y":0..999}
- {"type":"type","text":"..."}
- {"type":"key","keys":"ctrl+s"}   (lowercase canonical mods in order: ctrl, alt, shift, meta)
- {"type":"wait","duration_ms":0..30000}
- {"type":"annotate","shape":"circle|arrow|rect|highlight|text","x":0..999,"y":0..999,"to_x":0..999,"to_y":0..999,"text":"...","ttl_ms":3000}
- {"type":"ask","text":"question for the user"}
- {"type":"done","text":"short completion summary"}
- {"type":"noop","text":"brief observation"}

Rules:
- Output strictly valid json matching the schema above. Never output plain text outside the json object.
- Keep "message" crisp and conversational (1 short sentence).
- Always include a clear "label" on click/drag so the client safety layer can inspect sensitive actions.
- If the user interrupts with new instructions, immediately adapt to the latest instruction.
- If the task is complete (or confirmed by desktop state/history), emit {"type":"done","text":"..."}."""


def _thumbnail_bytes(packet: FramePacket) -> bytes:
    img = packet.to_pil().convert("L").resize((64, 40), Image.BILINEAR)
    return img.tobytes()


def _frame_delta_pct(prev_thumb: bytes | None, curr_thumb: bytes) -> float:
    if prev_thumb is None or len(prev_thumb) != len(curr_thumb) or not curr_thumb:
        return 100.0
    diff = sum(abs(a - b) for a, b in zip(prev_thumb, curr_thumb))
    return round((diff / (len(curr_thumb) * 255.0)) * 100.0, 2)


def _pcm16_rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm[: n * 2])
    mean_sq = sum(s * s for s in samples) / float(n)
    return round(math.sqrt(mean_sq) / 32768.0, 4)


def _extract_text_parts(value: Any) -> str:
    """Extract text from either a plain string or OpenAI-style multimodal content blocks."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    if isinstance(value, dict):
        txt = value.get("text") or value.get("content")
        return txt if isinstance(txt, str) else ""
    return ""


async def _iter_json_events(resp: aiohttp.ClientResponse) -> AsyncIterator[tuple[dict[str, Any] | None, str]]:
    """Robustly iterate JSON events from SSE (with or without blank lines), NDJSON, or plain JSON."""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "application/json" in ctype and "event-stream" not in ctype:
        raw_text = await resp.text()
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                yield parsed, raw_text
                return
        except ValueError:
            pass
        yield None, raw_text
        return

    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buf = ""
    pending_data: list[str] = []

    def _parse_candidate(candidate: str) -> dict[str, Any] | None:
        s = candidate.strip()
        if not s or s == "[DONE]":
            return None
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else None
        except ValueError:
            return None

    async for chunk in resp.content.iter_any():
        buf += decoder.decode(chunk)
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            stripped = line.strip()
            if not stripped:
                if pending_data:
                    joined = "\n".join(pending_data)
                    pending_data.clear()
                    yield _parse_candidate(joined), joined
                continue
            if stripped.startswith(":"):
                continue
            if stripped.startswith("data:"):
                payload = stripped[5:].strip()
                if payload == "[DONE]":
                    if pending_data:
                        joined = "\n".join(pending_data)
                        pending_data.clear()
                        yield _parse_candidate(joined), joined
                    return
                obj = _parse_candidate(payload)
                if obj is not None:
                    if pending_data:
                        prev = "\n".join(pending_data)
                        pending_data.clear()
                        prev_obj = _parse_candidate(prev)
                        if prev_obj is not None:
                            yield prev_obj, prev
                    yield obj, payload
                else:
                    pending_data.append(payload)
                    joined = "\n".join(pending_data)
                    combined = _parse_candidate(joined)
                    if combined is not None:
                        pending_data.clear()
                        yield combined, joined
                continue
            # Support NDJSON and multi-line pretty-printed raw JSON bodies.
            if stripped.startswith("{") or pending_data:
                if not pending_data:
                    obj = _parse_candidate(stripped)
                    if obj is not None:
                        yield obj, stripped
                        continue
                pending_data.append(stripped)
                joined = "\n".join(pending_data)
                combined = _parse_candidate(joined)
                if combined is not None:
                    pending_data.clear()
                    yield combined, joined

    tail = (buf + decoder.decode(b"", final=True)).strip()
    if tail:
        if tail.startswith("data:"):
            tail = tail[5:].strip()
        if tail and tail != "[DONE]":
            obj = _parse_candidate(tail)
            if obj is not None and not pending_data:
                yield obj, tail
            else:
                pending_data.append(tail)
    if pending_data:
        joined = "\n".join(pending_data)
        pending_data.clear()
        yield _parse_candidate(joined), joined


def _strict_int_no_clamp(val: Any, field_name: str) -> int:
    """Parse an integer or finite numeric string without clamping or accepting booleans."""
    if isinstance(val, bool):
        raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' cannot be boolean")
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be finite")
        return int(round(val))
    if isinstance(val, str):
        s = val.strip()
        try:
            f = float(s)
        except ValueError as exc:
            raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be numeric, got {val!r}") from exc
        if not math.isfinite(f):
            raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be finite")
        return int(round(f))
    raise ProtocolError(INVALID_ACTION, f"Field '{field_name}' must be an integer, got {type(val).__name__}")


def _coerce_norm1000_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize aliases/stringified numbers without clamping out-of-range coordinates."""
    cleaned = {str(k).strip().lower(): v for k, v in raw.items()}
    raw_type = str(cleaned.get("type") or cleaned.get("action_type") or "").strip().lower().replace(" ", "_")
    raw_type = TYPE_ALIASES.get(raw_type, raw_type)
    cleaned["type"] = raw_type

    # Tolerate coordinate pair fields like coordinate/point/pos: [x, y].
    for pair_key in ("coordinate", "coordinates", "point", "pos"):
        pair = cleaned.get(pair_key)
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            cleaned.setdefault("x", pair[0])
            cleaned.setdefault("y", pair[1])

    for coord_key in ("x", "y", "to_x", "to_y"):
        if coord_key in cleaned and cleaned[coord_key] is not None:
            cleaned[coord_key] = _strict_int_no_clamp(cleaned[coord_key], coord_key)

    if raw_type == "drag" and isinstance(cleaned.get("path"), list):
        cleaned["path"] = [
            [_strict_int_no_clamp(pt[0], "path.x"), _strict_int_no_clamp(pt[1], "path.y")]
            if isinstance(pt, (list, tuple)) and len(pt) == 2
            else pt
            for pt in cleaned["path"]
        ]

    if raw_type == "key" and cleaned.get("keys"):
        keys = cleaned["keys"]
        if isinstance(keys, (list, tuple)):
            keys = "+".join(str(k) for k in keys)
        cleaned["keys"] = canonicalize_key_chord(str(keys))

    if raw_type == "scroll" and cleaned.get("amount") is not None:
        cleaned["amount"] = _strict_int_no_clamp(cleaned["amount"], "amount")

    if raw_type == "wait" and cleaned.get("duration_ms") is not None:
        cleaned["duration_ms"] = _strict_int_no_clamp(cleaned["duration_ms"], "duration_ms")

    if raw_type == "annotate" and cleaned.get("ttl_ms") is not None:
        cleaned["ttl_ms"] = _strict_int_no_clamp(cleaned["ttl_ms"], "ttl_ms")

    return validate_norm1000_action(cleaned)


def _extract_norm_plans(obj_text: str) -> list[tuple[str, str, dict[str, Any]]]:
    """Parse one model JSON object into a list of (thought, message, norm1000_action)."""
    data = _extract_json_object(obj_text)
    thought = str(data.get("thought") or "").strip()
    message = str(data.get("message") or "").strip()
    out: list[tuple[str, str, dict[str, Any]]] = []

    raw_actions = data.get("actions")
    if isinstance(raw_actions, list) and raw_actions:
        for idx, item in enumerate(raw_actions):
            if not isinstance(item, dict):
                continue
            norm = _coerce_norm1000_dict(item)
            out.append((thought if idx == 0 else "", message if idx == 0 else "", norm))
        return out

    raw_action = data.get("action")
    if isinstance(raw_action, dict):
        norm = _coerce_norm1000_dict(raw_action)
        out.append((thought, message, norm))
        return out

    if "type" in data:
        norm = _coerce_norm1000_dict(data)
        out.append((thought, message, norm))
    return out


class _DeepSeekRealtimeSession(AdapterSession):
    def __init__(
        self,
        cfg: SessionConfig,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 60.0,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

        self._http: aiohttp.ClientSession | None = None
        self._cancelled_turns: deque[str] = deque(maxlen=128)
        self._active_turn_id: str | None = None
        self._active_resp: aiohttp.ClientResponse | None = None

        # Cached endpoint capabilities discovered on the first turn (avoid repeating 400/422 probes).
        self._cached_mode: tuple[bool, bool, bool] | None = None  # (with_images, with_json_mode, with_stream_opts)

        # Continuous media stream state (memory-only, zero disk persistence).
        self._frames_received: int = 0
        self._frame_times: deque[float] = deque(maxlen=20)
        self._last_thumb: bytes | None = None
        self._last_delta_pct: float = 100.0
        self._latest_frame: FramePacket | None = None

        self._audio_chunks: int = 0
        self._audio_bytes: int = 0
        self._last_audio_rms: float = 0.0

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=20, sock_read=self.timeout_s)
            self._http = aiohttp.ClientSession(timeout=timeout)
        return self._http

    async def push_frame(self, frame: FramePacket) -> None:
        self._latest_frame = frame
        self._frames_received += 1
        now = time.monotonic()
        self._frame_times.append(now)
        try:
            thumb = await asyncio.to_thread(_thumbnail_bytes, frame)
            self._last_delta_pct = _frame_delta_pct(self._last_thumb, thumb)
            self._last_thumb = thumb
        except Exception:  # noqa: BLE001
            pass

    async def push_audio(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        self._audio_chunks += 1
        self._audio_bytes += len(pcm16)
        self._last_audio_rms = _pcm16_rms(pcm16)

    def _measured_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 0.01:
            return 0.0
        return round((len(self._frame_times) - 1) / span, 2)

    def _build_user_prompt(self, req: TurnRequest) -> str:
        frame = req.frame
        meta = dict(self.cfg.metadata)
        meta.update(req.metadata)
        mode = meta.get("mode", "real")

        lines = [
            f"Task: {self.cfg.task}",
            f"Step: {req.step} | Mode: {self.cfg.mode} ({mode} desktop)",
            f"Screen: {frame.screen_width}x{frame.screen_height} (encoded {frame.width}x{frame.height})",
            (
                f"Live stream telemetry: obs_seq={req.obs_seq}, total_frames={self._frames_received}, "
                f"stream_fps={self._measured_fps()}, frame_pixel_delta={self._last_delta_pct}%, "
                f"mic_audio_bytes={self._audio_bytes}, mic_rms={self._last_audio_rms}"
            ),
        ]
        if meta.get("active_window"):
            lines.append(f"Active window: {meta['active_window']}")
        if meta.get("active_app"):
            lines.append(f"Active app: {meta['active_app']}")

        targets = meta.get("targets")
        if isinstance(targets, dict) and targets:
            w, h = max(1, frame.screen_width - 1), max(1, frame.screen_height - 1)
            norm_targets: dict[str, list[int]] = {}
            for name, rect in targets.items():
                if isinstance(rect, (list, tuple)) and len(rect) == 4:
                    cx = int(round(((rect[0] + rect[2]) / 2.0) * 999 / w))
                    cy = int(round(((rect[1] + rect[3]) / 2.0) * 999 / h))
                    norm_targets[str(name)] = [max(0, min(999, cx)), max(0, min(999, cy))]
            if norm_targets:
                lines.append("Interactive desktop targets (name -> [norm_x, norm_y]):")
                lines.append(json.dumps(norm_targets, ensure_ascii=False))

        vstate = meta.get("virtual_state")
        if isinstance(vstate, dict) and vstate:
            lines.append("Live desktop state:")
            lines.append(json.dumps(vstate, ensure_ascii=False))

        if req.history:
            lines.append("Recent steps:")
            for item in req.history[-12:]:
                st = item.get("step", "?")
                ok = "ok" if item.get("ok") else "FAILED/DENIED"
                desc = item.get("describe") or item.get("action", {}).get("type", "?")
                lines.append(f"- #{st} {desc} -> {ok}: {item.get('detail', '')}")

        if req.user_messages:
            lines.append("URGENT live user interruption / guidance (highest priority):")
            for msg in req.user_messages:
                lines.append(f"- {msg}")

        if req.memories:
            lines.append("Saved user memories:")
            for mem in req.memories[-10:]:
                lines.append(f"- {mem}")

        lines.append("Return the next norm1000 JSON action object now.")
        return "\n".join(lines)

    def _build_vision_content(self, req: TurnRequest, user_text: str) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if req.include_prev and req.prev_frame is not None:
            prev_mime = req.prev_frame.mime or "image/jpeg"
            blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{prev_mime};base64,{req.prev_frame.to_base64()}"},
                }
            )
        curr_mime = req.frame.mime or "image/jpeg"
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{curr_mime};base64,{req.frame.to_base64()}"},
            }
        )
        blocks.append({"type": "text", "text": user_text})
        return blocks

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if not self.api_key:
            yield AdapterEvent(
                "error",
                {
                    "code": MODEL_UNAVAILABLE,
                    "message": "DEEPSEEK_API_KEY is not configured on the inference gateway.",
                    "retryable": False,
                },
            )
            return

        system_prompt = DEEPSEEK_NORM1000_SYSTEM_PROMPT
        if self.cfg.instructions.strip():
            system_prompt += f"\n\nCustom instructions:\n{self.cfg.instructions.strip()}"

        user_text = self._build_user_prompt(req)
        vision_content = self._build_vision_content(req, user_text)
        is_reasoner = "reasoner" in self.model.lower() or "r1" in self.model.lower()
        max_tokens = 2048 if is_reasoner else 1024

        def _make_payload(mode_tuple: tuple[bool, bool, bool]) -> dict[str, Any]:
            with_images, with_json_mode, with_stream_opts = mode_tuple
            p: dict[str, Any] = {
                "model": self.model,
                "stream": True,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": vision_content if with_images else user_text},
                ],
            }
            if not is_reasoner:
                p["temperature"] = 0.1
                if with_json_mode:
                    p["response_format"] = {"type": "json_object"}
            if with_stream_opts:
                p["stream_options"] = {"include_usage": True}
            return p

        all_modes: list[tuple[bool, bool, bool]] = [
            (True, True, True),
            (True, False, False),
            (False, True, True),
            (False, False, False),
        ]
        if self._cached_mode is not None:
            candidate_modes = [self._cached_mode] + [m for m in all_modes if m != self._cached_mode]
        else:
            candidate_modes = all_modes

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        http = await self._ensure_http()
        scanner = JsonObjectStream()
        fallback_parts: list[str] = []
        reasoning_buf = ""
        raw_samples: list[str] = []
        raw_event_count = 0
        resp_ctype = ""
        action_count = 0
        finish_reason = "actions"
        terminated = False
        usage_payload: dict[str, int] | None = None
        parse_errors: list[str] = []

        def _drain_objects(objects: list[str]) -> list[AdapterEvent]:
            nonlocal action_count, finish_reason, terminated
            out: list[AdapterEvent] = []
            for obj_text in objects:
                if terminated:
                    break
                try:
                    plans = _extract_norm_plans(obj_text)
                except Exception as exc:  # noqa: BLE001
                    parse_errors.append(str(exc))
                    continue
                for thought, message, norm_action in plans:
                    if terminated:
                        break
                    if thought:
                        out.append(AdapterEvent("thought", {"text": thought}))
                    if message:
                        out.append(AdapterEvent("message", {"text": message}))
                    out.append(
                        AdapterEvent(
                            "action",
                            {"action": norm_action, "thought": thought, "message": message},
                        )
                    )
                    action_count += 1
                    atype = norm_action["type"]
                    if atype in TERMINAL_ACTION_TYPES:
                        finish_reason = atype
                        terminated = True
                        break
                    if atype == "noop" and action_count == 1:
                        finish_reason = "noop"
            return out

        self._active_turn_id = req.turn_id
        try:
            for attempt_idx, mode_tuple in enumerate(candidate_modes):
                if req.turn_id in self._cancelled_turns:
                    raise asyncio.CancelledError()
                payload = _make_payload(mode_tuple)
                async with http.post(url, json=payload, headers=headers) as resp:
                    self._active_resp = resp
                    resp_ctype = resp.headers.get("Content-Type", "")
                    if resp.status in {400, 422} and attempt_idx + 1 < len(candidate_modes):
                        err_txt = (await resp.text())[:200]
                        logger.info(
                            "DeepSeek mode %s got HTTP %d (%s); falling back",
                            mode_tuple,
                            resp.status,
                            err_txt,
                        )
                        continue
                    if resp.status >= 400:
                        body = (await resp.text())[:300]
                        code = RATE_LIMITED if resp.status == 429 else MODEL_UNAVAILABLE
                        retryable = resp.status in {429, 500, 502, 503, 504}
                        yield AdapterEvent(
                            "error",
                            {
                                "code": code,
                                "message": f"DeepSeek HTTP {resp.status}: {body}",
                                "retryable": retryable,
                            },
                        )
                        return

                    # Cache first accepted request shape to avoid repeated 400/422 probes.
                    self._cached_mode = mode_tuple

                    async for event, raw_line in _iter_json_events(resp):
                        if req.turn_id in self._cancelled_turns:
                            raise asyncio.CancelledError()
                        raw_event_count += 1
                        if len(raw_samples) < 3 and raw_line:
                            raw_samples.append(raw_line[:180])
                        if event is None:
                            continue
                        if isinstance(event.get("usage"), dict):
                            u = event["usage"]
                            pt = int(u.get("prompt_tokens") or 0)
                            ct = int(u.get("completion_tokens") or 0)
                            tt = int(u.get("total_tokens") or (pt + ct))
                            usage_payload = {"input_tokens": pt, "output_tokens": ct, "total_tokens": tt}
                        if terminated:
                            # Drain trailing events so the final usage chunk is captured.
                            continue
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice0 = choices[0] or {}
                        delta = choice0.get("delta") or choice0.get("message") or {}
                        r_content = _extract_text_parts(delta.get("reasoning_content"))
                        if r_content and len(reasoning_buf) < 260:
                            reasoning_buf += r_content[: 260 - len(reasoning_buf)]
                        content = _extract_text_parts(delta.get("content"))
                        if not content:
                            continue
                        # Keep the whole-reply fallback only until the first valid action.
                        if not action_count:
                            fallback_parts.append(content)
                        objects = scanner.feed(content)
                        if objects:
                            for ev in _drain_objects(objects):
                                yield ev
                            if action_count:
                                fallback_parts.clear()
                break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError() from exc
            yield AdapterEvent(
                "error",
                {
                    "code": MODEL_UNAVAILABLE,
                    "message": f"DeepSeek stream error: {type(exc).__name__}: {exc}",
                    "retryable": True,
                },
            )
            return
        finally:
            if self._active_turn_id == req.turn_id:
                self._active_turn_id = None
                self._active_resp = None

        if req.turn_id in self._cancelled_turns:
            raise asyncio.CancelledError()

        buffer = "".join(fallback_parts)
        if action_count == 0 and buffer.strip():
            for ev in _drain_objects([buffer]):
                yield ev

        if usage_payload:
            yield AdapterEvent("usage", usage_payload)

        if action_count == 0:
            snippet = (buffer or reasoning_buf or " | ".join(raw_samples))[:260]
            logger.warning(
                "DeepSeek returned no valid action (model=%s, ctype=%s, events=%d, errors=%s, raw=%r)",
                self.model,
                resp_ctype,
                raw_event_count,
                parse_errors[-2:],
                snippet,
            )
            detail = (
                f"DeepSeek emitted invalid norm1000 action: {'; '.join(parse_errors[-2:])} (raw={snippet!r})"
                if parse_errors
                else f"DeepSeek did not emit a valid JSON action (events={raw_event_count}, ctype={resp_ctype!r}, raw={snippet!r})"
            )
            yield AdapterEvent("error", {"code": MODEL_UNAVAILABLE, "message": detail, "retryable": False})
            return

        yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)
        if turn_id and turn_id == self._active_turn_id:
            resp = self._active_resp
            if resp is not None and not resp.closed:
                resp.close()

    async def close(self) -> None:
        if self._http is not None and not self._http.closed:
            await self._http.close()
        self._http = None


class DeepSeekRealtimeSimAdapter(InferenceAdapter):
    """Multimodal / simulated full-duplex realtime adapter backed by DeepSeek SSE."""

    def __init__(
        self,
        *,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com/v1",
        api_key: str = "",
        route: str = "deepseek-realtime-sim",
        profiles: tuple[str, ...] = ("auto", "realtime", "low-latency", "deepseek"),
        priority: int = 15,
        max_fps: int = 4,
    ) -> None:
        self.route = route
        self.profiles = profiles
        self.priority = priority
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=2,
            audio=True,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max_fps,
            max_frame_width=1280,
            modes=("step", "realtime"),
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return _DeepSeekRealtimeSession(
            cfg,
            model=self._model,
            base_url=self._base_url,
            api_key=self._api_key,
        )
