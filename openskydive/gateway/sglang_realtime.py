"""SGLang RadixAttention realtime adapter for openskydive.gateway.v1.

Connects OpenSkydive's inference gateway to an SGLang OpenAI-compatible server
(``python -m sglang.launch_server ...``, default ``http://127.0.0.1:30000/v1``)
hosting a merged OpenSkydive Qwen2.5-Omni Thinker (or Qwen2.5-VL) checkpoint.

Design highlights tailored specifically to SGLang:

* **RadixAttention Stateful Multi-Turn History (``kv_mode="stateful"``)**:
  Maintains an append-only message list ``[system, user_1, asst_1, user_2, ...]``
  per session so every turn shares an exact byte-identical prefix (system prompt
  + prior frames + prior actions), maximizing SGLang's RadixAttention KV tree
  hit rate across both text and vision tokens. Automatically rebases cleanly to
  ``[system]`` once ``max_radix_turns`` is reached to keep context bounded.
* **Smart ``kv_mode="auto"``**:
  Uses ``stateful`` multi-turn Radix prefix growth for ``compact`` format
  (validated 100% accurate with ``openskydive-omni-3b-compact-lora``) and
  ``single`` (system-prefix Radix hit + single-turn layout) for ``json`` v2.
* **Zero-Reencode Frame Forwarding + Keep-Alive HTTP Pool**:
  Forwards ``FramePacket`` JPEG bytes directly as ``data:image/jpeg;base64,...``
  without a PIL decode/re-encode roundtrip, over a persistent keep-alive
  ``aiohttp.ClientSession`` per session.
* **Optional XGrammar / Compressed FSM Constrained Decoding**:
  Supports SGLang ``regex`` (Compact DSL) and ``response_format.json_schema``
  (JSON v2) for jump-forward decoding and zero syntax errors, with automatic
  HTTP 400/422 graceful degradation if the server lacks grammar support.
* **Full-Duplex Session Semantics**:
  Latest-frame-wins selection, in-memory PCM16 audio ring with RMS silence
  gating + WAV ``input_audio`` grounding (with automatic 400 fallback), early
  action streaming for Compact DSL, and pre-emptive HTTP abort + transactional
  Radix history rollback on ``turn.cancel``.
"""

from __future__ import annotations

import array
import asyncio
import base64
from collections import deque
import concurrent.futures
import io
import json
import logging
import math
import os
import re
import time


from typing import Any, AsyncIterator
from urllib.parse import urlsplit
import wave

import aiohttp

from ..actions import Action, ActionError, ParsedPlan, parse_plans

logger = logging.getLogger("openskydive.gateway.sglang")
from ..compact import SYSTEM_PROMPT_COMPACT, parse_compact_commands
from ..json_stream import JsonObjectStream
from ..protocol import (
    COORDINATE_SPACE,
    INTERNAL,
    MODEL_UNAVAILABLE,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    action_pixel_to_norm1000,
    validate_norm1000_action,
)
from ..providers.sse import iter_sse_data
from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
)
from .local_omni import LOCAL_OMNI_JSON_SYSTEM_PROMPT

DEFAULT_SGLANG_BASE_URL = "http://127.0.0.1:30000/v1"
DEFAULT_SGLANG_MODEL = "local-omni"
VALID_SGLANG_KV_MODES = ("auto", "stateful", "single")
VALID_SGLANG_COORD_SPACES = ("auto", "norm1000", "pixels")
# Cache /get_model_info per base_url so every new task/session does not re-probe
# (and so coord-space detection is stable even under slow SGLang restarts).
_SERVER_INFO_CACHE: dict[str, dict[str, Any]] = {}
_NORM_HINT = "Coordinate space: normalized integers in [0, 1000] on each axis, origin top-left."
_COMPACT_NORM_PROMPT = SYSTEM_PROMPT_COMPACT.replace(
    "Coordinates are screen pixels in the screenshot resolution stated in the user message.",
    _NORM_HINT,
)

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
AUDIO_SAMPLE_BYTES = 2

_EARLY_POINTER_RE = re.compile(r"^(click|double_click|right_click|move)\s+-?\d+\s+-?\d+\s+[^\s\d;]")
_NEXT_COMMAND_RE = re.compile(r"[;\n]")
_STOP_CONDITION_RE = re.compile(
    r"(?:直到|超过|达到|满\s*\d+|到\s*\d+\s*分|停下|停止|就停|再停|为止|"
    r"until\b|stop\s+(?:when|at|once|after)\b|reach\s+\d+|over\s+\d+|above\s+\d+|score\s*(?:>=|>|of)?\s*\d+)",
    re.I,
)

# Permissive XGrammar regex covering all OpenSkydive Compact DSL commands
# (single or batched two-line output, optional `think:` header).
_CMD_PATTERN = (
    r"((click|double_click|right_click)\s+\d{1,4}\s+\d{1,4}(\s+[^\n]+)?"
    r"|move\s+\d{1,4}\s+\d{1,4}"
    r"|drag\s+\d{1,4}\s+\d{1,4}\s+\d{1,4}\s+\d{1,4}"
    r"|scroll\s+\d{1,4}\s+\d{1,4}\s+-?\d{1,4}"
    r"|type\s+[^\n]+"
    r"|key\s+[^\n]+"
    r"|wait\s+\d{1,5}"
    r"|annotate\s+(circle|arrow|rect|highlight|text)\s+\d{1,4}\s+\d{1,4}(\s+[^\n]+)?"
    r"|ask\s+[^\n]+"
    r"|done(\s+[^\n]+)?"
    r"|noop(\s+[^\n]+)?)"
)
SGLANG_COMPACT_REGEX = rf"(think:\s+[^\n]+\n)?{_CMD_PATTERN}(\n{_CMD_PATTERN})?"

SGLANG_JSON_NORM1000_SYSTEM_PROMPT = """You are OpenSkydive, a fast real-time desktop agent.
Reply with ONE JSON object only:
{"thought":"<max 8 words>","message":"<brief or empty>","actions":[{...}]}

Batch 1-4 deterministic ordered actions in "actions" when safe (e.g. click input -> type -> enter). Stop batch when you need a fresh screenshot.
Coordinates: ALL (x,y,to_x,to_y) MUST be normalized ints in [0, 1000] x [0, 1000] (top-left=(0,0), center=(500,500)). NEVER output raw pixels.

Actions:
- {"type":"open_app","text":"<AppName or URL>"}
- {"type":"click"|"double_click"|"right_click","x":int,"y":int,"label":"<target>"}
- {"type":"move","x":int,"y":int}
- {"type":"drag","x":int,"y":int,"to_x":int,"to_y":int}
- {"type":"scroll","x":int,"y":int,"amount":int} (positive=DOWN, negative=UP; 3..6 or -3..-6)
- {"type":"type","text":"..."}
- {"type":"key","keys":"ctrl+l"} (enter, ctrl+l, alt+tab, alt+f4, win, up, down, left, right)
- {"type":"wait","duration_ms":int}
- {"type":"annotate","shape":"circle|arrow|rect|highlight|text","x":int,"y":int,"to_x":int,"to_y":int,"text":"..."}
- {"type":"ask","text":"..."}
- {"type":"done","text":"..."}

Rules:
- Keep "thought" ultra-short (<= 8 words).
- NEVER click blindly if the request is garbled, incomplete, or ambiguous: return [{"type":"ask","text":"..."}] or [{"type":"done","text":"..."}].
- Aim at the exact geometric center of the target icon/button/link and include "label".
- Prefer "open_app" or keyboard shortcuts (ctrl+l, enter, arrow keys, alt+f4) over fragile clicks.
- If "open_app" fails for a web app/game (e.g. 2048, GitHub), use the browser (ctrl+l) to navigate/search instead.
- Return [{"type":"done","text":"..."}] as soon as the goal is visible on screen."""

SGLANG_JSON_PIXELS_SYSTEM_PROMPT = """You are OpenSkydive, a fast real-time desktop agent.
Reply with ONE JSON object only:
{"thought":"<max 8 words>","message":"<brief or empty>","actions":[{...}]}

Batch 1-4 deterministic steps in "actions" when safe. Use image pixel coordinates matching the screenshot resolution (origin top-left).
Actions: open_app, click, double_click, right_click, move, drag, scroll (3..6 / -3..-6), type, key, wait, annotate, ask, done.

Rules:
- Keep "thought" ultra-short (<= 8 words).
- NEVER click blindly if the request is garbled or ambiguous: return [{"type":"ask","text":"..."}].
- Prefer "open_app" or keyboard shortcuts when reliable.
- Return [{"type":"done","text":"..."}] as soon as the task is complete."""

UI_TARS_COMPUTER_PROMPT = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.

## Output Format
```
Thought: ...
Action: ...
```

## Action Space
click(start_box='(x1,y1)')
left_double(start_box='(x1,y1)')
right_single(start_box='(x1,y1)')
drag(start_box='(x1,y1)', end_box='(x2,y2)')
hotkey(key='ctrl c') # Split keys with a space and use lowercase. Also, do not use more than 3 keys in one hotkey action.
type(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse the content in normal python string format. If you want to submit your input, use \\n at the end of content.
scroll(start_box='(x1,y1)', direction='down or up or right or left') # Show more information on the `direction` side.
wait() #Sleep for 5s and take a screenshot to check for any changes.
finished(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse the content in normal python string format.

## Note
- Thought 必须极简（不超过 15 个字），直接说明下一步目标，禁止复述历史步骤。
- 如果目标软件不在当前屏幕，优先按 hotkey(key='win') 后输入软件名并回车，不要乱点无关图标。
- 任务完成后立刻调用 finished(content='...')。
- Coordinates are exact pixels of the screenshot."""

_UITARS_POINT_RE = re.compile(
    r"(?:<point>\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*</point>"
    r"|\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\))"
)
_UITARS_KEY_MAP = {
    "return": "enter",
    "escape": "esc",
    "page_up": "pageup",
    "page_down": "pagedown",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
}


def _extract_uitars_points(text: str) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    for m in _UITARS_POINT_RE.finditer(text):
        x_s = m.group(1) if m.group(1) is not None else m.group(3)
        y_s = m.group(2) if m.group(2) is not None else m.group(4)
        if x_s is not None and y_s is not None:
            pts.append((int(round(float(x_s))), int(round(float(y_s)))))
    return pts


def _extract_uitars_arg(args_str: str, name: str) -> str:
    m = re.search(rf"{name}\s*=\s*(['\"])((?:\\.|(?!\1).)*)\1", args_str, flags=re.S)
    if not m:
        return ""
    raw = m.group(2)
    return raw.replace("\\n", "\n").replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\")


def parse_ui_tars_response(text: str, width: int, height: int) -> list[ParsedPlan]:
    """Parse UI-TARS-1.5 Thought/Action output into OpenSkydive ParsedPlan objects."""
    if not text or not text.strip():
        raise ActionError("empty UI-TARS response")
    thought = ""
    tm = re.search(r"Thought:\s*(.+?)(?=\nAction:|\Z)", text, flags=re.S | re.I)
    if tm:
        thought = tm.group(1).strip()
    am = re.search(r"Action:\s*(.+)", text, flags=re.S | re.I)
    action_str = (am.group(1).strip() if am else text.strip()).splitlines()[0].strip()
    fn_m = re.match(r"([a-zA-Z_]+)\s*\((.*)\)\s*$", action_str)
    if not fn_m:
        raise ActionError(f"cannot parse UI-TARS action: {action_str!r}")
    fn = fn_m.group(1).strip().lower()
    args = fn_m.group(2).strip()
    pts = _extract_uitars_points(args)

    def _clamp(x: int, y: int) -> tuple[int, int]:
        return max(0, min(width, x)), max(0, min(height, y))

    if fn in {"click", "left_single"}:
        if not pts:
            raise ActionError(f"UI-TARS {fn} missing coordinates: {args!r}")
        x, y = _clamp(*pts[0])
        return [ParsedPlan(Action(type="click", x=x, y=y), thought=thought)]
    if fn in {"left_double", "double_click"}:
        if not pts:
            raise ActionError(f"UI-TARS {fn} missing coordinates: {args!r}")
        x, y = _clamp(*pts[0])
        return [ParsedPlan(Action(type="double_click", x=x, y=y), thought=thought)]
    if fn in {"right_single", "right_click"}:
        if not pts:
            raise ActionError(f"UI-TARS {fn} missing coordinates: {args!r}")
        x, y = _clamp(*pts[0])
        return [ParsedPlan(Action(type="right_click", x=x, y=y), thought=thought)]
    if fn == "drag":
        if len(pts) < 2:
            raise ActionError(f"UI-TARS drag requires 2 points: {args!r}")
        x1, y1 = _clamp(*pts[0])
        x2, y2 = _clamp(*pts[1])
        return [ParsedPlan(Action(type="drag", x=x1, y=y1, to_x=x2, to_y=y2), thought=thought)]
    if fn == "scroll":
        x, y = _clamp(*pts[0]) if pts else (width // 2, height // 2)
        direction = _extract_uitars_arg(args, "direction").lower() or "down"
        amount = -5 if direction == "up" else 5
        return [ParsedPlan(Action(type="scroll", x=x, y=y, amount=amount), thought=thought)]
    if fn == "type":
        content = _extract_uitars_arg(args, "content")
        press_enter = content.endswith("\n")
        clean_text = content[:-1] if press_enter else content
        plans: list[ParsedPlan] = []
        if clean_text:
            plans.append(ParsedPlan(Action(type="type", text=clean_text), thought=thought))
        if press_enter:
            plans.append(ParsedPlan(Action(type="key", keys="enter"), thought="" if plans else thought))
        if not plans:
            raise ActionError("UI-TARS type action had empty content")
        return plans
    if fn == "hotkey":
        key_raw = _extract_uitars_arg(args, "key")
        parts = [_UITARS_KEY_MAP.get(tok.strip().lower(), tok.strip().lower()) for tok in re.split(r"[\s+]+", key_raw) if tok.strip()]
        if not parts:
            raise ActionError(f"UI-TARS hotkey missing key: {args!r}")
        return [ParsedPlan(Action(type="key", keys="+".join(parts)), thought=thought)]
    if fn == "wait":
        return [ParsedPlan(Action(type="wait", duration_ms=1500), thought=thought)]
    if fn == "finished":
        content = _extract_uitars_arg(args, "content") or "Task completed."
        return [ParsedPlan(Action(type="done", text=content), thought=thought, message=content)]
    if fn == "call_user":
        content = _extract_uitars_arg(args, "content") or "Please take over or clarify."
        return [ParsedPlan(Action(type="ask", text=content), thought=thought, message=content)]
    raise ActionError(f"unsupported UI-TARS action: {fn}")


_SGLANG_SINGLE_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "type": {
            "type": "string",
            "enum": [
                "open_app",
                "click",
                "double_click",
                "right_click",
                "move",
                "drag",
                "scroll",
                "type",
                "key",
                "wait",
                "annotate",
                "ask",
                "done",
                "noop",
            ],
        },
        "x": {"type": "integer"},
        "y": {"type": "integer"},
        "to_x": {"type": "integer"},
        "to_y": {"type": "integer"},
        "amount": {"type": "integer"},
        "duration_ms": {"type": "integer"},
        "text": {"type": "string"},
        "keys": {"type": "string"},
        "label": {"type": "string"},
        "shape": {"type": "string"},
    },
    "required": ["type"],
}

SGLANG_ACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "message": {"type": "string"},
        "actions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": _SGLANG_SINGLE_ACTION_SCHEMA,
        },
    },
    "required": ["thought", "message", "actions"],
}


def _chat_completions_url(base_url: str) -> str:
    base = (base_url or DEFAULT_SGLANG_BASE_URL).rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1") or base.endswith("/api/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _health_url(base_url: str) -> str:
    parsed = urlsplit(base_url or DEFAULT_SGLANG_BASE_URL)
    return f"{parsed.scheme or 'http'}://{parsed.netloc}/health"


def _model_info_url(base_url: str) -> str:
    parsed = urlsplit(base_url or DEFAULT_SGLANG_BASE_URL)
    return f"{parsed.scheme or 'http'}://{parsed.netloc}/get_model_info"


def _infer_coord_space_from_model_info(info: dict[str, Any]) -> str:
    model_type = str(info.get("model_type") or "").lower()
    model_path = str(info.get("model_path") or "").lower()
    archs = " ".join(str(a).lower() for a in (info.get("architectures") or []))
    # Qwen3-VL and Qwen2-VL output [0, 1000] normalized coordinates natively;
    # Qwen2.5-VL / Qwen2.5-Omni output image-pixel coordinates natively.
    if (
        model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_vl"}
        or "qwen3vl" in archs
        or "qwen3-vl" in model_path
        or "qwen3_vl" in model_path
        or "holo-3.1-" in model_path
        or "holo3.1-" in model_path
        or "norm1000" in model_path
    ):
        return "norm1000"
    return "pixels"


def _frame_data_url(frame: FramePacket) -> str:
    """Zero-reencode base64 data URL directly from FramePacket bytes."""
    mime = frame.mime or "image/jpeg"
    return f"data:{mime};base64,{frame.to_base64()}"


def _pcm16_rms(pcm16: bytes) -> float:
    n = len(pcm16) // 2
    if n <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm16[: n * 2])
    mean_sq = sum(s * s for s in samples) / float(n)
    return round(math.sqrt(mean_sq) / 32768.0, 4)


def _pcm16_to_wav_b64(pcm16: bytes) -> str:
    if len(pcm16) % 2:
        pcm16 = pcm16[:-1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(AUDIO_CHANNELS)
        wf.setsampwidth(AUDIO_SAMPLE_BYTES)
        wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(pcm16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_delta_text(event: dict[str, Any]) -> str:
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
    else:
        msg = first.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


class SGLangRealtimeSession(AdapterSession):
    """Per-session SGLang client maintaining RadixAttention prefix history & keep-alive HTTP."""

    def __init__(
        self,
        cfg: SessionConfig,
        *,
        model: str = DEFAULT_SGLANG_MODEL,
        base_url: str = DEFAULT_SGLANG_BASE_URL,
        api_key: str = "local",
        fmt: str = "compact",
        kv_mode: str = "auto",
        max_radix_turns: int = 4,
        constrained: bool = False,
        early_stream: bool = True,
        coord_space: str = "auto",
        timeout: float = 30.0,
        max_audio_seconds: float = 6.0,
        audio_rms_threshold: float = 0.005,
        json_max_tokens: int = 128,
        compact_max_tokens: int = 32,
        early_abort_json: bool = True,
    ) -> None:
        self.cfg = cfg
        self.model = model or DEFAULT_SGLANG_MODEL
        self.base_url = base_url or DEFAULT_SGLANG_BASE_URL
        self.api_key = api_key or "local"
        self.fmt = fmt if fmt in {"json", "ui-tars"} else "compact"
        req_kv = kv_mode if kv_mode in VALID_SGLANG_KV_MODES else "auto"
        self._requested_kv_mode = req_kv
        self.kv_mode = ("stateful" if self.fmt == "compact" else "single") if req_kv == "auto" else req_kv
        self.max_radix_turns = max(1, int(max_radix_turns))
        self.constrained = bool(constrained)
        self.early_stream = bool(early_stream)
        self.json_max_tokens = max(16, int(json_max_tokens or 128))
        self.compact_max_tokens = max(8, int(compact_max_tokens or 32))
        self.early_abort_json = bool(early_abort_json)
        self._coord_space_cfg = coord_space if coord_space in VALID_SGLANG_COORD_SPACES else "auto"
        self._resolved_coord_space: str | None = None if self._coord_space_cfg == "auto" else self._coord_space_cfg
        self.coord_space_source = "explicit" if self._resolved_coord_space is not None else "auto"
        self._profile_probed = False
        self.timeout = float(timeout)
        self.audio_rms_threshold = float(audio_rms_threshold)

        # RadixAttention append-only message history (system prompt pinned at index 0).
        self._system_prompt = self._select_system_prompt(self._resolved_coord_space or "pixels")
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt}]
        self._turns_in_radix = 0
        self.rebase_count = 0

        # Server capability flags learned lazily on 400/422 fallback.
        self._allow_stream_options = True
        self._allow_constrained = self.constrained
        self._allow_audio = True
        # Persistent session-level user clarifications/guidance so single-turn KV mode
        # never forgets mid-task voice/text instructions on step 3+.
        self._session_user_messages: list[str] = []
        # Text-only multi-turn memory (Opensky pattern): strips old images so vision VRAM
        # stays O(1), while retaining the model's prior Thought + Action continuity across turns.
        # Kept compact (max 3 recent turns) and cleared on repeat-loop / new user instructions
        # so smaller VLMs never get stuck in an autoregressive copy-paste loop.
        self._text_turn_history: list[dict[str, Any]] = []
        self._max_text_history_turns = 3
        self._last_turn_thumb: bytes | None = None

        # Continuous media state (memory only).
        self._latest_frame: FramePacket | None = None
        self._prev_frame: FramePacket | None = None
        self._frames_received = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._max_audio_bytes = int(AUDIO_SAMPLE_RATE * AUDIO_SAMPLE_BYTES * max_audio_seconds)
        self._audio_buf = bytearray()
        self._audio_chunks = 0
        self._audio_bytes = 0
        self._last_audio_rms = 0.0
        self._audio_pending = False

        self._cancelled_turns: deque[str] = deque(maxlen=128)
        self._active_cancel_events: dict[str, asyncio.Event] = {}
        self._http: aiohttp.ClientSession | None = None
        self.closed = False

    def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            connector = aiohttp.TCPConnector(limit=4, keepalive_timeout=60.0)
            timeout = aiohttp.ClientTimeout(total=self.timeout, sock_connect=10.0)
            self._http = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._http

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def push_frame(self, frame: FramePacket) -> None:
        if self._latest_frame is not None:
            self._prev_frame = self._latest_frame
        self._latest_frame = frame
        self._frames_received += 1
        self._frame_times.append(time.monotonic())

    async def push_audio(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        data = bytes(pcm16)
        self._audio_chunks += 1
        self._audio_bytes += len(data)
        rms = _pcm16_rms(data)
        self._last_audio_rms = rms
        self._audio_buf.extend(data)
        if len(self._audio_buf) > self._max_audio_bytes:
            overflow = len(self._audio_buf) - self._max_audio_bytes
            overflow += overflow % 2
            del self._audio_buf[:overflow]
        # RMS silence gate avoids waking the audio encoder on pure background noise.
        if len(data) >= 2 and rms >= self.audio_rms_threshold:
            self._audio_pending = True

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)
            ev = self._active_cancel_events.get(turn_id)
            if ev is not None:
                ev.set()

    async def close(self) -> None:
        self.closed = True
        for ev in list(self._active_cancel_events.values()):
            ev.set()
        self._active_cancel_events.clear()
        self._audio_buf.clear()
        self._messages = [{"role": "system", "content": self._system_prompt}]
        self._text_turn_history.clear()
        self._session_user_messages.clear()
        self._last_turn_thumb = None
        self._turns_in_radix = 0
        if self._http is not None and not self._http.closed:
            try:
                await self._http.close()
            except Exception:  # noqa: BLE001
                pass
        self._http = None

    def _resolve_frame(self, req: TurnRequest) -> tuple[FramePacket, FramePacket | None]:
        frame = req.frame
        prev = req.prev_frame
        if self._latest_frame is not None and self._latest_frame.frame_seq > frame.frame_seq:
            if prev is None or (self._prev_frame is not None and self._prev_frame.frame_seq > frame.frame_seq):
                prev = self._prev_frame if self._prev_frame is not None else frame
            frame = self._latest_frame
        return frame, prev

    def _select_system_prompt(self, coord_space: str) -> str:
        if self.fmt == "compact":
            return _COMPACT_NORM_PROMPT if coord_space == "norm1000" else SYSTEM_PROMPT_COMPACT
        if self.fmt == "ui-tars":
            if coord_space == "norm1000":
                return UI_TARS_COMPUTER_PROMPT.replace("Coordinates are exact pixels of the screenshot.", _NORM_HINT)
            return UI_TARS_COMPUTER_PROMPT
        if coord_space == "norm1000":
            return SGLANG_JSON_NORM1000_SYSTEM_PROMPT
        return SGLANG_JSON_PIXELS_SYSTEM_PROMPT

    async def _resolve_server_profile(self) -> str:
        """Probe SGLang /get_model_info once to detect native coordinate space & model family."""
        if self._profile_probed and self._resolved_coord_space is not None:
            return self._resolved_coord_space
        self._profile_probed = True
        info: dict[str, Any] | None = _SERVER_INFO_CACHE.get(self.base_url)
        if info is None:
            http = self._ensure_http()
            try:
                async with http.get(_model_info_url(self.base_url), timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                    if resp.status == 200:
                        raw = await resp.json(content_type=None)
                        if isinstance(raw, dict):
                            info = raw
                            _SERVER_INFO_CACHE[self.base_url] = raw
            except Exception:  # noqa: BLE001
                pass
        if isinstance(info, dict):
            if info.get("has_audio_understanding") is False:
                self._allow_audio = False
            model_path = str(info.get("model_path") or self.model).lower()
            if self.fmt == "json" and "ui-tars" in model_path:
                self.fmt = "ui-tars"
                self._allow_constrained = False
            if self._resolved_coord_space is None:
                self._resolved_coord_space = _infer_coord_space_from_model_info({**info, "model_path": model_path})
                self.coord_space_source = "model_info"
        if self._resolved_coord_space is None:
            self._resolved_coord_space = _infer_coord_space_from_model_info({"model_path": self.model})
            self.coord_space_source = "model_name"
        # Qwen3-VL-class models (norm1000) with compact DSL: keep single-turn
        # prompt layout (current image + text-only history) by default. SGLang
        # may not reuse multimodal prefixes for appended old images, so stateful
        # history re-prefills every prior screenshot and explodes latency.
        if self._requested_kv_mode == "auto" and self.fmt == "compact" and self._resolved_coord_space == "norm1000":
            self.kv_mode = "single"
        logger.info(
            "SGLang session profile: fmt=%s kv_mode=%s coord_space=%s (%s) max_tokens=%s early_abort_json=%s",
            self.fmt,
            self.kv_mode,
            self._resolved_coord_space,
            self.coord_space_source,
            self.json_max_tokens if self.fmt == "json" else (self.compact_max_tokens if self.fmt == "compact" else 128),
            self.early_abort_json,
        )
        # Align pinned system prompt with resolved coordinate space and model format
        # before any turn is committed (prevents pixel-vs-norm1000 prompt contradiction).
        desired_prompt = self._select_system_prompt(self._resolved_coord_space)
        if desired_prompt != self._system_prompt:
            self._system_prompt = desired_prompt
            if self._turns_in_radix == 0:
                self._messages = [{"role": "system", "content": self._system_prompt}]
            elif self._messages:
                self._messages[0] = {"role": "system", "content": self._system_prompt}
        return self._resolved_coord_space

    @staticmethod
    def _frame_thumb(frame: FramePacket) -> bytes | None:
        """Compute a tiny 32x18 grayscale signature (<0.5 ms) to detect visually unchanged screens."""
        try:
            from io import BytesIO
            from PIL import Image

            with Image.open(BytesIO(frame.data)) as im:
                return im.convert("L").resize((32, 18), Image.NEAREST).tobytes()
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _thumb_mean_diff(a: bytes | None, b: bytes | None) -> float | None:
        if not a or not b or len(a) != len(b):
            return None
        return sum(abs(x - y) for x, y in zip(a, b)) / float(len(a))

    @staticmethod
    def _extract_stop_condition(task: str, user_messages: list[str]) -> str:
        """Return the latest explicit stopping/target condition across the initial task and follow-ups."""
        latest = ""
        for raw in [task, *user_messages]:
            text = (raw or "").strip()
            if text and _STOP_CONDITION_RE.search(text):
                latest = text
        return latest

    @staticmethod
    def _ui_element_lines(metadata: dict[str, Any] | None, frame: FramePacket) -> list[str]:
        if not isinstance(metadata, dict):
            return []
        raw = metadata.get("ui_elements")
        if not isinstance(raw, list) or not raw:
            return []
        sw = max(1, int(frame.screen_width))
        sh = max(1, int(frame.screen_height))
        lines: list[str] = []
        seen: set[tuple[str, int, int]] = set()
        for item in raw[:30]:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or item.get("name") or item.get("text") or "").strip()
            if not label:
                continue
            box = item.get("box") or item.get("rect") or item.get("bounds")
            cx = cy = None
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    x1, y1, x2, y2 = (int(v) for v in box)
                    if x2 > x1 and y2 > y1:
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                except (TypeError, ValueError):
                    cx = cy = None
            if cx is None or cy is None:
                try:
                    cx, cy = int(item["x"]), int(item["y"])
                except (KeyError, TypeError, ValueError):
                    continue
            nx = max(0, min(1000, int(round(cx * 1000.0 / sw))))
            ny = max(0, min(1000, int(round(cy * 1000.0 / sh))))
            key = (label.lower(), nx // 10, ny // 10)
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- {label[:60]} @ [{nx}, {ny}]")
            if len(lines) >= 24:
                break
        return lines

    def _build_user_message(
        self,
        *,
        is_incremental: bool,
        frame: FramePacket,
        prev_frame: FramePacket | None,
        history_lines: list[str],
        user_messages: list[str],
        audio_wav_b64: str | None,
        active_window: str = "",
        is_real_desktop: bool = False,
        repeat_warning: str = "",
        screen_unchanged: bool = False,
        last_action_type: str = "",
        coord_space: str = "pixels",
        ui_elements: list[str] | None = None,
    ) -> dict[str, Any]:
        stop_condition = self._extract_stop_condition(self.cfg.task, user_messages)
        if self.fmt == "ui-tars":
            # UI-TARS-1.5 obeys `## User Instruction` strictly; when the user speaks a
            # follow-up correction or new goal mid-session, promote it directly into
            # `## User Instruction` so the model immediately pivots instead of obsessing
            # over the stale initial task.
            effective_task = self.cfg.task
            earlier_ctx = ""
            if user_messages:
                latest_um = user_messages[-1].strip()
                if latest_um:
                    earlier_ctx = self.cfg.task
                    effective_task = latest_um
            ut_lines = [self._select_system_prompt(coord_space), "", "## User Instruction", effective_task]
            if earlier_ctx and earlier_ctx != effective_task:
                ut_lines.append(f"(Previous context: {earlier_ctx})")
            if len(user_messages) > 1:
                ut_lines.append("Earlier clarifications: " + " | ".join(user_messages[:-1][-3:]))
            if stop_condition and stop_condition != effective_task:
                ut_lines.append(f"Active stopping condition (finish once satisfied): {stop_condition}")
            if active_window:
                ut_lines.append(f"Active window: {active_window}")
            if history_lines:
                ut_lines.append("\n## Action History")
                ut_lines.extend(f"- {h}" for h in history_lines[-6:])
            if repeat_warning:
                ut_lines.append(f"\n{repeat_warning}")
            ut_content: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(ut_lines)}]
            if not is_incremental and prev_frame is not None:
                ut_content.append({"type": "image_url", "image_url": {"url": _frame_data_url(prev_frame), "detail": "high"}})
            ut_content.append({"type": "image_url", "image_url": {"url": _frame_data_url(frame), "detail": "high"}})
            return {"role": "user", "content": ut_content}

        content: list[dict[str, Any]] = []
        # Training-aligned order: images -> audio -> text.
        if not is_incremental and prev_frame is not None:
            content.append({"type": "image_url", "image_url": {"url": _frame_data_url(prev_frame), "detail": "high"}})
        content.append({"type": "image_url", "image_url": {"url": _frame_data_url(frame), "detail": "high"}})
        if audio_wav_b64 and self._allow_audio:
            content.append({"type": "input_audio", "input_audio": {"data": audio_wav_b64, "format": "wav"}})

        lines: list[str] = []
        coordinate_hint = _NORM_HINT if coord_space == "norm1000" else f"Screen size: {frame.width}x{frame.height} pixels."
        if is_incremental:
            if audio_wav_b64 and self._allow_audio:
                lines.append("Listen to the spoken instruction in the audio clip and act on the screenshot.")
            lines.append(f"Task: {self.cfg.task}")
            lines.append(coordinate_hint)
            if active_window:
                lines.append(f"Active window: {active_window}")
            if history_lines:
                lines.append(f"Previous step result: {history_lines[-1]}")
            if user_messages:
                lines.append("New instructions from the user (highest priority):")
                lines.extend(f"- {m}" for m in user_messages[-4:])
            if stop_condition:
                lines.append(
                    f"Active stopping condition (CHECK SCREEN EVERY TURN — return 'done' immediately once satisfied): {stop_condition}"
                )
        else:
            if prev_frame is not None:
                lines.append(
                    "You see two screenshots in order: the previous observation, then the current observation."
                )
            if audio_wav_b64 and self._allow_audio:
                lines.append("Listen to the spoken instruction in the audio clip and act on the screenshot.")
            lines.append(f"Task: {self.cfg.task}")
            lines.append(coordinate_hint)
            if active_window:
                lines.append(f"Active window: {active_window}")
                if "openskydive" in active_window.lower():
                    lines.append("Note: OpenSkydive HUD currently has focus; click the target app window or use open_app.")
            if self.fmt == "json" and ui_elements:
                lines.append(
                    "Visible UI elements from the accessibility tree (normalized center [x, y] in [0, 1000]; "
                    "prefer clicking the exact target element when listed):"
                )
                lines.extend(ui_elements)
            if screen_unchanged and history_lines:
                if last_action_type in {"click", "double_click", "right_click", "move"}:
                    lines.append(
                        "Notice: The screen is UNCHANGED after your previous click — clicking there had NO effect. "
                        "Do NOT click the same spot again. For keyboard-driven apps or games (e.g. 2048), press arrow keys "
                        "('up', 'down', 'left', 'right') or other keys instead; otherwise click a genuinely different element or return 'done'/'ask'."
                    )
                elif last_action_type in {"key", "type"}:
                    lines.append(
                        "Notice: The screen is UNCHANGED after your previous keyboard action (it had no visible effect). "
                        "Try a different key/direction, click once inside the target canvas/input if it lacks focus, or return 'done'."
                    )
                else:
                    lines.append(
                        "Notice: The screen looks UNCHANGED after your previous action (it had no visible effect). "
                        "Try a genuinely different action or return 'done'."
                    )
            if self.fmt == "json":
                if coord_space == "norm1000":
                    lines.append("Output x, y in normalized [0, 1000] coordinates (NOT raw pixels).")
                else:
                    lines.append(
                        f"Use image pixel coordinates in [0, {frame.width - 1}] x [0, {frame.height - 1}] (origin top-left)."
                    )
                if is_real_desktop:
                    lines.append(
                        'If the target app is not visible or not focused, use {"type":"open_app","text":"<AppName>"} '
                        '(or press key "win", type the app name, and press enter) instead of guessing coordinates.'
                    )
            if self.cfg.instructions.strip():
                lines.append(f"Custom instructions: {self.cfg.instructions.strip()}")
            if history_lines:
                lines.append("Previous steps:")
                lines.extend(f"- {h}" for h in history_lines[-8:])
            if user_messages:
                if len(user_messages) == 1:
                    lines.append(f"Latest user instruction (HIGHEST PRIORITY — OBEY THIS NOW): {user_messages[-1]}")
                else:
                    recent_ums = user_messages[-5:]
                    lines.append(
                        "User instructions in chronological order (keep all non-conflicting goals & stopping conditions; "
                        "newer messages override only conflicting parts):"
                    )
                    for idx, um in enumerate(recent_ums, start=1):
                        tag = " [LATEST]" if idx == len(recent_ums) else ""
                        lines.append(f"  {idx}. {um}{tag}")
            if stop_condition:
                lines.append(
                    f"Active stopping condition (CHECK SCREEN EVERY TURN — return 'done' immediately once satisfied): {stop_condition}"
                )

        if repeat_warning:
            lines.append(repeat_warning)

        if self.fmt == "compact":
            lines.append("What is the next action? Reply with one compact command line only.")
        elif self.fmt == "ui-tars":
            lines.append("What is the next action? Reply with Thought: and Action: only.")
        else:
            lines.append("What is the next action? Reply with the JSON object only.")

        content.append({"type": "text", "text": "\n".join(lines)})
        return {"role": "user", "content": content}

    @staticmethod
    def _action_signature(item: dict[str, Any]) -> tuple[Any, ...]:
        act = item.get("action") if isinstance(item.get("action"), dict) else {}
        atype = str(act.get("type") or "").strip().lower()
        if atype == "type":
            return (atype, str(act.get("text") or ""))
        if atype == "key":
            return (atype, str(act.get("keys") or "").lower())
        if atype in {"click", "double_click", "right_click", "move"}:
            x = int(act.get("x") or 0) // 40
            y = int(act.get("y") or 0) // 40
            return (atype, x, y)
        return (atype, str(item.get("describe") or ""))

    @classmethod
    def _detect_repeat_warning(cls, history: list[Any]) -> str:
        history = [item for item in history if isinstance(item, dict)]
        if len(history) < 2:
            return ""
        sigs = [cls._action_signature(item) for item in history[-8:]]
        last_sig = sigs[-1]
        if not last_sig or not last_sig[0]:
            return ""
        streak = 1
        for prev in reversed(sigs[:-1]):
            if prev == last_sig:
                streak += 1
            else:
                break
        if streak >= 2:
            desc = history[-1].get("describe") or last_sig[0]
            if last_sig[0] in {"click", "double_click", "right_click", "move"}:
                return (
                    f"WARNING: You repeated '{desc}' {streak} times in a row without completing the task. "
                    "NEVER click the same coordinates again! The target window is already focused — use keyboard input "
                    "(e.g. arrow keys 'up'/'down'/'left'/'right', 'enter', 'tab'), click a completely different UI element, "
                    "or return 'done'/'ask'."
                )
            if last_sig[0] in {"key", "type"}:
                return (
                    f"WARNING: You repeated '{desc}' {streak} times in a row without completing the task. "
                    "Do NOT repeat the same key/text again. Try a different key or direction, click once inside the target "
                    "input/window if it lacks focus, or return 'done' if the goal is already visible on screen."
                )
            return (
                f"WARNING: You repeated '{desc}' {streak} times in a row without completing the task. "
                "Do NOT repeat the same action again. Try a genuinely different action, use open_app if switching apps, "
                "or return 'done' if the goal is already visible on screen."
            )
        # Also detect 2-step alternating loops (e.g., up, down, up, down) that bypass 1-step streaks.
        if len(sigs) >= 4 and sigs[-1] == sigs[-3] and sigs[-2] == sigs[-4] and sigs[-1] != sigs[-2]:
            d1 = history[-2].get("describe") or sigs[-2][0]
            d2 = history[-1].get("describe") or sigs[-1][0]
            if sigs[-1][0] in {"click", "double_click", "right_click", "move"}:
                return (
                    f"WARNING: You are stuck in a repeating cycle ('{d1}' <-> '{d2}'). "
                    "STOP clicking back and forth. Use keyboard input, try a genuinely different action, "
                    "or return 'done'/'ask'."
                )
            return (
                f"WARNING: You are stuck in a repeating cycle ('{d1}' <-> '{d2}'). "
                "STOP repeating this cycle. Try different directions/keys (e.g., 'left'/'right'), "
                "check if the goal is already satisfied and return 'done', or 'ask' the user."
            )
        return ""

    def _build_payload(self, messages: list[dict[str, Any]], *, temperature: float = 0.0) -> dict[str, Any]:
        is_compact = self.fmt == "compact"
        max_tok = self.compact_max_tokens if is_compact else (128 if self.fmt == "ui-tars" else self.json_max_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": float(temperature),
            "max_tokens": max_tok,
            "stop": ["\nHuman:", "\nUser:", "\nAssistant:", "\n\n"] if is_compact else ["\nHuman:", "\nUser:", "\nAssistant:"],
        }
        if self._allow_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if self._allow_constrained and self.fmt != "ui-tars":
            if is_compact:
                # SGLang native XGrammar regex constraint.
                payload["regex"] = SGLANG_COMPACT_REGEX
            else:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "openskydive_action",
                        "schema": SGLANG_ACTION_JSON_SCHEMA,
                    },
                }
        return payload

    def _strip_audio_from_message(self, user_msg: dict[str, Any]) -> dict[str, Any]:
        content = user_msg.get("content")
        if not isinstance(content, list):
            return user_msg
        filtered = [item for item in content if not (isinstance(item, dict) and item.get("type") == "input_audio")]
        return {"role": "user", "content": filtered}

    async def _stream_sglang(
        self,
        messages: list[dict[str, Any]],
        cancel_ev: asyncio.Event,
        *,
        temperature: float = 0.0,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream token deltas and usage from SGLang with automatic 400/422 capability fallback."""
        http = self._ensure_http()
        url = _chat_completions_url(self.base_url)

        cur_messages = messages
        for _attempt in range(4):
            if cancel_ev.is_set():
                raise asyncio.CancelledError()
            payload = self._build_payload(cur_messages, temperature=temperature)
            async with http.post(url, headers=self._headers(), json=payload) as resp:
                if resp.status in (400, 422):
                    body = (await resp.text())[:600]
                    low = body.lower()
                    if self._allow_stream_options and ("stream_options" in low or "include_usage" in low):
                        self._allow_stream_options = False
                        continue
                    if self._allow_constrained and (
                        "regex" in low or "response_format" in low or "grammar" in low or "json_schema" in low
                    ):
                        self._allow_constrained = False
                        continue
                    if self._allow_audio and ("input_audio" in low or "audio" in low):
                        self._allow_audio = False
                        cur_messages = [*cur_messages[:-1], self._strip_audio_from_message(cur_messages[-1])]
                        continue
                    raise RuntimeError(f"SGLang HTTP {resp.status}: {body}")
                if resp.status >= 400:
                    body = (await resp.text())[:400]
                    raise RuntimeError(f"SGLang HTTP {resp.status}: {body}")

                ctype = (resp.content_type or "").lower()
                if "text/event-stream" not in ctype and "application/json" in ctype:
                    data = await resp.json(content_type=None)
                    if isinstance(data, dict):
                        text = _extract_delta_text(data)
                        if text:
                            yield ("delta", text)
                        usage = data.get("usage")
                        if isinstance(usage, dict):
                            yield ("usage", usage)
                    return

                async for raw_data in iter_sse_data(resp):
                    if cancel_ev.is_set():
                        raise asyncio.CancelledError()
                    if not raw_data:
                        continue
                    if raw_data == "[DONE]":
                        break
                    try:
                        event = json.loads(raw_data)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("error"):
                        err = event["error"]
                        msg = err.get("message") if isinstance(err, dict) else str(err)
                        raise RuntimeError(f"SGLang stream error: {msg}")
                    delta = _extract_delta_text(event)
                    if delta:
                        yield ("delta", delta)
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        yield ("usage", usage)
                return

        raise RuntimeError("SGLang request failed after capability fallbacks")

    def _parse_compact_line(self, line: str, w: int, h: int) -> tuple[str | None, list[dict[str, Any]]]:
        stripped = line.strip()
        if not stripped:
            return None, []
        low = stripped.lower()
        if low.startswith(("think:", "thought:")):
            return stripped.split(":", 1)[1].strip(), []
        if low.startswith(("#", "//", "```")):
            return None, []
        actions = parse_compact_commands(stripped, w, h)
        norm_actions = [validate_norm1000_action(action_pixel_to_norm1000(a, w, h)) for a in actions]
        return None, norm_actions

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if req.turn_id in self._cancelled_turns:
            raise asyncio.CancelledError()

        cancel_ev = asyncio.Event()
        self._active_cancel_events[req.turn_id] = cancel_ev

        frame, prev_frame = self._resolve_frame(req)
        coord_space = await self._resolve_server_profile()
        # Qwen3-VL / Qwen2-VL ground natively in [0, 1000] normalized space (resolution-
        # independent); Qwen2.5-VL / Qwen2.5-Omni ground in transmitted image pixels.
        # The model can report both 0 and 1000. Pixel conversion divides by
        # extent - 1 before mapping to the wire protocol's 0..999 integer grid.
        w, h = (1001, 1001) if coord_space == "norm1000" else (frame.width, frame.height)

        hist_lines: list[str] = []
        for item in req.history[-10:]:
            if isinstance(item, str):
                hist_lines.append(item)
                continue
            if not isinstance(item, dict):
                continue
            desc = item.get("describe") or item.get("action", {}).get("type", "?")
            ok = "ok" if item.get("ok") else "FAILED"
            hist_lines.append(f"{desc} -> {ok}: {item.get('detail', '')}")

        audio_wav_b64: str | None = None
        if self._audio_pending and len(self._audio_buf) >= 2:
            audio_wav_b64 = _pcm16_to_wav_b64(bytes(self._audio_buf))
            self._audio_buf.clear()
            self._audio_pending = False

        # Decide whether this turn appends onto the live RadixAttention prefix or starts fresh/rebases.
        use_stateful = self.kv_mode == "stateful"
        rebased = False
        if use_stateful and self._turns_in_radix >= self.max_radix_turns:
            self._messages = [{"role": "system", "content": self._system_prompt}]
            self._turns_in_radix = 0
            self.rebase_count += 1
            rebased = True

        is_incremental = use_stateful and self._turns_in_radix > 0
        has_new_user_msg = False
        for raw_um in req.user_messages:
            um = str(raw_um).strip()
            if um:
                has_new_user_msg = True
                if not self._session_user_messages or self._session_user_messages[-1] != um:
                    self._session_user_messages.append(um)
        # In stateful Radix mode only send the incremental new messages; in single-turn
        # mode pass the accumulated session user instructions so the model never forgets
        # what the user clarified in earlier turns.
        effective_user_messages = (
            list(req.user_messages) if is_incremental else list(self._session_user_messages[-6:])
        )
        active_window = str(req.metadata.get("active_window") or "").strip()
        mode_name = str(req.metadata.get("mode") or self.cfg.metadata.get("mode") or "").lower()
        is_real_desktop = mode_name == "real"
        repeat_warning = self._detect_repeat_warning(list(req.history))
        last_action_type = ""
        if req.history:
            last_item = req.history[-1]
            last_act = last_item.get("action") if isinstance(last_item, dict) else None
            if isinstance(last_act, dict):
                last_action_type = str(last_act.get("type") or "").strip().lower()

        cur_thumb = self._frame_thumb(frame)
        thumb_diff = self._thumb_mean_diff(self._last_turn_thumb, cur_thumb)
        self._last_turn_thumb = cur_thumb
        screen_unchanged = bool(thumb_diff is not None and thumb_diff < 1.5 and req.history)

        # Break autoregressive in-context repetition traps on smaller VLMs: if the model
        # is repeating itself or the user issued a fresh mid-task command, flush old
        # assistant JSON echoes so the model evaluates the CURRENT screenshot freshly.
        if repeat_warning or has_new_user_msg:
            self._text_turn_history.clear()

        merged_meta = dict(self.cfg.metadata)
        merged_meta.update(req.metadata if isinstance(req.metadata, dict) else {})
        ui_element_lines = self._ui_element_lines(merged_meta, frame)
        user_msg = self._build_user_message(
            is_incremental=is_incremental,
            frame=frame,
            prev_frame=(prev_frame if (req.include_prev and not is_incremental) else None),
            history_lines=hist_lines,
            user_messages=effective_user_messages,
            audio_wav_b64=audio_wav_b64,
            active_window=active_window,
            is_real_desktop=is_real_desktop,
            repeat_warning=repeat_warning,
            screen_unchanged=screen_unchanged,
            last_action_type=last_action_type,
            coord_space=coord_space,
            ui_elements=ui_element_lines,
        )

        # Build candidate message list without mutating self._messages until turn succeeds
        # (transactional Radix prefix protection: cancelled/failed turns never poison history).
        if self.fmt == "ui-tars":
            req_messages = [*self._text_turn_history, user_msg]
        elif use_stateful:
            req_messages = [*self._messages, user_msg]
        else:
            req_messages = [self._messages[0], *self._text_turn_history, user_msg]

        full_text_parts: list[str] = []
        usage_dict: dict[str, Any] | None = None
        action_count = 0
        finish_reason = "actions"
        terminated = False
        parse_errors: list[str] = []
        pending_thought = ""

        # Compact streaming state
        compact_buf = ""
        discarding_label = False
        is_virtual = str(req.metadata.get("runtime") or self.cfg.metadata.get("runtime") or "").lower() == "virtual"
        # JSON streaming state
        json_scanner = JsonObjectStream()

        turn_temp = 0.25 if repeat_warning else 0.0
        stream = self._stream_sglang(req_messages, cancel_ev, temperature=turn_temp)
        try:
            async for kind, payload in stream:
                if req.turn_id in self._cancelled_turns or cancel_ev.is_set():
                    raise asyncio.CancelledError()
                if kind == "usage":
                    usage_dict = payload
                    continue
                chunk = str(payload)
                full_text_parts.append(chunk)

                if self.fmt == "compact":
                    compact_buf += chunk
                    while not terminated:
                        if discarding_label:
                            sep = _NEXT_COMMAND_RE.search(compact_buf)
                            if sep is None:
                                compact_buf = ""
                                break
                            compact_buf = compact_buf[sep.end() :]
                            discarding_label = False
                            continue
                        if "\n" in compact_buf:
                            line, compact_buf = compact_buf.split("\n", 1)
                            try:
                                thought, norm_actions = self._parse_compact_line(line, w, h)
                            except (ActionError, ProtocolError) as exc:
                                parse_errors.append(str(exc))
                                continue
                            if thought:
                                pending_thought = thought
                                yield AdapterEvent("thought", {"text": thought})
                            for norm in norm_actions:
                                yield AdapterEvent(
                                    "action",
                                    {"action": norm, "thought": pending_thought, "message": ""},
                                )
                                pending_thought = ""
                                action_count += 1
                                if norm["type"] in TERMINAL_ACTION_TYPES:
                                    finish_reason = str(norm["type"])
                                    terminated = True
                                    break
                                if norm["type"] == "noop" and action_count == 1:
                                    finish_reason = "noop"
                            continue

                        early = (
                            _EARLY_POINTER_RE.match(compact_buf)
                            if (self.early_stream and ";" not in compact_buf)
                            else None
                        )
                        if early and (is_virtual or early.group(1) == "move"):
                            try:
                                _, norm_actions = self._parse_compact_line(compact_buf, w, h)
                            except (ActionError, ProtocolError):
                                break
                            for norm in norm_actions:
                                yield AdapterEvent(
                                    "action",
                                    {"action": norm, "thought": pending_thought, "message": ""},
                                )
                                pending_thought = ""
                                action_count += 1
                            compact_buf = ""
                            discarding_label = True
                        break
                elif self.fmt == "ui-tars":
                    # UI-TARS-1.5 emits Thought: ...\nAction: ...; parsed on completion below.
                    pass
                else:
                    for obj_text in json_scanner.feed(chunk):
                        if terminated:
                            break
                        try:
                            plans = parse_plans(obj_text, w, h)
                        except ActionError as exc:
                            parse_errors.append(str(exc))
                            continue
                        for plan in plans:
                            try:
                                norm = validate_norm1000_action(action_pixel_to_norm1000(plan.action, w, h))
                            except ProtocolError as exc:
                                parse_errors.append(str(exc))
                                continue
                            if plan.thought:
                                yield AdapterEvent("thought", {"text": plan.thought})
                            if plan.message:
                                yield AdapterEvent("message", {"text": plan.message})
                            yield AdapterEvent(
                                "action",
                                {"action": norm, "thought": plan.thought, "message": plan.message},
                            )
                            action_count += 1
                            if norm["type"] in TERMINAL_ACTION_TYPES:
                                finish_reason = str(norm["type"])
                                terminated = True
                                break
                            if norm["type"] == "noop" and action_count == 1:
                                finish_reason = "noop"
                if terminated:
                    break
                # Single-object JSON response: stop consuming/decoding trailing
                # tokens as soon as a complete action object was parsed. Closing
                # the HTTP stream makes SGLang abort the remaining generation.
                if self.fmt == "json" and self.early_abort_json and action_count > 0:
                    break

            # Parse UI-TARS Thought/Action output once stream completes.
            if self.fmt == "ui-tars" and not terminated:
                raw_text = "".join(full_text_parts).strip()
                if raw_text:
                    try:
                        plans = parse_ui_tars_response(raw_text, w, h)
                    except ActionError as exc:
                        parse_errors.append(str(exc))
                        plans = []
                    for plan in plans:
                        try:
                            norm = validate_norm1000_action(action_pixel_to_norm1000(plan.action, w, h))
                        except ProtocolError as exc:
                            parse_errors.append(str(exc))
                            continue
                        if plan.thought:
                            yield AdapterEvent("thought", {"text": plan.thought})
                        if plan.message:
                            yield AdapterEvent("message", {"text": plan.message})
                        yield AdapterEvent(
                            "action",
                            {"action": norm, "thought": plan.thought, "message": plan.message},
                        )
                        action_count += 1
                        if norm["type"] in TERMINAL_ACTION_TYPES:
                            finish_reason = str(norm["type"])
                            terminated = True
                            break

            # Flush trailing compact line if stream ended without a trailing newline.
            if self.fmt == "compact" and not terminated and not discarding_label and compact_buf.strip():
                try:
                    thought, norm_actions = self._parse_compact_line(compact_buf, w, h)
                    if thought:
                        pending_thought = thought
                        yield AdapterEvent("thought", {"text": thought})
                    for norm in norm_actions:
                        yield AdapterEvent(
                            "action",
                            {"action": norm, "thought": pending_thought, "message": ""},
                        )
                        pending_thought = ""
                        action_count += 1
                        if norm["type"] in TERMINAL_ACTION_TYPES:
                            finish_reason = str(norm["type"])
                            break
                        if norm["type"] == "noop" and action_count == 1:
                            finish_reason = "noop"
                except (ActionError, ProtocolError) as exc:
                    parse_errors.append(str(exc))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            # Reset keep-alive pool if a cancelled/truncated HTTP chunk poisoned the socket.
            if isinstance(exc, (aiohttp.ClientPayloadError, aiohttp.ServerDisconnectedError)):
                if self._http is not None and not self._http.closed:
                    try:
                        await self._http.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self._http = None
            if req.turn_id in self._cancelled_turns or cancel_ev.is_set():
                raise asyncio.CancelledError() from exc
            yield AdapterEvent(
                "error",
                {
                    "code": MODEL_UNAVAILABLE,
                    "message": f"SGLang realtime error: {type(exc).__name__}: {exc}",
                    "retryable": True,
                },
            )
            return
        finally:
            self._active_cancel_events.pop(req.turn_id, None)
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:  # noqa: BLE001
                    pass

        if req.turn_id in self._cancelled_turns or cancel_ev.is_set():
            raise asyncio.CancelledError()

        if usage_dict:
            in_tok = int(usage_dict.get("prompt_tokens") or usage_dict.get("input_tokens") or 0)
            out_tok = int(usage_dict.get("completion_tokens") or usage_dict.get("output_tokens") or 0)
            tot_tok = int(usage_dict.get("total_tokens") or (in_tok + out_tok))
            if in_tok or out_tok or tot_tok:
                yield AdapterEvent(
                    "usage",
                    {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok},
                )

        # If a JSON/UI-TARS turn produced 0 parseable actions (e.g. occasional syntax slip),
        # retry once immediately instead of terminating the whole user session.
        if action_count == 0 and self.fmt in {"json", "ui-tars"} and not cancel_ev.is_set():
            retry_prompt = (
                "Your previous output could not be parsed. Reply with ONE strictly valid JSON object "
                'matching {"thought":"...","message":"","action":{"type":"..."}} and nothing else.'
                if self.fmt == "json"
                else "Your previous output could not be parsed. Reply with Thought: ... and Action: ... only."
            )
            retry_messages = [*req_messages, {"role": "user", "content": retry_prompt}]
            retry_text_parts: list[str] = []
            retry_stream = self._stream_sglang(retry_messages, cancel_ev, temperature=0.15)
            try:
                async for kind, payload in retry_stream:
                    if req.turn_id in self._cancelled_turns or cancel_ev.is_set():
                        raise asyncio.CancelledError()
                    if kind == "usage":
                        usage_dict = payload
                        continue
                    retry_text_parts.append(str(payload))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                parse_errors.append(str(exc))
            finally:
                aclose = getattr(retry_stream, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:  # noqa: BLE001
                        pass

            retry_raw = "".join(retry_text_parts).strip()
            if retry_raw:
                try:
                    plans = (
                        parse_ui_tars_response(retry_raw, w, h)
                        if self.fmt == "ui-tars"
                        else parse_plans(retry_raw, w, h)
                    )
                except ActionError as exc:
                    parse_errors.append(str(exc))
                    plans = []
                for plan in plans:
                    try:
                        norm = validate_norm1000_action(action_pixel_to_norm1000(plan.action, w, h))
                    except ProtocolError as exc:
                        parse_errors.append(str(exc))
                        continue
                    if plan.thought:
                        yield AdapterEvent("thought", {"text": plan.thought})
                    if plan.message:
                        yield AdapterEvent("message", {"text": plan.message})
                    yield AdapterEvent(
                        "action",
                        {"action": norm, "thought": plan.thought, "message": plan.message},
                    )
                    action_count += 1
                    if norm["type"] in TERMINAL_ACTION_TYPES:
                        finish_reason = str(norm["type"])
                        break

        if action_count == 0:
            yield AdapterEvent(
                "error",
                {
                    "code": INTERNAL,
                    "message": "SGLang returned no executable action"
                    + (f": {'; '.join(parse_errors[:2])}" if parse_errors else ""),
                    "retryable": True,
                },
            )
            return

        # Commit completed turn into RadixAttention history (stateful) or text-only
        # multi-turn memory (single-turn JSON / UI-TARS, stripping old images so vision
        # cost stays O(1) while preserving full Thought + Action reasoning continuity).
        assistant_text = "".join(full_text_parts).strip()
        if use_stateful:
            committed_user = (
                self._strip_audio_from_message(user_msg) if not self._allow_audio else user_msg
            )
            self._messages.append(committed_user)
            self._messages.append({"role": "assistant", "content": assistant_text})
            self._turns_in_radix += 1
        elif assistant_text:
            step_summary = f"[Step {req.step} screenshot observed"
            if active_window:
                step_summary += f" | Active window: {active_window}"
            if hist_lines:
                step_summary += f" | Previous outcome: {hist_lines[-1]}"
            step_summary += "]"
            self._text_turn_history.append({"role": "user", "content": step_summary})
            self._text_turn_history.append({"role": "assistant", "content": assistant_text})
            max_msgs = self._max_text_history_turns * 2
            if len(self._text_turn_history) > max_msgs:
                self._text_turn_history = self._text_turn_history[-max_msgs:]

        yield AdapterEvent(
            "turn_completed",
            {
                "finish_reason": finish_reason,
                "action_count": action_count,
                "rebased": rebased,
            },
        )


class SGLangRealtimeAdapter(InferenceAdapter):
    """Serves an SGLang backend over openskydive.gateway.v1 with RadixAttention prefix reuse."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_SGLANG_MODEL,
        base_url: str = DEFAULT_SGLANG_BASE_URL,
        api_key: str = "local",
        format: str = "compact",
        kv_mode: str = "auto",
        max_radix_turns: int = 4,
        constrained: bool | None = None,
        early_stream: bool = True,
        coord_space: str = "auto",
        json_max_tokens: int = 128,
        compact_max_tokens: int = 32,
        early_abort_json: bool = True,
        timeout: float = 30.0,
        route: str = "sglang-realtime",
        profiles: tuple[str, ...] = ("auto", "realtime", "low-latency", "balanced", "sglang", "local-realtime"),
        priority: int = 10,
        max_fps: int = 8,
        audio: bool = True,
    ) -> None:
        self.model = model or DEFAULT_SGLANG_MODEL
        self.base_url = base_url or DEFAULT_SGLANG_BASE_URL
        self.api_key = api_key or "local"
        self.format = format if format in {"json", "ui-tars"} else "compact"
        self.kv_mode = kv_mode if kv_mode in VALID_SGLANG_KV_MODES else "auto"
        self.max_radix_turns = max(1, int(max_radix_turns))
        # Enable XGrammar json_schema constrained decoding by default in JSON mode to
        # eliminate malformed-JSON crashes (auto-falls back on HTTP 400 if unsupported).
        self.constrained = (self.format == "json") if constrained is None else bool(constrained)
        self.early_stream = bool(early_stream)
        self.coord_space = coord_space if coord_space in VALID_SGLANG_COORD_SPACES else "auto"
        self.json_max_tokens = max(16, int(json_max_tokens or 128))
        self.compact_max_tokens = max(8, int(compact_max_tokens or 32))
        self.early_abort_json = bool(early_abort_json)
        self.timeout = float(timeout)
        self.route = route
        self.profiles = profiles
        self.priority = priority
        max_w_env = (os.environ.get("OPENSKYDIVE_SGLANG_MAX_FRAME_WIDTH") or "").strip()
        default_max_w = 1280
        if max_w_env.isdigit() and 640 <= int(max_w_env) <= 2560:
            default_max_w = int(max_w_env)
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=2,
            audio=audio,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max(1, min(10, int(max_fps or 8))),
            max_frame_width=default_max_w,
            modes=("step", "realtime"),
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def check_health(self, timeout: float = 3.0) -> bool:
        """Probe the SGLang server's /health endpoint."""
        url = _health_url(self.base_url)
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as http:
                async with http.get(url) as resp:
                    return resp.status == 200
        except Exception:  # noqa: BLE001
            return False

    async def async_preload(self, timeout: float = 90.0) -> bool:
        """Send one tiny vision request to warm up SGLang's vision encoder,
        tokenizer/processor, JSON grammar and CUDA-kernel paths before traffic.
        """
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (24, 28, 36)).save(buf, format="JPEG", quality=70)
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
                        {"type": "text", "text": "Warm up. Reply with OK."},
                    ],
                }
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
        }
        url = _chat_completions_url(self.base_url)
        t0 = time.perf_counter()
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=5.0)
            ) as http:
                async with http.post(url, json=payload) as resp:
                    body = await resp.text()
                    if resp.status >= 400:
                        logger.warning("SGLang warmup failed HTTP %s: %s", resp.status, body[:240])
                        return False
                    logger.info(
                        "SGLang warmup complete in %d ms (%s, model=%s)",
                        int((time.perf_counter() - t0) * 1000),
                        url,
                        self.model,
                    )
                    return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("SGLang warmup skipped (%s): %s", url, exc)
            return False

    def preload(self) -> bool:
        """Synchronous preload hook used by ``gateway --preload``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.async_preload())
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self.async_preload())).result()

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return SGLangRealtimeSession(
            cfg,
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            fmt=self.format,
            kv_mode=self.kv_mode,
            max_radix_turns=self.max_radix_turns,
            constrained=self.constrained,
            early_stream=self.early_stream,
            coord_space=self.coord_space,
            json_max_tokens=self.json_max_tokens,
            compact_max_tokens=self.compact_max_tokens,
            early_abort_json=self.early_abort_json,
            timeout=self.timeout,
        )
