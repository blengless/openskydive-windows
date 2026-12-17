"""Local vLLM full-duplex-session adapter for openskydive.gateway.v1.

This adapter connects the gateway's realtime session semantics to a local
OpenAI-compatible vLLM server hosting the compact L2 model
(Qwen2.5-Omni-3B compact v2, see docs/LATENCY_AND_TIERS.md):

* Continuous client input while a turn is generating: ``frame`` packets update
  the latest/previous frame ring and ``audio`` binary PCM16 chunks are buffered
  (memory only, never on disk) with byte/RMS telemetry.
* **Real audio grounding**: buffered PCM16 16 kHz mono audio is wrapped as a WAV
  data block and sent to Qwen2.5-Omni via vLLM's ``input_audio`` multimodal
  block on the next turn (matching the training message order images -> audio
  -> text), not just counted as telemetry.
* Pre-emptive interruption: cancelling the active turn cancels the in-flight
  streaming HTTP request (vLLM aborts generation) and the next request uses the
  newest frame + pending audio + user guidance.
* Early action streaming: moves and virtual clicks can be emitted as soon as
  coordinates and the first label token arrive. Real clicks keep their full
  labels for safety review before conversion to openskydive.actions.v2.

Honest boundary: vLLM serves Qwen2.5-Omni Thinker through a streaming
OpenAI-compatible HTTP/SSE endpoint per generation request. This adapter gives
the *session/harness* full-duplex behaviour (continuous input + preemption +
incremental actions) with that model; true model-native duplex (continuous
audio tokens into a duplex decoder, server VAD) is provided by the
``RealtimeProviderAdapter`` paths (Gemini Live BidiGenerateContent / OpenAI
Realtime) registered for the ``realtime``/``native-realtime`` profiles.
"""

from __future__ import annotations

import array
import asyncio
import base64
import hashlib
import io
import math
import time
import wave
from collections import deque
from typing import Any, AsyncIterator

from ..actions import ActionError, model_screen_size, parse_plans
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
from ..providers.base import USAGE_DRAIN_TIMEOUT_S, PlanContext, ProviderError, open_provider_stream
from ..providers.compact_adapter import CompactAdapterProvider
from ..providers.openai_compat import OpenAICompatProvider
from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
)

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
AUDIO_SAMPLE_BYTES = 2
AUDIO_SILENCE_RMS_THRESHOLD = 0.0001  # drop digital-silence clips so vLLM audio_tower isn't wasted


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


async def _drain_final_usage(stream: AsyncIterator[str]) -> None:
    """Read trailing usage without executing more actions or blocking a finished turn."""
    async def drain() -> None:
        async for _ in stream:
            pass

    try:
        await asyncio.wait_for(drain(), timeout=USAGE_DRAIN_TIMEOUT_S)
    except (asyncio.TimeoutError, ProviderError):
        # The terminal action was already sent. Cancellation must still propagate.
        pass


class LocalVllmRealtimeSession(AdapterSession):
    def __init__(
        self,
        cfg: SessionConfig,
        *,
        model: str = "local-omni",
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "local",
        fmt: str = "compact",
        compact_thought: bool = False,
        kv_mode: str = "single",
        silence_rms_threshold: float = AUDIO_SILENCE_RMS_THRESHOLD,
        timeout: float = 30.0,
        max_audio_seconds: float = 6.0,
    ) -> None:
        self.cfg = cfg
        self._fmt = "json" if fmt == "json" else "compact"
        self._silence_rms_threshold = max(0.0, float(silence_rms_threshold))
        self._inner = OpenAICompatProvider(
            model=model,
            base_url=base_url,
            api_key=api_key or "local",
            timeout=timeout,
            compact=(self._fmt == "compact"),
            training_prompt=(self._fmt == "json"),
            compact_thought=bool(compact_thought),
            kv_mode=kv_mode,
            reuse_connections=True,
        )
        self.provider = (
            CompactAdapterProvider(self._inner, early_stream=True)
            if self._fmt == "compact"
            else self._inner
        )
        self._latest_frame: FramePacket | None = None
        self._prev_frame: FramePacket | None = None
        self._last_frame_digest: bytes | None = None
        self._frames_received = 0
        self._frames_deduped = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._cancelled_turns: deque[str] = deque(maxlen=128)
        self._active_turn_id: str | None = None
        # Continuous microphone input (memory only).
        self._max_audio_bytes = int(AUDIO_SAMPLE_RATE * AUDIO_SAMPLE_BYTES * max_audio_seconds)
        self._audio_buf = bytearray()
        self._audio_chunks = 0
        self._audio_bytes = 0
        self._audio_silence_dropped = 0
        self._last_audio_rms = 0.0
        self._sticky_audio_wav_b64: str | None = None
        self._session_user_messages: list[str] = []
        self.closed = False

    # ------------------------------------------------------------- media input
    async def push_frame(self, frame: FramePacket) -> None:
        if self.closed:
            return
        digest = hashlib.blake2b(frame.data, digest_size=16).digest()
        if self._last_frame_digest is not None and digest == self._last_frame_digest:
            # Skip identical frames (Opensky-style frame dedup) while keeping latest seq.
            self._frames_deduped += 1
            self._latest_frame = frame
            return
        self._last_frame_digest = digest
        if self._latest_frame is not None:
            self._prev_frame = self._latest_frame
        self._latest_frame = frame
        self._frames_received += 1
        self._frame_times.append(time.monotonic())

    async def push_audio(self, pcm16: bytes) -> None:
        if self.closed or not pcm16:
            return
        data = bytes(pcm16)
        self._audio_chunks += 1
        self._audio_bytes += len(data)
        self._last_audio_rms = _pcm16_rms(data)
        self._audio_buf.extend(data)
        if len(self._audio_buf) > self._max_audio_bytes:
            overflow = len(self._audio_buf) - self._max_audio_bytes
            overflow += overflow % 2
            del self._audio_buf[:overflow]

    def measured_fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        if span <= 0:
            return 0.0
        return round((len(self._frame_times) - 1) / span, 2)

    # ---------------------------------------------------------------- lifecycle
    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)

    async def close(self) -> None:
        self.closed = True
        self._audio_buf.clear()
        self._latest_frame = self._prev_frame = None
        try:
            await self.provider.aclose()
        except Exception:  # noqa: BLE001
            pass

    # -------------------------------------------------------------------- turn
    def _resolve_frame(self, req: TurnRequest) -> tuple[FramePacket, FramePacket | None]:
        frame = req.frame
        prev = req.prev_frame
        if self._latest_frame is not None and self._latest_frame.frame_seq > frame.frame_seq:
            # Use the newest streamed frame if it is newer than the requested obs_seq
            # (latest-frame-wins under continuous realtime streaming).
            if prev is None or (self._prev_frame is not None and self._prev_frame.frame_seq > frame.frame_seq):
                prev = self._prev_frame if self._prev_frame is not None else frame
            frame = self._latest_frame
        return frame, prev

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self.closed or req.turn_id in self._cancelled_turns:
            raise asyncio.CancelledError()
        frame, prev_frame = self._resolve_frame(req)
        screen = await asyncio.to_thread(frame.to_pil)
        prev_img = None
        if req.include_prev and prev_frame is not None:
            prev_img = await asyncio.to_thread(prev_frame.to_pil)

        meta = dict(self.cfg.metadata)
        meta.update(req.metadata)
        meta.pop("audio_wav_b64", None)
        # Consume this clip once. A split PCM16 sample belongs to the next clip.
        complete = len(self._audio_buf) // AUDIO_SAMPLE_BYTES * AUDIO_SAMPLE_BYTES
        if complete:
            clip = bytes(self._audio_buf[:complete])
            del self._audio_buf[:complete]
            clip_rms = _pcm16_rms(clip)
            if clip_rms >= self._silence_rms_threshold:
                wav_b64 = _pcm16_to_wav_b64(clip)
                meta["audio_wav_b64"] = wav_b64
                if self.cfg.task.startswith("Listen to the spoken instruction"):
                    self._sticky_audio_wav_b64 = wav_b64
            else:
                self._audio_silence_dropped += 1
        elif self._sticky_audio_wav_b64 and self.cfg.task.startswith("Listen to the spoken instruction"):
            # Preserve the original spoken goal on step 2+ so voice-only tasks never lose context.
            meta["audio_wav_b64"] = self._sticky_audio_wav_b64

        for raw_um in req.user_messages:
            um = str(raw_um).strip()
            if um and (not self._session_user_messages or self._session_user_messages[-1] != um):
                self._session_user_messages.append(um)

        ctx = PlanContext(
            task=self.cfg.task,
            step=req.step,
            screen=screen,
            screen_size=(frame.screen_width, frame.screen_height),
            history=list(req.history[-18:]),
            corrections=list(self._session_user_messages[-6:]),
            instructions=self.cfg.instructions,
            memories=list(req.memories[-20:]),
            metadata=meta,
            action_speed="balanced",
            prev_screen=prev_img,
        )

        self._active_turn_id = req.turn_id
        scanner = JsonObjectStream()
        action_count = 0
        finish_reason = "actions"
        terminated = False
        parse_errors: list[str] = []
        w, h = model_screen_size(screen.size)
        try:
            async with open_provider_stream(self.provider, ctx) as stream:
                async for chunk in stream:
                    if req.turn_id in self._cancelled_turns:
                        raise asyncio.CancelledError()
                    for obj_text in scanner.feed(str(chunk)):
                        if terminated:
                            break
                        try:
                            plans = parse_plans(obj_text, w, h)
                        except ActionError as exc:
                            parse_errors.append(str(exc))
                            continue
                        for plan in plans:
                            if terminated:
                                break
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
                        await _drain_final_usage(stream)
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
                    "message": f"local vLLM realtime error: {type(exc).__name__}: {exc}",
                    "retryable": True,
                },
            )
            return
        finally:
            self._active_turn_id = None

        if req.turn_id in self._cancelled_turns:
            raise asyncio.CancelledError()
        usage = getattr(self.provider, "last_usage", None)
        if usage is not None and (usage.input_tokens or usage.output_tokens or usage.total_tokens):
            yield AdapterEvent(
                "usage",
                {
                    "input_tokens": int(usage.input_tokens),
                    "output_tokens": int(usage.output_tokens),
                    "total_tokens": int(usage.total_tokens),
                },
            )
        if action_count == 0:
            yield AdapterEvent(
                "error",
                {
                    "code": INTERNAL,
                    "message": "local vLLM realtime returned no action"
                    + (f": {'; '.join(parse_errors[:2])}" if parse_errors else ""),
                    "retryable": True,
                },
            )
            return
        yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})


class LocalVllmRealtimeAdapter(InferenceAdapter):
    def __init__(
        self,
        *,
        model: str = "local-omni",
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "local",
        format: str = "compact",
        compact_thought: bool = False,
        kv_mode: str = "single",
        route: str = "local-vllm-realtime",
        profiles: tuple[str, ...] = ("auto", "realtime", "low-latency", "balanced", "local-realtime", "vllm"),
        priority: int = 12,
        max_fps: int = 8,
        audio: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.format = format if format in {"compact", "json"} else "compact"
        self.compact_thought = bool(compact_thought)
        self.kv_mode = kv_mode if kv_mode in {"auto", "stateful", "single"} else "auto"
        self.route = route
        self.profiles = profiles
        self.priority = priority
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=2,
            audio=audio,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max(1, min(10, int(max_fps or 8))),
            max_frame_width=1280,
            modes=("step", "realtime"),
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return LocalVllmRealtimeSession(
            cfg,
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            fmt=self.format,
            compact_thought=self.compact_thought,
            kv_mode=self.kv_mode,
        )
