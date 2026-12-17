"""A bounded visual stream for a local Qwen3.5 gateway.

Speculation is limited to encoding. Proposals always use the requested frame.
Only the newest pending frame survives while a shared GPU is busy.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict
from contextlib import suppress
from threading import Lock
from typing import Any, AsyncIterator, Callable

from ..protocol import MODEL_UNAVAILABLE, STALE_OBSERVATION, FramePacket, ProtocolError, validate_norm1000_action
from .adapters import AdapterCapabilities, AdapterEvent, AdapterSession, InferenceAdapter, SessionConfig, TurnRequest
from .qwen_policy import action_words, choose_action
from .qwen_stream_model import PromptCache, QwenStreamModel, VisualBlock

logger = logging.getLogger(__name__)


def _key(frame: FramePacket) -> bytes:
    return hashlib.blake2b(frame.data, digest_size=20).digest()


def _scene_changed(old: VisualBlock, new: FramePacket, action: dict[str, Any]) -> bool:
    """Discard stale pointer or typing decisions. Never substitute newer pixels."""
    from PIL import Image, ImageChops

    a = Image.frombytes("RGB", (96, 60), old.thumbnail)
    b = new.to_pil().resize(a.size, Image.Resampling.BILINEAR)
    diff = ImageChops.difference(a, b).convert("L")
    if sum(diff.histogram()[20:]) > a.width * a.height * .12:
        return True
    if action["type"] == "click":
        x, y = action["x"] * a.width // 1000, action["y"] * a.height // 1000
        local = diff.crop((max(0, x - 3), max(0, y - 3), min(a.width, x + 4), min(a.height, y + 4)))
        return sum(local.histogram()[20:]) > local.width * local.height * .20
    return False


class QwenStreamAdapter(InferenceAdapter):
    route = "qwen-stream"
    profiles = ("auto", "realtime", "local-realtime", "low-latency", "balanced")
    priority = 10

    def __init__(
        self, directory: str, *, pixels: int = 262144, allowed_actions: str = "",
        kv_mode: str = "auto", model_factory: Callable[..., Any] = QwenStreamModel,
    ):
        if kv_mode not in {"auto", "stateless", "prefix", "stateful"}:
            raise ValueError("qwen-stream supports auto, stateless, prefix and stateful KV modes")
        if not 65536 <= pixels <= 1048576:
            raise ValueError("qwen-stream image budget must be 65536–1048576 pixels")
        self.directory = directory
        self.words = action_words(allowed_actions)
        self.pixels = pixels
        self.kv_mode = kv_mode
        self.factory = model_factory
        self._model: Any = None
        self._device = Lock()
        self._queue = asyncio.Lock()

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(modes=("step", "realtime"), audio=False, temporal_frames=1, max_fps=30)

    def _call(self, fn: Callable, *args: Any) -> Any:
        # Cancelling an asyncio task cannot stop a running CUDA call. Keep this
        # lock until the worker actually returns, including after cancellation.
        with self._device:
            if self._model is None:
                self._model = self.factory(self.directory, self.words, pixels=self.pixels, kv_mode=self.kv_mode)
            return fn(self._model, *args)

    def preload(self) -> None:
        self._call(lambda model: None)

    async def run(self, fn: Callable, *args: Any) -> Any:
        async with self._queue:
            return await asyncio.to_thread(self._call, fn, *args)

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return VisualSession(self, cfg)


class VisualSession(AdapterSession):
    def __init__(self, owner: QwenStreamAdapter, cfg: SessionConfig):
        self.owner = owner
        self.cfg = cfg
        self.cache = PromptCache()
        self.frames: OrderedDict[bytes, VisualBlock] = OrderedDict()
        self._pending: tuple[bytes, FramePacket] | None = None
        self._latest: tuple[bytes, FramePacket] | None = None
        self._worker: asyncio.Task | None = None
        self._encoding: bytes | None = None
        self._turn: str | None = None
        self._closed = False
        self._corrections: tuple[str, ...] = ()
        self._previous = b""
        self._blocked: frozenset[str] = frozenset()
        self.stats = dict(encoded=0, hits=0, coalesced=0, turns=0)

    async def push_audio(self, pcm16: bytes) -> None:
        # No native audio capability is advertised. Use gateway STT for voice.
        return None

    async def push_frame(self, frame: FramePacket) -> None:
        if self._closed or self.cfg.mode != "realtime":
            return
        if frame.session_id != self.cfg.session_id or (self._latest and frame.frame_seq <= self._latest[1].frame_seq):
            return
        key = _key(frame)
        self._latest = (key, frame)
        if self._pending is not None and self._pending[0] != key:
            self.stats["coalesced"] += 1
        self._pending = None if key in self.frames or key == self._encoding else (key, frame)
        self._schedule()

    def _schedule(self) -> None:
        if not self._closed and self._pending and self._worker is None and self._turn is None:
            self._worker = asyncio.create_task(self._prepare(), name="qwen-vision")

    async def _encode(self, key: bytes, frame: FramePacket) -> VisualBlock:
        prompt_cache = self.cache
        block = await self.owner.run(lambda model: model.encode(frame.to_pil(), prompt_cache))
        if not self._closed:
            self.stats["encoded"] += 1
            self.frames[key] = block
            while len(self.frames) > 2:
                self.frames.popitem(last=False)
        return block

    async def _prepare(self) -> None:
        try:
            if not self._closed and self._pending and self._turn is None:
                key, frame = self._pending
                self._pending = None
                self._encoding = key
                if key not in self.frames:
                    await self._encode(key, frame)
        except Exception as exc:  # The foreground request can retry a speculative failure.
            logger.debug("Vision prefetch unavailable (%s)", type(exc).__name__)
        finally:
            self._worker = None
            self._encoding = None
            self._schedule()

    async def _observation(self, frame: FramePacket) -> VisualBlock:
        key = _key(frame)
        if self._pending and self._pending[0] == key:
            self._pending = None
        if self._encoding == key and self._worker is not None:
            await asyncio.shield(self._worker)
        if key in self.frames:
            self.stats["hits"] += 1
            self.frames.move_to_end(key)
            return self.frames[key]
        return await self._encode(key, frame)

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self._closed or self._turn is not None:
            raise RuntimeError("The visual session is closed or already inferring")
        if req.session_id != self.cfg.session_id or req.frame.session_id != req.session_id or req.frame.frame_seq != req.obs_seq:
            raise ValueError("Requested observation does not match the session and frame")
        self._turn = req.turn_id
        self._corrections = (self._corrections + tuple(req.user_messages))[-3:]
        start = time.perf_counter()
        try:
            block = await self._observation(req.frame)
            ready = time.perf_counter()
            if self._turn != req.turn_id or self._closed:
                return
            result = await self.owner.run(
                choose_action, block, self.cache, self.cfg, req, self._corrections, self._previous, self._blocked,
            )
            if self._turn != req.turn_id or self._closed:
                return
            action = validate_norm1000_action(result.action)
            if self._latest and self._latest[1].frame_seq > req.obs_seq:
                key, recent = self._latest
                different_size = (recent.screen_width, recent.screen_height) != (
                    req.frame.screen_width, req.frame.screen_height,
                )
                stale = different_size or (
                    action["type"] in {"click", "type"} and key != _key(req.frame)
                    and await asyncio.to_thread(_scene_changed, block, recent, action)
                )
                if self._turn != req.turn_id or self._closed:
                    return
                if stale:
                    error = ProtocolError(STALE_OBSERVATION, "Screen changed before dispatch", retryable=False)
                    yield AdapterEvent("error", error.to_error_dict())
                    return
            self._previous = block.thumbnail
            self._blocked = result.blocked
            self.stats["turns"] += 1
            logger.debug(
                "Visual turn encode_wait=%.1fms decision=%.1fms tokens=%d",
                (ready - start) * 1000, (time.perf_counter() - ready) * 1000, len(block.features),
            )
            yield AdapterEvent("action", {"action": action})
            yield AdapterEvent("usage", {
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "total_tokens": result.input_tokens + result.output_tokens,
            })
            finish = action["type"] if action["type"] in {"done", "ask"} else "actions"
            yield AdapterEvent("turn_completed", {"finish_reason": finish, "action_count": 1})
        except Exception as exc:
            logger.warning("Visual inference failed (%s)", type(exc).__name__)
            error = ProtocolError(
                MODEL_UNAVAILABLE,
                f"Local visual inference failed ({type(exc).__name__}). Check gateway model, dependencies and memory.",
                retryable=False,
            )
            yield AdapterEvent("error", error.to_error_dict())
        finally:
            if self._turn == req.turn_id:
                self._turn = None
            self._schedule()

    async def cancel(self, turn_id: str) -> None:
        if self._turn == turn_id:
            self._turn = None

    async def close(self) -> None:
        self._closed = True
        self._latest = None
        self._turn = None
        self._pending = None
        if self._worker and not self._worker.done():
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        self.frames.clear()
        self.cache = PromptCache()
        self._previous = b""
        self._corrections = ()
