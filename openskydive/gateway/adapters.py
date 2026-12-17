"""Inference Gateway adapters (openskydive.gateway.v1 §3.3).

All provider-specific details (API keys, base URLs, prompts, image resizing,
pixel->norm1000 normalization, SSE/realtime wire formats) live strictly behind
:class:`InferenceAdapter` and :class:`AdapterSession`.
"""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

from ..actions import ActionError, model_screen_size, parse_plans
from ..config import Settings
from ..json_stream import JsonObjectStream
from ..protocol import (
    COORDINATE_SPACE,
    INTERNAL,
    MODEL_UNAVAILABLE,
    RATE_LIMITED,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    action_pixel_to_norm1000,
    validate_norm1000_action,
)
from ..providers.base import PlanContext, Provider, ProviderError, Usage, open_provider_stream
from ..providers.factory import create_provider
from ..providers.mock import MockProvider


@dataclass
class AdapterCapabilities:
    vision: bool = True
    streaming_actions: bool = True
    temporal_frames: int = 2  # 1 or 2
    audio: bool = False
    coordinate_space: str = COORDINATE_SPACE
    max_fps: int = 4
    max_frame_width: int = 1280
    modes: tuple[str, ...] = ("step",)


@dataclass
class SessionConfig:
    session_id: str
    mode: str = "step"
    task: str = ""
    instructions: str = ""
    profile: str = "auto"
    requirements: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnRequest:
    session_id: str
    turn_id: str
    obs_seq: int
    step: int
    frame: FramePacket
    prev_frame: FramePacket | None = None
    include_prev: bool = True
    history: list[dict[str, Any]] = field(default_factory=list)
    user_messages: list[str] = field(default_factory=list)
    memories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdapterEvent:
    """Normalized semantic event yielded by an :class:`AdapterSession`."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)


class AdapterSession(ABC):
    @abstractmethod
    async def push_frame(self, frame: FramePacket) -> None:
        raise NotImplementedError

    @abstractmethod
    async def push_audio(self, pcm16: bytes) -> None:
        raise NotImplementedError

    @abstractmethod
    def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        raise NotImplementedError

    @abstractmethod
    async def cancel(self, turn_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class InferenceAdapter(ABC):
    route: str = "default"
    profiles: tuple[str, ...] = ("auto",)
    priority: int = 100

    @abstractmethod
    def capabilities(self) -> AdapterCapabilities:
        raise NotImplementedError

    @abstractmethod
    async def open(self, cfg: SessionConfig) -> AdapterSession:
        raise NotImplementedError


def _map_provider_error(exc: Exception) -> ProtocolError:
    if isinstance(exc, ProtocolError):
        return exc
    if isinstance(exc, ProviderError):
        status = exc.status
        if status == 429:
            return ProtocolError(RATE_LIMITED, str(exc), retryable=True)
        if status in {500, 502, 503, 504}:
            return ProtocolError(MODEL_UNAVAILABLE, str(exc), retryable=True)
        return ProtocolError(MODEL_UNAVAILABLE, str(exc), retryable=False)
    return ProtocolError(INTERNAL, f"{type(exc).__name__}: {exc}", retryable=False)


class _StepAdapterSession(AdapterSession):
    def __init__(
        self,
        cfg: SessionConfig,
        provider: Provider,
        *,
        owns_provider: bool = True,
        model_coord_space: str = "pixel",
    ) -> None:
        self.cfg = cfg
        self.provider = provider
        self._owns_provider = owns_provider
        self._model_coord_space = model_coord_space
        self._cancelled_turns: deque[str] = deque(maxlen=128)
        self._latest_frame: FramePacket | None = None

    async def push_frame(self, frame: FramePacket) -> None:
        self._latest_frame = frame

    async def push_audio(self, pcm16: bytes) -> None:
        return None

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)

    async def close(self) -> None:
        if self._owns_provider:
            try:
                await self.provider.aclose()
            except Exception:  # noqa: BLE001
                pass

    def _normalize_parsed_action(self, action, screen_w: int, screen_h: int) -> dict[str, Any]:
        if self._model_coord_space == COORDINATE_SPACE:
            return validate_norm1000_action(action.to_dict())
        return action_pixel_to_norm1000(action, screen_w, screen_h)

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        frame = req.frame
        screen_img = await asyncio.to_thread(frame.to_pil)
        prev_img = None
        if req.include_prev and req.prev_frame is not None:
            prev_img = await asyncio.to_thread(req.prev_frame.to_pil)

        meta = dict(self.cfg.metadata)
        meta.update(req.metadata)
        meta.setdefault("mode", "real")

        ctx = PlanContext(
            task=self.cfg.task,
            step=req.step,
            screen=screen_img,
            screen_size=(frame.screen_width, frame.screen_height),
            history=list(req.history[-18:]),
            corrections=list(req.user_messages),
            instructions=self.cfg.instructions,
            memories=list(req.memories[-20:]),
            metadata=meta,
            action_speed="balanced",
            prev_screen=prev_img,
        )

        scanner = JsonObjectStream()
        preview = ""
        action_count = 0
        finish_reason = "actions"
        terminated = False
        parse_errors: list[str] = []

        model_w, model_h = model_screen_size(screen_img.size)
        parse_w = None if self._model_coord_space == COORDINATE_SPACE else model_w
        parse_h = None if self._model_coord_space == COORDINATE_SPACE else model_h

        def emit_from_objects(objects: list[str]) -> list[AdapterEvent]:
            nonlocal action_count, finish_reason, terminated
            out: list[AdapterEvent] = []
            for obj_text in objects:
                if terminated:
                    break
                try:
                    plans = parse_plans(obj_text, parse_w, parse_h)
                except ActionError as exc:
                    parse_errors.append(str(exc))
                    continue
                for plan in plans:
                    if terminated:
                        break
                    try:
                        norm_action = self._normalize_parsed_action(plan.action, model_w, model_h)
                    except ProtocolError as exc:
                        parse_errors.append(str(exc))
                        continue
                    if plan.thought:
                        out.append(AdapterEvent("thought", {"text": plan.thought}))
                    if plan.message:
                        out.append(AdapterEvent("message", {"text": plan.message}))
                    out.append(
                        AdapterEvent(
                            "action",
                            {
                                "action": norm_action,
                                "thought": plan.thought,
                                "message": plan.message,
                            },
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

        try:
            async with open_provider_stream(self.provider, ctx) as stream:
                async for chunk in stream:
                    if req.turn_id in self._cancelled_turns:
                        raise asyncio.CancelledError()
                    if terminated:
                        # Keep draining trailing chunks so provider.last_usage is populated.
                        continue
                    text = str(chunk)
                    if len(preview) < 160:
                        preview += text[: 160 - len(preview)]
                    objects = scanner.feed(text)
                    if objects:
                        for ev in emit_from_objects(objects):
                            yield ev
            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            perr = _map_provider_error(exc)
            yield AdapterEvent("error", perr.to_error_dict())
            return

        usage: Usage = getattr(self.provider, "last_usage", Usage()) or Usage()
        self.provider.last_usage = Usage()
        total = usage.total_tokens or (usage.input_tokens + usage.output_tokens)
        if usage.input_tokens or usage.output_tokens or total:
            yield AdapterEvent(
                "usage",
                {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": total,
                },
            )

        if action_count == 0:
            detail = (
                f"Model returned invalid action JSON: {'; '.join(parse_errors[-2:])}"
                if parse_errors
                else f"Model did not emit a valid JSON action (got {preview!r})"
            )
            yield AdapterEvent(
                "error",
                {"code": MODEL_UNAVAILABLE, "message": detail, "retryable": False},
            )
            return

        yield AdapterEvent(
            "turn_completed",
            {"finish_reason": finish_reason, "action_count": action_count},
        )


class StepProviderAdapter(InferenceAdapter):
    """Wraps any existing step-based :class:`Provider` behind InferenceAdapter."""

    def __init__(
        self,
        *,
        route: str,
        provider_factory: Callable[[], Provider],
        profiles: tuple[str, ...] = ("auto",),
        priority: int = 100,
        streaming_actions: bool = True,
        temporal_frames: int = 2,
        max_fps: int = 4,
        owns_provider: bool = True,
        model_coord_space: str = "pixel",
    ) -> None:
        self.route = route
        self._factory = provider_factory
        self.profiles = profiles
        self.priority = priority
        self._owns_provider = owns_provider
        self._model_coord_space = model_coord_space
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=streaming_actions,
            temporal_frames=temporal_frames,
            audio=False,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max_fps,
            max_frame_width=1280,
            modes=("step",),
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        provider = self._factory()
        return _StepAdapterSession(
            cfg,
            provider,
            owns_provider=self._owns_provider,
            model_coord_space=self._model_coord_space,
        )


class _RealtimeAdapterSession(AdapterSession):
    """Wraps a duplex :class:`RealtimeSession` (Gemini Live / OpenAI Realtime)."""

    def __init__(self, cfg: SessionConfig, rt_session: Any) -> None:
        self.cfg = cfg
        self.rt = rt_session
        self._frame_lock = asyncio.Lock()
        self._pushed_seq: int | None = None
        self._connected = False
        self._connect_lock = asyncio.Lock()
        self._cancelled_turns: deque[str] = deque(maxlen=128)

    async def _ensure_connected(self) -> None:
        if self._connected:
            return
        async with self._connect_lock:
            if not self._connected:
                await self.rt.connect()
                self._pushed_seq = None
                self._connected = True

    async def push_frame(self, frame: FramePacket) -> None:
        await self._ensure_connected()
        async with self._frame_lock:
            self._pushed_seq = None
            await self.rt.send_frame(frame.data)
            self._pushed_seq = frame.frame_seq

    async def push_audio(self, pcm16: bytes) -> None:
        await self._ensure_connected()
        await self.rt.send_audio(pcm16)

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        await self._ensure_connected()
        prompt = req.user_messages[-1] if req.user_messages else self.cfg.task
        # The gateway normally forwards the observation before turn.request.
        # Consume that push once. New/fallback sessions still need the image.
        async with self._frame_lock:
            pushed_seq, self._pushed_seq = self._pushed_seq, None
            if pushed_seq != req.frame.frame_seq:
                await self.rt.send_frame(req.frame.data)
            await self.rt.send_text(prompt)

        scanner = JsonObjectStream()
        action_count = 0
        finish_reason = "actions"
        async for ev in self.rt.events():
            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError()
            etype = ev.get("type")
            if etype == "text_delta":
                for obj_text in scanner.feed(str(ev.get("text") or "")):
                    try:
                        plans = parse_plans(obj_text, req.frame.width, req.frame.height)
                    except ActionError:
                        continue
                    for plan in plans:
                        try:
                            norm = action_pixel_to_norm1000(plan.action, req.frame.width, req.frame.height)
                        except ProtocolError:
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
                            finish_reason = norm["type"]
            elif etype == "interrupted":
                yield AdapterEvent("interrupted", {"reason": "server_vad"})
                yield AdapterEvent("turn_completed", {"finish_reason": "interrupted", "action_count": action_count})
                return
            elif etype == "turn_complete":
                yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})
                return
            elif etype == "error":
                yield AdapterEvent(
                    "error",
                    {"code": MODEL_UNAVAILABLE, "message": str(ev.get("message") or "realtime error"), "retryable": True},
                )
                return
            elif etype == "closed":
                break

        yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)

    async def close(self) -> None:
        try:
            await self.rt.close()
        except Exception:  # noqa: BLE001
            pass


class RealtimeProviderAdapter(InferenceAdapter):
    """Wraps a duplex realtime provider session behind InferenceAdapter."""

    def __init__(
        self,
        *,
        route: str,
        session_factory: Callable[[SessionConfig], Any],
        profiles: tuple[str, ...] = ("auto", "realtime", "low-latency"),
        priority: int = 90,
        max_fps: int = 8,
    ) -> None:
        self.route = route
        self._factory = session_factory
        self.profiles = profiles
        self.priority = priority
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
        return _RealtimeAdapterSession(cfg, self._factory(cfg))


class AdapterRegistry:
    """Routes capability requirements + opaque profile to ordered adapter candidates."""

    def __init__(self) -> None:
        self._adapters: list[InferenceAdapter] = []

    def register(self, adapter: InferenceAdapter) -> None:
        self._adapters.append(adapter)
        self._adapters.sort(key=lambda a: a.priority)

    @property
    def adapters(self) -> list[InferenceAdapter]:
        return list(self._adapters)

    def supported_modes(self) -> list[str]:
        modes: list[str] = []
        for a in self._adapters:
            for m in a.capabilities().modes:
                if m not in modes:
                    modes.append(m)
        return modes or ["step"]

    def max_temporal_frames(self) -> int:
        return max((a.capabilities().temporal_frames for a in self._adapters), default=1)

    def resolve(
        self,
        *,
        mode: str = "step",
        profile: str = "auto",
        requirements: dict[str, Any] | None = None,
    ) -> list[InferenceAdapter]:
        req = requirements or {}
        need_audio = bool(req.get("audio", False))
        need_vision = bool(req.get("vision", True))

        candidates: list[InferenceAdapter] = []
        for adapter in self._adapters:
            caps = adapter.capabilities()
            if mode not in caps.modes:
                continue
            if need_vision and not caps.vision:
                continue
            if need_audio and not caps.audio:
                continue
            candidates.append(adapter)

        if not candidates:
            return []

        norm_profile = (profile or "auto").strip() or "auto"
        if norm_profile == "auto" or (norm_profile == "step" and mode == "step"):
            # Only adapters explicitly opting into "auto" may serve default routing;
            # demo/mock adapters must never silently catch real-desktop failures.
            return [a for a in candidates if "auto" in a.profiles]

        return [a for a in candidates if norm_profile in a.profiles or a.route == norm_profile]


def build_default_registry(settings: Settings, *, include_mock_fallback: bool = False) -> AdapterRegistry:
    """Create an :class:`AdapterRegistry` from server-side provider settings."""
    if settings.provider == "codex":
        raise ValueError("Codex CLI is a direct provider only. Choose a different gateway provider.")
    registry = AdapterRegistry()

    if settings.provider == "mock":
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("auto", "demo", "mock", "low-latency"),
                priority=10,
                temporal_frames=2,
                max_fps=10,
            )
        )
        return registry

    if settings.provider == "qwen-stream":
        from .qwen_stream import QwenStreamAdapter

        registry.register(QwenStreamAdapter(
            settings.effective_model,
            pixels=int(os.environ.get("OPENSKYDIVE_QWEN_PIXELS", "262144")),
            kv_mode=os.environ.get("OPENSKYDIVE_QWEN_KV_MODE", "auto"),
            allowed_actions=os.environ.get("OPENSKYDIVE_QWEN_ACTIONS", ""),
        ))
        return registry

    if settings.provider == "local-omni":
        from .local_omni import DEFAULT_OMNI_ADAPTER, LocalOmniAdapter

        adapter_id = os.environ.get("OPENSKYDIVE_OMNI_ADAPTER", DEFAULT_OMNI_ADAPTER)
        load_4bit = os.environ.get("OPENSKYDIVE_OMNI_4BIT", "1") != "0"
        compact_env = os.environ.get("OPENSKYDIVE_OMNI_COMPACT", "").strip().lower()
        compact_flag = None if not compact_env else (compact_env in {"1", "true", "yes"})
        max_px = int(os.environ.get("OPENSKYDIVE_OMNI_MAX_PIXELS", "2359296") or "2359296")
        kv_mode = os.environ.get("OPENSKYDIVE_OMNI_KV_MODE", "auto").strip().lower() or "auto"
        max_kv_turns = int(os.environ.get("OPENSKYDIVE_OMNI_MAX_KV_TURNS", "4") or "4")
        max_kv_tokens = int(os.environ.get("OPENSKYDIVE_OMNI_MAX_KV_TOKENS", "8192") or "8192")
        swa_window = int(os.environ.get("OPENSKYDIVE_OMNI_SWA_WINDOW", "0") or "0")
        registry.register(
            LocalOmniAdapter(
                model_id=settings.effective_model,
                adapter_id=adapter_id,
                load_in_4bit=load_4bit,
                image_max_pixels=max_px,
                compact=compact_flag,
                kv_mode=kv_mode,
                max_kv_turns=max_kv_turns,
                max_kv_tokens=max_kv_tokens,
                swa_window=swa_window,
                route="local-omni-4bit" if load_4bit else "local-omni",
                profiles=("auto", "local", "realtime", "low-latency"),
                priority=10,
            )
        )
        return registry

    if settings.provider == "sglang":
        from .sglang_realtime import DEFAULT_SGLANG_BASE_URL, DEFAULT_SGLANG_MODEL, SGLangRealtimeAdapter

        fmt = (os.environ.get("OPENSKYDIVE_SGLANG_FORMAT", "compact") or "compact").strip().lower()
        kv_mode = (os.environ.get("OPENSKYDIVE_SGLANG_KV_MODE", "auto") or "auto").strip().lower()
        max_turns = int(os.environ.get("OPENSKYDIVE_SGLANG_MAX_TURNS", "4") or "4")
        raw_constrained = os.environ.get("OPENSKYDIVE_SGLANG_CONSTRAINED")
        constrained: bool | None = (
            raw_constrained.strip().lower() in {"1", "true", "yes"}
            if raw_constrained is not None and raw_constrained.strip()
            else None
        )
        raw_coord = (os.environ.get("OPENSKYDIVE_SGLANG_COORD_SPACE", "auto") or "auto").strip().lower()
        coord_space = raw_coord if raw_coord in {"auto", "norm1000", "pixels"} else "auto"
        try:
            json_max_tokens = int(os.environ.get("OPENSKYDIVE_SGLANG_MAX_TOKENS", "128") or "128")
        except ValueError:
            json_max_tokens = 128
        raw_early = os.environ.get("OPENSKYDIVE_SGLANG_EARLY_ABORT_JSON", "1").strip().lower()
        early_abort_json = raw_early not in {"0", "false", "no", "off"}
        registry.register(
            SGLangRealtimeAdapter(
                model=settings.effective_model or DEFAULT_SGLANG_MODEL,
                base_url=settings.effective_base_url or DEFAULT_SGLANG_BASE_URL,
                api_key=settings.effective_api_key or "local",
                format=fmt,
                kv_mode=kv_mode,
                max_radix_turns=max_turns,
                constrained=constrained,
                coord_space=coord_space,
                json_max_tokens=json_max_tokens,
                early_abort_json=early_abort_json,
                max_fps=max(2, min(10, int(settings.fps or 8))),
                route="sglang-realtime",
                profiles=("auto", "realtime", "low-latency", "balanced", "sglang", "local-realtime"),
                priority=10,
            )
        )
        # Optional L3 fallback candidate: an OpenAI-compatible endpoint used only
        # on retryable pre-action failures (no action emitted yet), matching the
        # gateway's existing fallback boundary. Configured purely via env (no keys
        # required in the client). When unset, behavior is unchanged.
        fb_base = (os.environ.get("OPENSKYDIVE_SGLANG_FALLBACK_BASE_URL") or "").strip()
        fb_model = (os.environ.get("OPENSKYDIVE_SGLANG_FALLBACK_MODEL") or "").strip()
        fb_key = (
            os.environ.get("OPENSKYDIVE_SGLANG_FALLBACK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if fb_base and fb_model:
            from ..providers.openai_compat import OpenAICompatProvider

            def _make_sglang_fallback() -> Provider:
                return OpenAICompatProvider(
                    model=fb_model,
                    base_url=fb_base,
                    api_key=fb_key,
                    reuse_connections=True,
                    tool_calling=True,
                )

            registry.register(
                StepProviderAdapter(
                    route="sglang-fallback",
                    provider_factory=_make_sglang_fallback,
                    profiles=("auto", "realtime", "low-latency", "balanced", "sglang"),
                    priority=50,
                    temporal_frames=2,
                    max_fps=4,
                )
            )
        return registry

    if settings.provider == "deepseek":
        from .deepseek_realtime import DeepSeekRealtimeSimAdapter

        registry.register(
            DeepSeekRealtimeSimAdapter(
                model=settings.effective_model,
                base_url=settings.effective_base_url,
                api_key=settings.effective_api_key,
                route="deepseek-realtime-sim",
                profiles=("auto", "realtime", "low-latency", "deepseek"),
                priority=15,
                max_fps=max(1, min(10, int(settings.fps or 4))),
            )
        )
        if include_mock_fallback:
            registry.register(
                StepProviderAdapter(
                    route="demo-mock",
                    provider_factory=MockProvider,
                    profiles=("demo", "mock"),
                    priority=900,
                    temporal_frames=2,
                    max_fps=10,
                )
            )
        return registry

    if settings.l2_base_url:
        from .local_realtime import LocalVllmRealtimeAdapter

        registry.register(
            LocalVllmRealtimeAdapter(
                model=settings.l2_model or "local-omni",
                base_url=settings.l2_base_url,
                api_key=settings.effective_l2_api_key or "local",
                format=settings.l2_format,
                compact_thought=bool(getattr(settings, "l2_compact_thought", False)),
                kv_mode=str(getattr(settings, "l2_kv_mode", "auto") or "auto"),
                max_fps=max(2, min(10, int(settings.fps or 4))),
                profiles=("auto", "realtime", "low-latency", "balanced", "local-realtime", "vllm"),
                priority=12,
            )
        )

    # A custom HTTP-compatible API key must never be reused for a vendor's
    # default realtime service. A separate websocket URL is an explicit opt-in.
    native_url = (settings.effective_base_url == settings.defaults["base_url"].rstrip("/")
                  or settings.effective_base_url.startswith(("ws://", "wss://")))
    if settings.provider in {"gemini", "openai"} and settings.effective_api_key and native_url:
        from ..providers.base import ACTION_SCHEMA_DOC
        from ..providers.realtime import GeminiLiveSession, OpenAIRealtimeSession

        provider_name = settings.provider
        raw_base = (settings.base_url or "").strip()
        # A ws:// / wss:// base_url points native realtime adapters at a custom
        # duplex endpoint or local test/proxy server instead of the vendor default.
        ws_url = raw_base if raw_base.startswith(("ws://", "wss://")) else None

        def _native_factory(cfg: SessionConfig) -> Any:
            prompt = "\n".join(
                [
                    f"Task: {cfg.task}",
                    cfg.instructions,
                    "",
                    ACTION_SCHEMA_DOC,
                    "Reply with ONE JSON action object and no extra text.",
                ]
            )
            if provider_name == "gemini":
                return GeminiLiveSession(
                    model=settings.effective_model,
                    api_key=settings.effective_api_key,
                    instructions=prompt,
                    url=ws_url,
                )
            model = settings.effective_model
            if "realtime" not in model.lower():
                model = "gpt-realtime"
            return OpenAIRealtimeSession(
                model=model,
                api_key=settings.effective_api_key,
                instructions=prompt,
                url=ws_url,
            )

        registry.register(
            RealtimeProviderAdapter(
                route=f"native-{provider_name}-realtime",
                session_factory=_native_factory,
                profiles=("realtime", "native-realtime"),
                priority=8,
                max_fps=8,
            )
        )

    route_alias = f"primary-{settings.provider}"

    def make_primary() -> Provider:
        return create_provider(settings)

    registry.register(
        StepProviderAdapter(
            route=route_alias,
            provider_factory=make_primary,
            profiles=("auto", "balanced", "high-accuracy", "low-latency"),
            priority=20,
            temporal_frames=2,
            max_fps=4,
        )
    )

    if include_mock_fallback:
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("demo", "mock"),
                priority=900,
                temporal_frames=2,
                max_fps=10,
            )
        )
    return registry
