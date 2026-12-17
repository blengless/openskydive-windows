"""Agent engine: observe -> stream-plan -> safety-review -> act, continuously.

Design highlights
-----------------
* Token streaming with incremental JSON action parsing: complete action objects
  are executed while the model is still generating.
* Two-tier synchronous safety review (fast classifier -> optional reasoning
  monitor) with human confirmation for sensitive actions.
* Mid-task user corrections, ask/user-input pauses, stop + Esc×2, and
  mouse-takeover pause detection for real desktops.
* Structured event audit trail and optional trajectory recording.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .actions import Action, ActionError, ParsedPlan, model_screen_size, parse_plans, rescale_action_to_screen
from .backends.base import ActionResult, Runtime, encode_jpeg
from .client import GatewayClient, GatewayConnectionError, TrajectoryRecorder
from .config import Settings
from .grounding import GroundingRefiner
from .json_stream import JsonObjectStream
from .local_commands import LocalCommandRouter
from .monitor import TwoTierSafety
from .protocol import (
    UNSUPPORTED_CAPABILITY,
    ProtocolError,
    action_norm1000_to_pixel,
    action_pixel_to_norm1000,
    now_ms,
)
from .providers.base import USAGE_DRAIN_TIMEOUT_S, PlanContext, Provider, ProviderError, Usage, open_provider_stream
from .providers.factory import create_provider
from .providers.codex_server import CodexAppServer
from .safety import SafetyPolicy, Verdict, downgrade_for_guide
from .store import Store
from .streaming import ScreenDiffDetector

logger = logging.getLogger("openskydive.agent")

Broadcaster = Callable[[dict[str, Any]], Awaitable[None]]

ACTION_SPEED_PRESETS = {"deliberate": 600, "balanced": 1800, "fast": 5000}

_MEMORY_RE = re.compile(r"^(?:remember(?:\s+that)?|请?记住|记一下)\s*[:：,，]?\s*(.+)$", re.I)


@dataclass
class SessionInfo:
    id: str
    task: str
    started_at: float
    source: str = "text"
    status: str = "running"
    step: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


def scan_json_objects(buffer: str, start: int = 0) -> tuple[list[str], int]:
    """Incrementally extract complete balanced ``{...}`` objects from *buffer*.

    Returns (objects, next_scan_offset). If an object is still incomplete, scanning
    resumes from its opening brace on the next call.
    """
    scanner = JsonObjectStream()
    objects = scanner.feed(buffer[start:])
    return objects, len(buffer) - scanner.pending_length


class BusyError(RuntimeError):
    pass


class AgentEngine:
    def __init__(
        self,
        settings: Settings,
        runtime: Runtime,
        store: Store,
        *,
        broadcaster: Broadcaster | None = None,
        provider: Provider | None = None,
        monitor_provider: Provider | None = None,
        gateway_client: GatewayClient | None = None,
        recordings_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.store = store
        self.broadcaster = broadcaster
        self._provider_override = provider
        self._monitor_override = monitor_provider
        self._gateway_override = gateway_client
        self._recordings_dir = recordings_dir

        self.session: SessionInfo | None = None
        self.state: str = "idle"
        self.stop_reason: str | None = None
        self._runner: asyncio.Task | None = None
        self._cancel = asyncio.Event()
        self._confirm_future: asyncio.Future | None = None
        self._confirm_id: str | None = None
        self._ask_event = asyncio.Event()
        self._stream_task: asyncio.Task | None = None
        self._provider: Provider | None = None
        self._codex_server = CodexAppServer()
        self._gateway: GatewayClient | None = None
        self._active_turn_id: str | None = None
        self._recorder: TrajectoryRecorder | None = None
        self._last_frame_seq: int | None = None
        self._last_recorded_frame_seq: int | None = None
        self._last_frame_rel: str | None = None
        self._prev_frame_rel: str | None = None
        self._safety: TwoTierSafety | None = None
        self._current_source = "text"
        self._prev_frame: Any = None
        self._pending_confirm_payload: dict[str, Any] | None = None
        self._last_confirm_id: str | None = None
        self._cursor_baseline: tuple[int, int] | None = None
        self._phys_mouse_seq: int = 0
        self._ownership: str = "agent"
        self._resume_event = asyncio.Event()
        # Optional duplex realtime session (see providers/realtime.py); when set,
        # binary microphone frames from the console are forwarded via send_audio().
        self.realtime: Any = None
        # Optional callable returning the latest L1 FrameAnalysis (set by server.py).
        self.stream_provider: Any = None
        self.last_tier: dict[str, Any] | None = None
        self._local_router = LocalCommandRouter()
        self._grounder: GroundingRefiner | None = None
        # Pre-session PCM16 16kHz mono ring (max 6s, memory only) so users can speak
        # before a gateway session opens and have the full clip flushed to native-audio models.
        self._pending_audio = bytearray()
        self._max_pending_audio_bytes = 16000 * 2 * 6
        # L1 post-action settle cache & loop-guard state (real desktop).
        self._pending_frame: Any = None
        self._observed_window: int | None = None
        self._pre_action_frame: Any = None
        self._last_screen_changed: bool | None = None
        self._last_settle_analysis: Any = None
        # Reuse one GatewayClient/WebSocket across tasks on this engine.
        self._gateway_client: GatewayClient | None = None
        self._gateway_client_key: tuple[str, str] | None = None
        self._monitor_provider: Provider | None = None

    # ------------------------------------------------------------------ status
    @property
    def active(self) -> bool:
        return bool(self._runner and not self._runner.done())

    @property
    def using_gateway(self) -> bool:
        if self._provider_override is not None:
            return False
        return bool(self._gateway_override is not None or self.settings.gateway_url.strip())

    def status(self) -> dict[str, Any]:
        s = self.session
        gateway_mode = self.using_gateway
        return {
            "state": self.state,
            "active": self.active,
            "session_id": s.id if s else None,
            "task": s.task if s else None,
            "step": s.step if s else 0,
            "stop_reason": self.stop_reason,
            "runtime": self.runtime.mode,
            "vision_only": self.settings.vision_only,
            "screen": list(self.runtime.size),
            "provider": "gateway" if gateway_mode else (self._provider.name if self._provider else self.settings.provider),
            "model": (self._gateway.route if self._gateway else self.settings.gateway_profile) if gateway_mode else self.settings.effective_model,
            "gateway_mode": gateway_mode,
            "gateway_url": self.settings.gateway_url if gateway_mode else "",
            "route": self._gateway.route if self._gateway else None,
            "recording": bool(self.settings.record_trajectory),
            "auto_overlay": bool(self.settings.auto_overlay),
            "input_tokens": s.input_tokens if s else 0,
            "output_tokens": s.output_tokens if s else 0,
            "budget_tokens": self.settings.budget_tokens,
            "confirmation": self._pending_confirm_payload,
            "tier": self.last_tier,
            "ownership": self._ownership,
        }

    # ---------------------------------------------------------------- emitting
    async def resume(self) -> bool:
        """Hand control back from USER_OWNED pause to AGENT_OWNED execution."""
        if not self.active or self.state != "paused" or self._ownership != "user":
            return False
        self._phys_mouse_seq = self._safe_physical_mouse_seq()
        self._cursor_baseline = self._safe_cursor_pos()
        self._resume_event.set()
        return True

    async def _emit(self, type_: str, data: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        sid = session.id if session else ""
        ts = time.time()
        event: dict[str, Any] = {"session_id": sid, "ts": ts, "type": type_, "data": data}
        if session is not None:
            progress = None
            if type_ in {"action", "usage"}:
                progress = (session.step, session.input_tokens, session.output_tokens)
            stored = self.store.add_event(sid, type_, data, ts, progress=progress)
            event["id"] = stored["id"]
        if self.broadcaster is not None:
            try:
                await self.broadcaster(event)
            except Exception:  # noqa: BLE001
                logger.exception("broadcaster failed")
        return event

    # ------------------------------------------------------------------ control
    def start_task(self, task: str, *, source: str = "text") -> str:
        if self.active:
            raise BusyError("A task is already running. Send guidance or stop it first.")
        task = (task or "").strip()
        if not task:
            raise ValueError("Task text is empty.")
        session = SessionInfo(id=uuid.uuid4().hex[:12], task=task, started_at=time.time(), source=source)
        self.session = session
        self._current_source = source
        self.state = "running"
        self.stop_reason = None
        self._cancel = asyncio.Event()
        self._confirm_future = None
        self._confirm_id = None
        self._pending_confirm_payload = None
        self._last_confirm_id = None
        self._cursor_baseline = None
        self._phys_mouse_seq = self._safe_physical_mouse_seq()
        self._ownership = "agent"
        self._resume_event = asyncio.Event()
        self._ask_event = asyncio.Event()
        self._stream_task = None
        self._prev_frame = None
        self._active_turn_id = None
        self._last_frame_seq = None
        self._last_recorded_frame_seq = None
        self._last_frame_rel = None
        self._prev_frame_rel = None
        self._pending_frame = None
        self._observed_window = None
        self._pre_action_frame = None
        self._last_screen_changed = None
        self._last_settle_analysis = None
        self._recorder = None
        if self.settings.record_trajectory:
            self._recorder = TrajectoryRecorder(
                session.id,
                task=task,
                mode=self.runtime.mode,
                screen_size=self.runtime.size,
                root=self._recordings_dir,
            )
        if self.using_gateway:
            self._provider = None
            if self._gateway_override is not None:
                self._gateway = self._gateway_override
            else:
                key = (self.settings.gateway_url, self.settings.gateway_token)
                if self._gateway_client is None or self._gateway_client_key != key:
                    old = self._gateway_client
                    if old is not None:
                        try:
                            asyncio.get_running_loop().create_task(old.close())
                        except RuntimeError:
                            pass
                    self._gateway_client = GatewayClient(
                        self.settings.gateway_url,
                        token=self.settings.gateway_token,
                    )
                    self._gateway_client_key = key
                self._gateway = self._gateway_client
            monitor = self._make_monitor_provider()
            self._monitor_provider = monitor
            self._safety = TwoTierSafety(
                SafetyPolicy(self.settings.policy, vision_only=self.settings.vision_only),
                monitor_provider=monitor,
                mode=self.settings.monitor if monitor is not None else "off",
            )
            store_provider = "gateway"
            store_model = self.settings.gateway_profile
        else:
            self._gateway = None
            self._provider = self._make_provider()
            monitor = self._make_monitor_provider()
            self._monitor_provider = monitor
            self._safety = TwoTierSafety(
                SafetyPolicy(self.settings.policy, vision_only=self.settings.vision_only),
                monitor_provider=monitor,
                mode=self.settings.monitor if monitor is not None and self._provider.name != "mock" else "off",
            )
            store_provider = self._provider.name
            store_model = self.settings.effective_model
        self.store.create_session(
            session.id,
            task,
            mode=self.runtime.mode,
            provider=store_provider,
            model=store_model,
            started_at=session.started_at,
        )
        self._runner = asyncio.create_task(self._run_session(session), name=f"openskydive-{session.id}")
        return session.id

    async def run_task(self, task: str, *, source: str = "text") -> dict[str, Any]:
        """Start a task and wait for it to finish (used by the CLI/test-suite)."""
        self.start_task(task, source=source)
        assert self._runner is not None
        await self._runner
        assert self.session is not None
        return {
            "session_id": self.session.id,
            "status": self.session.status,
            "stop_reason": self.stop_reason,
            "steps": self.session.step,
            "input_tokens": self.session.input_tokens,
            "output_tokens": self.session.output_tokens,
            "events": self.store.get_events(self.session.id),
        }

    def _make_provider(self) -> Provider:
        if self._provider_override is not None:
            return self._provider_override
        if self.settings.provider == "codex":
            return create_provider(self.settings, codex_server=self._codex_server)
        return create_provider(self.settings)

    async def prepare_codex(self) -> None:
        """Warm the local process only. No image or task is sent before user input."""
        if self._provider_override is not None or self.using_gateway or self.settings.provider != "codex":
            await self._codex_server.aclose()
            return
        try:
            await self._codex_server.start()
        except ProviderError as exc:
            # The user can still open Settings or install the CLI and retry.
            logger.warning("Codex prewarm failed: %s", exc)

    def _make_monitor_provider(self) -> Provider | None:
        if self.settings.monitor != "auto":
            return None
        if self._monitor_override is not None:
            return self._monitor_override
        if self.using_gateway:
            # Optional local safety-monitor model (OpenAI-compatible endpoint) so
            # gateway mode can still run tier-2 review without sending data to the cloud.
            base_url = (os.environ.get("OPENSKYDIVE_MONITOR_BASE_URL") or "").strip()
            model = (os.environ.get("OPENSKYDIVE_MONITOR_MODEL") or "").strip()
            if not base_url or not model:
                return None
            from .providers.openai_compat import OpenAICompatProvider

            return OpenAICompatProvider(
                model=model,
                base_url=base_url,
                api_key=(os.environ.get("OPENSKYDIVE_MONITOR_API_KEY") or "local").strip(),
                timeout=8.0,
                reuse_connections=True,
            )
        if self._provider_override is not None or self.settings.provider == "codex":
            return None
        try:
            provider = create_provider(self.settings)
        except Exception:  # noqa: BLE001
            return None
        return provider

    def _interrupt_turn(self) -> None:
        """Wake a blocked turn without cancelling an input already sent to the OS."""
        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.set_result(False)
        self._ask_event.set()
        self._cancel_stream()

    def _cancel_stream(self) -> None:
        # Claim cancellation once. A second cancel during provider cleanup can
        # interrupt turn/interrupt or thread/unsubscribe on a shared server.
        stream, self._stream_task = self._stream_task, None
        if stream is not None and not stream.done():
            stream.cancel()

    def _interrupted(self, session: SessionInfo, ctx: PlanContext | None) -> bool:
        # Local turns snapshot the full history. Gateway turns drain pending
        # messages at the start of each request, so any remaining ones are new.
        seen = len(ctx.corrections) if ctx is not None else 0
        return self._cancel.is_set() or len(session.corrections) != seen

    async def _stop_gateway_turn(self) -> None:
        # The stop callback and the event consumer can wake concurrently.
        # Claim the turn before yielding so only one cancellation goes out.
        turn_id, self._active_turn_id = self._active_turn_id, None
        if self._gateway is not None and turn_id:
            try:
                await self._gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
            except Exception:  # noqa: BLE001
                pass

    async def stop(self, reason: str = "user") -> bool:
        if not self.active:
            return False
        self.stop_reason = reason
        self._cancel.set()
        self._interrupt_turn()
        await self._stop_gateway_turn()
        await self._emit("stop_requested", {"reason": reason})
        assert self._runner is not None
        if asyncio.current_task() is self._runner:
            # stop() called from inside an engine event listener: the runner will
            # notice the cancel flag at its next check; awaiting itself would deadlock.
            return True
        try:
            await self._runner
        except Exception:  # noqa: BLE001
            logger.exception("runner crashed while stopping")
        return True

    async def send_message(self, text: str) -> bool:
        """Mid-task guidance / reply to an ``ask`` action, or voice confirmation approval/denial."""
        text = (text or "").strip()
        if not text or not self.active or self.session is None or self._cancel.is_set():
            return False
        # When waiting for a safety confirmation, short spoken/typed approvals ("发送", "确认", "好的",
        # "yes", "ok") should resolve the pending confirmation directly instead of cancelling & replanning.
        if (
            self.state == "waiting_confirmation"
            and self._confirm_future is not None
            and not self._confirm_future.done()
        ):
            cleaned_confirm = text.lower().strip("，,。.！!？?、~… \t\n")
            approve_set = {
                "确认", "确定", "好的", "好", "可以", "行", "是", "是的", "对",
                "发送", "发", "继续", "允许", "同意", "点吧", "执行",
                "ok", "okay", "yes", "yeah", "yep", "confirm", "approve", "send", "continue", "go", "go ahead",
            }
            deny_set = {
                "取消", "不要", "别发", "别点", "拒绝", "算了", "不", "不行", "不是", "不同意",
                "no", "nope", "cancel", "deny", "reject", "abort", "dont", "don't",
            }
            if cleaned_confirm in approve_set:
                await self._emit("user_message", {"text": text, "source": "text", "confirm": "approve"})
                return self.resolve_confirmation(True)
            if cleaned_confirm in deny_set:
                await self._emit("user_message", {"text": text, "source": "text", "confirm": "deny"})
                return self.resolve_confirmation(False)
        # Invalidate the old plan before yielding to any event listener.
        self.session.corrections.append(text)
        self._interrupt_turn()
        await self._emit("user_message", {"text": text, "source": "text"})
        if self.settings.memory_enabled:
            m = _MEMORY_RE.match(text)
            if m:
                content = m.group(1).strip()
                if content:
                    self.store.add_memory(content)
                    await self._emit("memory", {"text": content, "action": "added"})
        return True

    async def send_audio(self, pcm16: bytes) -> None:
        """Forward raw PCM16 16kHz mono microphone audio to gateway or realtime hook."""
        if not pcm16:
            return
        if self._gateway is not None and self._gateway.connected and self._gateway.session_id:
            try:
                await self._gateway.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("gateway audio forwarding failed", exc_info=True)
            return
        if self.using_gateway:
            self._pending_audio.extend(pcm16)
            if len(self._pending_audio) > self._max_pending_audio_bytes:
                overflow = len(self._pending_audio) - self._max_pending_audio_bytes
                overflow += overflow % 2
                del self._pending_audio[:overflow]
            return
        if self.realtime is not None:
            try:
                await self.realtime.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("realtime audio forwarding failed", exc_info=True)

    async def end_audio(self) -> None:
        if self._gateway is not None and self._gateway.connected and self._gateway.session_id:
            try:
                await self._gateway.end_audio()
            except Exception:  # noqa: BLE001
                pass

    def resolve_confirmation(self, approved: bool, request_id: str | None = None) -> bool:
        if self._confirm_future is None or self._confirm_future.done():
            return False
        if request_id and self._confirm_id and request_id != self._confirm_id:
            return False
        if approved and self.settings.takeover_guard and self.runtime.mode == "real":
            # Clicking Approve is part of the handoff. A physical event *after*
            # this point must still pause the agent, including after a key press.
            self._phys_mouse_seq = self._safe_physical_mouse_seq()
            self._cursor_baseline = self._safe_cursor_pos()
        self._confirm_future.set_result(bool(approved))
        return True

    async def close(self) -> None:
        if self.active:
            await self.stop("shutdown")
        if self._provider is not None:
            try:
                await self._provider.aclose()
            except Exception:  # noqa: BLE001
                pass
        await self._codex_server.aclose()
        if self._grounder is not None:
            try:
                await self._grounder.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._grounder = None
        if self._gateway_client is not None:
            try:
                await self._gateway_client.close()
            except Exception:  # noqa: BLE001
                pass
            self._gateway_client = None
            self._gateway_client_key = None

    def _planner_metadata(self, *, initial: bool = False) -> dict[str, Any]:
        """Use one observation boundary for both direct and gateway planners."""
        if self.settings.vision_only:
            return {"mode": self.runtime.mode, "vision_only": True}
        meta = dict(self.runtime.metadata())
        meta.setdefault("mode", self.runtime.mode)
        if "targets" in meta:
            meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}
        if not initial and self.runtime.mode == "real":
            try:
                elements = self.runtime.ui_elements()
            except Exception:  # optional accessibility adapter
                elements = []
            if elements:
                meta["ui_elements"] = [
                    {
                        "label": str(item.get("label") or item.get("name") or item.get("text") or "")[:80],
                        "box": item.get("box") or item.get("rect") or item.get("bounds"),
                    }
                    for item in elements[:30]
                    if isinstance(item, dict)
                ]
        return meta

    def _planner_history(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.settings.vision_only:
            return list(events)
        # Receipts can reveal file names, window titles or even a simulator's
        # exact state. A delivered input is not proof of completing the task.
        return [
            {k: item[k] for k in ("step", "action", "describe", "ok", "kind") if k in item}
            for item in events
        ]

    @property
    def _use_shortcuts(self) -> bool:
        return self.settings.local_fast_commands and not self.settings.vision_only

    def _get_grounder(self) -> GroundingRefiner:
        use_codex = self.settings.provider == "codex" and not self.using_gateway
        base_url = "" if use_codex else self.settings.grounder_base_url
        if (
            self._grounder is None
            or self._grounder.anchor_enabled != (self.settings.grounding_anchor and not self.settings.vision_only)
            or self._grounder.base_url != base_url
            or self._grounder.model != self.settings.grounder_model
            or self._grounder.zoom_crop != bool(self.settings.grounder_zoom_crop)
            or self._grounder.offload_embeddings != bool(self.settings.grounder_offload_embeddings)
            or self._grounder.prefill_graph != bool(self.settings.grounder_prefill_graph)
        ):
            self._grounder = GroundingRefiner(
                anchor_enabled=(self.settings.grounding_anchor and not self.settings.vision_only),
                base_url=base_url,
                model=self.settings.grounder_model,
                api_key="" if use_codex else self.settings.effective_grounder_api_key,
                zoom_crop=bool(self.settings.grounder_zoom_crop),
                offload_embeddings=bool(self.settings.grounder_offload_embeddings),
                prefill_graph=bool(self.settings.grounder_prefill_graph),
            )
        return self._grounder

    async def _try_l0_local_commands(
        self,
        session: SessionInfo,
        *,
        override_text: str | None = None,
    ) -> str | None:
        """L0 zero-screenshot deterministic fast path (still runs full safety & audit)."""
        if not self._use_shortcuts:
            return None
        target_text = override_text if override_text is not None else session.task
        plans = self._local_router.match(
            target_text,
            screen_size=self.runtime.size,
            runtime_mode=self.runtime.mode,
            allow_macros=bool(getattr(self.settings, "local_macros", False)),
        )
        if not plans:
            return None
        is_mid_session = override_text is not None
        tier_info = {
            "tier": "L0",
            "action_tier": "L0",
            "reason": (
                "L0 mid-session local command bypass"
                if is_mid_session
                else "L0 zero-screenshot local command bypass"
            ),
            "complexity": 0,
            "budget_ms": 0,
            "mode": self.settings.tier_mode,
        }
        self.last_tier = tier_info
        await self._emit("tier", tier_info)
        for plan in plans:
            if self._cancel.is_set():
                return "stopped"
            outcome = await self._handle_plan(session, None, plan)
            if outcome == "continue":
                # If an L0 action failed (e.g., open_app couldn't find the shortcut),
                # abort the remaining L0 batch (don't emit a bogus "done") and fall back to VLM.
                if session.history and not session.history[-1].get("ok", True):
                    return None
                self._local_router.record_completed(plan.action)
                continue
            if outcome == "safety_denied":
                await self._emit("done", {"step": session.step, "session_id": session.id, "text": "Action was blocked or denied."})
                return "done"
            if outcome in {"done", "stopped", "error"}:
                return outcome
            # User sent mid-task guidance -> hand over to full model loop.
            return None
        return "done"

    async def _try_l0_corrections(self, session: SessionInfo) -> str | None:
        """Intercept mid-session deterministic user corrections (e.g. '上下上下', '左右左右') via L0."""
        if not session.corrections or not self._use_shortcuts:
            return None
        latest = session.corrections[-1]
        if not self._local_router.match(
            latest,
            screen_size=self.runtime.size,
            runtime_mode=self.runtime.mode,
            allow_macros=bool(getattr(self.settings, "local_macros", False)),
        ):
            return None
        saved = list(session.corrections)
        session.corrections.clear()
        outcome = await self._try_l0_local_commands(session, override_text=latest)
        if outcome is None and not session.corrections:
            # L0 failed (e.g., open_app shortcut missing) -> restore corrections for VLM fallback.
            session.corrections.extend(saved)
        return outcome

    # ------------------------------------------------------------- session loop
    async def _run_session(self, session: SessionInfo) -> None:
        try:
            await self._emit(
                "state",
                {
                    "state": "running",
                    "session_id": session.id,
                    "task": session.task,
                    "runtime": self.runtime.mode,
                    "provider": "gateway" if self._gateway is not None else (self._provider.name if self._provider else self.settings.provider),
                    "model": self.settings.gateway_profile if self._gateway is not None else self.settings.effective_model,
                    "gateway_mode": self._gateway is not None,
                    "policy": self.settings.policy,
                    "recording": self._recorder is not None,
                },
            )
            await self._emit("task", {"text": session.task, "source": session.source})
            l0_status = await self._try_l0_local_commands(session)
            if l0_status is not None:
                status = l0_status
            elif self._gateway is not None:
                status = await self._gateway_loop(session)
            else:
                status = await self._loop(session)
            session.status = status
        except asyncio.CancelledError:
            session.status = "stopped"
            self.stop_reason = self.stop_reason or "cancelled"
        except (ProviderError, GatewayConnectionError, ProtocolError) as exc:
            session.status = "error"
            hint = getattr(exc, "hint", "")
            await self._emit("error", {"message": str(exc), "hint": hint})
        except Exception as exc:  # noqa: BLE001
            session.status = "error"
            logger.exception("agent session crashed")
            await self._emit("error", {"message": f"Internal error: {type(exc).__name__}: {exc}"})
        finally:
            ended = time.time()
            self.store.update_session(
                session.id,
                status=session.status,
                ended_at=ended,
                step_count=session.step,
                input_tokens=session.input_tokens,
                output_tokens=session.output_tokens,
            )
            if session.status == "stopped":
                await self._emit("stopped", {"reason": self.stop_reason or "user", "session_id": session.id})
            self.state = "idle"
            await self._emit(
                "state",
                {"state": "idle", "session_id": session.id, "status": session.status},
            )
            await self._emit(
                "session_end",
                {
                    "session_id": session.id,
                    "status": session.status,
                    "stop_reason": self.stop_reason,
                    "steps": session.step,
                    "input_tokens": session.input_tokens,
                    "output_tokens": session.output_tokens,
                },
            )
            if self._recorder is not None:
                try:
                    rec_path = await asyncio.to_thread(self._recorder.finish, session.status)
                    await self._emit(
                        "recording_saved",
                        {
                            "session_id": session.id,
                            "path": str(rec_path),
                            "steps": self._recorder.step_count,
                        },
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("failed to finalize trajectory recording", exc_info=True)
                self._recorder = None
            if self._provider is not None and self._provider_override is None:
                try:
                    await self._provider.aclose()
                except Exception:  # noqa: BLE001
                    pass
            if self._monitor_provider is not None and self._monitor_override is None:
                try:
                    await self._monitor_provider.aclose()
                except Exception:  # noqa: BLE001
                    pass
                self._monitor_provider = None
            if self._gateway is not None and self._gateway_override is None:
                try:
                    # Keep the persistent WebSocket/HTTP pool for the next task and only
                    # retire this gateway session; close() releases the transport.
                    await self._gateway.close_session()
                except Exception:  # noqa: BLE001
                    pass
                self._gateway = None

    async def _gateway_loop(self, session: SessionInfo) -> str:
        """Decoupled client orchestration over openskydive.gateway.v1."""
        assert self._gateway is not None
        gateway = self._gateway
        if not gateway.connected:
            await gateway.connect()

        meta = self._planner_metadata(initial=True)

        profile = (self.settings.gateway_profile or "auto").strip()
        has_pending_audio = bool(self._pending_audio)
        want_realtime = bool(
            self.settings.realtime
            or profile in {"realtime", "local-realtime"}
            or (session.source == "voice" and has_pending_audio)
        )
        want_audio = bool(want_realtime or session.source == "voice" or has_pending_audio)
        session_options = dict(
            task=session.task,
            mode="realtime" if want_realtime else "step",
            instructions=self.settings.custom_instructions,
            profile=profile,
            temporal_frames=2 if self.settings.temporal_context else 1,
            streaming_actions=self.settings.stream_actions,
            audio=want_audio,
            metadata=meta,
        )
        try:
            created = await gateway.create_session(**session_options)
        except ProtocolError as exc:
            # Text turns can use realtime screen streaming without a microphone.
            # Keep explicit audio required and never downgrade a submitted turn.
            if exc.code != UNSUPPORTED_CAPABILITY or not want_realtime or has_pending_audio or session.source == "voice":
                raise
            session_options["audio"] = False
            created = await gateway.create_session(**session_options)
        negotiated_mode = str(created.get("mode") or ("realtime" if want_realtime else "step"))
        negotiated_caps = dict(created.get("capabilities") or {})
        await self._emit(
            "gateway_session",
            {
                "gateway_session_id": created.get("session_id"),
                "mode": negotiated_mode,
                "route": created.get("route"),
                "capabilities": negotiated_caps,
            },
        )
        # Flush any pre-session PCM16 recording captured while the user was speaking
        # before starting the task (native-audio gateway mode, no external STT needed).
        if self._pending_audio:
            pending_bytes = bytes(self._pending_audio)
            self._pending_audio.clear()
            if negotiated_caps.get("audio"):
                try:
                    await gateway.send_audio(pending_bytes)
                    await gateway.end_audio()
                except Exception:  # noqa: BLE001
                    logger.debug("failed to flush pending pre-session audio to gateway", exc_info=True)

        executed_action_ids: set[str] = set()
        last_action_done_ms = 0
        frame_send_lock = asyncio.Lock()
        pump_allowed = asyncio.Event()
        pump_task: asyncio.Task | None = None
        stale_retries = 0

        async def _realtime_frame_pump() -> None:
            """Continuously stream screen frames while realtime mode is active and safe."""
            max_fps = max(1, int(negotiated_caps.get("max_fps") or 4))
            target_fps = max(1, min(max_fps, int(self.settings.fps or 2)))
            interval = 1.0 / float(target_fps)
            while not self._cancel.is_set():
                await asyncio.sleep(interval)
                if self._cancel.is_set() or not gateway.connected:
                    continue
                if not pump_allowed.is_set() or self.state in {"waiting_confirmation", "waiting_user"}:
                    continue
                if frame_send_lock.locked():
                    continue
                async with frame_send_lock:
                    if not pump_allowed.is_set() or not gateway.connected:
                        continue
                    try:
                        t0 = time.perf_counter()
                        img = await self.runtime.capture()
                        cap_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        seq, _, _ = await gateway.send_frame(
                            img,
                            screen_size=self.runtime.size,
                            capture_ts_ms=max(now_ms(), last_action_done_ms + 1),
                            telemetry={"capture_ms": cap_ms, "stream": True},
                        )
                        self._last_frame_seq = seq
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001
                        logger.debug("realtime background frame push skipped", exc_info=True)

        if negotiated_mode == "realtime" and self.settings.temporal_context:
            pump_task = asyncio.create_task(_realtime_frame_pump(), name=f"openskydive-rt-frames-{session.id}")

        try:
            while True:
                if self._cancel.is_set():
                    return "stopped"
                if session.step >= self.settings.max_steps:
                    await self._emit(
                        "error",
                        {
                            "message": f"Reached the maximum of {self.settings.max_steps} steps.",
                            "hint": "Raise 'Max steps' in Settings if this task legitimately needs more actions.",
                        },
                    )
                    return "error"

                # If the physical user grabbed the mouse between steps, yield before
                # capturing or scheduling another turn.
                if session.step > 0:
                    takeover_pos = self._detect_mouse_takeover()
                    if takeover_pos is not None:
                        pump_allowed.clear()
                        await self._wait_for_mouse_idle(session, takeover_pos)
                        if self._cancel.is_set():
                            return "stopped"
                        continue

                # Fast-path deterministic mid-session user commands (e.g. arrow keys / shortcuts)
                # directly through L0 before capturing another screenshot or calling the VLM.
                if session.corrections:
                    l0_mid = await self._try_l0_corrections(session)
                    if l0_mid in {"done", "stopped", "error"}:
                        return l0_mid

                # Pause background pump across observation capture -> turn.request -> turn.started
                # so the 2-frame gateway ring buffer never evicts obs_seq or prev_frame mid-handoff.
                pump_allowed.clear()
                step_before_turn = session.step
                async with frame_send_lock:
                    t_cap0 = time.perf_counter()
                    frame = await self._capture_observation()
                    # Keep the raw (native-resolution) observation so gateway-mode
                    # grounding refinement can crop around the coarse click point.
                    self._prev_frame = frame
                    self._pre_action_frame = frame
                    capture_ms = round((time.perf_counter() - t_cap0) * 1000.0, 2)
                    cap_ts_ms = max(now_ms(), last_action_done_ms + 1)

                    meta = self._planner_metadata()

                    obs_seq, _, raw_jpeg = await gateway.send_frame(
                        frame,
                        screen_size=self.runtime.size,
                        capture_ts_ms=cap_ts_ms,
                        prev_frame_seq=self._last_frame_seq if self.settings.temporal_context else None,
                        telemetry={"capture_ms": capture_ms},
                    )
                    self._prev_frame_rel = self._last_frame_rel
                    self._last_frame_seq = obs_seq
                    self._last_recorded_frame_seq = obs_seq
                    rec_save_task = None
                    if self._recorder is not None:
                        rec_save_task = asyncio.create_task(
                            asyncio.to_thread(self._recorder.save_frame, obs_seq, raw_jpeg)
                        )

                    if self._cancel.is_set():
                        if rec_save_task is not None:
                            rec_save_task.cancel()
                        return "stopped"
                    corrections = list(session.corrections)
                    session.corrections.clear()
                    turn_id = await gateway.request_turn(
                        obs_seq=obs_seq,
                        step=session.step + 1,
                        include_prev=self.settings.temporal_context,
                        history=self._planner_history(session.history[-18:]),
                        user_messages=corrections,
                        memories=self.store.list_memories_text() if self.settings.memory_enabled else [],
                        metadata=meta,
                    )
                    self._active_turn_id = turn_id
                    if rec_save_task is not None:
                        try:
                            self._last_frame_rel = await rec_save_task
                        except Exception:  # noqa: BLE001
                            self._last_frame_rel = None

                await self._emit(
                    "observation",
                    {
                        "step": session.step + 1,
                        "obs_seq": obs_seq,
                        "screen": list(self.runtime.size),
                        "mode": self.runtime.mode,
                        "realtime": negotiated_mode == "realtime",
                        "active_app": meta.get("active_window") or meta.get("active_app"),
                    },
                )

                turn_outcome = await self._consume_gateway_turn(
                    session,
                    gateway,
                    turn_id,
                    executed_action_ids,
                    pump_allowed=pump_allowed,
                )
                pump_allowed.clear()
                last_action_done_ms = now_ms()
                self._active_turn_id = None
                if turn_outcome == "continue" and session.step > step_before_turn:
                    await self._settle_observation(session)
                if turn_outcome == "guidance":
                    # Intercept deterministic mid-session guidance (e.g. "上下上下", "左右左右")
                    # on L0 before forwarding it to the VLM gateway.
                    if session.corrections and self._use_shortcuts and self._local_router.match(
                        session.corrections[-1],
                        screen_size=self.runtime.size,
                        runtime_mode=self.runtime.mode,
                    ):
                        await gateway.cancel_turn(turn_id, reason="local_command")
                        await self._emit("interrupted", {"turn_id": turn_id, "reason": "local_command"})
                        l0_mid = await self._try_l0_corrections(session)
                        if l0_mid in {"done", "stopped", "error"}:
                            return l0_mid
                    # Serialize guidance with turn.request. Keep unsent messages
                    # for that request, never send successful ones a second time.
                    while gateway.connected and session.corrections and not self._cancel.is_set():
                        try:
                            await gateway.send_user_message(session.corrections[0])
                        except Exception:  # noqa: BLE001
                            break
                        session.corrections.pop(0)
                    # The realtime gateway cancels on user.message. A step
                    # gateway (or a failed send) needs an explicit cancellation.
                    if negotiated_mode != "realtime" or session.corrections:
                        await gateway.cancel_turn(turn_id, reason="user_message")
                    await self._emit("interrupted", {"turn_id": turn_id, "reason": "user_message"})
                if turn_outcome == "stale_observation":
                    session.corrections[:0] = corrections
                    stale_retries += 1
                    if stale_retries <= 3:
                        continue
                    await self._emit(
                        "error",
                        {"message": "Repeated stale_observation from gateway.", "code": "stale_observation"},
                    )
                    return "error"
                stale_retries = 0
                if turn_outcome in {"done", "stopped", "error"}:
                    return turn_outcome
        finally:
            pump_allowed.clear()
            if pump_task is not None and not pump_task.done():
                pump_task.cancel()
                try:
                    await pump_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def _consume_gateway_turn(
        self,
        session: SessionInfo,
        gateway: GatewayClient,
        turn_id: str,
        executed_action_ids: set[str],
        *,
        pump_allowed: asyncio.Event | None = None,
        idle_timeout_s: float = 90.0,
    ) -> str:
        self._init_mouse_baseline()
        outcome = "continue"
        first_step = session.step
        pending_stop_turn = False
        last_event_at = time.monotonic()
        reconnect_attempts = 0

        while True:
            if self._cancel.is_set():
                await self._stop_gateway_turn()
                return "stopped"
            if session.corrections:
                return "guidance"

            watch_mouse = not pending_stop_turn and self._watch_mouse()
            if watch_mouse:
                pos = self._detect_mouse_takeover()
                if pos is not None:
                    if pump_allowed is not None:
                        pump_allowed.clear()
                    await gateway.cancel_turn(turn_id, reason="mouse_takeover")
                    await self._wait_for_mouse_idle(session, pos)
                    return "replan"

            # Stop and guidance cancel just the pending read, never the
            # WebSocket reader or an action that's already being dispatched.
            read = asyncio.create_task(gateway.next_event(), name="openskydive-gateway-event")
            self._stream_task = read
            try:
                ev = await asyncio.wait_for(read, timeout=0.05 if watch_mouse else idle_timeout_s)
            except asyncio.CancelledError:
                if self._interrupted(session, None):
                    continue
                raise
            except asyncio.TimeoutError:
                if not watch_mouse or time.monotonic() - last_event_at >= idle_timeout_s:
                    await gateway.cancel_turn(turn_id, reason="timeout")
                    await self._emit(
                        "error",
                        {"message": f"Gateway turn '{turn_id}' timed out after {int(idle_timeout_s)}s.", "code": "timeout"},
                    )
                    return "error"
                continue
            finally:
                self._stream_task = None

            if ev is None:
                # Attempt bounded reconnect & event_seq resume before failing the session.
                if not self._cancel.is_set() and reconnect_attempts < 2:
                    reconnect_attempts += 1
                    try:
                        resumed = await gateway.reconnect_and_resume()
                        if resumed.get("type") == "welcome.resume":
                            last_event_at = time.monotonic()
                            continue
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("gateway reconnect attempt %d failed: %s", reconnect_attempts, exc)
                raise GatewayConnectionError("Gateway connection closed mid-turn")

            last_event_at = time.monotonic()
            etype = ev.get("type")
            if etype == "transport.closed":
                continue
            if etype == "route.changed":
                gateway.route = ev.get("route") or gateway.route
                if isinstance(ev.get("capabilities"), dict):
                    gateway.session_capabilities = dict(ev["capabilities"])
                await self._emit("gateway_session", {"route": gateway.route, "capabilities": gateway.session_capabilities})
                continue

            ev_turn = ev.get("turn_id")
            if ev_turn and ev_turn != turn_id:
                # A correction can retire actions before the previous turn's
                # trailing usage reaches us. Charge it only to its own session.
                if etype != "usage" or ev.get("session_id") != gateway.session_id:
                    continue
            if etype != "usage" and self._interrupted(session, None):
                continue

            if etype == "turn.started":
                if pump_allowed is not None:
                    pump_allowed.set()
                continue

            if etype == "thought":
                text = str(ev.get("text") or "")
                if text:
                    await self._emit("thought", {"step": session.step + 1, "text": text})
                continue

            if etype == "message":
                text = str(ev.get("text") or "")
                if text:
                    await self._emit("message", {"step": session.step + 1, "text": text})
                continue

            if etype == "usage":
                usage = Usage(
                    input_tokens=int(ev.get("input_tokens") or 0),
                    output_tokens=int(ev.get("output_tokens") or 0),
                    total_tokens=int(ev.get("total_tokens") or 0),
                )
                await self._apply_usage(session, usage)
                if await self._budget_reached(session):
                    await gateway.cancel_turn(turn_id, reason="budget")
                    return "stopped"
                continue

            if etype == "interrupted":
                await self._emit("interrupted", {"turn_id": turn_id, "reason": ev.get("reason", "interrupted")})
                return "replan"

            if etype == "turn.cancelled":
                return "stopped" if self._cancel.is_set() else "replan"

            if etype == "turn.failed":
                err = ev.get("error") or {}
                if err.get("code") == "stale_observation":
                    return "stale_observation"
                await self._emit(
                    "error",
                    {
                        "message": str(err.get("message") or "Gateway turn failed"),
                        "code": err.get("code", "internal"),
                    },
                )
                return "error"

            if etype == "error":
                err = ev.get("error") or {}
                if err.get("code") == "stale_observation":
                    return "stale_observation"
                await self._emit(
                    "error",
                    {
                        "message": str(err.get("message") or "Gateway protocol error"),
                        "code": err.get("code", "internal"),
                    },
                )
                return "error"

            if etype == "turn.completed":
                return outcome

            if etype == "action":
                if pending_stop_turn:
                    continue
                action_id = str(ev.get("action_id") or "")
                if action_id and action_id in executed_action_ids:
                    # Idempotency on reconnect/replay (openskydive.actions.v2 §2.3).
                    continue
                if self.settings.vision_only and session.step > first_step:
                    # A second proposal must use an observation after the input.
                    await gateway.cancel_turn(turn_id, reason="fresh_observation")
                    return "continue"
                norm_action = ev.get("action")
                pixel_action = action_norm1000_to_pixel(norm_action, *self.runtime.size)
                plan = ParsedPlan(
                    action=pixel_action,
                    thought=str(ev.get("thought") or ""),
                    message=str(ev.get("message") or ""),
                )
                res_outcome = await self._handle_plan(
                    session,
                    None,
                    plan,
                    norm_action=norm_action,
                    gateway_action_id=action_id,
                    gateway_turn_id=turn_id,
                    emit_thought_message=False,
                )
                if action_id:
                    executed_action_ids.add(action_id)
                if res_outcome == "takeover":
                    if pump_allowed is not None:
                        pump_allowed.clear()
                    await gateway.cancel_turn(turn_id, reason="mouse_takeover")
                    pos_now = self._safe_cursor_pos() or self._cursor_baseline or (0, 0)
                    await self._wait_for_mouse_idle(session, pos_now)
                    return "replan"
                if self._interrupted(session, None):
                    continue
                if res_outcome in {"done", "stopped"}:
                    outcome = res_outcome
                    pending_stop_turn = True
                    if res_outcome == "stopped":
                        await gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
                        return "stopped"
                elif res_outcome in {"safety_denied", "replan"}:
                    outcome = "replan"
                    pending_stop_turn = True
                    cancel_reason = "safety_denied" if res_outcome == "safety_denied" else "ask_replan"
                    await gateway.cancel_turn(turn_id, reason=cancel_reason)
                    return "replan"

    async def _loop(self, session: SessionInfo) -> str:
        assert self._provider is not None
        provider = self._provider
        frame_seq_local = 0
        seen_l0_corrections = 0
        while True:
            if self._cancel.is_set():
                return "stopped"
            if len(session.corrections) > seen_l0_corrections:
                seen_l0_corrections = len(session.corrections)
                l0_mid = await self._try_l0_corrections(session)
                if l0_mid in {"done", "stopped", "error"}:
                    return l0_mid
                seen_l0_corrections = len(session.corrections)
            if session.step >= self.settings.max_steps:
                await self._emit(
                    "error",
                    {
                        "message": f"Reached the maximum of {self.settings.max_steps} steps.",
                        "hint": "Raise 'Max steps' in Settings if this task legitimately needs more actions.",
                    },
                )
                return "error"
            step_before_turn = session.step
            if self.runtime.mode == "real" and self.settings.focus_guard:
                self._observed_window = self.runtime.foreground_window_id()
            frame = await self._capture_observation()
            frame_seq_local += 1
            self._prev_frame_rel = self._last_frame_rel
            self._last_frame_seq = frame_seq_local
            if self._recorder is not None:
                jpeg = await asyncio.to_thread(encode_jpeg, frame, 72)
                self._last_frame_rel = await asyncio.to_thread(self._recorder.save_frame, frame_seq_local, jpeg)
            prev_screen = self._prev_frame if self.settings.temporal_context else None
            self._prev_frame = frame
            self._pre_action_frame = frame
            meta = self._planner_metadata()
            # Attach the latest L1 streaming analysis (diff/keyframe/UI-ready + watcher decision).
            if not self.settings.vision_only and callable(self.stream_provider):
                try:
                    analysis = self.stream_provider()
                    if analysis is not None:
                        meta["stream"] = analysis.to_dict()
                except Exception:  # noqa: BLE001
                    pass
            speed_name = self._speed_name()
            ctx = PlanContext(
                task=session.task,
                step=session.step + 1,
                screen=frame,
                screen_size=self.runtime.size,
                history=self._planner_history(session.history),
                corrections=list(session.corrections),
                instructions=self.settings.custom_instructions,
                memories=self.store.list_memories_text() if self.settings.memory_enabled else [],
                metadata=meta,
                action_speed=speed_name,
                prev_screen=prev_screen,
            )
            await self._emit(
                "observation",
                {
                    "step": session.step + 1,
                    "screen": list(self.runtime.size),
                    "mode": self.runtime.mode,
                    "active_app": meta.get("active_app"),
                },
            )
            policy = getattr(provider, "policy", None)
            tier_info = None
            if policy is not None and hasattr(provider, "choose_tier"):
                try:
                    tier_info = policy.route(
                        ctx,
                        l2_available=bool(getattr(provider, "l2", None)),
                        failures=int(getattr(provider, "failures", 0)),
                    )
                    self.last_tier = tier_info
                    await self._emit("tier", tier_info)
                except Exception:  # noqa: BLE001
                    tier_info = None
            if self._interrupted(session, ctx):
                continue
            try:
                outcome = await self._consume_model_turn(session, ctx, provider)
            except ActionError as exc:
                # A single malformed object shouldn't kill the run if the stream is otherwise valid.
                await self._emit("error", {"message": f"Could not parse the model action: {exc}", "hint": "Retry or use a stronger vision model."})
                return "error"
            if outcome == "replan":
                # Early exit can skip the stream's end marker. Account for any
                # usage the provider already reported before starting a new turn.
                await self._apply_usage(session, provider.last_usage)
                provider.last_usage = Usage()
                if await self._budget_reached(session):
                    return "stopped"
            actual = getattr(provider, "last_decision", None)
            if tier_info is not None and isinstance(actual, dict):
                if actual.get("fallback") or actual.get("used_tier") != tier_info.get("tier"):
                    self.last_tier = actual
                    await self._emit("tier_result", actual)
            observe_replan = outcome == "replan" and (
                self.settings.vision_only or getattr(provider, "verify_actions", False)
            )
            if (outcome == "continue" or observe_replan) and session.step > step_before_turn:
                await self._settle_observation(session)
            if outcome in {"done", "stopped", "error"}:
                return outcome
            # "continue"/"replan": run another model turn.

    async def _capture_observation(self) -> Any:
        """Use the stable frame captured after the previous action when available."""
        frame = self._pending_frame
        if frame is not None:
            self._pending_frame = None
            return frame
        return await self.runtime.capture()

    async def _settle_observation(self, session: SessionInfo) -> None:
        """L1 UI-ready settle gate for the real desktop.

        After an action, capture until the screen is stable (2 frames) or the timeout
        expires, reuse the last frame as the next observation, and record whether the
        screen actually changed relative to the pre-action observation.
        """
        if not self.settings.ui_settle or self.runtime.mode != "real":
            return
        history = getattr(session, "history", None) or []
        if history:
            last_action = history[-1].get("action")
            if isinstance(last_action, dict) and last_action.get("type") in {"move", "annotate", "noop"}:
                return
        started = time.perf_counter()
        deadline = time.monotonic() + max(0.05, self.settings.ui_settle_timeout_ms / 1000.0)
        interval = max(0.005, self.settings.ui_settle_interval_ms / 1000.0)
        w, h = self.runtime.size
        detector = ScreenDiffDetector(w, h, stable_frames_required=1)
        last_frame = None
        last_analysis = None
        timed_out = False
        while True:
            if self._cancel.is_set():
                break
            try:
                frame = await self.runtime.capture()
            except Exception:  # noqa: BLE001
                break
            analysis = detector.analyze(frame)
            last_frame = frame
            last_analysis = analysis
            if analysis.ui_ready:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
        if last_frame is None:
            return
        self._pending_frame = last_frame
        self._last_settle_analysis = last_analysis
        changed: bool | None = None
        if self._pre_action_frame is not None:
            try:
                diff = ScreenDiffDetector(w, h)
                diff.analyze(self._pre_action_frame)
                changed_analysis = diff.analyze(last_frame)
                changed = bool(changed_analysis.changed)
            except Exception:  # noqa: BLE001
                changed = None
        self._last_screen_changed = changed
        self._pre_action_frame = None
        await self._emit(
            "ui_settle",
            {
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
                "timed_out": timed_out,
                "ui_state": last_analysis.ui_state if last_analysis is not None else "unknown",
                "stable_frames": last_analysis.stable_frames if last_analysis is not None else 0,
                "changed_fraction": round(last_analysis.changed_fraction, 5) if last_analysis is not None else 0.0,
                "screen_changed": changed,
            },
        )

    def _speed_name(self) -> str:
        for name, px in ACTION_SPEED_PRESETS.items():
            if abs(self.settings.cursor_speed - px) <= 150:
                return name
        return "balanced"

    # -------------------------------------------------------------- model turn
    async def _consume_model_turn(self, session: SessionInfo, ctx: PlanContext, provider: Provider) -> str:
        self._init_mouse_baseline()
        if not self.settings.stream_actions or not getattr(provider, "streaming", True):
            chunks: list[str] = []

            async def collect() -> None:
                async with open_provider_stream(provider, ctx) as stream:
                    async for chunk in stream:
                        if self._cancel.is_set():
                            return
                        chunks.append(chunk)

            collector = asyncio.create_task(collect(), name="openskydive-stream")
            self._stream_task = collector
            try:
                await collector
            except asyncio.CancelledError:
                if self._interrupted(session, ctx):
                    return "replan"
                raise
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"Model stream failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if self._stream_task is collector:
                    self._stream_task = None
            if self._interrupted(session, ctx):
                return "replan"
            raw = "".join(chunks)
            objects, _ = scan_json_objects(raw, 0)
            await self._apply_usage(session, provider.last_usage)
            provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
            if not objects:
                raise ProviderError(
                    f"The model did not return a JSON action (got {raw[:160]!r}).",
                    hint="Ask the model to answer with JSON only, or try a stronger model.",
                )
            for obj_text in objects:
                for p in self._parse_objects(obj_text, ctx):
                    outcome = await self._handle_plan(session, ctx, p)
                    if outcome == "takeover":
                        await self._wait_for_mouse_idle(session, self._safe_cursor_pos() or (0, 0))
                        return "replan"
                    if outcome in {"done", "stopped", "replan", "safety_denied"}:
                        return "replan" if outcome == "safety_denied" else outcome
            return "continue"

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def produce() -> None:
            try:
                async with open_provider_stream(provider, ctx) as stream:
                    async for chunk in stream:
                        if self._cancel.is_set():
                            break
                        await queue.put(("chunk", chunk))
                await queue.put(("end", None))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", exc))

        def wake_on_cancel(task: asyncio.Task) -> None:
            # Also runs when cancelled before produce() starts.
            if task.cancelled():
                queue.put_nowait(("cancelled", None))

        producer = asyncio.create_task(produce(), name="openskydive-stream")
        producer.add_done_callback(wake_on_cancel)
        self._stream_task = producer
        scanner = JsonObjectStream()
        preview = ""
        parse_errors: list[str] = []
        had_valid = False
        try:
            while True:
                if self._interrupted(session, ctx):
                    return "replan"
                # A later action can stall just as long as the first one.
                if self._watch_mouse():
                    pos = self._detect_mouse_takeover()
                    if pos is not None:
                        # A response to the pre-takeover screenshot is stale,
                        # even if tokens arrive while the user is moving.
                        self._cancel_stream()
                        await self._wait_for_mouse_idle(session, pos)
                        return "replan"
                    try:
                        kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                else:
                    kind, payload = await queue.get()
                if self._interrupted(session, ctx):
                    return "replan"
                if kind == "cancelled":
                    return "stopped"
                if kind == "error":
                    if isinstance(payload, ProviderError):
                        raise payload
                    raise ProviderError(f"Model stream failed: {type(payload).__name__}: {payload}")
                if kind == "end":
                    await self._apply_usage(session, provider.last_usage)
                    provider.last_usage = Usage()
                    if await self._budget_reached(session):
                        return "stopped"
                    if not had_valid:
                        if parse_errors:
                            raise ProviderError(
                                f"Model returned invalid JSON action(s): {'; '.join(parse_errors[-2:])}",
                                hint="Retry or use a stronger vision model.",
                            )
                        raise ProviderError(
                            f"The model did not return a JSON action (got {preview!r}).",
                            hint="Retry or use a stronger vision model.",
                        )
                    return "continue"
                # kind == "chunk"
                chunk = str(payload)
                if len(preview) < 160:
                    preview += chunk[: 160 - len(preview)]
                for obj_text in scanner.feed(chunk):
                    for p in self._parse_objects(obj_text, ctx, parse_errors):
                        had_valid = True
                        outcome = await self._handle_plan(session, ctx, p)
                        if outcome == "takeover":
                            self._cancel_stream()
                            pos_now = self._safe_cursor_pos() or self._cursor_baseline or (0, 0)
                            await self._wait_for_mouse_idle(session, pos_now)
                            return "replan"
                        if outcome in {"done", "stopped", "replan", "safety_denied"}:
                            return "replan" if outcome == "safety_denied" else outcome
        finally:
            if self._stream_task is producer:
                self._cancel_stream()
            try:
                await producer
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    def _parse_objects(self, obj_text: str, ctx: PlanContext, errors: list[str] | None = None) -> list[ParsedPlan]:
        try:
            try:
                model_size = model_screen_size(ctx.screen.size)
            except Exception:  # noqa: BLE001
                model_size = model_screen_size(ctx.screen_size)
            native_size = (int(ctx.screen_size[0]), int(ctx.screen_size[1]))
            plans = parse_plans(obj_text, *model_size)
            if model_size != native_size:
                plans = [
                    ParsedPlan(
                        action=rescale_action_to_screen(plan.action, model_size, native_size),
                        thought=plan.thought,
                        message=plan.message,
                    )
                    for plan in plans
                ]
            return plans
        except ActionError as exc:
            if errors is not None:
                errors.append(str(exc))
                return []
            raise

    async def _apply_usage(self, session: SessionInfo, usage: Usage | None) -> None:
        if usage is None or (
            usage.input_tokens == 0 and usage.output_tokens == 0 and usage.total_tokens == 0
        ):
            return
        session.input_tokens += usage.input_tokens
        session.output_tokens += usage.output_tokens
        total = session.input_tokens + session.output_tokens
        percent = round(100.0 * total / self.settings.budget_tokens, 1) if self.settings.budget_tokens else 0
        await self._emit(
            "usage",
            {
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "total_tokens": total,
                "budget_tokens": self.settings.budget_tokens,
                "percent": percent,
            },
        )

    async def _budget_reached(self, session: SessionInfo) -> bool:
        if not self.settings.budget_tokens:
            return False
        total = session.input_tokens + session.output_tokens
        if total < self.settings.budget_tokens:
            return False
        self.stop_reason = "budget"
        await self._emit(
            "usage_limit",
            {
                "message": "Local token budget reached — task stopped.",
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "budget_tokens": self.settings.budget_tokens,
            },
        )
        return True

    # ------------------------------------------------------------- action loop
    async def _emit_auto_overlay(
        self,
        step_no: int,
        action: Action,
        norm_action: dict[str, Any],
    ) -> None:
        if not self.settings.auto_overlay:
            return
        if action.type not in {"click", "double_click", "right_click", "drag", "scroll"}:
            return
        if action.x is None or action.y is None:
            return
        ttl = min(1800, max(600, int(self.settings.annotate_ttl_ms // 2)))
        shape = "arrow" if action.type == "drag" else "circle"
        payload: dict[str, Any] = {
            "step": step_no,
            "action_type": action.type,
            "shape": shape,
            "x": action.x,
            "y": action.y,
            "to_x": action.to_x,
            "to_y": action.to_y,
            "norm": {
                k: norm_action[k]
                for k in ("x", "y", "to_x", "to_y", "path", "amount")
                if k in norm_action
            },
            "label": action.label or action.describe(),
            "ttl_ms": ttl,
            "expires_at": time.time() + ttl / 1000.0,
        }
        await self._emit("auto_overlay", payload)

    async def _report_gateway_result(
        self,
        *,
        gateway_turn_id: str | None,
        gateway_action_id: str | None,
        ok: bool,
        detail: str,
        latency_ms: float = 0.0,
        denied: bool = False,
        blocked: bool = False,
    ) -> None:
        if self._gateway is None or not gateway_turn_id or not gateway_action_id:
            return
        try:
            await self._gateway.send_action_result(
                turn_id=gateway_turn_id,
                action_id=gateway_action_id,
                ok=ok,
                detail="" if self.settings.vision_only else detail,
                latency_ms=latency_ms,
                denied=denied,
                blocked=blocked,
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to report action.result to gateway", exc_info=True)

    @staticmethod
    def _action_guard_key(action: Action) -> tuple[Any, ...]:
        t = action.type
        if t == "type":
            return (t, action.text or "")
        if t == "key":
            return (t, (action.keys or "").replace(" ", "").lower())
        if t in {"click", "double_click", "right_click", "move"}:
            return (t, action.x, action.y)
        if t == "drag":
            return (t, action.x, action.y, action.to_x, action.to_y)
        if t == "scroll":
            return (t, action.x, action.y, action.amount)
        return (t, action.describe())

    def _blocked_repeat_after_unchanged(self, session: SessionInfo, action: Action) -> bool:
        if not self.settings.loop_guard or self.runtime.mode != "real":
            return False
        if self._last_screen_changed is not False:
            return False
        if action.type not in {"click", "double_click", "right_click", "drag", "type", "key", "move", "scroll"}:
            return False
        previous: dict[str, Any] | None = None
        for item in reversed(session.history):
            if item.get("kind") == "denied" or item.get("ok") is False:
                continue
            if isinstance(item.get("action"), dict):
                previous = item
                break
        if previous is None:
            return False
        try:
            prev_action = Action(**{k: v for k, v in previous["action"].items() if k in Action.__dataclass_fields__})
        except Exception:  # noqa: BLE001
            return False
        cur_key = self._action_guard_key(action)
        prev_key = self._action_guard_key(prev_action)
        if cur_key[0] != prev_key[0]:
            return False
        if cur_key[0] in {"click", "double_click", "right_click", "move"}:
            try:
                return abs(int(cur_key[1]) - int(prev_key[1])) <= 3 and abs(int(cur_key[2]) - int(prev_key[2])) <= 3
            except (TypeError, ValueError):
                return False
        return cur_key == prev_key

    async def _handle_plan(
        self,
        session: SessionInfo,
        ctx: PlanContext | None,
        plan: ParsedPlan,
        *,
        norm_action: dict[str, Any] | None = None,
        gateway_action_id: str | None = None,
        gateway_turn_id: str | None = None,
        emit_thought_message: bool = True,
    ) -> str:
        # A single model response or gateway turn can contain multiple plans.
        if self._interrupted(session, ctx) or session.step >= self.settings.max_steps:
            return "replan"
        # The cursor can change during a queue read or between two steps in
        # the same chunk. Drop the old plan, including pending keyboard input.
        model_plan = ctx is not None or gateway_turn_id is not None
        if model_plan and self._detect_mouse_takeover() is not None:
            return "takeover"
        action = plan.action
        if ctx is not None and session.step >= ctx.step:
            if self.settings.vision_only:
                return "replan"
            if getattr(self._provider, "verify_actions", False):
                # The screenshot predates this batch. A completion claim or
                # another action after a window change needs a fresh observation.
                previous = session.history[-1].get("action", {}) if session.history else {}
                if (
                    action.type == "done"
                    or previous.get("type") in {"open_app", "wait"}
                    or previous.get("keys") in {"enter", "return", "alt+tab", "cmd+tab", "win", "cmd+space"}
                ):
                    return "replan"
        canonical_action = norm_action
        if canonical_action is None:
            try:
                canonical_action = action_pixel_to_norm1000(action, *self.runtime.size)
            except Exception:  # noqa: BLE001
                canonical_action = action.to_dict()

        session.step += 1
        step_no = session.step
        if emit_thought_message:
            if plan.thought:
                await self._emit("thought", {"step": step_no, "text": plan.thought})
            if plan.message:
                await self._emit("message", {"step": step_no, "text": plan.message})
        if self._interrupted(session, ctx):
            return "replan"

        if self._blocked_repeat_after_unchanged(session, action):
            detail = "Blocked repeated identical action: the previous action left the screen unchanged (loop guard)."
            session.history.append(
                {
                    "step": step_no,
                    "kind": "denied",
                    "action": action.to_dict(),
                    "describe": action.describe(),
                    "ok": False,
                    "detail": detail,
                }
            )
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=False,
                detail=detail,
                denied=True,
            )
            await self._emit("loop_guard", {"step": step_no, "action": action.to_dict(), "reason": detail})
            await self._emit(
                "action",
                {
                    "step": step_no,
                    "action": action.to_dict(),
                    "norm_action": canonical_action,
                    "describe": action.describe(),
                    "ok": False,
                    "blocked": True,
                    "loop_guard": True,
                    "detail": detail,
                    "thought": plan.thought,
                    "message": plan.message,
                },
            )
            return "replan"

        if action.type == "done":
            summary = action.text or plan.message or "Task complete."
            # A streaming provider can report usage just after the final action.
            # Wait for its producer without dispatching any more queued commands.
            producer = self._stream_task
            if ctx is not None and producer is not None and not producer.done():
                await asyncio.wait({producer}, timeout=USAGE_DRAIN_TIMEOUT_S)
                if self._interrupted(session, ctx):
                    return "replan"
            if self._provider is not None and self._provider.last_usage:
                await self._apply_usage(session, self._provider.last_usage)
                self._provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
            if self._interrupted(session, ctx):
                return "replan"
            session.history.append(
                {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": summary}
            )
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail=summary,
            )
            if self._recorder is not None:
                await asyncio.to_thread(
                    self._recorder.record_step,
                    step=step_no,
                    frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                    frame_rel=self._last_frame_rel,
                    prev_frame_rel=self._prev_frame_rel,
                    action_norm1000=canonical_action,
                    thought=plan.thought,
                    message=plan.message,
                    ok=True,
                    detail=summary,
                )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": True, "detail": summary, "thought": plan.thought, "message": plan.message})
            if self._interrupted(session, ctx):
                return "replan"
            await self._emit("done", {"step": step_no, "session_id": session.id, "text": summary})
            return "done"

        if action.type == "ask":
            question = action.text or "The agent needs more information to continue."
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": "Waiting for user reply."})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail="Waiting for user reply.",
            )
            if self._interrupted(session, ctx):
                return "replan"
            self.state = "waiting_user"
            self._ask_event.clear()
            await self._emit("state", {"state": "waiting_user", "session_id": session.id})
            await self._emit("ask", {"step": step_no, "text": question})
            if not await self._wait_for_user_input(session):
                return "stopped"
            return "replan"

        if action.type == "noop":
            detail = action.text or "No-op"
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": detail})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail=detail,
            )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": True, "detail": detail, "thought": plan.thought, "message": plan.message})
            return "continue"

        # ---- Guide mode read-only code-level downgrade --------------------
        if self.settings.policy == "guide":
            downgraded = downgrade_for_guide(action, screen_size=self.runtime.size)
            if downgraded is not action:
                action = downgraded
                try:
                    canonical_action = action_pixel_to_norm1000(action, *self.runtime.size)
                except Exception:  # noqa: BLE001
                    canonical_action = action.to_dict()

        # ---- Precision grounding refinement (anchor + optional zoom grounder)
        grounder = self._get_grounder()
        if grounder.anchor_enabled or grounder.has_visual_grounder:
            try:
                rt_meta = None if self.settings.vision_only else self.runtime.metadata()
            except Exception:  # noqa: BLE001
                rt_meta = None
            if isinstance(rt_meta, dict) and grounder.anchor_enabled:
                try:
                    elements = self.runtime.ui_elements() if hasattr(self.runtime, "ui_elements") else []
                except Exception:  # noqa: BLE001
                    elements = []
                if elements and not rt_meta.get("elements"):
                    rt_meta = {**rt_meta, "elements": elements}
            ref_screen = ctx.screen if (ctx is not None and ctx.screen is not None) else self._prev_frame
            ref = await grounder.refine(
                action,
                screen=ref_screen,
                screen_size=self.runtime.size,
                runtime_metadata=rt_meta,
                first_click_task=session.task if step_no == 1 and not session.corrections and not session.history else "",
            )
            if ref.refined:
                action = ref.action
                try:
                    canonical_action = action_pixel_to_norm1000(action, *self.runtime.size)
                except Exception:  # noqa: BLE001
                    canonical_action = action.to_dict()
                await self._emit(
                    "grounding",
                    {
                        "step": step_no,
                        "source": ref.source,
                        "original": list(ref.original_xy) if ref.original_xy else None,
                        "refined": list(ref.refined_xy) if ref.refined_xy else None,
                        "crop_box": list(ref.crop_box) if ref.crop_box else None,
                    },
                )

        # ---- Safety review ------------------------------------------------
        point_ctx = None
        if action.x is not None and action.y is not None:
            try:
                point_ctx = self.runtime.describe_point(action.x, action.y)
            except Exception:  # noqa: BLE001
                point_ctx = None
        assert self._safety is not None
        # Use the latest saved policy for each new action. A pending prompt
        # still requires an explicit answer, even when the setting changes.
        if self._safety.policy.policy != self.settings.policy:
            self._safety.policy = SafetyPolicy(self.settings.policy, vision_only=self.settings.vision_only)
        active_window = None
        try:
            active_window = self.runtime.metadata().get("active_window")
        except Exception:  # noqa: BLE001
            active_window = None
        verdict, trace = await self._safety.assess(
            action,
            task=session.task,
            point_context=point_ctx,
            screen_size=self.runtime.size,
            recent_history=self._planner_history(session.history[-6:]),
            active_window=active_window,
        )
        safety_summary = {
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
        }
        await self._emit(
            "safety",
            {
                "step": step_no,
                "action": action.to_dict(),
                "norm_action": canonical_action,
                "describe": action.describe(),
                "decision": verdict.decision,
                "category": verdict.category,
                "reason": verdict.reason,
                "tiers": trace,
            },
        )
        if self._interrupted(session, ctx):
            return "replan"
        if verdict.decision == "block":
            detail = f"Blocked by the safety layer: {verdict.reason}"
            session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=False,
                detail=detail,
                blocked=True,
                denied=True,
            )
            if self._recorder is not None:
                await asyncio.to_thread(
                    self._recorder.record_step,
                    step=step_no,
                    frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                    frame_rel=self._last_frame_rel,
                    prev_frame_rel=self._prev_frame_rel,
                    action_norm1000=canonical_action,
                    thought=plan.thought,
                    message=plan.message,
                    ok=False,
                    detail=detail,
                    safety=safety_summary,
                )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": False, "blocked": True, "detail": detail, "thought": plan.thought, "message": plan.message})
            return "safety_denied"

        if verdict.decision == "confirm":
            approved = await self._ask_confirmation(session, step_no, action, verdict, plan, trace)
            if approved is None:
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail="Session stopped while awaiting confirmation.",
                    denied=True,
                )
                return "stopped"
            await self._emit(
                "confirm_result",
                {"step": step_no, "request_id": self._last_confirm_id, "approved": approved,
                 "superseded": self._interrupted(session, ctx), "action": action.to_dict(), "describe": action.describe()},
            )
            if self._interrupted(session, ctx):
                return "replan"
            if not approved:
                detail = "User denied this action."
                session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail=detail,
                    denied=True,
                )
                if self._recorder is not None:
                    await asyncio.to_thread(
                        self._recorder.record_step,
                        step=step_no,
                        frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                        frame_rel=self._last_frame_rel,
                        prev_frame_rel=self._prev_frame_rel,
                        action_norm1000=canonical_action,
                        thought=plan.thought,
                        message=plan.message,
                        ok=False,
                        detail=detail,
                        safety=safety_summary,
                    )
                await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": False, "denied": True, "detail": detail, "thought": plan.thought, "message": plan.message})
                return "safety_denied"

        # ---- Auto-derived overlay -----------------------------------------
        await self._emit_auto_overlay(step_no, action, canonical_action)
        if self._interrupted(session, ctx):
            return "replan"

        # ---- Foreground Focus Guard (Route A) -----------------------------
        # Block stray typing/editing keys into OpenSkydive's own console window (plus
        # any user-configured extra keywords in settings.focus_guard_windows), while
        # always allowing OS-level app-launch and window-switch hotkeys (Win/Meta, Alt+Tab, etc.).
        focus_blocked_detail: str | None = None
        if (
            self.settings.focus_guard
            and self.runtime.mode == "real"
            and action.type in {"type", "key"}
        ):
            is_system_nav_key = False
            if action.type == "key":
                tokens = [
                    tok.strip().lower()
                    for tok in (action.keys or "").replace(" ", "+").split("+")
                    if tok.strip()
                ]
                sys_mods = {"win", "meta", "super", "cmd", "command"}
                if tokens and (
                    tokens[0] in sys_mods
                    or all(tok in sys_mods for tok in tokens)
                    or (set(tokens) in ({"alt", "tab"}, {"alt", "shift", "tab"}, {"ctrl", "alt", "tab"}))
                ):
                    is_system_nav_key = True
            if not is_system_nav_key:
                fg_title = self._safe_foreground_window_title()
                fg_low = fg_title.lower()
                task_low = (session.task or "").lower()
                protected_names = ["openskydive"]
                extra_windows = str(getattr(self.settings, "focus_guard_windows", "") or "")
                for item in extra_windows.split(","):
                    kw = item.strip().lower()
                    if kw and kw not in protected_names:
                        protected_names.append(kw)
                for protected in protected_names:
                    if protected in fg_low and protected not in task_low:
                        focus_blocked_detail = (
                            f"Focus guard blocked {action.type} into protected window '{fg_title}'. "
                            "Click the target application window first."
                        )
                        break

        # A slow response, a preceding click or the confirmation UI may have
        # changed the input target. Keep native handles local, even in pixel-only mode.
        if (
            ctx is not None and self._observed_window is not None
            and getattr(self._provider, "verify_actions", False)
            and action.type in {"type", "key", "click", "double_click", "right_click", "drag", "scroll"}
            and self.runtime.foreground_window_id() != self._observed_window
        ):
            focus_blocked_detail = "Foreground window changed since capture. Inspect the new screen before acting."

        # ---- Execute ------------------------------------------------------
        # Grounding, confirmation and safety review can all yield control.
        if model_plan and self._detect_mouse_takeover() is not None:
            return "takeover"
        started = time.perf_counter()
        if focus_blocked_detail is not None:
            result = ActionResult(ok=False, detail=focus_blocked_detail)
        elif action.type == "wait":
            wait_ms = action.duration_ms if action.duration_ms is not None else 500
            cancelled = await self.runtime.sleep_interruptible(wait_ms, lambda: self._interrupted(session, ctx))
            result = ActionResult(ok=not cancelled, detail="Waited." if not cancelled else "Interrupted while waiting.", cancelled=cancelled)
        else:
            try:
                use_takeover_abort = (
                    self.settings.takeover_guard
                    and self.runtime.mode == "real"
                    and bool(getattr(self.runtime, "supports_takeover_abort", False))
                )
                if use_takeover_abort:
                    result = await self.runtime.execute(
                        action,
                        cursor_speed=self.settings.cursor_speed,
                        annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=True,
                    )
                else:
                    result = await self.runtime.execute(
                        action,
                        cursor_speed=self.settings.cursor_speed,
                        annotate_ttl_ms=self.settings.annotate_ttl_ms,
                    )
            except Exception as exc:  # noqa: BLE001
                result = ActionResult(False, f"{type(exc).__name__}: {exc}")
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        is_mouse_takeover = bool(result.cancelled and "takeover" in (result.detail or "").lower())
        if (
            not is_mouse_takeover
            and result.ok
            and self.settings.takeover_guard
            and self.runtime.mode == "real"
            and action.type in {"click", "double_click", "right_click", "move", "drag", "scroll"}
        ):
            self._cursor_baseline = self._safe_cursor_pos()
            self._phys_mouse_seq = self._safe_physical_mouse_seq()

        session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": result.ok, "detail": result.detail})
        await self._report_gateway_result(
            gateway_turn_id=gateway_turn_id,
            gateway_action_id=gateway_action_id,
            ok=result.ok,
            detail=result.detail,
            latency_ms=latency_ms,
        )
        if self._recorder is not None:
            await asyncio.to_thread(
                self._recorder.record_step,
                step=step_no,
                frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                frame_rel=self._last_frame_rel,
                prev_frame_rel=self._prev_frame_rel,
                action_norm1000=canonical_action,
                thought=plan.thought,
                message=plan.message,
                ok=result.ok,
                detail=result.detail,
                latency_ms=latency_ms,
                safety=safety_summary,
                interrupted=result.cancelled or self._cancel.is_set(),
            )
        await self._emit(
            "action",
            {
                "step": step_no,
                "action": action.to_dict(),
                "norm_action": canonical_action,
                "describe": action.describe(),
                "ok": result.ok,
                "detail": result.detail,
                "focus_blocked": focus_blocked_detail is not None,
                "latency_ms": latency_ms,
                "thought": plan.thought,
                "message": plan.message,
            },
        )
        if action.type == "annotate" and result.ok:
            ttl = action.ttl_ms or self.settings.annotate_ttl_ms
            annotation = action.to_dict()
            annotation["ttl_ms"] = ttl
            annotation["norm"] = {k: canonical_action[k] for k in ("x", "y", "to_x", "to_y") if k in canonical_action}
            await self._emit("annotation", {"step": step_no, "annotation": annotation, "expires_at": time.time() + ttl / 1000.0})
        if is_mouse_takeover:
            return "takeover"

        if self._cancel.is_set():
            return "stopped"
        if self._interrupted(session, ctx):
            return "replan"
        if result.cancelled:
            return "stopped"
        if ctx is not None and not result.ok:
            # No later input in this batch can assume the failed action took effect.
            return "replan"
        if self.settings.step_delay_ms > 0 and not (self.settings.ui_settle and self.runtime.mode == "real"):
            if await self.runtime.sleep_interruptible(self.settings.step_delay_ms, lambda: self._interrupted(session, ctx)):
                return "replan"
        return "continue"

    async def _ask_confirmation(
        self,
        session: SessionInfo,
        step_no: int,
        action: Action,
        verdict: Verdict,
        plan: ParsedPlan,
        trace: list[dict[str, Any]],
    ) -> bool | None:
        request_id = uuid.uuid4().hex[:8]
        self._confirm_id = request_id
        self._last_confirm_id = request_id
        self._confirm_future = asyncio.get_running_loop().create_future()
        self.state = "waiting_confirmation"
        await self._emit(
            "state",
            {"state": "waiting_confirmation", "session_id": session.id, "reason": verdict.reason},
        )
        confirm_payload = {
            "request_id": request_id,
            "step": step_no,
            "action": action.to_dict(),
            "describe": action.describe(),
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
            "thought": plan.thought,
            "message": plan.message,
            "tiers": trace,
        }
        try:
            if not self._confirm_future.done():
                self._pending_confirm_payload = confirm_payload
                await self._emit("confirm_request", confirm_payload)
            approved = await self._confirm_future
        finally:
            self._confirm_future = None
            self._confirm_id = None
            self._pending_confirm_payload = None
        if self._cancel.is_set():
            return None
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "confirmation_resolved"})
        return bool(approved)

    def _safe_cursor_pos(self) -> tuple[int, int] | None:
        try:
            return self.runtime.cursor_pos()
        except Exception:  # noqa: BLE001
            return None

    def _safe_mouse_button_down(self) -> bool:
        try:
            return bool(self.runtime.mouse_button_down())
        except Exception:  # noqa: BLE001
            return False

    def _safe_physical_mouse_seq(self) -> int:
        try:
            return int(self.runtime.physical_mouse_seq())
        except Exception:  # noqa: BLE001
            return 0

    def _safe_foreground_window_title(self) -> str:
        try:
            return str(self.runtime.foreground_window_title() or "")
        except Exception:  # noqa: BLE001
            return ""

    def _init_mouse_baseline(self) -> None:
        if self.settings.takeover_guard and self.runtime.mode == "real" and self._cursor_baseline is None:
            self._cursor_baseline = self._safe_cursor_pos()

    def _watch_mouse(self) -> bool:
        return self.settings.takeover_guard and self.runtime.mode == "real" and self._cursor_baseline is not None

    def _detect_mouse_takeover(self, *, threshold: int = 16) -> tuple[int, int] | None:
        baseline = self._cursor_baseline
        if baseline is None or not self._watch_mouse():
            return None
        pos = self._safe_cursor_pos()
        phys_seq = self._safe_physical_mouse_seq()
        if phys_seq > 0:
            if phys_seq > self._phys_mouse_seq or self._safe_mouse_button_down():
                return pos or baseline
            return None
        if self._safe_mouse_button_down():
            return pos or baseline
        if pos is not None and (abs(pos[0] - baseline[0]) > threshold or abs(pos[1] - baseline[1]) > threshold):
            return pos
        return None

    async def _wait_for_mouse_idle(self, session: SessionInfo, pos: tuple[int, int]) -> None:
        """One-shot ownership yield: hand control to USER and NEVER auto-reclaim.

        Resumes only when the user explicitly clicks Resume (``engine.resume()``)
        or submits new guidance (``session.corrections``), or stops on cancel.
        """
        self._ownership = "user"
        guidance_at_pause = len(session.corrections)
        self._resume_event.clear()
        self.state = "paused"
        await self._emit(
            "state",
            {
                "state": "paused",
                "reason": "mouse_takeover",
                "ownership": "user",
                "session_id": session.id,
            },
        )
        settled_since = time.monotonic()
        last_phys = self._safe_physical_mouse_seq()
        while not self._cancel.is_set():
            await asyncio.sleep(0.05)
            current = self._safe_cursor_pos()
            button_down = self._safe_mouse_button_down()
            phys_now = self._safe_physical_mouse_seq()
            moved = (
                (phys_now > last_phys)
                or button_down
                or (current is not None and (abs(current[0] - pos[0]) > 3 or abs(current[1] - pos[1]) > 3))
            )
            if moved:
                if current is not None:
                    pos = current
                last_phys = phys_now
                settled_since = time.monotonic()

            if self._resume_event.is_set() and not button_down and not self._cancel.is_set():
                self._resume_event.clear()
                self._cursor_baseline = current or pos
                self._phys_mouse_seq = self._safe_physical_mouse_seq()
                self._ownership = "agent"
                self.state = "running"
                await self._emit(
                    "state",
                    {
                        "state": "running",
                        "reason": "user_resumed",
                        "ownership": "agent",
                        "session_id": session.id,
                    },
                )
                return

            # When the user sends explicit new guidance while paused, wait briefly
            # for their hand to settle so we don't yank the mouse on Enter, then resume.
            if len(session.corrections) > guidance_at_pause and time.monotonic() - settled_since >= 0.35 and not self._cancel.is_set():
                self._cursor_baseline = current or pos
                self._phys_mouse_seq = self._safe_physical_mouse_seq()
                self._ownership = "agent"
                self.state = "running"
                await self._emit(
                    "state",
                    {
                        "state": "running",
                        "reason": "user_idle",
                        "ownership": "agent",
                        "session_id": session.id,
                    },
                )
                return

    async def _wait_for_user_input(self, session: SessionInfo) -> bool:
        await self._ask_event.wait()
        if self._cancel.is_set():
            return False
        self._ask_event.clear()
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "user_replied"})
        return True
