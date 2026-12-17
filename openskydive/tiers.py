"""Three-tier latency-aware computer-use routing (L1 / L2 / L3).

    L1  fast reflex + streaming gate
        model-free tile-diff/keyframe monitor + optional 0.5-1B watcher
        (NightWatch-0.8B-style wait / continue / cancel), millisecond cost.
    L2  local light-thinking action policy
        omni-VLA served locally (e.g. Qwen2.5-Omni compact-DSL LoRA via an
        OpenAI-compatible local gateway); target end-to-end <= 500 ms.
    L3  external large-model computer use
        frontier provider (OpenAI-compatible, Anthropic, Gemini) for complex,
        long-horizon, low-confidence or safety-sensitive tasks.

``TierPolicy`` decides which tier answers a step; ``TieredProvider`` wraps the
L2 and L3 providers behind the normal ``Provider`` interface, enforces the L2
latency budget before the first token and permits fallback in auto and L2 modes.
The L1 decision is produced by ``openskydive.streaming.watcher_decision`` and
can be attached to ``PlanContext.metadata["stream"]``.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .providers.base import PlanContext, Provider, ProviderError, Usage, open_provider_stream

TIER_MODES = ("auto", "L1", "L2", "L3")

# Task features that justify escalating from L2 local policy to L3 external model.
_COMPLEX_HINTS = (
    "and then",
    "after that",
    "finally",
    "download",
    "install",
    "compile",
    "build ",
    "refactor",
    "debug",
    "code",
    "script",
    "spreadsheet",
    "multi-step",
    "multiple",
    "all the",
    "然后",
    "接着",
    "最后",
    "下载",
    "安装",
    "编译",
    "调试",
    "写代码",
    "代码",
    "表格",
    "多个",
    "并且",
    "批量",
)


@dataclass
class TierPolicy:
    """Routing thresholds and latency budgets."""

    mode: str = "auto"  # auto | L1 | L2 | L3
    latency_budget_ms: int = 500  # L2 first-token / end-to-end budget
    l2_max_steps: int = 12  # escalate to L3 beyond this many steps
    l3_complexity_threshold: int = 2  # task-complexity score that triggers L3 in auto
    failure_escalation: int = 2

    def normalized_mode(self) -> str:
        return self.mode if self.mode in TIER_MODES else "auto"

    def task_complexity(self, task: str) -> int:
        text = (task or "").strip().lower()
        score = 0
        if len(text) > 80:
            score += 1
        if len(text) > 160:
            score += 1
        for hint in _COMPLEX_HINTS:
            if hint in text:
                score += 1
        return score

    def choose_action_tier(
        self,
        task: str,
        *,
        step: int = 0,
        l2_available: bool = True,
        failures: int = 0,
    ) -> dict[str, Any]:
        """Choose the action-generating tier (L2 local vs L3 external)."""
        mode = self.normalized_mode()
        complexity = self.task_complexity(task)
        budget = max(1, int(self.latency_budget_ms))
        if mode == "L3" or (not l2_available and mode != "L1"):
            reason = "forced L3" if mode == "L3" else "L2 local endpoint not configured"
            return {
                "tier": "L3",
                "action_tier": "L3",
                "reason": reason,
                "complexity": complexity,
                "budget_ms": budget,
                "mode": mode,
            }
        if mode == "L1":
            return {
                "tier": "L2",
                "action_tier": "L2",
                "reason": (
                    "L1 fast mode: local action model, no external escalation"
                    if l2_available else "L1 requires a local action model"
                ),
                "complexity": complexity,
                "budget_ms": budget,
                "mode": mode,
            }
        if mode == "L2":
            if failures >= max(1, int(self.failure_escalation)):
                return {
                    "tier": "L3",
                    "action_tier": "L3",
                    "reason": f"L2 failed {failures} time(s); falling back to L3",
                    "complexity": complexity,
                    "budget_ms": budget,
                    "mode": mode,
                }
            return {
                "tier": "L2",
                "action_tier": "L2",
                "reason": "forced L2 local",
                "complexity": complexity,
                "budget_ms": budget,
                "mode": mode,
            }
        # auto: L2 for short/concrete steps, L3 for complex or long-horizon tasks.
        if complexity >= max(1, int(self.l3_complexity_threshold)):
            return {
                "tier": "L3",
                "action_tier": "L3",
                "reason": f"task complexity {complexity} >= {self.l3_complexity_threshold}; escalate to L3",
                "complexity": complexity,
                "budget_ms": budget,
                "mode": mode,
            }
        if self.l2_max_steps and step >= self.l2_max_steps:
            return {
                "tier": "L3",
                "action_tier": "L3",
                "reason": f"step {step} >= l2_max_steps {self.l2_max_steps}; escalate to L3",
                "complexity": complexity,
                "budget_ms": budget,
                "mode": mode,
            }
        if failures >= max(1, int(self.failure_escalation)):
            return {
                "tier": "L3",
                "action_tier": "L3",
                "reason": f"L2 failed {failures} time(s); escalate to L3",
                "complexity": complexity,
                "budget_ms": budget,
                "mode": mode,
            }
        return {
            "tier": "L2",
            "action_tier": "L2",
            "reason": "short simple step routed to local L2",
            "complexity": complexity,
            "budget_ms": budget,
            "mode": mode,
        }

    def route(self, ctx: PlanContext, *, l2_available: bool = True, failures: int = 0) -> dict[str, Any]:
        """Full route: L1 stream gate verdict (if present) + action tier choice."""
        decision = self.choose_action_tier(
            ctx.task,
            step=int(getattr(ctx, "step", 0) or 0),
            l2_available=l2_available,
            failures=failures,
        )
        stream = ctx.metadata.get("stream") if isinstance(ctx.metadata, dict) else None
        if isinstance(stream, dict):
            decision["l1"] = {
                "ui_ready": stream.get("ui_ready"),
                "ui_state": stream.get("ui_state"),
                "reason": stream.get("reason"),
            }
            if isinstance(stream.get("decision"), dict):
                decision["l1"]["decision"] = stream["decision"].get("decision")
                decision["l1"]["intervention"] = stream["decision"].get("intervention")
        return decision


@dataclass
class TieredProvider(Provider):
    """Route stream_raw between L2 local and L3 external providers with fallback."""

    l2: Provider | None
    l3: Provider
    policy: TierPolicy = field(default_factory=TierPolicy)
    failures: int = 0
    last_decision: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__init__()
        self.streaming = True
        self.last_usage = Usage()

    @property
    def name(self) -> str:  # type: ignore[override]
        # Preserve the underlying provider name until a tier is actually chosen.
        if self.policy.normalized_mode() in {"L2", "L1"} and self.l2 is not None:
            return self.l2.name
        if self.last_decision and self.last_decision.get("used_tier") == "L2" and self.l2 is not None:
            return self.l2.name
        return self.l3.name

    @property
    def verify_actions(self) -> bool:
        used_local = self.last_decision and self.last_decision.get("used_tier") == "L2"
        active = self.l2 if used_local and self.l2 is not None else self.l3
        return getattr(active, "verify_actions", False)

    @property
    def l2_available(self) -> bool:
        return self.l2 is not None

    def choose_tier(self, ctx: PlanContext) -> dict[str, Any]:
        decision = self.policy.route(ctx, l2_available=self.l2_available, failures=self.failures)
        self.last_decision = decision
        return decision

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        decision = self.choose_tier(ctx)
        tier = decision["tier"]
        budget_ms = int(decision.get("budget_ms") or self.policy.latency_budget_ms)
        t0 = time.perf_counter()
        if tier == "L2":
            if self.l2 is None:
                decision["fallback"] = False
                raise ProviderError(
                    "L1 requires a local action model.",
                    hint="Set the L2 URL or select a tier mode that allows an external provider.",
                )
            async with open_provider_stream(self.l2, ctx) as gen:
                async def first_content() -> str:
                    # The same deadline covers all empty deltas and whitespace.
                    async for chunk in gen:
                        if chunk.strip():
                            return chunk
                    raise StopAsyncIteration

                try:
                    first_chunk = await asyncio.wait_for(first_content(), timeout=max(0.001, budget_ms / 1000.0))
                except Exception as exc:  # noqa: BLE001
                    self.failures += 1
                    if isinstance(exc, asyncio.TimeoutError):
                        reason = f"L2 exceeded {budget_ms} ms latency budget"
                    elif isinstance(exc, StopAsyncIteration):
                        reason = "L2 returned an empty stream"
                    else:
                        reason = f"L2 error ({type(exc).__name__}: {str(exc)[:120]})"
                    decision = dict(decision)
                    if decision["mode"] == "L1":
                        decision.update(fallback=False, reason=reason)
                        self.last_decision = decision
                        raise ProviderError(f"{reason}. L1 does not allow external action fallback.") from exc
                    decision.update(
                        requested_tier="L2", tier="L3", used_tier="L3", fallback=True,
                        reason=f"{reason}; escalated to L3",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )
                else:
                    # Once output is visible, a failure must never replay the turn on L3.
                    decision.update(
                        requested_tier="L2", used_tier="L2", fallback=False,
                        first_token_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )
                    self.failures = 0
                    try:
                        yield first_chunk
                        async for chunk in gen:
                            yield chunk
                    finally:
                        self._copy_usage(self.l2)
                        decision["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    return
        else:
            decision = dict(decision)
            decision.update(requested_tier=tier, used_tier="L3", fallback=False)

        # Direct L3 and pre-content fallback share the same response lifetime.
        self.last_decision = decision
        async with open_provider_stream(self.l3, ctx) as gen:
            try:
                async for chunk in gen:
                    if "first_token_ms" not in decision:
                        decision["first_token_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    yield chunk
            finally:
                self._copy_usage(self.l3)
                decision["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    def _copy_usage(self, provider: Provider) -> None:
        u = getattr(provider, "last_usage", None)
        if u is None:
            self.last_usage = Usage()
        else:
            self.last_usage = Usage(input_tokens=u.input_tokens, output_tokens=u.output_tokens, total_tokens=u.total_tokens)

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        # Safety/reasoning monitor benefits from the strongest (L3) model.
        return await self.l3.complete_text(system, user, max_tokens=max_tokens)

    async def aclose(self) -> None:
        for provider in (self.l2, self.l3):
            if provider is not None:
                try:
                    await provider.aclose()
                except Exception:  # noqa: BLE001
                    pass


def tier_status(settings: Any) -> dict[str, Any]:
    """Public, browser-safe summary of tier configuration for /api/status."""
    return {
        "L1": {
            "enabled": True,
            "kind": "streaming diff + watcher gate (wait/continue/cancel)",
            "latency_budget_ms": 50,
        },
        "L2": {
            "available": bool(getattr(settings, "l2_base_url", "")),
            "model": getattr(settings, "l2_model", "") or "local-omni",
            "base_url": getattr(settings, "l2_base_url", ""),
            "format": getattr(settings, "l2_format", "compact"),
            "latency_budget_ms": int(getattr(settings, "tier_latency_budget_ms", 500)),
        },
        "L3": {
            "provider": getattr(settings, "provider", ""),
            "model": settings.effective_model if hasattr(settings, "effective_model") else "",
            "base_url": settings.effective_base_url if hasattr(settings, "effective_base_url") else "",
        },
        "mode": getattr(settings, "tier_mode", "auto"),
    }
