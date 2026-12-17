"""Streaming Video-to-Action front-end: frame diffing, keyframes and UI readiness.

Reference architecture (see docs/ARCHITECTURE.md):

    Desktop Capture 30-60 FPS
        -> screen diff / local-change + keyframe detection       [this module]
            -> fast UI check (0.5-1B slot; heuristic + hook)     [this module]
            -> streaming vision-action policy (4-11B)            [providers/agent]
        -> action validation & scheduling -> Mouse / Keyboard    [monitor.py + agent.py]

The detector is deliberately model-free and cheap: it downsamples each frame to
a small grayscale signature, compares per-pixel deltas on a tile grid, extracts
connected change regions, decides which frames are keyframes, and reports
whether the UI looks settled ("ready") or still changing. A small vision model
(0.5-1B) can be plugged in via ``FastUICheckHook`` when available; the heuristic
remains the always-on fallback. Frames are kept in memory only (never written
to disk), matching OpenSkydive's privacy stance.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from PIL import Image

SIG_W, SIG_H = 64, 40


@dataclass
class FrameAnalysis:
    changed: bool
    keyframe: bool
    changed_fraction: float
    regions: list[dict[str, int]] = field(default_factory=list)
    mean_delta: float = 0.0
    stable_frames: int = 0
    ui_ready: bool = False
    ui_state: str = "unknown"  # "initial" | "changing" | "settling" | "ready" | "unchanged"
    reason: str = ""
    seq: int = 0
    ts: float = 0.0
    decision: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "seq": self.seq,
            "ts": round(self.ts, 3),
            "changed": self.changed,
            "keyframe": self.keyframe,
            "changed_fraction": round(self.changed_fraction, 5),
            "regions": self.regions,
            "mean_delta": round(self.mean_delta, 2),
            "stable_frames": self.stable_frames,
            "ui_ready": self.ui_ready,
            "ui_state": self.ui_state,
            "reason": self.reason,
        }
        if self.decision is not None:
            out["decision"] = self.decision
        return out


class ScreenDiffDetector:
    """Tile-based perceptual diff over a small grayscale signature."""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        grid_x: int = 16,
        grid_y: int = 10,
        pixel_threshold: int = 14,
        tile_threshold: float = 10.0,
        change_threshold: float = 0.0025,
        keyframe_fraction: float = 0.06,
        keyframe_interval_s: float = 2.0,
        stable_frames_required: int = 2,
        max_regions: int = 8,
    ) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.grid_x = max(1, int(grid_x))
        self.grid_y = max(1, int(grid_y))
        self.pixel_threshold = int(pixel_threshold)
        self.tile_threshold = float(tile_threshold)
        self.change_threshold = float(change_threshold)
        self.keyframe_fraction = float(keyframe_fraction)
        self.keyframe_interval_s = float(keyframe_interval_s)
        self.stable_frames_required = max(1, int(stable_frames_required))
        self.max_regions = max(1, int(max_regions))
        self._prev: list[int] | None = None
        self._stable = 0
        self._last_keyframe = 0.0
        self._seq = 0

    def reset(self) -> None:
        self._prev = None
        self._stable = 0
        self._last_keyframe = 0.0
        self._seq = 0

    @staticmethod
    def _signature(image: Image.Image) -> list[int]:
        gray = image.convert("L").resize((SIG_W, SIG_H), Image.Resampling.BILINEAR)
        return list(gray.tobytes())

    def _regions(self, tile_changed: list[list[bool]]) -> list[dict[str, int]]:
        """Connected components of changed tiles → bounding boxes in screen pixels."""
        gx, gy = self.grid_x, self.grid_y
        seen = [[False] * gx for _ in range(gy)]
        raw_regions: list[tuple[int, int, int, int, int]] = []
        for ty in range(gy):
            for tx in range(gx):
                if not tile_changed[ty][tx] or seen[ty][tx]:
                    continue
                stack = [(tx, ty)]
                seen[ty][tx] = True
                min_x = max_x = tx
                min_y = max_y = ty
                count = 0
                while stack:
                    cx, cy = stack.pop()
                    count += 1
                    min_x, max_x = min(min_x, cx), max(max_x, cx)
                    min_y, max_y = min(min_y, cy), max(max_y, cy)
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < gx and 0 <= ny < gy and tile_changed[ny][nx] and not seen[ny][nx]:
                            seen[ny][nx] = True
                            stack.append((nx, ny))
                raw_regions.append((min_x, min_y, max_x, max_y, count))
        raw_regions.sort(key=lambda r: -r[4])
        out: list[dict[str, int]] = []
        tw = self.width / float(gx)
        th = self.height / float(gy)
        for min_x, min_y, max_x, max_y, count in raw_regions[: self.max_regions]:
            x = max(0, int(round(min_x * tw)))
            y = max(0, int(round(min_y * th)))
            x2 = min(self.width, int(round((max_x + 1) * tw)))
            y2 = min(self.height, int(round((max_y + 1) * th)))
            out.append({"x": x, "y": y, "w": max(1, x2 - x), "h": max(1, y2 - y), "tiles": count})
        return out

    def analyze(self, image: Image.Image, *, now: float | None = None) -> FrameAnalysis:
        now = time.monotonic() if now is None else float(now)
        self._seq += 1
        sig = self._signature(image)
        first = self._prev is None
        tile_changed = [[False] * self.grid_x for _ in range(self.grid_y)]
        changed_pixels = 0
        delta_sum = 0
        if first:
            changed_fraction = 0.0
            mean_delta = 0.0
        else:
            prev = self._prev
            diffs = [abs(a - b) for a, b in zip(sig, prev)]
            delta_sum = sum(diffs)
            changed_pixels = sum(1 for d in diffs if d >= self.pixel_threshold)
            changed_fraction = changed_pixels / float(SIG_W * SIG_H)
            mean_delta = delta_sum / float(SIG_W * SIG_H)
            # Aggregate onto the tile grid.
            for gy in range(self.grid_y):
                y0 = gy * SIG_H // self.grid_y
                y1 = max(y0 + 1, (gy + 1) * SIG_H // self.grid_y)
                for gx in range(self.grid_x):
                    x0 = gx * SIG_W // self.grid_x
                    x1 = max(x0 + 1, (gx + 1) * SIG_W // self.grid_x)
                    total = 0
                    count = 0
                    for y in range(y0, y1):
                        base = y * SIG_W
                        for x in range(x0, x1):
                            total += diffs[base + x]
                            count += 1
                    if count and (total / float(count)) >= self.tile_threshold:
                        tile_changed[gy][gx] = True
        regions = self._regions(tile_changed) if not first else []
        changed = (not first) and (changed_fraction >= self.change_threshold or bool(regions))
        if first:
            self._stable = 0
        elif changed:
            self._stable = 0
        else:
            self._stable += 1
        # Keyframe policy: the very first frame, large changes, or periodic heartbeat.
        interval_due = (now - self._last_keyframe) >= self.keyframe_interval_s
        keyframe = first or (changed_fraction >= self.keyframe_fraction) or interval_due
        if keyframe:
            self._last_keyframe = now
        if first:
            ui_state = "initial"
            reason = "first frame"
            ready = False
        elif changed_fraction >= self.keyframe_fraction:
            ui_state = "changing"
            reason = f"large change ({changed_fraction:.1%} pixels)"
            ready = False
        elif changed:
            ui_state = "changing"
            reason = f"local change in {len(regions)} region(s)"
            ready = False
        elif self._stable >= self.stable_frames_required:
            ui_state = "ready"
            reason = f"stable for {self._stable} frame(s)"
            ready = True
        elif changed_pixels > 0:
            ui_state = "settling"
            reason = f"small deltas (stable {self._stable}/{self.stable_frames_required})"
            ready = False
        else:
            ui_state = "settling"
            reason = f"stable {self._stable}/{self.stable_frames_required}"
            ready = False
        self._prev = sig
        return FrameAnalysis(
            changed=changed,
            keyframe=keyframe,
            changed_fraction=changed_fraction,
            regions=regions,
            mean_delta=mean_delta,
            stable_frames=self._stable,
            ui_ready=ready,
            ui_state=ui_state,
            reason=reason,
            seq=self._seq,
            ts=now,
        )


class StreamingVideoMonitor:
    """Wraps the diff detector and keeps a bounded in-memory ring of keyframes."""

    def __init__(self, width: int, height: int, *, max_keyframes: int = 3, **detector_kwargs: Any) -> None:
        self.width = int(width)
        self.height = int(height)
        self.detector = ScreenDiffDetector(width, height, **detector_kwargs)
        self.keyframes: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_keyframes)))
        self.last: FrameAnalysis | None = None
        self.seq = 0

    def update(self, image: Image.Image, *, now: float | None = None) -> FrameAnalysis:
        self.seq += 1
        analysis = self.detector.analyze(image, now=now)
        analysis.seq = self.seq
        self.last = analysis
        if analysis.keyframe:
            # Memory only; nothing is written to disk.
            self.keyframes.append(
                {
                    "seq": self.seq,
                    "ts": time.time(),
                    "mono": analysis.ts,
                    "image": image.copy(),
                    "analysis": analysis.to_dict(),
                }
            )
        return analysis

    def latest_keyframe(self) -> dict[str, Any] | None:
        return self.keyframes[-1] if self.keyframes else None

    def recent_keyframe_images(self, count: int = 2) -> list[Image.Image]:
        return [kf["image"] for kf in list(self.keyframes)[-count:]]

    def snapshot(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "last": self.last.to_dict() if self.last else None,
            "keyframes_buffered": len(self.keyframes),
            "ring_capacity": self.keyframes.maxlen,
        }

    def reset(self) -> None:
        self.detector.reset()
        self.keyframes.clear()
        self.last = None
        self.seq = 0


# Optional hook for a tiny fast vision model (0.5-1B slot in the architecture).
# Signature: (previous_keyframe | None, current_image, FrameAnalysis) -> dict
FastUICheckHook = Callable[[Image.Image | None, Image.Image, FrameAnalysis], dict[str, Any]]


def apply_fast_ui_hook(analysis: FrameAnalysis, hook: FastUICheckHook | None, prev_image: Image.Image | None, image: Image.Image) -> FrameAnalysis:
    """Optionally refine the heuristic UI verdict with a small-VLM hook.

    The hook may return keys like ``{"ui_ready": bool, "ui_state": str, "reason": str}``
    and optionally ``{"watcher": {question: probability}}`` from a NightWatch-style
    watcher model; the latter is turned into a wait/continue/cancel decision via
    :func:`watcher_decision`. Exceptions are ignored so the heuristic verdict never
    fails the stream.
    """
    if hook is None:
        return analysis
    try:
        result = hook(prev_image, image, analysis)
    except Exception:  # noqa: BLE001
        return analysis
    if not isinstance(result, dict):
        return analysis
    if "ui_ready" in result:
        analysis.ui_ready = bool(result["ui_ready"])
    if isinstance(result.get("ui_state"), str):
        analysis.ui_state = result["ui_state"]
    if isinstance(result.get("reason"), str) and result["reason"]:
        analysis.reason = result["reason"]
    if isinstance(result.get("watcher"), dict):
        analysis.decision = watcher_decision(result["watcher"], analysis=analysis)
    return analysis


# ---------------------------------------------------------------------------
# NightWatch-style watcher policy: turn question probabilities into an action
# ---------------------------------------------------------------------------
#
# NightWatch-Data / NightWatch-0.8B (nullptr04, Apache-2.0) asks a fixed question
# bank about a checkpoint and returns a probability per answer, e.g.
# ``soft["settled"] == [P(no), P(yes)]`` (the final entry is P(yes) for binary
# questions). Its harness maps those probabilities to three interventions on the
# agent: interrupt reasoning (stale screen), void a pending action (target
# gone/occluded), and wake the agent as soon as the screen is settled. We expose
# that mapping as a small deterministic policy so any watcher model (or the
# heuristic stream monitor) can drive wait/continue/cancel in OpenSkydive.

_YES_STRINGS = {"yes", "true", "1", "y"}
_NO_STRINGS = {"no", "false", "0", "n"}


@dataclass
class WatcherPolicy:
    """Thresholds for mapping watcher probabilities to an intervention."""

    settled_threshold: float = 0.5
    loading_threshold: float = 0.5
    interrupt_threshold: float = 0.5
    target_threshold: float = 0.5


def _positive_prob(value: Any) -> float | None:
    """Return P(yes) from a label, binary soft list ``[P(no), P(yes)]`` or dict."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    if isinstance(value, (list, tuple)) and value:
        if all(isinstance(v, (int, float)) for v in value):
            if len(value) == 1:
                return max(0.0, min(1.0, float(value[0])))
            # NightWatch binary soft labels are [P(no), P(yes)]; take the yes class.
            return max(0.0, min(1.0, float(value[-1])))
        return None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _YES_STRINGS:
            return 1.0
        if low in _NO_STRINGS:
            return 0.0
        return None
    if isinstance(value, dict):
        for key in ("yes", "true", "positive", "prob"):
            if key in value and isinstance(value[key], (int, float)):
                return max(0.0, min(1.0, float(value[key])))
        no = value.get("no")
        if isinstance(no, (int, float)):
            return max(0.0, min(1.0, 1.0 - float(no)))
    return None


def watcher_decision(
    probs: dict[str, Any] | None,
    *,
    analysis: FrameAnalysis | None = None,
    policy: WatcherPolicy | None = None,
) -> dict[str, Any]:
    """Map watcher answers/probabilities to wait / continue / cancel.

    ``probs`` may contain NightWatch questions such as ``settled``,
    ``still_changing``, ``loading``, ``long_operation``, ``dialog``, ``error``,
    ``unexpected``, ``target_present``, ``target_changed``, ``target_moved`` and
    ``target_occluded``. Values may be booleans, scalar probabilities, binary soft
    lists ``[P(no), P(yes)]`` or dicts with ``yes``/``no`` keys.

    Returns a dict with:
      - ``decision``: ``"wait"`` | ``"continue"`` | ``"cancel"``
      - ``intervention``: ``"wait"`` | ``"wake"`` | ``"interrupt"`` | ``"void"`` | ``"none"``
      - ``reason`` and the parsed positive probabilities in ``signals``.
    """
    pol = policy or WatcherPolicy()
    probs = probs or {}
    signals: dict[str, float] = {}
    for key, raw in probs.items():
        if key == "change_kind":
            continue
        p = _positive_prob(raw)
        if p is not None:
            signals[str(key)] = round(p, 4)

    def pick(*names: str) -> tuple[str, float] | None:
        for name in names:
            if name in signals:
                return name, signals[name]
        return None

    # 1) Pending action is stale: target vanished / moved / occluded.
    present = pick("target_present")
    stale_target = present is not None and present[1] < pol.target_threshold
    changed_target = pick("target_changed", "target_moved", "target_occluded")
    stale_target = stale_target or (changed_target is not None and changed_target[1] >= pol.target_threshold)
    if stale_target:
        why = (
            f"{present[0]}={present[1]:.2f}"
            if present is not None and present[1] < pol.target_threshold
            else f"{changed_target[0]}={changed_target[1]:.2f}"  # type: ignore[index]
        )
        return {
            "decision": "cancel",
            "intervention": "void",
            "reason": f"pending action target is stale ({why}); void it and re-plan",
            "signals": signals,
        }

    # 2) Screen is stale: dialog/error/unexpected appeared → interrupt and re-observe.
    stale_screen = [
        (name, signals[name])
        for name in ("dialog", "error", "unexpected")
        if name in signals and signals[name] >= pol.interrupt_threshold
    ]
    if stale_screen:
        why = ", ".join(f"{name}={prob:.2f}" for name, prob in stale_screen)
        return {
            "decision": "cancel",
            "intervention": "interrupt",
            "reason": f"screen changed unexpectedly ({why}); interrupt reasoning and restart from a fresh frame",
            "signals": signals,
        }

    # 3) Still loading/animating or not settled → keep waiting.
    wait_hits = [
        (name, signals[name])
        for name in ("still_changing", "loading", "long_operation")
        if name in signals and signals[name] >= pol.loading_threshold
    ]
    settled = signals.get("settled")
    if wait_hits:
        why = ", ".join(f"{name}={prob:.2f}" for name, prob in wait_hits)
        return {
            "decision": "wait",
            "intervention": "wait",
            "reason": f"screen not settled ({why})",
            "signals": signals,
        }
    if settled is not None and settled < pol.settled_threshold:
        return {
            "decision": "wait",
            "intervention": "wait",
            "reason": f"watcher says screen is not settled (settled={settled:.2f})",
            "signals": signals,
        }
    if settled is not None and settled >= pol.settled_threshold:
        return {
            "decision": "continue",
            "intervention": "wake",
            "reason": f"screen settled (settled={settled:.2f})",
            "signals": signals,
        }
    # 4) No watcher verdict: fall back to the deterministic stream heuristic.
    if analysis is not None:
        if analysis.ui_ready:
            return {
                "decision": "continue",
                "intervention": "wake",
                "reason": f"heuristic: {analysis.reason}",
                "signals": signals,
            }
        return {
            "decision": "wait",
            "intervention": "wait",
            "reason": f"heuristic: {analysis.reason or analysis.ui_state}",
            "signals": signals,
        }
    return {"decision": "continue", "intervention": "none", "reason": "no watcher signal", "signals": signals}
