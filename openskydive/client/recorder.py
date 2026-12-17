"""Opt-in local trajectory recorder for dataset feedback (off by default).

When explicitly enabled by the user, writes each executed step as canonical
``openskydive.actions.v2`` (norm1000) records alongside the captured JPEG frame
under ``~/.openskydive/recordings/<session_id>/``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from ..config import default_home
from ..protocol import ACTIONS_SCHEMA_VERSION, COORDINATE_SPACE

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _safe_session_id(session_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(session_id or "")).strip("._")
    return cleaned or f"session_{int(time.time())}"


def recordings_root() -> Path:
    return default_home() / "recordings"


class TrajectoryRecorder:
    """Writes canonical IR trajectories when opt-in recording is enabled."""

    def __init__(
        self,
        session_id: str,
        *,
        task: str,
        mode: str,
        screen_size: tuple[int, int],
        root: Path | None = None,
    ) -> None:
        self.session_id = _safe_session_id(session_id)
        self.root = (root or recordings_root()) / self.session_id
        self.frames_dir = self.root / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "meta.json"
        self.jsonl_path = self.root / "trajectory.jsonl"
        self.started_at_ms = int(time.time() * 1000)
        self.step_count = 0
        self._meta: dict[str, Any] = {
            "session_id": session_id,
            "task": task,
            "mode": mode,
            "screen_size": list(screen_size),
            "coordinate_space": COORDINATE_SPACE,
            "action_schema": ACTIONS_SCHEMA_VERSION,
            "started_at_ms": self.started_at_ms,
            "steps": 0,
            "status": "recording",
        }
        self._write_meta()

    def _write_meta(self) -> None:
        self.meta_path.write_text(json.dumps(self._meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_frame(self, frame_seq: int, jpeg_bytes: bytes) -> str:
        rel = f"frames/frame_{frame_seq:05d}.jpg"
        (self.root / rel).write_bytes(jpeg_bytes)
        return rel

    def record_step(
        self,
        *,
        step: int,
        frame_seq: int | None,
        frame_rel: str | None,
        prev_frame_rel: str | None,
        action_norm1000: dict[str, Any],
        thought: str = "",
        message: str = "",
        ok: bool = True,
        detail: str = "",
        latency_ms: float = 0.0,
        safety: dict[str, Any] | None = None,
        interrupted: bool = False,
    ) -> None:
        entry: dict[str, Any] = {
            "ts_ms": int(time.time() * 1000),
            "session_id": self.session_id,
            "step": step,
            "frame_seq": frame_seq,
            "image": frame_rel,
            "prev_image": prev_frame_rel,
            "coordinate_space": COORDINATE_SPACE,
            "thought": thought,
            "message": message,
            "action": action_norm1000,
            "result": {"ok": bool(ok), "detail": detail, "latency_ms": round(float(latency_ms), 2)},
            "interrupted": bool(interrupted),
        }
        if safety:
            entry["safety"] = safety
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.step_count += 1
        self._meta["steps"] = self.step_count
        self._write_meta()

    def finish(self, status: str) -> Path:
        self._meta["status"] = status
        self._meta["ended_at_ms"] = int(time.time() * 1000)
        self._meta["steps"] = self.step_count
        self._write_meta()
        return self.root


def list_recordings(root: Path | None = None, limit: int = 30) -> list[dict[str, Any]]:
    base = root or recordings_root()
    if not base.exists():
        return []
    items: list[dict[str, Any]] = []
    for meta_file in base.glob("*/meta.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["path"] = str(meta_file.parent)
                items.append(data)
        except (OSError, ValueError):
            continue
    items.sort(key=lambda x: int(x.get("started_at_ms") or 0), reverse=True)
    return items[:limit]
