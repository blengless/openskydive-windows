"""Compact line-oriented action DSL for low-latency (L2) policies.

Long JSON outputs dominate decode latency on small local models: a single JSON
click with thought/message/label is routinely 25-50 tokens. This module defines
a compact, human-readable command language (inspired by Skydive's newline
command stream) that expresses the same OpenSkydive actions in ~3-8 tokens:

    think: open notes                (optional; ignored for execution)
    click 76 124 Notes app icon
    double_click 120 240
    right_click 300 200
    move 100 100
    drag 20 30 400 500
    scroll -300
    type hello world
    key ctrl+s
    wait 500
    done Saved the note.

Every command becomes a normal :class:`Action`; ``parse_compact_commands`` is
tolerant of markdown fences, ``think:`` lines, uppercase commands and JSON
objects mixed into the stream. The format is used by ``training/train_lora.py
--compact`` / ``training/evaluate_omni.py --compact`` and can be served by a
local L2 provider/gateway that returns raw text instead of JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .actions import Action, ActionError, normalize_action, parse_plans

_COMMAND_ALIASES = {
    "click": "click",
    "left_click": "click",
    "tap": "click",
    "double_click": "double_click",
    "doubleclick": "double_click",
    "dblclick": "double_click",
    "right_click": "right_click",
    "rightclick": "right_click",
    "move": "move",
    "moveto": "move",
    "drag": "drag",
    "scroll": "scroll",
    "type": "type",
    "write": "type",
    "key": "key",
    "press": "key",
    "hotkey": "key",
    "wait": "wait",
    "sleep": "wait",
    "annotate": "annotate",
    "ask": "ask",
    "done": "done",
    "finish": "done",
    "noop": "noop",
}
_CLICK_TYPES = {"click", "double_click", "right_click"}


def _one_line(text: Any) -> str:
    s = str(text if text is not None else "")
    return " ".join(s.replace("\r", " ").replace("\n", " ").split())


def _escape_text(text: Any) -> str:
    s = str(text if text is not None else "")
    return s.replace("\\", "\\\\").replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")


def _unescape_text(text: str) -> str:
    # Consume escapes once so a literal backslash followed by n stays literal.
    return re.sub(r"\\([\\n])", lambda m: "\n" if m[1] == "n" else "\\", text)


def encode_action_compact(action: dict[str, Any]) -> str:
    """Encode one action dict as one compact command line."""
    if not isinstance(action, dict):
        raise ActionError("action must be an object")
    t = str(action.get("type") or "").strip().lower()
    if t in _CLICK_TYPES:
        x, y = action.get("x"), action.get("y")
        if x is None or y is None:
            raise ActionError(f"{t} requires x and y")
        line = f"{t} {int(x)} {int(y)}"
        label = _one_line(action.get("label"))
        if label and label.lower() != "ui element":
            line += f" {label}"
        return line
    if t == "move":
        return f"move {int(action.get('x') or 0)} {int(action.get('y') or 0)}"
    if t == "drag":
        return f"drag {int(action.get('x') or 0)} {int(action.get('y') or 0)} {int(action.get('to_x') or 0)} {int(action.get('to_y') or 0)}"
    if t == "scroll":
        line = f"scroll {int(action.get('amount') or 0)}"
        if action.get("x") is not None and action.get("y") is not None:
            line += f" {int(action['x'])} {int(action['y'])}"
        return line
    if t == "type":
        return f"type {_escape_text(action.get('text') or '')}"
    if t == "key":
        return f"key {_one_line(action.get('keys') or '')}".rstrip()
    if t == "wait":
        return f"wait {int(action.get('duration_ms') or 0)}"
    if t == "annotate":
        def opt(v: Any) -> str:
            return "-1" if v is None else str(int(v))

        text = _escape_text(action.get("text") or "")
        parts = [
            "annotate",
            str(action.get("shape") or "circle"),
            str(int(action.get("x") or 0)),
            str(int(action.get("y") or 0)),
            opt(action.get("to_x")),
            opt(action.get("to_y")),
            text,
        ]
        return " ".join(parts).rstrip()
    if t in {"ask", "done", "noop"}:
        text = _one_line(action.get("text"))
        return f"{t} {text}".rstrip()
    raise ActionError(f"cannot encode action type '{t}' in compact form")


def encode_plan_compact(target: dict[str, Any], *, include_thought: bool = False) -> str:
    """Encode a target ``{"action":...}`` or ``{"actions":[...]}`` (and optional thought)."""
    lines: list[str] = []
    if include_thought:
        thought = _one_line(target.get("thought"))
        if thought:
            lines.append(f"think: {thought}")
    if isinstance(target.get("actions"), list):
        for action in target["actions"]:
            lines.append(encode_action_compact(action))
    elif isinstance(target.get("action"), dict):
        lines.append(encode_action_compact(target["action"]))
    else:
        raise ActionError("target has neither action nor actions")
    return "\n".join(lines)


SYSTEM_PROMPT_COMPACT = """You are OpenSkydive, a low-latency computer-use agent controlling a desktop.
You see the current desktop screenshot (and sometimes the previous one). You may receive a spoken audio instruction.
Reply with ONLY one compact command per line (no JSON, no markdown):
click X Y [label]
double_click X Y [label]
right_click X Y [label]
move X Y
drag X Y TO_X TO_Y
scroll AMOUNT [X Y]
type TEXT
key KEYS
wait MS
annotate shape X Y TO_X TO_Y TEXT
ask TEXT
done TEXT
You may put one optional short line starting with "think: " before the command.
Coordinates are screen pixels in the screenshot resolution stated in the user message.
Prefer one command for the current step; multiple lines execute in order.
For clicks always add a short label (e.g. "click 76 124 Notes icon").
Use done as soon as the task is complete; ask only when blocked."""


SYSTEM_PROMPT_COMPACT_MIN = """Computer-use agent. Reply with ONLY compact commands, one per line:
click X Y [label]
double_click X Y [label]
right_click X Y [label]
move X Y
drag X Y TO_X TO_Y
scroll AMOUNT
type TEXT
key KEYS
wait MS
done TEXT
ask TEXT
Coordinates are screen pixels. Optional short "think: " line allowed."""


def _parse_int(tok: str) -> int:
    try:
        return int(round(float(tok)))
    except (TypeError, ValueError) as exc:
        raise ActionError(f"expected a number, got {tok!r}") from exc


def _parse_line(line: str, width: int | None, height: int | None) -> Action | None:
    raw = line.strip()
    if not raw:
        return None
    low = raw.lower()
    if low.startswith(("#", "think:", "thought:", "//")):
        return None
    if low in {"```", "```text", "```json"} or low.startswith("```"):
        return None
    if raw.startswith("{"):
        # Allow a JSON object mixed into the stream.
        plans = parse_plans(raw, width, height)
        if not plans:
            raise ActionError("empty JSON action")
        return plans[0].action
    parts = raw.split(None, 2)
    head = parts[0].strip().lower().rstrip(":")
    cmd = _COMMAND_ALIASES.get(head)
    if cmd is None:
        raise ActionError(f"unknown compact command {parts[0]!r}")
    rest = raw[len(parts[0]):].strip()
    if cmd in _CLICK_TYPES:
        toks = rest.split(None, 2)
        if len(toks) < 2:
            raise ActionError(f"{cmd} requires X Y")
        x, y = _parse_int(toks[0]), _parse_int(toks[1])
        label = toks[2].strip() if len(toks) > 2 else "ui element"
        return normalize_action({"type": cmd, "x": x, "y": y, "label": label or "ui element"}, width, height)
    if cmd == "move":
        toks = rest.split()
        if len(toks) < 2:
            raise ActionError("move requires X Y")
        return normalize_action({"type": "move", "x": _parse_int(toks[0]), "y": _parse_int(toks[1])}, width, height)
    if cmd == "drag":
        toks = rest.split()
        if len(toks) < 4:
            raise ActionError("drag requires X Y TO_X TO_Y")
        return normalize_action(
            {
                "type": "drag",
                "x": _parse_int(toks[0]),
                "y": _parse_int(toks[1]),
                "to_x": _parse_int(toks[2]),
                "to_y": _parse_int(toks[3]),
            },
            width,
            height,
        )
    if cmd == "scroll":
        toks = rest.split()
        if not toks:
            raise ActionError("scroll requires AMOUNT")
        data: dict[str, Any] = {"type": "scroll", "amount": _parse_int(toks[0])}
        if len(toks) >= 3:
            data["x"], data["y"] = _parse_int(toks[1]), _parse_int(toks[2])
        return normalize_action(data, width, height)
    if cmd == "type":
        if not rest:
            raise ActionError("type requires TEXT")
        return normalize_action({"type": "type", "text": _unescape_text(rest)}, width, height)
    if cmd == "key":
        if not rest:
            raise ActionError("key requires KEYS")
        return normalize_action({"type": "key", "keys": _one_line(rest)}, width, height)
    if cmd == "wait":
        toks = rest.split()
        if not toks:
            raise ActionError("wait requires MS")
        return normalize_action({"type": "wait", "duration_ms": _parse_int(toks[0])}, width, height)
    if cmd == "annotate":
        toks = rest.split(None, 5)
        if len(toks) < 5:
            raise ActionError("annotate requires shape X Y TO_X TO_Y [TEXT]")
        shape = toks[0]
        tx = None if toks[3] in {"-1", "none", "null"} else _parse_int(toks[3])
        ty = None if toks[4] in {"-1", "none", "null"} else _parse_int(toks[4])
        text = _unescape_text(toks[5]) if len(toks) > 5 else ""
        return normalize_action(
            {
                "type": "annotate",
                "shape": shape,
                "x": _parse_int(toks[1]),
                "y": _parse_int(toks[2]),
                "to_x": tx,
                "to_y": ty,
                "text": text or None,
            },
            width,
            height,
        )
    if cmd in {"ask", "done", "noop"}:
        return normalize_action({"type": cmd, "text": _unescape_text(rest) if cmd != "noop" else _one_line(rest)}, width, height)
    raise ActionError(f"unsupported compact command {cmd!r}")


def parse_compact_commands(text: str, width: int | None = 1280, height: int | None = 800) -> list[Action]:
    """Parse compact commands. Pass None for both extents to inspect unclamped coordinates."""
    if not isinstance(text, str) or not text.strip():
        raise ActionError("empty compact output")
    actions: list[Action] = []
    errors: list[str] = []
    # A single-line JSON object or fenced JSON block is accepted too.
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    for line in stripped.splitlines():
        # Support semicolon-separated commands on one line only if the command is not type/done/ask/annotate.
        candidate_lines = [line]
        if ";" in line:
            head = line.strip().split(None, 1)[0].lower().rstrip(":") if line.strip() else ""
            if _COMMAND_ALIASES.get(head) in {"click", "double_click", "right_click", "move", "scroll", "key", "wait", "drag"}:
                candidate_lines = [p for p in line.split(";") if p.strip()]
        for part in candidate_lines:
            try:
                action = _parse_line(part, width, height)
            except ActionError as exc:
                errors.append(str(exc))
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            if action is not None:
                actions.append(action)
    if not actions:
        detail = "; ".join(errors[:3]) if errors else "no command found"
        raise ActionError(f"could not parse compact action: {detail}")
    return actions
