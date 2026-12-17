"""Action schema + robust parsing of model output.

Every model turn must yield a single JSON object describing one action. Models
are imperfect JSON emitters, so the parser tolerates markdown fences, prose
around the object, stringified numbers and a few common aliases.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

from .json_stream import JsonObjectStream

ACTION_TYPES = {
    "open_app",
    "click",
    "double_click",
    "right_click",
    "move",
    "drag",
    "type",
    "key",
    "scroll",
    "wait",
    "annotate",
    "done",
    "ask",
    "noop",
}

POINTER_ACTIONS = {"click", "double_click", "right_click", "move", "drag"}
ANNOTATION_SHAPES = {"circle", "arrow", "rect", "highlight", "text"}

TYPE_ALIASES = {
    "open": "open_app",
    "launch": "open_app",
    "launch_app": "open_app",
    "open_url": "open_app",
    "left_click": "click",
    "single_click": "click",
    "doubleclick": "double_click",
    "double-click": "double_click",
    "rightclick": "right_click",
    "right-click": "right_click",
    "mouse_move": "move",
    "moveto": "move",
    "move_to": "move",
    "keypress": "key",
    "press": "key",
    "hotkey": "key",
    "input": "type",
    "text": "type",
    "write": "type",
    "sleep": "wait",
    "finish": "done",
    "complete": "done",
    "completed": "done",
    "annotate_screen": "annotate",
    "draw": "annotate",
    "clarify": "ask",
    "none": "noop",
    "idle": "noop",
}


class ActionError(ValueError):
    """Raised when a model response cannot be turned into a valid action."""


@dataclass
class Action:
    type: str
    x: int | None = None
    y: int | None = None
    to_x: int | None = None
    to_y: int | None = None
    text: str | None = None
    keys: str | None = None
    amount: int | None = None
    duration_ms: int | None = None
    shape: str | None = None
    label: str | None = None
    ttl_ms: int | None = None
    path: list[list[int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    def describe(self) -> str:
        t = self.type
        if t == "open_app":
            return f'open "{self.text or ""}"'
        if t in {"click", "double_click", "right_click"}:
            suffix = f" ({self.x}, {self.y})"
            return f"{t.replace('_', ' ')}{suffix}" + (f" — {self.label}" if self.label else "")
        if t == "move":
            return f"move cursor to ({self.x}, {self.y})"
        if t == "drag":
            return f"drag ({self.x}, {self.y}) → ({self.to_x}, {self.to_y})"
        if t == "type":
            snippet = (self.text or "").replace("\n", "\\n")
            if len(snippet) > 60:
                snippet = snippet[:57] + "…"
            return f'type "{snippet}"'
        if t == "key":
            return f"press {self.keys}"
        if t == "scroll":
            return f"scroll {self.amount or 0:+d}"
        if t == "wait":
            return f"wait {self.duration_ms or 0} ms"
        if t == "annotate":
            return f"annotate ({self.shape})" + (f' "{self.text}"' if self.text else "")
        if t == "done":
            return "done" + (f": {self.text}" if self.text else "")
        if t == "ask":
            return f"ask: {self.text or ''}".strip()
        return t


MODEL_SCREEN_MAX_WIDTH = 1280


def model_screen_size(image_size: tuple[int, int], *, max_width: int = MODEL_SCREEN_MAX_WIDTH) -> tuple[int, int]:
    """Return the pixel dimensions actually shown to the model after provider downscaling.

    Providers downscale screenshots to at most ``max_width`` wide while keeping the
    aspect ratio (``providers.base.prepare_screen_jpeg``). Prompts and action
    parsers must use this model-frame size rather than the native desktop
    resolution (e.g. 3840x2160 -> 1280x720); otherwise a model trained on
    1280-wide images produces coordinates in the wrong pixel scale on real 4K /
    1080p desktops.
    """
    w = int(image_size[0])
    h = int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"image size must be positive, got {image_size!r}")
    if max_width > 0 and w > max_width:
        ratio = float(max_width) / float(w)
        return (int(max_width), max(1, int(h * ratio)))
    return (w, h)


def rescale_action_to_screen(action: Action, from_size: tuple[int, int], to_size: tuple[int, int]) -> Action:
    """Scale a model-frame pixel action back to the native screen frame."""
    fw, fh = int(from_size[0]), int(from_size[1])
    tw, th = int(to_size[0]), int(to_size[1])
    if fw <= 0 or fh <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"invalid screen sizes: from={from_size!r} to={to_size!r}")
    if (fw, fh) == (tw, th):
        return action
    sx = float(tw) / float(fw)
    sy = float(th) / float(fh)

    def _scale(value: int | None, extent: int, factor: float) -> int | None:
        if value is None:
            return None
        return max(0, min(extent - 1, round(value * factor)))

    scaled = replace(
        action,
        x=_scale(action.x, tw, sx),
        y=_scale(action.y, th, sy),
        to_x=_scale(action.to_x, tw, sx),
        to_y=_scale(action.to_y, th, sy),
    )
    if action.path:
        scaled.path = [
            [
                max(0, min(tw - 1, int(round(float(pt[0]) * sx)))),
                max(0, min(th - 1, int(round(float(pt[1]) * sy)))),
            ]
            for pt in action.path
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
    return scaled


@dataclass
class ParsedPlan:
    action: Action
    thought: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"thought": self.thought, "message": self.message, "action": self.action.to_dict()}


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ActionError(f"field '{name}' must be a number")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ActionError(f"field '{name}' must be a finite number, got {value!r}")
        try:
            return int(round(value))
        except (OverflowError, ValueError) as exc:
            raise ActionError(f"field '{name}' must be a number, got {value!r}") from exc
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if m:
            try:
                parsed = float(m.group(0))
            except ValueError as exc:
                raise ActionError(f"field '{name}' must be a number, got {value!r}") from exc
            if not math.isfinite(parsed):
                raise ActionError(f"field '{name}' must be a finite number, got {value!r}")
            return int(round(parsed))
    raise ActionError(f"field '{name}' must be a number, got {value!r}")


def _strip_trailing_commas(text: str) -> str:
    """Remove commas that directly precede a closing brace/bracket, outside strings."""
    out: list[str] = []
    in_str = False
    esc = False
    n = len(text)
    for i, ch in enumerate(text):
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] in "}]":
                continue
        out.append(ch)
    return "".join(out)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Find and decode the JSON object contained in a model reply."""
    if not isinstance(text, str) or not text.strip():
        raise ActionError("model returned an empty response")
    stripped = text.strip()
    # Framed actions are usually complete JSON. Decode those once, without
    # interpreting Markdown embedded in a text argument as a second reply.
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            data = json.loads(stripped)
        except (ValueError, RecursionError):
            pass
        else:
            return data
    sources: list[str] = []
    for fence in re.finditer(r"```(?:json)?\s*(.*?)```", stripped, flags=re.S | re.I):
        block = fence.group(1).strip()
        if block:
            sources.append(block)
    sources.append(stripped)
    candidates: list[str] = []
    seen: set[str] = set()
    for source in sources:
        items = [source, *JsonObjectStream().feed(source)[:1]]
        for item in items:
            if item and item not in seen:
                seen.add(item)
                candidates.append(item)
    last_err: Exception | None = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception as exc:  # noqa: BLE001 - try next candidate
            last_err = exc
            # Common model slip: trailing commas.
            fixed = _strip_trailing_commas(candidate)
            try:
                data = json.loads(fixed)
                if isinstance(data, dict):
                    return data
            except Exception:  # noqa: BLE001
                pass
            # Single-quoted / Python-literal dict slip (common in small VLMs).
            try:
                lit = ast.literal_eval(
                    re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", fixed)))
                )
                if isinstance(lit, dict):
                    return lit
            except Exception:  # noqa: BLE001
                pass
    raise ActionError(f"model response is not valid JSON ({last_err})")


def normalize_action(raw: dict[str, Any], width: int | None = None, height: int | None = None) -> Action:
    """Validate and normalize a raw action dictionary."""
    if not isinstance(raw, dict):
        raise ActionError("action must be a JSON object")
    data = {str(k).strip().lower(): v for k, v in raw.items()}
    raw_type = str(data.get("type") or data.get("action_type") or "").strip().lower().replace(" ", "_")
    raw_type = TYPE_ALIASES.get(raw_type, raw_type)
    if raw_type not in ACTION_TYPES:
        raise ActionError(f"unknown action type '{raw_type or '?'}' (expected one of {sorted(ACTION_TYPES)})")

    def opt_str(*names: str) -> str | None:
        for name in names:
            v = data.get(name)
            if v is not None and str(v) != "":
                return str(v)
        return None

    def opt_int(*names: str) -> int | None:
        for name in names:
            v = data.get(name)
            if v is not None and v != "":
                return _coerce_int(v, name)
        return None

    action = Action(type=raw_type)
    action.label = opt_str("label", "target", "element", "description")

    if raw_type in POINTER_ACTIONS or raw_type in {"scroll", "annotate"}:
        if raw_type != "scroll" or ("x" in data and "y" in data):
            x = opt_int("x")
            y = opt_int("y")
            if x is not None:
                action.x = x
            if y is not None:
                action.y = y

    if raw_type == "drag":
        action.to_x = opt_int("to_x", "end_x", "x2", "target_x")
        action.to_y = opt_int("to_y", "end_y", "y2", "target_y")
        if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
            raise ActionError("drag requires x, y, to_x and to_y")
        path = data.get("path")
        if path is not None:
            if not isinstance(path, list) or not 2 <= len(path) <= 64:
                raise ActionError("drag.path must contain 2..64 points")
            action.path = []
            for i, pt in enumerate(path):
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ActionError(f"drag.path[{i}] must be [x, y]")
                action.path.append([_coerce_int(pt[0], f"path[{i}].x"), _coerce_int(pt[1], f"path[{i}].y")])

    if raw_type in {"click", "double_click", "right_click", "move"}:
        if action.x is None or action.y is None:
            raise ActionError(f"{raw_type} requires x and y coordinates")

    if raw_type == "open_app":
        target = opt_str("text", "app", "name", "target", "url", "path")
        if not target:
            raise ActionError("open_app requires 'text' (app name, folder, or URL)")
        action.text = target.strip()

    if raw_type == "type":
        text = data.get("text")
        if text is None:
            text = data.get("content")
        if text is None:
            raise ActionError("type requires 'text'")
        action.text = str(text)

    if raw_type == "key":
        keys = data.get("keys", data.get("key", data.get("combo")))
        if isinstance(keys, (list, tuple)):
            keys = "+".join(str(k).strip() for k in keys if str(k).strip())
        if keys is None or str(keys).strip() == "":
            raise ActionError("key requires 'keys' (e.g. \"ctrl+c\")")
        action.keys = str(keys).strip()

    if raw_type == "scroll":
        amount = opt_int("amount", "clicks", "delta")
        action.amount = 3 if amount is None else amount
        if amount == 0:
            action.amount = 3

    if raw_type == "wait":
        ms = opt_int("duration_ms", "ms", "duration")
        action.duration_ms = max(0, min(30000, 500 if ms is None else ms))

    if raw_type == "annotate":
        shape = opt_str("shape", "kind") or "circle"
        shape = shape.lower()
        if shape == "box":
            shape = "rect"
        action.shape = shape if shape in ANNOTATION_SHAPES else "circle"
        action.text = opt_str("text", "label")
        action.to_x = opt_int("to_x", "end_x", "x2")
        action.to_y = opt_int("to_y", "end_y", "y2")
        action.ttl_ms = opt_int("ttl_ms", "ttl")
        if action.shape == "text" and not action.text:
            raise ActionError("text annotation requires 'text'")
        if action.shape in {"circle", "rect", "highlight", "arrow"} and (action.x is None or action.y is None):
            raise ActionError(f"{action.shape} annotation requires x and y")
        if action.shape == "arrow" and (action.to_x is None or action.to_y is None):
            raise ActionError("arrow annotation requires to_x and to_y")

    if raw_type in {"done", "ask"}:
        action.text = opt_str("text", "message", "summary", "question")

    if raw_type == "noop":
        action.text = opt_str("text", "reason")

    # Clamp pointer coordinates to the captured screen.
    if width and height:
        def clamp_x(v: int | None) -> int | None:
            return None if v is None else max(0, min(width - 1, v))

        def clamp_y(v: int | None) -> int | None:
            return None if v is None else max(0, min(height - 1, v))

        action.x = clamp_x(action.x)
        action.y = clamp_y(action.y)
        action.to_x = clamp_x(action.to_x)
        action.to_y = clamp_y(action.to_y)
        if action.path:
            action.path = [[clamp_x(x), clamp_y(y)] for x, y in action.path]

    return action


def parse_plan(text: str, width: int | None = None, height: int | None = None) -> ParsedPlan:
    """Parse a full model reply into a :class:`ParsedPlan`."""
    return _plan_from_data(_extract_json_object(text), width, height)


def _plan_from_data(data: dict[str, Any], width: int | None, height: int | None) -> ParsedPlan:
    thought = str(data.get("thought") or data.get("reasoning") or "").strip()
    message = str(data.get("message") or data.get("say") or "").strip()
    if isinstance(data.get("action"), dict):
        raw_action = data["action"]
    elif "type" in data or "action_type" in data:
        raw_action = {k: v for k, v in data.items() if k not in {"thought", "reasoning", "message", "say"}}
    else:
        raise ActionError("JSON object must contain an 'action' object (or a 'type' field)")
    action = normalize_action(raw_action, width=width, height=height)
    return ParsedPlan(action=action, thought=thought, message=message)


def parse_plans(text: str, width: int | None = None, height: int | None = None) -> list[ParsedPlan]:
    """Parse a reply into one or more plans.

    Supports the single-action form ``{"action": {...}}`` as well as the
    VLA-style action-chunk form ``{"actions": [{...}, {...}]}``, where all
    actions share the object's ``thought``/``message`` and are executed in order
    by the agent engine.
    """
    data = _extract_json_object(text)
    if isinstance(data.get("actions"), list):
        thought = str(data.get("thought") or data.get("reasoning") or "").strip()
        message = str(data.get("message") or data.get("say") or "").strip()
        plans: list[ParsedPlan] = []
        for item in data["actions"]:
            if not isinstance(item, dict):
                raise ActionError("every entry in 'actions' must be an action object")
            plans.append(ParsedPlan(action=normalize_action(item, width=width, height=height), thought=thought, message=message))
        if not plans:
            raise ActionError("'actions' list is empty")
        return plans
    return [_plan_from_data(data, width, height)]
