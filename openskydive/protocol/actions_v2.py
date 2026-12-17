"""openskydive.actions.v2 — strict norm1000 action schema, validation, and conversion.

Coordinates are strictly integers in the closed interval ``0..999``, matching
``openskydive.action_codec`` coordinate bins:

* pixel -> norm1000: ``round(px * 999 / (extent - 1))``
* norm1000 -> pixel: ``round(xn * (extent - 1) / 999)``

Out-of-range or non-integer coordinates are rejected with ``invalid_action``
(never silently clamped on the wire). Unknown action types are rejected with
``unsupported_action``.
"""

from __future__ import annotations

from typing import Any

from ..actions import ANNOTATION_SHAPES, Action
from .errors import INVALID_ACTION, UNSUPPORTED_ACTION, ProtocolError

ACTIONS_SCHEMA_VERSION = "openskydive.actions.v2"
COORDINATE_SPACE = "norm1000"
NORM_MIN = 0
NORM_MAX = 999

CANONICAL_ACTION_TYPES = (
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
)
CANONICAL_ACTION_SET = set(CANONICAL_ACTION_TYPES)
TERMINAL_ACTION_TYPES = {"done", "ask"}
SAFE_NON_MUTATING_ACTIONS = {"annotate", "move", "wait", "noop"}

MODIFIER_ORDER = ("ctrl", "alt", "shift", "meta")
MODIFIER_SET = set(MODIFIER_ORDER)

MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctl": "ctrl",
    "alt": "alt",
    "option": "alt",
    "opt": "alt",
    "shift": "shift",
    "meta": "meta",
    "cmd": "meta",
    "command": "meta",
    "win": "meta",
    "windows": "meta",
    "super": "meta",
    "gui": "meta",
}

KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "ret": "enter",
    "cr": "enter",
    "escape": "esc",
    "bksp": "backspace",
    "bs": "backspace",
    "del": "delete",
    "ins": "insert",
    "pgup": "pageup",
    "page_up": "pageup",
    "pgdn": "pagedown",
    "page_down": "pagedown",
    "spacebar": "space",
    " ": "space",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "arrow_up": "up",
    "arrow_down": "down",
    "arrow_left": "left",
    "arrow_right": "right",
    "prtsc": "printscreen",
    "print_screen": "printscreen",
    "caps_lock": "capslock",
    "caps": "capslock",
}

MAX_LABEL_LEN = 200
MAX_TYPE_TEXT_LEN = 16384
MAX_SCROLL_AMOUNT = 50
MAX_WAIT_MS = 30000
MIN_ANNOTATE_TTL_MS = 500
MAX_ANNOTATE_TTL_MS = 60000


def pixel_to_norm1000(px: int | float, extent: int) -> int:
    """Convert a desktop pixel coordinate into ``0..999`` (clamped at source edge)."""
    if extent <= 1:
        return 0
    clamped = max(0.0, min(float(extent - 1), float(px)))
    val = int(round(clamped * NORM_MAX / float(extent - 1)))
    return max(NORM_MIN, min(NORM_MAX, val))


def norm1000_to_pixel(coord: int, extent: int) -> int:
    """Convert a validated ``0..999`` norm1000 integer into target screen pixels."""
    if extent <= 1:
        return 0
    _require_norm_int(coord, "coord")
    return int(round(coord * (extent - 1) / float(NORM_MAX)))


def _require_strict_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(INVALID_ACTION, f"Field '{field}' must be an integer, got {type(value).__name__}")
    return value


def _require_norm_int(value: Any, field: str) -> int:
    val = _require_strict_int(value, field)
    if val < NORM_MIN or val > NORM_MAX:
        raise ProtocolError(
            INVALID_ACTION,
            f"Coordinate '{field}'={val} is out of norm1000 range [{NORM_MIN}, {NORM_MAX}]",
        )
    return val


def canonicalize_key_chord(raw: str) -> str:
    """Normalize arbitrary key chords into canonical openskydive.actions.v2 syntax.

    Used by gateway adapters when normalizing model output. Modifiers are
    deduplicated and ordered ``ctrl+alt+shift+meta`` followed by one main key.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ProtocolError(INVALID_ACTION, "key action requires a non-empty 'keys' string")
    parts = [p.strip().lower() for p in raw.split("+") if p.strip()]
    if not parts:
        raise ProtocolError(INVALID_ACTION, "key action requires a non-empty 'keys' string")
    mods: set[str] = set()
    main_keys: list[str] = []
    for part in parts:
        if part in MODIFIER_ALIASES:
            mods.add(MODIFIER_ALIASES[part])
        else:
            main_keys.append(KEY_ALIASES.get(part, part))
    if len(main_keys) > 1:
        raise ProtocolError(INVALID_ACTION, f"key chord must contain at most one main key, got {raw!r}")
    ordered_mods = [m for m in MODIFIER_ORDER if m in mods]
    if not main_keys:
        # Allow single modifier key press such as "meta" only if explicitly alone.
        if len(ordered_mods) == 1:
            return ordered_mods[0]
        raise ProtocolError(INVALID_ACTION, f"key chord must include a main key, got {raw!r}")
    return "+".join(ordered_mods + main_keys)


def validate_canonical_key_chord(keys: Any) -> str:
    """Strictly verify canonical key syntax on the wire (no aliases, whitespace, or unsorted mods)."""
    if (
        not isinstance(keys, str)
        or not keys
        or keys != keys.strip()
        or keys != keys.lower()
        or any(ch.isspace() or ord(ch) < 32 for ch in keys)
    ):
        raise ProtocolError(INVALID_ACTION, f"key.keys must be a lowercase canonical chord without whitespace, got {keys!r}")
    parts = keys.split("+")
    if any(not p for p in parts):
        raise ProtocolError(INVALID_ACTION, f"Invalid empty key segment in {keys!r}")
    if len(parts) == 1:
        part = parts[0]
        if part in MODIFIER_ALIASES and part not in MODIFIER_SET:
            raise ProtocolError(INVALID_ACTION, f"Non-canonical modifier alias '{part}' in wire action")
        if part in KEY_ALIASES:
            raise ProtocolError(INVALID_ACTION, f"Non-canonical key alias '{part}' in wire action")
        return keys
    mods = parts[:-1]
    main = parts[-1]
    seen_order: list[int] = []
    for m in mods:
        if m not in MODIFIER_SET:
            raise ProtocolError(INVALID_ACTION, f"Invalid or non-canonical modifier '{m}' in {keys!r}")
        idx = MODIFIER_ORDER.index(m)
        if seen_order and idx <= seen_order[-1]:
            raise ProtocolError(
                INVALID_ACTION,
                f"Modifiers must be unique and ordered {MODIFIER_ORDER}, got {keys!r}",
            )
        seen_order.append(idx)
    if main in MODIFIER_SET or main in MODIFIER_ALIASES:
        raise ProtocolError(INVALID_ACTION, f"Chord main key cannot be a modifier: {keys!r}")
    if main in KEY_ALIASES:
        raise ProtocolError(INVALID_ACTION, f"Non-canonical key alias '{main}' in wire action")
    return keys


def _validate_optional_label(raw: dict[str, Any]) -> str | None:
    if "label" not in raw or raw["label"] is None:
        return None
    label = raw["label"]
    if not isinstance(label, str):
        raise ProtocolError(INVALID_ACTION, "Field 'label' must be a string")
    if len(label) > MAX_LABEL_LEN:
        raise ProtocolError(INVALID_ACTION, f"Field 'label' exceeds {MAX_LABEL_LEN} characters")
    return label


def validate_norm1000_action(raw: Any) -> dict[str, Any]:
    """Strictly validate an ``openskydive.actions.v2`` action dictionary.

    Returns a clean copy containing only validated canonical fields.
    """
    if not isinstance(raw, dict):
        raise ProtocolError(INVALID_ACTION, "action must be a JSON object")
    atype = raw.get("type")
    if not isinstance(atype, str) or not atype:
        raise ProtocolError(INVALID_ACTION, "action missing required string field 'type'")
    if atype not in CANONICAL_ACTION_SET:
        raise ProtocolError(UNSUPPORTED_ACTION, f"Unsupported action type '{atype}'")

    out: dict[str, Any] = {"type": atype}

    if atype in {"click", "double_click", "right_click"}:
        out["x"] = _require_norm_int(raw.get("x"), "x")
        out["y"] = _require_norm_int(raw.get("y"), "y")
        label = _validate_optional_label(raw)
        if label is not None:
            out["label"] = label
        return out

    if atype == "move":
        out["x"] = _require_norm_int(raw.get("x"), "x")
        out["y"] = _require_norm_int(raw.get("y"), "y")
        return out

    if atype == "drag":
        out["x"] = _require_norm_int(raw.get("x"), "x")
        out["y"] = _require_norm_int(raw.get("y"), "y")
        out["to_x"] = _require_norm_int(raw.get("to_x"), "to_x")
        out["to_y"] = _require_norm_int(raw.get("to_y"), "to_y")
        label = _validate_optional_label(raw)
        if label is not None:
            out["label"] = label
        if "path" in raw and raw["path"] is not None:
            path = raw["path"]
            if not isinstance(path, list) or len(path) < 2 or len(path) > 64:
                raise ProtocolError(INVALID_ACTION, "drag.path must be a list of 2..64 [x, y] points")
            norm_path: list[list[int]] = []
            for idx, pt in enumerate(path):
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ProtocolError(INVALID_ACTION, f"drag.path[{idx}] must be [x, y]")
                norm_path.append([_require_norm_int(pt[0], f"path[{idx}].x"), _require_norm_int(pt[1], f"path[{idx}].y")])
            out["path"] = norm_path
        return out

    if atype == "scroll":
        amount = _require_strict_int(raw.get("amount"), "amount")
        if amount == 0 or abs(amount) > MAX_SCROLL_AMOUNT:
            raise ProtocolError(
                INVALID_ACTION,
                f"scroll.amount must be a non-zero integer within [-{MAX_SCROLL_AMOUNT}, {MAX_SCROLL_AMOUNT}]",
            )
        out["amount"] = amount
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            raise ProtocolError(INVALID_ACTION, "scroll x and y must both be provided or both omitted")
        if has_x and has_y:
            out["x"] = _require_norm_int(raw["x"], "x")
            out["y"] = _require_norm_int(raw["y"], "y")
        return out

    if atype == "open_app":
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ProtocolError(INVALID_ACTION, "open_app.text must be a non-empty string")
        out["text"] = text.strip()[:500]
        return out

    if atype == "type":
        text = raw.get("text")
        if not isinstance(text, str):
            raise ProtocolError(INVALID_ACTION, "type.text must be a string")
        if len(text) > MAX_TYPE_TEXT_LEN:
            raise ProtocolError(INVALID_ACTION, f"type.text exceeds {MAX_TYPE_TEXT_LEN} characters")
        out["text"] = text
        return out

    if atype == "key":
        out["keys"] = validate_canonical_key_chord(raw.get("keys"))
        return out

    if atype == "wait":
        dur = _require_strict_int(raw.get("duration_ms"), "duration_ms")
        if dur < 0 or dur > MAX_WAIT_MS:
            raise ProtocolError(INVALID_ACTION, f"wait.duration_ms must be in [0, {MAX_WAIT_MS}]")
        out["duration_ms"] = dur
        return out

    if atype == "annotate":
        shape = raw.get("shape")
        if not isinstance(shape, str) or shape not in ANNOTATION_SHAPES:
            raise ProtocolError(INVALID_ACTION, f"annotate.shape must be one of {sorted(ANNOTATION_SHAPES)}")
        out["shape"] = shape
        if shape in {"circle", "rect", "highlight"}:
            out["x"] = _require_norm_int(raw.get("x"), "x")
            out["y"] = _require_norm_int(raw.get("y"), "y")
            if raw.get("to_x") is not None or raw.get("to_y") is not None:
                out["to_x"] = _require_norm_int(raw.get("to_x"), "to_x")
                out["to_y"] = _require_norm_int(raw.get("to_y"), "to_y")
        elif shape == "arrow":
            out["x"] = _require_norm_int(raw.get("x"), "x")
            out["y"] = _require_norm_int(raw.get("y"), "y")
            out["to_x"] = _require_norm_int(raw.get("to_x"), "to_x")
            out["to_y"] = _require_norm_int(raw.get("to_y"), "to_y")
        elif shape == "text":
            if raw.get("x") is not None or raw.get("y") is not None:
                out["x"] = _require_norm_int(raw.get("x"), "x")
                out["y"] = _require_norm_int(raw.get("y"), "y")
            if not isinstance(raw.get("text"), str) or not raw["text"]:
                raise ProtocolError(INVALID_ACTION, "annotate shape 'text' requires non-empty 'text'")
        if "text" in raw and raw["text"] is not None:
            if not isinstance(raw["text"], str):
                raise ProtocolError(INVALID_ACTION, "annotate.text must be a string")
            out["text"] = raw["text"][:500]
        if "ttl_ms" in raw and raw["ttl_ms"] is not None:
            ttl = _require_strict_int(raw["ttl_ms"], "ttl_ms")
            if ttl < MIN_ANNOTATE_TTL_MS or ttl > MAX_ANNOTATE_TTL_MS:
                raise ProtocolError(
                    INVALID_ACTION,
                    f"annotate.ttl_ms must be in [{MIN_ANNOTATE_TTL_MS}, {MAX_ANNOTATE_TTL_MS}]",
                )
            out["ttl_ms"] = ttl
        return out

    if atype == "ask":
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ProtocolError(INVALID_ACTION, "ask.text must be a non-empty string")
        out["text"] = text
        return out

    # done / noop
    if "text" in raw and raw["text"] is not None:
        if not isinstance(raw["text"], str):
            raise ProtocolError(INVALID_ACTION, f"{atype}.text must be a string")
        out["text"] = raw["text"]
    return out


def action_pixel_to_norm1000(action: Action, width: int, height: int) -> dict[str, Any]:
    """Convert a legacy pixel-space :class:`Action` into a validated norm1000 dict.

    Used inside gateway adapters wrapping legacy pixel-emitting models.
    """
    raw: dict[str, Any] = {"type": action.type}
    if action.label:
        raw["label"] = str(action.label)[:MAX_LABEL_LEN]
    if action.x is not None:
        raw["x"] = pixel_to_norm1000(action.x, width)
    if action.y is not None:
        raw["y"] = pixel_to_norm1000(action.y, height)
    if action.to_x is not None:
        raw["to_x"] = pixel_to_norm1000(action.to_x, width)
    if action.to_y is not None:
        raw["to_y"] = pixel_to_norm1000(action.to_y, height)
    if action.type == "drag" and action.path:
        raw["path"] = [[pixel_to_norm1000(pt[0], width), pixel_to_norm1000(pt[1], height)] for pt in action.path]

    if action.type == "scroll":
        amt = int(action.amount or 3)
        if amt == 0:
            amt = 3
        raw["amount"] = max(-MAX_SCROLL_AMOUNT, min(MAX_SCROLL_AMOUNT, amt))
        # Ensure x/y appear together or neither.
        if ("x" in raw) != ("y" in raw):
            raw.pop("x", None)
            raw.pop("y", None)
    elif action.type == "open_app":
        raw["text"] = (action.text or "").strip()[:MAX_TYPE_TEXT_LEN]
    elif action.type == "type":
        raw["text"] = (action.text or "")[:MAX_TYPE_TEXT_LEN]
    elif action.type == "key":
        raw["keys"] = canonicalize_key_chord(action.keys or "")
    elif action.type == "wait":
        raw["duration_ms"] = max(0, min(MAX_WAIT_MS, int(action.duration_ms if action.duration_ms is not None else 500)))
    elif action.type == "annotate":
        shape = action.shape or "circle"
        raw["shape"] = shape
        if shape in {"circle", "rect", "highlight"}:
            raw.setdefault("x", 500)
            raw.setdefault("y", 500)
        elif shape == "arrow":
            raw.setdefault("x", 500)
            raw.setdefault("y", 500)
            raw.setdefault("to_x", min(NORM_MAX, raw["x"] + 120))
            raw.setdefault("to_y", min(NORM_MAX, raw["y"] + 80))
        if action.text is not None:
            raw["text"] = action.text
        elif shape == "text":
            raw["text"] = "Note"
        if action.ttl_ms is not None:
            raw["ttl_ms"] = max(MIN_ANNOTATE_TTL_MS, min(MAX_ANNOTATE_TTL_MS, int(action.ttl_ms)))
    elif action.type == "ask":
        raw["text"] = (action.text or "Could you clarify how you'd like to proceed?").strip()
    elif action.type in {"done", "noop"}:
        if action.text is not None:
            raw["text"] = action.text

    return validate_norm1000_action(raw)


def action_norm1000_to_pixel(raw: dict[str, Any], screen_width: int, screen_height: int) -> Action:
    """Validate a norm1000 wire action and denormalize into pixel-space :class:`Action`.

    Used on the client right before safety point-inspection and runtime execution.
    """
    valid = validate_norm1000_action(raw)
    act = Action(type=valid["type"])
    act.label = valid.get("label")
    if "x" in valid:
        act.x = norm1000_to_pixel(valid["x"], screen_width)
    if "y" in valid:
        act.y = norm1000_to_pixel(valid["y"], screen_height)
    if "to_x" in valid:
        act.to_x = norm1000_to_pixel(valid["to_x"], screen_width)
    if "to_y" in valid:
        act.to_y = norm1000_to_pixel(valid["to_y"], screen_height)
    if "text" in valid:
        act.text = valid["text"]
    if "keys" in valid:
        act.keys = valid["keys"]
    if "amount" in valid:
        act.amount = valid["amount"]
    if "duration_ms" in valid:
        act.duration_ms = valid["duration_ms"]
    if "shape" in valid:
        act.shape = valid["shape"]
    if "ttl_ms" in valid:
        act.ttl_ms = valid["ttl_ms"]
    if "path" in valid:
        act.path = [[norm1000_to_pixel(pt[0], screen_width), norm1000_to_pixel(pt[1], screen_height)] for pt in valid["path"]]
    return act
