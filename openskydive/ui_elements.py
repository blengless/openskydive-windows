"""Optional accessibility-tree helpers for real-desktop grounding and safety.

Windows UIA exposes control names and screen rectangles for native apps and
Chromium/Edge. ``uiautomation`` is an optional tiny dependency: when it is not
installed (or extraction fails), every function fails open with an empty list so
the rest of the agent behaves exactly as before.
"""

from __future__ import annotations

import time
from typing import Any


def _box_from_rect(rect: Any) -> list[int] | None:
    try:
        left = int(getattr(rect, "left", getattr(rect, "Left", 0)))
        top = int(getattr(rect, "top", getattr(rect, "Top", 0)))
        right = int(getattr(rect, "right", getattr(rect, "Right", 0)))
        bottom = int(getattr(rect, "bottom", getattr(rect, "Bottom", 0)))
    except Exception:  # noqa: BLE001
        return None
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def extract_uia_elements(
    *,
    max_elements: int = 80,
    max_depth: int = 6,
    timeout_s: float = 0.6,
) -> list[dict[str, Any]]:
    """Best-effort walk of the focused window's UIA tree.

    Returns label/box/control_type dicts consumable by ``GroundingRefiner`` and
    ``describe_point``. Never raises and never blocks longer than ~timeout_s for
    a single control attribute read.
    """
    try:
        import uiautomation as auto  # type: ignore
    except Exception:  # noqa: BLE001
        return []

    started = time.monotonic()
    out: list[dict[str, Any]] = []
    try:
        root = None
        for getter in ("GetForegroundControl", "GetRootControl"):
            fn = getattr(auto, getter, None)
            if callable(fn):
                try:
                    root = fn()
                except Exception:  # noqa: BLE001
                    root = None
                if root is not None:
                    break
        if root is None:
            return []
        stack: list[tuple[Any, int]] = [(root, 0)]
        seen = 0
        while stack and len(out) < max_elements and seen < 400:
            if time.monotonic() - started > timeout_s:
                break
            control, depth = stack.pop()
            seen += 1
            try:
                name = str(getattr(control, "Name", "") or "").strip()
                ctype = str(
                    getattr(control, "ControlTypeName", "")
                    or getattr(control, "LocalizedControlType", "")
                    or ""
                ).strip()
                box = _box_from_rect(getattr(control, "BoundingRectangle", None))
            except Exception:  # noqa: BLE001
                name, ctype, box = "", "", None
            if name and box is not None and len(name) <= 120:
                item: dict[str, Any] = {"label": name, "box": box}
                if ctype:
                    item["control_type"] = ctype
                out.append(item)
            if depth < max_depth:
                try:
                    children = control.GetChildren()
                except Exception:  # noqa: BLE001
                    children = []
                for child in reversed(list(children or [])):
                    stack.append((child, depth + 1))
    except Exception:  # noqa: BLE001
        return out
    return out


def describe_point_from_elements(
    elements: list[dict[str, Any]] | None,
    x: int,
    y: int,
) -> str | None:
    """Return the smallest element containing (x, y), e.g. 'Send (Button)'."""
    best: tuple[int, str] | None = None
    for item in elements or []:
        if not isinstance(item, dict):
            continue
        box = item.get("box") or item.get("rect") or item.get("bounds")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(v) for v in box)
        except (TypeError, ValueError):
            continue
        if not (x1 <= x <= x2 and y1 <= y <= y2):
            continue
        label = str(item.get("label") or item.get("name") or item.get("text") or "").strip()
        if not label:
            continue
        area = max(1, (x2 - x1) * (y2 - y1))
        ctype = str(item.get("control_type") or "").strip()
        desc = f"{label} ({ctype})" if ctype else label
        if best is None or area < best[0]:
            best = (area, desc)
    return best[1] if best is not None else None
