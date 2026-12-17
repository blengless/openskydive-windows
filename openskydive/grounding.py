"""Precision grounding layer: local exact-label anchors + zoom-in visual grounder.

Combines the best precision tricks from Opensky and native macOS agents while
preserving OpenSkydive's safety-first architecture:

1. **Local exact-label anchor** (0 ms, 0 model calls):
   Matches a requested target label against unambiguous UI elements exposed by
   the runtime (virtual desktop targets or optional UIA/OCR elements). Accepts
   only a **unique exact normalized match** to avoid ambiguous jumps.
2. **Zoom-in high-res crop + dedicated Grounder** (optional, e.g. local Ollama
   ``qwen3-vl:2b-instruct`` or vLLM/SGLang):
   Given a coarse coordinate from a fast low-res L2 omni model (e.g. 65k px),
   crops a high-resolution window around the coarse point on the native frame,
   sends an ultra-minimal zero-history ``[x, y]`` grounding prompt, and maps
   the normalized ``0..1000`` point back to full-screen pixel coordinates.
   Any timeout or malformed output fails safe to the original action.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import os
import re
from dataclasses import dataclass, replace
from typing import Any

import aiohttp
from PIL import Image

from .actions import Action

logger = logging.getLogger("openskydive.grounding")

_POINT_RE = re.compile(
    r"\[\s*(?:\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)|(\d{1,4})\s*,\s*(\d{1,4}))\s*\]"
    r"|<\s*point\s*>\s*(\d{1,4})\s*[, ]\s*(\d{1,4})\s*<\s*/\s*point\s*>"
    r"|\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)",
    re.I,
)
_GENERIC_LABELS = {
    "",
    "ui element",
    "button",
    "element",
    "target",
    "icon",
    "link",
    "input",
    "field",
    "area",
    "screen",
}


def normalize_target_name(raw: str) -> str:
    """Normalize a UI element label for unambiguous exact matching."""
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", (raw or "").lower()).strip()
    text = re.sub(r"^(?:the|a|an)\s+", "", text)
    text = re.sub(r"\s+(?:button|tab|link|icon|checkbox|field|box|item|menu)$", "", text)
    return text.strip()


def _quoted_targets(text: str) -> list[str]:
    """Extract quoted UI labels without mixing delimiter types (e.g. user's "Save")."""
    patterns = (
        r'"([^"\r\n]{1,120})"',
        "“([^”\r\n]{1,120})”",
        "「([^」\r\n]{1,120})」",
        "『([^』\r\n]{1,120})』",
        "‘([^’\r\n]{1,120})’",
        r"(?<![A-Za-z0-9])'([^'\r\n]{1,120})'(?![A-Za-z0-9])",
    )
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            value = match.group(1).strip()
            if value and value not in found:
                found.append(value)
    return found


def _single_click_target(task: str) -> str:
    """Accept only a short, explicit click request as a missing target label."""
    match = re.fullmatch(
        r"(?:(?:please\s+)?click\s+(?:on\s+)?|(?:请)?(?:点击|单击|点一下)\s*)(.{1,192}?)\s*[.。]?",
        task.strip(), re.IGNORECASE,
    )
    if not match:
        return ""
    target = match[1].strip()
    # GroundCUA-style instructions often describe the element in prose and put
    # the actual visual label in quotes: Click the others labeled "Content".
    # Quoted labels are authoritative and may legitimately contain words like
    # "type", "when", "&" or "|" that would otherwise look like extra clauses.
    quoted = _quoted_targets(target)
    if quoted:
        labels: list[str] = []
        for q in quoted:
            qn = normalize_target_name(q)
            if qn in _GENERIC_LABELS or qn.isdigit():
                continue
            if q not in labels:
                labels.append(q)
        return labels[0] if len(labels) == 1 else ""
    if re.search(
        r"[\r\n,，;；。!?！？&|<>]|\.\s|\b(?:and|or|then|before|after|when|if|unless|until|except|"
        r"instead|without|don't|not|twice|click|drag|press|type)\b|然后|并|接着|之后|接下来|如果|不要|"
        r"再|双击|右键|点击|单击|拖动|两次|或者|否则|\d+\s*(?:[x×]|\s)\s*\d+",
        target, re.IGNORECASE,
    ):
        return ""
    name = normalize_target_name(target)
    if name in _GENERIC_LABELS or name in {"here", "there", "it", "这里", "那里", "按钮", "图标", "它"}:
        return ""
    return "" if name.isdigit() else target


def parse_norm1000_point(content: str) -> tuple[int, int] | None:
    """Extract one normalized ``[x, y]`` coordinate pair in ``0..1000``."""
    points = _POINT_RE.finditer((content or "").strip())
    match = next(points, None)
    if match is None or next(points, None) is not None:
        return None
    x = int(match.group(1) or match.group(3) or match.group(5) or match.group(7))
    y = int(match.group(2) or match.group(4) or match.group(6) or match.group(8))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return (x, y)


def compute_zoom_crop(
    screen_size: tuple[int, int],
    coarse_xy: tuple[int, int] | None,
    *,
    crop_ratio: float = 0.45,
    min_width: int = 480,
    min_height: int = 360,
) -> tuple[int, int, int, int]:
    """Compute a clamped ``(left, top, right, bottom)`` crop around *coarse_xy*."""
    w, h = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
    if coarse_xy is None:
        return (0, 0, w, h)
    cx = max(0, min(w - 1, int(coarse_xy[0])))
    cy = max(0, min(h - 1, int(coarse_xy[1])))
    cw = min(w, max(min_width, int(round(w * crop_ratio))))
    ch = min(h, max(min_height, int(round(h * crop_ratio))))
    left = max(0, min(w - cw, cx - cw // 2))
    top = max(0, min(h - ch, cy - ch // 2))
    return (left, top, left + cw, top + ch)


def map_crop_norm1000_to_screen(
    norm_xy: tuple[int, int],
    crop_box: tuple[int, int, int, int],
    screen_size: tuple[int, int],
) -> tuple[int, int]:
    """Map a normalized ``0..1000`` coordinate inside *crop_box* to full screen pixels."""
    left, top, right, bottom = crop_box
    cw = max(1, right - left)
    ch = max(1, bottom - top)
    w, h = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
    px = left + int(round(norm_xy[0] * max(1, cw - 1) / 1000.0))
    py = top + int(round(norm_xy[1] * max(1, ch - 1) / 1000.0))
    return (max(0, min(w - 1, px)), max(0, min(h - 1, py)))


def _iter_ui_candidates(runtime_metadata: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(runtime_metadata, dict):
        return []
    candidates: list[Any] = []
    for key in ("elements", "targets", "ui_elements"):
        val = runtime_metadata.get(key)
        if isinstance(val, list):
            candidates.extend(val)
    return [item for item in candidates if isinstance(item, dict)]


def _candidate_center(item: dict[str, Any]) -> tuple[int, int] | None:
    try:
        box = item.get("box") or item.get("rect") or item.get("bounds")
        if box is not None:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                return None
            x1, y1, x2, y2 = map(int, box)
            if x2 <= x1 or y2 <= y1:
                return None
            return ((x1 + x2) // 2, (y1 + y2) // 2)
        if "w" in item or "h" in item:
            x, y, w, h = (int(item[k]) for k in ("x", "y", "w", "h"))
            if w <= 0 or h <= 0:
                return None
            return (x + w // 2, y + h // 2)
        return (int(item["x"]), int(item["y"]))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def find_local_anchor(
    target_label: str,
    runtime_metadata: dict[str, Any] | None,
    *,
    allow_disabled: bool = False,
) -> tuple[int, int] | None:
    """Find a unique exact-label UI element center from runtime metadata.

    Accepts ``targets`` or ``elements`` lists where each entry provides a text
    label (``label`` / ``name`` / ``text``) and bounds (``rect`` / ``box`` as
    ``[x1, y1, x2, y2]`` or ``x, y, w, h``). Returns ``None`` when there are 0
    or >1 matches. Explicitly hidden or offscreen elements cannot confirm a
    point. A visible disabled control can still be annotated.
    """
    needle = normalize_target_name(target_label)
    if len(needle) < 2 or needle in _GENERIC_LABELS:
        return None
    candidates = _iter_ui_candidates(runtime_metadata)
    if not candidates:
        return None

    center: tuple[int, int] | None = None
    for item in candidates:
        raw_name = item.get("label") or item.get("name") or item.get("text") or ""
        if normalize_target_name(str(raw_name)) != needle:
            continue
        # A second match is ambiguous even if its geometry is unusable.
        if center is not None:
            return None
        if item.get("hidden") is True or item.get("visible") is False or item.get("offscreen") is True:
            return None
        if not allow_disabled and (item.get("disabled") is True or item.get("enabled") is False):
            return None
        resolved = _candidate_center(item)
        if resolved is None:
            return None
        center = resolved
    return center


def find_fuzzy_anchor(
    target_label: str,
    runtime_metadata: dict[str, Any] | None,
    *,
    near_xy: tuple[int, int] | None = None,
    max_distance_px: int = 240,
    threshold: float = 0.72,
) -> tuple[int, int] | None:
    """Fuzzy label anchor for real UIA/OCR element lists.

    Matches model labels like "the Save button" against OCR/UIA text via
    normalized exact/containment/SequenceMatcher scoring, requiring a unique,
    unambiguous winner near the coarse planner point.
    """
    import difflib

    needle = normalize_target_name(target_label)
    if len(needle) < 2 or needle in _GENERIC_LABELS:
        return None
    candidates = _iter_ui_candidates(runtime_metadata)
    scored: list[tuple[float, tuple[int, int]]] = []
    for item in candidates:
        raw_name = item.get("label") or item.get("name") or item.get("text") or ""
        cand = normalize_target_name(str(raw_name))
        if len(cand) < 2 or cand in _GENERIC_LABELS:
            continue
        if item.get("hidden") is True or item.get("visible") is False or item.get("offscreen") is True:
            continue
        if item.get("disabled") is True or item.get("enabled") is False:
            continue
        center = _candidate_center(item)
        if center is None:
            continue
        if near_xy is not None:
            dx = center[0] - near_xy[0]
            dy = center[1] - near_xy[1]
            if dx * dx + dy * dy > max_distance_px * max_distance_px:
                continue
        if cand == needle:
            score = 1.0
        elif needle in cand or cand in needle:
            # Require meaningful containment (avoid matching "a" inside "save").
            shorter = min(len(needle), len(cand))
            score = 0.92 if shorter >= 3 else 0.0
        else:
            score = difflib.SequenceMatcher(None, needle, cand).ratio()
            # Word-overlap boost for multi-word labels.
            needle_tokens = set(needle.split())
            cand_tokens = set(cand.split())
            if needle_tokens and cand_tokens:
                overlap = len(needle_tokens & cand_tokens) / float(max(len(needle_tokens), len(cand_tokens)))
                score = max(score, 0.65 * overlap + 0.35 * score)
        if score >= threshold:
            scored.append((score, center))
    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score, best_center = scored[0]
    if best_score < 1.0 and len(scored) > 1 and scored[1][0] >= best_score - 0.03 and scored[1][1] != best_center:
        return None
    if best_score >= 1.0 and sum(1 for sc, _ in scored if sc >= 1.0) > 1:
        # Ambiguous duplicate labels: only accept if all exact hits resolve to the
        # same element center.
        exact_centers = {center for sc, center in scored if sc >= 1.0}
        if len(exact_centers) > 1:
            return None
    return best_center


@dataclass
class RefinementResult:
    action: Action
    refined: bool = False
    source: str = ""
    original_xy: tuple[int, int] | None = None
    refined_xy: tuple[int, int] | None = None
    crop_box: tuple[int, int, int, int] | None = None


def _encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_grounder_image_b64(img: Image.Image) -> tuple[str, str]:
    """Encode a zoom crop for the grounder: JPEG q85 is 5-10x smaller/faster than PNG
    and keeps small UI text legible for Qwen3-VL/UI-TARS grounding models."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")


def _grounding_prompt(target: str) -> str:
    return (
        f"Point to the center of the {target} in this screenshot. "
        "Return only one [x,y] pair, normalized from 0 to 1000 with origin at the top left. "
        "No explanation or markdown."
    )


def _default_timeout_s(base_url: str) -> float:
    if base_url != "local://holo":
        return 8.0
    # The first request also loads the 4B base and merges its LoRA on CPU.
    default = 90.0 if os.getenv("OPENSKYDIVE_HOLO_ADAPTER", "").strip() else 8.0
    value = os.getenv("OPENSKYDIVE_HOLO_TIMEOUT_S", "").strip()
    if value:
        try:
            seconds = float(value)
            if math.isfinite(seconds) and seconds > 0:
                return seconds
        except ValueError:
            pass
        logger.warning("Invalid OPENSKYDIVE_HOLO_TIMEOUT_S, using %gs", default)
    return default


class GroundingRefiner:
    """Precision coordinate refiner combining local anchors and an optional visual grounder."""

    def __init__(
        self,
        *,
        anchor_enabled: bool = True,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        zoom_crop: bool = True,
        offload_embeddings: bool = False,
        prefill_graph: bool = False,
        holo_max_pixels: int | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.anchor_enabled = bool(anchor_enabled)
        self.base_url = (base_url or "").strip().rstrip("/")
        self.model = (model or "").strip()
        self.api_key = (api_key or "").strip()
        self.zoom_crop = bool(zoom_crop)
        self.offload_embeddings = bool(offload_embeddings)
        self.prefill_graph = bool(prefill_graph)
        if holo_max_pixels is None:
            holo_max_pixels = int(os.environ.get("OPENSKYDIVE_HOLO_MAX_PIXELS", "2097152") or "2097152")
        self.holo_max_pixels = max(65536, int(holo_max_pixels))
        if timeout_s is None:
            timeout_s = _default_timeout_s(self.base_url)
        self.timeout_s = max(1.0, float(timeout_s))
        self._session: aiohttp.ClientSession | None = None
        self._holo: Any = None

    @property
    def has_remote_grounder(self) -> bool:
        return bool(self.base_url and self.model and not self.base_url.startswith("local://"))

    @property
    def has_visual_grounder(self) -> bool:
        return self.has_remote_grounder or (self.base_url == "local://holo" and bool(self.model))

    async def aclose(self) -> None:
        self._holo = None
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()

    def _target_label_for(self, action: Action) -> str:
        raw = action.label or (action.text if action.type == "annotate" else "") or ""
        raw = raw.strip()
        return raw if normalize_target_name(raw) not in _GENERIC_LABELS else ""

    async def refine(
        self,
        action: Action,
        *,
        screen: Image.Image | None,
        screen_size: tuple[int, int],
        runtime_metadata: dict[str, Any] | None = None,
        first_click_task: str = "",
    ) -> RefinementResult:
        """Refine pointer/annotation coordinates when a clean anchor or grounder is available."""
        if action.type not in {"click", "double_click", "right_click", "annotate"}:
            return RefinementResult(action=action)
        if action.type == "annotate" and action.shape == "arrow":
            return RefinementResult(action=action)
        target = self._target_label_for(action)
        from_task = False
        task_target = _single_click_target(first_click_task) if first_click_task else ""
        if task_target and self.base_url == "local://holo" and action.type in {"click", "double_click", "right_click"}:
            # Explicit "click <target>" instructions are more reliable than a
            # small policy's generated label, which can drift on cluttered real desktops.
            target = task_target
            from_task = True
        elif not target and self.base_url == "local://holo" and action.type == "click" and task_target:
            target = task_target
            from_task = True
        if not target:
            return RefinementResult(action=action)

        orig_xy = (action.x, action.y) if action.x is not None and action.y is not None else None

        # 1) Fast local exact-label anchor (zero latency, zero model calls).
        # Safe for annotate by default; for clicks only nudge if within a tight
        # neighborhood or when no coordinate was supplied.
        if self.anchor_enabled and not from_task:
            anchor = find_local_anchor(target, runtime_metadata, allow_disabled=action.type == "annotate")
            if anchor is not None and 0 <= anchor[0] < screen_size[0] and 0 <= anchor[1] < screen_size[1]:
                if anchor == orig_xy:
                    # The local match already confirms this click. Do not let
                    # another model move it or spend a round trip on it.
                    return RefinementResult(action=action)
                allow = action.type == "annotate" or orig_xy is None
                if not allow and orig_xy is not None:
                    dx = anchor[0] - orig_xy[0]
                    dy = anchor[1] - orig_xy[1]
                    # Only apply click anchor when within 140px of the planner's intent.
                    allow = (dx * dx + dy * dy) <= (140 * 140)
                if allow:
                    updated = replace(action, x=anchor[0], y=anchor[1])
                    return RefinementResult(
                        action=updated,
                        refined=True,
                        source="local_anchor",
                        original_xy=orig_xy,
                        refined_xy=anchor,
                    )
            # 1b) Fuzzy UIA/OCR label anchor (unique best match near the coarse point).
            fuzzy = find_fuzzy_anchor(
                target,
                runtime_metadata,
                near_xy=orig_xy,
                max_distance_px=240,
            )
            if fuzzy is not None and 0 <= fuzzy[0] < screen_size[0] and 0 <= fuzzy[1] < screen_size[1]:
                if fuzzy != orig_xy:
                    updated = replace(action, x=fuzzy[0], y=fuzzy[1])
                    return RefinementResult(
                        action=updated,
                        refined=True,
                        source="local_anchor_fuzzy",
                        original_xy=orig_xy,
                        refined_xy=fuzzy,
                    )

        # 2) Optional high-res zoom-in visual grounder (e.g. Ollama qwen3-vl:2b-instruct).
        if not self.has_visual_grounder or screen is None:
            return RefinementResult(action=action)

        img_w, img_h = screen.size
        if img_w <= 0 or img_h <= 0:
            return RefinementResult(action=action)
        coarse_on_img: tuple[int, int] | None = None
        if orig_xy is not None:
            sx, sy = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
            coarse_on_img = (
                int(round(orig_xy[0] * (img_w - 1) / max(1, sx - 1))),
                int(round(orig_xy[1] * (img_h - 1) / max(1, sy - 1))),
            )

        crop_box = (
            compute_zoom_crop((img_w, img_h), coarse_on_img)
            if (self.zoom_crop and coarse_on_img is not None)
            else (0, 0, img_w, img_h)
        )
        crop_img = screen.crop(crop_box)
        norm_pt = await self._query_grounder(crop_img, target)
        if norm_pt is None:
            return RefinementResult(action=action)

        # Map crop-normalized coordinates -> image pixels -> native screen pixels.
        if self.base_url == "local://holo":
            from .holo_grounding import location_pixels

            x, y = location_pixels(norm_pt, crop_img.size)
            img_pt = (crop_box[0] + x, crop_box[1] + y)
        else:
            img_pt = map_crop_norm1000_to_screen(norm_pt, crop_box, (img_w, img_h))
        sx, sy = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
        final_x = int(round(img_pt[0] * max(1, sx - 1) / max(1, img_w - 1)))
        final_y = int(round(img_pt[1] * max(1, sy - 1) / max(1, img_h - 1)))
        final_xy = (max(0, min(sx - 1, final_x)), max(0, min(sy - 1, final_y)))
        if final_xy == orig_xy:
            return RefinementResult(action=action)
        updated = replace(action, x=final_xy[0], y=final_xy[1], label=target if from_task else action.label)
        return RefinementResult(
            action=updated,
            refined=True,
            source="zoom_grounder" if crop_box != (0, 0, img_w, img_h) else "full_grounder",
            original_xy=orig_xy,
            refined_xy=final_xy,
            crop_box=crop_box,
        )

    async def _query_grounder(self, img: Image.Image, target: str) -> tuple[int, int] | None:
        if self.base_url == "local://holo":
            try:
                if self._holo is None:
                    from .holo_grounding import HoloLocator

                    self._holo = HoloLocator(
                        self.model, offload_embeddings=self.offload_embeddings,
                        prefill_graph=self.prefill_graph, image_max_pixels=self.holo_max_pixels,
                    )
                return await asyncio.wait_for(
                    asyncio.to_thread(self._holo.locate, img, target), timeout=self.timeout_s
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Local Holo refinement timed out after %gs, keeping the original coordinates. "
                    "Increase OPENSKYDIVE_HOLO_TIMEOUT_S to allow for model loading and inference.",
                    self.timeout_s,
                )
                return None
            except Exception as exc:  # Local inference cannot fall through to the HTTP backend.
                logger.warning("Local Holo refinement unavailable (%s)", type(exc).__name__)
                return None
        prompt = _grounding_prompt(target)
        mime, image_b64 = _encode_grounder_image_b64(img)
        base = self.base_url
        is_ollama = base.endswith("/api/chat") or ":11434" in base and not base.endswith("/v1")
        if is_ollama:
            url = base if base.endswith("/api/chat") else base + "/api/chat"
            payload: dict[str, Any] = {
                "model": self.model,
                "stream": False,
                "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
                "options": {"temperature": 0, "num_predict": 24},
            }
        else:
            url = base if base.endswith("/chat/completions") else (base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions")
            payload = {
                "model": self.model,
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 24,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout_s))
            async with self._session.post(url, headers=headers, json=payload) as resp:
                if resp.status >= 400:
                    logger.debug("grounder HTTP %s for target %r", resp.status, target)
                    return None
                data = await resp.json(content_type=None)
        except Exception:  # noqa: BLE001
            logger.debug("grounder request failed for target %r", target, exc_info=True)
            return None

        if not isinstance(data, dict):
            return None
        if is_ollama:
            message = data.get("message")
        else:
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                return None
            message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            return None
        return parse_norm1000_point(content)
