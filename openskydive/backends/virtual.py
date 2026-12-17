"""A deterministic virtual desktop for demos, tests and CI.

Everything is rendered with Pillow into a 1280×800 frame: wallpaper, launcher
icons, a taskbar and five simplified apps (Notes, Files, Messages, Photos and a
Browser showing the OpenSkydive GitHub repo page with a Star button).
Actions really mutate simulated state, and some buttons are registered as
sensitive targets so the safety layer can pause for confirmation.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from ..actions import Action
from .base import ActionResult, Runtime

W, H = 1280, 800
TASKBAR_H = 56
WIN_X, WIN_Y, WIN_W, WIN_H = 230, 96, 820, 560
WIN_R = WIN_X + WIN_W
WIN_B = WIN_Y + WIN_H
SIDEBAR_W = 190

APPS = ["notes", "files", "messages", "photos", "browser"]
INITIAL_FILES = ("roadmap.md", "expenses.csv", "photo.png", "notes.txt")
APP_TITLES = {"notes": "Notes", "files": "Files", "messages": "Messages", "photos": "Photos", "browser": "Browser"}
APP_COLORS = {
    "notes": (245, 158, 11),
    "files": (59, 130, 246),
    "messages": (16, 185, 129),
    "photos": (139, 92, 246),
    "browser": (14, 165, 233),
}

# Palette
INK = (8, 13, 24)
PANEL = (17, 24, 39)
PANEL_ALT = (23, 33, 52)
BORDER = (51, 65, 85)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
DIM = (100, 116, 139)
ACCENT = (45, 212, 191)
VIOLET = (139, 92, 246)
DANGER = (244, 63, 94)
AMBER = (251, 191, 36)

_FONT_PATHS = {
    "han": [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ],
    "regular": [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/SFNS.ttf",
    ],
    "bold": [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "mono": [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ],
}


@lru_cache(maxsize=96)
def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_PATHS.get(weight, _FONT_PATHS["regular"]):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    if weight == "han":
        return font(size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _text_font(text: str, size: int, weight: str = "regular"):
    # Pillow does not perform OS font fallback. Pick the face before measuring
    # or wrapping so different Chinese inputs are distinguishable in screenshots.
    if re.search(r"[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff01-\uff60]", text):
        weight = "han"
    return font(size, weight)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: float) -> list[str]:
    """Wrap text (space-separated or CJK) to max_width pixels."""
    lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        has_space = " " in para
        tokens = para.split(" ") if has_space else list(para)
        sep = " " if has_space else ""
        cur = ""
        for tok in tokens:
            trial = f"{cur}{sep}{tok}" if cur else tok
            if draw.textlength(trial, font=fnt) <= max_width:
                cur = trial
                continue
            if cur:
                lines.append(cur)
            while draw.textlength(tok, font=fnt) > max_width and len(tok) > 1:
                cut = len(tok) - 1
                while cut > 1 and draw.textlength(tok[:cut], font=fnt) > max_width:
                    cut -= 1
                lines.append(tok[:cut])
                tok = tok[cut:]
            cur = tok
        if cur:
            lines.append(cur)
    return lines


def truncate(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: float) -> str:
    if draw.textlength(text, font=fnt) <= max_width:
        return text
    while text and draw.textlength(text + "…", font=fnt) > max_width:
        text = text[:-1]
    return text + "…"


@lru_cache(maxsize=4)
def _wallpaper() -> Image.Image:
    base = Image.new("RGB", (W, H), (8, 13, 24))
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((-260, -320, 640, 440), fill=(14, 116, 144))
    gd.ellipse((820, 360, 1560, 1080), fill=(76, 29, 149))
    gd.ellipse((360, 560, 900, 1040), fill=(8, 47, 73))
    gd.ellipse((160, 300, 560, 700), fill=(15, 23, 42))
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    base = ImageChops.add(base, glow)
    # subtle dot grid
    d = ImageDraw.Draw(base)
    for x in range(0, W, 48):
        for y in range(0, H, 48):
            d.point((x, y), fill=(36, 48, 68))
    # faint watermark
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.text((W // 2, 44), "OpenSkydive", font=font(44, "bold"), fill=(148, 163, 184, 46), anchor="mm")
    od.text((W // 2, 80), "VIRTUAL DEMO DESKTOP", font=font(12, "bold"), fill=(148, 163, 184, 50), anchor="mm")
    base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    return base


@lru_cache(maxsize=4)
def _photo_image(w: int, h: int) -> Image.Image:
    """A stylised golden-hour landscape (the 'Photos' app content)."""
    img = Image.new("RGB", (w, h), (15, 23, 42))
    px = img.load()
    top = (30, 27, 75)
    mid = (190, 82, 70)
    hor = (251, 191, 36)
    horizon = int(h * 0.58)
    for y in range(h):
        if y < horizon:
            t = y / max(1, horizon)
            if t < 0.6:
                k = t / 0.6
                c = tuple(int(top[i] + (mid[i] - top[i]) * k) for i in range(3))
            else:
                k = (t - 0.6) / 0.4
                c = tuple(int(mid[i] + (hor[i] - mid[i]) * k) for i in range(3))
        else:
            k = (y - horizon) / max(1, h - horizon)
            c = (int(24 + 10 * (1 - k)), int(32 + 20 * (1 - k)), int(58 + 28 * (1 - k)))
        for x in range(w):
            px[x, y] = c
    d = ImageDraw.Draw(img, "RGBA")
    sun_x, sun_y = int(w * 0.7), int(h * 0.34)
    for r, a in [(150, 28), (105, 46), (72, 90), (46, 255)]:
        d.ellipse((sun_x - r, sun_y - r, sun_x + r, sun_y + r), fill=(253, 224, 71, a))
    # mountains
    d.polygon([(0, horizon), (int(w * 0.16), int(h * 0.42)), (int(w * 0.3), horizon)], fill=(30, 27, 75, 255))
    d.polygon([(int(w * 0.18), horizon), (int(w * 0.42), int(h * 0.3)), (int(w * 0.68), horizon)], fill=(49, 46, 129, 255))
    d.polygon([(int(w * 0.55), horizon), (int(w * 0.78), int(h * 0.4)), (w, horizon)], fill=(30, 27, 75, 255))
    # lake reflection
    d.rectangle((0, horizon, w, h), fill=(17, 24, 39, 150))
    for i in range(7):
        yy = horizon + 18 + i * 20
        half = 90 - i * 10
        d.line((sun_x - half, yy, sun_x + half, yy), fill=(251, 191, 36, 70 - i * 8), width=4)
    # little boat + birds
    d.polygon([(int(w * 0.22), int(h * 0.76)), (int(w * 0.33), int(h * 0.76)), (int(w * 0.31), int(h * 0.8)), (int(w * 0.24), int(h * 0.8))], fill=(15, 23, 42, 255))
    d.line((int(w * 0.275), int(h * 0.76), int(w * 0.275), int(h * 0.67)), fill=(15, 23, 42, 255), width=3)
    d.polygon([(int(w * 0.28), int(h * 0.67)), (int(w * 0.28), int(h * 0.75)), (int(w * 0.33), int(h * 0.75))], fill=(241, 245, 249, 230))
    for bx, by in [(0.12, 0.22), (0.16, 0.18), (0.2, 0.23)]:
        x, y = int(w * bx), int(h * by)
        d.arc((x - 12, y - 6, x, y + 6), 200, 340, fill=(226, 232, 240, 220), width=2)
        d.arc((x, y - 6, x + 12, y + 6), 200, 340, fill=(226, 232, 240, 220), width=2)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=16, outline=(71, 85, 105), width=1)
    return img


@dataclass
class VirtualDesktop:
    """Simulated desktop state + state transitions."""

    active_app: str | None = None
    focus: str | None = None
    notes_text: str = ""
    files: list[str] = field(default_factory=lambda: list(INITIAL_FILES))
    selected_file: str | None = None
    messages: list[str] = field(default_factory=list)
    draft: str = ""
    shared: bool = False
    starred: bool = False
    stars: int = 1284
    annotations: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._photo = None

    # ------------------------------------------------------------------ layout
    @staticmethod
    def icon_rect(i: int) -> tuple[int, int, int, int]:
        top = 92 + i * 104
        return (44, top, 108, top + 64)

    @staticmethod
    def taskbar_icon_rect(i: int) -> tuple[int, int, int, int]:
        cx = 532 + i * 72
        cy = H - 28
        return (cx - 18, cy - 18, cx + 18, cy + 18)

    @staticmethod
    def compose_rect() -> tuple[int, int, int, int]:
        return (WIN_X + 22, WIN_B - 72, WIN_R - 164, WIN_B - 22)

    @staticmethod
    def send_rect() -> tuple[int, int, int, int]:
        return (WIN_R - 150, WIN_B - 72, WIN_R - 22, WIN_B - 22)

    @staticmethod
    def delete_rect() -> tuple[int, int, int, int]:
        return (WIN_R - 140, WIN_Y + 54, WIN_R - 24, WIN_Y + 90)

    @staticmethod
    def share_rect() -> tuple[int, int, int, int]:
        return (WIN_R - 136, WIN_B - 62, WIN_R - 24, WIN_B - 18)

    @staticmethod
    def editor_rect() -> tuple[int, int, int, int]:
        return (WIN_X + SIDEBAR_W + 10, WIN_Y + 130, WIN_R - 20, WIN_B - 16)

    @staticmethod
    def star_rect() -> tuple[int, int, int, int]:
        return (WIN_R - 196, WIN_Y + 112, WIN_R - 24, WIN_Y + 156)

    @staticmethod
    def files_row_rect(i: int) -> tuple[int, int, int, int]:
        top = WIN_Y + 116 + i * 54
        return (WIN_X + 16, top, WIN_R - 16, top + 48)

    def layout_targets(self) -> dict[str, Any]:
        """Semantic target coordinates for planners and documentation."""
        targets: dict[str, Any] = {}
        for i, app in enumerate(APPS):
            x0, y0, x1, y1 = self.icon_rect(i)
            targets[f"icon:{app}"] = ((x0 + x1) // 2, (y0 + y1) // 2)
            tx0, ty0, tx1, ty1 = self.taskbar_icon_rect(i)
            targets[f"taskbar:{app}"] = ((tx0 + tx1) // 2, (ty0 + ty1) // 2)
        ex0, ey0, ex1, ey1 = self.editor_rect()
        targets["notes:editor"] = ((ex0 + ex1) // 2, (ey0 + ey1) // 2)
        cx0, cy0, cx1, cy1 = self.compose_rect()
        targets["messages:compose"] = ((cx0 + cx1) // 2, (cy0 + cy1) // 2)
        sx0, sy0, sx1, sy1 = self.send_rect()
        targets["messages:send"] = ((sx0 + sx1) // 2, (sy0 + sy1) // 2)
        dx0, dy0, dx1, dy1 = self.delete_rect()
        targets["files:delete"] = ((dx0 + dx1) // 2, (dy0 + dy1) // 2)
        px0, py0, px1, py1 = self.share_rect()
        targets["photos:share"] = ((px0 + px1) // 2, (py0 + py1) // 2)
        targets["photos:sun"] = self._sun_center()
        gx0, gy0, gx1, gy1 = self.star_rect()
        targets["github:star"] = ((gx0 + gx1) // 2, (gy0 + gy1) // 2)
        targets["files:rows_x"] = (WIN_X + WIN_R) // 2
        targets["files:rows_y0"] = WIN_Y + 116 + 24
        targets["files:row_h"] = 54
        rows = {}
        for i, name in enumerate(self.files):
            rx0, ry0, rx1, ry1 = self.files_row_rect(i)
            rows[name] = ((rx0 + rx1) // 2, (ry0 + ry1) // 2)
        targets["files:rows"] = rows
        return targets

    @staticmethod
    def _photo_rect() -> tuple[int, int, int, int]:
        return (WIN_X + 30, WIN_Y + 68, WIN_R - 30, WIN_B - 76)

    def _sun_center(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self._photo_rect()
        return (x0 + int((x1 - x0) * 0.7), y0 + int((y1 - y0) * 0.34))

    def metadata(self) -> dict[str, Any]:
        return {
            "mode": "virtual",
            "active_app": self.active_app,
            "focus": self.focus,
            "notes_text": self.notes_text,
            "files": list(self.files),
            "selected_file": self.selected_file,
            "messages": list(self.messages),
            "draft": self.draft,
            "shared": self.shared,
            "starred": self.starred,
            "stars": self.stars,
            "targets": self.layout_targets(),
        }

    # ----------------------------------------------------------------- hit test
    @staticmethod
    def _inside(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
        x0, y0, x1, y1 = rect
        return x0 <= x <= x1 and y0 <= y <= y1

    def _hit(self, x: int, y: int) -> tuple[str, str, str | None]:
        """Return (kind, payload, sensitive_context) for a screen point."""
        app = self.active_app
        if app:
            # close button
            if self._inside(x, y, (WIN_X + 6, WIN_Y + 6, WIN_X + 40, WIN_Y + 40)):
                return ("close", app, None)
            if self._inside(x, y, (WIN_X, WIN_Y, WIN_R, WIN_B)):
                if app == "notes":
                    if self._inside(x, y, self.editor_rect()):
                        return ("notes_editor", app, None)
                    return ("window", app, None)
                if app == "files":
                    if self._inside(x, y, self.delete_rect()):
                        target = self.selected_file or "no file selected"
                        return ("files_delete", app, f"Files: Delete button for {target} (permanently deletes the file)")
                    for i, name in enumerate(self.files):
                        if self._inside(x, y, self.files_row_rect(i)):
                            return ("file_row", name, None)
                    return ("window", app, None)
                if app == "messages":
                    if self._inside(x, y, self.send_rect()):
                        return ("messages_send", app, "Messages: Send button (sends a message to Skydive Team)")
                    if self._inside(x, y, self.compose_rect()):
                        return ("messages_compose", app, None)
                    return ("window", app, None)
                if app == "photos":
                    if self._inside(x, y, self.share_rect()):
                        return ("photos_share", app, "Photos: Share button (shares the photo externally)")
                    return ("window", app, None)
                if app == "browser":
                    if self._inside(x, y, self.star_rect()):
                        return (
                            "github_star",
                            app,
                            f"GitHub: Star button for wr-web/openskydive ({self.stars:,} stars — stars the repository publicly)",
                        )
                    return ("window", app, None)
        for i, app_name in enumerate(APPS):
            if self._inside(x, y, self.taskbar_icon_rect(i)):
                return ("open", app_name, None)
        for i, app_name in enumerate(APPS):
            if self._inside(x, y, self.icon_rect(i)):
                return ("open", app_name, None)
        return ("desktop", "", None)

    def describe_point(self, x: int, y: int) -> str | None:
        _, _, ctx = self._hit(x, y)
        return ctx

    # --------------------------------------------------------------- mutations
    def open_app(self, app: str) -> None:
        if app not in APPS:
            return
        self.active_app = app
        if app == "notes":
            self.focus = "notes:editor"
        elif app == "messages":
            self.focus = None
        elif app == "files":
            self.focus = None
        else:
            self.focus = None
        self.annotations = [a for a in self.annotations if a.get("app") == "photos" and app == "photos"]

    def close_app(self) -> None:
        self.active_app = None
        self.focus = None

    def click(self, x: int, y: int) -> ActionResult:
        kind, payload, _ = self._hit(x, y)
        if kind == "open":
            self.open_app(payload)
            return ActionResult(True, f"Opened {APP_TITLES[payload]}.")
        if kind == "close":
            self.close_app()
            return ActionResult(True, "Closed the window.")
        if kind == "notes_editor":
            self.focus = "notes:editor"
            return ActionResult(True, "Focused the note editor.")
        if kind == "file_row":
            self.selected_file = payload
            return ActionResult(True, f"Selected {payload}.")
        if kind == "files_delete":
            if not self.selected_file:
                return ActionResult(False, "No file is selected.")
            target = self.selected_file
            if target in self.files:
                self.files.remove(target)
            self.selected_file = None
            return ActionResult(True, f"Permanently deleted {target}.")
        if kind == "messages_compose":
            self.focus = "messages:compose"
            return ActionResult(True, "Focused the message box.")
        if kind == "messages_send":
            if not self.draft.strip():
                return ActionResult(False, "The message box is empty.")
            sent = self.draft.strip()
            self.messages.append(sent)
            self.draft = ""
            return ActionResult(True, f'Sent message to Skydive Team: "{sent}"')
        if kind == "photos_share":
            self.shared = True
            return ActionResult(True, "Photo shared (simulated).")
        if kind == "github_star":
            if self.starred:
                return ActionResult(True, f"Already starred wr-web/openskydive ({self.stars:,} stars).")
            self.starred = True
            self.stars += 1
            return ActionResult(True, f"Starred wr-web/openskydive on GitHub ({self.stars:,} stars).")
        if kind == "window":
            if payload == "messages":
                self.focus = None
            return ActionResult(True, f"Clicked inside {APP_TITLES.get(payload, payload)}.")
        return ActionResult(True, "Clicked the desktop.")

    def type_text(self, text: str) -> ActionResult:
        if not text:
            return ActionResult(True, "Nothing to type.")
        if self.focus == "notes:editor":
            self.notes_text += text
            return ActionResult(True, f"Typed {len(text)} characters into Notes.")
        if self.focus == "messages:compose":
            self.draft += text
            return ActionResult(True, f"Typed {len(text)} characters into the message.")
        return ActionResult(False, "No text field is focused — click a text field first.")

    def press_key(self, combo: str) -> ActionResult:
        key = combo.strip().lower()
        if key in {"backspace", "bksp"}:
            if self.focus == "notes:editor":
                self.notes_text = self.notes_text[:-1]
                return ActionResult(True, "Deleted one character in Notes.")
            if self.focus == "messages:compose":
                self.draft = self.draft[:-1]
                return ActionResult(True, "Deleted one character in the message.")
            return ActionResult(False, "No text field is focused.")
        if key in {"enter", "return"}:
            if self.focus == "notes:editor":
                self.notes_text += "\n"
                return ActionResult(True, "Inserted a new line in Notes.")
            if self.focus == "messages:compose":
                self.draft += "\n"
                return ActionResult(True, "Inserted a new line in the message.")
            return ActionResult(True, "Pressed Enter.")
        if key in {"esc", "escape"}:
            self.clear_annotations()
            return ActionResult(True, "Cleared annotations.")
        return ActionResult(True, f"Pressed {combo} (no further effect in demo apps).")

    def add_annotation(self, action: Action, ttl_ms: int, default_ttl: int) -> ActionResult:
        ttl = action.ttl_ms or default_ttl
        self.annotations.append(
            {
                "shape": action.shape,
                "x": action.x,
                "y": action.y,
                "to_x": action.to_x,
                "to_y": action.to_y,
                "text": action.text,
                "label": action.label,
                "expires_at": time.time() + ttl / 1000.0,
                "app": self.active_app,
            }
        )
        return ActionResult(True, f"Added {action.shape} annotation.")

    def clear_annotations(self) -> None:
        self.annotations.clear()

    # ---------------------------------------------------------------- rendering
    def render(self) -> Image.Image:
        now = time.time()
        self.annotations = [a for a in self.annotations if a.get("expires_at", 0) > now]
        img = _wallpaper().copy()
        d = ImageDraw.Draw(img)
        self._draw_desktop_icons(d)
        if self.active_app:
            self._draw_window(img, d)
        self._draw_taskbar(img, d)
        # Annotations are rendered by the console overlay (and the desktop overlay
        # in real mode) so they animate/fade in one place without being baked in.
        return img

    def _draw_desktop_icons(self, d: ImageDraw.ImageDraw) -> None:
        for i, app in enumerate(APPS):
            x0, y0, x1, y1 = self.icon_rect(i)
            color = APP_COLORS[app]
            d.rounded_rectangle((x0, y0 + 2, x1, y1 + 2), radius=16, fill=(4, 8, 16))
            d.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=color)
            self._draw_app_glyph(d, app, (x0 + x1) // 2, (y0 + y1) // 2, 30, (15, 23, 42))
            label_f = font(13, "bold")
            d.text(((x0 + x1) // 2, y1 + 17), APP_TITLES[app], font=label_f, fill=TEXT, anchor="mm")

    def _draw_app_glyph(self, d: ImageDraw.ImageDraw, app: str, cx: int, cy: int, s: int, ink) -> None:
        if app == "notes":
            for i in range(3):
                yy = cy - s // 2 + 6 + i * ((s - 12) // 2)
                d.rounded_rectangle((cx - s // 2, yy, cx + s // 2 - 4, yy + 3), radius=2, fill=ink)
        elif app == "files":
            d.rounded_rectangle((cx - s // 2, cy - s // 2 + 4, cx + s // 2, cy + s // 2), radius=4, fill=ink)
            d.rounded_rectangle((cx - s // 2, cy - s // 2, cx - 2, cy - s // 2 + 10), radius=3, fill=ink)
        elif app == "messages":
            d.rounded_rectangle((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2 - 6), radius=8, fill=ink)
            d.polygon([(cx - s // 4, cy + s // 2 - 8), (cx - s // 2 + 2, cy + s // 2), (cx - 2, cy + s // 2 - 8)], fill=ink)
        elif app == "photos":
            d.rectangle((cx - s // 2 + 4, cy - s // 2 + 4, cx + s // 2 - 4, cy + s // 2 - 4), outline=ink, width=3)
            d.polygon([(cx - s // 2 + 6, cy + s // 2 - 7), (cx - 2, cy - 2), (cx + s // 4, cy + 4), (cx + s // 2 - 6, cy - 1), (cx + s // 2 - 6, cy + s // 2 - 7)], fill=ink)
            d.ellipse((cx + 2, cy - s // 2 + 7, cx + 10, cy - s // 2 + 15), fill=ink)
        elif app == "browser":
            r = s // 2
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=ink, width=3)
            d.line((cx - r, cy, cx + r, cy), fill=ink, width=2)
            d.ellipse((cx - r // 2, cy - r, cx + r // 2, cy + r), outline=ink, width=2)

    def _draw_window(self, img: Image.Image, d: ImageDraw.ImageDraw) -> None:
        app = self.active_app
        assert app is not None
        # shadow
        d.rounded_rectangle((WIN_X + 10, WIN_Y + 14, WIN_R + 10, WIN_B + 14), radius=20, fill=(2, 5, 12))
        d.rounded_rectangle((WIN_X, WIN_Y, WIN_R, WIN_B), radius=18, fill=PANEL)
        d.rounded_rectangle((WIN_X, WIN_Y, WIN_R, WIN_Y + 62), radius=18, fill=PANEL_ALT)
        d.rectangle((WIN_X, WIN_Y + 42, WIN_R, WIN_Y + 62), fill=PANEL_ALT)
        d.rounded_rectangle((WIN_X, WIN_Y, WIN_R, WIN_B), radius=18, outline=BORDER, width=1)
        # traffic lights
        for i, c in enumerate([(244, 63, 94), (245, 158, 11), (34, 197, 94)]):
            cx = WIN_X + 22 + i * 20
            cy = WIN_Y + 22
            d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=c)
        d.text(((WIN_X + WIN_R) // 2, WIN_Y + 22), APP_TITLES[app], font=font(15, "bold"), fill=TEXT, anchor="mm")
        if app == "notes":
            self._draw_notes(d)
        elif app == "files":
            self._draw_files(d)
        elif app == "messages":
            self._draw_messages(d)
        elif app == "photos":
            self._draw_photos(img, d)
        elif app == "browser":
            self._draw_browser(d)

    def _draw_notes(self, d: ImageDraw.ImageDraw) -> None:
        sx1 = WIN_X + SIDEBAR_W
        d.rounded_rectangle((WIN_X + 1, WIN_Y + 44, sx1, WIN_B - 1), radius=0, fill=PANEL_ALT, corners=(False, False, False, True))
        d.line((sx1, WIN_Y + 44, sx1, WIN_B), fill=BORDER, width=1)
        d.text((WIN_X + 20, WIN_Y + 70), "Notes", font=font(20, "bold"), fill=TEXT)
        docs = [("Skydive notes", True), ("Ideas", False), ("Scratchpad", False)]
        for i, (name, active) in enumerate(docs):
            y = WIN_Y + 112 + i * 40
            if active:
                d.rounded_rectangle((WIN_X + 12, y - 4, sx1 - 12, y + 30), radius=8, fill=(30, 58, 83))
            d.text((WIN_X + 24, y + 2), name, font=font(14, "bold" if active else "regular"), fill=TEXT if active else MUTED)
        ex = sx1 + 32
        d.text((ex, WIN_Y + 66), "Skydive notes", font=font(26, "bold"), fill=TEXT)
        d.text((ex, WIN_Y + 104), "Today · OpenSkydive demo", font=font(12), fill=DIM)
        d.line((sx1 + 24, WIN_Y + 128, WIN_R - 24, WIN_Y + 128), fill=BORDER, width=1)
        body_f = _text_font(self.notes_text, 17)
        max_w = WIN_R - 24 - ex
        lines = wrap_text(d, self.notes_text, body_f, max_w) if self.notes_text else []
        y = WIN_Y + 148
        if not lines:
            d.text((ex, y), "Start typing — ask the agent to write a note.", font=body_f, fill=DIM)
        else:
            for line in lines:
                if y > WIN_B - 30:
                    break
                d.text((ex, y), line, font=body_f, fill=TEXT)
                y += 27
            # caret
            if lines:
                last = lines[min(len(lines) - 1, max(0, (WIN_B - 30 - (WIN_Y + 148)) // 27))]
                if y <= WIN_B - 30:
                    lw = d.textlength(last, font=body_f) if last else 0
                    d.rectangle((ex + lw + 2, y - 20, ex + lw + 4, y + 4), fill=ACCENT)

    def _draw_files(self, d: ImageDraw.ImageDraw) -> None:
        d.text((WIN_X + 24, WIN_Y + 62), "/Users/demo/Documents", font=font(15, "bold"), fill=TEXT)
        btn = self.delete_rect()
        active = self.selected_file is not None
        d.rounded_rectangle(btn, radius=9, fill=(220, 38, 38) if active else (68, 33, 45), outline=(248, 113, 113) if active else BORDER, width=1)
        d.text(((btn[0] + btn[2]) // 2, (btn[1] + btn[3]) // 2), "Delete", font=font(13, "bold"), fill=(255, 255, 255) if active else (148, 113, 123), anchor="mm")
        d.text((WIN_X + 28, WIN_Y + 100), "NAME", font=font(10, "bold"), fill=DIM)
        d.text((WIN_R - 100, WIN_Y + 100), "SIZE", font=font(10, "bold"), fill=DIM, anchor="ra")
        if not self.files:
            d.text(((WIN_X + WIN_R) // 2, WIN_Y + 280), "This folder is empty", font=font(16), fill=DIM, anchor="mm")
            return
        sizes = {"roadmap.md": "2 KB", "expenses.csv": "8 KB", "photo.png": "1.2 MB", "notes.txt": "3 KB"}
        for i, name in enumerate(self.files):
            rect = self.files_row_rect(i)
            sel = name == self.selected_file
            d.rounded_rectangle(rect, radius=10, fill=(30, 58, 83) if sel else PANEL_ALT, outline=ACCENT if sel else None, width=1)
            ix0, iy0 = rect[0] + 14, rect[1] + 10
            d.rounded_rectangle((ix0, iy0, ix0 + 26, iy0 + 28), radius=6, fill=(59, 130, 246))
            d.text((ix0 + 13, iy0 + 14), "F", font=font(13, "bold"), fill=(15, 23, 42), anchor="mm")
            name_font = _text_font(name, 15, "bold" if sel else "regular")
            d.text((ix0 + 40, rect[1] + 24), name, font=name_font, fill=TEXT, anchor="lm")
            d.text((WIN_R - 36, rect[1] + 24), sizes.get(name, "1 KB"), font=font(13), fill=MUTED, anchor="rm")

    def _draw_messages(self, d: ImageDraw.ImageDraw) -> None:
        d.text((WIN_X + 26, WIN_Y + 66), "Skydive Team", font=font(19, "bold"), fill=TEXT)
        d.ellipse((WIN_X + 170, WIN_Y + 62, WIN_X + 180, WIN_Y + 72), fill=(34, 197, 94))
        d.text((WIN_X + 186, WIN_Y + 67), "online", font=font(12), fill=MUTED, anchor="lm")
        d.line((WIN_X + 1, WIN_Y + 98, WIN_R - 1, WIN_Y + 98), fill=BORDER, width=1)
        msg_f = font(15)
        # incoming bubble
        y = WIN_Y + 116
        in_text = "Can you send me the launch checklist?"
        lines = wrap_text(d, in_text, msg_f, 380)
        bw = max(int(d.textlength(l, font=msg_f)) for l in lines) + 28
        bh = len(lines) * 22 + 20
        d.rounded_rectangle((WIN_X + 26, y, WIN_X + 26 + bw, y + bh), radius=14, fill=PANEL_ALT, outline=BORDER, width=1)
        ty = y + 10
        for line in lines:
            d.text((WIN_X + 40, ty), line, font=msg_f, fill=TEXT)
            ty += 22
        y += bh + 20
        # outgoing bubbles
        for text in self.messages[-5:]:
            msg_f = _text_font(text, 15)
            lines = wrap_text(d, text, msg_f, 400)
            bw = max(int(d.textlength(l, font=msg_f)) for l in lines) + 28
            bh = len(lines) * 22 + 20
            if y + bh > WIN_B - 86:
                break
            x0 = WIN_R - 26 - bw
            d.rounded_rectangle((x0, y, WIN_R - 26, y + bh), radius=14, fill=(13, 148, 136))
            ty = y + 10
            for line in lines:
                d.text((x0 + 14, ty), line, font=msg_f, fill=(240, 253, 250))
                ty += 22
            y += bh + 14
        # compose
        comp = self.compose_rect()
        focused = self.focus == "messages:compose"
        d.rounded_rectangle(comp, radius=12, fill=INK, outline=ACCENT if focused else BORDER, width=2 if focused else 1)
        draft_f = _text_font(self.draft, 15)
        if self.draft:
            shown = self.draft.replace("\n", " ")
            shown = truncate(d, shown, draft_f, comp[2] - comp[0] - 28)
            d.text((comp[0] + 14, (comp[1] + comp[3]) // 2), shown, font=draft_f, fill=TEXT, anchor="lm")
        else:
            d.text((comp[0] + 14, (comp[1] + comp[3]) // 2), "Message Skydive Team…", font=draft_f, fill=DIM, anchor="lm")
        send = self.send_rect()
        has_draft = bool(self.draft.strip())
        d.rounded_rectangle(send, radius=12, fill=(20, 184, 166) if has_draft else (30, 64, 80))
        d.text(((send[0] + send[2]) // 2, (send[1] + send[3]) // 2), "Send", font=font(15, "bold"), fill=(4, 30, 30) if has_draft else MUTED, anchor="mm")

    def _draw_photos(self, img: Image.Image, d: ImageDraw.ImageDraw) -> None:
        rect = self._photo_rect()
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        photo = _photo_image(w, h)
        img.paste(photo, (rect[0], rect[1]))
        d.text((rect[0] + 2, rect[3] + 22), "Golden Hour · photos / demo", font=font(13), fill=MUTED, anchor="lm")
        share = self.share_rect()
        d.rounded_rectangle(share, radius=10, fill=VIOLET if not self.shared else (71, 51, 120))
        d.text(((share[0] + share[2]) // 2, (share[1] + share[3]) // 2), "Share", font=font(13, "bold"), fill=(245, 243, 255), anchor="mm")

    def _draw_browser(self, d: ImageDraw.ImageDraw) -> None:
        # browser toolbar
        d.line((WIN_X + 1, WIN_Y + 104, WIN_R - 1, WIN_Y + 104), fill=BORDER, width=1)
        mid = WIN_Y + 83
        for i in range(2):
            bx = WIN_X + 26 + i * 28
            d.line((bx + (5 if i == 0 else -5), mid - 6, bx - (5 if i == 0 else -5), mid), fill=MUTED, width=2)
            d.line((bx - (5 if i == 0 else -5), mid, bx + (5 if i == 0 else -5), mid + 6), fill=MUTED, width=2)
        url_rect = (WIN_X + 84, WIN_Y + 70, WIN_R - 24, WIN_Y + 96)
        d.rounded_rectangle(url_rect, radius=13, fill=INK, outline=BORDER, width=1)
        d.text((url_rect[0] + 14, mid), "github.com/wr-web/openskydive", font=font(13), fill=MUTED, anchor="lm")

        # repository header
        title = "wr-web / openskydive"
        title_f = font(21, "bold")
        d.text((WIN_X + 28, WIN_Y + 132), title, font=title_f, fill=TEXT, anchor="lm")
        tw = int(d.textlength(title, font=title_f))
        pill = (WIN_X + 28 + tw + 14, WIN_Y + 119, WIN_X + 28 + tw + 76, WIN_Y + 143)
        d.rounded_rectangle(pill, radius=12, outline=BORDER, width=1)
        d.text(((pill[0] + pill[2]) // 2, (pill[1] + pill[3]) // 2), "Public", font=font(11, "bold"), fill=MUTED, anchor="mm")

        # star button
        btn = self.star_rect()
        by = (btn[1] + btn[3]) // 2
        if self.starred:
            d.rounded_rectangle(btn, radius=10, fill=(250, 204, 21), outline=(253, 224, 71), width=1)
            star_ink, label_ink, label = (15, 23, 42), (15, 23, 42), f"Starred  {self.stars:,}"
        else:
            d.rounded_rectangle(btn, radius=10, fill=PANEL_ALT, outline=BORDER, width=1)
            star_ink, label_ink, label = AMBER, TEXT, f"Star  {self.stars:,}"
        scx, r_out, r_in = btn[0] + 28, 10.0, 4.3
        pts = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rr = r_out if k % 2 == 0 else r_in
            pts.append((scx + rr * math.cos(ang), by + rr * math.sin(ang)))
        d.polygon(pts, fill=star_ink)
        d.text((btn[0] + 48, by), label, font=font(14, "bold"), fill=label_ink, anchor="lm")

        # repository tabs
        tabs = ["Code", "Issues", "Pull requests", "Actions", "Security"]
        tx = WIN_X + 28
        tab_y = WIN_Y + 180
        tab_f = font(13, "bold")
        for i, tab in enumerate(tabs):
            active = i == 0
            d.text((tx, tab_y), tab, font=tab_f, fill=TEXT if active else MUTED, anchor="lm")
            w = int(d.textlength(tab, font=tab_f))
            if active:
                d.rectangle((tx, tab_y + 16, tx + w, tab_y + 19), fill=(248, 81, 73))
            tx += w + 26
        d.line((WIN_X + 1, WIN_Y + 204, WIN_R - 1, WIN_Y + 204), fill=BORDER, width=1)

        # README card
        card = (WIN_X + 28, WIN_Y + 220, WIN_R - 28, WIN_B - 26)
        d.rounded_rectangle(card, radius=12, fill=(11, 17, 29), outline=BORDER, width=1)
        cx = card[0] + 22
        d.text((cx, card[1] + 20), "README.md", font=font(12, "bold"), fill=MUTED, anchor="lm")
        d.line((card[0] + 1, card[1] + 40, card[2] - 1, card[1] + 40), fill=BORDER, width=1)
        y = card[1] + 62
        d.text((cx, y), "OpenSkydive", font=font(24, "bold"), fill=TEXT, anchor="lm")
        y += 36
        d.text((cx, y), "Open-source real-time computer-use agent for your desktop.", font=font(15), fill=MUTED, anchor="lm")
        y += 32
        for line in (
            "Live screen stream + streaming action loop",
            "Two-tier safety: pauses for approval before sensitive actions",
            "Virtual demo desktop · benchmark · omni-VLA training",
        ):
            d.ellipse((cx + 2, y - 4, cx + 8, y + 2), fill=ACCENT)
            d.text((cx + 18, y), line, font=font(14), fill=TEXT, anchor="lm")
            y += 26
        y += 8
        d.line((cx, y, card[2] - 22, y), fill=BORDER, width=1)
        y += 26
        if self.starred:
            d.text((cx, y), "Starred — thank you for supporting OpenSkydive!", font=font(14, "bold"), fill=(250, 204, 21), anchor="lm")
        else:
            d.text((cx, y), "Star this repo → github.com/wr-web/openskydive", font=font(14, "bold"), fill=ACCENT, anchor="lm")

    def _draw_taskbar(self, img: Image.Image, d: ImageDraw.ImageDraw) -> None:
        d.rectangle((0, H - TASKBAR_H, W, H), fill=(8, 13, 24))
        d.line((0, H - TASKBAR_H, W, H - TASKBAR_H), fill=(30, 41, 59), width=1)
        d.text((24, H - TASKBAR_H // 2), "OpenSkydive · virtual demo", font=font(12, "bold"), fill=MUTED, anchor="lm")
        for i, app in enumerate(APPS):
            rect = self.taskbar_icon_rect(i)
            if self.active_app == app:
                d.rounded_rectangle((rect[0] - 4, rect[1] - 4, rect[2] + 4, rect[3] + 4), radius=12, fill=(30, 41, 59), outline=ACCENT, width=1)
            d.rounded_rectangle(rect, radius=10, fill=APP_COLORS[app])
            self._draw_app_glyph(d, app, (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2, 20, (15, 23, 42))
        d.text((W - 24, H - TASKBAR_H // 2), "09:41", font=font(13, "bold"), fill=TEXT, anchor="rm")

    def _draw_annotations(self, d: ImageDraw.ImageDraw, now: float) -> None:
        for a in self.annotations:
            if a.get("expires_at", 0) <= now:
                continue
            shape = a.get("shape")
            color = (251, 191, 36)
            halo = (2, 6, 23)
            x, y = a.get("x") or 0, a.get("y") or 0
            tx, ty = a.get("to_x"), a.get("to_y")
            label = a.get("text")
            lw = 6
            if shape == "circle":
                r = 70
                if tx is not None and ty is not None:
                    r = max(24, int(((tx - x) ** 2 + (ty - y) ** 2) ** 0.5))
                box = (x - r, y - r, x + r, y + r)
                d.ellipse(box, outline=halo, width=lw + 4)
                d.ellipse(box, outline=color, width=lw)
            elif shape == "rect":
                box = (x, y, tx if tx is not None else x + 120, ty if ty is not None else y + 80)
                d.rounded_rectangle(box, radius=10, outline=halo, width=lw + 4)
                d.rounded_rectangle(box, radius=10, outline=color, width=lw)
            elif shape == "highlight":
                box = (min(x, tx if tx is not None else x + 160), min(y, ty if ty is not None else y + 40), max(x, tx if tx is not None else x + 160), max(y, ty if ty is not None else y + 40))
                overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                od = ImageDraw.Draw(overlay)
                od.rounded_rectangle(box, radius=8, fill=(251, 191, 36, 90))
                # composite is handled by caller? draw approximated solid ring instead
                d.rounded_rectangle(box, radius=8, outline=(251, 191, 36), width=4)
            elif shape == "arrow":
                ex = tx if tx is not None else x + 120
                ey = ty if ty is not None else y + 60
                d.line((x, y, ex, ey), fill=halo, width=lw + 4)
                d.line((x, y, ex, ey), fill=color, width=lw)
                import math

                ang = math.atan2(ey - y, ex - x)
                for delta in (2.6, -2.6):
                    hx = ex + 26 * math.cos(ang + delta)
                    hy = ey + 26 * math.sin(ang + delta)
                    d.line((ex, ey, hx, hy), fill=color, width=lw)
            if label:
                lf = _text_font(label, 16, "bold")
                lx = x
                ly = y - 96 if shape == "circle" else y - 34
                tw = d.textlength(label, font=lf)
                bx0, by0 = lx - 6, ly - 14
                d.rounded_rectangle((bx0, by0, bx0 + tw + 20, by0 + 34), radius=9, fill=(2, 6, 23))
                d.rounded_rectangle((bx0, by0, bx0 + tw + 20, by0 + 34), radius=9, outline=color, width=1)
                d.text((bx0 + 10, by0 + 17), label, font=lf, fill=color, anchor="lm")


class VirtualRuntime(Runtime):
    """Runtime adapter around :class:`VirtualDesktop`."""

    mode = "virtual"

    def __init__(self, desktop: VirtualDesktop | None = None) -> None:
        self.desktop = desktop or VirtualDesktop()
        self._lock = asyncio.Lock()

    @property
    def size(self) -> tuple[int, int]:
        return (W, H)

    async def capture(self) -> Image.Image:
        async with self._lock:
            return self.desktop.render()

    async def execute(self, action: Action, *, cursor_speed: int = 1800, annotate_ttl_ms: int = 4000) -> ActionResult:
        async with self._lock:
            d = self.desktop
            t = action.type
            if t == "open_app":
                name = (action.text or "").strip().lower()
                # Use the same icon positions as rendering and the RL verifier.
                app = "notes" if "notepad" in name else next((key for key in APPS if key in name), None)
                if app:
                    return d.click(*d.layout_targets()[f"icon:{app}"])
                return ActionResult(False, f"App '{action.text}' is not installed on the virtual demo desktop.")
            if t in {"click", "double_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing coordinates.")
                return d.click(action.x, action.y)
            if t == "right_click":
                return ActionResult(True, "Right-click noted (no context menu in demo).")
            if t == "move":
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                start = d.click(action.x, action.y)
                if start.ok:
                    return ActionResult(True, f"Dragged from ({action.x}, {action.y}) to ({action.to_x}, {action.to_y}).")
                return start
            if t == "type":
                return d.type_text(action.text or "")
            if t == "key":
                return d.press_key(action.keys or "")
            if t == "scroll":
                return ActionResult(True, "Scrolled (no-op in demo apps).")
            if t == "annotate":
                return d.add_annotation(action, action.ttl_ms or annotate_ttl_ms, annotate_ttl_ms)
            if t == "wait":
                return ActionResult(True, "Waited.")
            return ActionResult(False, f"Unsupported action: {t}")

    def describe_point(self, x: int, y: int) -> str | None:
        return self.desktop.describe_point(x, y)

    def metadata(self) -> dict[str, Any]:
        return self.desktop.metadata()

    def clear_annotations(self) -> None:
        self.desktop.clear_annotations()
