"""Pixel-only control of an isolated browser, shared by all model providers.

This runtime observes a live JPEG stream and accepts normal desktop actions.
No DOM, accessibility tree, cookies or page scripts are passed to the planner.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from PIL import Image

from .base import ActionResult, Runtime
from ..actions import Action


def origin(url: str) -> tuple[str, str, int]:
    """Reject ambiguous destinations, credentials and non-web protocols."""
    if any(c.isspace() or ord(c) < 32 or c == "\\" for c in url):
        raise ValueError("Enter a valid HTTP(S) URL without whitespace")
    parts = urlsplit(url)
    host = parts.hostname
    if (parts.scheme not in {"http", "https"} or not host or parts.username is not None
            or parts.password is not None or "%" in host):
        raise ValueError("Enter an HTTP(S) URL without credentials")
    return parts.scheme, host.encode("idna").decode("ascii"), (
        parts.port if parts.port is not None else 443 if parts.scheme == "https" else 80
    )


def viewport(value: str) -> tuple[int, int]:
    try:
        w, h = map(int, value.lower().split("x"))
    except ValueError as exc:
        raise ValueError("Use WIDTHxHEIGHT, for example 1280x800") from exc
    if not (320 <= w <= 2560 and 320 <= h <= 1600):
        raise ValueError("Browser size must be 320–2560 wide by 320–1600 high")
    return w, h


_KEYS = {
    k.lower(): k for k in (
        "ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown", "Enter", "Escape", "Tab",
        "Backspace", "Delete", "Home", "End", "PageUp", "PageDown", "Space", "Shift", "Control",
    )
}
_KEYS.update(left="ArrowLeft", up="ArrowUp", right="ArrowRight", down="ArrowDown",
             ctrl="Control", esc="Escape")
_KEYS["return"] = "Enter"


def browser_key(keys: str) -> str:
    """Limit keyboard shortcuts to in-page navigation and editing."""
    parts = keys.strip().lower().split("+")
    result = []
    for part in parts:
        name = _KEYS.get(part.strip())
        if not name and len(part) == 1 and part.isascii() and part.isalnum():
            name = part
        if not name:
            raise ValueError("Unsupported browser key")
        result.append(name)
    if (len(result) > 3 or result[-1] in {"Shift", "Control"}
            or any(k not in {"Shift", "Control"} for k in result[:-1])
            or len(set(result)) != len(result)):
        raise ValueError("Unsupported browser shortcut")
    if "Control" in result and result[-1] not in {
        "a", "z", "y", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "End", "Home",
    }:
        raise ValueError("This shortcut is outside the isolated page")
    return "+".join(result)


@dataclass(frozen=True)
class VideoFrame:
    seq: int
    received: float
    jpeg: bytes
    source: str


class LatestFrame:
    """One slot shared by inference and preview, with independent reader cursors."""

    def __init__(self) -> None:
        self.current: VideoFrame | None = None
        self.count = 0
        self._new = asyncio.Event()

    def put(self, data: bytes, source: str = "stream") -> VideoFrame:
        self.count += 1
        self.current = VideoFrame(self.count, time.perf_counter(), data, source)
        self._new.set()
        return self.current

    async def next(self, after: int, timeout: float) -> VideoFrame:
        deadline = time.perf_counter() + timeout
        while self.current is None or self.current.seq <= after:
            self._new.clear()
            await asyncio.wait_for(self._new.wait(), max(0.0, deadline - time.perf_counter()))
        return self.current


class BrowserRuntime(Runtime):
    """A temporary page, confined to the explicitly selected web origin."""

    mode = "browser"

    def __init__(self, url: str, size: tuple[int, int] = (1280, 800)) -> None:
        self._origin = origin(url)
        self._url = url
        self._size = viewport(f"{size[0]}x{size[1]}")
        self.frames = LatestFrame()
        self._driver: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._session: Any = None
        self._acks: set[asyncio.Task] = set()
        self._snapshot_lock = asyncio.Lock()
        self._decoded: tuple[int, Image.Image] | None = None
        self.stream_frames = self.stills = 0
        self.browser_name = ""
        self.last_feedback_ms: float | None = None
        self._departed = False

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    async def start(self) -> BrowserRuntime:
        if self._page is not None or self._departed:
            raise RuntimeError("Start a new browser session")
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError('For the browser runtime install pip install ".[browser]"') from exc
        try:
            self._driver = await async_playwright().start()
            await self._open()
            return self
        except BaseException:
            await self.aclose()
            raise

    async def _open(self) -> None:
        names = ("msedge", "chrome") if sys.platform == "win32" else ("chrome", "msedge")
        options = [dict(channel=name) for name in names]
        if sys.platform.startswith("linux"):
            for name in ("chromium", "chromium-browser"):
                if local := shutil.which(name):
                    options.append(dict(executable_path=local))
        options.append({})
        for opt in options:
            try:
                self._browser = await self._driver.chromium.launch(
                    headless=True, chromium_sandbox=True, **opt,
                )
                self.browser_name = opt.get("channel", "chromium")
                break
            except Exception:
                continue
        if self._browser is None:
            raise RuntimeError("Cannot launch a sandboxed Edge, Chrome or Chromium browser")
        w, h = self.size
        self._page = page = await self._browser.new_page(
            viewport={"width": w, "height": h}, color_scheme="light", device_scale_factor=1,
            accept_downloads=False,
        )
        page.on("framenavigated", self._navigation)
        page.on("popup", self._dismiss_popup)
        await page.goto(self._url, wait_until="domcontentloaded", timeout=45000)
        self._check()
        self._session = await page.context.new_cdp_session(page)
        self._session.on("Page.screencastFrame", self._frame)
        await self._session.send("Page.startScreencast", {
            "format": "jpeg", "quality": 90, "maxWidth": w, "maxHeight": h, "everyNthFrame": 1,
        })
        await self.capture()
        # Give the first paint a chance to replace the blank loading frame.
        with contextlib.suppress(asyncio.TimeoutError):
            await self.frames.next(self.frames.count, .15)

    async def _dismiss_popup(self, popup: Any) -> None:
        with contextlib.suppress(Exception):
            await popup.close()

    def _navigation(self, frame: Any) -> None:
        if frame == self._page.main_frame and frame.url != "about:blank":
            try:
                if origin(frame.url) == self._origin:
                    return
            except ValueError:
                pass
            self._departed = True

    def _check(self) -> None:
        if self._page is None or self._page.is_closed():
            raise RuntimeError("The isolated browser is closed")
        if self._departed or origin(self._page.url) != self._origin:
            raise RuntimeError("Page changed origin. Start a new session at the intended destination.")

    def _frame(self, event: dict) -> None:
        if self._session is None:
            return
        task = asyncio.create_task(self._ack(event["sessionId"]))
        self._acks.add(task)
        task.add_done_callback(self._acks.discard)
        if not self._departed:
            self.stream_frames += 1
            self.frames.put(base64.b64decode(event["data"]))

    async def _ack(self, session_id: int) -> None:
        with contextlib.suppress(Exception):
            await self._session.send("Page.screencastFrameAck", {"sessionId": session_id})

    async def _refresh(self, after: int) -> VideoFrame:
        async with self._snapshot_lock:
            self._check()
            if self.frames.current and self.frames.count > after:
                return self.frames.current
            data = await self._page.screenshot(type="jpeg", quality=90, timeout=5000)
            self._check()
            self.stills += 1
            if self.frames.current and self.frames.count > after:
                return self.frames.current
            return self.frames.put(data, "snapshot")

    async def capture(self) -> Image.Image:
        self._check()
        frame = self.frames.current
        if frame is None or time.perf_counter() - frame.received > .5:
            frame = await self._refresh(self.frames.count)
        if self._decoded is None or frame.seq != self._decoded[0]:
            with Image.open(io.BytesIO(frame.jpeg)) as image:
                if image.size != self.size:
                    raise RuntimeError("Browser viewport changed during capture")
                self._decoded = frame.seq, image.convert("RGB")
        self._check()
        return self._decoded[1].copy()

    def metadata(self) -> dict:
        frame = self.frames.current
        return {
            "mode": self.mode, "browser": self.browser_name, "frame_seq": self.frames.count,
            "stream_frames": self.stream_frames, "snapshots": self.stills,
            "frame_source": frame.source if frame else "", "feedback_ms": self.last_feedback_ms,
        }

    def _point(self, x: int | None, y: int | None) -> tuple[int, int]:
        if x is None or y is None or not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            raise ValueError("Point outside browser viewport")
        return x, y

    async def execute(self, action: Action, *, cursor_speed: int = 0, annotate_ttl_ms: int = 4000) -> ActionResult:
        self._check()
        page = self._page
        t = action.type
        started = time.perf_counter()
        try:
            if t == "key":
                await page.keyboard.press(browser_key(action.keys or ""))
            elif t == "type":
                await page.keyboard.insert_text(action.text or "")
            elif t in {"click", "double_click", "right_click"}:
                point = self._point(action.x, action.y)
                await page.mouse.click(*point, button="right" if t == "right_click" else "left",
                                       click_count=2 if t == "double_click" else 1)
            elif t == "scroll":
                if action.x is not None or action.y is not None:
                    await page.mouse.move(*self._point(action.x, action.y))
                await page.mouse.wheel(0, max(-20, min(20, action.amount or 0)) * 100)
            elif t in {"move", "drag"}:
                end = self._point(action.to_x, action.to_y) if t == "drag" else None
                await page.mouse.move(*self._point(action.x, action.y))
                if end is not None:
                    await page.mouse.down()
                    try:
                        await page.mouse.move(*end, steps=6)
                    finally:
                        await page.mouse.up()
            elif t == "annotate":
                self._point(action.x, action.y)
                return ActionResult(True, "Marked in the console only")
            else:
                return ActionResult(False, "Action unavailable in the isolated browser")
        except ValueError as exc:
            return ActionResult(False, str(exc))

        # Wait for a post-dispatch frame. A static page may emit none, so
        # a timeout requests a fresh observation without repeating the input.
        after = self.frames.count
        try:
            frame = await self.frames.next(after, .14)
        except asyncio.TimeoutError:
            frame = await self._refresh(after)
        self._check()
        self.last_feedback_ms = round((frame.received - started) * 1000, 2)
        return ActionResult(True, f"Sent {t} to the page. Observed frame {frame.seq}.")

    async def aclose(self) -> None:
        if self._session is not None:
            with contextlib.suppress(Exception):
                await self._session.send("Page.stopScreencast")
            self._session = None
        if self._acks:
            await asyncio.gather(*tuple(self._acks), return_exceptions=True)
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        if self._driver is not None:
            with contextlib.suppress(Exception):
                await self._driver.stop()
            self._driver = None
        self._page = None
        self._decoded = None
        self.frames = LatestFrame()
