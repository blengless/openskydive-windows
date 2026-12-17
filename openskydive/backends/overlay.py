"""Always-on-top annotation overlay (Tkinter, cross-platform best effort).

On Windows the overlay is a layered, click-through topmost window with a
transparent colour key. On other platforms it falls back to a semi-transparent
Tk window. If no display/Tk is available the overlay silently disables itself
(the web console still mirrors annotations over the live screen preview).
"""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
from typing import Any

ACCENT = "#fbbf24"
HALO = "#020617"
PANEL = "#020617"


class ScreenOverlay:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.available = False
        self._queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="openskydive-overlay", daemon=True)
        self._thread.start()
        self._ready.wait(1.2)

    # ----------------------------------------------------------------- public
    def show(self, annotation: dict[str, Any], ttl_ms: int = 4000) -> None:
        if not self.available:
            return
        item = dict(annotation)
        item["_expires"] = time.monotonic() + max(0.3, ttl_ms / 1000.0)
        self._queue.put(("show", item))

    def clear(self) -> None:
        if self.available:
            self._queue.put(("clear", None))

    def close(self) -> None:
        self.available = False
        if self._thread.is_alive():
            self._queue.put(("quit", None))
            self._thread.join(timeout=0.8)

    # ----------------------------------------------------------------- thread
    def _run(self) -> None:
        try:
            import tkinter as tk
        except Exception:  # noqa: BLE001
            self._ready.set()
            return
        try:
            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.geometry(f"{self.width}x{self.height}+0+0")
            if sys.platform == "win32":
                root.configure(bg="#010102")
                root.attributes("-transparentcolor", "#010102")
                bg = "#010102"
            else:
                bg = "#010102"
                root.configure(bg=bg)
                try:
                    root.attributes("-transparent", True)
                    root.attributes("-alpha", 0.85)
                except Exception:  # noqa: BLE001
                    pass
            canvas = tk.Canvas(root, width=self.width, height=self.height, bg=bg, highlightthickness=0, bd=0)
            canvas.pack(fill="both", expand=True)
            root.update_idletasks()
            if sys.platform == "win32":
                self._make_click_through(root)
            self._root = root
            self._canvas = canvas
            self._annotations: list[dict[str, Any]] = []
            self.available = True
            self._ready.set()

            def tick() -> None:
                try:
                    while True:
                        cmd, payload = self._queue.get_nowait()
                        if cmd == "quit":
                            root.quit()
                            return
                        if cmd == "show":
                            self._annotations.append(payload)
                        elif cmd == "clear":
                            self._annotations.clear()
                except queue.Empty:
                    pass
                now = time.monotonic()
                self._annotations = [a for a in self._annotations if a.get("_expires", 0) > now]
                self._redraw(now)
                try:
                    root.attributes("-topmost", True)
                except Exception:  # noqa: BLE001
                    pass
                root.after(50, tick)

            root.after(50, tick)
            root.mainloop()
        except Exception:  # noqa: BLE001
            self.available = False
            self._ready.set()
        finally:
            self.available = False
            self._ready.set()

    @staticmethod
    def _make_click_through(root) -> None:
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            raw_hwnd = int(root.winfo_id())
            get_ancestor = user32.GetAncestor
            get_ancestor.argtypes = [wintypes.HWND, wintypes.UINT]
            get_ancestor.restype = wintypes.HWND
            hwnd = get_ancestor(wintypes.HWND(raw_hwnd), 2) or raw_hwnd
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOOLWINDOW = 0x00000080
            get_long = user32.GetWindowLongW
            get_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_long.restype = wintypes.LONG
            set_long = user32.SetWindowLongW
            set_long.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
            set_long.restype = wintypes.LONG
            ex = get_long(hwnd, GWL_EXSTYLE)
            set_long(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
            # Exclude the overlay window from desktop capture (openskydive.vision.v1 §1.3).
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            set_affinity = getattr(user32, "SetWindowDisplayAffinity", None)
            if set_affinity is not None:
                set_affinity.argtypes = [wintypes.HWND, wintypes.DWORD]
                set_affinity.restype = wintypes.BOOL
                set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:  # noqa: BLE001
            pass

    def _redraw(self, now: float) -> None:
        canvas = self._canvas
        canvas.delete("all")
        for a in self._annotations:
            shape = a.get("shape", "circle")
            x, y = int(a.get("x") or 0), int(a.get("y") or 0)
            tx, ty = a.get("to_x"), a.get("to_y")
            label = a.get("text")
            lw = 5
            if shape == "circle":
                r = 68
                if tx is not None and ty is not None:
                    r = max(24, int(((int(tx) - x) ** 2 + (int(ty) - y) ** 2) ** 0.5))
                canvas.create_oval(x - r, y - r, x + r, y + r, outline=HALO, width=lw + 3)
                canvas.create_oval(x - r, y - r, x + r, y + r, outline=ACCENT, width=lw)
            elif shape in {"rect", "highlight"}:
                x2 = int(tx) if tx is not None else x + 160
                y2 = int(ty) if ty is not None else y + 80
                x1, x2 = min(x, x2), max(x, x2)
                y1, y2 = min(y, y2), max(y, y2)
                if shape == "highlight":
                    canvas.create_rectangle(x1, y1, x2, y2, outline=ACCENT, width=3)
                else:
                    canvas.create_rectangle(x1, y1, x2, y2, outline=HALO, width=lw + 3)
                    canvas.create_rectangle(x1, y1, x2, y2, outline=ACCENT, width=lw)
            elif shape == "arrow":
                import math

                ex = int(tx) if tx is not None else x + 140
                ey = int(ty) if ty is not None else y + 70
                canvas.create_line(x, y, ex, ey, fill=HALO, width=lw + 3)
                canvas.create_line(x, y, ex, ey, fill=ACCENT, width=lw)
                ang = math.atan2(ey - y, ex - x)
                for delta in (2.6, -2.6):
                    hx = ex + 24 * math.cos(ang + delta)
                    hy = ey + 24 * math.sin(ang + delta)
                    canvas.create_line(ex, ey, hx, hy, fill=ACCENT, width=lw)
            if label:
                size = 13
                ty_label = y - 96 if shape == "circle" else y - 30
                text_id = canvas.create_text(x, ty_label, text=str(label), anchor="w", fill=ACCENT, font=("Segoe UI", size, "bold"))
                bbox = canvas.bbox(text_id)
                if bbox:
                    rect = canvas.create_rectangle(bbox[0] - 8, bbox[1] - 5, bbox[2] + 8, bbox[3] + 5, fill=PANEL, outline=ACCENT)
                    canvas.tag_lower(rect, text_id)
