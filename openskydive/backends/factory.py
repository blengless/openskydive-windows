"""Runtime factory and capability probing."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys

from .base import Runtime
from .virtual import VirtualRuntime


def create_runtime(mode: str = "real") -> Runtime:
    if mode == "virtual":
        return VirtualRuntime()
    from .real import RealRuntime

    return RealRuntime()


def runtime_capabilities(mode: str = "real") -> dict:
    """Human-readable capability report used by `openskydive doctor`."""
    plat = sys.platform
    info: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "requested_mode": mode,
        "virtual_desktop": {"available": True, "note": "Pillow-rendered 1280x800 demo desktop, no permissions needed."},
    }
    if mode == "virtual":
        info["real_desktop"] = {"available": False, "note": "Not probed (demo mode)."}
        return info
    details: dict = {"available": False, "capture": None, "input": None, "overlay": "tkinter", "notes": []}
    if plat == "win32":
        details["available"] = True
        details["capture"] = "mss (fast)" if importlib.util.find_spec("mss") else "Pillow ImageGrab (fallback)"
        details["input"] = "Win32 SendInput / SetCursorPos (native ctypes)"
        details["overlay"] = "Tk layered click-through overlay"
        details["hotkeys"] = "global Esc×2 stop watcher"
        if not importlib.util.find_spec("mss"):
            details["notes"].append("Optional: `pip install mss` for lower-latency screen capture on Windows.")
    elif plat == "darwin":
        has_cliclick = bool(shutil.which("cliclick"))
        details["capture"] = "screencapture CLI" if shutil.which("screencapture") else None
        details["input"] = "cliclick + osascript" if has_cliclick else None
        details["available"] = bool(details["capture"])
        details["notes"].append("Grant Screen Recording and Accessibility to the terminal/Python app.")
        if not has_cliclick:
            details["notes"].append("Install cliclick (`brew install cliclick`) for pointer/keyboard control.")
    else:
        has_xdotool = bool(shutil.which("xdotool"))
        details["capture"] = next((c for c in ("grim", "gnome-screenshot", "scrot", "import") if shutil.which(c)), None)
        details["input"] = "xdotool" if has_xdotool else None
        details["available"] = bool(has_xdotool and details["capture"])
        details["notes"].append("X11 session required; install xdotool plus grim/scrot. Wayland input injection is limited.")
    info["real_desktop"] = details
    return info
