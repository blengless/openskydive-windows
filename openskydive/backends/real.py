# OpenSkydive Windows modification: track physical button and wheel activity separately.
"""Real desktop runtime.

Windows is first-class: capture uses ``mss`` when installed (fast DXGI/GDI
grab) with Pillow ``ImageGrab`` as fallback; input uses Win32 ``SendInput`` /
``SetCursorPos`` through ctypes; annotations use a click-through Tk overlay; a
background thread watches for a global double-Esc stop gesture.

macOS and Linux are supported on a best-effort basis through standard OS tools
(``screencapture`` + ``cliclick``/``osascript``; ``grim``/``scrot`` + ``xdotool``).
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageGrab

from ..actions import Action
from .base import ActionResult, Runtime
from .overlay import ScreenOverlay

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

if IS_WIN:
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class MSLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("pt", wintypes.POINT),
            ("mouseData", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    WH_MOUSE_LL = 14
    LLMHF_INJECTED = 0x00000001
    LLMHF_LOWER_IL_INJECTED = 0x00000002
    WM_QUIT = 0x0012
    WM_MOUSEMOVE = 0x0200
    WM_LBUTTONDOWN = 0x0201
    WM_RBUTTONDOWN = 0x0204
    WM_MBUTTONDOWN = 0x0207
    WM_MOUSEWHEEL = 0x020A
    _HOOKPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    _user32 = ctypes.windll.user32
    _user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    _user32.SendInput.restype = wintypes.UINT
    _user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    _user32.SetCursorPos.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.VkKeyScanW.argtypes = [wintypes.WCHAR]
    _user32.VkKeyScanW.restype = ctypes.c_short
    _user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    _user32.MapVirtualKeyW.restype = wintypes.UINT
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _ENUMWINDOWSPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = [_ENUMWINDOWSPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL
    _user32.BringWindowToTop.argtypes = [wintypes.HWND]
    _user32.BringWindowToTop.restype = wintypes.BOOL
    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _user32.AttachThreadInput.restype = wintypes.BOOL
    _user32.WindowFromPoint.argtypes = [wintypes.POINT]
    _user32.WindowFromPoint.restype = wintypes.HWND
    _user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetAncestor.restype = wintypes.HWND
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = ctypes.c_long
    _user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    _user32.SetWindowLongW.restype = ctypes.c_long
    SW_RESTORE = 9
    SW_SHOW = 5
    GA_ROOT = 2
    GWL_EXSTYLE = -20
    WS_EX_TRANSPARENT = 0x00000020
    _user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
    _user32.SetWindowsHookExW.restype = wintypes.HANDLE
    _user32.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
    _user32.UnhookWindowsHookEx.restype = wintypes.BOOL
    _user32.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
    _user32.CallNextHookEx.restype = ctypes.c_ssize_t
    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = wintypes.BOOL
    _user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostThreadMessageW.restype = wintypes.BOOL
    _kernel32 = ctypes.windll.kernel32
    _kernel32.GetCurrentThreadId.argtypes = []
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_UNICODE = 0x0004

    _VK: dict[str, int] = {
        "ctrl": 0x11,
        "control": 0x11,
        "shift": 0x10,
        "alt": 0x12,
        "option": 0x12,
        "win": 0x5B,
        "cmd": 0x5B,
        "command": 0x5B,
        "super": 0x5B,
        "meta": 0x5B,
        "enter": 0x0D,
        "return": 0x0D,
        "esc": 0x1B,
        "escape": 0x1B,
        "tab": 0x09,
        "space": 0x20,
        "backspace": 0x08,
        "bksp": 0x08,
        "delete": 0x2E,
        "del": 0x2E,
        "insert": 0x2D,
        "ins": 0x2D,
        "home": 0x24,
        "end": 0x23,
        "pageup": 0x21,
        "pgup": 0x21,
        "pagedown": 0x22,
        "pgdn": 0x22,
        "up": 0x26,
        "down": 0x28,
        "left": 0x25,
        "right": 0x27,
        "capslock": 0x14,
        "printscreen": 0x2C,
        "prtsc": 0x2C,
        "minus": 0xBD,
        "-": 0xBD,
        "equal": 0xBB,
        "=": 0xBB,
        "plus": 0xBB,
        "comma": 0xBC,
        ",": 0xBC,
        "period": 0xBE,
        ".": 0xBE,
        "slash": 0xBF,
        "/": 0xBF,
        "backslash": 0xDC,
        "\\": 0xDC,
        "semicolon": 0xBA,
        ";": 0xBA,
        "quote": 0xDE,
        "'": 0xDE,
        "backquote": 0xC0,
        "`": 0xC0,
        "bracketleft": 0xDB,
        "[": 0xDB,
        "bracketright": 0xDD,
        "]": 0xDD,
    }
    for _i in range(1, 13):
        _VK[f"f{_i}"] = 0x6F + _i

    _EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x5D}

    def _mouse_input(flags: int, data: int = 0) -> "INPUT":
        inp = INPUT(type=0)
        inp.mi.dx = 0
        inp.mi.dy = 0
        inp.mi.mouseData = data & 0xFFFFFFFF
        inp.mi.dwFlags = flags
        inp.mi.time = 0
        inp.mi.dwExtraInfo = 0
        return inp

    def _key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> "INPUT":
        if vk and not scan and not (flags & KEYEVENTF_UNICODE):
            try:
                scan = int(_user32.MapVirtualKeyW(int(vk), 0))
            except Exception:  # noqa: BLE001
                scan = 0
        inp = INPUT(type=1)
        inp.ki.wVk = vk
        inp.ki.wScan = scan
        inp.ki.dwFlags = flags
        inp.ki.time = 0
        inp.ki.dwExtraInfo = 0
        return inp

    def _send_inputs(inputs: list["INPUT"]) -> None:
        if not inputs:
            return
        arr = (INPUT * len(inputs))(*inputs)
        sent = _user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
        if sent != len(inputs):
            raise OSError(f"SendInput injected {sent}/{len(inputs)} input events")

    def _set_cursor_pos(x: int, y: int) -> None:
        result = _user32.SetCursorPos(int(x), int(y))
        if result == 0:
            raise OSError(f"SetCursorPos({int(x)}, {int(y)}) failed")


def _enable_dpi_awareness() -> None:
    if not IS_WIN:
        return
    try:
        fn = ctypes.windll.user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        if fn(ctypes.c_void_p(-4)):
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        fn = ctypes.windll.shcore.SetProcessDpiAwareness
        fn.argtypes = [ctypes.c_int]
        fn.restype = ctypes.c_int
        if fn(2) == 0:
            return
    except Exception:  # noqa: BLE001
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


class _MouseTakeoverError(RuntimeError):
    """Raised when the physical user moves or presses the mouse during injection."""


class _PhysicalMouseHook:
    """Low-level Windows mouse hook distinguishing hardware input from LLMHF_INJECTED."""

    def __init__(self, move_deadzone: int = 6) -> None:
        self._deadzone = max(1, int(move_deadzone))
        self.seq = 0
        self.button_seq = 0
        self.last_pos: tuple[int, int] | None = None
        self.active = False
        self._anchor: tuple[int, int] | None = None
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._closed = False

    def start(self) -> bool:
        if not IS_WIN:
            return False
        with self._lock:
            if self._closed:
                return False
            if self._thread is not None and self._thread.is_alive():
                return self.active
            self._ready.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="openskydive-mouse-hook",
                daemon=True,
            )
            self._thread.start()
        self._ready.wait(timeout=0.5)
        return self.active

    def _run(self) -> None:
        hhook = None
        try:
            self._thread_id = int(_kernel32.GetCurrentThreadId())

            def _proc(n_code: int, w_param: int, l_param: int) -> int:
                if n_code == 0 and l_param:
                    try:
                        ms = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                        # Ignore events injected by OpenSkydive SendInput / SetCursorPos.
                        if not (int(ms.flags) & (LLMHF_INJECTED | LLMHF_LOWER_IL_INJECTED)):
                            pos = (int(ms.pt.x), int(ms.pt.y))
                            if w_param in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN, WM_MOUSEWHEEL):
                                self.button_seq += 1
                                self.seq += 1
                                self.last_pos = pos
                                self._anchor = pos
                            elif w_param == WM_MOUSEMOVE:
                                if self._anchor is None:
                                    self._anchor = pos
                                    self.last_pos = pos
                                elif (
                                    abs(pos[0] - self._anchor[0]) >= self._deadzone
                                    or abs(pos[1] - self._anchor[1]) >= self._deadzone
                                ):
                                    self.seq += 1
                                    self.last_pos = pos
                                    self._anchor = pos
                    except Exception:  # noqa: BLE001
                        pass
                return int(_user32.CallNextHookEx(hhook, n_code, w_param, l_param))

            cb = _HOOKPROC(_proc)
            hhook = _user32.SetWindowsHookExW(WH_MOUSE_LL, cb, None, 0)
            if not hhook:
                self.active = False
                self._ready.set()
                return
            self.active = True
            self._ready.set()
            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                pass
        except Exception:  # noqa: BLE001
            self.active = False
            self._ready.set()
        finally:
            self.active = False
            if hhook:
                try:
                    _user32.UnhookWindowsHookEx(hhook)
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            tid = self._thread_id
        if IS_WIN and tid:
            try:
                _user32.PostThreadMessageW(tid, WM_QUIT, 0, 0)
            except Exception:  # noqa: BLE001
                pass


class RealRuntime(Runtime):
    mode = "real"
    supports_takeover_abort = True

    def __init__(self) -> None:
        _enable_dpi_awareness()
        self._thread_local = threading.local()
        self._overlay: ScreenOverlay | None = None
        self._overlay_lock = threading.Lock()
        self._size = self._detect_size()
        self._esc_stop: threading.Event | None = None
        self._mouse_hook: _PhysicalMouseHook | None = None
        self._mouse_hook_lock = threading.Lock()
        self._dxcam: Any = None
        self._dxcam_failed = False
        self._dxcam_lock = threading.Lock()

    # ------------------------------------------------------------------ basics
    def _detect_size(self) -> tuple[int, int]:
        if IS_WIN:
            w = int(_user32.GetSystemMetrics(0)) or 1280
            h = int(_user32.GetSystemMetrics(1)) or 720
            return (w, h)
        if IS_MAC:
            try:
                out = subprocess.check_output(
                    ["osascript", "-e", 'tell application "Finder" to get bounds of window of desktop'],
                    timeout=5,
                    text=True,
                )
                parts = [int(p.strip()) for p in out.split(",")]
                if len(parts) == 4:
                    return (max(1, parts[2]), max(1, parts[3]))
            except Exception:  # noqa: BLE001
                pass
        try:
            img = self._capture_linux() if not IS_MAC else self._capture_mac()
            return img.size
        except Exception:  # noqa: BLE001
            return (1280, 720)

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    # ----------------------------------------------------------------- capture
    async def capture(self) -> Image.Image:
        return await asyncio.to_thread(self._capture_sync)

    def _capture_sync(self) -> Image.Image:
        if IS_WIN:
            return self._capture_windows()
        if IS_MAC:
            return self._capture_mac()
        return self._capture_linux()

    def _capture_windows_dxgi(self) -> Image.Image | None:
        # Guard against unit tests constructing RealRuntime via object.__new__ to test mss decoding.
        dxcam_lock = getattr(self, "_dxcam_lock", None)
        if dxcam_lock is None or getattr(self, "_dxcam_failed", False):
            return None
        backend = (os.environ.get("OPENSKYDIVE_CAPTURE_BACKEND") or "auto").strip().lower()
        if backend not in {"auto", "dxgi", "dxcam"}:
            return None
        with dxcam_lock:
            if self._dxcam_failed:
                return None
            try:
                if self._dxcam is None:
                    import dxcam  # type: ignore

                    cam = dxcam.create(output_color="BGRA", processor_backend="numpy")
                    if cam is None:
                        self._dxcam_failed = True
                        return None
                    self._dxcam = cam
                frame = self._dxcam.grab(new_frame_only=False)
                if frame is None:
                    return None
                h, w = int(frame.shape[0]), int(frame.shape[1])
                # "BGRX" -> "RGB" unpacks into a freshly allocated RGB image buffer (no extra .copy() needed).
                return Image.frombuffer("RGB", (w, h), frame, "raw", "BGRX", 0, 1)
            except Exception:  # noqa: BLE001
                # Fall back cleanly to mss on unsupported displays, UAC/secure desktop, or missing dxcam.
                cam = self._dxcam
                self._dxcam = None
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:  # noqa: BLE001
                        pass
                self._dxcam_failed = True
                return None

    def _capture_windows(self) -> Image.Image:
        img = self._capture_windows_dxgi()
        if img is not None:
            return img
        try:
            import mss  # type: ignore

            mss_obj = getattr(self._thread_local, "mss", None)
            if mss_obj is None:
                mss_obj = mss.mss()
                self._thread_local.mss = mss_obj
            mon = mss_obj.monitors[1] if len(mss_obj.monitors) > 1 else mss_obj.monitors[0]
            shot = mss_obj.grab(mon)
            # Let Pillow unpack BGRX directly from the buffer without a 33 MB bytes() copy.
            bgra = getattr(shot, "bgra", None)
            if isinstance(bgra, (bytes, bytearray, memoryview)):
                return Image.frombuffer("RGB", shot.size, bgra, "raw", "BGRX", 0, 1)
            return Image.frombytes("RGB", shot.size, shot.rgb)
        except Exception:  # noqa: BLE001
            return ImageGrab.grab().convert("RGB")

    def _capture_mac(self) -> Image.Image:
        fd, path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            subprocess.run(["screencapture", "-x", "-t", "jpg", path], check=True, timeout=10, capture_output=True)
            with Image.open(path) as im:
                img = im.convert("RGB")
            if img.size != self._size and self._size[0] > 0:
                # Retina captures are 2x logical points; scale to logical coordinates.
                ratio = self._size[0] / float(img.width)
                if 0.5 <= ratio <= 1.0:
                    img = img.resize(self._size, Image.LANCZOS)
            return img
        except FileNotFoundError as exc:
            raise RuntimeError("screencapture not found — real capture is unavailable on this host.") from exc
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _capture_linux(self) -> Image.Image:
        errors: list[str] = []
        grim = shutil.which("grim")
        if grim:
            try:
                data = subprocess.check_output([grim, "-t", "jpeg", "-"], timeout=10, stderr=subprocess.DEVNULL)
                with Image.open(BytesIO(data)) as im:
                    return im.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"grim: {exc}")
        for tool, args in (
            ("gnome-screenshot", ["-f"]),
            ("scrot", ["-t", "jpg"]),
            ("import", ["-window", "root", "jpg:-"]),
        ):
            exe = shutil.which(tool)
            if not exe:
                continue
            tmp: str | None = None
            try:
                if tool == "import":
                    data = subprocess.check_output([exe, "-window", "root", "jpg:-"], timeout=10, stderr=subprocess.DEVNULL)
                    with Image.open(BytesIO(data)) as im:
                        return im.convert("RGB")
                fd, tmp = tempfile.mkstemp(suffix=".jpg")
                os.close(fd)
                subprocess.run([exe, *args, tmp], check=True, timeout=10, capture_output=True)
                with Image.open(tmp) as im:
                    return im.convert("RGB")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tool}: {exc}")
            finally:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
        raise RuntimeError(
            "No supported screen-capture tool found on Linux (install grim, gnome-screenshot, scrot or ImageMagick import)."
            + (f" Tried: {'; '.join(errors)}" if errors else "")
        )

    # ----------------------------------------------------------------- execute
    async def execute(
        self,
        action: Action,
        *,
        cursor_speed: int = 1800,
        annotate_ttl_ms: int = 4000,
        takeover_guard: bool = False,
    ) -> ActionResult:
        return await asyncio.to_thread(
            self._execute_sync,
            action,
            cursor_speed,
            annotate_ttl_ms,
            takeover_guard,
        )

    def _execute_sync(
        self,
        action: Action,
        cursor_speed: int,
        annotate_ttl_ms: int,
        takeover_guard: bool = False,
    ) -> ActionResult:
        t = action.type
        if t == "annotate":
            overlay = self._get_overlay()
            if overlay is None or not overlay.available:
                return ActionResult(True, "Annotation recorded (desktop overlay unavailable; mirrored in console).")
            ttl = action.ttl_ms or annotate_ttl_ms
            overlay.show(action.to_dict(), ttl)
            return ActionResult(True, f"Drew {action.shape} annotation on screen.")
        if t == "wait":
            return ActionResult(True, "Waited.")
        if IS_WIN:
            return self._execute_windows(action, cursor_speed, takeover_guard=takeover_guard)
        if IS_MAC:
            return self._execute_mac(action, cursor_speed)
        return self._execute_linux(action, cursor_speed)

    # ---------------------------------------------------------- Windows input
    def _cursor_pos_win(self) -> tuple[int, int] | None:
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return None

    def _mouse_button_down_win(self) -> bool:
        fn = getattr(_user32, "GetAsyncKeyState", None)
        if fn is None:
            return False
        for vk in (0x01, 0x02, 0x04):  # VK_LBUTTON, VK_RBUTTON, VK_MBUTTON
            try:
                if int(fn(vk)) & 0x8000:
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def user_typing_win(self) -> bool:
        """Return True if a physical keyboard key is held, ignoring Windows gamepad VK states (0xC3..0xDA)."""
        fn = getattr(_user32, "GetAsyncKeyState", None)
        if fn is None:
            return False
        for vk in range(0x08, 0xDF):
            if 0xC3 <= vk <= 0xDA:
                # VK_GAMEPAD_A .. VK_GAMEPAD_RIGHT_THUMBSTICK_LEFT: avoid controller drift false positives.
                continue
            try:
                if int(fn(vk)) & 0x8000:
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def cursor_pos(self) -> tuple[int, int] | None:
        if IS_WIN:
            return self._cursor_pos_win()
        return None

    def mouse_button_down(self) -> bool:
        if IS_WIN:
            return self._mouse_button_down_win()
        return False

    def physical_mouse_seq(self) -> int:
        if not IS_WIN:
            return 0
        # Guard against tests constructing RealRuntime via object.__new__ or patching _user32.
        lock = getattr(self, "_mouse_hook_lock", None)
        if lock is None or not hasattr(_user32, "SetWindowsHookExW"):
            return 0
        hook = getattr(self, "_mouse_hook", None)
        if hook is None:
            with lock:
                hook = getattr(self, "_mouse_hook", None)
                if hook is None:
                    hook = _PhysicalMouseHook()
                    hook.start()
                    self._mouse_hook = hook
        return int(hook.seq) if hook.active else 0

    def foreground_window_id(self) -> int | None:
        if IS_WIN:
            return int(_user32.GetForegroundWindow() or 0)
        return None

    def foreground_window_title(self) -> str:
        if IS_WIN:
            try:
                hwnd = _user32.GetForegroundWindow()
                length = _user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    _user32.GetWindowTextW(hwnd, buf, length + 1)
                    return str(buf.value)
            except Exception:  # noqa: BLE001
                return ""
        return ""

    def _check_cursor_takeover_win(
        self,
        expected: tuple[int, int] | None,
        *,
        threshold: int = 12,
        check_buttons: bool = True,
        start_phys_seq: int | None = None,
    ) -> None:
        if start_phys_seq is not None and start_phys_seq >= 0:
            cur_seq = self.physical_mouse_seq()
            if cur_seq > start_phys_seq:
                raise _MouseTakeoverError("Mouse takeover detected (physical mouse input).")
        if check_buttons and self._mouse_button_down_win():
            raise _MouseTakeoverError("Mouse takeover detected (physical mouse button held).")
        if expected is None:
            return
        actual = self._cursor_pos_win()
        if actual is not None and (
            abs(actual[0] - expected[0]) > threshold or abs(actual[1] - expected[1]) > threshold
        ):
            raise _MouseTakeoverError("Mouse takeover detected during cursor movement.")

    def _move_to_win(
        self,
        x: int,
        y: int,
        speed: int,
        *,
        takeover_guard: bool = False,
        takeover_threshold: int = 12,
    ) -> None:
        x, y = int(x), int(y)
        start_seq = self.physical_mouse_seq() if takeover_guard else None
        if takeover_guard:
            self._check_cursor_takeover_win(
                None,
                threshold=takeover_threshold,
                check_buttons=True,
                start_phys_seq=start_seq,
            )
        if speed <= 0:
            _set_cursor_pos(x, y)
            return
        cur = self._cursor_pos_win()
        if cur is None:
            _set_cursor_pos(x, y)
            return
        dx, dy = x - cur[0], y - cur[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 2:
            _set_cursor_pos(x, y)
            return
        duration = max(0.02, min(0.45, dist / float(speed)))
        steps = max(1, min(60, int(duration / 0.008)))
        expected = cur
        for i in range(1, steps + 1):
            frac = i / steps
            tx = int(round(cur[0] + dx * frac))
            ty = int(round(cur[1] + dy * frac))
            _set_cursor_pos(tx, ty)
            expected = (tx, ty)
            time.sleep(duration / steps)
            if takeover_guard:
                self._check_cursor_takeover_win(
                    expected,
                    threshold=takeover_threshold,
                    check_buttons=True,
                    start_phys_seq=start_seq,
                )
        if takeover_guard:
            self._check_cursor_takeover_win(
                expected,
                threshold=takeover_threshold,
                check_buttons=True,
                start_phys_seq=start_seq,
            )
        _set_cursor_pos(x, y)

    def _window_title_win(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        try:
            length = int(_user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return ""
            buf = ctypes.create_unicode_buffer(length + 1)
            _user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value
        except Exception:  # noqa: BLE001
            return ""

    def _focus_window_win(self, query_variants: list[str]) -> str | None:
        """Find a visible top-level window matching *query_variants* and bring it to foreground."""
        if not IS_WIN or not query_variants:
            return None
        needles = [q.strip().lower() for q in query_variants if q and q.strip()]
        if not needles:
            return None
        matches: list[tuple[int, int, str]] = []

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            try:
                if not _user32.IsWindowVisible(hwnd):
                    return True
                title = self._window_title_win(hwnd).strip()
                if not title:
                    return True
                t_low = title.lower()
                if "openskydive" in t_low:
                    return True
                for n in needles:
                    if t_low == n:
                        matches.append((100, int(hwnd), title))
                        return False
                    if n in t_low:
                        score = 80 - min(40, abs(len(t_low) - len(n)))
                        matches.append((score, int(hwnd), title))
                        break
            except Exception:  # noqa: BLE001
                pass
            return True

        try:
            _user32.EnumWindows(_ENUMWINDOWSPROC(_enum_cb), 0)
        except Exception:  # noqa: BLE001
            return None
        if not matches:
            return None
        matches.sort(key=lambda item: item[0], reverse=True)
        _, hwnd, title = matches[0]
        try:
            fg = _user32.GetForegroundWindow()
            cur_tid = int(_kernel32.GetCurrentThreadId())
            fg_tid = int(_user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            tgt_tid = int(_user32.GetWindowThreadProcessId(hwnd, None))
            attached_fg = bool(fg_tid and fg_tid != cur_tid and _user32.AttachThreadInput(cur_tid, fg_tid, True))
            attached_tgt = bool(tgt_tid and tgt_tid != cur_tid and _user32.AttachThreadInput(cur_tid, tgt_tid, True))
            try:
                if _user32.IsIconic(hwnd):
                    _user32.ShowWindow(hwnd, SW_RESTORE)
                else:
                    _user32.ShowWindow(hwnd, SW_SHOW)
                _user32.BringWindowToTop(hwnd)
                _user32.SetForegroundWindow(hwnd)
            finally:
                if attached_tgt:
                    _user32.AttachThreadInput(cur_tid, tgt_tid, False)
                if attached_fg:
                    _user32.AttachThreadInput(cur_tid, fg_tid, False)
            time.sleep(0.05)
            return title
        except Exception:  # noqa: BLE001
            return None

    def _hud_hwnd_at_point_win(self, x: int, y: int) -> tuple[int, int] | None:
        """If OpenSkydive's own HUD/Overlay sits under (x, y), return (hwnd, orig_exstyle)."""
        if not IS_WIN:
            return None
        try:
            hwnd = _user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
            if not hwnd:
                return None
            root = _user32.GetAncestor(hwnd, GA_ROOT) or hwnd
            title = self._window_title_win(root).lower()
            if "openskydive" in title and ("hud" in title or "overlay" in title):
                exstyle = int(_user32.GetWindowLongW(root, GWL_EXSTYLE))
                if not (exstyle & WS_EX_TRANSPARENT):
                    return (int(root), exstyle)
        except Exception:  # noqa: BLE001
            pass
        return None

    def _click_win(
        self,
        x: int,
        y: int,
        button: str,
        count: int,
        speed: int,
        *,
        takeover_guard: bool = False,
        restore_cursor: bool = False,
    ) -> None:
        saved_pos = self._cursor_pos_win() if restore_cursor else None
        start_seq = self.physical_mouse_seq() if (takeover_guard or restore_cursor) else 0
        if takeover_guard:
            self._move_to_win(x, y, speed, takeover_guard=True)
        else:
            self._move_to_win(x, y, speed)
        if button == "right":
            down, up = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        elif button == "middle":
            down, up = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        else:
            down, up = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
        # If OpenSkydive's own capture-protected HUD sits physically over (x, y),
        # temporarily make it click-through so the click reaches the target app underneath.
        hud_bypass = self._hud_hwnd_at_point_win(x, y)
        if hud_bypass is not None:
            try:
                _user32.SetWindowLongW(hud_bypass[0], GWL_EXSTYLE, hud_bypass[1] | WS_EX_TRANSPARENT)
            except Exception:  # noqa: BLE001
                hud_bypass = None
        try:
            for _ in range(max(1, count)):
                _send_inputs([_mouse_input(down)])
                try:
                    time.sleep(0.015)
                finally:
                    _send_inputs([_mouse_input(up)])
                if count > 1:
                    time.sleep(0.04)
        finally:
            if hud_bypass is not None:
                try:
                    _user32.SetWindowLongW(hud_bypass[0], GWL_EXSTYLE, hud_bypass[1])
                except Exception:  # noqa: BLE001
                    pass
            if saved_pos is not None and self.physical_mouse_seq() == start_seq:
                try:
                    _set_cursor_pos(saved_pos[0], saved_pos[1])
                except Exception:  # noqa: BLE001
                    pass

    def _resolve_vk(self, token: str) -> tuple[int, bool]:
        """Return (virtual_key, needs_shift) for a chord token."""
        tok = token.strip().lower()
        if tok in _VK:
            return _VK[tok], False
        if len(tok) == 1:
            if "a" <= tok <= "z" or "0" <= tok <= "9":
                return ord(tok.upper()), False
            res = int(_user32.VkKeyScanW(tok))
            if res != -1:
                return res & 0xFF, bool((res >> 8) & 1)
        raise ValueError(f"Unknown key '{token}'")

    def _press_vk_win(self, vk: int) -> None:
        flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
        _send_inputs([_key_input(vk=vk, flags=flags)])
        time.sleep(0.012)
        _send_inputs([_key_input(vk=vk, flags=flags | KEYEVENTF_KEYUP)])

    def _press_chord_win(self, combo: str) -> None:
        tokens = [tok.strip() for tok in combo.replace(" ", "+").split("+") if tok.strip()]
        if not tokens:
            return
        vks: list[tuple[int, bool]] = [self._resolve_vk(tok) for tok in tokens]
        pressed: list[int] = []
        try:
            for vk, needs_shift in vks[:-1]:
                flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
                _send_inputs([_key_input(vk=vk, flags=flags)])
                pressed.append(vk)
                if needs_shift and 0x10 not in pressed:
                    _send_inputs([_key_input(vk=0x10)])
                    pressed.append(0x10)
                time.sleep(0.012)
            final_vk, final_shift = vks[-1]
            if final_shift and 0x10 not in pressed:
                _send_inputs([_key_input(vk=0x10)])
                pressed.append(0x10)
            flags = KEYEVENTF_EXTENDEDKEY if final_vk in _EXTENDED_VKS else 0
            _send_inputs([_key_input(vk=final_vk, flags=flags)])
            pressed.append(final_vk)
            time.sleep(0.02)
        finally:
            release_error: Exception | None = None
            for vk in reversed(pressed):
                flags = KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
                try:
                    _send_inputs([_key_input(vk=vk, flags=flags | KEYEVENTF_KEYUP)])
                except Exception as exc:  # noqa: BLE001 - keep releasing remaining keys
                    if release_error is None:
                        release_error = exc
                time.sleep(0.008)
            if release_error is not None and sys.exc_info()[0] is None:
                raise release_error

    def _type_win(self, text: str) -> None:
        get_fg = getattr(_user32, "GetForegroundWindow", None)
        start_hwnd = 0
        if callable(get_fg):
            try:
                start_hwnd = int(get_fg() or 0)
            except Exception:  # noqa: BLE001
                start_hwnd = 0
        for idx, ch in enumerate(text):
            if start_hwnd and idx > 0 and idx % 8 == 0 and callable(get_fg):
                try:
                    cur_hwnd = int(get_fg() or 0)
                except Exception:  # noqa: BLE001
                    cur_hwnd = start_hwnd
                if cur_hwnd and cur_hwnd != start_hwnd:
                    raise RuntimeError("Foreground window changed while typing; aborted to prevent stray input.")
            if ch == "\n":
                self._press_vk_win(0x0D)
                continue
            if ch == "\r":
                continue
            if ch == "\t":
                self._press_vk_win(0x09)
                continue
            encoded = ch.encode("utf-16-le", errors="ignore")
            for i in range(0, len(encoded), 2):
                unit = int.from_bytes(encoded[i : i + 2], "little")
                _send_inputs(
                    [
                        _key_input(scan=unit, flags=KEYEVENTF_UNICODE),
                        _key_input(scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                    ]
                )
            time.sleep(0.001)

    def _open_app_win(self, target: str) -> ActionResult:
        """Open an application, known folder, or URL on Windows via aliases, Start Menu .lnk index, or PATH."""
        raw = (target or "").strip()
        if not raw:
            return ActionResult(False, "Missing app name for open_app.")
        low = raw.lower()

        # 1. Direct HTTP(S) URLs or URI schemes (ms-settings:, mailto:, spotify:, etc.)
        if low.startswith(("http://", "https://", "ms-settings:", "mailto:", "spotify:", "slack:", "outlookcal:")):
            os.startfile(raw)
            time.sleep(0.35)
            return ActionResult(True, f"Opened {raw}.")

        # 2. Known user folders
        home = Path.home()
        folder_map = {
            "desktop": home / "Desktop",
            "downloads": home / "Downloads",
            "documents": home / "Documents",
            "pictures": home / "Pictures",
            "videos": home / "Videos",
        }
        clean_key = low.replace(" folder", "").strip()
        if clean_key in folder_map and folder_map[clean_key].exists():
            os.startfile(str(folder_map[clean_key]))
            time.sleep(0.35)
            return ActionResult(True, f"Opened folder {folder_map[clean_key].name}.")

        # 3. Direct existing file path
        if Path(raw).exists():
            os.startfile(raw)
            time.sleep(0.35)
            return ActionResult(True, f"Opened {raw}.")

        # 3b. Focus an already-open matching window immediately (<15 ms) instead of
        # re-launching a single-instance app that Windows foreground lock leaves behind Search/etc.
        bilingual_synonyms: dict[str, tuple[str, ...]] = {
            "wechat": ("wechat", "weixin", "微信"),
            "微信": ("微信", "weixin", "wechat"),
            "firefox": ("firefox", "mozilla firefox", "火狐"),
            "火狐": ("火狐", "firefox", "mozilla firefox"),
            "chrome": ("google chrome", "chrome"),
            "google chrome": ("google chrome", "chrome"),
            "browser": ("google chrome", "mozilla firefox", "microsoft edge"),
            "edge": ("microsoft edge", "edge"),
            "vscode": ("visual studio code", "vscode"),
            "vs code": ("visual studio code", "vscode"),
            "sublime": ("sublime text", "sublime"),
            "sublime text": ("sublime text", "sublime"),
            "notepad": ("notepad", "记事本"),
            "记事本": ("记事本", "notepad"),
            "calculator": ("calculator", "计算器"),
            "计算器": ("计算器", "calculator"),
            "settings": ("settings", "设置"),
            "设置": ("设置", "settings"),
        }
        query_variants = list(bilingual_synonyms.get(low, (low,)))
        focused_title = self._focus_window_win(query_variants)
        if focused_title:
            return ActionResult(True, f"Focused existing window '{focused_title}'.")

        # 4. Built-in & popular Windows app aliases
        alias_map: dict[str, list[str]] = {
            "notepad": ["notepad.exe"],
            "notes": ["notepad.exe"],
            "记事本": ["notepad.exe"],
            "calculator": ["calc.exe"],
            "calc": ["calc.exe"],
            "计算器": ["calc.exe"],
            "explorer": ["explorer.exe"],
            "files": ["explorer.exe"],
            "文件资源管理器": ["explorer.exe"],
            "settings": ["ms-settings:"],
            "设置": ["ms-settings:"],
            "paint": ["mspaint.exe"],
            "画图": ["mspaint.exe"],
            "cmd": ["cmd.exe"],
            "terminal": ["wt.exe", "powershell.exe", "cmd.exe"],
            "powershell": ["powershell.exe"],
            "chrome": ["chrome.exe"],
            "google chrome": ["chrome.exe"],
            "browser": ["chrome.exe", "msedge.exe"],
            "edge": ["msedge.exe"],
            "firefox": ["firefox.exe"],
            "vscode": ["code.cmd", "code.exe", "code"],
            "vs code": ["code.cmd", "code.exe", "code"],
            "visual studio code": ["code.cmd", "code.exe", "code"],
            "sublime": ["sublime_text.exe", "subl.exe"],
            "sublime text": ["sublime_text.exe", "subl.exe"],
            "word": ["winword.exe"],
            "excel": ["excel.exe"],
            "powerpoint": ["powerpnt.exe"],
            "wechat": ["WeChat.exe"],
            "微信": ["WeChat.exe"],
        }
        candidates = list(alias_map.get(low, []))
        if not candidates:
            candidates.append(raw)
            if not low.endswith(".exe"):
                candidates.append(raw + ".exe")

        # 5. Check PATH and common install locations
        program_dirs = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))),
        ]
        for cand in candidates:
            if cand.endswith(":"):
                os.startfile(cand)
                time.sleep(0.35)
                return ActionResult(True, f"Opened {raw}.")
            found = shutil.which(cand)
            if found:
                subprocess.Popen([found], close_fds=True)
                for _ in range(8):
                    time.sleep(0.06)
                    if self._focus_window_win(query_variants):
                        break
                return ActionResult(True, f"Launched {raw} ({Path(found).name}).")
            # Try os.startfile for Windows App Paths registry entries (e.g. chrome.exe, notepad.exe, winword.exe)
            if cand.lower().endswith(".exe"):
                try:
                    os.startfile(cand)
                    for _ in range(8):
                        time.sleep(0.06)
                        if self._focus_window_win(query_variants):
                            break
                    return ActionResult(True, f"Launched {raw} ({cand}).")
                except OSError:
                    pass

        # 6. Search Start Menu shortcuts (.lnk) (cached 60s; Desktop scanned top-level only so
        # large folders on Desktop never cause multi-second stalls).
        token_sets = [
            [tok for tok in "".join(c if c.isalnum() else " " for c in q).split() if tok]
            for q in query_variants
        ]
        now_t = time.monotonic()
        cached_lnks: list[Path] | None = getattr(self, "_win_lnk_cache", None)
        cache_ts: float = float(getattr(self, "_win_lnk_cache_ts", 0.0) or 0.0)
        if cached_lnks is None or (now_t - cache_ts) > 60.0:
            found_lnks: list[Path] = []
            start_dirs = [
                Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
                Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming"))) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            ]
            for root in start_dirs:
                if not root.exists():
                    continue
                try:
                    found_lnks.extend(root.rglob("*.lnk"))
                except OSError:
                    continue
            desktop_dir = home / "Desktop"
            if desktop_dir.exists():
                try:
                    found_lnks.extend(desktop_dir.glob("*.lnk"))
                except OSError:
                    pass
            self._win_lnk_cache = found_lnks
            self._win_lnk_cache_ts = now_t
            cached_lnks = found_lnks

        best_lnk: tuple[int, Path] | None = None
        for lnk in cached_lnks:
            stem_low = lnk.stem.lower()
            if "uninstall" in stem_low or "卸载" in stem_low:
                continue
            if stem_low in query_variants:
                best_lnk = (100, lnk)
                break
            for q_str, tokens in zip(query_variants, token_sets):
                if tokens and all(tok in stem_low for tok in tokens):
                    score = 80 - abs(len(stem_low) - len(q_str))
                    if best_lnk is None or score > best_lnk[0]:
                        best_lnk = (score, lnk)
        search_tokens = token_sets[0] if token_sets else []
        if best_lnk is not None:
            os.startfile(str(best_lnk[1]))
            time.sleep(0.45)
            return ActionResult(True, f"Launched {best_lnk[1].stem}.")

        # Direct exe fallback in Program Files (e.g. C:\Program Files\Sublime Text\sublime_text.exe)
        for pdir in program_dirs:
            if not pdir.exists():
                continue
            try:
                for sub in pdir.iterdir():
                    if not sub.is_dir():
                        continue
                    sname = sub.name.lower()
                    if search_tokens and all(tok in sname for tok in search_tokens):
                        for cand in candidates:
                            if cand.lower().endswith(".exe"):
                                exe_path = sub / cand
                                if exe_path.exists():
                                    subprocess.Popen([str(exe_path)], close_fds=True)
                                    time.sleep(0.45)
                                    return ActionResult(True, f"Launched {raw} ({exe_path.name}).")
            except OSError:
                continue

        return ActionResult(
            False,
            f"Could not find installed application '{raw}'. Try pressing Win key to search for it.",
        )

    def _execute_windows(
        self,
        action: Action,
        speed: int,
        *,
        takeover_guard: bool = False,
    ) -> ActionResult:
        t = action.type
        try:
            if t == "open_app":
                return self._open_app_win(action.text or "")
            if t in {"click", "double_click", "right_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                button = "right" if t == "right_click" else "left"
                count = 2 if t == "double_click" else 1
                # Instant mode (speed <= 0) with takeover_guard teleports for ~15ms
                # and immediately restores the user's physical cursor position.
                restore = bool(takeover_guard and speed <= 0)
                self._click_win(
                    action.x,
                    action.y,
                    button,
                    count,
                    speed,
                    takeover_guard=takeover_guard,
                    restore_cursor=restore,
                )
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing move coordinates.")
                if takeover_guard:
                    self._move_to_win(action.x, action.y, speed, takeover_guard=True)
                else:
                    self._move_to_win(action.x, action.y, speed)
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                if takeover_guard:
                    self._move_to_win(action.x, action.y, speed, takeover_guard=True)
                else:
                    self._move_to_win(action.x, action.y, speed)
                _send_inputs([_mouse_input(MOUSEEVENTF_LEFTDOWN)])
                try:
                    cur = self._cursor_pos_win() or (action.x, action.y)
                    dx, dy = action.to_x - cur[0], action.to_y - cur[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    duration = max(0.05, min(0.6, dist / float(max(speed, 400))))
                    steps = max(2, min(60, int(duration / 0.01)))
                    for i in range(1, steps + 1):
                        frac = i / steps
                        tx = int(round(cur[0] + dx * frac))
                        ty = int(round(cur[1] + dy * frac))
                        _set_cursor_pos(tx, ty)
                        time.sleep(duration / steps)
                        if takeover_guard:
                            self._check_cursor_takeover_win(
                                (tx, ty),
                                threshold=16,
                                check_buttons=False,
                            )
                finally:
                    _send_inputs([_mouse_input(MOUSEEVENTF_LEFTUP)])
                return ActionResult(True, f"Dragged ({action.x}, {action.y}) → ({action.to_x}, {action.to_y}).")
            if t == "scroll":
                if action.x is not None and action.y is not None:
                    if takeover_guard:
                        self._move_to_win(action.x, action.y, speed, takeover_guard=True)
                    else:
                        self._move_to_win(action.x, action.y, speed)
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                direction = -120 if amount > 0 else 120  # positive action.amount = scroll down
                for _ in range(abs(amount)):
                    _send_inputs([_mouse_input(MOUSEEVENTF_WHEEL, data=direction)])
                    time.sleep(0.012)
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                self._type_win(action.text or "")
                return ActionResult(True, f"Typed {len(action.text or '')} characters.")
            if t == "key":
                self._press_chord_win(action.keys or "")
                return ActionResult(True, f"Pressed {action.keys}.")
        except _MouseTakeoverError as exc:
            return ActionResult(False, str(exc), cancelled=True)
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        return ActionResult(False, f"Unsupported action: {t}")

    # ------------------------------------------------------- macOS / Linux
    @staticmethod
    def _run(cmd: list[str], *, timeout: int = 10) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, check=True, timeout=timeout, capture_output=True)

    @staticmethod
    def _applescript_escape(text: str) -> str:
        return (
            text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\r\n", "\\n")
            .replace("\r", "\\n")
            .replace("\n", "\\n")
        )

    def _require(self, tool: str) -> str:
        exe = shutil.which(tool)
        if not exe:
            raise RuntimeError(f"'{tool}' is required for real desktop control on this platform (install it and retry).")
        return exe

    def _execute_mac(self, action: Action, speed: int) -> ActionResult:
        t = action.type
        try:
            if t == "open_app":
                raw = (action.text or "").strip()
                if not raw:
                    return ActionResult(False, "Missing app name for open_app.")
                if raw.lower().startswith(("http://", "https://")):
                    self._run(["open", raw])
                else:
                    self._run(["open", "-a", raw])
                time.sleep(0.35)
                return ActionResult(True, f"Opened {raw}.")
            if t in {"click", "double_click", "right_click"}:
                cliclick = self._require("cliclick")
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                cp = f"{int(action.x)},{int(action.y)}"
                if t == "right_click":
                    cmd = f"rc:{cp}"
                elif t == "double_click":
                    cmd = f"dc:{cp}"
                else:
                    cmd = f"c:{cp}"
                self._run([cliclick, "w:120", "m:" + cp, cmd])
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                cliclick = self._require("cliclick")
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing move coordinates.")
                self._run([cliclick, f"m:{int(action.x)},{int(action.y)}"])
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                cliclick = self._require("cliclick")
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                try:
                    self._run(
                        [
                            cliclick,
                            f"m:{int(action.x)},{int(action.y)}",
                            "dd:.",
                            f"m:{int(action.to_x)},{int(action.to_y)}",
                            "du:.",
                        ]
                    )
                except Exception:
                    try:
                        self._run([cliclick, "du:."])
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                return ActionResult(True, f"Dragged to ({action.to_x}, {action.to_y}).")
            if t == "scroll":
                cliclick = self._require("cliclick")
                if action.x is not None and action.y is not None:
                    self._run([cliclick, f"m:{int(action.x)},{int(action.y)}"])
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                direction = "d" if amount > 0 else "u"  # cliclick: w: wait, kd/ku; scrolling via "w" unsupported
                # cliclick has no scroll verb; fall back to System Events arrow/wheel via osascript.
                script = f'tell application "System Events" to scroll {direction} {abs(amount)}'
                self._run(["osascript", "-e", script])
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                text = action.text or ""
                escaped = self._applescript_escape(text)
                self._run(["osascript", "-e", f'tell application "System Events" to keystroke "{escaped}"'])
                return ActionResult(True, f"Typed {len(text)} characters.")
            if t == "key":
                self._press_chord_mac(action.keys or "")
                return ActionResult(True, f"Pressed {action.keys}.")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        return ActionResult(False, f"Unsupported action: {t}")

    def _press_chord_mac(self, combo: str) -> None:
        tokens = [tok.strip().lower() for tok in combo.replace(" ", "+").split("+") if tok.strip()]
        mods = {"ctrl": "control down", "control": "control down", "shift": "shift down", "alt": "option down", "option": "option down", "cmd": "command down", "command": "command down"}
        using = [mods[tok] for tok in tokens[:-1] if tok in mods]
        key = tokens[-1] if tokens else ""
        special = {"enter": "return", "return": "return", "esc": "escape", "escape": "escape", "tab": "tab", "space": "space", "delete": "delete", "backspace": "delete", "up": "up arrow", "down": "down arrow", "left": "left arrow", "right": "right arrow"}
        key_map = {"up arrow": 126, "down arrow": 125, "left arrow": 123, "right arrow": 124, "return": 36, "escape": 53, "tab": 48, "space": 49, "delete": 51}
        key_name = special.get(key, key)
        if key_name in key_map:
            script = f'tell application "System Events" to key code {key_map[key_name]}' + (f" using {{{', '.join(using)}}}" if using else "")
        else:
            escaped_key = self._applescript_escape(key_name)
            script = f'tell application "System Events" to keystroke "{escaped_key}"' + (f" using {{{', '.join(using)}}}" if using else "")
        self._run(["osascript", "-e", script])

    def _execute_linux(self, action: Action, speed: int) -> ActionResult:
        t = action.type
        try:
            if t == "open_app":
                raw = (action.text or "").strip()
                if not raw:
                    return ActionResult(False, "Missing app name for open_app.")
                exe = shutil.which(raw)
                if exe:
                    subprocess.Popen([exe], close_fds=True)
                else:
                    self._run([self._require("xdg-open"), raw])
                time.sleep(0.35)
                return ActionResult(True, f"Opened {raw}.")
            xdotool = self._require("xdotool")
            if t in {"click", "double_click", "right_click"}:
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing click coordinates.")
                button = 3 if t == "right_click" else 1
                repeat = 2 if t == "double_click" else 1
                self._run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                self._run([xdotool, "click", "--repeat", str(repeat), "--delay", "60", str(button)])
                return ActionResult(True, f"{t.replace('_', ' ')} at ({action.x}, {action.y}).")
            if t == "move":
                if action.x is None or action.y is None:
                    return ActionResult(False, "Missing move coordinates.")
                self._run([xdotool, "mousemove", "--sync", str(int(action.x)), str(int(action.y))])
                return ActionResult(True, f"Moved cursor to ({action.x}, {action.y}).")
            if t == "drag":
                if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
                    return ActionResult(False, "Missing drag coordinates.")
                self._run([xdotool, "mousemove", "--sync", str(int(action.x)), str(int(action.y))])
                self._run([xdotool, "mousedown", "1"])
                try:
                    self._run([xdotool, "mousemove", "--sync", str(int(action.to_x)), str(int(action.to_y))])
                except Exception:
                    try:
                        self._run([xdotool, "mouseup", "1"])
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                self._run([xdotool, "mouseup", "1"])
                return ActionResult(True, f"Dragged to ({action.to_x}, {action.to_y}).")
            if t == "scroll":
                if action.x is not None and action.y is not None:
                    self._run([xdotool, "mousemove", "--sync", str(action.x), str(action.y)])
                amount = int(action.amount or 0)
                if amount == 0:
                    return ActionResult(True, "Scrolled 0.")
                button = 5 if amount > 0 else 4
                for _ in range(abs(amount)):
                    self._run([xdotool, "click", str(button)])
                return ActionResult(True, f"Scrolled {amount:+d}.")
            if t == "type":
                text = action.text or ""
                if text:
                    self._run([xdotool, "type", "--clearmodifiers", "--delay", "3", "--", text], timeout=30)
                return ActionResult(True, f"Typed {len(text)} characters.")
            if t == "key":
                tokens = [tok.strip().lower() for tok in (action.keys or "").replace(" ", "+").split("+") if tok.strip()]
                alias = {"ctrl": "ctrl", "control": "ctrl", "enter": "Return", "return": "Return", "esc": "Escape", "escape": "Escape", "delete": "Delete", "del": "Delete", "backspace": "BackSpace", "tab": "Tab", "space": "space", "up": "Up", "down": "Down", "left": "Left", "right": "Right"}
                combo = "+".join(alias.get(tok, tok) for tok in tokens)
                self._run([xdotool, "key", "--clearmodifiers", combo])
                return ActionResult(True, f"Pressed {action.keys}.")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(False, f"Input injection failed: {type(exc).__name__}: {exc}")
        return ActionResult(False, f"Unsupported action: {t}")

    # ------------------------------------------------------- overlay & utils
    def _get_overlay(self) -> ScreenOverlay | None:
        if self._overlay is not None:
            return self._overlay
        with self._overlay_lock:
            if self._overlay is None:
                try:
                    self._overlay = ScreenOverlay(*self._size)
                except Exception:  # noqa: BLE001
                    self._overlay = None
            return self._overlay

    def clear_annotations(self) -> None:
        if self._overlay is not None:
            self._overlay.clear()

    def metadata(self) -> dict[str, Any]:
        info: dict[str, Any] = {"mode": "real"}
        if IS_WIN:
            try:
                hwnd = _user32.GetForegroundWindow()
                length = _user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    _user32.GetWindowTextW(hwnd, buf, length + 1)
                    info["active_window"] = buf.value
            except Exception:  # noqa: BLE001
                pass
        return info

    def ui_elements(self) -> list[dict[str, Any]]:
        """Cached UIAutomation elements of the foreground window (best-effort).

        Extraction runs at most ~1.5 times/second and fails open to [] when the
        optional ``uiautomation`` package is unavailable.
        """
        if not IS_WIN:
            return []
        now = time.monotonic()
        cached = getattr(self, "_uia_elements", None)
        cached_at = float(getattr(self, "_uia_elements_at", 0.0) or 0.0)
        if isinstance(cached, list) and (now - cached_at) < 0.75:
            return cached
        try:
            from ..ui_elements import extract_uia_elements

            elements = extract_uia_elements()
        except Exception:  # noqa: BLE001
            elements = []
        self._uia_elements = elements
        self._uia_elements_at = now
        return elements

    def describe_point(self, x: int, y: int) -> str | None:
        if not IS_WIN:
            return None
        try:
            from ..ui_elements import describe_point_from_elements

            return describe_point_from_elements(self.ui_elements(), x, y)
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------- global double-Esc stop
    def start_esc_watcher(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Call *callback* (from a watcher thread) when Esc is pressed twice within 1s."""
        if not IS_WIN:
            return lambda: None
        stop = threading.Event()

        def run() -> None:
            presses: list[float] = []
            prev_down = False
            while not stop.wait(0.03):
                try:
                    down = bool(_user32.GetAsyncKeyState(0x1B) & 0x8000)
                except Exception:  # noqa: BLE001
                    return
                if down and not prev_down:
                    now = time.monotonic()
                    presses = [t for t in presses if now - t <= 1.0]
                    presses.append(now)
                    if len(presses) >= 2:
                        presses.clear()
                        try:
                            callback()
                        except Exception:  # noqa: BLE001
                            pass
                prev_down = down

        thread = threading.Thread(target=run, name="openskydive-esc-watcher", daemon=True)
        thread.start()
        self._esc_stop = stop

        def stopper() -> None:
            stop.set()

        return stopper

    def close(self) -> None:
        if self._esc_stop is not None:
            self._esc_stop.set()
        hook = getattr(self, "_mouse_hook", None)
        if hook is not None:
            hook.close()
            self._mouse_hook = None
        if self._overlay is not None:
            self._overlay.close()
            self._overlay = None
        dxcam_lock = getattr(self, "_dxcam_lock", None)
        if dxcam_lock is not None:
            with dxcam_lock:
                cam = getattr(self, "_dxcam", None)
                self._dxcam = None
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:  # noqa: BLE001
                        pass
