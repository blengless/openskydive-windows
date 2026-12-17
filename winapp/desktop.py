"""Selected-window capture and input routing in physical screen coordinates."""
import ctypes
import os
import re
from dataclasses import dataclass

import win32con as wc
import win32gui as gui
import win32process
import win32ui
from PIL import Image

from openskydive.actions import Action, model_screen_size, normalize_action, rescale_action_to_screen
from openskydive.backends.base import encode_jpeg
from openskydive.backends.real import RealRuntime
from openskydive.safety import SafetyPolicy

user32 = ctypes.windll.user32
user32.GetAncestor.restype = ctypes.c_void_p
MODES = ['仅观察与教学', '单窗口', '指定应用', '完整桌面', '自定义']


def pid(hwnd):
    return win32process.GetWindowThreadProcessId(hwnd)[1]


def windows():
    out = []
    def visit(h, _):
        if not gui.IsWindowVisible(h) or gui.IsIconic(h) or pid(h) == os.getpid():
            return
        title = gui.GetWindowText(h).strip()
        if title and gui.GetClassName(h) not in ('Progman', 'WorkerW', 'Shell_TrayWnd'):
            out.append((h, title))
    gui.EnumWindows(visit, None)
    return out


def window_image(hwnd, w, h):
    # Rendering the authorized HWND into its own DC avoids copying overlapping windows.
    handle = gui.GetWindowDC(hwnd)
    src = win32ui.CreateDCFromHandle(handle)
    dst = src.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    try:
        bmp.CreateCompatibleBitmap(src, w, h)
        old = dst.SelectObject(bmp)
        try:
            if not user32.PrintWindow(ctypes.c_void_p(hwnd), ctypes.c_void_p(dst.GetSafeHdc()), 2):
                raise ValueError('该窗口不支持独立捕获，请选择其他窗口。')
            img = Image.frombuffer('RGB', (w,h), bmp.GetBitmapBits(True), 'raw', 'BGRX', 0, 1)
            if not img.getbbox():
                raise ValueError('窗口返回了黑屏。请还原窗口，或选择其他窗口。')
            return img
        finally:
            dst.SelectObject(old)
    finally:
        gui.DeleteObject(bmp.GetHandle())
        dst.DeleteDC()
        src.DeleteDC()
        gui.ReleaseDC(hwnd, handle)


@dataclass
class Frame:
    hwnd: int
    rect: tuple
    jpeg: bytes
    size: tuple

    def action(self, data):
        w, h = self.size
        act = normalize_action(data)
        if act.type == 'scroll':
            if act.x is None or act.y is None:
                act.x, act.y = w//2, h//2
            act.amount = max(-8, min(8, act.amount))
        for x, y in ((act.x, act.y), (act.to_x, act.to_y)):
            if (x is not None or y is not None) and not (x is not None and y is not None and 0 <= x < w and 0 <= y < h):
                raise ValueError('模型给出的坐标超出授权画面，已取消动作。')
        x, y, r, b = self.rect
        act = rescale_action_to_screen(act, self.size, (r-x,b-y))
        for k, off in [('x',x),('y',y),('to_x',x),('to_y',y)]:
            if getattr(act,k) is not None:
                setattr(act,k,getattr(act,k)+off)
        return act


class Scope:
    def __init__(self, mode, handles, custom=None):
        self.mode = mode
        self.previous = 0
        self.allowed = {h:pid(h) for h in handles if gui.IsWindow(h) and pid(h)!=os.getpid()}
        self.current = next(iter(self.allowed),0)
        self.custom = custom or set()
        if mode!=3 and not self.current:
            raise ValueError('请先选择要共享的窗口。')

    def valid(self,h):
        return gui.IsWindow(h) and not gui.IsIconic(h) and gui.IsWindowVisible(h) and self.allowed.get(h)==pid(h)

    def pick(self,h):
        if not self.valid(h):
            raise ValueError('目标窗口已关闭、最小化或超出授权范围。')
        self.current=h

    def control_window(self):
        foreground = gui.GetForegroundWindow()
        if self.mode == 3:
            hwnd = foreground
            if hwnd and gui.IsWindow(hwnd) and gui.IsWindowVisible(hwnd) and not gui.IsIconic(hwnd) and pid(hwnd) != os.getpid():
                return hwnd
            return None
        if self.mode in (2,4) and self.valid(foreground):
            self.pick(foreground)
        return self.current if self.valid(self.current) else None

    def guard_control(self, hwnd, identity, operation, name, label, value, strict):
        if self.mode == 0:
            raise ValueError('观察模式仅允许回答与标注。')
        if (not hwnd or not gui.IsWindow(hwnd) or not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd)
                or identity == os.getpid() or identity != pid(hwnd) or hwnd != gui.GetForegroundWindow()
                or (self.mode != 3 and not self.valid(hwnd))):
            raise ValueError('目标窗口已变化，请切回授权窗口再继续。')
        group = '键盘' if operation == 'set_value' else '鼠标'
        if self.mode == 4 and group not in self.custom:
            raise ValueError('自定义权限未开启'+group+'操作。')
        act = Action('type' if group == '键盘' else 'click', text=value, label=f'{name} {label}')
        return self._needs_confirmation(hwnd, act, strict, group)

    def activate(self):
        if self.mode==3:
            foreground=gui.GetForegroundWindow()
            if foreground and gui.IsWindow(foreground) and pid(foreground)!=os.getpid():
                self.previous=foreground
                return
            h=self.previous
            if h and gui.IsWindow(h) and gui.IsWindowVisible(h) and not gui.IsIconic(h) and pid(h)!=os.getpid():
                try:
                    gui.SetForegroundWindow(h)
                except gui.error:
                    pass
        else:
            self.pick(self.current)
            try:
                gui.SetForegroundWindow(self.current)
            except gui.error:
                pass

    async def capture(self, runtime, switch=True):
        import asyncio
        if self.mode==3:
            img = await runtime.capture()
            rect = (0,0,*img.size)
            hwnd = gui.GetForegroundWindow()
            if hwnd and gui.IsWindow(hwnd) and pid(hwnd)!=os.getpid():
                self.previous=hwnd
        else:
            fg = gui.GetForegroundWindow()
            if switch and self.mode in (2,4) and self.valid(fg):
                self.pick(fg)
            hwnd = self.current
            self.pick(hwnd)
            rect = gui.GetWindowRect(hwnd)
            x,y,r,b = rect
            if r<=x or b<=y:
                raise ValueError('请先还原目标窗口。')
            img = await asyncio.to_thread(window_image, hwnd,r-x,b-y)
            self.pick(hwnd)
            if rect != gui.GetWindowRect(hwnd):
                raise ValueError('截图期间窗口位置已变，请重试。')
        size = model_screen_size(img.size)
        jpeg = await asyncio.to_thread(self.encode, img, size)
        return Frame(hwnd,rect,jpeg,size)

    @staticmethod
    def encode(img,size):
        if img.size != size:
            img = img.resize(size)
        return encode_jpeg(img,quality=84)

    def guard(self,frame,act,strict):
        if act.type=='annotate':
            return False
        if self.mode==0:
            raise ValueError('观察模式仅允许回答与标注。')
        if act.type not in ('click','double_click','right_click','move','scroll','drag','type','key'):
            raise ValueError('此动作未授权。')
        group = '键盘' if act.type in ('type','key') else '鼠标'
        if self.mode==4 and group not in self.custom:
            raise ValueError('自定义权限未开启'+group+'操作。')
        fg = gui.GetForegroundWindow()
        if not fg or fg!=frame.hwnd or (pid(fg)==os.getpid() and not (self.mode==3 and group=='鼠标')):
            raise ValueError('焦点已变化。请切回目标窗口再继续。')
        if self.mode!=3:
            self.pick(fg)
            if gui.GetWindowRect(fg)!=frame.rect:
                raise ValueError('窗口已移动，请重新观察。')
            if act.type=='key' and not re.fullmatch(r'(?:(?:ctrl|shift)\+)*(?:[acvxyz]|home|end|left|right|up|down|space|backspace|tab|enter|delete|esc|pageup|pagedown)',act.keys,re.I):
                raise ValueError('窗口模式不允许此快捷键。')
            if act.type=='drag':
                raise ValueError('跨位置拖放仅在完整桌面模式可用。')
        if group=='鼠标':
            hit = gui.WindowFromPoint((act.x,act.y))
            root = user32.GetAncestor(ctypes.c_void_p(hit),2) or hit
            if not root or pid(root)==os.getpid() or (self.mode!=3 and root!=fg):
                raise ValueError('落点被遮挡或在授权窗口外，已拦截。')
            if self.mode==3:
                fg=root
        if act.type=='drag':
            self.guard(frame,Action('move',x=act.to_x,y=act.to_y),strict)
        return self._needs_confirmation(fg, act, strict, group)

    def _needs_confirmation(self, fg, act, strict, group):
        title = gui.GetWindowText(fg)
        if re.search(r'powershell|cmd\.exe|命令提示符|terminal|终端',title+' '+gui.GetClassName(fg),re.I) and '终端' not in self.custom:
            raise ValueError('当前任务未授权操作终端窗口。')
        verdict = SafetyPolicy('strict' if strict else 'balanced').assess(act,point_context=act.label,active_window=title)
        if verdict.decision=='block':
            raise ValueError('安全策略已阻止此动作。')
        # Desktop access is a session grant. Strict mode is the only per-step
        # prompt in this scope. Focus, target and hard blocks are checked above.
        if self.mode==3:
            return strict
        risky = re.search('发送|提交|购买|支付|转账|删除|安装|卸载|格式化|确认订单|永久|send|submit|delete|payment|purchase|enter', (act.label or '')+' '+(act.keys or ''),re.I)
        return bool(strict or risky or verdict.decision=='confirm' or group=='键盘')


class Desktop(RealRuntime):
    # Extra check after animated cursor movement and before the actual click.
    interrupt = None
    before_input = None
    relaxed_motion = False

    def button_seq(self):
        hook = self._mouse_hook
        return hook.button_seq if hook and hook.active else 0

    def _check_cursor_takeover_win(self, *args, **kwargs):
        if self.interrupt and self.interrupt.is_set():
            raise RuntimeError('操作已中止')
        # Ignore mere motion events in full desktop mode; the actual cursor
        # must still be within tolerance, and physical clicks always yield.
        if self.relaxed_motion and kwargs.get('check_buttons', True):
            kwargs['start_phys_seq'] = None
        return super()._check_cursor_takeover_win(*args, **kwargs)

    def _move_to_win(self,*args,**kwargs):
        result=super()._move_to_win(*args,**kwargs)
        if self.before_input:
            self.before_input()
        return result

    def _type_win(self,text):
        for i in range(0,len(text),4):
            if self.before_input:
                self.before_input()
            super()._type_win(text[i:i+4])
