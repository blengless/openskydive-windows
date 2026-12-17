"""Resolve application names locally. Never interpret a prompt as a command line."""
import os
from pathlib import Path
import re
import subprocess
import threading
import unicodedata


BUILTIN = {
    '记事本': 'notepad.exe', '计算器': 'calc.exe', '画图': 'mspaint.exe',
    '文件资源管理器': 'explorer.exe', '控制面板': 'control.exe',
    '任务管理器': 'taskmgr.exe', '截图工具': 'SnippingTool.exe',
}
ALIASES = {
    'notepad': '记事本', 'calc': '计算器', 'calculator': '计算器', 'paint': '画图',
    '资源管理器': '文件资源管理器', '文件管理器': '文件资源管理器', 'explorer': '文件资源管理器',
    '我的电脑': '文件资源管理器', '此电脑': '文件资源管理器', '系统设置': '设置',
    'windows设置': '设置', '微信电脑版': '微信', 'wechat': '微信', 'weixin': '微信',
    'edge': 'Microsoft Edge', 'edge浏览器': 'Microsoft Edge', '微软浏览器': 'Microsoft Edge',
    '谷歌浏览器': 'Google Chrome', 'chrome': 'Google Chrome', 'vscode': 'Visual Studio Code',
    '火狐浏览器': 'Firefox', '终端': 'Windows Terminal', 'windows终端': '终端',
}


def key(name):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', name)).casefold()


def installed_apps():
    import pythoncom
    from win32com.client.dynamic import Dispatch
    pythoncom.CoInitialize()
    try:
        folder = Dispatch('Shell.Application').NameSpace('shell:AppsFolder')
        entries = {}
        for item in folder.Items():
            try:
                name, appid = item.Name, item.Path
            except pythoncom.com_error:
                continue
            if not name or not appid or re.search(r'卸载|uninstall|移除|unins\d*\b',name,re.I):
                continue
            entries.setdefault(key(name), set()).add((name, appid))
        return {k: next(iter(v)) for k, v in entries.items() if len(v)==1}
    finally:
        pythoncom.CoUninitialize()


class AppIndex:
    def __init__(self):
        self.entries = {}
        self.ready = threading.Event()
        self.failed = False
        self.started = False

    def warm(self):
        if self.started:
            return
        self.started=True
        def run():
            try:
                self.entries = installed_apps()
            except Exception:
                self.failed = True
            finally:
                self.ready.set()
        threading.Thread(target=run, name='InstalledApps', daemon=True).start()

    def resolve(self, name):
        token = key(name)
        candidates = [token]
        if token=='浏览器':
            candidates.extend(('microsoftedge','googlechrome','firefox'))
        if token in ALIASES:
            candidates.append(key(ALIASES[token]))
        for candidate in candidates:
            if candidate in BUILTIN:
                return candidate
            if candidate in self.entries:
                return self.entries[candidate][0]
        return None


apps = AppIndex()


def launch_app(name):
    if name in BUILTIN:
        base = Path(os.environ['SystemRoot'])
        if BUILTIN[name] != 'explorer.exe':
            base /= 'System32'
        return subprocess.Popen([str(base / BUILTIN[name])])
    resolved = apps.entries.get(key(name))
    if not resolved or resolved[0] != name:
        raise FileNotFoundError('应用未注册')
    # Only Windows-supplied identifiers reach ShellExecute, with no arguments.
    os.startfile('shell:AppsFolder\\' + resolved[1])


_PREFIX = re.compile(r'^(?:(?:你好|麻烦你?|请你?|可以|能不能|帮我|给我|帮忙|现在|先|再|我想|直接|用终端|通过终端|在电脑上|在桌面上)[，, ]*)*')
_OPEN = re.compile(r'^(?:打开|启动|运行|开启|调出)(?:一下|下|一个)?(.+)$')
_NEXT = re.compile(r'(?:(?:[，,。；;]\s*)(?:然后|接着|并且|再|并)?|然后|接着|并且|并(?=在|帮|输入|搜索|点击|打开|新建|写|给)|再(?=打开|输入|搜索|点击|新建|写|给))')


def parse_launch(text):
    """Return a candidate name and remaining task; do not guess by substring."""
    text = _PREFIX.sub('',text.strip().rstrip('。！!？?，, '))
    text = re.sub(r'^(打开|启动|运行)(?:一下)?[，, ]+',r'\1',text)
    parts = _NEXT.split(text, maxsplit=1)
    first = parts[0].strip()
    match = _OPEN.fullmatch(first) or re.fullmatch(r'(?:把|将)(.+?)(?:打开|启动)(?:一下)?',first)
    if not match:
        return None, ''
    name = re.sub(r'(?:这个软件|这个应用|好吗|可以吗|好不好|吧|一下)$','',match.group(1)).strip(' “”「」\"')
    return name, parts[1].strip() if len(parts)>1 else ''
