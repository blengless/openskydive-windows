"""Local MCP adapter for Windows controls in an app-authorized window."""
import asyncio
import json
import os
import platform
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


PROTOCOL = '2024-11-05'
ACTIONS = {
    'click': ('Click', 'desktop_click'),
    'set_value': ('SetValue', 'desktop_set_value'),
    'select': ('Select', 'desktop_select'),
    'check': ('Toggle', 'desktop_check'),
    'uncheck': ('Toggle', 'desktop_uncheck'),
}
VALUE_ACTIONS = frozenset(('set_value', 'select'))
WRITABLE_ROLES = frozenset(('textfield', 'textarea', 'textbox', 'combobox', 'spinbutton', 'slider'))
VISIBLE_STATES = ('checked', 'unchecked', 'mixed', 'selected', 'expanded', 'collapsed', 'focused')
REF = re.compile(r'@[a-zA-Z0-9]+:e[0-9]+')
UNAVAILABLE = '未找到 agent-desktop。请使用当前 Windows 账户已安装的版本。'


def find_agent_desktop():
    """Resolve a native binary, including the executable behind an npm shim."""
    override = os.environ.get('AGENT_DESKTOP_EXE', '').strip()
    if override:
        path = Path(override)
        return path.resolve() if path.is_absolute() and path.suffix.lower() == '.exe' and path.is_file() else None
    arch = 'arm64' if platform.machine().lower() in ('arm64', 'aarch64') else 'x64'
    binary_name = f'agent-desktop-win32-{arch}.exe'
    for entry in os.get_exec_path():
        folder = Path(entry.strip('"'))
        if not folder.is_absolute():
            continue
        for name in ('agent-desktop.exe', binary_name):
            binary = folder / name
            if binary.is_file():
                return binary.resolve()
        if any((folder / shim).is_file() for shim in ('agent-desktop.cmd', 'agent-desktop.ps1')):
            binary = folder / 'node_modules' / 'agent-desktop' / 'bin' / binary_name
            if binary.is_file():
                return binary.resolve()
    return None


class AgentDesktopError(ValueError):
    def __init__(self, message, *, uncertain=False):
        super().__init__(message)
        self.uncertain = uncertain


class TransportError(Exception):
    pass


@dataclass(frozen=True)
class Control:
    name: str
    role: str
    actions: tuple[str, ...]
    _ref: str
    states: tuple[str, ...] = ()


@dataclass(frozen=True)
class DesktopObservation:
    hwnd: int
    window_id: str
    title: str
    controls: dict[str, Control]

    def prompt(self):
        """Bound the data given to the planner, excluding element values and raw refs."""
        controls = []
        for alias, item in self.controls.items():
            record = {'id': alias, 'name': item.name, 'role': item.role, 'actions': item.actions}
            if item.states:
                record['states'] = item.states
            controls.append(record)
        return json.dumps({'title': self.title, 'controls': controls}, ensure_ascii=False)


def collect_controls(root):
    controls = {}
    children = root.get('children')
    nodes = list(reversed(children)) if isinstance(children, list) else []
    while nodes and len(controls) < 80:
        node = nodes.pop()
        if not isinstance(node, dict):
            continue
        children = node.get('children')
        if isinstance(children, list):
            nodes.extend(reversed(children))
        role, name, ref = (node.get(field) for field in ('role', 'name', 'ref_id'))
        available = node.get('available_actions')
        states = node.get('states')
        states = states if isinstance(states, list) else []
        if (not all(isinstance(field, str) for field in (role, name, ref)) or not name.strip()
                or not REF.fullmatch(ref) or not isinstance(available, list)
                or node.get('is_password') is True or role.lower() in ('password', 'passwordfield')
                or any(state in states for state in ('disabled', 'offscreen', 'protected', 'password'))):
            continue
        actions = tuple(action for action, (advertised, _) in ACTIONS.items()
                        if advertised in available and (action != 'set_value' or role in WRITABLE_ROLES))
        if actions:
            visible = tuple(state for state in VISIBLE_STATES if state in states)
            controls[str(len(controls) + 1)] = Control(name.strip()[:100], role[:40], actions, ref, visible)
    return controls


class AgentDesktop:
    """One headless stdio MCP connection, serialized until each call settles."""
    def __init__(self, executable=None):
        self.executable = Path(executable) if executable else None
        self._lock = asyncio.Lock()
        self._sequence = 0
        self._process = None
        self._state = None
        self._observation = None

    @property
    def available(self):
        if self.executable is None:
            self.executable = find_agent_desktop()
        return self.executable is not None and self.executable.is_file()

    async def observe(self, hwnd):
        if not isinstance(hwnd, int) or hwnd <= 0:
            raise AgentDesktopError('没有可供 MCP 查看且已授权的活动窗口。')
        window_id = f'w-{hwnd}'
        async with self._lock:
            self._observation = None
            await self._connect()
            data = await self._call('desktop_snapshot', {
                'window_id': window_id, 'surface': 'window', 'interactive_only': True,
                'compact': True, 'max_depth': 10, 'timeout_ms': 1800,
            })
            window, tree = data.get('window'), data.get('tree')
            if not isinstance(window, dict) or window.get('id') != window_id or not isinstance(tree, dict):
                raise AgentDesktopError('MCP 返回了不同的窗口或无法读取控件。')
            title = str(window.get('title') or '')[:120]
            observation = DesktopObservation(hwnd, window_id, title, collect_controls(tree))
            self._observation = observation
            return observation

    async def act(self, observation, alias, operation, value='', *, before_send=None):
        async with self._lock:
            if observation is not self._observation:
                raise AgentDesktopError('控件清单已过期，请重新观察当前窗口。')
            control = observation.controls.get(alias) if isinstance(alias, str) else None
            if not control or operation not in control.actions:
                raise AgentDesktopError('MCP 动作与本次授权的控件不匹配。')
            arguments = {'ref_id': control._ref, 'timeout_ms': 1800}
            if operation in VALUE_ACTIONS:
                if not isinstance(value, str) or len(value) > 2000:
                    raise AgentDesktopError('MCP 控件输入超过长度限制或格式不正确。')
                arguments['value'] = value
            if before_send is not None:
                before_send()
            self._observation = None
            result = await self._call(ACTIONS[operation][1], arguments, mutation=True)
            disposition = result.get('disposition')
            delivery = disposition.get('delivery') if isinstance(disposition, dict) else None
            if delivery not in ('not_delivered', 'delivered_verified', 'delivered_unverified'):
                raise AgentDesktopError('MCP 动作回执不明，请核对窗口后再发指令。', uncertain=True)
            return {'disposition': {'delivery': delivery}}

    async def close(self):
        async with self._lock:
            await self._disconnect()

    async def _connect(self):
        if self._process is not None and self._process.returncode is None:
            return
        await self._disconnect()
        if not self.available:
            raise AgentDesktopError(UNAVAILABLE)
        try:
            # Keep refs out of the user-wide agent-desktop namespace.
            self._state = tempfile.TemporaryDirectory(
                prefix='openskydive-mcp-', dir=Path.home(), ignore_cleanup_errors=True)
            env = {key: val for key, val in os.environ.items() if not key.startswith('AGENT_DESKTOP_')}
            env['AGENT_DESKTOP_HOME'] = str(Path(self._state.name) / 'state')
            self._process = await asyncio.create_subprocess_exec(
                str(self.executable), 'mcp', env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), limit=4 * 1024 * 1024,
            )
            async with asyncio.timeout(4):
                result = await self._request('initialize', {
                    'protocolVersion': PROTOCOL, 'capabilities': {},
                    'clientInfo': {'name': 'OpenSkydive Windows', 'version': '0.1'},
                })
                capabilities, server = result.get('capabilities'), result.get('serverInfo')
                if (result.get('protocolVersion') != PROTOCOL or not isinstance(capabilities, dict)
                        or 'tools' not in capabilities or not isinstance(server, dict)
                        or server.get('name') != 'agent-desktop'):
                    raise TransportError
                await self._write({'method': 'notifications/initialized'})
        except asyncio.CancelledError:
            await self._disconnect()
            raise
        except (OSError, TransportError, TimeoutError):
            await self._disconnect()
            raise AgentDesktopError('无法连接本机 agent-desktop MCP，请检查已安装版本。') from None

    async def _disconnect(self):
        process, self._process = self._process, None
        state, self._state = self._state, None
        self._observation = None
        try:
            if process is not None:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                # Drain stdout even after killing the process. A full read
                # pipe can otherwise delay completion of subprocess.wait().
                await process.communicate()
        finally:
            if state is not None:
                await asyncio.to_thread(state.cleanup)

    async def _call(self, tool, arguments, *, mutation=False):
        try:
            async with asyncio.timeout(4):
                result = await self._request('tools/call', {'name': tool, 'arguments': arguments})
            envelope = result.get('structuredContent')
            if envelope is None:
                envelope = json.loads(result['content'][0]['text'])
            if not isinstance(envelope, dict) or not isinstance(envelope.get('ok'), bool):
                raise TransportError
        except asyncio.CancelledError:
            # Retire the subprocess before releasing the lock. The canceled
            # action may already have been delivered and must never be retried.
            await self._disconnect()
            raise
        except (OSError, TimeoutError, TransportError, ValueError, KeyError, TypeError, IndexError):
            await self._disconnect()
            message = ('MCP 动作回执不明，请核对窗口后再发指令。' if mutation
                       else 'MCP 无法读取当前窗口的控件。')
            raise AgentDesktopError(message, uncertain=mutation) from None
        if not envelope['ok']:
            error = envelope.get('error')
            error = error if isinstance(error, dict) else {}
            disposition = error.get('disposition')
            disposition = disposition if isinstance(disposition, dict) else {}
            uncertain = mutation and disposition.get('delivery') != 'not_delivered'
            if uncertain:
                message = 'MCP 动作可能已执行，请核对窗口。'
            elif error.get('code') in ('STALE_REF', 'AMBIGUOUS_TARGET'):
                message = '窗口控件已经变化，请重新观察。'
            elif mutation:
                message = 'Windows 控件未接受这次 MCP 操作。'
            else:
                message = 'MCP 无法读取当前窗口的控件。'
            raise AgentDesktopError(message, uncertain=uncertain)
        data = envelope.get('data')
        if not isinstance(data, dict):
            message = 'MCP 返回的数据无法使用。'
            raise AgentDesktopError(message, uncertain=mutation)
        return data

    async def _write(self, message):
        payload = json.dumps({'jsonrpc': '2.0', **message}, ensure_ascii=False)
        self._process.stdin.write((payload + '\n').encode('utf8'))
        await self._process.stdin.drain()

    async def _request(self, method, params):
        self._sequence += 1
        sequence = self._sequence
        await self._write({'id': sequence, 'method': method, 'params': params})
        try:
            while line := await self._process.stdout.readline():
                message = json.loads(line)
                if not isinstance(message, dict) or message.get('jsonrpc') != '2.0':
                    break
                if 'id' not in message and 'method' in message:
                    continue
                result = message.get('result')
                if message.get('id') == sequence and isinstance(result, dict):
                    return result
                break
        except ValueError:
            pass
        raise TransportError
