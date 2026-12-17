"""Per-user relay profiles. No fallback to environment keys or other hosts."""
import asyncio
import base64
import json
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from ipaddress import ip_address
from urllib.request import getproxies, proxy_bypass
from contextlib import contextmanager
from urllib.parse import urlsplit, urlunsplit, urlencode
from uuid import uuid4

import aiohttp
import win32crypt

from openskydive.providers.realtime import OpenAIRealtimeSession


@dataclass
class Profile:
    id: str = field(default_factory=lambda: uuid4().hex)
    name: str = ''
    url: str = ''
    protocol: str = 'auto'
    models: list[str] = field(default_factory=list)
    secret: str = field(default='', repr=False)
    enabled: bool = True
    timeout: int = 45

    def preferred(self):
        if self.protocol != 'auto':
            return self.protocol
        u = urlsplit(self.url.strip())
        path = u.path.rstrip('/')
        if u.scheme in ('ws', 'wss') or path.endswith('/realtime'):
            return 'Realtime'
        if path.endswith('/responses'):
            return 'Responses'
        return 'Chat Completions'

    def base(self):
        u = urlsplit(self.url.strip())
        if u.scheme not in ('http', 'https', 'wss', 'ws') or not u.hostname or u.username or u.password or u.query or u.fragment:
            raise ValueError('请填写完整的基础地址，不包含密钥、参数或片段。')
        if u.scheme.startswith('ws') and self.preferred() != 'Realtime':
            raise ValueError('普通接口需要 HTTP 或 HTTPS 地址。')
        path = u.path.rstrip('/')
        for tail in ['/chat/completions', '/responses', '/realtime', '/models']:
            if path.endswith(tail):
                path = path[:-len(tail)]
                break
        return urlunsplit((u.scheme.replace('ws', 'http'), u.netloc, path or '/v1', '', ''))

    def endpoint(self, model=''):
        base = self.base()
        if self.preferred() == 'Realtime':
            return base.replace('http', 'ws', 1) + '/realtime?' + urlencode({'model': model})
        return base + ('/responses' if self.preferred() == 'Responses' else '/chat/completions')

    def set_key(self, key):
        self.secret = base64.b64encode(win32crypt.CryptProtectData(
            key.encode(), 'OpenSkydive', None, None, None, 1)).decode() if key else ''

    def key(self):
        if not self.secret:
            return ''
        try:
            return win32crypt.CryptUnprotectData(base64.b64decode(self.secret), None, None, None, 1)[1].decode()
        except Exception:
            raise ValueError('当前 Windows 账户无法读取此密钥，请重新填写。') from None


@dataclass
class Config:
    profiles: list[Profile] = field(default_factory=list)
    provider: str = ''
    model: str = ''
    auto_resume: bool = False
    delay: int = 4
    speed: int = 1600
    instructions: str = ''
    strict: bool = False
    max_steps: int = 20
    microphone: str = ''
    voice_engine: str = 'sensevoice'
    desktop_auto: bool = True

    def active(self):
        return next((p for p in self.profiles if p.enabled and p.id == self.provider and self.model in p.models), None)

    def select_valid(self):
        if not self.active():
            self.provider, self.model = '', ''

    def save(self, path=None):
        path = path or config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(path)

    @classmethod
    def load(cls, path=None):
        path = path or config_path()
        if not path.exists():
            return cls()
        obj = json.loads(path.read_text('utf-8'))
        obj['profiles'] = [Profile(**p) for p in obj['profiles']]
        # Preview 4 wrote speed=0 even when the user never touched speed.
        if 'desktop_auto' not in obj and obj.get('speed') == 0:
            obj['speed'] = 1600
        cfg = cls(**obj)
        cfg.select_valid()
        return cfg


def config_path():
    return Path(os.environ['LOCALAPPDATA']) / 'OpenSkydive' / 'windows.json'


def system_proxy(url):
    # Respect Windows bypass rules. Never forward loopback services to a proxy.
    u = urlsplit(url)
    host = u.hostname
    if host == 'localhost' or host.endswith('.localhost'):
        return None
    try:
        if ip_address(host).is_loopback:
            return None
    except ValueError:
        pass
    proxies = getproxies()
    if not proxies or proxy_bypass(host):
        return None
    return proxies.get(u.scheme) or proxies.get(u.scheme.replace('ws', 'http'))


class RelayError(ValueError):
    def __init__(self, status, incompatible=False):
        self.incompatible = incompatible
        self.status = status
        hint = {400: '请检查模型名称及图片支持。', 401: '已连接到服务，请检查 API Key。',
                403: '当前密钥没有访问权限。', 404: '未找到接口或模型，请检查服务地址。',
                405: '该接口不支持此请求。', 407: '系统代理需要身份验证。',
                429: '请求过于频繁或额度不足。'}.get(status, '服务暂时无法处理请求。')
        super().__init__(f'{hint}（HTTP {status}）')


@contextmanager
def connection_errors():
    try:
        yield
    except (aiohttp.ClientProxyConnectionError, aiohttp.ClientHttpProxyError):
        raise ValueError('无法通过系统代理连接，请检查代理是否运行。') from None
    except aiohttp.ClientSSLError:
        raise ValueError('安全连接失败，请检查站点证书与服务地址。') from None
    except aiohttp.ClientConnectorDNSError:
        raise ValueError('找不到服务器，请检查域名和 DNS 设置。') from None
    except TimeoutError:
        raise ValueError('连接超时，请检查网络或在高级设置中延长超时时间。') from None
    except aiohttp.WSServerHandshakeError as exc:
        raise RelayError(exc.status) from None
    except aiohttp.ClientConnectionError:
        raise ValueError('连接中断，请检查服务地址、网络和 Windows 系统代理。') from None
    except json.JSONDecodeError:
        raise ValueError('返回内容不是有效的接口数据，请检查是否填写了 API 地址。') from None


class RelayPool:
    """One reusable HTTP transport for the active desktop profile and event loop."""
    def __init__(self):
        self.http = None
        self.identity = None
        self.selected = None

    async def close(self):
        if self.http:
            await self.http.close()
            self.http = None
        self.identity = self.selected = None

    async def session(self, profile):
        identity = (profile.id,profile.url,profile.timeout,profile.secret,profile.protocol)
        if self.identity != identity:
            await self.close()
            proxy = await asyncio.to_thread(system_proxy,profile.base())
            self.http = aiohttp.ClientSession(proxy=proxy, timeout=aiohttp.ClientTimeout(total=profile.timeout),
                                              cookie_jar=aiohttp.DummyCookieJar())
            self.identity = identity
        return self.http


async def request(profile, url, body=None):
    with connection_errors():
        return await _request(profile, url, body)


async def _request(profile, url, body):
    proxy = await asyncio.to_thread(system_proxy, url)
    async with aiohttp.ClientSession(proxy=proxy, timeout=aiohttp.ClientTimeout(total=profile.timeout)) as http:
        return await send_http(http,profile,url,body)


async def send_http(http, profile, url, body):
    key = profile.key()
    headers = {'Authorization': 'Bearer ' + key} if key else {}
    async with http.request('POST' if body else 'GET', url, headers=headers, json=body,
                            allow_redirects=False) as resp:
        if resp.status != 200:
            unsupported = resp.status in (404, 405, 501)
            if resp.status in (400, 422):
                message = (await resp.content.read(4096)).decode('utf-8', 'ignore').lower()
                unsupported = any(token in message for token in (
                    'unsupported_endpoint', 'unsupported_protocol', 'unsupported_legacy_protocol',
                    'use /v1/responses', 'use /v1/chat/completions', 'unsupported api endpoint',
                    'not supported in the v1/chat/completions endpoint', '不支持该接口'))
            raise RelayError(resp.status, unsupported)
        if 'text/event-stream' in resp.headers.get('Content-Type', ''):
            parts = []
            async for line in resp.content:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                if not data:
                    continue
                event = json.loads(data)
                if event.get('type') == 'response.output_text.delta':
                    parts.append(event['delta'])
                for choice in event.get('choices', []):
                    parts.append(choice.get('delta', {}).get('content') or '')
            return {'output_text': ''.join(parts)}
        data = await resp.json(content_type=None)
        if not isinstance(data, (dict, list)):
            raise ValueError('服务返回了无法识别的数据，请检查地址。')
        return data


async def models(profile):
    data = await request(profile, profile.base() + '/models')
    items = data.get('data', data.get('models', [])) if isinstance(data, dict) else data
    ids = sorted({item['id'] if isinstance(item, dict) else item for item in items if isinstance(item, str) or isinstance(item, dict) and item.get('id')})
    if not ids:
        raise ValueError('未返回模型列表，请手动填写模型 ID。')
    return ids


async def complete(profile, model, system, text, jpeg, pool=None):
    protocol = profile.preferred()
    with connection_errors():
        http = None
        if pool and protocol != 'Realtime':
            http = await pool.session(profile)
            if profile.protocol=='auto' and pool.selected and pool.selected[0]==model:
                protocol = pool.selected[1]
        try:
            answer = await _complete(replace(profile, protocol=protocol), model, system, text, jpeg, http)
        except RelayError as exc:
            if profile.protocol != 'auto' or protocol == 'Realtime' or not exc.incompatible:
                raise
            protocol = 'Responses' if protocol == 'Chat Completions' else 'Chat Completions'
            answer = await _complete(replace(profile, protocol=protocol), model, system, text, jpeg, http)
        if http is not None:
            pool.selected = (model,protocol)
        return answer


async def _complete(profile, model, system, text, jpeg, http=None):
    if profile.protocol == 'Realtime':
        session = OpenAIRealtimeSession(model=model, api_key=profile.key(), instructions=system, url=profile.endpoint(model),
                                        proxy=await asyncio.to_thread(system_proxy, profile.endpoint(model)))
        try:
            async with asyncio.timeout(profile.timeout):
                await session.connect()
                if jpeg is not None:
                    await session.send_frame(jpeg)
                await session.send_text(text)
                pieces = []
                async for ev in session.events():
                    if ev['type'] == 'text_delta':
                        pieces.append(ev['text'])
                    if ev['type'] == 'text_done':
                        return ev['text']
                    if ev['type'] == 'turn_complete':
                        return ''.join(pieces)
                    if ev['type'] == 'error':
                        raise ValueError('Realtime 会话返回错误，请核对模型与协议。')
        finally:
            await session.close()
        raise ValueError('Realtime 连接已关闭。')
    image = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii') if jpeg is not None else None
    if profile.protocol == 'Responses':
        content = [{'type': 'input_text', 'text': text}]
        if image:
            content.append({'type': 'input_image', 'image_url': image})
        body = {'model': model, 'instructions': system, 'store': False, 'stream': True,
                'input': [{'role': 'user', 'content': content}]}
    else:
        content = text
        if image:
            content = [{'type': 'text', 'text': text}, {'type': 'image_url', 'image_url': {'url': image}}]
        body = {'model': model, 'stream': True, 'messages': [
            {'role': 'system', 'content': system}, {'role': 'user', 'content': content}]}
    if http is None:
        data = await request(profile, profile.endpoint(model), body)
    else:
        data = await send_http(http,profile,profile.endpoint(model),body)
    if data.get('choices'):
        return data['choices'][0]['message']['content']
    answer = data.get('output_text') or ''.join(c.get('text', '') for o in data.get('output', []) for c in o.get('content', []))
    if not answer:
        raise ValueError('站点没有返回可读的模型输出。')
    return answer
