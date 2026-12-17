"""Local aiohttp server: web console, REST API, WebSocket event/frame streams."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from . import __version__
from .actions import Action, normalize_action
from .agent import AgentEngine, BusyError
from .backends import Runtime, create_runtime
from .backends.base import close_runtime, encode_jpeg
from .client import list_recordings
from .config import (
    Settings, db_path, direct_providers, gateway_stt_url, gateway_stt_ws_url, load_settings,
    normalize_gateway_url, save_settings,
)
from .gateway import GatewayServer, build_default_registry, mount_gateway
from .store import Store
from .streaming import FastUICheckHook, StreamingVideoMonitor, apply_fast_ui_hook
from .tiers import tier_status

logger = logging.getLogger("openskydive.server")
WEB_DIR = Path(__file__).parent / "web"

_TRUE_STRINGS = {"1", "true", "yes", "on", "y"}


def _check_endpoint(url: str, schemes: tuple[str, ...] = ("http", "https")) -> None:
    parsed = urlsplit(url)
    if (parsed.scheme not in schemes or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.fragment or parsed.query
            or "\\" in url or any(c.isspace() for c in url) or parsed.port == 0):
        raise ValueError(f"Use a {' or '.join(schemes)} URL without credentials, query or fragment.")


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_STRINGS
    return bool(value)


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _host_only(netloc: str) -> str:
    if netloc.startswith("["):
        end = netloc.find("]")
        return netloc[: end + 1] if end != -1 else netloc
    return netloc.split(":", 1)[0]


def _same_origin_ok(request: web.Request) -> bool:
    """Reject cross-site browser requests while allowing local loopback shells."""
    site = request.headers.get("Sec-Fetch-Site")
    if site and site.strip().lower() == "cross-site":
        return False
    origin = request.headers.get("Origin")
    if not origin:
        return True
    if origin.strip().lower() == "null":
        return False
    try:
        origin_netloc = urlsplit(origin).netloc.lower()
        host = request.host.lower()
    except Exception:  # noqa: BLE001
        return False
    if origin_netloc == host:
        return True
    # Allow local Electron / Vite dev shells on loopback ports when server is on loopback.
    return _host_only(origin_netloc) in _LOOPBACK_HOSTS and _host_only(host) in _LOOPBACK_HOSTS


async def _read_json_object(request: web.Request) -> tuple[dict[str, Any] | None, web.Response | None]:
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return None, web.json_response({"error": "Invalid JSON body"}, status=400)
    if not isinstance(body, dict):
        return None, web.json_response({"error": "Expected a JSON object"}, status=400)
    return body, None


class WsClient:
    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.ws = ws
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=80)
        self.task: asyncio.Task | None = None
        self._frames = True
        self._frame_pending = False
        self._closing = False

    @property
    def frames(self) -> bool:
        return self._frames

    @frames.setter
    def frames(self, enabled: bool) -> None:
        self._frames = enabled
        if not enabled:
            self._discard_frame()

    def _discard_frame(self) -> None:
        if not self._frame_pending:
            return
        # Only slow writers need this bounded rotation. Keep control messages in
        # order, so a replacement frame follows events since the previous one.
        for _ in range(self.queue.qsize()):
            item = self.queue.get_nowait()
            if item is None or item.get("type") != "frame":
                self.queue.put_nowait(item)
            self.queue.task_done()
        self._frame_pending = False

    def enqueue(self, message: dict[str, Any] | None) -> None:
        if self._closing:
            return
        is_frame = message is not None and message.get("type") == "frame"
        if is_frame and not self.frames:
            return
        if is_frame or self.queue.full():
            self._discard_frame()
        if self.queue.full():
            if is_frame:
                return  # Never evict a control message for a frame.
            # Preserve the existing oldest-first overflow policy for controls.
            self.queue.get_nowait()
            self.queue.task_done()
        self.queue.put_nowait(message)
        if is_frame:
            self._frame_pending = True
        elif message is None:
            self._closing = True

    async def writer(self) -> None:
        try:
            while True:
                msg = await self.queue.get()
                try:
                    if msg is None:
                        break
                    if msg.get("type") == "frame":
                        self._frame_pending = False
                    await self.ws.send_json(msg)
                finally:
                    self.queue.task_done()
        except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
            pass
        except Exception:  # noqa: BLE001
            logger.debug("ws writer stopped", exc_info=True)


class Hub:
    def __init__(self) -> None:
        self.clients: set[WsClient] = set()

    def add(self, client: WsClient) -> None:
        self.clients.add(client)

    def remove(self, client: WsClient) -> None:
        self.clients.discard(client)

    @property
    def frame_subscribers(self) -> int:
        return sum(1 for c in self.clients if c.frames and not c.ws.closed)

    async def publish(self, message: dict[str, Any]) -> None:
        for client in list(self.clients):
            client.enqueue(message)

    async def close_all(self) -> None:
        clients = list(self.clients)
        self.clients.clear()
        for client in clients:
            try:
                await client.ws.close()
            except Exception:  # noqa: BLE001
                pass
        for client in clients:
            if client.task and not client.task.done():
                client.task.cancel()
        for client in clients:
            if client.task:
                try:
                    await client.task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass


class ServerContext:
    def __init__(self, settings: Settings, runtime: Runtime, store: Store, engine: AgentEngine, hub: Hub) -> None:
        self.settings = settings
        self.runtime = runtime
        self.store = store
        self.engine = engine
        self.hub = hub
        self.latest_frame: bytes | None = None
        self.latest_frame_ts: float = 0.0
        self.frame_seq: int = 0
        self.perf = {"capture_ms": 0.0, "encode_ms": 0.0, "diff_ms": 0.0, "fps": 0.0}
        self.stream = StreamingVideoMonitor(runtime.size[0], runtime.size[1], max_keyframes=3)
        # Optional 0.5-1B fast UI-check model hook: (prev_keyframe, image, analysis) -> dict
        self.fast_ui_hook: FastUICheckHook | None = None
        self.frame_task: asyncio.Task | None = None
        self.stop_esc: Any = None
        self.stop_hotkey: Any = None
        self._capture_errors = 0
        self.esc_tasks: set[asyncio.Task] = set()
        self.gateway_http: Any = None


def _public_runtime_info(runtime: Runtime) -> dict[str, Any]:
    return {"mode": runtime.mode, "size": list(runtime.size)}


async def _engine_event_broadcaster(event: dict[str, Any]) -> None:
    # Engine events are wrapped so they never collide with transport-level messages.
    return None


def create_app(
    settings: Settings | None = None,
    *,
    runtime: Runtime | None = None,
    store: Store | None = None,
    engine: AgentEngine | None = None,
    mode: str | None = None,
    persist_settings: bool = True,
    embed_gateway: bool = False,
    gateway_auth_tokens: set[str] | None = None,
) -> web.Application:
    settings = settings or load_settings()
    if runtime is None:
        runtime = create_runtime(mode or "real")
    if store is None:
        store = Store(db_path())
    hub = Hub()

    async def broadcast_engine_event(event: dict[str, Any]) -> None:
        await hub.publish({"type": "event", "event": event})

    if engine is None:
        engine = AgentEngine(settings, runtime, store, broadcaster=broadcast_engine_event)
    else:
        engine.broadcaster = broadcast_engine_event
    ctx = ServerContext(settings, runtime, store, engine, hub)
    # Let the engine see the latest L1 streaming analysis (diff/keyframe/watcher state).
    engine.stream_provider = lambda: ctx.stream.last

    @web.middleware
    async def origin_guard(request: web.Request, handler):
        if not _same_origin_ok(request):
            return web.json_response({"error": "Cross-origin request rejected"}, status=403)
        origin = request.headers.get("Origin")
        if request.method == "OPTIONS" and origin:
            return web.Response(
                status=204,
                headers={
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, Authorization",
                    "Vary": "Origin",
                },
            )
        resp = await handler(request)
        if origin and isinstance(resp, web.StreamResponse) and not isinstance(resp, web.WebSocketResponse):
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Vary"] = "Origin"
        return resp

    app = web.Application(client_max_size=16 * 1024 * 1024, middlewares=[origin_guard])

    # ------------------------------------------------------------------ helpers
    choices = direct_providers(virtual=runtime.mode == "virtual")

    def public_settings() -> dict[str, Any]:
        data = settings.public_dict(gateway_mode=engine.using_gateway)
        if not engine.using_gateway:
            data["provider_defaults"] = choices
        data["persist_settings"] = persist_settings
        return data

    async def api_providers(request: web.Request) -> web.Response:
        # Static client protocols only. Never expose the gateway's backing model.
        return web.json_response(choices)

    def build_snapshot() -> dict[str, Any]:
        active = engine.session
        sid = active.id if active else None
        session_payload = None
        if active:
            session_payload = {
                "id": active.id,
                "task": active.task,
                "status": active.status,
                "events": store.get_events(sid, limit=300) if sid else [],
            }
        return {
            "version": __version__,
            "status": engine.status(),
            "settings": public_settings(),
            "runtime": _public_runtime_info(runtime),
            "session": session_payload,
            "sessions": store.list_sessions(24),
            "memories": store.list_memories(60),
            "usage_total": store.total_usage(),
            "streaming": ctx.stream.snapshot(),
            "tiers": tier_status(settings),
            "server_time": time.time(),
        }

    # ---------------------------------------------------------------- index/api
    async def index(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    async def api_status(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "version": __version__,
                "status": engine.status(),
                "runtime": _public_runtime_info(runtime),
                "settings": public_settings(),
                "usage_total": store.total_usage(),
                "perf": {k: round(v, 2) for k, v in ctx.perf.items()},
                "streaming": ctx.stream.snapshot(),
                "tiers": tier_status(settings),
            }
        )

    async def api_settings_get(request: web.Request) -> web.Response:
        return web.json_response(public_settings())

    async def api_settings_put(request: web.Request) -> web.Response:
        patch, err = await _read_json_object(request)
        if err is not None:
            return err
        assert patch is not None
        if "provider" in patch and str(patch["provider"]) not in choices:
            return web.json_response({"error": "Choose a supported direct provider or use a gateway."}, status=400)
        for key in ("api_key", "l2_api_key", "gateway_token", "stt_api_key", "grounder_api_key"):
            secret = patch.get(key)
            if not isinstance(secret, str) or not secret.strip() or set(secret.strip()) <= {"*", "•"}:
                patch.pop(key, None)
            if _parse_bool(patch.pop("clear_" + key, False)):
                patch[key] = ""
        candidate = replace(settings)
        try:
            candidate.update(patch)
            if candidate.gateway_url:
                _check_endpoint(candidate.gateway_url, ("ws", "wss"))
            elif candidate.provider not in choices and ("provider" in patch or "gateway_url" in patch):
                raise ValueError("Choose a direct model for this runtime.")
            elif candidate.effective_base_url:
                _check_endpoint(candidate.effective_base_url)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        route_keys = ("provider", "model", "codex_fast", "base_url", "api_key", "api_key_env", "gateway_url",
                      "gateway_token", "gateway_profile", "l2_base_url", "l2_model", "realtime", "vision_only")
        if engine.active and any(getattr(candidate, k) != getattr(settings, k) for k in route_keys):
            return web.json_response({"error": "Stop the current task before changing connections."}, status=409)
        was_codex = settings.provider == "codex" and not settings.gateway_url
        settings.update(patch)
        if was_codex != (settings.provider == "codex" and not settings.gateway_url):
            await engine.prepare_codex()
        if persist_settings:
            save_settings(settings)
        data = public_settings()
        await hub.publish({"type": "settings", "data": data})
        await hub.publish(
            {
                "type": "status",
                "data": engine.status(),
            }
        )
        return web.json_response(data)

    async def api_task_start(request: web.Request) -> web.Response:
        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        task = str(body.get("text") or body.get("task") or "").strip()
        source = str(body.get("source") or "text")
        if not task:
            return web.json_response({"error": "Task text is empty"}, status=400)
        try:
            sid = engine.start_task(task, source=source)
        except BusyError as exc:
            return web.json_response({"error": str(exc), "code": "busy"}, status=409)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"ok": True, "session_id": sid})

    async def api_task_message(request: web.Request) -> web.Response:
        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        text = str(body.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "Message is empty"}, status=400)
        ok = await engine.send_message(text)
        if not ok:
            return web.json_response({"error": "No active task"}, status=409)
        return web.json_response({"ok": True})

    async def api_task_stop(request: web.Request) -> web.Response:
        stopped = await engine.stop("user")
        return web.json_response({"ok": True, "stopped": stopped})

    async def api_task_resume(request: web.Request) -> web.Response:
        resumed = await engine.resume()
        if not resumed:
            return web.json_response({"ok": False, "error": "Task is not paused"}, status=409)
        return web.json_response({"ok": True, "resumed": True})

    async def api_provider_test(request: web.Request) -> web.Response:
        from .providers.catalog import probe_provider

        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        default = settings.provider if settings.provider in choices and not engine.using_gateway else "openai"
        name = str(body.get("provider") or ("openai" if default == "mock" else default))
        if name == "codex":
            return web.json_response(
                {"ok": False, "error": "Codex CLI uses its own login and does not expose an HTTP model list.", "models": []},
                status=400,
            )
        if name not in choices or name == "mock":
            return web.json_response({"ok": False, "error": "Unknown API protocol.", "models": []}, status=400)
        # Test the proposed destination, not a saved key on an arbitrary URL.
        probe = replace(settings) if not engine.using_gateway else Settings()
        patch = {"provider": name}
        if "base_url" in body:
            patch["base_url"] = str(body.get("base_url") or "").strip()
        raw_key = body.get("api_key")
        if isinstance(raw_key, str) and raw_key.strip():
            patch["api_key"] = raw_key.strip()
        if body.get("clear_api_key"):
            patch["api_key"] = ""
        probe.update(patch)
        try:
            _check_endpoint(probe.effective_base_url)
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc), "models": []}, status=400)
        result = await probe_provider(provider=name, base_url=probe.effective_base_url, api_key=probe.effective_api_key)
        return web.json_response(result)

    async def api_gateway_test(request: web.Request) -> web.Response:
        from .client.gateway_client import probe_gateway

        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        raw_url = str(body.get("gateway_url") or settings.gateway_url or "").strip()
        try:
            raw_url = normalize_gateway_url(raw_url)
            _check_endpoint(raw_url, ("ws", "wss"))
        except ValueError as exc:
            return web.json_response({"ok": False, "error": str(exc), "modes": []}, status=400)
        raw_tok = body.get("gateway_token")
        if isinstance(raw_tok, str) and raw_tok.strip() and not (set(raw_tok.strip()) <= {"*", "•"}):
            token = raw_tok.strip()
        else:
            token = settings.gateway_token if settings.gateway_url == raw_url and not body.get("clear_gateway_token") else ""
        result = await probe_gateway(raw_url, token=token)
        return web.json_response(result)

    async def api_audio_transcribe(request: web.Request) -> web.Response:
        from .providers.openai_compat import transcribe_openai_compat

        max_bytes = 15 * 1024 * 1024
        audio_bytes = b""
        filename = "voice.wav"
        content_type = request.content_type or "audio/wav"
        language = str(request.query.get("language") or settings.voice_lang or "").strip()
        model = str(request.query.get("model") or settings.effective_stt_model or "whisper-1").strip()

        if "multipart/form-data" in content_type.lower():
            try:
                reader = await request.multipart()
                while True:
                    part = await reader.next()
                    if part is None:
                        break
                    if part.name == "file":
                        filename = part.filename or filename
                        content_type = part.headers.get("Content-Type") or "audio/wav"
                        chunks: list[bytes] = []
                        total = 0
                        while True:
                            chunk = await part.read_chunk(65536)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > max_bytes:
                                return web.json_response({"ok": False, "error": "Audio file too large (max 15 MB)."}, status=413)
                            chunks.append(chunk)
                        audio_bytes = b"".join(chunks)
                    elif part.name == "language":
                        val = (await part.text()).strip()
                        if val:
                            language = val
                    elif part.name == "model":
                        val = (await part.text()).strip()
                        if val:
                            model = val
            except Exception as exc:  # noqa: BLE001
                return web.json_response({"ok": False, "error": f"Invalid multipart audio payload: {exc}"}, status=400)
        else:
            raw = await request.read()
            if len(raw) > max_bytes:
                return web.json_response({"ok": False, "error": "Audio payload too large (max 15 MB)."}, status=413)
            audio_bytes = raw
            if "webm" in content_type.lower():
                filename = "voice.webm"
            elif "ogg" in content_type.lower():
                filename = "voice.ogg"
            elif "mpeg" in content_type.lower() or "mp3" in content_type.lower():
                filename = "voice.mp3"

        # Recheck the route after receiving the audio in case the user switched providers.
        if not engine.using_gateway and settings.provider == "codex":
            return web.json_response({"ok": False, "error": "Use text input with Codex CLI."}, status=400)

        # In Gateway mode without a dedicated client-side STT override, proxy
        # voice transcription to the gateway's /gateway/v1/audio/transcriptions
        # so clients only ever need to configure the gateway URL.
        has_custom_stt = bool(settings.stt_base_url.strip() or settings.stt_api_key.strip())
        if engine.using_gateway and not has_custom_stt and settings.gateway_url.strip():
            import aiohttp

            gw_stt = gateway_stt_url(settings.gateway_url)
            form = aiohttp.FormData()
            form.add_field("file", audio_bytes, filename=filename, content_type=content_type)
            if language:
                form.add_field("language", language)
            headers: dict[str, str] = {}
            if settings.gateway_token.strip():
                headers["Authorization"] = f"Bearer {settings.gateway_token.strip()}"
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as sess:
                    async with sess.post(gw_stt, allow_redirects=False, data=form, headers=headers) as resp:
                        data = await resp.json(content_type=None)
                        if isinstance(data, dict):
                            return web.json_response(data, status=resp.status)
                        return web.json_response(
                            {"ok": False, "error": f"Gateway STT returned HTTP {resp.status}", "status": resp.status},
                            status=resp.status,
                        )
            except Exception as exc:  # noqa: BLE001
                return web.json_response(
                    {"ok": False, "status": 502, "text": "", "error": f"Could not reach gateway STT {gw_stt}: {exc}"},
                    status=502,
                )

        result = await transcribe_openai_compat(
            audio_bytes=audio_bytes,
            base_url=settings.effective_stt_base_url,
            api_key=settings.effective_stt_api_key,
            model=model,
            language=language,
            filename=filename,
            content_type=content_type,
        )
        return web.json_response(result, status=200 if result.get("ok") else (result.get("status") or 502))

    async def api_confirm(request: web.Request) -> web.Response:
        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        request_id = body.get("request_id")
        ok = engine.resolve_confirmation(
            _parse_bool(body.get("approved"), False),
            str(request_id) if request_id is not None else None,
        )
        return web.json_response({"ok": ok})

    async def api_clear_annotations(request: web.Request) -> web.Response:
        runtime.clear_annotations()
        ev = {"session_id": engine.session.id if engine.session else "", "ts": time.time(), "type": "annotation_clear", "data": {}}
        await hub.publish({"type": "event", "event": ev})
        return web.json_response({"ok": True})

    async def api_annotate(request: web.Request) -> web.Response:
        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        try:
            body.setdefault("type", "annotate")
            action = normalize_action(body, *runtime.size)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": str(exc)}, status=400)
        if action.type != "annotate":
            return web.json_response({"error": "Only annotate actions are accepted here"}, status=400)
        try:
            result = await runtime.execute(action, cursor_speed=0, annotate_ttl_ms=settings.annotate_ttl_ms)
        except Exception as exc:  # noqa: BLE001
            return web.json_response({"error": f"Annotation failed: {exc}"}, status=500)
        ttl = action.ttl_ms or settings.annotate_ttl_ms
        annotation = action.to_dict()
        annotation["ttl_ms"] = ttl
        ev = {
            "session_id": engine.session.id if engine.session else "",
            "ts": time.time(),
            "type": "annotation",
            "data": {"annotation": annotation, "expires_at": time.time() + ttl / 1000.0, "manual": True},
        }
        await hub.publish({"type": "event", "event": ev})
        return web.json_response({"ok": result.ok, "detail": result.detail})

    async def api_sessions(request: web.Request) -> web.Response:
        try:
            limit = int(request.query.get("limit", "30"))
        except (TypeError, ValueError):
            return web.json_response({"error": "Invalid limit"}, status=400)
        limit = min(100, max(1, limit))
        return web.json_response({"sessions": store.list_sessions(limit)})

    async def api_session_detail(request: web.Request) -> web.Response:
        sid = request.match_info["session_id"]
        session = store.get_session(sid)
        if not session:
            return web.json_response({"error": "Session not found"}, status=404)
        return web.json_response({"session": session, "events": store.get_events(sid, limit=1000)})

    async def api_memories_get(request: web.Request) -> web.Response:
        return web.json_response({"memories": store.list_memories(200)})

    async def api_memories_add(request: web.Request) -> web.Response:
        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        text = str(body.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "Memory text is empty"}, status=400)
        mem = store.add_memory(text)
        await hub.publish({"type": "memories", "data": store.list_memories(100)})
        return web.json_response({"ok": True, "memory": mem})

    async def api_memory_delete(request: web.Request) -> web.Response:
        try:
            mid = int(request.match_info["memory_id"])
        except (TypeError, ValueError):
            return web.json_response({"error": "Invalid memory id"}, status=400)
        ok = store.delete_memory(mid)
        await hub.publish({"type": "memories", "data": store.list_memories(100)})
        return web.json_response({"ok": ok})

    async def api_memories_clear(request: web.Request) -> web.Response:
        n = store.clear_memories()
        await hub.publish({"type": "memories", "data": []})
        return web.json_response({"ok": True, "cleared": n})

    async def api_frame(request: web.Request) -> web.Response:
        if ctx.latest_frame is None or time.time() - ctx.latest_frame_ts > 2.0:
            try:
                img = await runtime.capture()
                ctx.latest_frame = await asyncio.to_thread(encode_jpeg, img, 74)
                ctx.latest_frame_ts = time.time()
            except Exception as exc:  # noqa: BLE001
                return web.json_response({"error": f"Capture failed: {exc}"}, status=503)
        return web.Response(body=ctx.latest_frame, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def api_health(request: web.Request) -> web.Response:
        return web.json_response({
            "ok": True, "version": __version__, "gateway_mode": engine.using_gateway,
            "runtime": runtime.mode, "vision_only": settings.vision_only,
        })

    async def api_recording_toggle(request: web.Request) -> web.Response:
        body, err = await _read_json_object(request)
        if err is not None:
            return err
        assert body is not None
        enabled = _parse_bool(body.get("enabled"), not settings.record_trajectory)
        settings.record_trajectory = enabled
        if persist_settings:
            save_settings(settings)
        data = public_settings()
        await hub.publish({"type": "settings", "data": data})
        return web.json_response({"ok": True, "recording": enabled})

    async def api_recordings_list(request: web.Request) -> web.Response:
        return web.json_response({"recordings": list_recordings()})

    # --------------------------------------------------------------- websocket
    async def ws_handler(request: web.Request) -> web.StreamResponse:
        if not _same_origin_ok(request):
            return web.Response(status=403, text="Cross-origin WebSocket rejected")
        # The client stream is local and preview JPEGs are already compressed.
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=8 * 1024 * 1024, compress=False)
        await ws.prepare(request)
        client = WsClient(ws)
        client.frames = request.query.get("frames") != "0"
        hub.add(client)
        client.task = asyncio.create_task(client.writer(), name="openskydive-ws-writer")
        try:
            client.enqueue({"type": "snapshot", "data": build_snapshot()})
            if client.frames and ctx.latest_frame is not None:
                client.enqueue(
                    {
                        "type": "frame",
                        "data": {
                            "jpeg": base64.b64encode(ctx.latest_frame).decode("ascii"),
                            "w": runtime.size[0],
                            "h": runtime.size[1],
                            "seq": ctx.frame_seq,
                            "ts": ctx.latest_frame_ts,
                            "streaming": ctx.stream.last.to_dict() if ctx.stream.last else None,
                        },
                    }
                )
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    await _handle_ws_message(client, msg.data)
                elif msg.type == WSMsgType.BINARY:
                    # Raw mic audio (PCM16 16k mono) — forwarded to realtime voice pipeline if active.
                    await _handle_ws_audio(msg.data)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            hub.remove(client)
            try:
                client.enqueue(None)
            except Exception:  # noqa: BLE001
                pass
            task = client.task
            if task is not None and not task.done():
                task.cancel()
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        return ws

    async def _handle_ws_message(client: WsClient, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            client.enqueue({"type": "error", "message": "Invalid JSON message"})
            return
        if not isinstance(msg, dict):
            return
        mtype = msg.get("type")
        if mtype == "ping":
            client.enqueue({"type": "pong", "ts": time.time()})
            return
        if mtype == "task":
            text = str(msg.get("text") or "").strip()
            source = str(msg.get("source") or "text")
            if not text:
                client.enqueue({"type": "error", "message": "Task text is empty"})
                return
            try:
                engine.start_task(text, source=source)
            except BusyError as exc:
                client.enqueue({"type": "error", "message": str(exc), "code": "busy"})
            except ValueError as exc:
                client.enqueue({"type": "error", "message": str(exc)})
            return
        if mtype == "message":
            text = str(msg.get("text") or "").strip()
            if not text:
                return
            ok = await engine.send_message(text)
            if not ok:
                client.enqueue({"type": "error", "message": "No active task to guide.", "code": "no_task"})
            return
        if mtype == "stop":
            await engine.stop(str(msg.get("reason") or "user"))
            return
        if mtype == "resume":
            ok = await engine.resume()
            if not ok:
                client.enqueue({"type": "error", "message": "No paused task to resume."})
            return
        if mtype == "confirm":
            request_id = msg.get("request_id")
            ok = engine.resolve_confirmation(
                _parse_bool(msg.get("approved"), False),
                str(request_id) if request_id is not None else None,
            )
            if not ok:
                client.enqueue({"type": "error", "message": "No pending confirmation."})
            return
        if mtype == "clear_annotations":
            runtime.clear_annotations()
            ev = {"session_id": engine.session.id if engine.session else "", "ts": time.time(), "type": "annotation_clear", "data": {}}
            await hub.publish({"type": "event", "event": ev})
            return
        if mtype == "frames":
            client.frames = _parse_bool(msg.get("enabled", True), True)
            return
        if mtype == "voice_state":
            # Background-listening indicator from the console; metered visually in the UI.
            await hub.publish({"type": "voice_state", "data": {"state": msg.get("state"), "client": True}})
            return
        if mtype == "recording":
            enabled = _parse_bool(msg.get("enabled"), not settings.record_trajectory)
            settings.record_trajectory = enabled
            if persist_settings:
                save_settings(settings)
            await hub.publish({"type": "settings", "data": public_settings()})
            return
        if mtype == "audio_end":
            await engine.end_audio()
            return
        client.enqueue({"type": "error", "message": f"Unknown message type: {mtype}"})

    async def _handle_ws_audio(data: bytes) -> None:
        # Real-time audio pipeline hook: forwards PCM16 16k mono to gateway or realtime session.
        await engine.send_audio(data)

    # -------------------------------------------------------- background loops
    async def frame_loop() -> None:
        last_ts = time.monotonic()
        while True:
            fps = max(1, min(30, int(settings.fps or 4)))
            await asyncio.sleep(1.0 / fps)
            have_subscribers = hub.frame_subscribers > 0
            # Keep the L1 streaming monitor alive while a task is running even when
            # only the frameless Electron HUD is connected; skip preview JPEG encoding
            # when nobody subscribes to frames.
            if not have_subscribers and not engine.active:
                continue
            t0 = time.perf_counter()
            try:
                img = await runtime.capture()
                t1 = time.perf_counter()
                # Streaming Video-to-Action front-end: tile diff, local-change regions,
                # keyframe selection and UI-ready state (bounded in-memory keyframe ring).
                prev_kf = ctx.stream.latest_keyframe()
                analysis = await asyncio.to_thread(ctx.stream.update, img)
                if ctx.fast_ui_hook is not None:
                    prev_img = prev_kf["image"] if prev_kf else None
                    analysis = await asyncio.to_thread(apply_fast_ui_hook, analysis, ctx.fast_ui_hook, prev_img, img)
                stream_payload = analysis.to_dict()
                t_diff = time.perf_counter()
                jpeg: bytes | None = None
                if have_subscribers:
                    jpeg = await asyncio.to_thread(encode_jpeg, img, 72)
                t2 = time.perf_counter()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                ctx._capture_errors += 1
                if ctx._capture_errors <= 3 or ctx._capture_errors % 50 == 0:
                    logger.warning("screen capture failed (%d)", ctx._capture_errors, exc_info=True)
                await asyncio.sleep(min(2.0, 0.5 * ctx._capture_errors))
                continue
            ctx._capture_errors = 0
            capture_ms = (t1 - t0) * 1000
            diff_ms = (t_diff - t1) * 1000
            encode_ms = (t2 - t_diff) * 1000
            ctx.perf["capture_ms"] = capture_ms if ctx.perf["capture_ms"] == 0 else ctx.perf["capture_ms"] * 0.85 + capture_ms * 0.15
            ctx.perf["diff_ms"] = diff_ms if ctx.perf["diff_ms"] == 0 else ctx.perf["diff_ms"] * 0.85 + diff_ms * 0.15
            if have_subscribers and jpeg is not None:
                ctx.latest_frame = jpeg
                ctx.latest_frame_ts = time.time()
                ctx.frame_seq += 1
                ctx.perf["encode_ms"] = encode_ms if ctx.perf["encode_ms"] == 0 else ctx.perf["encode_ms"] * 0.85 + encode_ms * 0.15
                now = time.monotonic()
                inst_fps = 1.0 / max(0.001, now - last_ts)
                last_ts = now
                ctx.perf["fps"] = inst_fps
                try:
                    await hub.publish(
                        {
                            "type": "frame",
                            "data": {
                                "jpeg": base64.b64encode(jpeg).decode("ascii"),
                                "w": runtime.size[0],
                                "h": runtime.size[1],
                                "seq": ctx.frame_seq,
                                "ts": ctx.latest_frame_ts,
                                "capture_ms": round(ctx.perf["capture_ms"], 2),
                                "encode_ms": round(ctx.perf["encode_ms"], 2),
                                "streaming": stream_payload,
                            },
                        }
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("frame publish failed", exc_info=True)

    async def on_startup(app: web.Application) -> None:
        if settings.provider == "codex" and not engine.using_gateway:
            await engine.prepare_codex()
        ctx.frame_task = asyncio.create_task(frame_loop(), name="openskydive-frames")
        if runtime.mode == "real":
            loop = asyncio.get_running_loop()
            try:
                def schedule_stop() -> None:
                    task = asyncio.create_task(engine.stop("esc_twice"))
                    ctx.esc_tasks.add(task)
                    task.add_done_callback(ctx.esc_tasks.discard)

                def on_double_esc() -> None:
                    if engine.active:
                        loop.call_soon_threadsafe(schedule_stop)
                starter = getattr(runtime, "start_esc_watcher", None)
                if starter is not None:
                    ctx.stop_esc = starter(on_double_esc)
            except Exception:  # noqa: BLE001
                logger.debug("could not start Esc watcher", exc_info=True)

    async def on_cleanup(app: web.Application) -> None:
        if ctx.stop_esc is not None:
            try:
                ctx.stop_esc()
            except Exception:  # noqa: BLE001
                pass
        for task in [ctx.frame_task]:
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        await hub.close_all()
        try:
            await engine.close()
        except Exception:  # noqa: BLE001
            pass
        for task in list(ctx.esc_tasks):
            if not task.done():
                task.cancel()
        if ctx.esc_tasks:
            await asyncio.gather(*list(ctx.esc_tasks), return_exceptions=True)
            ctx.esc_tasks.clear()
        try:
            if ctx.gateway_http is not None and not ctx.gateway_http.closed:
                await ctx.gateway_http.close()
            ctx.gateway_http = None
        except Exception:  # noqa: BLE001
            pass
        try:
            await close_runtime(runtime)
        except Exception:  # noqa: BLE001
            pass
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass

    async def ws_audio_handler(request: web.Request) -> web.StreamResponse:
        """Bidirectional streaming ASR WebSocket proxy (HUD <-> Gateway /gateway/v1/audio/stream)."""
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=2 * 1024 * 1024)
        await ws.prepare(request)

        has_custom_stt = bool(settings.stt_base_url.strip() or settings.stt_api_key.strip())
        if not (engine.using_gateway and not has_custom_stt and settings.gateway_url.strip()):
            await ws.send_json({"type": "unavailable", "reason": "not_gateway_mode"})
            await ws.close()
            return ws

        import aiohttp

        gw_ws_url = gateway_stt_ws_url(settings.gateway_url)
        headers: dict[str, str] = {}
        if settings.gateway_token.strip():
            headers["Authorization"] = f"Bearer {settings.gateway_token.strip()}"

        try:
            client_sess = ctx.gateway_http
            if client_sess is None or client_sess.closed:
                client_sess = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=6.0))
                ctx.gateway_http = client_sess
            async with client_sess.ws_connect(gw_ws_url, headers=headers, heartbeat=20.0) as gw_ws:

                async def client_to_gw() -> None:
                    async for msg in ws:
                        if msg.type == WSMsgType.BINARY and msg.data:
                            await gw_ws.send_bytes(bytes(msg.data))
                        elif msg.type == WSMsgType.TEXT:
                            await gw_ws.send_str(msg.data)
                        elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                            break

                async def gw_to_client() -> None:
                    async for msg in gw_ws:
                        if msg.type == WSMsgType.TEXT:
                            if not ws.closed:
                                await ws.send_str(msg.data)
                        elif msg.type == WSMsgType.BINARY and msg.data:
                            if not ws.closed:
                                await ws.send_bytes(bytes(msg.data))
                        elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                            break

                t_up = asyncio.create_task(client_to_gw())
                t_dn = asyncio.create_task(gw_to_client())
                done, pending = await asyncio.wait({t_up, t_dn}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                for task in (*done, *pending):
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001
            if not ws.closed:
                await ws.send_json({"type": "unavailable", "error": f"Could not reach gateway streaming ASR {gw_ws_url}: {exc}"})
        finally:
            if not ws.closed:
                await ws.close()
        return ws

    # ------------------------------------------------------------------ routes
    app.router.add_get("/", index)
    app.router.add_get("/api/health", api_health)
    app.router.add_get("/api/status", api_status)
    app.router.add_get("/api/settings", api_settings_get)
    app.router.add_put("/api/settings", api_settings_put)
    app.router.add_get("/api/providers", api_providers)
    app.router.add_post("/api/provider/test", api_provider_test)
    app.router.add_post("/api/gateway/test", api_gateway_test)
    app.router.add_post("/api/audio/transcribe", api_audio_transcribe)
    app.router.add_post("/api/session/start", api_task_start)
    app.router.add_post("/api/session/message", api_task_message)
    app.router.add_post("/api/session/stop", api_task_stop)
    app.router.add_post("/api/session/resume", api_task_resume)
    app.router.add_post("/api/session/confirm", api_confirm)
    app.router.add_post("/api/annotations/clear", api_clear_annotations)
    app.router.add_post("/api/annotate", api_annotate)
    app.router.add_get("/api/sessions", api_sessions)
    app.router.add_get("/api/sessions/{session_id}", api_session_detail)
    app.router.add_get("/api/memories", api_memories_get)
    app.router.add_post("/api/memories", api_memories_add)
    app.router.add_delete("/api/memories/{memory_id}", api_memory_delete)
    app.router.add_delete("/api/memories", api_memories_clear)
    app.router.add_get("/api/recordings", api_recordings_list)
    app.router.add_post("/api/recording", api_recording_toggle)
    app.router.add_get("/api/frame.jpg", api_frame)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/ws/audio", ws_audio_handler)
    if embed_gateway:
        # The embedded gateway must not adopt a later switch to the user's Codex login.
        gw_registry = build_default_registry(replace(settings))
        mount_gateway(app, GatewayServer(gw_registry, auth_tokens=gateway_auth_tokens))
    if WEB_DIR.exists():
        app.router.add_static("/static", str(WEB_DIR), name="static")
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app
