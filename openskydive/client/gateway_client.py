"""openskydive.gateway.v1 — Client-side WebSocket transport.

The client never holds model provider API keys, base URLs, or model names.
It connects exclusively to a single gateway URL (``/gateway/v1/ws``) using the
``openskydive.gateway.v1`` subprotocol and Bearer authentication.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

import aiohttp
from PIL import Image

from ..config import gateway_health_url, normalize_gateway_url
from ..protocol import (
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_MESSAGE_BYTES,
    DEFAULT_MAX_WIDTH,
    GATEWAY_SUBPROTOCOL,
    ProtocolError,
    audio_end_message,
    audio_start_message,
    build_action_result,
    build_hello,
    build_session_create,
    build_turn_request,
    encode_frame_message,
    now_ms,
)

logger = logging.getLogger("openskydive.client.gateway")

_CRITICAL_EVENT_TYPES = {
    "action",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "turn.cancelled",
    "interrupted",
    "session.created",
    "session.expired",
    "error",
}


class GatewayConnectionError(RuntimeError):
    """Raised when the gateway connection or handshake fails."""

    def __init__(self, message: str, *, code: str = "connection_failed") -> None:
        super().__init__(message)
        self.code = code


class GatewayClient:
    """Async client for ``openskydive.gateway.v1``."""

    def __init__(
        self,
        gateway_url: str,
        *,
        token: str = "",
        client_name: str = "openskydive-desktop",
        max_width: int = DEFAULT_MAX_WIDTH,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.gateway_url = normalize_gateway_url(gateway_url)
        self.token = token.strip()
        self.client_name = client_name
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality

        self._http: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader_task: asyncio.Task | None = None
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=1024)
        self._send_lock = asyncio.Lock()

        self.connection_id: str | None = None
        self.welcome_capabilities: dict[str, Any] = {}
        self.limits: dict[str, Any] = {}
        self.session_id: str | None = None
        self.session_capabilities: dict[str, Any] = {}
        self.route: str | None = None
        self.frame_seq: int = 0
        self.last_event_seq: int = 0
        self.connected: bool = False
        self._audio_started: bool = False

    async def connect(self, *, resume_session_id: str | None = None, last_event_seq: int = 0) -> dict[str, Any]:
        if not self.gateway_url:
            raise GatewayConnectionError("gateway_url is empty")
        await self._close_transport()
        self._events = asyncio.Queue(maxsize=1024)

        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
        self._http = aiohttp.ClientSession(timeout=timeout)
        try:
            self._ws = await self._http.ws_connect(
                self.gateway_url,
                headers=headers,
                protocols=(GATEWAY_SUBPROTOCOL,),
                max_msg_size=DEFAULT_MAX_MESSAGE_BYTES,
                heartbeat=15.0,
            )

            resume = (
                {"session_id": resume_session_id, "last_event_seq": int(last_event_seq)}
                if resume_session_id
                else None
            )
            hello = build_hello(client_name=self.client_name, max_width=self.max_width, resume=resume)
            await self._send_json(hello)

            welcome: dict[str, Any] | None = None
            expired = False
            for _ in range(4):
                raw = await self._ws.receive(timeout=15.0)
                if raw.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR):
                    raise GatewayConnectionError("Gateway closed connection during handshake")
                if raw.type != aiohttp.WSMsgType.TEXT:
                    continue
                msg = json.loads(raw.data)
                mtype = msg.get("type")
                if mtype == "error":
                    err = msg.get("error") or {}
                    raise GatewayConnectionError(
                        str(err.get("message") or "Handshake rejected"),
                        code=str(err.get("code") or "auth_failed"),
                    )
                if mtype == "session.expired":
                    expired = True
                    continue
                if mtype in {"welcome", "welcome.resume"}:
                    welcome = msg
                    break

            if welcome is None:
                raise GatewayConnectionError("Did not receive welcome from gateway")

            self.connection_id = welcome.get("connection_id")
            self.welcome_capabilities = dict(welcome.get("capabilities") or {})
            self.limits = dict(welcome.get("limits") or {})
            self.connected = True
            self._audio_started = False
            if expired:
                welcome["session_expired"] = True
            self._reader_task = asyncio.create_task(self._read_loop(), name="openskydive-gateway-client-reader")
            return welcome
        except GatewayConnectionError:
            await self._close_transport()
            raise
        except Exception as exc:  # noqa: BLE001
            await self._close_transport()
            raise GatewayConnectionError(f"Failed to connect to gateway {self.gateway_url}: {exc}") from exc

    async def reconnect_and_resume(self) -> dict[str, Any]:
        """Reconnect using the 60-second event_seq replay window."""
        return await self.connect(resume_session_id=self.session_id, last_event_seq=self.last_event_seq)

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        seq = data.get("event_seq")
                        if isinstance(seq, int) and seq > self.last_event_seq:
                            self.last_event_seq = seq
                        await self._push_event(data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await self._push_event({"type": "audio.chunk", "data": msg.data})
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._push_event({"type": "transport.closed", "error": str(exc)})
        finally:
            self.connected = False
            await self._push_event(None)

    async def _push_event(self, item: dict[str, Any] | None) -> None:
        if item is None or (isinstance(item, dict) and item.get("type") in _CRITICAL_EVENT_TYPES):
            while True:
                try:
                    self._events.put_nowait(item)
                    return
                except asyncio.QueueFull:
                    try:
                        self._events.get_nowait()
                    except asyncio.QueueEmpty:
                        continue
        try:
            self._events.put_nowait(item)
        except asyncio.QueueFull:
            # Drop non-critical event when backpressured.
            pass

    async def _send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            ws = self._ws
            if ws is None or ws.closed:
                raise GatewayConnectionError("Gateway WebSocket is not connected")
            await ws.send_str(json.dumps(payload, ensure_ascii=False))

    async def next_event(self, timeout: float | None = None) -> dict[str, Any] | None:
        if timeout is None:
            return await self._events.get()
        return await asyncio.wait_for(self._events.get(), timeout=timeout)

    async def iter_events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            ev = await self._events.get()
            if ev is None:
                break
            yield ev

    async def create_session(
        self,
        *,
        task: str,
        mode: str = "step",
        instructions: str = "",
        profile: str = "auto",
        temporal_frames: int = 2,
        streaming_actions: bool = True,
        audio: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_id = f"r_{uuid.uuid4().hex[:8]}"
        msg = build_session_create(
            request_id=req_id,
            task=task,
            mode=mode,
            instructions=instructions,
            profile=profile,
            temporal_frames=temporal_frames,
            streaming_actions=streaming_actions,
            audio=audio,
            metadata=metadata,
        )
        await self._send_json(msg)

        deadline = time.monotonic() + 15.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError("Timed out waiting for session.created")
            ev = await self.next_event(timeout=remaining)
            if ev is None:
                raise GatewayConnectionError("Gateway disconnected while creating session")
            etype = ev.get("type")
            if etype == "session.created" and ev.get("request_id") == req_id:
                self.session_id = str(ev["session_id"])
                self.session_capabilities = dict(ev.get("capabilities") or {})
                self.route = ev.get("route")
                self.frame_seq = 0
                return ev
            if etype == "error":
                err = ev.get("error") or {}
                raise ProtocolError(
                    str(err.get("code") or "internal"),
                    str(err.get("message") or "session.create failed"),
                    retryable=bool(err.get("retryable", False)),
                    request_id=req_id,
                )

    async def send_frame(
        self,
        image: Image.Image,
        *,
        screen_size: tuple[int, int],
        capture_ts_ms: int | None = None,
        prev_frame_seq: int | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> tuple[int, int, bytes]:
        if not self.session_id:
            raise GatewayConnectionError("No active gateway session")
        ts_ms = int(capture_ts_ms if capture_ts_ms is not None else now_ms())
        max_w = int(self.session_capabilities.get("max_frame_width") or self.max_width)
        # Encode off-loop first, then assign monotonic frame_seq and transmit atomically under _send_lock.
        msg, raw_jpeg = await asyncio.to_thread(
            encode_frame_message,
            image,
            session_id=self.session_id,
            frame_seq=0,
            screen_size=screen_size,
            capture_ts_ms=ts_ms,
            max_width=max_w,
            quality=self.jpeg_quality,
            prev_frame_seq=None,
            telemetry=telemetry,
        )
        async with self._send_lock:
            ws = self._ws
            if ws is None or ws.closed:
                raise GatewayConnectionError("Gateway WebSocket is not connected")
            self.frame_seq += 1
            seq = self.frame_seq
            msg["frame_seq"] = seq
            if prev_frame_seq is not None and prev_frame_seq < seq:
                msg["prev_frame_seq"] = int(prev_frame_seq)
            await ws.send_str(json.dumps(msg, ensure_ascii=False))
        return seq, ts_ms, raw_jpeg

    async def request_turn(
        self,
        *,
        obs_seq: int,
        step: int,
        turn_id: str | None = None,
        include_prev: bool = True,
        history: list[dict[str, Any]] | None = None,
        user_messages: list[str] | None = None,
        memories: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if not self.session_id:
            raise GatewayConnectionError("No active gateway session")
        tid = turn_id or f"t_{step}_{uuid.uuid4().hex[:6]}"
        msg = build_turn_request(
            session_id=self.session_id,
            turn_id=tid,
            obs_seq=obs_seq,
            step=step,
            include_prev=include_prev,
            history=history,
            user_messages=user_messages,
            memories=memories,
            metadata=metadata,
        )
        await self._send_json(msg)
        return tid

    async def send_action_result(
        self,
        *,
        turn_id: str,
        action_id: str,
        ok: bool,
        detail: str,
        latency_ms: float = 0.0,
        denied: bool = False,
        blocked: bool = False,
    ) -> None:
        if not self.session_id:
            return
        await self._send_json(
            build_action_result(
                session_id=self.session_id,
                turn_id=turn_id,
                action_id=action_id,
                ok=ok,
                detail=detail,
                latency_ms=latency_ms,
                denied=denied,
                blocked=blocked,
            )
        )

    async def cancel_turn(self, turn_id: str, reason: str = "user") -> None:
        if not self.session_id or not self.connected:
            return
        await self._send_json(
            {
                "type": "turn.cancel",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "reason": reason,
            }
        )

    async def send_user_message(self, text: str) -> None:
        if not self.session_id or not self.connected:
            return
        await self._send_json({"type": "user.message", "session_id": self.session_id, "text": text})

    async def send_audio(self, pcm16: bytes) -> None:
        if not self.session_id or not pcm16 or len(pcm16) % 2 != 0:
            return
        if not self.session_capabilities.get("audio"):
            return
        async with self._send_lock:
            ws = self._ws
            if ws is None or ws.closed or not self.connected:
                return
            if not self._audio_started:
                await ws.send_str(json.dumps(audio_start_message(self.session_id), ensure_ascii=False))
                self._audio_started = True
            await ws.send_bytes(pcm16)

    async def end_audio(self) -> None:
        async with self._send_lock:
            if not self.session_id or not self._audio_started:
                return
            self._audio_started = False
            ws = self._ws
            if ws is not None and not ws.closed and self.connected:
                await ws.send_str(json.dumps(audio_end_message(self.session_id), ensure_ascii=False))

    async def ping(self) -> None:
        if self.connected:
            await self._send_json({"type": "ping", "ts_ms": now_ms()})

    async def close_session(self) -> None:
        if self.session_id and self.connected:
            try:
                await self._send_json({"type": "session.close", "session_id": self.session_id})
            except Exception:  # noqa: BLE001
                pass
        self.session_id = None
        self._audio_started = False

    async def _close_transport(self) -> None:
        self.connected = False
        self._audio_started = False
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._reader_task = None
        if self._ws is not None and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        self._ws = None
        if self._http is not None and not self._http.closed:
            try:
                await self._http.close()
            except Exception:  # noqa: BLE001
                pass
        self._http = None

    async def close(self) -> None:
        await self.close_session()
        await self._close_transport()


async def probe_gateway(
    gateway_url: str,
    *,
    token: str = "",
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Check gateway reachability, HTTP health metadata, and WS handshake/auth."""
    ws_url = normalize_gateway_url(gateway_url)
    if not ws_url:
        return {
            "ok": False,
            "latency_ms": 0,
            "gateway_url": "",
            "modes": [],
            "error": "Gateway URL is empty.",
        }
    health_url = gateway_health_url(ws_url)
    t0 = time.monotonic()
    version = ""
    modes: list[str] = []
    active_sessions = 0
    health_ok = False

    timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=min(5.0, timeout_s))
    try:
        async with aiohttp.ClientSession(timeout=timeout) as http:
            if health_url:
                try:
                    async with http.get(health_url) as resp:
                        if resp.status == 200:
                            data = await resp.json(content_type=None)
                            if isinstance(data, dict) and data.get("ok"):
                                health_ok = True
                                version = str(data.get("version") or "")
                                raw_modes = data.get("modes")
                                if isinstance(raw_modes, list):
                                    modes = [str(m) for m in raw_modes]
                                active_sessions = int(data.get("active_sessions") or 0)
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass

    client = GatewayClient(ws_url, token=token, client_name="openskydive-probe")
    try:
        welcome = await asyncio.wait_for(client.connect(), timeout=timeout_s)
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        caps = welcome.get("capabilities") if isinstance(welcome, dict) else {}
        if isinstance(caps, dict) and isinstance(caps.get("modes"), list) and not modes:
            modes = [str(m) for m in caps["modes"]]
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "version": version,
            "modes": modes,
            "active_sessions": active_sessions,
            "capabilities": caps if isinstance(caps, dict) else {},
        }
    except GatewayConnectionError as exc:
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "version": version,
            "modes": modes,
            "code": exc.code,
            "error": str(exc),
        }
    except asyncio.TimeoutError:
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "modes": modes,
            "code": "timeout",
            "error": f"Gateway connection timed out after {int(timeout_s)}s.",
        }
    finally:
        await client.close()
