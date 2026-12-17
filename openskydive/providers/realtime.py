# OpenSkydive Windows modification: pass an optional proxy through to the Realtime session.
"""Experimental full-duplex realtime omni sessions (streaming audio + screen video).

Skydive's native client carries Opus audio + H.264/HEVC screen video over WebRTC
to a server-side realtime model. OpenSkydive's default path is step-based
vision chat with streamed action tokens; this module adds the *duplex* path for
providers that accept continuous audio and image frames over WebSocket:

* :class:`GeminiLiveSession` — Gemini Live ``BidiGenerateContent`` protocol.
* :class:`OpenAIRealtimeSession` — OpenAI Realtime ``/v1/realtime`` protocol.

Both are intentionally small, dependency-free (aiohttp) and testable against a
local WebSocket server (see ``tests/test_realtime.py``). They are marked
experimental because live provider wire details evolve; the Web console already
streams PCM16 microphone frames to ``engine.realtime.send_audio`` when a session
is attached.

Typical usage::

    session = GeminiLiveSession(model="gemini-2.5-flash-native-audio", api_key=key, instructions=prompt)
    await session.connect()
    async def pump():
        async for event in session.events():
            if event["type"] == "text_delta":
                feed_token(event["text"])      # incremental JSON action parser
    task = asyncio.create_task(pump())
    await session.send_frame(jpeg_bytes)
    await session.send_audio(pcm16_16k)
    await session.send_text("Open Notes and write hello")
    ...
    await session.close()
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator
from urllib.parse import quote

import aiohttp


def pcm16_resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of signed 16-bit mono PCM (little-endian)."""
    if src_rate == dst_rate or not pcm:
        return pcm
    n = len(pcm) // 2
    if n <= 1:
        return pcm
    import array

    src = array.array("h")
    src.frombytes(pcm[: n * 2])
    if src.itemsize != 2:
        return pcm
    out_len = max(1, int(round(n * dst_rate / src_rate)))
    out = array.array("h", [0] * out_len)
    step = src_rate / float(dst_rate)
    for i in range(out_len):
        pos = i * step
        i0 = int(pos)
        if i0 >= n - 1:
            out[i] = src[n - 1]
        else:
            frac = pos - i0
            out[i] = int(round(src[i0] * (1 - frac) + src[i0 + 1] * frac))
    return out.tobytes()


class RealtimeSession(ABC):
    """Minimal duplex session: send audio/frames/text, iterate semantic events."""

    name = "realtime"

    def __init__(self, *, model: str, api_key: str = "", instructions: str = "") -> None:
        self.model = model
        self.api_key = api_key
        self.instructions = instructions
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._session: aiohttp.ClientSession | None = None
        self._reader_task: asyncio.Task | None = None
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=256)
        self.connected = False

    # ------------------------------------------------------------ lifecycle
    @abstractmethod
    async def connect(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def send_audio(self, pcm16: bytes) -> None:
        raise NotImplementedError

    @abstractmethod
    async def send_frame(self, jpeg: bytes) -> None:
        raise NotImplementedError

    @abstractmethod
    async def send_text(self, text: str) -> None:
        raise NotImplementedError

    async def _abort_transport(self) -> None:
        self.connected = False
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._reader_task = None
        ws, session = self._ws, self._session
        self._ws = None
        self._session = None
        try:
            if ws is not None and not ws.closed:
                await ws.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if session is not None and not session.closed:
                await session.close()
        except Exception:  # noqa: BLE001
            pass

    async def close(self) -> None:
        await self._abort_transport()
        while True:
            try:
                self._events.put_nowait(None)
                break
            except asyncio.QueueFull:
                try:
                    self._events.get_nowait()
                except asyncio.QueueEmpty:
                    continue

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            item = await self._events.get()
            if item is None:
                break
            yield item

    async def _emit(self, event: dict[str, Any]) -> None:
        try:
            self._events.put_nowait(event)
        except asyncio.QueueFull:
            # Drop the oldest non-terminal event to make room.
            try:
                self._events.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                self._events.put_nowait(event)
            except asyncio.QueueFull:
                pass

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None or self._ws.closed:
            raise RuntimeError("realtime session is not connected")
        await self._ws.send_str(json.dumps(payload, ensure_ascii=False))

    async def _start_reader(self, parser) -> None:
        self._reader_task = asyncio.create_task(self._read_loop(parser), name=f"openskydive-{self.name}-reader")

    async def _read_loop(self, parser) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    try:
                        data = json.loads(msg.data.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        continue
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                else:
                    continue
                try:
                    events = parser(data)
                except Exception as exc:  # noqa: BLE001
                    await self._emit({"type": "error", "message": f"realtime parse error: {exc}"})
                    continue
                for event in events:
                    await self._emit(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._emit({"type": "error", "message": f"realtime reader stopped: {exc}"})
        finally:
            self.connected = False
            await self._emit({"type": "closed"})


class GeminiLiveSession(RealtimeSession):
    """Gemini Live API ``BidiGenerateContent`` adapter (experimental)."""

    name = "gemini-live"
    DEFAULT_HOST = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str = "",
        instructions: str = "",
        url: str | None = None,
        dialect: str = "media",
    ) -> None:
        super().__init__(model=model, api_key=api_key, instructions=instructions)
        self.url = url
        self.dialect = dialect  # "media" -> realtimeInput.audio/video, "chunks" -> mediaChunks

    def _url(self) -> str:
        if self.url:
            return self.url
        sep = "&" if "?" in self.DEFAULT_HOST else "?"
        return f"{self.DEFAULT_HOST}{sep}key={quote(str(self.api_key), safe='')}"

    def setup_message(self) -> dict[str, Any]:
        setup: dict[str, Any] = {
            "model": self.model if self.model.startswith("models/") else f"models/{self.model}",
            "generationConfig": {"responseModalities": ["TEXT"]},
        }
        if self.instructions:
            setup["systemInstruction"] = {"parts": [{"text": self.instructions}]}
        return {"setup": setup}

    async def connect(self) -> None:
        try:
            self._session = aiohttp.ClientSession()
            self._ws = await self._session.ws_connect(self._url(), heartbeat=25, max_msg_size=16 * 1024 * 1024)
            self.connected = True
            await self._send_json(self.setup_message())
            await self._start_reader(self.parse_server_message)
        except Exception:
            await self._abort_transport()
            raise

    async def send_audio(self, pcm16: bytes) -> None:
        data = base64.b64encode(pcm16).decode("ascii")
        if self.dialect == "chunks":
            payload = {"realtimeInput": {"mediaChunks": [{"mimeType": "audio/pcm;rate=16000", "data": data}]}}
        else:
            payload = {"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": data}}}
        await self._send_json(payload)

    async def send_frame(self, jpeg: bytes) -> None:
        data = base64.b64encode(jpeg).decode("ascii")
        if self.dialect == "chunks":
            payload = {"realtimeInput": {"mediaChunks": [{"mimeType": "image/jpeg", "data": data}]}}
        else:
            payload = {"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": data}}}
        await self._send_json(payload)

    async def send_text(self, text: str) -> None:
        await self._send_json(
            {"clientContent": {"turns": [{"role": "user", "parts": [{"text": text}]}], "turnComplete": True}}
        )

    async def send_audio_activity(self, active: bool) -> None:
        """Explicitly open/close an audio turn when server VAD is disabled."""
        await self._send_json({"realtimeInput": {"audioStreamEnd": True} if not active else {"activityStart": {}}})

    @staticmethod
    def parse_server_message(data: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if not isinstance(data, dict):
            return events
        if "setupComplete" in data:
            events.append({"type": "setup_complete"})
        if "error" in data:
            raw_err = data["error"]
            msg = raw_err.get("message", raw_err) if isinstance(raw_err, dict) else raw_err
            events.append({"type": "error", "message": str(msg)})
        if "goAway" in data:
            events.append({"type": "go_away", "data": data["goAway"]})
        usage = data.get("usageMetadata")
        if isinstance(usage, dict) and usage:
            events.append({"type": "usage", "usage": usage})
        sc = data.get("serverContent")
        if isinstance(sc, dict):
            if sc.get("interrupted"):
                events.append({"type": "interrupted"})
            model_turn = sc.get("modelTurn")
            if isinstance(model_turn, dict):
                for part in model_turn.get("parts") or []:
                    if isinstance(part, dict):
                        if isinstance(part.get("text"), str) and part["text"]:
                            events.append({"type": "text_delta", "text": part["text"]})
                        if part.get("functionCall"):
                            events.append({"type": "tool_call", "call": part["functionCall"]})
            input_tx = sc.get("inputTranscription")
            if isinstance(input_tx, dict) and input_tx.get("text"):
                events.append({"type": "input_transcript", "text": input_tx["text"]})
            output_tx = sc.get("outputTranscription")
            if isinstance(output_tx, dict) and output_tx.get("text"):
                events.append({"type": "output_transcript", "text": output_tx["text"]})
            if sc.get("turnComplete"):
                events.append({"type": "turn_complete"})
        tc = data.get("toolCall")
        if isinstance(tc, dict):
            calls = tc.get("functionCalls") or []
            if isinstance(calls, list):
                for call in calls:
                    events.append({"type": "tool_call", "call": call})
        return events


class OpenAIRealtimeSession(RealtimeSession):
    """OpenAI Realtime API adapter (experimental; text output for action JSON)."""

    name = "openai-realtime"
    DEFAULT_URL = "wss://api.openai.com/v1/realtime"

    def __init__(
        self,
        *,
        model: str = "gpt-realtime",
        api_key: str = "",
        instructions: str = "",
        url: str | None = None,
        input_rate: int = 16000,
        proxy: str | None = None,
    ) -> None:
        super().__init__(model=model, api_key=api_key, instructions=instructions)
        self.url = url
        self.proxy = proxy
        self.input_rate = input_rate

    def _url(self) -> str:
        if self.url:
            return self.url
        return f"{self.DEFAULT_URL}?model={self.model}"

    def session_update_message(self) -> dict[str, Any]:
        session: dict[str, Any] = {
            "instructions": self.instructions,
            "output_modalities": ["text"],
            "type": "realtime",
        }
        return {"type": "session.update", "session": session}

    async def connect(self) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            self._session = aiohttp.ClientSession(**({"proxy": self.proxy} if self.proxy else {}))
            self._ws = await self._session.ws_connect(self._url(), headers=headers, heartbeat=25, max_msg_size=16 * 1024 * 1024)
            self.connected = True
            await self._send_json(self.session_update_message())
            await self._start_reader(self.parse_server_message)
        except Exception:
            await self._abort_transport()
            raise

    async def send_audio(self, pcm16: bytes) -> None:
        audio = pcm16_resample(pcm16, self.input_rate, 24000) if self.input_rate != 24000 else pcm16
        await self._send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode("ascii")})

    async def send_frame(self, jpeg: bytes) -> None:
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": data_url}],
                },
            }
        )

    async def send_text(self, text: str, *, create_response: bool = True) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
            }
        )
        if create_response:
            await self._send_json({"type": "response.create"})

    async def send_frame_data_url(self, data_url: str) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": data_url}],
                },
            }
        )

    @staticmethod
    def parse_server_message(data: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if not isinstance(data, dict):
            return events
        t = data.get("type")
        if t == "session.updated":
            events.append({"type": "setup_complete"})
        elif t == "response.output_text.delta":
            if data.get("delta"):
                events.append({"type": "text_delta", "text": str(data["delta"])})
        elif t == "response.output_text.done":
            events.append({"type": "text_done", "text": str(data.get("text") or "")})
        elif t == "response.output_audio_transcript.delta":
            if data.get("delta"):
                events.append({"type": "text_delta", "text": str(data["delta"])})
        elif t == "response.done":
            response = data.get("response")
            events.append({"type": "turn_complete", "response": response})
            usage = response.get("usage") if isinstance(response, dict) else None
            if usage:
                events.append({"type": "usage", "usage": usage})
        elif t in ("input_audio_buffer.speech_started", "response.cancelled"):
            events.append({"type": "interrupted"})
        elif t == "error":
            err = data.get("error")
            msg = err.get("message", err) if isinstance(err, dict) else err
            events.append({"type": "error", "message": str(msg)})
        elif t in ("response.function_call_arguments.delta", "response.output_item.added"):
            events.append({"type": "tool_call_delta", "data": data})
        return events


def run_stub_clock() -> float:
    return time.time()
