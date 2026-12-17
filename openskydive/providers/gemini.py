"""Google Gemini generateContent streaming provider."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import AsyncIterator
from urllib.parse import quote

import aiohttp

from .base import PlanContext, Provider, ProviderError, Usage, _to_int, build_history_text, build_system_prompt, prepare_screen_jpeg
from .sse import iter_sse_data, raise_for_status


def _model_path(model: str) -> str:
    return model[7:] if model.startswith("models/") else model


def _stream_url(base_url: str, model: str, key: str) -> str:
    base = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    if not base.endswith("/v1beta") and not base.endswith("/v1"):
        base += "/v1beta"
    return f"{base}/models/{_model_path(model)}:streamGenerateContent?alt=sse&key={quote(str(key), safe='')}"


def _non_stream_url(base_url: str, model: str, key: str) -> str:
    base = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    if not base.endswith("/v1beta") and not base.endswith("/v1"):
        base += "/v1beta"
    return f"{base}/models/{_model_path(model)}:generateContent?key={quote(str(key), safe='')}"


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(self, *, model: str, base_url: str = "https://generativelanguage.googleapis.com", api_key: str = "", timeout: float = 120.0) -> None:
        super().__init__()
        self.model = model
        self.base_url = base_url or "https://generativelanguage.googleapis.com"
        self.api_key = api_key
        self.timeout = timeout
        self._session: aiohttp.ClientSession | None = None

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=20)
            )
        return self._session

    async def aclose(self) -> None:
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()

    def _payload(self, ctx: PlanContext) -> dict:
        image_b64 = base64.b64encode(prepare_screen_jpeg(ctx.screen)).decode("ascii")
        parts: list[dict] = []
        if ctx.prev_screen is not None:
            prev_b64 = base64.b64encode(prepare_screen_jpeg(ctx.prev_screen)).decode("ascii")
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": prev_b64}})
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": image_b64}})
        parts.append({"text": build_history_text(ctx)})
        return {
            "systemInstruction": {"parts": [{"text": build_system_prompt(ctx)}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": 1024},
        }

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        if not self.api_key:
            raise ProviderError("No API key configured for Gemini.", hint="Set GEMINI_API_KEY or paste a key in Settings.")
        url = _stream_url(self.base_url, self.model, self.api_key)
        try:
            session = self._ensure_session()
            async with session.post(url, allow_redirects=False, json=self._payload(ctx)) as resp:
                await raise_for_status(resp, "Gemini")
                content_type = (resp.content_type or "").lower()
                if "application/json" in content_type:
                    try:
                        data = await resp.json(content_type=None)
                    except ValueError as exc:
                        raise ProviderError(f"Invalid JSON from Gemini: {exc}") from exc
                    if not isinstance(data, (dict, list)):
                        raise ProviderError("Invalid JSON from Gemini: expected an object or array.")
                    events = data if isinstance(data, list) else [data]
                    if not events:
                        raise ProviderError("Gemini returned an empty stream.")
                    for event in events:
                        async for chunk in self._consume(event):
                            yield chunk
                    return
                saw = False
                async for data_raw in iter_sse_data(resp):
                    if not data_raw:
                        continue
                    try:
                        event = json.loads(data_raw)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    saw = True
                    async for chunk in self._consume(event):
                        yield chunk
                if not saw:
                    raise ProviderError("Gemini returned an empty stream.")
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            message = str(exc)
            if self.api_key:
                message = message.replace(self.api_key, "***").replace(quote(self.api_key, safe=""), "***")
            raise ProviderError(f"Could not reach Gemini: {message}") from exc

    async def _consume(self, event: dict) -> AsyncIterator[str]:
        if not isinstance(event, dict):
            return
        if event.get("error"):
            err = event["error"]
            msg = err.get("message", err) if isinstance(err, dict) else err
            raise ProviderError(f"Gemini error: {msg}")
        feedback = event.get("promptFeedback") or {}
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ProviderError(f"Gemini blocked the prompt: {feedback['blockReason']}")
        usage = event.get("usageMetadata")
        if isinstance(usage, dict):
            prev = self.last_usage
            self.last_usage = Usage(
                input_tokens=max(prev.input_tokens, _to_int(usage.get("promptTokenCount"))),
                output_tokens=max(prev.output_tokens, _to_int(usage.get("candidatesTokenCount"))),
                total_tokens=max(prev.total_tokens, _to_int(usage.get("totalTokenCount"))),
            )
        for cand in event.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content") or {}
            if not isinstance(content, dict):
                continue
            for part in content.get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                    yield part["text"]

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        if not self.api_key:
            raise ProviderError("No API key configured for Gemini.")
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        timeout = aiohttp.ClientTimeout(total=20, sock_connect=8)
        url = _non_stream_url(self.base_url, self.model, self.api_key)
        try:
            session = self._ensure_session()
            async with session.post(url, allow_redirects=False, json=payload, timeout=timeout) as resp:
                await raise_for_status(resp, "Gemini")
                data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            message = str(exc)
            if self.api_key:
                message = message.replace(self.api_key, "***").replace(quote(self.api_key, safe=""), "***")
            raise ProviderError(f"Could not reach Gemini: {message}") from exc
        except ValueError as exc:
            raise ProviderError(f"Invalid JSON from Gemini: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError("Gemini returned an invalid response.")
        if data.get("error"):
            err = data["error"]
            msg = err.get("message", err) if isinstance(err, dict) else err
            raise ProviderError(f"Gemini error: {msg}")
        feedback = data.get("promptFeedback") or {}
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ProviderError(f"Gemini blocked the prompt: {feedback['blockReason']}")
        out = []
        for cand in data.get("candidates") or []:
            if not isinstance(cand, dict):
                continue
            content = cand.get("content") or {}
            if not isinstance(content, dict):
                continue
            for part in content.get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    out.append(part["text"])
        return "".join(out)
