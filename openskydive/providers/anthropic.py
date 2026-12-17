"""Anthropic Messages API provider with SSE streaming."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import AsyncIterator

import aiohttp

from .base import PlanContext, Provider, ProviderError, Usage, _to_int, build_history_text, build_system_prompt, prepare_screen_jpeg
from .sse import iter_sse_data, raise_for_status


def _messages_url(base_url: str) -> str:
    base = (base_url or "https://api.anthropic.com").rstrip("/")
    if base.endswith("/messages"):
        return base
    if base.endswith("/v1"):
        return base + "/messages"
    return base + "/v1/messages"


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, *, model: str, base_url: str = "https://api.anthropic.com", api_key: str = "", timeout: float = 120.0) -> None:
        super().__init__()
        self.model = model
        self.base_url = base_url or "https://api.anthropic.com"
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

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        if not self.api_key:
            raise ProviderError("No API key configured for Anthropic.", hint="Set ANTHROPIC_API_KEY or paste a key in Settings.")
        image_b64 = base64.b64encode(prepare_screen_jpeg(ctx.screen)).decode("ascii")
        content: list[dict] = []
        if ctx.prev_screen is not None:
            prev_b64 = base64.b64encode(prepare_screen_jpeg(ctx.prev_screen)).decode("ascii")
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": prev_b64}})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}})
        content.append({"type": "text", "text": build_history_text(ctx)})
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "system": [
                {
                    "type": "text",
                    "text": build_system_prompt(ctx),
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": content}],
            "stream": True,
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Accept": "text/event-stream",
        }
        try:
            session = self._ensure_session()
            async with session.post(_messages_url(self.base_url), allow_redirects=False, headers=headers, json=payload) as resp:
                await raise_for_status(resp, "Anthropic")
                content_type = (resp.content_type or "").lower()
                if "application/json" in content_type:
                    try:
                        data = await resp.json(content_type=None)
                    except ValueError as exc:
                        raise ProviderError(f"Invalid JSON from Anthropic: {exc}") from exc
                    if not isinstance(data, dict):
                        raise ProviderError("Invalid JSON from Anthropic: expected an object.")
                    usage = data.get("usage") or {}
                    self.last_usage = Usage(
                        _to_int(usage.get("input_tokens")),
                        _to_int(usage.get("output_tokens")),
                    )
                    for block in data.get("content") or []:
                        if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                            yield block["text"]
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
                    etype = event.get("type")
                    if etype == "error":
                        err = event.get("error") or {}
                        msg = err.get("message", err) if isinstance(err, dict) else err
                        raise ProviderError(f"Anthropic stream error: {msg}")
                    if etype == "message_start":
                        message = event.get("message")
                        usage = message.get("usage") if isinstance(message, dict) else None
                        if isinstance(usage, dict):
                            self.last_usage.input_tokens = _to_int(usage.get("input_tokens"))
                    elif etype == "content_block_delta":
                        delta = event.get("delta") or {}
                        if isinstance(delta, dict) and delta.get("type") == "text_delta" and delta.get("text"):
                            yield delta["text"]
                    elif etype == "message_delta":
                        usage = event.get("usage") or {}
                        if isinstance(usage, dict) and usage.get("output_tokens") is not None:
                            self.last_usage.output_tokens = _to_int(usage.get("output_tokens"))
                if not saw:
                    raise ProviderError("Anthropic returned an empty stream.")
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ProviderError(f"Could not reach Anthropic: {exc}") from exc

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        if not self.api_key:
            raise ProviderError("No API key configured for Anthropic.")
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        timeout = aiohttp.ClientTimeout(total=20, sock_connect=8)
        url = _messages_url(self.base_url)
        try:
            session = self._ensure_session()
            async with session.post(url, allow_redirects=False, headers=headers, json=payload, timeout=timeout) as resp:
                await raise_for_status(resp, "Anthropic")
                data = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ProviderError(f"Could not reach Anthropic: {exc}") from exc
        except ValueError as exc:
            raise ProviderError(f"Invalid JSON from Anthropic: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError("Anthropic returned an invalid response.")
        return "".join(
            b.get("text", "")
            for b in (data.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "text"
        )
