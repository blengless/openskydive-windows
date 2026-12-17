"""Small async helpers for Server-Sent Events and HTTP error reporting."""

from __future__ import annotations

import codecs
from typing import AsyncIterator

import aiohttp

from .base import ProviderError


async def iter_sse_data(resp: aiohttp.ClientResponse) -> AsyncIterator[str]:
    """Yield the payload of each ``data:`` SSE event.

    Supports CRLF line endings, comments, multi-line ``data:`` fields, and
    UTF-8 sequences split across network chunks.
    """
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""
    data_lines: list[str] = []

    def consume_line(line: str) -> str | None:
        line = line.rstrip("\r")
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines.clear()
                return payload
            return None
        if line.startswith(":"):
            return None
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
        return None

    async for raw in resp.content.iter_any():
        buffer += decoder.decode(raw)
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            payload = consume_line(line)
            if payload is not None:
                yield payload
    buffer += decoder.decode(b"", final=True)
    if buffer:
        payload = consume_line(buffer)
        if payload is not None:
            yield payload
    if data_lines:
        payload = "\n".join(data_lines)
        data_lines.clear()
        yield payload


async def raise_for_status(resp: aiohttp.ClientResponse, provider: str, hint: str = "") -> None:
    if resp.status < 400:
        return
    body = ""
    try:
        body = (await resp.text())[:600]
    except Exception:  # noqa: BLE001
        pass
    msg = f"{provider} API error {resp.status}: {body or resp.reason}"
    if resp.status in (401, 403):
        hint = hint or "Check the API key (environment variable or Settings → API key)."
    elif resp.status == 404:
        hint = hint or "Check the model name and base URL in Settings."
    elif resp.status == 429:
        hint = hint or "Rate limited — wait a moment or try a faster/smaller model."
    raise ProviderError(msg, hint=hint, status=resp.status)
