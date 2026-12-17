"""Adapt a compact-DSL L2 model to the engine's JSON action stream.

The engine incrementally scans JSON objects from ``provider.stream_raw``. A local
L2 model served over an OpenAI-compatible endpoint is prompted with the compact
command DSL and streams lines such as ``click 76 124 Notes app icon``. This
adapter turns each complete line into a JSON action object so streaming
execution, safety and auditing work unchanged. Parse errors raise
``ProviderError`` before any action is emitted, allowing ``TieredProvider`` to
fall back to L3.
"""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

from ..actions import model_screen_size
from ..compact import parse_compact_commands
from .base import PlanContext, Provider, ProviderError, Usage, open_provider_stream


_EARLY_POINTER_RE = re.compile(r"^(click|double_click|right_click|move)\s+-?\d+\s+-?\d+\s+[^\s\d;]")
_NEXT_COMMAND_RE = re.compile(r"[;\n]")


class CompactAdapterProvider(Provider):
    streaming = True

    def __init__(self, inner: Provider, *, early_stream: bool = True) -> None:
        super().__init__()
        self.inner = inner
        self.name = inner.name
        self.early_stream = bool(early_stream)

    def _lines_to_objects(self, line: str, width: int, height: int) -> list[str]:
        stripped = line.strip()
        if not stripped:
            return []
        low = stripped.lower()
        if low.startswith(("think:", "thought:", "#", "//", "```")):
            return []
        try:
            actions = parse_compact_commands(line, width, height)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"L2 compact output could not be parsed: {exc}") from exc
        return [json.dumps({"thought": "", "message": "", "action": a.to_dict()}, ensure_ascii=False) + "\n" for a in actions]

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        try:
            width, height = model_screen_size(ctx.screen.size)
        except Exception:  # noqa: BLE001
            width, height = model_screen_size((int(ctx.screen_size[0]), int(ctx.screen_size[1])))
        buf = ""
        yielded = 0
        discarding = False
        async with open_provider_stream(self.inner, ctx) as stream:
            async for chunk in stream:
                buf += str(chunk)
                while True:
                    if discarding:
                        # Discard only the already emitted command's label, not a
                        # following semicolon-delimited command in the same line.
                        separator = _NEXT_COMMAND_RE.search(buf)
                        if separator is None:
                            buf = ""
                            break
                        buf = buf[separator.end():]
                        discarding = False
                        continue
                    if "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        for obj in self._lines_to_objects(line, width, height):
                            yielded += 1
                            yield obj
                        continue
                    # The real desktop may have no other source of button text.
                    # Safety review must see a complete label. The simulator has
                    # its own hit test, and move commands do not consume labels.
                    early = _EARLY_POINTER_RE.match(buf) if self.early_stream and ";" not in buf else None
                    if early and (ctx.mode == "virtual" or early[1] == "move"):
                        for obj in self._lines_to_objects(buf, width, height):
                            yielded += 1
                            yield obj
                        buf = ""
                        discarding = True
                    break
        if not discarding and buf.strip():
            for obj in self._lines_to_objects(buf, width, height):
                yielded += 1
                yield obj
        usage = getattr(self.inner, "last_usage", None)
        if usage is not None:
            self.last_usage = Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, total_tokens=usage.total_tokens)
            self.inner.last_usage = Usage()
        if yielded == 0:
            raise ProviderError("L2 compact response contained no executable command")

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        return await self.inner.complete_text(system, user, max_tokens=max_tokens)

    async def aclose(self) -> None:
        await self.inner.aclose()
