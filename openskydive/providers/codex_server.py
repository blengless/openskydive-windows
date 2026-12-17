"""Private stdio transport for one engine. Each task owns a separate Codex thread."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
import shutil
import subprocess
import tempfile
from typing import Any

from .base import ProviderError


_HINT = "Install a recent Codex CLI, run codex login and check codex login status."
_DISABLE = (
    "shell_tool", "unified_exec", "apps", "plugins", "computer_use", "browser_use",
    "hooks", "image_generation", "multi_agent", "memories",
)
_EVENTS = {
    "item/started", "item/agentMessage/delta", "item/completed", "turn/completed",
    "thread/tokenUsage/updated", "error",
}


class CodexAppServer:
    """Single active task, one reader, correlated replies and bounded turn events."""

    def __init__(self) -> None:
        self.process: asyncio.subprocess.Process | None = None
        self.events: asyncio.Queue = asyncio.Queue(maxsize=4096)
        self._lock = asyncio.Lock()
        self._reader: asyncio.Task | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._thread: str | None = None

    async def start(self) -> None:
        async with self._lock:
            if self.process is not None:
                if self.process.returncode is None and self._reader and not self._reader.done():
                    return
                await self._shutdown()
            cli = shutil.which("codex")
            if not cli:
                raise ProviderError("Codex CLI was not found on PATH.", hint=_HINT)
            args = [
                cli, "app-server", "--stdio",
                "-c", 'model_provider="openskydive"',
                "-c", 'model_providers.openskydive={name="OpenAI",wire_api="responses",'
                      'requires_openai_auth=true,supports_websockets=false}',
                "-c", 'web_search="disabled"', "-c", "mcp_servers={}",
            ]
            for feature in _DISABLE:
                args.extend(["--disable", feature])
            env = os.environ.copy()
            for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
                env.pop(name, None)
            self._directory = tempfile.TemporaryDirectory(prefix="openskydive-codex-")
            self.events = asyncio.Queue(maxsize=4096)
            try:
                self.process = await asyncio.create_subprocess_exec(
                    *args, cwd=self._directory.name, env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, limit=16 * 1024 * 1024,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                self._reader = asyncio.create_task(self._read(), name="codex-stdio")
                await self.request("initialize", {
                    "clientInfo": {"name": "openskydive", "title": "OpenSkydive", "version": "0.1.0"},
                    "capabilities": {"experimentalApi": True},
                })
                await self._write({"method": "initialized", "params": {}})
            except BaseException as exc:
                await self._shutdown()
                if isinstance(exc, OSError):
                    raise ProviderError("Could not start Codex App Server.", hint=_HINT) from exc
                raise

    async def _write(self, message: dict) -> None:
        proc = self.process
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise ProviderError("Codex App Server is offline.", hint=_HINT)
        proc.stdin.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
        await proc.stdin.drain()

    async def request(self, method: str, params: dict) -> dict[str, Any]:
        if not self._reader or self._reader.done():
            raise ProviderError("Lost the Codex App Server connection.", hint=_HINT)
        if method == "thread/start":
            params = {**params, "cwd": self._directory.name}
        if method in {"thread/start", "thread/unsubscribe", "turn/start"}:
            # No previous turn shares this queue, including during interruption.
            self._thread = params.get("threadId") if method == "turn/start" else None
            self.events = asyncio.Queue(maxsize=4096)
        self._next_id += 1
        rid = self._next_id
        reply = asyncio.get_running_loop().create_future()
        self._pending[rid] = reply

        async def exchange() -> dict:
            await self._write({"id": rid, "method": method, "params": params})
            return await reply

        try:
            # Include the write in the deadline in case the server stops reading images.
            result = await asyncio.wait_for(exchange(), 15)
        except (OSError, asyncio.TimeoutError) as exc:
            raise ProviderError(f"Codex did not respond to {method}.", hint=_HINT) from exc
        finally:
            self._pending.pop(rid, None)
        if not isinstance(result, dict):
            raise ProviderError(f"Invalid Codex response to {method}.")
        return result

    async def _read(self) -> None:
        proc = self.process
        assert proc and proc.stdout
        try:
            while line := await proc.stdout.readline():
                event = json.loads(line)
                method = event.get("method")
                if "id" in event:
                    if method:
                        # Never delegate OS access, approval or tool execution to Codex.
                        await self._write({"id": event["id"], "error": {
                            "code": -32601, "message": "Client requests are disabled.",
                        }})
                        continue
                    pending = self._pending.get(event["id"])
                    if pending and not pending.done():
                        if event.get("error"):
                            pending.set_exception(ProviderError("Codex rejected the request.", hint=_HINT))
                        else:
                            pending.set_result(event.get("result"))
                elif method in _EVENTS and self._thread:
                    params = event.get("params", {})
                    if method in ("item/started", "item/completed") and params.get("item", {}).get("type") != "agentMessage":
                        continue  # Don't queue echoed user messages containing image data.
                    if params.get("threadId") == self._thread:
                        self.events.put_nowait(event)
        except (ValueError, AttributeError, TypeError, OSError, asyncio.QueueFull):
            pass
        finally:
            for pending in self._pending.values():
                if not pending.done():
                    pending.set_exception(ProviderError("Codex App Server disconnected.", hint=_HINT))
            if self.events.full():
                self.events.get_nowait()
            self.events.put_nowait(None)

    async def _shutdown(self) -> None:
        proc = self.process
        if proc is not None:
            if proc.stdin:
                proc.stdin.close()
            # Stdio EOF lets App Server shut down its own helpers before we reap it.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), 1.5)
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), 1.5)
            if self._reader:
                self._reader.cancel()
                await asyncio.gather(self._reader, return_exceptions=True)
        self._thread = None
        self._reader = self.process = None
        if self._directory:
            self._directory.cleanup()
            self._directory = None

    async def aclose(self) -> None:
        async with self._lock:
            await self._shutdown()
