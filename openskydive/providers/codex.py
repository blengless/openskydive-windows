"""A task-scoped, screenshot-only planner on a reusable Codex App Server."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
import json
import re
from typing import AsyncIterator

from .base import (
    PlanContext, Provider, ProviderError, Usage, _to_int, build_history_text,
    image_data_url, model_frame_size_for_context,
)
from .codex_server import CodexAppServer
from .desktop_stream import DesktopCall
from .openai_compat import _build_tool_system_prompt, _convert_tool_steps_to_pixels


def _output_schema(vision_only: bool) -> dict:
    """Strict structured output. Only fields relevant to this action are required."""
    def obj(fields: dict) -> dict:
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    def step(types: str, **fields: dict) -> dict:
        return obj({"type": {"type": "string", "enum": types.split()}, **fields})

    text = {"type": "string"}
    coord = {"type": "integer", "minimum": 0, "maximum": 1000}
    point = {"x": coord, "y": coord}
    actions = [
        step("click double_click right_click", **point, label=text),
        step("move", **point),
        step("drag", **point, to_x=coord, to_y=coord, label=text),
        step("scroll", **point, amount={"type": "integer"}),
        step("key", keys=text),
        step("type ask done" if vision_only else "type ask done open_app", text=text),
        step("wait", duration_ms={"type": "integer", "minimum": 0, "maximum": 15000}),
        step("annotate", **point, to_x=coord, to_y=coord, text=text,
             shape={"type": "string", "enum": ["circle", "arrow", "rect", "highlight", "text"]}),
    ]
    return obj({"steps": {"type": "array", "minItems": 1, "maxItems": 1 if vision_only else 8,
                          "items": {"anyOf": actions}}})


class _Answer:
    """Only stream an explicitly identified final answer, never a progress message."""

    def __init__(self, vision_only: bool) -> None:
        self.call = DesktopCall(vision_only=vision_only)
        self.call.name = "desktop"
        self.item_id: str | None = None
        self.prefix = ""
        self.complete = False
        self.on_success: list[dict] = []

    def feed(self, method: str, params: dict) -> list[dict]:
        if method == "item/agentMessage/delta":
            if not self.item_id or params.get("itemId") != self.item_id:
                return []
            fragment = params.get("delta")
            if not isinstance(fragment, str) or self.complete:
                raise ProviderError("Invalid Codex answer delta.")
            self.prefix += fragment
            steps = self.call.feed_arguments(fragment)
        else:
            item = params.get("item", {})
            if item.get("type") != "agentMessage" or item.get("phase") not in ("final_answer", None):
                return []
            if method == "item/started":
                if item.get("phase") == "final_answer":
                    if self.item_id or self.complete:
                        raise ProviderError("Multiple Codex answers in one turn.")
                    self.item_id = item.get("id")
                return []
            if method != "item/completed":
                return []
            text = item.get("text")
            if (self.complete or (self.item_id and self.item_id != item.get("id"))
                    or not isinstance(text, str) or not text.startswith(self.prefix)):
                raise ProviderError("Conflicting Codex final answer.")
            # Some versions send no deltas, or coalesce the last few characters.
            steps = self.call.feed_arguments(text[len(self.prefix):], final=True)
            self.complete = True

        ready = []
        for step in steps:
            if self.on_success:
                raise ProviderError("Unexpected input after a terminal action.")
            if step["type"] in {"ask", "done"}:
                self.on_success.append(step)
            else:
                ready.append(step)
        if not self.item_id:
            # When a CLI omits the final-answer start event, wait for a successful
            # turn before trusting the completed message, including nonterminal input.
            self.on_success[:0] = ready
            return []
        return ready


class CodexProvider(Provider):
    """One instance per task. Process ownership stays with the engine when supplied."""

    name = "codex"
    verify_actions = True

    def __init__(self, *, model: str = "", fast: bool = False, timeout: float = 90.0,
                 server: CodexAppServer | None = None) -> None:
        super().__init__()
        self.model = model.strip() or ("gpt-6.3-astra" if fast else "")
        self.fast = fast
        self.timeout = timeout
        self._server = server or CodexAppServer()
        self._owner = server is None
        self._thread: str | None = None
        self._rounds = 0
        self._context: tuple | None = None

    async def _start_thread(self, ctx: PlanContext) -> None:
        if self.model and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}", self.model):
            raise ProviderError("Invalid Codex model ID.")
        await self._server.start()
        params = {
            "modelProvider": "openskydive", "ephemeral": True, "sandbox": "read-only",
            "approvalPolicy": "never", "environments": [], "serviceTier": "priority" if self.fast else "default",
            "baseInstructions": _build_tool_system_prompt(ctx, cli=True) + "\n"
            "Output only a steps array inside a JSON object. Use one final answer, no commentary. "
            "Use lower-case key chords like ctrl+l. Propose no more than 8 actions. "
            "Past plans are only proposals. Only execution receipts describe actual inputs. "
            "Compare the latest screen with the goal; never repeat an already applied input.",
        }
        if self.model:
            params["model"] = self.model
        if self.fast:
            catalog = await self._server.request("model/list", {})
            available = any(
                m.get("model") == self.model and
                any(t.get("id") == "priority" for t in m.get("serviceTiers", []))
                for m in catalog.get("data", [])
            )
            if not available:
                raise ProviderError("Codex Fast is unavailable for this account or model.",
                                    hint="Disable Fast in Settings or select a supported model.")
        result = await self._server.request("thread/start", params)
        self._thread = result["thread"]["id"]
        if result.get("serviceTier", "default") != params["serviceTier"]:
            raise ProviderError("Codex did not accept the selected speed tier.")
        sandbox = result.get("sandbox", {})
        if (sandbox.get("type") != "readOnly" or sandbox.get("networkAccess", False)
                or result.get("approvalPolicy") != "never"):
            raise ProviderError("Codex did not accept the requested read-only sandbox.")
        self._rounds = 0

    async def _release(self, turn_id: str | None = None) -> None:
        thread_id, self._thread = self._thread, None
        if not thread_id:
            return
        try:
            if turn_id:
                await asyncio.wait_for(self._server.request("turn/interrupt", {
                    "threadId": thread_id, "turnId": turn_id,
                }), 1)
            await asyncio.wait_for(self._server.request("thread/unsubscribe", {"threadId": thread_id}), 1)
        except (asyncio.TimeoutError, ProviderError):
            await self._server.aclose()

    async def aclose(self) -> None:
        await self._release()
        if self._owner:
            await self._server.aclose()

    async def _turn(self, ctx: PlanContext) -> AsyncIterator[list[dict]]:
        context = (ctx.task, ctx.vision_only, ctx.instructions, tuple(ctx.memories))
        if self._thread and (context != self._context or self._rounds >= 12):
            await self._release()
        turn_id = None
        completed = False
        try:
            if not self._thread:
                await self._start_thread(ctx)
                self._context = context
            text = build_history_text(ctx)
            if not ctx.vision_only and ctx.metadata.get("active_window"):
                text += "\nActive window: " + str(ctx.metadata["active_window"])
            images = [ctx.screen]
            if ctx.prev_screen is not None and not self._rounds:
                images.insert(0, ctx.prev_screen)
                text += "\nImages in order: previous screen, current screen."
            inputs = [{"type": "image", "url": image_data_url(frame, quality=82)} for frame in images]
            inputs.append({"type": "text", "text": text, "text_elements": []})
            result = await self._server.request("turn/start", {
                "threadId": self._thread, "input": inputs, "effort": "low",
                "outputSchema": _output_schema(ctx.vision_only),
            })
            turn_id = result["turn"]["id"]
            self._rounds += 1
            answer = _Answer(ctx.vision_only)
            deadline = asyncio.get_running_loop().time() + self.timeout
            while True:
                left = deadline - asyncio.get_running_loop().time()
                if left <= 0:
                    raise asyncio.TimeoutError
                event = await asyncio.wait_for(self._server.events.get(), left)
                if event is None:
                    raise ProviderError("Codex disconnected mid-turn. Check the screen before retrying.")
                method, params = event["method"], event["params"]
                if params.get("threadId") != self._thread:
                    continue
                event_turn = params.get("turn", {}).get("id") if method == "turn/completed" else params.get("turnId")
                if event_turn != turn_id:
                    continue
                if method == "thread/tokenUsage/updated":
                    last = params["tokenUsage"]["last"]
                    inputs_used = _to_int(last.get("inputTokens"))
                    outputs_used = _to_int(last.get("outputTokens"))
                    self.last_usage = Usage(inputs_used, outputs_used,
                                            _to_int(last.get("totalTokens"), inputs_used + outputs_used))
                elif method == "turn/completed":
                    if params["turn"].get("status") != "completed" or not answer.complete:
                        raise ProviderError("Codex did not complete a valid action plan.")
                    completed = True
                    if answer.on_success:
                        yield answer.on_success
                    return
                elif method == "error":
                    if not params.get("willRetry") or answer.call.steps:
                        raise ProviderError("Codex failed during planning. Check the screen before retrying.")
                else:
                    steps = answer.feed(method, params)
                    if steps:
                        yield steps
        except asyncio.TimeoutError as exc:
            raise ProviderError("Codex timed out. Check your connection and retry.") from exc
        except (KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("Unexpected Codex App Server response. Check your CLI version.") from exc
        finally:
            if not completed:
                # Never retry a partially delivered plan, nor reuse a thread with
                # unknown execution state. Losing the start reply invalidates stdio.
                if turn_id:
                    await self._release(turn_id)
                else:
                    self._thread = None
                    await self._server.aclose()

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage()
        size = model_frame_size_for_context(ctx)
        async with aclosing(self._turn(ctx)) as stream:
            async for steps in stream:
                actions = _convert_tool_steps_to_pixels(steps, size)
                payload = {"action": actions[0]} if len(actions) == 1 else {"actions": actions}
                yield json.dumps(payload, ensure_ascii=False)
