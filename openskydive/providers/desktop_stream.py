"""Incrementally read one Chat Completions desktop function call."""

from __future__ import annotations

import json
from io import StringIO
from typing import Any

from ..protocol import ProtocolError, canonicalize_key_chord, validate_norm1000_action
from .base import ProviderError

MAX_ARGUMENT_CHARS = 128 * 1024
_COORDS = ("x", "y", "to_x", "to_y")
_FIELDS = {*_COORDS, "type", "text", "keys", "amount", "duration_ms", "shape", "label"}


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(items) != len(obj):
        raise ProviderError("Duplicate field in desktop response.")
    return obj


def _reject_constant(value: str) -> None:
    raise ProviderError(f"Invalid number {value} in desktop response.")


def load_desktop_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ProviderError("Invalid JSON in desktop response.") from exc
    if not isinstance(data, dict):
        raise ProviderError("Expected a desktop response object.")
    return data


def _validate_step(step: Any, *, vision_only: bool) -> None:
    if not isinstance(step, dict) or step.keys() - _FIELDS or step.get("type") == "noop":
        raise ProviderError("Invalid desktop step.")
    if vision_only and step.get("type") == "open_app":
        raise ProviderError("Screen-only mode does not permit launching apps directly.")
    # The desktop function includes the right and bottom edges at 1000.
    # Validate required fields against actions.v2 (0..999) on a copy only.
    check = dict(step)
    for k in _COORDS:
        if k in step:
            if type(step[k]) is not int or not 0 <= step[k] <= 1000:
                raise ProviderError("Invalid desktop coordinate.")
            check[k] = min(step[k], 999)
    try:
        if step.get("type") == "key":
            check["keys"] = canonicalize_key_chord(step.get("keys"))
        validate_norm1000_action(check)
        if step.get("type") == "wait" and step["duration_ms"] > 15000:
            raise ProviderError("Desktop wait exceeds 15000 ms.")
    except ProtocolError as exc:
        raise ProviderError(f"Invalid desktop step: {exc}") from exc


class DesktopCall:
    """Accept one append-only call. No opening brace inside a string starts an action."""

    def __init__(self, *, vision_only: bool) -> None:
        self.vision_only = vision_only
        self.call_id = ""
        self.name = ""
        self.message = ""
        self.steps: list[dict[str, Any]] = []
        self._args = StringIO()
        self._stack = ""
        self._quoted = self._escaped = self._closed = False
        self._emitted = 0

    def feed(self, calls: Any, *, final: bool = False) -> list[dict[str, Any]]:
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ProviderError("Expected one desktop tool call.")
        call = calls[0]
        index = call.get("index", 0)
        if type(index) is not int or index != 0 or call.get("type") not in (None, "function"):
            raise ProviderError("Unexpected tool call index or type.")
        call_id = call.get("id")
        if call_id:
            if not isinstance(call_id, str) or len(call_id) > 512 or (self.call_id and self.call_id != call_id):
                raise ProviderError("Invalid or changing desktop tool call ID.")
            self.call_id = call_id
        fn = call.get("function")
        if not isinstance(fn, dict):
            raise ProviderError("Missing desktop function.")
        # Some compatible gateways serialize absent delta fields as null.
        name, fragment = fn.get("name"), fn.get("arguments")
        if any(value is not None and not isinstance(value, str) for value in (name, fragment)):
            raise ProviderError("Invalid desktop function delta.")
        self.name += name or ""
        if not "desktop".startswith(self.name):
            raise ProviderError("Unexpected function, expected desktop.")
        return self.feed_arguments(fragment or "", final=final)

    def feed_arguments(self, fragment: str, *, final: bool = False) -> list[dict[str, Any]]:
        """Read an append-only desktop plan from a tool call or structured output."""
        self._append(fragment)
        if final:
            self.finish()
        if self.name != "desktop" or (self.vision_only and not self._closed):
            return []
        new = self.steps[self._emitted:]
        self._emitted = len(self.steps)
        return new

    def _append(self, fragment: str) -> None:
        start = self._args.tell()
        if start + len(fragment) > MAX_ARGUMENT_CHARS:
            raise ProviderError("Desktop tool arguments too large.")
        self._args.write(fragment)
        boundary = None
        for i, char in enumerate(fragment, start + 1):
            if self._closed:
                if char not in " \t\n\r":
                    raise ProviderError("Unexpected data after desktop arguments.")
            elif self._quoted:
                if self._escaped:
                    self._escaped = False
                elif char == "\\":
                    self._escaped = True
                elif char == '"':
                    self._quoted = False
            elif char == '"':
                self._quoted = True
            elif char in "[{":
                self._stack += char
                # Arguments, steps array, and step. All other fields are scalars.
                if not "{[{".startswith(self._stack):
                    raise ProviderError("Unexpected nesting in desktop arguments.")
            elif char in "]}":
                if not self._stack or (self._stack[-1], char) not in (("[", "]"), ("{", "}")):
                    raise ProviderError("Unbalanced desktop arguments.")
                self._stack = self._stack[:-1]
                if not self._stack:
                    self._closed = True
                    boundary = i
                elif self._stack == "{[":
                    boundary = i

        if boundary is None:
            return
        # Validate the whole prefix with Python's JSON parser, including the
        # parent key and commas. At most eight step boundaries per request.
        args = self._args.getvalue()
        if not self._closed:
            suffix = args[boundary:].lstrip()
            if suffix and suffix[0] not in ",]":
                raise ProviderError("Invalid character after desktop step.")
        obj = load_desktop_json(args if self._closed else args[:boundary] + "]}")
        if obj.keys() - {"steps", "message", "thought"}:
            raise ProviderError("Unexpected desktop argument.")
        if any(not isinstance(obj.get(k, ""), str) for k in ("message", "thought")):
            raise ProviderError("Invalid desktop message.")
        steps = obj.get("steps")
        if not isinstance(steps, list) or not 1 <= len(steps) <= (1 if self.vision_only else 8):
            raise ProviderError("Invalid number of desktop steps.")
        for step in steps[len(self.steps):]:
            _validate_step(step, vision_only=self.vision_only)
        self.steps = steps
        self.message = obj.get("message", "").strip()

    def finish(self) -> None:
        if self.name != "desktop" or not self._closed:
            raise ProviderError("Incomplete desktop tool call.")
