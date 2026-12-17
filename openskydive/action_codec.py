"""VLA-style action tokenization bridge (experimental).

Skydive's model speaks a compact line-oriented command DSL; OpenSkydive's
default policy emits JSON action objects and optional batched action chunks.
For open omni-VLA training it is often useful to discretize actions into a
small vocabulary (as RT-2/OpenVLA do with action tokens):

* special action tokens  ``<|act_click|>``, ``<|act_type|>``, ...
* normalized coordinate bins ``<|x_076|>``, ``<|y_124|>`` (0..999 over the
  screen extent, independent of resolution)
* optional chunk framing ``<|chunk_bos|> ... <|act_sep|> ... <|chunk_eos|>``

This module is a pure, dependency-light codec that round-trips every
OpenSkydive action type. It is not yet used by the default JSON prompt, but it
provides the canonical representation for future action-token fine-tuning and
coordinate-grounding experiments.
"""

from __future__ import annotations

from typing import Iterable

from .actions import Action, ActionError, normalize_action

COORD_BINS = 1000

SPECIAL_TOKENS: dict[str, str] = {
    "click": "<|act_click|>",
    "double_click": "<|act_double_click|>",
    "right_click": "<|act_right_click|>",
    "move": "<|act_move|>",
    "drag": "<|act_drag|>",
    "scroll": "<|act_scroll|>",
    "type": "<|act_type|>",
    "key": "<|act_key|>",
    "wait": "<|act_wait|>",
    "annotate": "<|act_annotate|>",
    "ask": "<|act_ask|>",
    "done": "<|act_done|>",
    "noop": "<|act_noop|>",
}
REVERSE_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}
FRAME_TOKENS = ["<|chunk_bos|>", "<|act_sep|>", "<|chunk_eos|>", "<|text_end|>", "<|field_sep|>"]


def bin_x(x: int, width: int, bins: int = COORD_BINS) -> int:
    if width <= 1:
        return 0
    x = max(0, min(width - 1, int(x)))
    return int(round(x * (bins - 1) / float(width - 1)))


def bin_y(y: int, height: int, bins: int = COORD_BINS) -> int:
    return bin_x(y, height, bins)


def unbinary(coord: int, extent: int, bins: int = COORD_BINS) -> int:
    if extent <= 1 or bins <= 1:
        return 0
    coord = max(0, min(bins - 1, int(coord)))
    return int(round(coord * (extent - 1) / float(bins - 1)))


def coord_token(prefix: str, coord: int, bins: int = COORD_BINS) -> str:
    return f"<|{prefix}_{coord:03d}|>"


def parse_coord_token(tok: str) -> tuple[str, int] | None:
    if not (tok.startswith("<|") and tok.endswith("|>")):
        return None
    body = tok[2:-2]
    if "_" not in body:
        return None
    prefix, _, num = body.rpartition("_")
    if prefix not in {"x", "y"} or not num.isdigit():
        return None
    value = int(num)
    if not 0 <= value < COORD_BINS:
        return None
    return prefix, value


def special_tokens() -> list[str]:
    return list(SPECIAL_TOKENS.values()) + FRAME_TOKENS


def _text_field(text: str | None) -> str:
    return text if text not in (None, "") else "<|empty|>"


def _read_text_field(tok: str) -> str | None:
    if tok == "<|empty|>":
        return None
    if tok == "<|null|>":
        return None
    return tok


def _xy(x: int | None, y: int | None, width: int, height: int) -> list[str]:
    if x is None or y is None:
        raise ActionError("coordinate action is missing x/y")
    return [coord_token("x", bin_x(x, width)), coord_token("y", bin_y(y, height))]


def encode_action(action: Action, width: int = 1280, height: int = 800) -> list[str]:
    """Encode one :class:`Action` into a flat list of tokens/payload strings."""
    t = action.type
    if t not in SPECIAL_TOKENS:
        raise ActionError(f"cannot tokenize action type '{t}'")
    out: list[str] = [SPECIAL_TOKENS[t]]
    if t in {"click", "double_click", "right_click"}:
        out += _xy(action.x, action.y, width, height)
        out.append(_text_field(action.label))
    elif t == "move":
        out += _xy(action.x, action.y, width, height)
    elif t == "drag":
        out += _xy(action.x, action.y, width, height)
        out += _xy(action.to_x, action.to_y, width, height)
    elif t == "scroll":
        out.append(str(int(action.amount or 0)))
    elif t == "type":
        out.append(_text_field(action.text))
    elif t == "key":
        out.append(_text_field(action.keys))
    elif t == "wait":
        out.append(str(int(action.duration_ms or 0)))
    elif t == "annotate":
        out.append(action.shape or "circle")
        out += _xy(action.x, action.y, width, height)
        if action.to_x is not None and action.to_y is not None:
            out += _xy(action.to_x, action.to_y, width, height)
        else:
            out += ["<|none|>", "<|none|>"]
        out.append(_text_field(action.text))
    elif t in {"ask", "done"}:
        out.append(_text_field(action.text))
    elif t == "noop":
        out.append(_text_field(action.text))
    return out


def decode_action(tokens: Iterable[str], width: int = 1280, height: int = 800) -> Action:
    """Decode tokens produced by :func:`encode_action` back into an Action."""
    toks = [str(t) for t in tokens]
    if not toks:
        raise ActionError("empty token sequence")
    head = toks[0]
    if head not in REVERSE_SPECIAL:
        raise ActionError(f"unknown action token '{head}'")
    t = REVERSE_SPECIAL[head]
    rest = toks[1:]

    def need(n: int) -> None:
        if len(rest) < n:
            raise ActionError(f"{t}: expected {n} payload token(s), got {len(rest)}")

    def coord_at(i: int, extent: int) -> int | None:
        tok = rest[i]
        if tok in {"<|none|>", "<|empty|>"}:
            return None
        parsed = parse_coord_token(tok)
        if parsed is None or parsed[0] not in {"x", "y"}:
            raise ActionError(f"invalid coordinate token '{tok}'")
        return unbinary(parsed[1], extent)

    raw: dict = {"type": t}
    if t in {"click", "double_click", "right_click"}:
        need(3)
        raw["x"], raw["y"] = coord_at(0, width), coord_at(1, height)
        raw["label"] = _read_text_field(rest[2])
    elif t == "move":
        need(2)
        raw["x"], raw["y"] = coord_at(0, width), coord_at(1, height)
    elif t == "drag":
        need(4)
        raw["x"], raw["y"] = coord_at(0, width), coord_at(1, height)
        raw["to_x"], raw["to_y"] = coord_at(2, width), coord_at(3, height)
    elif t == "scroll":
        need(1)
        raw["amount"] = int(rest[0])
    elif t == "type":
        need(1)
        raw["text"] = _read_text_field(rest[0]) or ""
    elif t == "key":
        need(1)
        raw["keys"] = _read_text_field(rest[0]) or ""
    elif t == "wait":
        need(1)
        raw["duration_ms"] = int(rest[0])
    elif t == "annotate":
        need(6)
        raw["shape"] = rest[0]
        raw["x"], raw["y"] = coord_at(1, width), coord_at(2, height)
        raw["to_x"], raw["to_y"] = coord_at(3, width), coord_at(4, height)
        raw["text"] = _read_text_field(rest[5])
    else:  # ask/done/noop
        need(1)
        raw["text"] = _read_text_field(rest[0])
    return normalize_action(raw, width, height)


def encode_chunk(actions: Iterable[Action], width: int = 1280, height: int = 800) -> list[str]:
    """Encode a VLA-style action chunk with framing tokens."""
    out = ["<|chunk_bos|>"]
    first = True
    for action in actions:
        if not first:
            out.append("<|act_sep|>")
        out += encode_action(action, width, height)
        first = False
    out.append("<|chunk_eos|>")
    return out


def decode_chunk(tokens: Iterable[str], width: int = 1280, height: int = 800) -> list[Action]:
    toks = list(tokens)
    if not toks or toks[0] != "<|chunk_bos|>" or toks[-1] != "<|chunk_eos|>":
        raise ActionError("chunk must start with <|chunk_bos|> and end with <|chunk_eos|>")
    body = toks[1:-1]
    if not body:
        return []
    # Split on action separators; text payloads equal to a separator are escaped
    # by the caller, so a simple split is sufficient for canonical tokens.
    groups: list[list[str]] = [[]]
    for tok in body:
        if tok == "<|act_sep|>":
            groups.append([])
        else:
            groups[-1].append(tok)
    return [decode_action(g, width, height) for g in groups if g]
