"""A small, explicit action vocabulary for local visual policies.

Only pixels and task context enter the model. The gateway returns proposals.
The agent on the client still owns approval, interruption and execution.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from .adapters import SessionConfig, TurnRequest

KEYS = ("Left", "Right", "Up", "Down", "Enter", "Tab", "Escape", "Space")
NAVIGATION = frozenset(KEYS[:4])
DEFAULT_WORDS = KEYS + ("Wait", "Done", "Click", "Type", "Scroll", "Ask")


def action_words(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return DEFAULT_WORDS
    values = [x.strip().title() for x in raw.split(",")]
    if any(w not in DEFAULT_WORDS for w in values):
        raise ValueError("Supported action names: " + ", ".join(DEFAULT_WORDS))
    return tuple(dict.fromkeys(values + ["Wait", "Done", "Ask"]))


def _describe(item: dict[str, Any]) -> str:
    a = item.get("action")
    if not isinstance(a, dict):
        return ""
    label = a.get("keys") if a.get("type") == "key" else a.get("type")
    name = "Escape" if label == "esc" else str(label).title()
    if name not in DEFAULT_WORDS:
        return ""
    return name if item.get("ok", True) else f"{name} (failed)"


def _quoted(text: str) -> str | None:
    # Never synthesize input from page content. A single user-provided literal
    # is the only text this low-latency policy is allowed to type.
    literals = re.findall(r'"([^"\r\n]+)"|“([^”\r\n]+)”|‘([^’\r\n]+)’', text)
    if len(literals) != 1:
        return None
    value = "".join(literals[0])
    return value if 0 < len(value) <= 512 and value.isprintable() else None


def _ask(message: str) -> dict[str, Any]:
    return {"type": "ask", "text": message}


def unchanged(a: bytes, b: bytes) -> bool:
    """Feedback only. This score never authorizes reuse of visual embeddings."""
    if not a or len(a) != len(b):
        return False
    return a == b or sum(abs(x - y) > 12 for x, y in zip(a, b)) <= len(a) // 1000


@dataclass
class Decision:
    action: dict[str, Any]
    input_tokens: int
    output_tokens: int
    blocked: frozenset[str]


def choose_action(
    model: Any, block: Any, cache: Any, cfg: SessionConfig, req: TurnRequest,
    corrections: tuple[str, ...], previous: bytes, blocked: frozenset[str],
) -> Decision:
    task = corrections[-1] if corrections else cfg.task
    prompt = "Task: " + cfg.task
    if cfg.instructions:
        prompt += "\nUser preferences: " + cfg.instructions
    if corrections:
        prompt += "\nLatest instructions: " + "\n".join(corrections)
    history = [_describe(item) for item in req.history[-4:] if isinstance(item, dict)]
    if history:
        prompt += "\nPrevious: " + ", ".join(w for w in history if w)
    prompt += "\nName the next action. Answer with one word."
    scores, tokens = model.scores(block, cache, prompt)
    if not scores or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid action scores")
    last = history[-1] if history else ""
    same = bool(last and not req.user_messages and unchanged(block.thumbnail, previous))
    if not same:
        blocked = frozenset()
    # Only re-rank the user's explicitly restricted navigation choices.
    # Never turn a failed keystroke into a click or other unrelated action.
    navigation_only = set(scores).difference({"Wait", "Done", "Ask"}) <= NAVIGATION
    # A repeated visual cue can legitimately request the same direction.
    # Require two consecutive identical commands before excluding one.
    if same and navigation_only and last in NAVIGATION and history[-2:] == [last, last]:
        blocked = blocked.union((last,))
    available = [w for w in scores if w not in blocked]
    word = max(available, key=scores.get)
    output = 1
    if last == "Type" and word == "Type" and not req.user_messages:
        action = _ask("The text was already entered. Please confirm the next step.")
    elif same and not navigation_only and word == last and word not in ("Done", "Ask", "Wait"):
        action = _ask("The previous action had no visible effect. What should I do next?")
    elif word in KEYS:
        action = {"type": "key", "keys": "esc" if word == "Escape" else word.lower()}
    elif word == "Type":
        literal = _quoted(task)
        action = {"type": "type", "text": literal} if literal else _ask("Please quote the exact text to type.")
    elif word == "Click":
        point, cost_in, cost_out = model.point(block, task)
        tokens += cost_in
        output += cost_out
        if point is None:
            action = _ask("Which visible item should I click?")
        else:
            action = {"type": "click", "x": point[0], "y": point[1]}
    elif word == "Scroll":
        # Both directions are ranked from the screenshot and task. A restricted
        # scroll-only action set still needs an explicit direction.
        if "Up" in scores and "Down" in scores:
            action = {"type": "scroll", "amount": -4 if scores["Up"] > scores["Down"] else 4}
        else:
            action = _ask("Enable Up and Down to specify a scrolling direction.")
    elif word == "Wait" and history[-3:] != ["Wait"] * 3:
        action = {"type": "wait", "duration_ms": 160}
    elif word == "Done":
        action = {"type": "done"}
    else:
        action = _ask("Please clarify the next step on the current screen.")
    return Decision(action, tokens, output, blocked)
