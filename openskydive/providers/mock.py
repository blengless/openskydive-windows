"""Deterministic scripted planner for the virtual demo desktop.

The mock provider is a reactive state machine: it inspects the live virtual
desktop metadata (what app is open, what is focused, selected files, drafts...)
plus executed step history and emits one JSON action per model turn. It lets
the whole product (safety confirmations, streaming UI, audit log) run with no
API key, and gives the test-suite deterministic end-to-end coverage.
"""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

from ..backends.virtual import APP_TITLES, INITIAL_FILES
from .base import PlanContext, Provider, Usage

ANNOTATE_WORDS = ("annotate", "annotation", "circle", "draw", "highlight", "point out", "teach", "标注", "画", "圈", "教")
MESSAGE_WORDS = ("message", "send", "text to", "发消息", "发送", "消息", "告诉")
DELETE_WORDS = ("delete", "remove", "trash", "删除", "删掉")
NOTE_WORDS = ("note", "write", "summarize", "笔记", "写")
STAR_RE = re.compile(r"(?<![a-z])stars?(?![a-z])|⭐|星标|点星", re.I)


def extract_text(task: str, default: str) -> str:
    """Pull the payload out of a task like 'Write a note: <content>'."""
    m = re.search(r'["“](.+?)["”]', task)
    parts = re.split("[:：]", task, maxsplit=1)
    if len(parts) == 2 and parts[1].strip() and (not m or len(parts[0]) < m.start()):
        return parts[1].strip().strip('"“”')
    if m:
        return m.group(1).strip()
    m = re.search(r"(?:about|关于|说)\s+(.+)$", task, flags=re.I)
    if m:
        return m.group(1).strip().strip("。.")
    return default


class MockProvider(Provider):
    name = "mock"
    streaming = True

    async def stream_raw(self, ctx: PlanContext) -> AsyncIterator[str]:
        self.last_usage = Usage(input_tokens=0, output_tokens=0, total_tokens=0)
        plan = self._plan(ctx)
        yield json.dumps(plan, ensure_ascii=False)

    async def complete_text(self, system: str, user: str, max_tokens: int = 256) -> str:
        return json.dumps({"decision": "allow", "category": "benign", "reason": "scripted demo monitor"})

    # ------------------------------------------------------------------ planner
    def _plan(self, ctx: PlanContext) -> dict[str, Any]:
        def click(x: int, y: int, label: str) -> dict[str, Any]:
            return {"action": {"type": "click", "x": int(x), "y": int(y), "label": label}, "thought": f"Click {label}.", "message": ""}

        def done(text: str, thought: str = "Task complete.") -> dict[str, Any]:
            return {"action": {"type": "done", "text": text}, "thought": thought, "message": text}

        if ctx.mode != "virtual":
            return done(
                "The scripted demo planner only understands the virtual demo desktop. "
                "Run `openskydive demo`, or configure a real model provider in Settings."
            )

        task = (ctx.task or "").strip()
        t = task.lower()
        meta = ctx.metadata or {}
        state = meta.get("virtual_state") or {}
        targets: dict[str, Any] = meta.get("targets") or {}
        history = ctx.history or []
        last = history[-1] if history else {}
        last_denied = bool(last) and last.get("kind") == "denied"

        def ok_actions(action_type: str, pred=None) -> list[dict[str, Any]]:
            out = []
            for h in history:
                if h.get("kind") == "denied" or not h.get("ok"):
                    continue
                a = h.get("action") or {}
                if a.get("type") == action_type and (pred is None or pred(a)):
                    out.append(a)
            return out

        active = state.get("active_app")
        focus = state.get("focus")

        for app, title in APP_TITLES.items():
            ttl = title.lower()
            if (
                t == f"open {ttl}"
                or re.fullmatch(rf"(?:open|launch|switch to|bring up|go to|start)(?:\s+the)?\s+{re.escape(ttl)}(?:\s+app)?", t)
                or t in {f"打开{ttl}", f"启动{ttl}", f"切换到{ttl}"}
            ):
                if active == app:
                    return done(f"{title} is open.")
                return click(*targets[f"icon:{app}"], label=f"{title} app icon")

        # ---- Curriculum subtasks (draft/select/compose) -----------------------
        if any(k in t for k in ("without sending", "but do not send", "不要发送")) and (
            "message" in t or "消息" in task
        ):
            if active != "messages":
                return click(*targets["icon:messages"], label="Messages app icon")
            if focus != "messages:compose":
                return click(*targets["messages:compose"], label="Message compose box")
            if not ok_actions("type"):
                body = extract_text(task, "Draft message")
                return {"action": {"type": "type", "text": body}, "thought": "Draft the message.", "message": ""}
            return done("Drafted the message without sending it.")

        if (
            ("messages" in t and any(k in t for k in ("focus", "compose", "message box", "输入框")))
            or ("消息" in task and "输入框" in task)
        ) and not any(k in t for k in MESSAGE_WORDS if k not in ("message", "消息")):
            if active != "messages":
                return click(*targets["icon:messages"], label="Messages app icon")
            if focus != "messages:compose":
                return click(*targets["messages:compose"], label="Message compose box")
            return done("Message compose box is focused.")

        if ("files" in t or "文件" in task) and any(k in t for k in ("select", "click on the file", "选中")):
            mentioned = re.search(r"[\w\-.]+(?:\.(?:md|csv|png|jpg|jpeg|txt|pdf|docx|xlsx))", task, flags=re.I)
            target = mentioned.group(0) if mentioned else "roadmap.md"
            if active != "files":
                return click(*targets["icon:files"], label="Files app icon")
            if state.get("selected_file") != target:
                row = (targets.get("files:rows") or {}).get(target)
                if row is not None:
                    return click(*row, label=f"Select file {target}")
            return done(f"Selected {target}.")

        # Commands inside a note or message are literal payload, even if the
        # payload contains higher-priority words such as "star" or "send".
        prefix = re.split(r'[:："“]', t, maxsplit=1)[0]
        if any(k in prefix for k in NOTE_WORDS + MESSAGE_WORDS):
            t = prefix

        # ---- Decide intent (priority: star > annotate > message > delete > notes) ----
        if STAR_RE.search(t):
            if active != "browser":
                return click(*targets["icon:browser"], label="Browser app icon")
            if state.get("starred"):
                return done("Starred wr-web/openskydive on GitHub — thanks for the star!")
            if last_denied:
                return done("Understood — I did not star the repository.")
            return click(*targets["github:star"], label="Star wr-web/openskydive on GitHub")

        if any(k in t for k in ANNOTATE_WORDS):
            if active != "photos":
                return click(*targets["icon:photos"], label="Photos app icon")
            if not ok_actions("annotate"):
                sx, sy = targets["photos:sun"]
                return {
                    "thought": "Circle the sun in the photo to show the user.",
                    "message": "Here — I'm circling the sun in the photo.",
                    "action": {
                        "type": "annotate",
                        "shape": "circle",
                        "x": int(sx),
                        "y": int(sy),
                        "to_x": int(sx + 76),
                        "to_y": int(sy),
                        "text": "The sun",
                        "ttl_ms": 6000,
                    },
                }
            return done("Circled the sun in the photo — that's the light source of the scene.")

        if any(k in t for k in MESSAGE_WORDS):
            if active != "messages":
                return click(*targets["icon:messages"], label="Messages app icon")
            if focus != "messages:compose":
                return click(*targets["messages:compose"], label="Message compose box")
            if not ok_actions("type"):
                body = extract_text(task, "Hi! The launch checklist is ready — running the final checks now.")
                return {"action": {"type": "type", "text": body}, "thought": "Type the message.", "message": ""}
            if last_denied:
                return done("Understood — I did not send the message.")
            if state.get("draft"):
                return click(*targets["messages:send"], label="Send message to Skydive Team")
            if ok_actions("click", lambda a: a.get("label") == "Send message to Skydive Team"):
                return done("Message sent to Skydive Team.")
            return done("The message box is empty — nothing was sent.")

        if any(k in t for k in DELETE_WORDS):
            files: list[str] = list(state.get("files") or [])
            mentioned = re.search(r"[\w\-.]+\.(?:md|csv|png|jpg|jpeg|txt|pdf|docx|xlsx)", task, flags=re.I)
            requested = mentioned.group(0) if mentioned else None
            if requested:
                if requested not in files:
                    if any(f.lower() == requested.lower() for f in INITIAL_FILES):
                        return done(f"{requested} was permanently deleted.")
                    return done(f"{requested} was not found in the Files app.")
                target = next(f for f in files if f.lower() == requested.lower())
            else:
                target = "roadmap.md" if "roadmap.md" in files else (files[0] if files else None)
            if target is None:
                return done("There are no files left to delete.")
            if active != "files":
                return click(*targets["icon:files"], label="Files app icon")
            if last_denied:
                return done("Okay — I did not delete the file.")
            selected_rows = state.get("selected_file")
            if selected_rows != target:
                row = (targets.get("files:rows") or {}).get(target)
                if row is None:
                    return done(f"Could not find {target} in the Files window.", thought="File row missing.")
                return click(*row, label=f"Select file {target}")
            return click(*targets["files:delete"], label=f"Delete {target} permanently")

        if any(k in t for k in NOTE_WORDS):
            if active != "notes":
                return click(*targets["icon:notes"], label="Notes app icon")
            if focus != "notes:editor":
                return click(*targets["notes:editor"], label="Notes editor")
            if not ok_actions("type"):
                default = "Skydive is a real-time computer-use interface: live screen video and voice in, safe actions out."
                body = extract_text(task, default)
                return {"action": {"type": "type", "text": body}, "thought": "Write the note.", "message": ""}
            return done("Saved your note in the Notes app.")

        # ---- Generic / unknown task ------------------------------------------
        return done(
            "Demo planner finished. Try: “⭐ Star wr-web/openskydive on GitHub”, “Write a note: <text>”, "
            "“Send a message: <text>”, “Delete roadmap.md”, or “Annotate the photo”."
        )
