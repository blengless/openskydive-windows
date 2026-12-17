"""L0 zero-screenshot deterministic local command bypass.

Inspired by Opensky's local command fast-path: high-frequency, unambiguous
desktop commands (scrolling, tab navigation, common shortcuts, launching
well-known apps/folders, quick screen labels) resolve in <1 ms with **zero
screenshot capture and zero model calls**.

Safety guarantee
----------------
Every action produced here is still routed through :class:`AgentEngine`'s
normal ``_handle_plan`` pipeline (including ``TwoTierSafety``, Guide-mode
downgrade, human approval modals, and SQLite audit logging). This layer only
skips unnecessary screen capture + VLM inference for deterministic requests.
"""

from __future__ import annotations

import re
import sys
import time
from typing import Any

from .actions import Action, ParsedPlan

_FOLLOWUP_WINDOW_S = 15.0

# Well-known apps/folders safe to launch directly by normalized name.
_APP_ALIASES: dict[str, str] = {
    # English
    "calculator": "calculator",
    "calc": "calculator",
    "notepad": "notepad",
    "browser": "browser",
    "chrome": "chrome",
    "edge": "edge",
    "firefox": "firefox",
    "wechat": "wechat",
    "sublime": "sublime text",
    "sublime text": "sublime text",
    "terminal": "terminal",
    "cmd": "cmd",
    "word": "word",
    "excel": "excel",
    "files": "files",
    "explorer": "files",
    "finder": "files",
    "settings": "settings",
    "calendar": "calendar",
    "mail": "mail",
    "music": "music",
    "spotify": "spotify",
    "slack": "slack",
    "vscode": "vscode",
    "code": "vscode",
    "downloads": "downloads",
    "documents": "documents",
    "desktop": "desktop",
    "pictures": "pictures",
    "videos": "videos",
    # Chinese
    "计算器": "calculator",
    "记事本": "notepad",
    "浏览器": "browser",
    "文件管理器": "files",
    "资源管理器": "files",
    "下载": "downloads",
    "下载文件夹": "downloads",
    "文档": "documents",
    "桌面": "desktop",
    "图片": "pictures",
    "视频": "videos",
    "设置": "settings",
    "系统设置": "settings",
    "日历": "calendar",
    "邮件": "mail",
    "微信": "wechat",
    "火狐": "firefox",
    "火狐浏览器": "firefox",
    "终端": "terminal",
    "命令行": "cmd",
    "画图": "paint",
}

_PRIMARY = "cmd" if sys.platform == "darwin" else "ctrl"

# Direct deterministic key chords (normalized English / Chinese phrases).
_SHORTCUT_MAP: dict[str, tuple[str, str]] = {
    # English
    "copy": (f"{_PRIMARY}+c", "Copy selection"),
    "copy that": (f"{_PRIMARY}+c", "Copy selection"),
    "paste": (f"{_PRIMARY}+v", "Paste clipboard"),
    "cut": (f"{_PRIMARY}+x", "Cut selection"),
    "undo": (f"{_PRIMARY}+z", "Undo"),
    "redo": (f"{_PRIMARY}+y" if sys.platform != "darwin" else "cmd+shift+z", "Redo"),
    "select all": (f"{_PRIMARY}+a", "Select all"),
    "save": (f"{_PRIMARY}+s", "Save"),
    "find": (f"{_PRIMARY}+f", "Open find"),
    "new tab": (f"{_PRIMARY}+t", "Open new tab"),
    "close tab": (f"{_PRIMARY}+w", "Close current tab"),
    "reopen tab": (f"{_PRIMARY}+shift+t", "Reopen closed tab"),
    "next tab": ("ctrl+tab", "Switch to next tab"),
    "previous tab": ("ctrl+shift+tab", "Switch to previous tab"),
    "refresh": (f"{_PRIMARY}+r", "Refresh"),
    "reload": (f"{_PRIMARY}+r", "Reload"),
    "zoom in": (f"{_PRIMARY}+equal", "Zoom in"),
    "zoom out": (f"{_PRIMARY}+minus", "Zoom out"),
    "reset zoom": (f"{_PRIMARY}+0", "Reset zoom"),
    "go back": ("cmd+[" if sys.platform == "darwin" else "alt+left", "Go back"),
    "go forward": ("cmd+]" if sys.platform == "darwin" else "alt+right", "Go forward"),
    "switch window": ("cmd+tab" if sys.platform == "darwin" else "alt+tab", "Switch window"),
    "press space": ("space", "Press Space"),
    "press enter": ("enter", "Press Enter"),
    "press escape": ("escape", "Press Escape"),
    "press tab": ("tab", "Press Tab"),
    "page down": ("pagedown", "Page down"),
    "page up": ("pageup", "Page up"),
    "bold": (f"{_PRIMARY}+b", "Toggle bold"),
    "bold the selection": (f"{_PRIMARY}+b", "Toggle bold"),
    "italic": (f"{_PRIMARY}+i", "Toggle italic"),
    "maximize window": ("win+up", "Maximize window"),
    "maximize": ("win+up", "Maximize window"),
    "minimize window": ("win+down", "Minimize window"),
    "restore window": ("win+down", "Restore/minimize window"),
    "snap window left": ("win+left", "Snap window left"),
    "snap window right": ("win+right", "Snap window right"),
    "snap left": ("win+left", "Snap window left"),
    "snap right": ("win+right", "Snap window right"),
    "show desktop": ("win+d", "Show desktop"),
    # Chinese
    "复制": (f"{_PRIMARY}+c", "复制"),
    "粘贴": (f"{_PRIMARY}+v", "粘贴"),
    "剪切": (f"{_PRIMARY}+x", "剪切"),
    "撤销": (f"{_PRIMARY}+z", "撤销"),
    "重做": (f"{_PRIMARY}+y" if sys.platform != "darwin" else "cmd+shift+z", "重做"),
    "全选": (f"{_PRIMARY}+a", "全选"),
    "保存": (f"{_PRIMARY}+s", "保存"),
    "查找": (f"{_PRIMARY}+f", "查找"),
    "新建标签页": (f"{_PRIMARY}+t", "新建标签页"),
    "新标签页": (f"{_PRIMARY}+t", "新建标签页"),
    "关闭标签页": (f"{_PRIMARY}+w", "关闭标签页"),
    "关闭窗口": ("cmd+q" if sys.platform == "darwin" else "alt+f4", "关闭当前窗口"),
    "关闭当前窗口": ("cmd+q" if sys.platform == "darwin" else "alt+f4", "关闭当前窗口"),
    "下一个标签页": ("ctrl+tab", "下一个标签页"),
    "上一个标签页": ("ctrl+shift+tab", "上一个标签页"),
    "刷新": (f"{_PRIMARY}+r", "刷新"),
    "放大": (f"{_PRIMARY}+equal", "放大"),
    "缩小": (f"{_PRIMARY}+minus", "缩小"),
    "重置缩放": (f"{_PRIMARY}+0", "重置缩放"),
    "后退": ("cmd+[" if sys.platform == "darwin" else "alt+left", "后退"),
    "前进": ("cmd+]" if sys.platform == "darwin" else "alt+right", "前进"),
    "切换窗口": ("cmd+tab" if sys.platform == "darwin" else "alt+tab", "切换窗口"),
    "按空格": ("space", "按空格"),
    "按回车": ("enter", "按回车"),
    "下一页": ("pagedown", "下一页"),
    "上一页": ("pageup", "上一页"),
    "最大化窗口": ("win+up", "最大化窗口"),
    "最大化": ("win+up", "最大化窗口"),
    "最小化窗口": ("win+down", "最小化窗口"),
    "最小化": ("win+down", "最小化窗口"),
    "窗口靠左": ("win+left", "窗口靠左"),
    "窗口靠右": ("win+right", "窗口靠右"),
    "显示桌面": ("win+d", "显示桌面"),
}

_PREFIX_STRIP_RE = re.compile(
    r"^(?:(?:hey\s+)?(?:openskydive|opensky|canopy)[,，\s]+|(?:please|can you|could you|ok|okay|alright|好[的]?|行|嗯|啊|呃|哦|唉|那个|那|现在|帮我|请帮我|麻烦|请|给我|去)[,，\s]*)+",
    re.I,
)
_SUFFIX_STRIP_RE = re.compile(r"(?:[,，\s]*(?:please|一下|吧|呀))?\s*[.!?。！？]*$", re.I)

_SCROLL_EN_RE = re.compile(
    r"^scroll\s+(down|up)(?:\s+(?:a\s+bit|a\s+little|slightly|more|a\s+lot|\d{1,4}))?$",
    re.I,
)
_SCROLL_ZH_RE = re.compile(
    r"^(?:向|往)?(下|上)滚(?:动)?(?:\s*(?:一点|一点点|多一点|\d{1,4}))?$"
)
_FOLLOWUP_RE = re.compile(
    r"^(?:a\s+little\s+more|a\s+bit\s+more|scroll\s+a\s+little\s+more|more|再滚一点|再多滚一点|再来一点|继续滚)$",
    re.I,
)
_OPEN_EN_RE = re.compile(r"^(?:open|launch)\s+(?:my\s+|the\s+)?([a-z0-9_.-]+)(?:\s+(?:app|folder))?$", re.I)
_OPEN_ZH_RE = re.compile(
    r"^(?:打开|启动|点开|切换到|切到)\s*(?:(?:任务栏|桌面)(?:里|上|中)?(?:的)?)?\s*([\u4e00-\u9fffA-Za-z0-9_.\s-]{1,40})$"
)
_SITE_ALIASES: dict[str, str] = {
    "2048": "https://play2048.co",
}
_OPEN_SITE_PREFIX_RE = re.compile(
    r"^(?:打开|访问|进入|去|玩|open|launch|visit|go\s+to|play)\s*(?:一下\s*)?(.+)$",
    re.I,
)
_SITE_SUFFIX_RE = re.compile(
    r"(?:\s*(?:的)?\s*(?:网站|网页|游戏|website|web\s*site|site|game))+$",
    re.I,
)


def _website_target(phrase: str) -> str | None:
    """Return a URL for explicit website/URL open commands, else None."""
    m = _OPEN_SITE_PREFIX_RE.match(phrase)
    if not m:
        return None
    raw = _SITE_SUFFIX_RE.sub("", m.group(1)).strip(" .!?。！？").strip()
    if not raw:
        return None
    low = raw.lower()
    if low in _SITE_ALIASES:
        return _SITE_ALIASES[low]
    if low.startswith(("http://", "https://")):
        return raw
    if re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+(?::\d+)?(?:/\S*)?", low):
        return "https://" + raw
    return None
_PRESS_KEY_RE = re.compile(
    r"^press\s+((?:(?:primary|cmd|ctrl|control|alt|option|shift|win|meta)\s*\+\s*){0,4}"
    r"(?:[a-z0-9,./=-]|space|enter|return|tab|esc|escape|backspace|delete|home|end|left|right|up|down|pageup|pagedown|f[1-9]|f1[0-2]))$",
    re.I,
)
_LITERAL_LABEL_RE = re.compile(r"^(?:label|标注)\s+(.{1,120})$", re.I)
_LITERAL_TYPE_RE = re.compile(r"^type\s+(.{1,500})$", re.I)
# Directional arrow key sequences for games / navigation ("上", "往左", "按方向键上下上下", "up down left right").
_ARROW_ZH_DIRECT_RE = re.compile(
    r"^(?:(?:按|敲|点)?(?:一下)?(?:方向键)?|(?:向|往))([上下左右]{1,12})(?:键)?$"
)
_ARROW_ZH_EMBEDDED_RE = re.compile(
    r"(?:(?:方向键|按|敲|滑|移|往|向)\s*([上下左右]{1,12})"
    r"|(?:[，,、\s]|来个|继续|一直)([上下左右]{2,12}))(?:键)?$"
)
_ARROW_EN_SEQ_RE = re.compile(
    r"^(?:(?:press|go|move|swipe)\s+)?((?:(?:up|down|left|right)(?:\s+|$)){1,12})$",
    re.I,
)
_ARROW_ZH_MAP = {"上": "up", "下": "down", "左": "left", "右": "right"}
_OPEN_AND_TYPE_EN_RE = re.compile(
    r"^(?:open|launch)\s+(?:my\s+|the\s+)?([a-z0-9_.\s-]{1,40}?)\s+(?:and|then)\s+(?:type|write|enter)\s+(.{1,500})$",
    re.I,
)
_OPEN_AND_TYPE_ZH_RE = re.compile(
    r"^(?:打开|启动|点开)\s*([\u4e00-\u9fffA-Za-z0-9_.\s-]{1,40}?)\s*(?:[,，]\s*|\s*并\s*|\s*然后\s*)(?:输入|写下|键入)\s*(.{1,500})$"
)


def _normalize_phrase(raw: str) -> str:
    text = " ".join((raw or "").strip().split())
    text = _PREFIX_STRIP_RE.sub("", text).strip()
    text = _SUFFIX_STRIP_RE.sub("", text).strip()
    return text


def _normalize_chord(chord: str) -> str:
    parts = [p.strip().lower() for p in chord.split("+") if p.strip()]
    out = [_PRIMARY if p == "primary" else p for p in parts]
    return "+".join(out)


class LocalCommandRouter:
    """Deterministic L0 matcher for zero-screenshot desktop commands."""

    def __init__(self, *, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._last_scroll_dir: int | None = None
        self._last_scroll_at: float = 0.0

    def reset(self) -> None:
        self._last_scroll_dir = None
        self._last_scroll_at = 0.0

    def record_completed(self, action: Action) -> None:
        if action.type == "scroll" and action.amount:
            self._last_scroll_dir = 1 if action.amount > 0 else -1
            self._last_scroll_at = float(self._clock())

    def match(
        self,
        raw_text: str,
        *,
        screen_size: tuple[int, int] = (1280, 800),
        runtime_mode: str = "real",
        allow_macros: bool = True,
    ) -> list[ParsedPlan] | None:
        """Return a deterministic plan list (action + done) or ``None`` if a VLM is needed."""
        stripped = (raw_text or "").strip()
        if not stripped:
            return None

        low_full = stripped.lower()
        # Real-desktop deterministic compound macro: "open <app> and type/write <text>"
        # / "打开<应用>然后输入<文本>". Still goes through full safety/audit via engine.
        if runtime_mode == "real" and allow_macros:
            macro_text = _normalize_phrase(stripped)
            m_en = _OPEN_AND_TYPE_EN_RE.match(macro_text)
            m_zh = _OPEN_AND_TYPE_ZH_RE.match(macro_text) if m_en is None else None
            if m_en is not None or m_zh is not None:
                raw_app = (m_en.group(1) if m_en is not None else m_zh.group(1)).strip()  # type: ignore[union-attr]
                text = (m_en.group(2) if m_en is not None else m_zh.group(2)).strip()  # type: ignore[union-attr]
                app_key = _APP_ALIASES.get(raw_app.lower()) or _APP_ALIASES.get(raw_app)
                if app_key and text:
                    return [
                        ParsedPlan(
                            thought=f"L0 local open+type macro: {raw_app}",
                            message="",
                            action=Action(type="open_app", text=app_key),
                        ),
                        ParsedPlan(action=Action(type="type", text=text)),
                        ParsedPlan(action=Action(type="done", text=f"Opened {app_key} and typed the text.")),
                    ]
        # Multi-clause compound tasks always need a planner.
        if any(sep in low_full for sep in (" and then ", " then ", " after that ", "然后", "接着", "并且", ";", "\n")):
            return None

        w, h = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
        cx, cy = w // 2, h // 2

        # 1) Explicit literal label / type commands (preserve exact casing).
        m_label = _LITERAL_LABEL_RE.match(stripped)
        if m_label:
            label_text = m_label.group(1).strip()
            return [
                ParsedPlan(
                    thought="L0 local command: draw label",
                    message=f"Label: {label_text}",
                    action=Action(type="annotate", shape="text", x=cx, y=int(h * 0.4), text=label_text),
                ),
                ParsedPlan(action=Action(type="done", text=f"Displayed label: {label_text}")),
            ]

        m_type = _LITERAL_TYPE_RE.match(stripped)
        if m_type:
            literal = m_type.group(1)
            return [
                ParsedPlan(
                    thought="L0 local command: literal type",
                    message="",
                    action=Action(type="type", text=literal),
                ),
                ParsedPlan(action=Action(type="done", text="Typed requested text.")),
            ]

        phrase = _normalize_phrase(stripped)
        low = phrase.lower()
        if not low:
            return None

        # 2) Short follow-up after a recent local scroll ("a little more" / "再多滚一点").
        if (
            self._last_scroll_dir is not None
            and (float(self._clock()) - self._last_scroll_at) <= _FOLLOWUP_WINDOW_S
            and _FOLLOWUP_RE.match(low)
        ):
            amount = self._last_scroll_dir * 3
            return [
                ParsedPlan(
                    thought="L0 local follow-up scroll",
                    message="",
                    action=Action(type="scroll", x=cx, y=cy, amount=amount),
                ),
                ParsedPlan(action=Action(type="done", text="Scrolled a little more.")),
            ]

        # 3) Scroll commands (English & Chinese).
        m_en = _SCROLL_EN_RE.match(low)
        if m_en:
            direction = 1 if m_en.group(1).lower() == "down" else -1
            tail = low[len("scroll ") + len(m_en.group(1)) :].strip()
            magnitude = 5
            if tail in {"a bit", "a little", "slightly"}:
                magnitude = 3
            elif tail in {"a lot", "more"}:
                magnitude = 8
            elif tail.isdigit():
                raw_n = int(tail)
                magnitude = max(1, min(20, raw_n if raw_n <= 20 else round(raw_n / 100)))
            amount = direction * magnitude
            return [
                ParsedPlan(
                    thought=f"L0 local scroll {m_en.group(1).lower()}",
                    message="",
                    action=Action(type="scroll", x=cx, y=cy, amount=amount),
                ),
                ParsedPlan(action=Action(type="done", text=f"Scrolled {m_en.group(1).lower()}.")),
            ]

        m_zh = _SCROLL_ZH_RE.match(phrase)
        if m_zh:
            direction = 1 if m_zh.group(1) == "下" else -1
            magnitude = 5
            if "一点" in phrase:
                magnitude = 3
            elif "多" in phrase:
                magnitude = 8
            else:
                digits = re.search(r"\d{1,4}", phrase)
                if digits:
                    raw_n = int(digits.group(0))
                    magnitude = max(1, min(20, raw_n if raw_n <= 20 else round(raw_n / 100)))
            amount = direction * magnitude
            label = "向下滚动" if direction > 0 else "向上滚动"
            return [
                ParsedPlan(
                    thought=f"L0 local scroll ({label})",
                    message="",
                    action=Action(type="scroll", x=cx, y=cy, amount=amount),
                ),
                ParsedPlan(action=Action(type="done", text=f"已{label}。")),
            ]

        # 4) Explicit key chord ("press ctrl+l" / "press primary+t").
        m_key = _PRESS_KEY_RE.match(low)
        if m_key:
            chord = _normalize_chord(m_key.group(1))
            return [
                ParsedPlan(
                    thought=f"L0 local key chord {chord}",
                    message="",
                    action=Action(type="key", keys=chord),
                ),
                ParsedPlan(action=Action(type="done", text=f"Pressed {chord}.")),
            ]

        # 4b) Directional arrow key sequences ("上", "往左", "按方向键上下上下", "up down left right").
        arrow_keys: list[str] = []
        m_arr_zh = _ARROW_ZH_DIRECT_RE.match(phrase)
        if m_arr_zh:
            arrow_keys = [_ARROW_ZH_MAP[ch] for ch in m_arr_zh.group(1)]
        else:
            m_arr_emb = _ARROW_ZH_EMBEDDED_RE.search(phrase)
            if m_arr_emb:
                explicit_seq = m_arr_emb.group(1)
                clause_seq = m_arr_emb.group(2)
                # Avoid false-matching "左右" ("approximately") after plain punctuation/space.
                matched_seq = explicit_seq or (clause_seq if clause_seq and clause_seq != "左右" else "")
                if matched_seq:
                    arrow_keys = [_ARROW_ZH_MAP[ch] for ch in matched_seq]
            else:
                m_arr_en = _ARROW_EN_SEQ_RE.match(low)
                if m_arr_en:
                    arrow_keys = [tok.lower() for tok in m_arr_en.group(1).split() if tok]
        if arrow_keys:
            plans: list[ParsedPlan] = [
                ParsedPlan(
                    thought=f"L0 local arrow key: {k}",
                    message="",
                    action=Action(type="key", keys=k),
                )
                for k in arrow_keys
            ]
            plans.append(ParsedPlan(action=Action(type="done", text=f"Pressed {' -> '.join(arrow_keys)}.")))
            return plans

        # 5) Named shortcut phrases.
        shortcut = _SHORTCUT_MAP.get(low) or _SHORTCUT_MAP.get(phrase)
        if shortcut is not None:
            keys, desc = shortcut
            return [
                ParsedPlan(
                    thought=f"L0 local shortcut: {desc}",
                    message="",
                    action=Action(type="key", keys=keys),
                ),
                ParsedPlan(action=Action(type="done", text=f"{desc}.")),
            ]

        # 6) Direct app / folder launch (real desktop only — virtual demo uses its own mock apps).
        if runtime_mode == "real":
            site_url = _website_target(phrase)
            if site_url:
                return [
                    ParsedPlan(
                        thought=f"L0 local website launch: {site_url}",
                        message="",
                        action=Action(type="open_app", text=site_url),
                    ),
                    ParsedPlan(action=Action(type="done", text=f"Opened {site_url}.")),
                ]
            target_key = None
            m_open_en = _OPEN_EN_RE.match(low)
            if m_open_en:
                target_key = _APP_ALIASES.get(m_open_en.group(1).lower())
            else:
                m_open_zh = _OPEN_ZH_RE.match(phrase)
                if m_open_zh:
                    target_key = _APP_ALIASES.get(m_open_zh.group(1)) or _APP_ALIASES.get(m_open_zh.group(1).lower())
            if target_key:
                return [
                    ParsedPlan(
                        thought=f"L0 local app launch: {target_key}",
                        message="",
                        action=Action(type="open_app", text=target_key),
                    ),
                    ParsedPlan(action=Action(type="done", text=f"Opened {target_key}.")),
                ]

        return None
