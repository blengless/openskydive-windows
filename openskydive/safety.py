"""Always-on safety layer.

Every action is assessed *before* it reaches the input backend:

* ``block``   — catastrophic commands are refused outright.
* ``confirm`` — sensitive actions pause the agent and wait for a human decision.
* ``allow``   — benign actions execute immediately.

The classifier is heuristic and intentionally transparent: it combines the
planner-declared element label, the backend's description of what sits under the
cursor (virtual desktop) and well-known risky verbs in English and Chinese.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .actions import Action

# Categories of risky operations ------------------------------------------------
CATEGORY_PATTERNS: dict[str, re.Pattern[str]] = {
    "destructive": re.compile(
        r"\b(delete|remove|erase|wipe|trash|format|overwrite|uninstall|reset|clear\s+all|destroy|drop\s+table)\b"
        r"|删(除|掉|库)|清空|格式化|卸载|重置",
        re.I,
    ),
    "external": re.compile(
        r"\b(send|submit|post|publish|email|e-mail|share|reply|comment|tweet|invite|apply|stars?)\b"
        r"|\b(?:send|reply|forward|post)\s+(?:a\s+|the\s+)?message\b"
        r"|发送|提交|发布|转发|回复|发消息|分享",
        re.I,
    ),
    "financial": re.compile(
        r"\b(pay|payment|purchase|buy|checkout|order|transfer|wire|subscribe|donate|bid)\b"
        r"|支付|付款|购买|下单|转账|充值|订阅",
        re.I,
    ),
    "system": re.compile(
        r"\b(shutdown|shut\s*down|restart|reboot|sleep|log\s*out|lock\s+screen|install|grant\s+access|permissions?|kill\s+process)\b"
        r"|关机|重启|注销|锁屏|安装|授权",
        re.I,
    ),
}

# Commands that are never allowed to be typed, regardless of policy.
BLOCK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(\s|\*|$)", re.I), "recursive root deletion"),
    (re.compile(r"\b(mkfs|fdisk|diskpart)\b", re.I), "disk formatting command"),
    (re.compile(r"\bformat\s+[a-z]:", re.I), "drive format command"),
    (re.compile(r"\bdel\s+/(f|s|q)\b.*\\", re.I), "recursive Windows delete"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.I), "fork bomb"),
    (re.compile(r"\bshutdown\s+(/s|-h|-P|now)\b", re.I), "system shutdown command"),
    (re.compile(r"\bDROP\s+(DATABASE|TABLE)\b", re.I), "destructive SQL statement"),
]

# Commands that deserve a confirmation even when typed as text.
TYPED_RISKY = re.compile(
    r"\b(rm\s+-rf|rm\s+-fr|del\s+/[fsq]|rd\s+/s|rmdir\s+/s|shutdown|reboot|reg\s+delete|"
    r"git\s+push\s+--force|git\s+reset\s+--hard|chmod\s+777|curl\s+[^|]*\|\s*(ba)?sh)\b"
    r"|关机|重启|强制推送|删除整个",
    re.I,
)

_RM_COMMAND_RE = re.compile(r"\brm\s+([^\n;&|]+)", re.I)


def _rm_commands(text: str) -> list[tuple[bool, bool, list[str]]]:
    """Return (recursive, force, operands) triples for each ``rm`` in *text*."""
    out: list[tuple[bool, bool, list[str]]] = []
    for match in _RM_COMMAND_RE.finditer(text):
        recursive = False
        force = False
        operands: list[str] = []
        for tok in match.group(1).split():
            low = tok.lower()
            if low == "--":
                continue
            if low.startswith("--"):
                name = low[2:]
                if name == "recursive":
                    recursive = True
                elif name == "force":
                    force = True
            elif low.startswith("-") and len(low) > 1:
                letters = low[1:]
                if "r" in letters:
                    recursive = True
                if "f" in letters:
                    force = True
            else:
                operands.append(tok.strip("'\""))
        out.append((recursive, force, operands))
    return out


KEY_RISK = re.compile(r"^(alt\+f4|(?:ctrl|control)\+alt\+(?:delete|del)|win\+l|cmd\+q|super\+l|win\+r)$", re.I)

NEVER_ASK = {"move", "scroll", "wait", "annotate", "done", "ask", "noop"}
POINTER_ACTIONS = {"click", "double_click", "right_click", "drag"}
GUIDE_BLOCKED_INPUTS = {"click", "double_click", "right_click", "drag", "type", "key", "scroll", "open_app"}


def downgrade_for_guide(action: Action, *, screen_size: tuple[int, int] = (1280, 800)) -> Action:
    """Force read-only Guide mode: convert any mutating desktop input into an annotation.

    Even if a model ignores prompt instructions, this native code-level guard
    guarantees zero clicks, drags, keystrokes, or app launches in Guide mode.
    """
    t = action.type
    if t not in GUIDE_BLOCKED_INPUTS:
        return action
    w, h = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
    cx, cy = w // 2, int(h * 0.4)
    if t == "drag" and action.x is not None and action.y is not None and action.to_x is not None and action.to_y is not None:
        return Action(
            type="annotate",
            shape="arrow",
            x=action.x,
            y=action.y,
            to_x=action.to_x,
            to_y=action.to_y,
            text=action.label or action.describe(),
        )
    if action.x is not None and action.y is not None and t in {"click", "double_click", "right_click"}:
        return Action(
            type="annotate",
            shape="circle",
            x=action.x,
            y=action.y,
            text=action.label or action.describe(),
        )
    return Action(
        type="annotate",
        shape="text",
        x=action.x if action.x is not None else cx,
        y=action.y if action.y is not None else cy,
        text=f"Guide: {action.describe()}",
    )

# Apps where automation deserves extra care (mirrors the sensitive-app classes
# found in Skydive's client: password managers, terminals, system settings).
SENSITIVE_APP_PATTERN = re.compile(
    r"1password|bitwarden|dashlane|lastpass|nordpass|proton\s*pass|keychain|passwords"
    r"|terminal|iterm|warp|kitty|wezterm|ghostty|alacritty|powershell|pwsh|cmd\.exe|command prompt|windows terminal|\bwsl\b"
    r"|system settings|system preferences|regedit|\buac\b|credential manager"
    r"|密码|终端|系统设置|注册表",
    re.I,
)


@dataclass
class Verdict:
    decision: str  # "allow" | "confirm" | "block"
    category: str = "benign"
    reason: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"decision": self.decision, "category": self.category, "reason": self.reason}


class SafetyPolicy:
    """Risk classifier implementing the three confirmation policies."""

    def __init__(self, policy: str = "balanced", *, vision_only: bool = False) -> None:
        self.vision_only = vision_only
        self.policy = policy if policy in {"strict", "balanced", "permissive", "guide"} else "balanced"

    def assess(
        self,
        action: Action,
        *,
        point_context: str | None = None,
        screen_size: tuple[int, int] | None = None,
        active_window: str | None = None,
    ) -> Verdict:
        t = action.type
        if self.policy == "guide":
            if t in GUIDE_BLOCKED_INPUTS:
                return Verdict(
                    "block",
                    "guide_readonly",
                    f"Blocked in read-only Guide mode: '{t}' cannot send desktop input.",
                )
            return Verdict("allow")
        if t == "open_app":
            if self.vision_only:
                return Verdict("block", "vision_only", "Use visible controls and keyboard input to open a target.")
            if self.policy == "strict":
                return Verdict("confirm", "strict", "Confirm opening this app, folder or link.")
        if t in NEVER_ASK:
            return Verdict("allow")

        # 1) Hard blocks on catastrophic commands typed as text. These take
        # precedence over every confirmation rule (including sensitive apps).
        if t == "type" and action.text:
            for pattern, why in BLOCK_PATTERNS:
                if pattern.search(action.text):
                    return Verdict(
                        "block",
                        "catastrophic",
                        f"Blocked: typing a {why} can irreversibly damage the system.",
                    )
            for recursive, _force, operands in _rm_commands(action.text):
                if recursive and any(op in {"/", "/*"} for op in operands):
                    return Verdict(
                        "block",
                        "catastrophic",
                        "Blocked: typing a recursive root deletion can irreversibly damage the system.",
                    )

        if (
            active_window
            and t in {"click", "double_click", "right_click", "drag", "type", "key"}
            and SENSITIVE_APP_PATTERN.search(active_window)
            and self.policy != "permissive"
        ):
            return Verdict(
                "confirm",
                "sensitive_app",
                f"The active window looks like a sensitive app ({active_window[:60]}); confirm before acting.",
            )

        if t == "type" and action.text:
            risky = TYPED_RISKY.search(action.text)
            if risky:
                return Verdict(
                    "confirm",
                    "destructive",
                    f"Typing a risky command ({risky.group(0).strip().lower()}) needs confirmation.",
                )
            if any(recursive and force for recursive, force, _ops in _rm_commands(action.text)):
                return Verdict(
                    "confirm",
                    "destructive",
                    "Typing a recursive forced deletion command needs confirmation.",
                )

        # 2) Pointer actions: what is under the cursor / what does the planner say?
        if t in POINTER_ACTIONS:
            haystack = " ".join(x for x in [point_context or "", action.label or ""] if x)
            category = self._classify_text(None, haystack)
            if category:
                cat, matched = category
                if self.policy == "permissive" and cat in {"external", "system"}:
                    return Verdict("allow")
                return Verdict(
                    "confirm",
                    cat,
                    f"This {t.replace('_', ' ')} looks {cat} ({matched}); confirm before continuing.",
                )
            if self.policy == "strict":
                return Verdict(
                    "confirm",
                    "strict",
                    "Strict policy: every pointer action needs confirmation.",
                )
            return Verdict("allow")

        # 3) Typing (non-command) and key combos.
        if t == "type":
            if self.policy == "strict":
                return Verdict("confirm", "strict", "Strict policy: every typed action needs confirmation.")
            return Verdict("allow")

        if t == "key":
            combo = (action.keys or "").replace(" ", "").lower()
            if KEY_RISK.match(combo):
                if self.policy == "permissive":
                    return Verdict("allow")
                return Verdict("confirm", "system", f"Key combo {action.keys} can close or lock apps; confirm.")
            if self.policy == "strict":
                return Verdict("confirm", "strict", "Strict policy: every key press needs confirmation.")
            return Verdict("allow")

        return Verdict("allow")

    def _classify_text(self, hint: str | None, text: str) -> tuple[str, str] | None:
        if not text:
            return None
        for cat, pattern in CATEGORY_PATTERNS.items():
            m = pattern.search(text)
            if m:
                return cat, m.group(0).strip().lower()
        return None

    @staticmethod
    def summary(policy: str) -> str:
        return {
            "strict": "Ask before opening an app, clicking, dragging, pressing keys or typing.",
            "balanced": "Ask before sending, deleting, paying and system-changing actions; block catastrophic commands.",
            "permissive": "Ask only before destructive and financial actions; block catastrophic commands.",
        }.get(policy, "")
