"""Dedicated task-info field for positive-evidence user-actionable failure causes.

Only call ``report_user_action`` when the failure reason is positively identified
(for example an explicit in-game prompt or verified window-size refusal), never
for generic OCR or template misses. Storing the hint under its own key prevents
later generic ``Warning`` messages from overwriting the real reason.
"""

from __future__ import annotations

from collections.abc import Mapping

USER_ACTION_KEY = "需要你处理"


def format_user_action(reason: str, action: str = "") -> str:
    reason_text = str(reason or "").strip().rstrip("。；;")
    action_text = str(action or "").strip()
    if not reason_text:
        return action_text
    if action_text and action_text not in reason_text:
        return f"{reason_text}；{action_text}"
    return reason_text


def report_user_action(task, reason: str, action: str = "") -> str:
    text = format_user_action(reason, action)
    if not text:
        return ""
    info_set = getattr(task, "info_set", None)
    if callable(info_set):
        try:
            info_set(USER_ACTION_KEY, text)
        except (AttributeError, TypeError):
            pass
    return text


def clear_user_action(task) -> None:
    info_set = getattr(task, "info_set", None)
    if callable(info_set):
        try:
            info_set(USER_ACTION_KEY, "-")
        except (AttributeError, TypeError):
            pass


def read_user_action(info: Mapping | None) -> str:
    if not isinstance(info, Mapping):
        return ""
    value = info.get(USER_ACTION_KEY)
    if value in (None, "", "-"):
        return ""
    return str(value).strip()
