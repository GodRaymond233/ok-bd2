"""Interpret the game's background battle indicator without estimating duration."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

BACKGROUND_INDICATOR_ROI = (0.21, 0.135, 0.275, 0.197)
BACKGROUND_INDICATOR_FALLBACK_POINT = (0.242, 0.166)


@dataclass(frozen=True)
class BackgroundIndicator:
    status: Literal["running", "completed"]
    done: int | None
    total: int | None
    text: str


def parse_background_indicator(text: str) -> BackgroundIndicator | None:
    compact = "".join(unicodedata.normalize("NFKC", text).split()).translate(
        str.maketrans("自動戰鬥重複結束", "自动战斗重复结束")
    )
    if not any(word in compact for word in ("自动战斗", "重复战斗", "反复战斗")):
        return None
    counts = re.findall(r"(?<!\d)(\d{1,3})[/／](\d{1,3})(?!\d)", compact)
    done = total = None
    if len(counts) == 1:
        n, limit = map(int, counts[0])
        if 0 <= n <= limit and limit > 0:
            done, total = n, limit
    completed = any(word in compact for word in ("完成", "结束")) or (
        total is not None and done == total
    )
    return BackgroundIndicator("completed" if completed else "running", done, total, text)


def format_background_progress(indicator, expected_total=None) -> str:
    if indicator.status == "completed":
        total = indicator.total or expected_total
        return f"已完成 {total}/{total}" if total else "已完成"
    if indicator.total is not None:
        return f"{indicator.done}/{indicator.total}"
    return "进行中（次数未读清）"
