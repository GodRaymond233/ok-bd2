"""Interpret the game's background battle indicator and estimate time for display."""

import re
import unicodedata
from dataclasses import dataclass
from math import ceil, isfinite
from time import time
from typing import Literal

from src.ui.text import tr
from src.utils.ocr_utils import normalize_ocr_text

BACKGROUND_STAGE = "后台自动战斗"
BACKGROUND_INDICATOR_ROI = (0.21, 0.135, 0.275, 0.197)
BACKGROUND_INDICATOR_FALLBACK_POINT = (0.242, 0.166)
# Observed at 1×. An elapsed estimate never authorizes opening a report.
SECONDS_PER_BATTLE = 20.5


def background_progress(record: dict, now: float | None = None) -> tuple[str, int | None]:
    """Return the last observed count and an optional estimate in seconds."""
    evidence = record.get("evidence", {})
    if record.get("state") != "pending" or evidence.get("phase") != "running":
        return "", None
    count, done = evidence.get("count"), evidence.get("done_count")
    if type(count) is not int or count <= 0:
        return "", None
    if type(done) is int and 0 <= done < count and evidence.get("observed_total") == count:
        progress, anchor = f"{done}/{count}", record.get("time")
    else:
        progress, done, anchor = "", 0, evidence.get("started")
    now = time() if now is None else now
    if (evidence.get("multiplier") != 1 or not isinstance(anchor, (int, float))
            or not isfinite(anchor) or not 0 < anchor <= now):
        return progress, None
    return progress, max(0, ceil((count - done) * SECONDS_PER_BATTLE - (now - anchor)))


def background_summary(record: dict, now: float | None = None) -> tuple[str, int | None]:
    """Return the localized status and seconds left on a live countdown."""
    if record.get("state") != "pending":
        return "", None
    progress, seconds = background_progress(record, now)
    if seconds == 0 or record.get("evidence", {}).get("phase") != "running":
        return tr("战报待核验"), None
    label = tr("上次 {progress}").format(progress=progress) if progress else tr("场次未读清")
    if seconds:
        eta = f"{seconds // 60}:{seconds % 60:02d}"
        label = tr("{label} · 约{eta}").format(label=label, eta=eta)
    return label, seconds


@dataclass(frozen=True)
class BackgroundIndicator:
    status: Literal["running", "completed", "unclear"]
    done: int | None
    total: int | None
    text: str


def parse_background_indicator(text: str) -> BackgroundIndicator | None:
    normalized = unicodedata.normalize("NFKC", text).translate(
        str.maketrans("自動戰鬥重複結束", "自动战斗重复结束")
    )
    compact = "".join(normalized.split())
    if not any(word in compact for word in ("自动战斗", "重复战斗", "反复战斗")):
        return None
    cleaned = re.sub(r"[^0-9/\s]", " ", normalized)
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    counts = set()
    for token in cleaned.split():
        match = re.fullmatch(r"(\d{1,4})/(\d{1,4})", token)
        if not match or any(len(n) > 1 and n.startswith("0") for n in match.groups()):
            continue
        n, limit = map(int, match.groups())
        if 0 <= n <= limit and limit > 0:
            counts.add((n, limit))
    done = total = None
    if len(counts) == 1:
        done, total = counts.pop()
    completed = any(word in compact for word in ("完成", "结束")) or (
        "战斗中" not in compact and total is not None and done == total
    )
    return BackgroundIndicator("completed" if completed else "running", done, total, text)


def can_claim_background(indicator, expected_total=None) -> bool:
    if indicator is None or indicator.status != "completed":
        return False
    text = normalize_ocr_text(unicodedata.normalize("NFKC", indicator.text).translate(
        str.maketrans("結束戰鬥", "结束战斗")))
    if "战斗中" in text or (expected_total and indicator.total not in (None, expected_total)):
        return False
    return (
        any(word in text for word in ("完成", "结束"))
        or (type(expected_total) is int and expected_total > 0
            and indicator.total == expected_total and indicator.done == expected_total)
    )


def is_mirror_wars_repeat_result(normalized_text: str) -> bool:
    return "黄金竞技" not in normalized_text and any(
        word in normalized_text for word in ("胜利分", "斗魂")
    )


def stop_auto_battle_cancel_point(boxes, frame_width, frame_height):
    labels = [(normalize_ocr_text(str(box.name)), box) for box in boxes]
    text = "".join(label for label, _ in labels)
    if not any(word in text for word in ("是否要停止", "自动战斗进度", "停止自动战斗")):
        return "absent", None
    if not (("停止自动战斗" in text or ("是否要停止" in text and "自动战斗" in text))
            and "自动战斗进度" in text):
        return "pending", None
    cancel = [box for label, box in labels if label == "取消"]
    confirm = [box for label, box in labels if label == "确认"]
    if len(cancel) != 1 or len(confirm) != 1 or frame_width <= 0 or frame_height <= 0:
        return "pending", None
    points = [((b.x + b.width / 2) / frame_width,
               (b.y + b.height / 2) / frame_height) for b in (cancel[0], confirm[0])]
    (cx, cy), (qx, qy) = points
    if (all(.30 <= x <= .70 and .45 <= y <= .75 for x, y in points)
            and .05 < qx - cx < .15 and abs(cy - qy) < .02
            and 0 < cancel[0].width / frame_width < .12):
        return "ready", (cx, cy)
    return "pending", None


@dataclass(frozen=True)
class RecentCartridgeState:
    template_passed: bool = False
    ocr_hit: bool = False
    bg_running: bool = False
    bg_completed: bool = False

    @property
    def recent_pvp(self):
        return self.template_passed or self.ocr_hit


def recent_cartridge_state(boxes, frame_width, frame_height, template_passed=False):
    """Read routing hints from a frame whose home identity is already confirmed."""
    recent = False
    if frame_width <= 0 or frame_height <= 0:
        return RecentCartridgeState()
    region_labels = {"box": [], "indicator": []}
    for box in boxes:
        x = (box.x + box.width / 2) / frame_width
        y = (box.y + box.height / 2) / frame_height
        text = normalize_ocr_text(str(box.name))
        if .72 <= x <= .85 and .84 <= y <= .98:
            recent |= any(word in text for word in ("mirror", "wars", "镜中之战", "黄金竞技"))
        in_box = .84 <= x <= .96 and .84 <= y <= .98
        left, top, right, bottom = BACKGROUND_INDICATOR_ROI
        in_indicator = left <= x <= right and top <= y <= bottom
        if in_box:
            region_labels["box"].append(str(box.name))
        if in_indicator:
            region_labels["indicator"].append(str(box.name))
    indicators = [parse_background_indicator(" ".join(labels))
                  for labels in region_labels.values()]
    running = any(indicator and indicator.status == "running" for indicator in indicators)
    completed = any(can_claim_background(indicator) for indicator in indicators)
    return RecentCartridgeState(template_passed, recent, running, completed)


def home_background_pvp_state(boxes, frame_width, frame_height):
    state = recent_cartridge_state(boxes, frame_width, frame_height)
    return state.recent_pvp, state.bg_running


def format_background_progress(indicator, expected_total=None) -> str:
    if indicator.status == "completed":
        total = indicator.total or expected_total
        return f"已完成 {total}/{total}" if total else "已完成"
    if indicator.total is not None:
        return f"{indicator.done}/{indicator.total}"
    return tr("进行中（次数未读清）")
