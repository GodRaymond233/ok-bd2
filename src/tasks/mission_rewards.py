"""Read the mission screen from one frame; unknown views never prove exhaustion."""
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.utils.calibration import FHD_1080
from src.utils.ocr_utils import (
    normalize_ocr_text,
    normalize_ui_label,
    ocr_box_relative_center,
    ui_label_center_x,
)

SECTIONS = ("每日任务", "每周任务")
DISABLED_BUTTON_ROI = (1580, 982, 1790, 1028)
HOME_MISSION_ENTRY_ROI = (.28, .85, .42, .98)
MISSION_TITLE_ROI = (.12, .01, .26, .10)
MISSION_INTERVAL_ROI = (.28, .01, .43, .1)
MISSION_BULK_BUTTON_ROI = (.81, .89, .94, .96)
MISSION_TAB_ROI = (.10, .11, .25, .25)
MISSION_TITLE_MIN_P95 = 180
HOME_PASS_ENTRY_ROI = (.78, .24, .91, .31)
PASS_TITLE_ROI = (.13, .015, .205, .08)
DISABLED_BUTTON_FILE = (
    Path(__file__).resolve().parents[2]
    / "recognition-assets/template-assets/mission_rewards/all_obtain_disabled.png"
)

# OCR 会把左栏页签前面的进度徽标或相邻笔画一起读进文本："2 每周任务"、
# "0每日任务"，实测还出现过 "日每周任务"；偶尔也会繁简混排。
# 只剥数字前缀不够，但噪声必须很短，避免把 "每日任务完成数1/1" 当成页签。
_SECTION_CHAR_FIXES = str.maketrans({"務": "务", "週": "周", "毎": "每", "曰": "日"})
_SECTION_NOISE_LIMIT = 2


def _clean_section_text(text):
    return text.translate(_SECTION_CHAR_FIXES)


def _tab_matches(text, section):
    cleaned = _clean_section_text(text)
    return section in cleaned and len(cleaned) - len(section) <= _SECTION_NOISE_LIMIT


@dataclass(frozen=True)
class RewardView:
    state: str = "unknown"
    section: str | None = None
    point: tuple[float, float] | None = None
    tabs: tuple[tuple[str, tuple[float, float]], ...] = ()
    diagnostics: str = ""


def _point(box, width, height):
    return ocr_box_relative_center(box, width, height)


def _in(box, width, height, bounds):
    if getattr(box, "width", 0) <= 0 or getattr(box, "height", 0) <= 0:
        return False
    point = _point(box, width, height)
    if point is None:
        return False
    x, y = point
    return bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3]


def home_mission_entry(boxes, width, height):
    """The labelled mission item in the confirmed home's bottom navigation."""
    entries = [box for box in boxes
               if normalize_ui_label(box.name) == "任务"
               and _in(box, width, height, HOME_MISSION_ENTRY_ROI)]
    return _point(entries[0], width, height) if len(entries) == 1 else None


def _reward_popup(labels, width, height):
    reward_titles = [box for box, text in labels if text == "reward"
                     and _in(box, width, height, (.4, .2, .6, .36))]
    reward_counts = [box for box, text in labels if re.fullmatch(r"获得[1-9]\d*种", text)
                     and _in(box, width, height, (.4, .30, .6, .43))]
    dismiss = [box for box, text in labels if text == "点击画面即可返回"
               and _in(box, width, height, (.4, .85, .6, .97))]
    if len(reward_titles) == len(reward_counts) == len(dismiss) == 1:
        return RewardView("popup", point=_point(dismiss[0], width, height))
    popup = [box for box, text in labels
             if text in ("获得奖励", "获得道具", "获得物品", "奖励获得")
             and _in(box, width, height, (.25, .1, .75, .65))]
    if len(popup) == 1:
        if any(any(word in text for word in ("选择", "购买", "消耗"))
               and _in(box, width, height, (.2, .15, .8, .9)) for box, text in labels):
            return RewardView(diagnostics="奖励弹窗含选择/购买/消耗字样")
        confirms = [box for box, text in labels if text in ("确认", "确定")
                    and _in(box, width, height, (.3, .5, .7, .95))]
        point = _point(confirms[0], width, height) if len(confirms) == 1 else (.5, .9)
        return RewardView("popup", point=point)
    if any(text in ("确认", "取消", "确定") for _, text in labels):
        return RewardView(diagnostics="页面含确认/取消/确定字样")
    return None


def reward_popup(frame, boxes):
    height, width = frame.shape[:2]
    labels = [(box, normalize_ocr_text(box.name, alnum_only=True)) for box in boxes]
    popup = _reward_popup(labels, width, height)
    return popup.point if popup is not None and popup.state == "popup" else None


def mission_reward_view(frame, boxes, disabled_template):
    """Require the foreground title, sidebar, interval header and bulk button."""
    height, width = frame.shape[:2]
    labels = [(box, normalize_ocr_text(box.name, alnum_only=True)) for box in boxes]

    def unknown(reason):
        return RewardView(diagnostics=reason)

    popup = _reward_popup(labels, width, height)
    if popup is not None:
        return popup
    titles = [(box, _clean_section_text(text)) for box, text in labels
              if _clean_section_text(text) in SECTIONS
              and _in(box, width, height, MISSION_TITLE_ROI)]
    intervals = [box for box, text in labels if text == "区间奖励"
                 and _in(box, width, height, MISSION_INTERVAL_ROI)]
    buttons = [box for box, text in labels if text == "全部获得"
               and _in(box, width, height, MISSION_BULK_BUTTON_ROI)]
    tabs = []
    for section in SECTIONS:
        # 页签允许短噪声前后缀；同一页签被拆成多个框时取最靠左上的一个，
        # 不再因为 OCR 抖动把整页判成 unknown。
        matches = [box for box, text in labels if _tab_matches(text, section)
                   and _in(box, width, height, MISSION_TAB_ROI)]
        if not matches:
            return unknown(f"页签未识别:{section}")
        best = min(matches, key=lambda box: (box.y, box.x))
        tabs.append((section, _point(best, width, height)))
    if len(titles) != 1 or len(intervals) != 1 or len(buttons) != 1:
        return unknown(f"标题/区间/按钮数量异常:"
                       f"{len(titles)}/{len(intervals)}/{len(buttons)}")
    title, section = titles[0]
    title_crop = frame[max(0, int(title.y)):min(height, int(title.y + title.height)),
                       max(0, int(title.x)):min(width, int(title.x + title.width))]
    if title_crop.size == 0 or np.percentile(title_crop, 95) < MISSION_TITLE_MIN_P95:
        return unknown("标题区域过暗或不可裁剪")
    x1, y1, x2, y2 = DISABLED_BUTTON_ROI
    button = frame[round(y1 * height / FHD_1080.height):round(y2 * height / FHD_1080.height),
                   round(x1 * width / FHD_1080.width):round(x2 * width / FHD_1080.width)]
    if button.size == 0 or disabled_template is None:
        return unknown("按钮区域为空或缺少禁用态素材")
    resized = cv2.resize(button, (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    difference = np.abs(resized.astype(np.float32) - disabled_template.astype(np.float32))
    # A small bright label must not be averaged away by the much larger grey fill.
    text_mask = np.zeros(disabled_template.shape[:2], dtype=bool)
    text_mask[9:34, 65:150] = (
        cv2.cvtColor(disabled_template[9:34, 65:150], cv2.COLOR_BGR2GRAY) < 65)
    disabled = (float(difference.mean()) <= 6 and float(np.mean(difference > 20)) <= .08
                and bool(text_mask.any()) and float(difference[text_mask].mean()) <= 8)
    return RewardView("empty" if disabled else "claim", section,
                      _point(buttons[0], width, height), tuple(tabs))


PASS_CARD_CLICK_X = 0.220
PASS_VISIBLE_SLOTS = 5
PASS_SLOT_FIRST_Y = 0.296
PASS_SLOT_STEP_Y = 0.0986
PASS_LIST_ROI = (0.160, 0.235, 0.285, 0.765)
PASS_LIST_SCROLL_POINT = (0.220, 0.450)
PASS_LIST_SCROLL_ROUNDS = 2
PASS_MAX_SLOT_COUNT = 8

PASS_CARD_BADGE_ROI = (0.252, 0.205, 0.288, 0.720)
PASS_BADGE_TO_CARD_CENTER_Y = 0.032
PASS_TAB_BADGE_ROI = (0.828, 0.220, 0.862, 0.735)
PASS_REWARD_TAB_POINT = (0.830, 0.390)
PASS_MISSION_TAB_POINT = (0.830, 0.625)
PASS_RIGHT_TABS = (
    ("奖励页", PASS_REWARD_TAB_POINT),
    ("任务页", PASS_MISSION_TAB_POINT),
)

PASS_CLAIM_LABELS = ("全部获得", "全部领取")
PASS_CLAIM_BUTTON_ROI = (0.580, 0.640, 0.840, 0.770)
PASS_CLAIM_BUTTON_WIDE_ROI = (0.480, 0.520, 0.850, 0.800)
PASS_BUTTON_LIT_MIN = 180.0
PASS_BUTTON_GREY_MIN = 65.0
PASS_BUTTON_GREY_MAX = 160.0

BADGE_REF_WIDTH = 1920.0
BADGE_MIN_AREA = 75.0
BADGE_MAX_AREA = 420.0
BADGE_MIN_SQUARENESS = 0.72
BADGE_MIN_MARK_SHARE = 0.02
BADGE_MARK_COLUMN = (0.30, 0.70)
BADGE_MARK_MAX_SATURATION = 0.60
BADGE_MARK_MIN_VALUE = 0.85


HOME_PASS_ADJACENT_LABELS = ("战术教材", "快速狩猎")


def home_pass_entry(boxes, width, height, *, rescan=None):
    """Prefer an isolated pass label, including on the local rescan."""
    region = HOME_PASS_ENTRY_ROI
    exact_entries = [
        box for box in boxes
        if normalize_ui_label(box.name) == "通行证"
        and _in(box, width, height, region)
    ]
    if len(exact_entries) == 1:
        return _point(exact_entries[0], width, height)
    if len(exact_entries) > 1:
        return None
    if rescan is not None:
        return home_pass_entry(rescan(region), width, height)
    merged_points = []
    for box in boxes:
        if not _in(box, width, height, region):
            continue
        center = _point(box, width, height)
        est_x = ui_label_center_x(
            normalize_ui_label(box.name), "通行证", HOME_PASS_ADJACENT_LABELS, box, center[0], width
        )
        if est_x is None:
            continue
        candidate = (est_x, center[1])
        if region[0] < candidate[0] < region[2] and region[1] < candidate[1] < region[3]:
            merged_points.append(candidate)
    return merged_points[0] if len(merged_points) == 1 else None


def pass_title_count(boxes, width, height):
    return sum(1 for box in boxes if _in(box, width, height, PASS_TITLE_ROI)
               and normalize_ocr_text(box.name, alnum_only=True).endswith("通行证"))


def pass_slot_point(slot_index: int) -> tuple[float, float]:
    """Return relative center coordinates for a visible left-column pass slot (0..4)."""
    clamped = max(0, min(PASS_VISIBLE_SLOTS - 1, int(slot_index)))
    return (PASS_CARD_CLICK_X, round(PASS_SLOT_FIRST_Y + clamped * PASS_SLOT_STEP_Y, 4))


def pass_overflow_slot_indices(total_count: int) -> tuple[int, ...]:
    """Visible slot indices (bottom-aligned after scrolling to bottom) for passes beyond 5."""
    extra = max(0, min(PASS_VISIBLE_SLOTS, int(total_count) - PASS_VISIBLE_SLOTS))
    start = PASS_VISIBLE_SLOTS - extra
    return tuple(range(start, PASS_VISIBLE_SLOTS))


def _is_excluded_pass_label(text: str, y: float) -> bool:
    return text.endswith("回归通行证") or (text.startswith("指南通行证") and y < .38)


def pass_list_cards(boxes, width, height):
    """Read all non-purchase pass cards in the left column, ordered top to bottom.

    Returns tuples of ``(normalized_text, card_center_point, label_y)``.
    """
    cards = []
    for box in boxes:
        if not _in(box, width, height, PASS_LIST_ROI):
            continue
        text = normalize_ocr_text(box.name, alnum_only=True)
        if "通行证" not in text or "购买" in text:
            continue
        x, y = _point(box, width, height)
        cards.append((text, (x, y - .03), y))
    cards.sort(key=lambda item: item[2])
    return tuple(cards)


def pass_card_name_near_badge(cards, badge_y: float) -> str:
    """Return the nearest card label below a top-right red badge, or empty string."""
    best_name, best_gap = "", None
    for text, _point_xy, label_y in cards:
        gap = label_y - badge_y
        if 0.0 <= gap <= 0.105 and (best_gap is None or gap < best_gap):
            best_name, best_gap = text, gap
    return best_name


def pass_card_name_near_slot(cards, slot_y: float) -> str:
    """Return the nearest card label around a slot center Y, or empty string."""
    best_name, best_dist = "", None
    for text, (_x, center_y), _label_y in cards:
        dist = abs(center_y - slot_y)
        if dist <= 0.048 and (best_dist is None or dist < best_dist):
            best_name, best_dist = text, dist
    return best_name


def _badge_has_exclamation_mark(hsv, red, box) -> bool:
    """True when a red patch is a square-ish diamond with a light '!' in its center."""
    x, y, w, h = box
    if w <= 0 or h <= 0 or min(w, h) / max(w, h) < BADGE_MIN_SQUARENESS:
        return False
    patch = hsv[y:y + h, x:x + w]
    is_red = red[y:y + h, x:x + w].astype(bool)
    if not is_red.any():
        return False
    red_s = float(np.median(patch[..., 1][is_red]))
    red_v = float(np.median(patch[..., 2][is_red]))
    mark = (
        ~is_red
        & (patch[..., 1] <= red_s * BADGE_MARK_MAX_SATURATION)
        & (patch[..., 2] >= red_v * BADGE_MARK_MIN_VALUE)
    )
    left, right = BADGE_MARK_COLUMN
    column = mark[:, int(w * left):int(w * right) + 1]
    return float(column.sum()) / float(w * h) >= BADGE_MIN_MARK_SHARE


def find_pass_red_badges(
    frame, relative_roi: tuple[float, float, float, float]
) -> tuple[float, ...]:
    """Return sorted relative Y positions of red diamond '!' badges inside ``relative_roi``."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return ()
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return ()
    x1, y1, x2, y2 = relative_roi
    px1 = max(0, int(x1 * width))
    py1 = max(0, int(y1 * height))
    px2 = min(width, int(x2 * width))
    py2 = min(height, int(y2 * height))
    if px2 <= px1 or py2 <= py1:
        return ()
    crop = frame[py1:py2, px1:px2, :3]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red = (
        ((hsv[..., 0] <= 8) | (hsv[..., 0] >= 172))
        & (hsv[..., 1] >= 150)
        & (hsv[..., 2] >= 150)
    ).astype(np.uint8)
    scale = width / BADGE_REF_WIDTH
    if scale <= 0:
        return ()
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(red, 8)
    raw = []
    for index in range(1, count):
        cx, cy, cw, ch, area = stats[index]
        area_ref = float(area) / (scale * scale)
        if not (BADGE_MIN_AREA <= area_ref <= BADGE_MAX_AREA):
            continue
        if not _badge_has_exclamation_mark(hsv, red, (cx, cy, cw, ch)):
            continue
        raw.append(float(py1 + cy + ch / 2.0) / float(height))
    raw.sort()
    deduped = []
    for y_rel in raw:
        if not deduped or y_rel - deduped[-1] >= 0.025:
            deduped.append(round(float(y_rel), 4))
    return tuple(deduped)


def pass_badged_right_tabs(frame) -> tuple[tuple[str, tuple[float, float]], ...]:
    """Return right-edge pass tabs carrying a red '!' badge, ordered top to bottom."""
    badges = find_pass_red_badges(frame, PASS_TAB_BADGE_ROI)
    matched = []
    seen = set()
    for badge_y in badges:
        name, point = min(PASS_RIGHT_TABS, key=lambda item: abs(item[1][1] - badge_y))
        if name not in seen:
            seen.add(name)
            matched.append((name, point))
    return tuple(matched)


def pass_right_tab_state(frame, tab_point: tuple[float, float]) -> str:
    """Classify a right-edge pass tab as ``selected``, ``unselected``, or ``absent``."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return "absent"
    height, width = frame.shape[:2]
    tx, ty = tab_point
    x1 = max(0, round((tx - 0.015) * width))
    x2 = min(width, round((tx + 0.018) * width))
    y1 = max(0, round((ty - 0.060) * height))
    y2 = min(height, round((ty + 0.060) * height))
    crop = frame[y1:y2, x1:x2, :3]
    if crop.size == 0:
        return "absent"
    blue, _green, red = cv2.split(crop.astype(np.int16))
    if float(np.median(red)) >= 120.0 and float(np.median(red - blue)) >= 50.0:
        return "selected"
    gray_med = float(np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
    if gray_med >= 70.0:
        return "unselected"
    return "absent"


def pass_list_changed(before, after) -> bool:
    """True when the left pass list area visually changed after scrolling."""
    if before is None or after is None:
        return True
    if getattr(before, "shape", None) != getattr(after, "shape", None):
        return True
    height, width = before.shape[:2]
    if width <= 0 or height <= 0:
        return True
    x1, y1, x2, y2 = PASS_LIST_ROI
    crop_a = before[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width), :3]
    crop_b = after[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width), :3]
    if crop_a.size == 0 or crop_b.size == 0:
        return True
    diff = np.abs(crop_a.astype(np.float32) - crop_b.astype(np.float32))
    return float(diff.mean()) >= 2.5


def _pass_card_selected(frame, label_y):
    """The selected card has a gold outline above and beside its label."""
    height, width = frame.shape[:2]
    top = round((label_y - .070) * height)
    margin = max(1, round(.009 * height))
    header = frame[max(0, top - margin):top + margin,
                   round(.174 * width):round(.266 * width)]
    edge = frame[top + margin:round((label_y - .010) * height),
                 round(.164 * width):round(.172 * width)]

    def gold(pixels):
        blue, green, red = cv2.split(pixels.astype(np.int16))
        return (red - blue > 30) & (green - blue > 15) & (green > 125)

    return (header.size > 0 and edge.size > 0
            and gold(header).mean(axis=1).max() > .75
            and gold(edge).mean(axis=0).max() > .75)


def _pass_button_brightness(frame, box) -> float | None:
    """Measure the pill fill brightness for a pass '全部获得' button."""
    height, width = frame.shape[:2]
    x, y = _point(box, width, height)
    top_fill = frame[max(0, round((y - .018) * height)):min(height, round((y - .013) * height)),
                     max(0, round((x - .016) * width)):min(width, round((x + .016) * width)), :3]
    if top_fill.size > 0:
        top_med = float(np.median(cv2.cvtColor(top_fill, cv2.COLOR_BGR2GRAY)))
        if top_med >= PASS_BUTTON_GREY_MIN:
            return top_med
    # Fallback when OCR box vertical offset shifts the top strip off the pill border.
    x0 = max(0, int(box.x))
    y0 = max(0, int(box.y))
    x1 = min(width, int(box.x + box.width))
    y1 = min(height, int(box.y + box.height))
    if x1 > x0 and y1 > y0:
        box_crop = frame[y0:y1, x0:x1, :3]
        if box_crop.size > 0:
            gray = cv2.cvtColor(box_crop, cv2.COLOR_BGR2GRAY)
            return float(np.percentile(gray, 75))
    return None


def _find_pass_claim_button(labels, width, height):
    primary = [box for box, text in labels if text in PASS_CLAIM_LABELS
               and _in(box, width, height, PASS_CLAIM_BUTTON_ROI)]
    if len(primary) == 1:
        return primary[0]
    if len(primary) > 1:
        return None
    wide = [box for box, text in labels if text in PASS_CLAIM_LABELS
            and _in(box, width, height, PASS_CLAIM_BUTTON_WIDE_ROI)]
    return wide[0] if len(wide) == 1 else None


def pass_claim_button_view(frame, boxes):
    """Read popup safety guard, pass page title, and claim button state for the opened pass."""
    height, width = frame.shape[:2]
    labels = [(box, normalize_ocr_text(box.name, alnum_only=True)) for box in boxes]
    popup = _reward_popup(labels, width, height)
    if popup is not None:
        return popup
    if pass_title_count(boxes, width, height) != 1:
        return RewardView(diagnostics="未确认通行证标题")
    button = _find_pass_claim_button(labels, width, height)
    if button is None:
        return RewardView("list", diagnostics="未看到全部获得按钮")
    point = _point(button, width, height)
    brightness = _pass_button_brightness(frame, button)
    if brightness is None:
        return RewardView("list", diagnostics="按钮区域不可采样")
    if brightness >= PASS_BUTTON_LIT_MIN:
        return RewardView("claim", point=point)
    if PASS_BUTTON_GREY_MIN <= brightness <= PASS_BUTTON_GREY_MAX:
        return RewardView("empty", point=point)
    return RewardView("list", diagnostics=f"按钮亮度不确定:{brightness:.0f}")


def season_pass_view(frame, boxes):
    """Read pass cards and the selected pass's reward control."""
    height, width = frame.shape[:2]
    labels = [(box, normalize_ocr_text(box.name, alnum_only=True)) for box in boxes]
    popup = _reward_popup(labels, width, height)
    if popup is not None:
        return popup

    if pass_title_count(boxes, width, height) != 1:
        return RewardView()
    raw_cards = [
        (box, text, _point(box, width, height))
        for box, text in labels
        if "通行证" in text and "购买" not in text and _in(box, width, height, PASS_LIST_ROI)
    ]
    cards = [
        (box, text, point) for box, text, point in raw_cards
        if not _is_excluded_pass_label(text, point[1])
    ]
    if len({text for _, text, _ in cards}) != len(cards):
        return RewardView()
    tabs = tuple((text, (x, y - .03)) for _box, text, (x, y) in cards)
    selected = [text for _box, text, (_x, y) in cards if _pass_card_selected(frame, y)]
    other_selected = [
        box for box, text, (_x, y) in raw_cards
        if _is_excluded_pass_label(text, y) and _pass_card_selected(frame, y)
    ]
    if not selected and len(other_selected) == 1:
        return RewardView("list", tabs=tabs)
    if len(selected) > 1 or other_selected:
        return RewardView()

    section = selected[0] if len(selected) == 1 else None
    button = _find_pass_claim_button(labels, width, height)
    if button is None:
        return RewardView("list", section=section, tabs=tabs)

    point = _point(button, width, height)
    brightness = _pass_button_brightness(frame, button)
    if brightness is None:
        return RewardView("list", section=section, tabs=tabs)
    if brightness >= PASS_BUTTON_LIT_MIN:
        return RewardView("claim", section, point, tabs)
    if PASS_BUTTON_GREY_MIN <= brightness <= PASS_BUTTON_GREY_MAX:
        return RewardView("empty", section, point, tabs)
    return RewardView("list", section=section, tabs=tabs)
