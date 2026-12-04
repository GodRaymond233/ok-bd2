from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from src.utils.calibration import FHD_1080
from src.utils.image_utils import relative_roi_frame

REFERENCE_WIDTH = FHD_1080.width
REFERENCE_HEIGHT = FHD_1080.height

# 快速切换入口位于底部按钮带或餐厅左上角；分别搜索，排除两者之间的场景内容。
QUICK_SWITCH_SEARCH_REGIONS = (
    (0.15, 0.85, 0.65, 1.0),
    (0.16, 0.08, 0.24, 0.19),
)

RECENT_CATEGORY_LABEL = "最近"
SHOPKEEPER_CATEGORY_LABEL = "店长游戏卡"
STORY_CATEGORY_LABEL = "剧情游戏卡"
CHARACTER_CATEGORY_LABEL = "角色游戏卡"
BATTLE_GAMEPLAY_CATEGORY_LABEL = "战斗玩法游戏卡带"
LIFE_GAMEPLAY_CATEGORY_LABEL = "生活玩法游戏卡带"
EVENT_CATEGORY_LABEL = "活动游戏卡"

QUICK_SWITCH_PAGE_LABELS = (
    RECENT_CATEGORY_LABEL,
    SHOPKEEPER_CATEGORY_LABEL,
    STORY_CATEGORY_LABEL,
    CHARACTER_CATEGORY_LABEL,
    BATTLE_GAMEPLAY_CATEGORY_LABEL,
    LIFE_GAMEPLAY_CATEGORY_LABEL,
    EVENT_CATEGORY_LABEL,
)

# 2026-08-14 PC UI calibration. Points and regions are relative to the client,
# not the outer window, and therefore remain valid when the client is scaled.
BATTLE_GAMEPLAY_CATEGORY_POINT = (
    923 / REFERENCE_WIDTH,
    875 / REFERENCE_HEIGHT,
)
BATTLE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION = (
    826 / REFERENCE_WIDTH,
    840 / REFERENCE_HEIGHT,
    1025 / REFERENCE_WIDTH,
    915 / REFERENCE_HEIGHT,
)
BATTLE_GAMEPLAY_CATEGORY_OCR_ROI = (826, 840, 199, 75)

LIFE_GAMEPLAY_CATEGORY_POINT = (
    1126 / REFERENCE_WIDTH,
    875 / REFERENCE_HEIGHT,
)
LIFE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION = (
    1025 / REFERENCE_WIDTH,
    840 / REFERENCE_HEIGHT,
    1229 / REFERENCE_WIDTH,
    915 / REFERENCE_HEIGHT,
)
LIFE_GAMEPLAY_CATEGORY_OCR_ROI = (1025, 840, 204, 75)

GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO = 0.05
# Only fixed slot selections wait here; recognition-derived center clicks do not.
FIXED_CARTRIDGE_SLOT_PRE_CLICK_DELAY_SECONDS = 0.8


def category_highlight_ratio(
    frame: np.ndarray,
    relative_roi: tuple[float, float, float, float],
    minimum_gray: int = 170,
    maximum_channel_spread: int = 35,
) -> float:
    """Measure the neutral-white selected state of one quick-switch category."""

    _left, _top, region = relative_roi_frame(frame, relative_roi)
    if region.size == 0:
        return 0.0
    if region.ndim == 2:
        return float(np.mean(region >= minimum_gray))
    color = region[..., :3].astype(np.int16)
    channel_min = np.min(color, axis=2)
    channel_spread = np.max(color, axis=2) - channel_min
    highlighted = (channel_min >= minimum_gray) & (
        channel_spread <= maximum_channel_spread
    )
    return float(np.mean(highlighted))


KNOWN_TAB_ORDER = (
    RECENT_CATEGORY_LABEL, "每周奖励", SHOPKEEPER_CATEGORY_LABEL, STORY_CATEGORY_LABEL,
    CHARACTER_CATEGORY_LABEL, BATTLE_GAMEPLAY_CATEGORY_LABEL, LIFE_GAMEPLAY_CATEGORY_LABEL,
    EVENT_CATEGORY_LABEL,
)
PANEL_REGION = (0.0, 0.70, 1.0, 1.0)


@dataclass(frozen=True)
class CartridgeRow:
    y: float

    def offset(self, reference_pixels):
        return self.y + reference_pixels / REFERENCE_HEIGHT

    @property
    def card_region(self):
        return (0.0, self.offset(35), 1.0, 1.0)

    @property
    def badge_band(self):
        return (0.0, self.offset(46), 1.0, self.offset(80))

    def slot(self, number):
        return ((149 + (number - 1) * 180) / REFERENCE_WIDTH, self.offset(99))


DEFAULT_ROW = CartridgeRow(833 / REFERENCE_HEIGHT)


@dataclass(frozen=True)
class QuickSwitchTab:
    center: tuple[int, int]
    brightness: float
    highlight: float


@dataclass(frozen=True)
class QuickSwitchLayout:
    tabs: dict[str, QuickSwitchTab]
    selected: str | None
    pitch: float
    row: CartridgeRow
    pinned_slots: tuple[int, ...]
    reward_switch: bool | None

    def confirms(self, label, threshold):
        return self.selected == label and self.tabs[label].highlight >= threshold


def _gold_mask(region):
    blue, green, red = region[..., :3].astype(np.int16).transpose(2, 0, 1)
    return (red > 155) & (green > 105) & (red - blue > 60) & (green - blue > 30)


def read_layout(frame, boxes, simplify=str):
    height, width = frame.shape[:2]
    found = []
    switches = []
    for box in boxes:
        label = re.sub(r"^[^\u4e00-\u9fff]+|[^\u4e00-\u9fff]+$", "", simplify(str(box.name)))
        x, y = round(box.x + box.width / 2), round(box.y + box.height / 2)
        if "查看战场奖励" in label:
            switches.append((box.x + box.width, y))
        if label in KNOWN_TAB_ORDER and 0.72 <= y / height <= 0.86:
            found.append((x, y, label, box))
    if len(found) < 4:
        return None
    found.sort(key=lambda entry: entry[0])
    indices = [KNOWN_TAB_ORDER.index(entry[2]) for entry in found]
    ys = [entry[1] for entry in found]
    if indices != sorted(set(indices)) or max(ys) - min(ys) > height * 0.012:
        return None
    gaps = np.diff([entry[0] / width for entry in found])
    pitch = float(np.median(gaps / np.maximum(1, np.rint(gaps / 0.105))))
    if not 0.09 <= pitch <= 0.12 or np.any(abs(gaps / pitch - np.rint(gaps / pitch)) > 0.08):
        return None
    row = CartridgeRow(float(np.median(ys)) / height)
    tabs = {}
    for x, y, label, box in found:
        region = frame[max(0, int(box.y)):int(box.y + box.height),
                       max(0, int(box.x)):int(box.x + box.width), :3]
        if not region.size:
            return None
        brightness = float(np.percentile(region.min(axis=2), 97))
        roi = (x / width - pitch / 2, row.offset(-31), x / width + pitch / 2, row.offset(31))
        tabs[label] = QuickSwitchTab((x, y), brightness, category_highlight_ratio(frame, roi))
    bright = [label for label, tab in tabs.items() if tab.brightness > 150]
    selected = bright[0] if len(bright) == 1 and tabs[bright[0]].brightness >= 180 else None
    pinned = []
    for n in range(1, 12):
        x = (195 + (n - 1) * 180) / REFERENCE_WIDTH
        if x >= 1:
            break
        _, _, pin = relative_roi_frame(frame, (
            x - 12 / REFERENCE_WIDTH, row.offset(55), x + 12 / REFERENCE_WIDTH, row.offset(79),
        ))
        if pin.size and _gold_mask(pin).mean() >= 0.30:
            pinned.append(n)
    reward_switch = None
    if len(switches) == 1:
        right, y = switches[0]
        x = right / width + 38 / REFERENCE_WIDTH
        _, _, toggle = relative_roi_frame(frame, (
            x - 29 / REFERENCE_WIDTH, y / height - 12 / REFERENCE_HEIGHT,
            x + 29 / REFERENCE_WIDTH, y / height + 12 / REFERENCE_HEIGHT,
        ))
        if toggle.size:
            gold = _gold_mask(toggle).mean()
            if gold >= 0.20:
                reward_switch = True
            elif gold <= 0.05:
                white = toggle[..., :3].min(axis=2) >= 180
                middle = white.shape[1] // 2
                if white[:, :middle].mean() > 0.25 and white[:, middle:].mean() < 0.15:
                    reward_switch = False
    return QuickSwitchLayout(tabs, selected, pitch, row, tuple(pinned), reward_switch)
