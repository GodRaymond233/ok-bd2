"""Recognition and daily completion evidence for the equipment tasks."""

import math
import re
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from src.tasks import run_history
from src.utils.calibration import FHD_1080
from src.utils.normalized_ocr_screen import NormalizedOcrScreen
from src.utils.ocr_utils import normalize_ocr_text

EQUIPMENT_DAILY_NAME = "装备分解与精炼"
EQUIPMENT_DAILY_OWNER = "EquipmentDailyTask"
DISMANTLE_STEP = "分解装备一次"
REFINE_STEP = "精炼装备一次"
EQUIPMENT_MODE_KEY = "装备模式"
DISMANTLE_MODE = "一键分解"
ENHANCE_MODE = "一键强化并自动分解"
ENHANCE_BUDGET = "强化金币上限"
DEFAULT_ENHANCE_BUDGET = 20000
_INTEGER = r"(?:\d{1,3}(?:[,，]\d{3})+|\d+)"
REFINE_MODE_KEY = "精炼筛选模式"
REFINE_MODE_RANDOM = "随机精炼（24分以下）"
REFINE_MODE_UNDER_17 = "仅精炼17分以下"
REFINE_MODE_OPTIONS = (REFINE_MODE_RANDOM, REFINE_MODE_UNDER_17)
_GRADE_ASSETS = (
    Path(__file__).resolve().parents[2] / "recognition-assets/template-assets/equipment_daily"
)
DISMANTLE_GRADE_FILES = {
    "N": _GRADE_ASSETS / "normal_grade.png",
    "R": _GRADE_ASSETS / "rare_grade.png",
    "SR": _GRADE_ASSETS / "super_rare_grade.png",
}
DISMANTLE_SKIPPED = object()
REFINE_SKIPPED = object()
_DISMANTLE_GRADE_THRESHOLDS = {"N": 0.84, "R": 0.86, "SR": 0.80}
DISMANTLE_TARGET_GRADES = ("N", "R")
# 装备卡片网格（相对坐标），用于限定装备分数的识别范围。
GRID_BOUNDS = (0.36, 0.10, 1.0, 0.94)
# 顶部五个装备分类页签。全部装备视图没有高亮的分类。
CATEGORY_TAB_POINTS = (
    (0.420, 0.093),
    (0.512, 0.093),
    (0.605, 0.093),
    (0.697, 0.093),
    (0.789, 0.093),
)
# 选择页左上角的返回按钮（圆形 ‹）：这个页面的返回图标和通用返回条模板不一样，
# 模板没命中时按这个固定位置点。
SELECTION_BACK_POINT = (0.0865, 0.0405)
BACKPACK_BACK_POINT = (0.0865, 0.046)
REFINEMENT_BACK_POINT = (0.09, 0.046)
# 装备格子的实际排布（8 列 × 6 行，相对坐标）。空格子内部是均匀暗色，
# 有装备的格子会被立绘和文字点亮，滚动时用它判断有没有翻到列表末端。
GRID_CELL_ORIGIN = (0.3776, 0.1245)
GRID_CELL_SIZE = (0.0653, 0.1208)
GRID_COLUMNS = 8
GRID_ROWS = 6
EMPTY_CELL_MEAN = 45.0
GEAR_BADGE_OFFSET = (0.02, 0.015)
# Filtering returns the refinement list to its first complete row.
REFINE_GRID_ORIGIN = (718 / FHD_1080.width, 144 / FHD_1080.height)
REFINE_GRID_SIZE = (126 / FHD_1080.width, 126 / FHD_1080.height)
BADGE_RING_MIN_PIXELS = 60
BADGE_CENTER_WHITE_MIN_PIXELS = 40
REFINE_MATERIAL_LABEL = r"所需材料([1-9]\d*)?"
REFINE_MATERIAL_BOUNDS = (0.71, 0.80, 0.789, 0.874)
# 「精炼」与消耗金币可能被 OCR 读成两个词，也可能连成一个「精炼80」。
REFINE_BUTTON_BOUNDS = (0.78, 0.90, 0.91, 0.97)
MAX_REFINABLE_SCORE = 23
GEAR_SCORE_MIN = 6
GEAR_SCORE_BADGE_HALF_SIZE = 19
GEAR_SCORE_OUTLINE_MIN_PIXELS = 22
GEAR_RETRY_PATCH_SPECS = ((0.018, 0.028, 32), (0.10, 0.18, 96))
DISMANTLE_GRADE_COLUMN_RANGE = (821, 1704, 126)
DISMANTLE_GRADE_COLUMN_LEFT_OFFSET = 44
DISMANTLE_GRADE_COLUMN_RIGHT_OFFSET = 30
DISMANTLE_GRADE_STRIP_Y_RANGE = (133, 924)
DISMANTLE_GRADE_CARD_OFFSET = (40, 44)
DISMANTLE_GRADE_ROW_SNAP = 0.006
DISMANTLE_CHECK_ROI = (1735, 985, 1805, 1030)
DISMANTLE_CHECK_MIN_PIXELS = 32
DISMANTLE_CHECK_MIN_WIDTH = 12
DISMANTLE_CHECK_MIN_HEIGHT = 7
# 装备背包筛选按钮与「装备筛选」弹窗内的固定相对坐标（只点「确认」，绝不点「保存」）。
FILTER_BUTTON_POINT = (0.8915, 0.0930)
FILTER_ENHANCE_9_POINT = (0.7136, 0.3270)
FILTER_SCORE_17_POINT = (0.6328, 0.4357)
# 一键分解选择页右下角三个圆钮：绿色 [✓] 与它左侧的红色 [×]、批量筛选 [•••]。
DISMANTLE_BULK_BUTTON_OFFSET = 0.0837
DISMANTLE_CANCEL_BUTTON_OFFSET = 0.0418
DISMANTLE_BULK_BUTTON_SIZE = (0.0241, 0.0427)
DISMANTLE_CANCEL_MIN_PIXELS = 16
# 批量筛选面板核心 OCR 锚点（只在这些位置匹配，避免把弹窗右侧残留文字当面板）。
DISMANTLE_BULK_PANEL_ANCHORS = (
    (r"级别", (0.562, 0.420, 0.638, 0.490)),
    (r"强化", (0.566, 0.502, 0.634, 0.572)),
    (r"魔兽装备", (0.562, 0.578, 0.658, 0.646)),
    (r"通用装备", (0.562, 0.674, 0.660, 0.742)),
    (r"专用装备", (0.562, 0.780, 0.660, 0.850)),
)
DISMANTLE_BULK_LEVEL_SIZE = (0.0607, 0.0566)
DISMANTLE_BULK_LEVEL_CENTERS = (
    ("N", (0.7055, 0.4550)),
    ("R", (0.7720, 0.4550)),
    ("SR", (0.8385, 0.4550)),
    ("UR", (0.9050, 0.4550)),
)
DISMANTLE_BULK_SWITCH_CENTERS = (
    ("enhanced", (0.9205, 0.5394)),
    ("fiend", (0.9205, 0.6136)),
)
DISMANTLE_BULK_SWITCH_OFF_MAX = 0.9200
DISMANTLE_BULK_SWITCH_ON_MIN = 0.9210
DISMANTLE_BULK_CHECKBOX_TEXT_DX = 0.0136
DISMANTLE_BULK_CHECKBOXES = (
    {
        "key": "common_normal",
        "pattern": r"普通",
        "bounds": (0.674, 0.662, 0.730, 0.705),
        "text_left": 0.6904,
        "text_y": 0.6837,
        "point": (0.6768, 0.6837),
    },
    {
        "key": "common_high",
        "pattern": r"高级",
        "bounds": (0.802, 0.662, 0.872, 0.705),
        "text_left": 0.8227,
        "text_y": 0.6837,
        "point": (0.8091, 0.6837),
    },
    {
        "key": "common_top",
        "pattern": r"顶级",
        "bounds": (0.672, 0.711, 0.732, 0.755),
        "text_left": 0.6872,
        "text_y": 0.7328,
        "point": (0.6736, 0.7328),
    },
    {
        "key": "common_legend",
        "pattern": r"传说",
        "bounds": (0.808, 0.711, 0.882, 0.755),
        "text_left": 0.8321,
        "text_y": 0.7328,
        "point": (0.8185, 0.7328),
    },
    {
        "key": "exclusive_3",
        "pattern": r"3[★*]",
        "bounds": (0.670, 0.792, 0.732, 0.836),
        "text_left": 0.6883,
        "text_y": 0.8135,
        "point": (0.6747, 0.8135),
    },
    {
        "key": "exclusive_4",
        "pattern": r"4[★*]",
        "bounds": (0.762, 0.792, 0.826, 0.837),
        "text_left": 0.7845,
        "text_y": 0.8145,
        "point": (0.7709, 0.8145),
    },
    {
        "key": "exclusive_5",
        "pattern": r"5[★*]",
        "bounds": (0.856, 0.792, 0.920, 0.837),
        "text_left": 0.8792,
        "text_y": 0.8145,
        "point": (0.8656, 0.8145),
    },
)
BULK_TARGET_STATE = {
    "N": True,
    "R": False,
    "SR": False,
    "UR": False,
    "enhanced": False,
    "fiend": False,
    "common_normal": True,
    "common_high": True,
    "common_top": True,
    "common_legend": True,
    "exclusive_3": False,
    "exclusive_4": False,
    "exclusive_5": False,
}
BULK_ADJUST_ORDER = (
    "R", "SR", "UR", "enhanced", "fiend",
    "exclusive_3", "exclusive_4", "exclusive_5",
    "N", "common_normal", "common_high", "common_top", "common_legend",
)
BULK_CONTROL_NAMES = {
    "N": "N级",
    "R": "R级",
    "SR": "SR级",
    "UR": "UR级",
    "enhanced": "存在已强化装备",
    "fiend": "存在魔兽装备",
    "common_normal": "普通",
    "common_high": "高级",
    "common_top": "顶级",
    "common_legend": "传说",
    "exclusive_3": "3★",
    "exclusive_4": "4★",
    "exclusive_5": "5★",
}
BULK_EMPTY_TOAST_BOUNDS = (0.32, 0.17, 0.68, 0.27)
BULK_EMPTY_TOAST_PATTERN = r"请选择装备后重新尝试"


class BulkControl(NamedTuple):
    """One bulk-filter control state (True/False/None) and its click point."""

    enabled: bool | None
    point: tuple[float, float]

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in ("enabled", "point"):
                return getattr(self, key)
            raise KeyError(key)
        return tuple.__getitem__(self, key)


def bulk_control_enabled(control):
    """Return only an explicit bool state for a BulkControl-compatible value."""
    if control is None:
        return None
    if hasattr(control, "enabled"):
        value = control.enabled
    elif isinstance(control, Mapping):
        value = control.get("enabled")
    elif isinstance(control, (tuple, list)) and control:
        value = control[0]
    else:
        return None
    return value if type(value) is bool else None


def bulk_control_point(control):
    """Return a validated normalized click point for a control, or None."""
    if control is None:
        return None
    point = getattr(control, "point", None)
    if point is None and isinstance(control, Mapping):
        point = control.get("point")
    if point is None and isinstance(control, (tuple, list)) and len(control) >= 2:
        point = control[1]
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return None
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return x, y


def dismantle_bulk_n_only_ready(state):
    """Require all 13 controls to be explicit bools matching the N-only recipe."""
    if state is None:
        return False
    try:
        keys = set(state.keys())
    except AttributeError:
        return False
    if not set(BULK_TARGET_STATE).issubset(keys):
        return False
    for key, expected in BULK_TARGET_STATE.items():
        try:
            control = state[key]
        except (KeyError, IndexError, TypeError):
            return False
        value = bulk_control_enabled(control)
        if value is None or value is not expected:
            return False
    return True


def equipment_daily_cycle():
    return str(run_history.day_start_ts())


def badge_score_numbers(screen, bounds=(0, 0, 1, 1)):
    return {int(match[0]) for match, _ in screen.matches(r"[0-9]+", bounds)}


class EquipmentScreen(NormalizedOcrScreen):
    def _light_button(self, point):
        height, width = self.frame.shape[:2]
        x, y = point
        fill = self.frame[
            round((y - 0.015) * height) : round((y - 0.011) * height),
            round((x - 0.009) * width) : round((x + 0.009) * width),
        ]
        return fill.size > 0 and np.median(fill) > 145

    @property
    def bag_open(self):
        """背包任意大类页面的计数（装备 / 消耗品 / 道具 X/Y）。"""
        return self.inventory is not None or self._bag_count(r"消耗品|道具") is not None

    @property
    def inventory(self):
        return self._bag_count("装备")

    @property
    def special_offer_shop(self):
        labels = {text for text, _, _ in self.labels}
        return {"特别礼包", "内容物详情"} <= labels

    def _bag_count(self, heading):
        bounds = (0.11, 0.01, 0.30, 0.095)
        # The expansion button sometimes merges with the OCR count.
        count_pattern = r"(\d+)/(\d+)[+⊕（(]*"
        combined, _ = self.find(rf"(?:{heading}){count_pattern}", bounds)
        if combined:
            return tuple(map(int, combined.groups()))
        _, title = self.find(heading, bounds)
        count, point = self.find(count_pattern, bounds)
        if title and point and title[0] < point[0] and abs(title[1] - point[1]) < 0.025:
            return tuple(map(int, count.groups()))
        return None

    @property
    def active_category(self):
        """Find the selected category by the blue fill to the left of its icon."""
        height, width = self.frame.shape[:2]
        selected = []
        for x, y in CATEGORY_TAB_POINTS:
            fill = self.frame[
                round((y + 0.002) * height) : round((y + 0.015) * height),
                round((x - 0.030) * width) : round((x - 0.018) * width),
            ]
            if fill.size:
                blue, green, red = np.median(fill, axis=(0, 1))
                if blue >= 22 and blue - green >= 9 and green - red >= 4:
                    selected.append((x, y))
        return selected[0] if len(selected) == 1 else None

    @property
    def dismantle_entry(self):
        if self.inventory is None or self.selection_page or self.dismantle_result_visible:
            return None
        _, point = self.find(r"[一\-―]?键分解", (0.83, 0.90, 0.95, 0.98))
        return point if point and self._light_button(point) else None

    @property
    def craft_entry(self):
        if (
            self.inventory is None
            or self.selection_page is not None
            or self.selected_items is not None
            or self.dismantle_result_visible
            or self.filter_overlay
            or self.refinement_page
            or self.detail_close is not None
            or self.dismantle_reward is not None
            or self.find(r"设置自定义标记", (0.25, 0.40, 0.42, 0.49))[0] is not None
            or any(
                text in ("取消", "强化设置", "强化结果", "金额上限", "自动分解", "确认")
                or "请选择需要" in text or "已选择装备" in text
                for text, _, _ in self.labels
            )
        ):
            return None
        _, point = self.find(r"装备制作", (0.58, 0.89, 0.72, 0.98))
        return point if point and self._light_button(point) else None

    @property
    def selection_page(self):
        """「请选择需要…的装备」选择页（分解/强化/制作共用同一套布局）。"""
        for text, x, y in self.labels:
            if (
                re.fullmatch(r"请选择需要(?:分解|强化|制作|升级)的装备[。.]?", text)
                and 0.30 < x < 0.60
                and 0.87 < y < 0.96
            ):
                return (x, y)
        return None

    @property
    def selected_items(self):
        match, _ = self.find(r"(\d+)/[1-9]\d*", (0.33, 0.93, 0.47, 0.99))
        return int(match.group(1)) if match else None

    @property
    def selection_count(self):
        if self.inventory is None:
            return None
        prompt, _ = self.find(r"请选择需要分解的装备[。.]?", (0.34, 0.89, 0.55, 0.945))
        return self.selected_items if prompt else None

    @property
    def dismantle_bulk_panel(self):
        """是否打开了选择页右下角 [•••] 的批量筛选面板。"""
        if self.selection_page is None or self.dismantle_reward is not None:
            return False
        return all(
            self.find(pattern, bounds)[0] is not None
            for pattern, bounds in DISMANTLE_BULK_PANEL_ANCHORS
        )

    @property
    def dismantle_bulk_button(self):
        """选择页右下角的 [•••] 批量筛选按钮位置。"""
        if self.selection_page is None or self.dismantle_reward is not None:
            return None
        return dismantle_bulk_button_point(self.frame)

    @property
    def dismantle_cancel_button(self):
        """选择页右下角的红色 [×] 退出批量选择按钮位置。"""
        if self.selection_page is None or self.dismantle_reward is not None:
            return None
        return dismantle_cancel_button_point(self.frame)

    def _bulk_checkbox_point(self, spec):
        """优先锚定 OCR 文字左侧；文字漏检或框宽异常时用标定坐标兜底。"""
        fixed = spec["point"]
        bounds = spec["bounds"]
        found = []
        for box in self.boxes:
            name = normalize_ocr_text(getattr(box, "name", "") or "")
            if not name or re.fullmatch(spec["pattern"], name) is None:
                continue
            try:
                bx = float(box.x)
                by = float(box.y)
                bw = float(box.width)
                bh = float(box.height)
            except (AttributeError, TypeError, ValueError):
                continue
            if bw <= 0 or bh <= 0:
                continue
            cx = (bx + bw / 2.0) / self.width
            cy = (by + bh / 2.0) / self.height
            if not (bounds[0] < cx < bounds[2] and bounds[1] < cy < bounds[3]):
                continue
            found.append((bx / self.width, cy))
        if len(found) == 1:
            left, cy = found[0]
            candidate = (left - DISMANTLE_BULK_CHECKBOX_TEXT_DX, cy)
            if (
                abs(candidate[0] - fixed[0]) <= 0.015
                and abs(candidate[1] - fixed[1]) <= 0.015
            ):
                return candidate
        return fixed

    def dismantle_bulk_state(self):
        """Read all 13 bulk-filter controls; None when the panel is not open."""
        if not self.dismantle_bulk_panel:
            return None
        frame = self.frame
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return None
        if frame.shape[0] == FHD_1080.height and frame.shape[1] == FHD_1080.width:
            scaled = frame
        else:
            scaled = cv2.resize(
                frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_AREA
            )
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
        native_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        state = {}
        for key, point in DISMANTLE_BULK_LEVEL_CENTERS:
            state[key] = BulkControl(_dismantle_level_state(gray, *point), point)
        for key, point in DISMANTLE_BULK_SWITCH_CENTERS:
            state[key] = BulkControl(_dismantle_switch_state(native_hsv, point[1]), point)
        for spec in DISMANTLE_BULK_CHECKBOXES:
            point = self._bulk_checkbox_point(spec)
            state[spec["key"]] = BulkControl(_dismantle_checkbox_state(hsv, point), point)
        return state

    @property
    def dismantle_empty_toast(self):
        """点击 [✓] 后是否出现「请选择装备后重新尝试」提示横幅。"""
        left, top, right, bottom = BULK_EMPTY_TOAST_BOUNDS
        entries = [
            (x, y, text)
            for text, x, y in self.labels
            if left < x < right and top < y < bottom
        ]
        if not entries:
            return False
        for _, anchor_y, _ in entries:
            row = [
                (x, text)
                for x, y, text in entries
                if abs(y - anchor_y) <= 0.025
            ]
            joined = "".join(text for _, text in sorted(row, key=lambda item: item[0]))
            if re.search(BULK_EMPTY_TOAST_PATTERN, joined):
                return True
        return False

    @property
    def enhance_entry(self):
        if (self.equipment_grid_visible and self.dismantle_entry and self.selected_items is None
                and not any(
                    text in ("取消", "强化设置", "强化结果", "金额上限", "自动分解", "确认")
                    or "请选择需要" in text or "已选择装备" in text
                    for text, _, _ in self.labels
                )):
            _, point = self.find(r"[一\-―]?键强化", (0.70, 0.89, 0.84, 0.98))
            if point and self._light_button(point):
                return point
        return None

    @property
    def enhance_selection_count(self):
        prompt, _ = self.find(r"请选择需要强化的装备[。.]?", (0.34, 0.89, 0.55, 0.945))
        return self.selected_items if prompt else None

    def enhance_mark(self, point):
        h, w = self.frame.shape[:2]
        x, y = point
        dx, dy = GRID_CELL_SIZE
        tile = self.frame[
            round((y - 0.14 * dy) * h) : round((y + 0.14 * dy) * h),
            round((x - 0.14 * dx) * w) : round((x + 0.14 * dx) * w),
        ]
        return bool(tile.size and np.mean(np.all(tile > (155, 215, 225), axis=2)) > 0.30)

    def enhance_row(self, label):
        return self.find(label, (0.28, 0.18, 0.44, 0.83))[1]

    def row_control(self, label, pattern, left, right, top, bottom):
        row = self.enhance_row(label)
        return (
            self.find(pattern, (left, row[1] + top, right, row[1] + bottom))
            if row
            else (None, None)
        )

    def row_amount(self, label, top=0.011, bottom=0.047):
        match, _ = self.row_control(label, _INTEGER, 0.29, 0.413, top, bottom)
        return int(re.sub("[,，]", "", match[0])) if match else None

    @property
    def enhance_total(self):
        if not self.enhance_row("强化设置"):
            return None
        bounds = (0.31, 0.18, 0.62, 0.45)
        match, point = self.find(r"总计([0-9]+)件装备[，,](.*强化[。.]*)?", bounds)
        if not match:
            return None
        if not match[2]:
            # OCR 有时在逗号处分框，只接受同一行紧邻右侧的完整后半句。
            _, tail = self.find(r"将按照选择顺序进行强化[。.]?", bounds)
            if (not tail or not 0.06 < tail[0] - point[0] < 0.15
                    or abs(tail[1] - point[1]) >= 0.01):
                return None
        return int(match[1])

    @property
    def enhance_gold(self):
        match, _ = self.find(_INTEGER, (0.85, 0.040, 0.946, 0.072))
        return int(re.sub("[,，]", "", match[0])) if match else None

    def enhance_switch(self):
        row = self.enhance_row("自动分解")
        if not row:
            return None, None
        h, w = self.frame.shape[:2]
        y = row[1]
        strip = self.frame[
            round((y - 0.016) * h) : round((y + 0.016) * h), round(0.657 * w) : round(0.693 * w)
        ]
        if not strip.size:
            return None, None
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] >= 162)
        count, _, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8))
        knobs = [
            centers[i]
            for i in range(1, count)
            if 0.013 * h <= stats[i, 2] <= 0.028 * h
            and 0.013 * h <= stats[i, 3] <= 0.028 * h
            and stats[i, 4] >= 0.52 * stats[i, 2] * stats[i, 3]
        ]
        if len(knobs) != 1:
            return None, None
        x = (knobs[0][0] + round(0.657 * w)) / w
        if 0.665 < x < 0.673:
            return False, (x, y)
        if 0.677 < x < 0.686:
            return True, (x, y)
        return None, None

    @property
    def fixed_enhancement(self):
        return self.enhance_switch()[0] is True and any(
            "固定次数" in text for text, _, _ in self.labels
        )

    def enhance_quote(self, count, cap):
        if (
            self.enhance_total != count
            or not self.fixed_enhancement
            or self.row_amount("单个目标强化值") != 1
            or self.row_amount("已选择装备", 0.016, 0.05) != count
        ):
            return None
        quote = self.row_amount("已选择装备", 0.050, 0.092)
        gold = self.enhance_gold
        _, submit = self.find("强化", (0.49, 0.60, 0.62, 0.90))
        _, cancel = self.find("取消", (0.38, 0.60, 0.49, 0.90))
        if (
            quote
            and gold
            and 0 < quote <= min(cap, gold)
            and submit
            and cancel
            and abs(submit[1] - cancel[1]) < 0.016
            and self._light_button(submit)
        ):
            return gold, quote, submit
        return None

    def enhance_result(self, count):
        if not self.find("强化结果", (0.40, 0.15, 0.60, 0.40))[0]:
            return None
        attempted, _ = self.find(r"尝试强化所选(\d+)个装备中的(\d+)个", (0.32, 0.21, 0.68, 0.47))
        dismantled, _ = self.find(
            r"已分解共(\d+)个装备中[，,]已达到目标强化值的(\d+)个装备[。.]?",
            (0.27, 0.29, 0.73, 0.56),
        )
        if (
            attempted
            and dismantled
            and all(int(v) == count for v in (*attempted.groups(), *dismantled.groups()))
        ):
            return self.find("确认", (0.40, 0.60, 0.60, 0.88))[1]
        return None

    @property
    def dismantle_reward(self):
        """确认弹窗的（数量, 分解按钮, 取消按钮, 是否只出精炼粉末）。

        粉末对应 N，粉末和精炼石对应 R。更高品质或无法确认时返回空品质。
        """
        _, cancel = self.find(r"取消", (0.36, 0.57, 0.49, 0.69))
        _, confirm = self.find(r"分解", (0.49, 0.57, 0.62, 0.69))
        if cancel is None or confirm is None or abs(cancel[1] - confirm[1]) > 0.02:
            return None

        # The warning for upgraded equipment changes the height of the dialog.
        button_y = (cancel[1] + confirm[1]) / 2
        _, title = self.find(r"分解", (0.39, button_y - 0.35, 0.56, button_y - 0.13))
        if title is None:
            return None
        bounds = (0.31, title[1] + 0.015, 0.68, button_y - 0.075)
        count, point = self.find(r".*共分解(\d+)个装备.*", bounds)
        if count is None:
            return None
        body = [(text, x, y) for text, x, y in self.labels
                if bounds[0] < x < bounds[2] and bounds[1] < y < bounds[3]]
        line = "".join(text for text, x, y in sorted(body, key=lambda label: label[1])
                       if abs(y - point[1]) < 0.025)
        reward = re.fullmatch(
            r"共分解\d+个装备[。.]+通过分解可以获得[1-9]\d*个精炼粉[末未]"
            r"(?P<stone>[/／][1-9]\d*个精炼石)?[。.]?",
            line,
        )
        grade = None
        if reward and not any(re.search(r"水晶|sr以上", text) for text, _, _ in body):
            grade = "R" if reward.group("stone") else "N"
        return int(count.group(1)), confirm, cancel, grade

    @property
    def dismantle_dialog(self):
        reward = self.dismantle_reward
        return reward[:2] if reward else None

    @cached_property
    def _dismantle_result_labels(self):
        _, title = self.find(r"result", (0.41, 0.25, 0.59, 0.36))
        _, count = self.find(r"获得[1-9]\d*种", (0.42, 0.32, 0.58, 0.42))
        _, dismiss = self.find(r"点击画面即可返回[。.]?", (0.39, 0.88, 0.61, 0.97))
        return title, count, dismiss

    @property
    def dismantle_result_visible(self):
        return any(self._dismantle_result_labels)

    @property
    def dismantle_result(self):
        title, count, dismiss = self._dismantle_result_labels
        if dismiss and (title or count):
            return dismiss
        if title and count:
            return title
        return None

    def scored_gear(self):
        """Read eligible score badges with their gear card positions, lowest score first."""
        frame = cv2.resize(
            self.frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_AREA
        )
        result = []
        for label, x, y in self.labels:
            if not (
                GRID_BOUNDS[0] < x < GRID_BOUNDS[2]
                and GRID_BOUNDS[1] < y < GRID_BOUNDS[3]
                and label.isascii()
                and label.isdecimal()
                and GEAR_SCORE_MIN <= int(label) <= MAX_REFINABLE_SCORE
            ):
                continue
            px, py = round(x * FHD_1080.width), round(y * FHD_1080.height)
            half = GEAR_SCORE_BADGE_HALF_SIZE
            badge = frame[py - half : py + half, px - half : px + half].astype(np.int16)
            blue, green, red = badge.transpose(2, 0, 1)
            outline = (red - blue > 27) & (green - blue > 12) & (green > 119)
            if np.count_nonzero(outline) >= GEAR_SCORE_OUTLINE_MIN_PIXELS:
                result.append((int(label), (x - GEAR_BADGE_OFFSET[0], y - GEAR_BADGE_OFFSET[1])))
        return sorted(result)

    def gear_retry_images(self, point):
        """Snapshot the card artwork and surrounding grid before opening a detail."""
        x, y = point
        height, width = self.frame.shape[:2]
        images = []
        for dx, dy, size in GEAR_RETRY_PATCH_SPECS:
            left, top = round(max(x - dx, 0.0) * width), round(max(y - dy, 0.0) * height)
            right, bottom = round(min(x + dx, 1.0) * width), round(min(y + dy, 0.90) * height)
            patch = self.frame[top:bottom, left:right]
            if not patch.size:
                return ()
            images.append(cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA))
        return tuple(images)

    def same_gear_art(self, point, original):
        images = self.gear_retry_images(point)
        if not original or not images or cv2.cvtColor(original[0], cv2.COLOR_BGR2GRAY).std() < 12:
            return False
        return all(cv2.absdiff(a, b).mean() <= 8 for a, b in zip(original, images, strict=True))

    def gear_badge_reading(self, point):
        x, y = (coord + offset for coord, offset in zip(point, GEAR_BADGE_OFFSET, strict=True))
        bounds = (x - 0.010, y - 0.0185, x + 0.010, y + 0.0185)
        scores = badge_score_numbers(self, bounds)
        # Downsample large captures before cropping; preserve native small-text detail.
        frame = self.frame
        if frame.shape[0] > FHD_1080.height:
            frame = cv2.resize(frame, (FHD_1080.width, FHD_1080.height),
                               interpolation=cv2.INTER_AREA)
        height, width = frame.shape[:2]
        left, top, right, bottom = bounds
        badge = frame[round(top * height):round(bottom * height),
                      round(left * width):round(right * width)]
        return scores, cv2.resize(badge, (114, 120), interpolation=cv2.INTER_CUBIC)

    def occupied_badge_cells(self):
        """Read fixed refinement cells with a colored badge and central white text."""
        cells, occupied = [], 0
        if not self.equipment_grid_visible:
            return cells, occupied
        frame = cv2.resize(self.frame, (FHD_1080.width, FHD_1080.height),
                           interpolation=cv2.INTER_AREA)
        badge_view = EquipmentScreen(frame, []) if self.frame.shape[0] > FHD_1080.height else self
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0, y0 = REFINE_GRID_ORIGIN
        dx, dy = REFINE_GRID_SIZE
        yy, xx = np.ogrid[:38, :38]
        radius = (yy - 19) ** 2 + (xx - 19) ** 2
        ring = (radius >= 36) & (radius <= 324)
        for row in range(GRID_ROWS):
            for column in range(GRID_COLUMNS):
                point = (x0 + (column + 0.5) * dx, y0 + (row + 0.5) * dy)
                left = round((point[0] - 0.3 * dx) * FHD_1080.width)
                right = round((point[0] + 0.3 * dx) * FHD_1080.width)
                top = round((point[1] - 0.3 * dy) * FHD_1080.height)
                bottom = round((point[1] + 0.3 * dy) * FHD_1080.height)
                cell = gray[top:bottom, left:right]
                if not cell.size or cell.mean() < EMPTY_CELL_MEAN:
                    continue
                occupied += 1
                px = round((point[0] + GEAR_BADGE_OFFSET[0]) * FHD_1080.width)
                py = round((point[1] + GEAR_BADGE_OFFSET[1]) * FHD_1080.height)
                badge = frame[max(0, py - 19):py + 19, max(0, px - 19):px + 19]
                if badge.shape[:2] != (38, 38):
                    continue
                high, low = badge.max(axis=2), badge.min(axis=2)
                colored = ring & (high.astype(np.int16) - low >= 45) & (high >= 120)
                white = badge[9:29, 7:31].min(axis=2) >= 180
                if (np.count_nonzero(colored) >= BADGE_RING_MIN_PIXELS
                        and np.count_nonzero(white) >= BADGE_CENTER_WHITE_MIN_PIXELS):
                    cells.append((point, badge_view.gear_badge_reading(point)[1]))
        return cells, occupied

    @property
    def detail_refine(self):
        marker, _ = self.find(r"设置自定义标记", (0.25, 0.40, 0.42, 0.49))
        _, button = self.find(r"精炼", (0.65, 0.63, 0.77, 0.73))
        if not marker or not button or not self._light_button(button):
            return None
        level, _ = self.find(r"基本能力\+9", (0.23, 0.45, 0.38, 0.56))
        exclusive, _ = self.find(r"专用装备", (0.23, 0.50, 0.38, 0.58))
        return button if level or exclusive else None

    @property
    def detail_close(self):
        marker, _ = self.find(r"设置自定义标记", (0.25, 0.40, 0.42, 0.49))
        _, close = self.find(r"[x×]", (0.72, 0.27, 0.76, 0.33))
        if marker and close:
            return close
        return None

    @property
    def refinement_page(self):
        title, _ = self.find(r"精炼装备分数", (0.115, 0.01, 0.27, 0.078))
        if title:
            return True
        # The title and item name can remain hidden after the forge animation.
        score, _ = self.find(r"装备分数.*", (0.58, 0.22, 0.71, 0.29))
        material = self.matches(REFINE_MATERIAL_LABEL, REFINE_MATERIAL_BOUNDS)
        trace, _ = self.find(r"精炼痕迹\d*", (0.08, 0.899, 0.205, 0.966))
        return bool(score and material and trace)

    @property
    def filter_overlay(self):
        return self.find(r"装备筛选", (0.43, 0.21, 0.57, 0.28))[0] is not None

    @property
    def filter_dialog(self):
        stage, _ = self.find(r"强化阶段", (0.49, 0.26, 0.59, 0.32))
        score, _ = self.find(r"强化分数", (0.49, 0.36, 0.59, 0.43))
        return bool(self.filter_overlay and (stage or score))

    def filter_choice(self, *, score):
        if not self.filter_dialog:
            return None, None
        if score:
            _, point = self.find(r"17.*", (0.58, 0.41, 0.69, 0.47))
            point = point or FILTER_SCORE_17_POINT
        else:
            _, point = self.find(r"\+9.*", (0.66, 0.30, 0.77, 0.36))
            point = point or FILTER_ENHANCE_9_POINT
        x, y = point
        height, width = self.frame.shape[:2]
        tile = self.frame[
            round((y - .012) * height):round((y + .012) * height),
            round((x - .018) * width):round((x + .018) * width),
        ]
        if not tile.size:
            return None, None
        median, glyph = np.percentile(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY), (50, 90))
        if glyph >= 125:
            return point, True
        if glyph <= 75 and glyph - median >= 7:
            return point, False
        return point, None

    @property
    def filter_confirm(self):
        if not self.filter_dialog:
            return None
        _, point = self.find(r"确认", (0.67, 0.72, 0.76, 0.78))
        return point if point and self._light_button(point) else None

    @property
    def filter_cancel(self):
        if not self.filter_overlay:
            return None
        _, cancel = self.find(r"取消|关闭", (0.29, 0.71, 0.67, 0.81))
        _, close = self.find(r"[x×]", (0.68, 0.19, 0.78, 0.29))
        return cancel or close

    @property
    def equipment_grid_visible(self):
        if (
            self.inventory is None or self.filter_overlay or self.selection_page
            or self.dismantle_result_visible or self.refinement_page
        ):
            return False
        marker, _ = self.find(r"设置自定义标记", (0.25, 0.40, 0.42, 0.49))
        _, dismantle = self.find(r"[一\-―]?键分解", (0.83, 0.90, 0.95, 0.98))
        return not marker and dismantle is not None

    @property
    def first_equipment_cell(self):
        height, width = self.frame.shape[:2]
        x, y = GRID_CELL_ORIGIN
        dx, dy = GRID_CELL_SIZE
        cell = self.frame[
            int((y + 0.2 * dy) * height):int((y + 0.8 * dy) * height),
            int((x + 0.2 * dx) * width):int((x + 0.8 * dx) * width),
        ]
        if cell.size and cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).mean() >= EMPTY_CELL_MEAN:
            return x + dx / 2, y + dy / 2
        return None

    @property
    def refine_maxed(self):
        if not self.refinement_page:
            return False
        maxed, _ = self.find(r"达到最大强化级别", (0.56, 0.88, 0.95, 0.98))
        return bool(maxed)

    @property
    def refine_button(self):
        """亮着的「精炼」按钮位置；按钮未亮或不在精炼页时为 None。"""
        if not self.refinement_page:
            return None
        point = self.find(r"精炼[^0-9]{0,3}(?:[0-9]+)?", REFINE_BUTTON_BOUNDS)[1]
        return point if point and self._light_button(point) else None

    @property
    def refine_ready(self):
        """精炼页和亮着的精炼按钮已确认，可以点一次精炼。"""
        return self.refine_button



def grid_blank_rows(frame):
    """逐行判断网格里是不是空格子。

    实测空格子内部的灰度只有 24~39，放装备的格子会被立绘点亮，明显更亮。
    返回长度 6 的布尔列表；帧尺寸不对时返回空列表。
    """
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    left0, top0 = GRID_CELL_ORIGIN
    cell_width, cell_height = GRID_CELL_SIZE
    rows = []
    for row in range(GRID_ROWS):
        blank = True
        for column in range(GRID_COLUMNS):
            left = int((left0 + cell_width * (column + 0.2)) * width)
            right = int((left0 + cell_width * (column + 0.8)) * width)
            top = int((top0 + cell_height * (row + 0.2)) * height)
            bottom = int((top0 + cell_height * (row + 0.8)) * height)
            cell = gray[top:bottom, left:right]
            if cell.size and float(cell.mean()) >= EMPTY_CELL_MEAN:
                blank = False
                break
        rows.append(blank)
    return rows


def unprotected_gear(frame, point):
    """Accept only an unlocked, unequipped card from the selection grid.

    A normal card has a small bright neutral equipment-type glyph on a dark
    square in the top-left slot. An equipped card replaces that square with a
    filled/coloured character portrait, while a locked card shows a white lock
    icon on the left edge. Checking these pixel traits directly avoids relying
    on the category tabs, which are absent from cropped/synthetic frames.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return False
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return False
    cell_w, cell_h = GRID_CELL_SIZE
    x, y = point

    def crop(cx, cy, rx, ry):
        left = max(0, round((cx - rx) * width))
        right = min(width, round((cx + rx) * width) + 1)
        top = max(0, round((cy - ry) * height))
        bottom = min(height, round((cy + ry) * height) + 1)
        if right <= left or bottom <= top:
            return None
        return frame[top:bottom, left:right, :3]

    lock = crop(x - 0.35 * cell_w, y - 0.08 * cell_h, 0.072 * cell_w, 0.095 * cell_h)
    if lock is None or np.percentile(cv2.cvtColor(lock, cv2.COLOR_BGR2GRAY), 90) >= 100:
        return False
    badge = crop(x - 0.34 * cell_w, y - 0.345 * cell_h, 0.117 * cell_w, 0.112 * cell_h)
    if badge is None:
        return False
    gray = cv2.cvtColor(badge, cv2.COLOR_BGR2GRAY)
    # Measured on the 1920x1080 failure capture: normal type icons put 5-14%
    # of the slot at >=135 gray (max ~160), while equipped portraits peak <=132.
    bright = gray >= 135
    bright_ratio = np.count_nonzero(bright) / gray.size
    if not 0.02 <= bright_ratio <= 0.40:
        return False
    # The normal glyph is white/grey; a coloured portrait is not neutral.
    bright_colors = badge[bright].astype(np.int16)
    neutral_ratio = np.mean(np.ptp(bright_colors, axis=1) <= 45)
    return bool(neutral_ratio >= 0.60)


def _grade_mask(frame, grade):
    blue, green, red = frame.astype(np.int16).transpose(2, 0, 1)
    if grade == "N":
        mask = (green > 126) & (green - red > 20) & (green - blue > 20) & (red > 54) & (blue > 45)
    elif grade == "R":
        mask = (
            (blue > 165)
            & (green > 120)
            & (green - red > 23)
            & (blue - red > 45)
            & (blue >= green - 8)
        )
    elif grade == "SR":
        mask = (
            (blue > 172)
            & (red > 115)
            & (red - green > 10)
            & (blue - green > 44)
            & (blue - red > 26)
        )
    else:
        raise ValueError(f"Unexpected dismantle grade: {grade}")
    return mask.astype(np.uint8)


def dismantle_grade_points(frame, grade_templates, grades=None):
    """Find bright grade badges and order their cards from the bottom right."""
    scaled = cv2.resize(frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_AREA)
    points = []
    strip_top, strip_bottom = DISMANTLE_GRADE_STRIP_Y_RANGE
    offset_x, offset_y = DISMANTLE_GRADE_CARD_OFFSET
    for grade, source in grade_templates.items():
        if grades is not None and grade not in grades:
            continue
        template = _grade_mask(source, grade)
        height, width = template.shape
        # 卡片上的 N 徽章明显比素材暗，直接按素材阈值会漏检；同时匹配一份提亮帧。
        variants = (scaled, cv2.convertScaleAbs(scaled, alpha=1.6)) if grade == "N" else (scaled,)
        grade_points = []
        for center in range(*DISMANTLE_GRADE_COLUMN_RANGE):
            left = center - DISMANTLE_GRADE_COLUMN_LEFT_OFFSET
            right = center + DISMANTLE_GRADE_COLUMN_RIGHT_OFFSET
            for variant in variants:
                rank_strip = _grade_mask(variant[strip_top:strip_bottom, left:right], grade)
                if not rank_strip.any():
                    continue
                scores = cv2.matchTemplate(rank_strip, template, cv2.TM_CCORR_NORMED)
                while True:
                    _, score, _, (x, y) = cv2.minMaxLoc(scores)
                    if score < _DISMANTLE_GRADE_THRESHOLDS[grade]:
                        break
                    badge_x = left + x + width / 2
                    badge_y = strip_top + y + height / 2
                    point = (
                        (badge_x - offset_x) / FHD_1080.width,
                        (badge_y + offset_y) / FHD_1080.height,
                    )
                    if not any(
                        abs(point[0] - seen[0]) * FHD_1080.width < 4
                        and abs(point[1] - seen[1]) * FHD_1080.height < 4
                        for seen in grade_points
                    ):
                        grade_points.append(point)
                    scores[max(0, y - height) : y + height, :] = 0
        points.extend(grade_points)
    return sorted(
        points, key=lambda point: (-round(point[1] / DISMANTLE_GRADE_ROW_SNAP), -point[0])
    )


def dismantle_check_point(frame):
    """Require the green check mark on the selection toolbar."""
    scaled = cv2.resize(frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_AREA)
    left, top, right, bottom = DISMANTLE_CHECK_ROI
    patch = scaled[top:bottom, left:right].astype(np.int16)
    blue, green, red = patch.transpose(2, 0, 1)
    mark = (green - red > 19) & (green - blue > 19) & (green > 45)
    y, x = np.where(mark)
    if (
        len(x) < DISMANTLE_CHECK_MIN_PIXELS
        or np.ptp(x) < DISMANTLE_CHECK_MIN_WIDTH
        or np.ptp(y) < DISMANTLE_CHECK_MIN_HEIGHT
    ):
        return None
    return (left + float(x.mean())) / FHD_1080.width, (top + float(y.mean())) / FHD_1080.height


def dismantle_bulk_button_point(frame):
    """Locate the highlighted white [•••] button left of the green check mark."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return None
    check = dismantle_check_point(frame)
    if check is None:
        return None
    scaled = cv2.resize(frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    guess_x = (check[0] - DISMANTLE_BULK_BUTTON_OFFSET) * w
    guess_y = check[1] * h
    half_w = max(4, round(0.014 * w))
    half_h = max(4, round(0.030 * h))
    left = max(0, round(guess_x) - half_w)
    right = min(w, round(guess_x) + half_w)
    top = max(0, round(guess_y) - half_h)
    bottom = min(h, round(guess_y) + half_h)
    roi = gray[top:bottom, left:right]
    if roi.size == 0:
        return None
    bright = (roi >= 150).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(bright)
    nominal_w = DISMANTLE_BULK_BUTTON_SIZE[0] * w
    nominal_h = DISMANTLE_BULK_BUTTON_SIZE[1] * h
    matches = []
    for index in range(1, count):
        bw, bh, area = stats[index, 2], stats[index, 3], stats[index, 4]
        if not (
            0.55 * nominal_w <= bw <= 1.35 * nominal_w
            and 0.55 * nominal_h <= bh <= 1.35 * nominal_h
        ):
            continue
        if area < 0.25 * bw * bh:
            continue
        cx = left + float(centers[index][0])
        cy = top + float(centers[index][1])
        if abs(cx - guess_x) > 0.016 * w or abs(cy - guess_y) > 0.020 * h:
            continue
        bbox_left = max(0, int(round(centers[index][0] - 0.26 * bw)))
        bbox_right = min(roi.shape[1], int(round(centers[index][0] + 0.26 * bw)) + 1)
        bbox_top = max(0, int(round(centers[index][1] - 0.24 * bh)))
        bbox_bottom = min(roi.shape[0], int(round(centers[index][1] + 0.24 * bh)) + 1)
        inner = roi[bbox_top:bbox_bottom, bbox_left:bbox_right]
        if inner.size == 0:
            continue
        dark = int(np.count_nonzero(inner <= 125))
        if dark < max(6, round(0.006 * bw * bh)):
            continue
        matches.append((cx / w, cy / h))
    if len(matches) != 1:
        return None
    return matches[0]


def dismantle_cancel_button_point(frame):
    """Locate the highlighted white [×] button left of the green check mark."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        return None
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return None
    check = dismantle_check_point(frame)
    if check is None:
        return None
    scaled = cv2.resize(frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_AREA)
    h, w = scaled.shape[:2]
    guess_x = (check[0] - DISMANTLE_CANCEL_BUTTON_OFFSET) * w
    guess_y = check[1] * h
    half_w = max(4, round(0.014 * w))
    half_h = max(4, round(0.030 * h))
    left = max(0, round(guess_x) - half_w)
    right = min(w, round(guess_x) + half_w)
    top = max(0, round(guess_y) - half_h)
    bottom = min(h, round(guess_y) + half_h)
    roi = scaled[top:bottom, left:right]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blue, green, red = roi.astype(np.int16).transpose(2, 0, 1)
    mark = (red > 140) & (red - green > 40) & (red - blue > 40)
    white = (gray >= 150) & ~mark
    combined = (white | mark).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(combined)
    nominal_w = DISMANTLE_BULK_BUTTON_SIZE[0] * w
    nominal_h = DISMANTLE_BULK_BUTTON_SIZE[1] * h
    matches = []
    for index in range(1, count):
        bw, bh, area = stats[index, 2], stats[index, 3], stats[index, 4]
        if not (
            0.55 * nominal_w <= bw <= 1.35 * nominal_w
            and 0.55 * nominal_h <= bh <= 1.35 * nominal_h
        ):
            continue
        if area < 0.25 * bw * bh:
            continue
        cx = left + float(centers[index][0])
        cy = top + float(centers[index][1])
        if abs(cx - guess_x) > 0.016 * w or abs(cy - guess_y) > 0.020 * h:
            continue
        bbox_left = max(0, int(round(centers[index][0] - 0.26 * bw)))
        bbox_right = min(roi.shape[1], int(round(centers[index][0] + 0.26 * bw)) + 1)
        bbox_top = max(0, int(round(centers[index][1] - 0.24 * bh)))
        bbox_bottom = min(roi.shape[0], int(round(centers[index][1] + 0.24 * bh)) + 1)
        inner_white = white[bbox_top:bbox_bottom, bbox_left:bbox_right]
        inner_red = mark[bbox_top:bbox_bottom, bbox_left:bbox_right]
        if inner_white.size == 0 or inner_red.size == 0:
            continue
        if int(np.count_nonzero(inner_white)) < max(12, round(0.04 * bw * bh)):
            continue
        if int(np.count_nonzero(inner_red)) < DISMANTLE_CANCEL_MIN_PIXELS:
            continue
        matches.append((cx / w, cy / h))
    if len(matches) != 1:
        return None
    return matches[0]


def _dismantle_level_state(gray, cx, cy):
    """Classify one grade pill by its bright border / interior pixels."""
    h, w = gray.shape[:2]
    bw, bh = DISMANTLE_BULK_LEVEL_SIZE
    left = max(0, round((cx - bw / 2.0) * w))
    right = min(w, round((cx + bw / 2.0) * w))
    top = max(0, round((cy - bh / 2.0) * h))
    bottom = min(h, round((cy + bh / 2.0) * h))
    if right - left < 4 or bottom - top < 4:
        return None
    band_top = max(0, round((cy - bh / 2.0 - 0.006) * h))
    band_bottom = min(h, round((cy - bh / 2.0 + 0.010) * h))
    if band_bottom <= band_top:
        return None
    margin_x = max(1, round((right - left) * 0.12))
    top_band = gray[band_top:band_bottom, left + margin_x : right - margin_x]
    if top_band.size == 0:
        return None
    top_max = int(top_band.max())
    interior = gray[top:bottom, left:right]
    bright_count = int(np.count_nonzero(interior >= 150))
    if top_max >= 140 or bright_count >= 80:
        return True
    if top_max <= 110 and bright_count <= 16:
        return False
    return None


def _dismantle_switch_state(hsv, cy):
    """Classify a toggle switch by the horizontal center of its white knob."""
    h, w = hsv.shape[:2]
    top = max(0, round((cy - 0.024) * h))
    bottom = min(h, round((cy + 0.024) * h))
    left = max(0, round(0.900 * w))
    right = min(w, round(0.944 * w))
    strip = hsv[top:bottom, left:right]
    if strip.size == 0:
        return None
    white = (strip[:, :, 1] < 65) & (strip[:, :, 2] >= 162)
    count, _, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8))
    knobs = []
    for index in range(1, count):
        bw, bh, area = stats[index, 2], stats[index, 3], stats[index, 4]
        if not (
            0.010 * h <= bw <= 0.032 * h
            and 0.010 * h <= bh <= 0.032 * h
        ):
            continue
        if area < 0.45 * bw * bh:
            continue
        knobs.append((left + float(centers[index][0])) / w)
    if len(knobs) != 1:
        return None
    x = knobs[0]
    if x < DISMANTLE_BULK_SWITCH_OFF_MAX:
        return False
    if x > DISMANTLE_BULK_SWITCH_ON_MIN:
        return True
    return None


def _dismantle_checkbox_state(hsv, point):
    """Classify a checkbox by the gold-pixel ratio inside its calibrated box."""
    if not point:
        return None
    h, w = hsv.shape[:2]
    x, y = point
    left = max(0, round((x - 0.0085) * w))
    right = min(w, round((x + 0.0085) * w))
    top = max(0, round((y - 0.0135) * h))
    bottom = min(h, round((y + 0.0135) * h))
    patch = hsv[top:bottom, left:right]
    if patch.size == 0:
        return None
    hue, sat, val = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    gold = (hue >= 12) & (hue <= 35) & (sat >= 80) & (val >= 100)
    ratio = float(np.count_nonzero(gold)) / gold.size
    if ratio >= 0.08:
        return True
    if ratio <= 0.02:
        return False
    return None
