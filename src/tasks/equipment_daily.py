"""Recognition and daily completion evidence for the equipment tasks."""

import re
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from src.tasks import run_history
from src.utils.calibration import FHD_1080
from src.utils.ocr_utils import normalize_ocr_text

EQUIPMENT_DAILY_NAME = "装备分解与精炼"
EQUIPMENT_DAILY_OWNER = "EquipmentDailyTask"
DISMANTLE_STEP = "分解装备一次"
REFINE_STEP = "精炼装备一次"
EQUIPMENT_STEPS = (DISMANTLE_STEP, REFINE_STEP)
EQUIPMENT_MODE_KEY = "装备模式"
DISMANTLE_MODE = "一键分解"
ENHANCE_MODE = "一键强化并自动分解"
ENHANCE_BUDGET = "强化金币上限"
ENHANCE_ITEM_LIMIT = "强化件数上限"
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
REFINE_SCORE_BOUNDS = ((0.875, 0.226, 0.935, 0.292), (0.738, 0.719, 0.803, 0.775))
# Full-frame OCR can read the upper badge's purple left wing as a separate digit.
REFINE_SCORE_TEXT_BOUNDS = ((0.896, 0.226, 0.912, 0.292), REFINE_SCORE_BOUNDS[1])
REFINE_MATERIAL_LABEL = r"所需材料([1-9]\d*)?"
REFINE_MATERIAL_BOUNDS = (0.71, 0.80, 0.789, 0.874)
# 「精炼」与消耗金币可能被 OCR 读成两个词，也可能连成一个「精炼80」。
REFINE_BUTTON_BOUNDS = (0.78, 0.90, 0.91, 0.97)
MAX_REFINABLE_SCORE = 23
# 装备背包筛选按钮与「装备筛选」弹窗内的固定相对坐标（只点「确认」，绝不点「保存」）。
FILTER_BUTTON_POINT = (0.8915, 0.0930)
FILTER_ENHANCE_9_POINT = (0.7136, 0.3270)
FILTER_SCORE_17_POINT = (0.6328, 0.4357)


def equipment_daily_cycle():
    return str(run_history.day_start_ts())


def equipment_step_done(step, cycle):
    record = run_history.default_store().stage(EQUIPMENT_DAILY_OWNER, step)
    return record.get("state") == "done" and record.get("scope") == cycle


def equipment_daily_done():
    cycle = equipment_daily_cycle()
    return all(equipment_step_done(step, cycle) for step in EQUIPMENT_STEPS)


def equipment_ready_for_season_pass() -> bool:
    """Require both confirmed operations, in order, from the same daily attempt."""
    store = run_history.default_store()
    dismantle = store.stage(EQUIPMENT_DAILY_OWNER, DISMANTLE_STEP)
    refine = store.stage(EQUIPMENT_DAILY_OWNER, REFINE_STEP)
    cycle = equipment_daily_cycle()
    if any(
        record.get("state") != "done" or record.get("scope") != cycle
        for record in (dismantle, refine)
    ):
        return False
    before, after = dismantle["evidence"], refine["evidence"]
    attempt = before.get("attempt")
    return bool(
        attempt
        and attempt == after.get("attempt")
        and before.get("inventory")
        and (after.get("clicked") or after.get("remaining") or after.get("before"))
        and dismantle.get("time", float("inf")) < refine.get("time", 0)
    )


class RefinementConflict(ValueError):
    """Incompatible numeric readings on the same refinement page."""


def refinement_value(label, readings):
    values = sorted({value for value in readings if value is not None})
    if len(values) > 1:
        raise RefinementConflict(f"{label}读数冲突：{values}")
    return values[0] if values else None


def badge_score_numbers(screen, bounds=(0, 0, 1, 1)):
    return {int(match[0]) for match, _ in screen.matches(r"[0-9]+", bounds)}


class EquipmentScreen:
    def __init__(self, frame, boxes):
        self.frame = frame
        height, width = frame.shape[:2]
        self.labels = [
            (
                normalize_ocr_text(box.name),
                (box.x + box.width / 2) / width,
                (box.y + box.height / 2) / height,
            )
            for box in boxes
            if box.width > 0 and box.height > 0
        ]

    def matches(self, pattern, bounds):
        left, top, right, bottom = bounds
        found = [
            (re.fullmatch(pattern, text), (x, y))
            for text, x, y in self.labels
            if left < x < right and top < y < bottom
        ]
        return [(match, point) for match, point in found if match]

    def find(self, pattern, bounds):
        matches = self.matches(pattern, bounds)
        return matches[0] if len(matches) == 1 else (None, None)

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
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        count, _, stats, centers = cv2.connectedComponentsWithStats((gray >= 162).astype(np.uint8))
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

    def cap_slider(self):
        minus, preset = self.row_control("金额上限", r"[-−]100[,，]?000", 0.41, 0.49, 0.025, 0.079)
        row = self.enhance_row("金额上限")
        if not minus:
            return None
        h, w = self.frame.shape[:2]
        y = round(row[1] * h)
        left = round((preset[0] - 0.025) * w)
        line = self.frame[y, left : round(0.665 * w), :3]
        bright = np.flatnonzero(np.min(line, axis=1) > 155)
        if len(bright) < 0.012 * w:
            return None
        # Drag the filled track's handle to its left stop. Read the amount again after release.
        return (
            (left + int(bright[-1]) - round(0.007 * w), y),
            (left + int(bright[0]) - round(0.008 * w), y),
        )

    def enhance_quote(self, count, cap):
        if (
            self.enhance_total != count
            or self.enhance_switch()[0] is not True
            or self.row_amount("单个目标强化值") != 1
            or self.row_amount("已选择装备", 0.016, 0.05) != count
            or not any("固定次数" in text for text, _, _ in self.labels)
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
        frame = cv2.resize(self.frame, (1920, 1080), interpolation=cv2.INTER_AREA)
        result = []
        for label, x, y in self.labels:
            if not (
                GRID_BOUNDS[0] < x < GRID_BOUNDS[2]
                and GRID_BOUNDS[1] < y < GRID_BOUNDS[3]
                and label.isascii()
                and label.isdecimal()
                and 6 <= int(label) <= MAX_REFINABLE_SCORE
            ):
                continue
            px, py = round(x * 1920), round(y * 1080)
            badge = frame[py - 19 : py + 19, px - 19 : px + 19].astype(np.int16)
            blue, green, red = badge.transpose(2, 0, 1)
            outline = (red - blue > 27) & (green - blue > 12) & (green > 119)
            if np.count_nonzero(outline) >= 22:
                result.append((int(label), (x - GEAR_BADGE_OFFSET[0], y - GEAR_BADGE_OFFSET[1])))
        return sorted(result)

    def gear_retry_images(self, point):
        """Snapshot the card artwork and surrounding grid before opening a detail."""
        x, y = point
        height, width = self.frame.shape[:2]
        images = []
        for dx, dy, size in ((0.018, 0.028, 32), (0.10, 0.18, 96)):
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

    def refinement_score_badges(self):
        height, width = self.frame.shape[:2]
        for left, top, right, bottom in REFINE_SCORE_BOUNDS:
            badge = self.frame[
                round(top * height) : round(bottom * height),
                round(left * width) : round(right * width),
            ]
            yield cv2.resize(badge, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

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
    """Require an equipment-type icon in the portrait slot and a clear lock slot."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cell_w, cell_h = GRID_CELL_SIZE
    x, y = point

    def crop(cx, cy, rx, ry):
        return gray[
            round((cy - ry) * height) : round((cy + ry) * height) + 1,
            round((cx - rx) * width) : round((cx + rx) * width) + 1,
        ]

    def icon(tile):
        if not tile.size:
            return None
        mask = (tile > np.median(tile) + 35).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, 4]))
        left, top, w, h, _ = stats[i]
        if not (0.26 < w / tile.shape[1] < 0.93 and 0.26 < h / tile.shape[0] < 0.93):
            return None
        return cv2.resize(
            (labels[top : top + h, left : left + w] == i).astype(np.float32), (20, 20)
        )

    lock = crop(x - 0.35 * cell_w, y - 0.08 * cell_h, 0.072 * cell_w, 0.095 * cell_h)
    if not lock.size or np.percentile(lock, 90) >= 100:
        return False
    badge = icon(crop(x - 0.34 * cell_w, y - 0.345 * cell_h, 0.117 * cell_w, 0.112 * cell_h))
    if badge is None:
        return False
    for cx, cy in CATEGORY_TAB_POINTS:
        reference = icon(crop(cx, cy, 0.21 * cell_w, 0.185 * cell_h))
        if reference is not None:
            overlap = np.minimum(reference, badge).sum() / np.maximum(reference, badge).sum()
            if overlap >= 0.70:
                return True
    return False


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
    scaled = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
    points = []
    for grade, source in grade_templates.items():
        if grades is not None and grade not in grades:
            continue
        template = _grade_mask(source, grade)
        height, width = template.shape
        for center in range(821, 1704, 126):
            left = center - 44
            rank_strip = _grade_mask(scaled[133:924, left : center + 30], grade)
            scores = cv2.matchTemplate(rank_strip, template, cv2.TM_CCORR_NORMED)
            while True:
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                if score < _DISMANTLE_GRADE_THRESHOLDS[grade]:
                    break
                badge_x = left + x + width / 2
                badge_y = 133 + y + height / 2
                points.append(((badge_x - 40) / 1920, (badge_y + 44) / 1080))
                scores[max(0, y - height) : y + height, :] = 0
    return sorted(points, key=lambda point: (-round(point[1] / 0.006), -point[0]))


def dismantle_check_point(frame):
    """Require the green check mark on the selection toolbar."""
    scaled = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
    patch = scaled[985:1030, 1735:1805].astype(np.int16)
    blue, green, red = patch.transpose(2, 0, 1)
    mark = (green - red > 19) & (green - blue > 19) & (green > 45)
    y, x = np.where(mark)
    if len(x) < 32 or np.ptp(x) < 12 or np.ptp(y) < 7:
        return None
    return (1735 + float(x.mean())) / 1920, (985 + float(y.mean())) / 1080
