"""OCR and switch readback for the two Mirror Wars auto-battle layouts."""

import cv2
import numpy as np

from src.tasks.daily_settlement_vision import SettlementScreen
from src.utils.ocr_utils import normalize_ocr_text

FREE = "仅使用免费鲜血鸡尾酒"
SKIP = "自动跳过战斗"
BACKGROUND = "后台模式"
START_BUTTON = r"(?:(\d{1,2})倍)?(?:战斗开始|开始战斗)(?:[^\d]{0,2}(\d{1,4}))?"
SWITCH_LABEL_X_RANGE = (0.29, 0.66)
SWITCH_LABEL_Y_RANGE = (0.21, 0.50)
SWITCH_TRACK_LEFT_MIN = 0.60
SWITCH_TRACK_RIGHT = 0.705
SWITCH_TRACK_Y_PADDING = (0.021, 0.025)
SWITCH_KNOB_MIN_CHANNEL = 147
SWITCH_KNOB_MAX_SPREAD = 55
SWITCH_KNOB_HEIGHT_RATIO_RANGE = (0.014, 0.026)
SWITCH_KNOB_ASPECT_RANGE = (0.75, 1.3)
SWITCH_KNOB_FILL_RANGE = (0.57, 1)
SWITCH_TRACK_OFFSET_RATIO = 0.83
SWITCH_TRACK_RADIUS_RATIO = 0.17
SWITCH_GOLD_MIN_R = 145
SWITCH_GOLD_MIN_G = 103
SWITCH_GOLD_MAX_B = 95
SWITCH_DARK_MAX_CHANNEL = 49
SWITCH_DARK_BG_GAP = 4
LEGACY_AUTO_BATTLE_TITLE_ROI = (0.46, 0.21, 0.54, 0.29)
LEGACY_FREE_SWITCH_ROI = (0.29, 0.35, 0.50, 0.43)
LEGACY_SKIP_SWITCH_ROI = (0.29, 0.44, 0.50, 0.51)
BATTLE_COUNT_ROI = (0.40, 0.61, 0.60, 0.69)


class BattleMenu(SettlementScreen):
    def switch(self, label):
        if self.frame.ndim != 3 or self.frame.shape[2] < 3:
            return None
        anchors = [
            box
            for box in self.boxes
            if normalize_ocr_text(box.name) == label
            and SWITCH_LABEL_X_RANGE[0] < box.x / self.width < SWITCH_LABEL_X_RANGE[1]
            and SWITCH_LABEL_Y_RANGE[0] < box.y / self.height < SWITCH_LABEL_Y_RANGE[1]
        ]
        if len(anchors) != 1:
            return None
        box = anchors[0]
        y = (box.y + box.height / 2) / self.height
        left = max(int(SWITCH_TRACK_LEFT_MIN * self.width), box.x + box.width)
        top = int((y - SWITCH_TRACK_Y_PADDING[0]) * self.height)
        region = self.frame[
            top : int((y + SWITCH_TRACK_Y_PADDING[1]) * self.height),
            left : int(SWITCH_TRACK_RIGHT * self.width),
            :3,
        ]
        if region.size == 0:
            return None
        pixels = region.astype(np.int16)
        neutral = (
            (pixels.min(axis=2) > SWITCH_KNOB_MIN_CHANNEL)
            & (np.ptp(pixels, axis=2) < SWITCH_KNOB_MAX_SPREAD)
        )
        _, _, stats, centers = cv2.connectedComponentsWithStats(neutral.astype(np.uint8))
        controls = []
        for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
            if not (
                SWITCH_KNOB_HEIGHT_RATIO_RANGE[0]
                <= h / self.height
                <= SWITCH_KNOB_HEIGHT_RATIO_RANGE[1]
                and SWITCH_KNOB_ASPECT_RANGE[0] < w / h < SWITCH_KNOB_ASPECT_RANGE[1]
                and SWITCH_KNOB_FILL_RANGE[0] < area / (w * h) <= SWITCH_KNOB_FILL_RANGE[1]
            ):
                continue
            # The knob sits on the right of a gold track or the left of a dark track.
            for enabled, direction in ((True, -1), (False, 1)):
                px, py = round(cx + direction * w * SWITCH_TRACK_OFFSET_RATIO), round(cy)
                radius = max(1, round(w * SWITCH_TRACK_RADIUS_RATIO))
                if not (
                    radius <= px < region.shape[1] - radius
                    and radius <= py < region.shape[0] - radius
                ):
                    continue
                b, g, r = np.median(
                    region[py - radius : py + radius + 1, px - radius : px + radius + 1],
                    axis=(0, 1),
                )
                gold = (
                    r > SWITCH_GOLD_MIN_R
                    and g > SWITCH_GOLD_MIN_G
                    and b < SWITCH_GOLD_MAX_B
                    and r > g > b
                )
                dark = (
                    max(r, g, b) < SWITCH_DARK_MAX_CHANNEL
                    and np.median(region[:, -3:]) - np.median([r, g, b]) > SWITCH_DARK_BG_GAP
                )
                if (enabled and gold) or (not enabled and dark):
                    controls.append(
                        (enabled, ((left + (cx + px) / 2) / self.width, (top + cy) / self.height))
                    )
                    if enabled:
                        break
        return controls[0] if len(controls) == 1 else None

    def background(self):
        control = self.switch(BACKGROUND)
        if control:
            return control
        # On the old layout the title is centered and the free switch is below it.
        if (
            self.find("自动战斗", LEGACY_AUTO_BATTLE_TITLE_ROI)[1]
            and self.find(FREE, LEGACY_FREE_SWITCH_ROI)[1]
            and self.find(SKIP, LEGACY_SKIP_SWITCH_ROI)[1]
            and not self.contains(BACKGROUND)
        ):
            return False, None
        return None

    @property
    def count(self):
        match, _ = self.find(r"自动战斗(\d{1,4})次", BATTLE_COUNT_ROI)
        return int(match[1]) if match else None

    def start_point(self, multiplier):
        match, point = self.find(START_BUTTON, (0.46, 0.71, 0.63, 0.80))
        if not match or any(int(n) != multiplier for n in match.groups() if n is not None):
            return None
        if not self.find(rf"☆?{multiplier}倍", (0.63, 0.29, 0.69, 0.35))[1]:
            return None
        return point

    def free_balance(self):
        match, _ = self.find(
            r"(\d{1,2})[/／]40(?:[|丨]?\+[\d.,]+[km]?)?", (0.80, 0.02, 0.95, 0.075)
        )
        return int(match[1]) if match else None

    def controls_match(self, free_only, background):
        free, bg = self.switch(FREE), self.background()
        return bool(
            free
            and free[0] == free_only
            and bg
            and bg[0] == background
            and (self.find(SKIP, (0.29, 0.35, 0.5, 0.51))[1] if background else self.switch(SKIP))
        )


def is_pvp_formation(view):
    return all(
        view.find(pattern, bounds)[1]
        for pattern, bounds in (
            (r".*胜利分.*", (0.06, 0.03, 0.32, 0.10)),
            ("阵形设置", (0.04, 0.83, 0.2, 0.95)),
            ("自动战斗", (0.73, 0.84, 0.84, 0.97)),
            ("battle", (0.85, 0.84, 0.97, 0.97)),
        )
    ) and not any(
        view.contains(word) for word in ("设置鲜血鸡尾酒消耗量", FREE, "战斗开始", "取消")
    )
