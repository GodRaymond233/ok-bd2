"""PC recipe and enhancement controls for a single batch of N mercenary swords."""

import re
from dataclasses import dataclass

from src.tasks.equipment_daily import EquipmentScreen
from src.utils.vision_models import TemplateSpec

SWORD = TemplateSpec(
    name="craft_mercenary_sword", file_name="craft_mercenary_sword.png",
    relative_roi=(.37, .09, .92, .99), default_threshold=.83, scale_ratios=(.98, 1., 1.02),
)
GOLD_BY_LEVEL = (0, 15, 35, 60, 93, 135, 203, 290, 402, 608)
LEVEL = (.30, .32, .37, .38)
COUNT = (.30, .545, .39, .581)
QUOTE = (.31, .581, .425, .619)
INTEGER = r"(?:\d{1,3}(?:[,，]\d{3})+|\d+)"


def amount(text):
    return int(re.sub("[,，]", "", text))


@dataclass(frozen=True)
class Settings:
    level: int
    count: int
    total: int
    quote: int
    gold: int
    tonic: int
    materials: tuple[int, int]

    def affordable(self, level, count, budget, reserve):
        return (
            (self.level, self.count, self.total) == (level, count, count)
            and self.quote == GOLD_BY_LEVEL[level] * count
            and self.quote <= min(budget, self.gold - reserve)
            and min(self.tonic, *self.materials) >= 3 * count
        )


class CraftScreen(EquipmentScreen):
    @property
    def entry(self):
        if (not self.equipment_grid_visible or self.selected_items is not None or self.detail_close
                or self.dismantle_reward or self.enhance_row("强化设置") or self.contains("取消")):
            return None
        _, point = self.find("装备制作", (.58, .89, .72, .98))
        return point if point and self._light_button(point) else None

    @property
    def recipe_list(self):
        return (self.contains("装备制作", (.11, .01, .31, .08))
                and not self.materials and not self.contains("制作", (.65, .88, .88, .99))
                and not self.contains("强化设置") and not self.contains("强化结果")
                and not self.contains("取消") and not self.contains("制作中"))

    @property
    def sword(self):
        row = self.labels_in((.105, .071, .30, .114))
        name = "".join(t for t, _, _ in sorted(row, key=lambda item: item[1]))
        return bool(re.fullmatch(r"n级?佣兵剑[?？ⓘ®0]?", name))

    def number(self, bounds):
        match, _ = self.find(INTEGER, bounds)
        return amount(match[0]) if match else None

    @property
    def materials(self):
        matches = self.matches(rf"({INTEGER})/3", (.11, .70, .24, .77))
        if len(matches) != 2:
            return None
        left, right = sorted(matches, key=lambda match: match[1][0])
        if not (.12 < left[1][0] < .17 < right[1][0] < .23
                and abs(left[1][1] - right[1][1]) < .012):
            return None
        return amount(left[0][1]), amount(right[0][1])

    @property
    def detail(self):
        if (not self.sword or self.dialog or self.contains("强化结果") or self.contains("取消")
                or not self.contains("装备制作", (.11, .01, .31, .08))):
            return None
        return self.find("强化设置", (.52, .90, .66, .98))[1]

    @property
    def open_settings(self):
        point = self.detail
        return point if point and self._light_button(point) else None

    @property
    def dialog(self):
        return self.find(r"强化设置[?？ⓘ®0]?", (.29, .20, .43, .27))[1]

    @property
    def cancel(self):
        return self.find("取消", (.395, .71, .49, .82))[1]

    @property
    def submit(self):
        _, point = self.find("强化", (.502, .738, .59, .792))
        if (point and self.cancel and abs(self.cancel[1] - point[1]) < .016
                and self._light_button(point)):
            return point
        return None

    @property
    def balances(self):
        return self.number((.76, .032, .855, .077)), self.number((.865, .032, .95, .077))

    def enhance_row(self, label):
        # 旁边的帮助图标偶尔与开关标签合成一个 OCR 框。
        if label == "自动分解":
            label = r"自动分解[?？ⓘ®0]?"
        return super().enhance_row(label)

    def controls(self):
        if not (self.sword and self.dialog and self.cancel) or self.contains("强化结果"):
            return None
        enabled, _ = self.enhance_switch()
        if enabled is False:
            return False, None, None
        if not enabled or not self.find(r"装备制作数量|制作装备数量", (.30, .50, .44, .545))[0]:
            return None
        level, count = self.number(LEVEL), self.number(COUNT)
        if level and count and level <= 9 and count <= 2000:
            return True, level, count
        return None

    def settings(self):
        controls = self.controls()
        if not controls or not controls[0] or not self.submit:
            return None
        total, _ = self.find(rf"总计({INTEGER})件装备(?:[，,].*)?", (.30, .25, .64, .302))
        quote = self.number(QUOTE)
        gold, tonic = self.balances
        if total and quote and gold and tonic and self.materials:
            return Settings(*controls[1:], amount(total[1]), quote, gold, tonic, self.materials)
        return None
