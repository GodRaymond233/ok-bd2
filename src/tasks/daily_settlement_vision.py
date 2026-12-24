"""Screen reading and pure decisions for the 每日结算 (daily settlement) task.

2026-12-03 的版本把主页「经营管理」换成了「每日结算」：米饭、火把、餐馆营业额、
任务奖励和常客圣石都收进同一个页面，右下角「一键进行」一次执行。这个模块只做
读屏和纯决策，不点击、不依赖 UI 状态，方便离线单测和实机校准。

证据来源：docs/handoff/daily_settlement 里的实机截图（宽度 1024 的缩放图），
所有位置都是相对整帧的比例，因此 1920x1080 / 2560x1440 通用。
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from src.utils.ocr_utils import normalize_ocr_text
from src.utils.top_banner import top_banner_present

REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080

# 主页左列第二行第一格：旧版「经营管理」，现在就是「每日结算」。
SETTLEMENT_ENTRY_REFERENCE_POINT = (165, 260)
BACK_POINT = (0.09, 0.046)
TITLE_ROI = (0.07, 0.005, 0.26, 0.065)
TOP_BAR_ROI = (0.45, 0.018, 0.90, 0.072)
ROW_LABEL_ROI = (0.09, 0.09, 0.38, 0.90)

ROW_HUNT = "狩猎场"
ROW_GOBLIN = "哥布林遗迹"
ROW_SLIME = "史莱姆王国"
ROW_STONE = "圣石洞穴"
RICE_ROWS = (ROW_HUNT, ROW_GOBLIN, ROW_SLIME)
DOUBLE_ROWS = (ROW_GOBLIN, ROW_SLIME)

MAX_X = 0.835
MIN_X = 0.554
PLUS_TEN_X = 0.75
PLUS_X = 0.876
COUNT_X = (0.665, 0.728)
ACTION_OFFSET_Y = 0.042

STONE_ORDER = ("火", "水", "风", "光", "暗")
STONE_CAVES = {
    "火": "火之洞穴",
    "水": "水之洞穴",
    "风": "风之洞穴",
    "光": "光明洞穴",
    "暗": "黑暗洞穴",
}
STONE_LEAST = "数量最少的属性"
STONE_OFF = "不打圣石洞穴"

HUNT_ROWS = (*RICE_ROWS, ROW_STONE)
KEEP_DIFFICULTY = "保持游戏当前"
HIGHEST = "最高已解锁"
KEEP_STAGE = "保持当前选择"
STONE_DIFFICULTIES = ("极难", "困难", "中游")
LOCK_PHRASE = "消灭该难度的首领后即可进行"
LOCK_KEYWORD = "消灭该难度"

# 圣石设置弹窗右上角五个固定库存槽，依次为火、水、风、光、暗。
STONE_STOCK_ROI = (0.881, 0.068, 0.95, 0.272)
STONE_STOCK_FIRST_Y = 0.093
STONE_STOCK_ROW_GAP = 0.039
STONE_STOCK_Y_TOLERANCE = 0.014
STONE_STOCK_MIN_PIXEL_VALUE = 110
STONE_MAX_AMOUNT = 2_000_000

REWARD_KEYWORDS = ("REWARD", "点击画面即可返回", "获得")
SETTLEMENT_KEYWORD = "一键进行"
TITLE_KEYWORD = "每日结算"

_AMOUNT_RE = re.compile(r"^([0-9][0-9,]*)$")
_PAIR_RE = re.compile(r"^([0-9][0-9,]*)/([0-9][0-9,]*)$")
# 顶部资源栏的「当前/上限」：上限随版本/活动变化（180/60、90/120…），不写死取值，
# 只排除截断或粘连造成的不可能分母（0/0、180/1、180/1806）。
_TOP_BAR_PAIR_RE = re.compile(r"([0-9][0-9,.]*)/([0-9][0-9,.]*)")
_FREE_CAP_RANGE = range(30, 1000)
_COUNT_RE = re.compile(r"^([0-9]+|o)(?:次|회|回)$")
# 「10次」在缩放帧里常被读成「105」：次字右半像 5，粘在数字后面。
_COUNT_MERGED_RE = re.compile(r"^([0-9]+)5$")
_DIGITS_RE = re.compile(r"^([0-9]+)$")


def parse_amount(text) -> int | None:
    """Read a plain resource count such as ``3,797``."""
    match = _AMOUNT_RE.fullmatch(normalize_ocr_text(text))
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def free_resource_pairs(text: str) -> list[tuple[int, int]]:
    """Return ``(当前值, 起始位置)`` for each plausible ``当前/上限`` pair, left to right."""
    return [
        (int(re.sub(r"[,.]", "", match[1])), match.start())
        for match in _TOP_BAR_PAIR_RE.finditer(text)
        if int(re.sub(r"[,.]", "", match[2])) in _FREE_CAP_RANGE
    ]


def clean_sublabel(text: str) -> str:
    """Compare stage names independently of OCR punctuation and list numbering."""
    return re.sub(r"^\d+", "", "".join(char for char in text if char.isalnum()))


def parse_balance_pair(text) -> tuple[int, int] | None:
    """Read a ``当前/上限`` resource pair such as ``0/180``."""
    match = _PAIR_RE.fullmatch(normalize_ocr_text(text))
    if not match:
        return None
    return (
        int(match.group(1).replace(",", "")),
        int(match.group(2).replace(",", "")),
    )


def parse_count(text) -> int | None:
    """Read a row count; the submission also checks it against the footer cost."""
    normalized = normalize_ocr_text(text)
    match = _COUNT_RE.fullmatch(normalized)
    if match:
        return int(match.group(1).replace("o", "0"))
    match = _COUNT_MERGED_RE.fullmatch(normalized)
    if match and int(match.group(1)) % 10 == 0:
        return int(match.group(1))
    match = _DIGITS_RE.fullmatch(normalized)
    if match:
        return int(match.group(1))
    return None


def row_name_matches(text, name: str) -> bool:
    """True for a row title, False for its ``哥布林遗迹·极难`` sub-label.

    实机 OCR 会把行标题前面的小图标读成字（例如「狩猎场」读成「风狩猎场」），
    所以允许名字出现在开头附近，但用「·」排除下面那行副标题。
    """
    normalized = normalize_ocr_text(text)
    index = normalized.find(name)
    return (
        0 <= index <= 2
        and not any(level in normalized for level in STONE_DIFFICULTIES)
        and "设置" not in normalized
        and len(normalized) <= len(name) + 4
    )


def pick_rice_row(strategy: str, double_rows, preferred: str) -> str | None:
    """Choose which rice row gets MAX; ``None`` means leave rice alone."""
    if strategy == "不动米饭":
        return None
    if strategy == "狩猎场 MAX":
        return ROW_HUNT
    if strategy == "哥布林遗迹 MAX":
        return ROW_GOBLIN
    if strategy == "史莱姆王国 MAX":
        return ROW_SLIME
    preferred = preferred if preferred in DOUBLE_ROWS else ROW_GOBLIN
    order = (preferred, *(row for row in DOUBLE_ROWS if row != preferred))
    for row in order:
        if row in double_rows:
            return row
    # 没有双倍角标时回到狩猎场：不花在活动图上，行为可预期。
    return ROW_HUNT


def choose_least_stone(stock) -> str | None:
    if not stock or any(element not in stock for element in STONE_ORDER):
        return None
    return min(STONE_ORDER, key=lambda element: stock[element])


def stone_target(strategy: str, stock) -> str | None:
    """Resolve the configured stone strategy to one of 火/水/风/光/暗."""
    if strategy == STONE_OFF:
        return None
    if strategy == STONE_LEAST:
        return choose_least_stone(stock)
    if strategy in STONE_ORDER:
        return strategy
    return None


def mask_dim_stone_stock_backdrop(image):
    """Zero out dimmed modal-backdrop pixels before OCRing bright HUD numbers.

    圣石库存胶囊位于弹窗暗色遮罩之上，数字为亮白色（峰值约 255）；
    右侧可能透出被压暗的背景双倍角标（如 +100%，峰值约 60）。在 4K 原图
    不缩放时 OCR 会把背景角标误读成多余数字，触发同槽位重复拒收。
    """
    if image is None or getattr(image, "size", 0) == 0:
        return image
    masked = image.copy()
    if masked.ndim == 2:
        masked[masked < STONE_STOCK_MIN_PIXEL_VALUE] = 0
    else:
        masked[masked[:, :, :3].max(axis=2) < STONE_STOCK_MIN_PIXEL_VALUE] = 0
    return masked


def parse_stone_stock(boxes, width: int, height: int):
    """Require a unique quantity in each of the five cave inventory slots."""
    left, top, right, bottom = STONE_STOCK_ROI
    counts = {}
    for box in boxes:
        x = (box.x + box.width / 2) / width
        y = (box.y + box.height / 2) / height
        if not (left <= x <= right and top <= y <= bottom):
            continue
        row = round((y - STONE_STOCK_FIRST_Y) / STONE_STOCK_ROW_GAP)
        if not 0 <= row < len(STONE_ORDER):
            continue
        if abs(y - (STONE_STOCK_FIRST_Y + row * STONE_STOCK_ROW_GAP)) > STONE_STOCK_Y_TOLERANCE:
            continue
        amount = parse_amount(getattr(box, "name", ""))
        element = STONE_ORDER[row]
        if amount is None or amount > STONE_MAX_AMOUNT or element in counts:
            return None
        counts[element] = amount
    return counts if len(counts) == len(STONE_ORDER) else None


def region(frame, left, top, right, bottom):
    h, w = frame.shape[:2]
    return frame[round(top * h) : round(bottom * h), round(left * w) : round(right * w), :3]


def double_badge_present(frame, row_y):
    if row_y - 0.04 < 0.09:
        return None
    hsv = cv2.cvtColor(region(frame, 0.122, row_y - 0.035, 0.142, row_y - 0.008), cv2.COLOR_BGR2HSV)
    return bool(cv2.inRange(hsv, (5, 70, 50), (40, 255, 255)).mean() >= 0.20 * 255)


def menu_icon_point(frame, title_y):
    roi = region(frame, 0.345, title_y + 0.015, 0.375, title_y + 0.065)
    if not roi.size:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bright = gray > np.median(gray) + 45
    ys = np.flatnonzero(bright.mean(axis=1) >= 0.30)
    runs = np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)
    if len(runs) != 3:
        return None
    gaps = np.diff([run.mean() for run in runs]) / frame.shape[0]
    if not np.all((0.004 <= gaps) & (gaps <= 0.011)):
        return None
    _, xs = np.where(bright[ys])
    return (0.345 + xs.mean() / frame.shape[1], title_y + 0.015 + ys.mean() / frame.shape[0])


class SettlementScreen:
    """One OCR pass over the settlement page or the stone-cave modal."""

    def __init__(self, frame, boxes):
        self.frame = frame
        height, width = frame.shape[:2]
        self.width = width
        self.height = height
        self.boxes = list(boxes)
        self.labels = []
        buttons = []
        for box in self.boxes:
            name = getattr(box, "name", "") or ""
            if not name.strip() or getattr(box, "width", 0) <= 0:
                continue
            text = normalize_ocr_text(name)
            x = (box.x + box.width / 2) / width
            y = (box.y + box.height / 2) / height
            self.labels.append((text, x, y))
            if text in ("一键进行", "键进行", "-键进行") and 0.70 < x < 0.96 and 0.90 < y < 0.99:
                buttons.append(box)
        self.button_box = buttons[0] if len(buttons) == 1 else None

    @property
    def text(self) -> str:
        return " ".join(text for text, _, _ in self.labels)

    def labels_in(self, bounds):
        left, top, right, bottom = bounds
        return [(text, x, y) for text, x, y in self.labels if left < x < right and top < y < bottom]

    def find(self, pattern, bounds):
        """Return the unique match inside bounds; ambiguous reads stay unconfirmed."""
        matches = []
        for text, x, y in self.labels_in(bounds):
            match = re.fullmatch(pattern, text)
            if match:
                matches.append((match, (x, y)))
        return matches[0] if len(matches) == 1 else (None, None)

    def contains(self, keyword: str, bounds=None) -> bool:
        entries = self.labels if bounds is None else self.labels_in(bounds)
        return any(normalize_ocr_text(keyword) in text for text, _, _ in entries)

    @property
    def settlement_page(self) -> bool:
        return (
            self.contains(TITLE_KEYWORD, TITLE_ROI)
            and self.button is not None
            and not self.contains("正在进行每日结算")
            and not self.contains("reward")
            and not self.contains("点击画面即可返回")
            and not self.contains("取消")
            and not self.modal_page
        )

    @property
    def button(self):
        box = self.button_box
        if box is not None:
            return (box.x + box.width / 2) / self.width, (box.y + box.height / 2) / self.height
        return None

    @property
    def button_enabled(self):
        if not self.button:
            return None
        x, y = self.button
        fill = region(self.frame, x - 0.015, y + 0.011, x + 0.015, y + 0.017)
        level = float(np.median(fill))
        return True if level >= 150 else False if 55 <= level <= 110 else None

    @property
    def paid(self):
        return any(word in self.text for word in ("购买", "钻石", "付费", "花费"))

    def row(self, name):
        hits = [
            (x, y) for text, x, y in self.labels_in(ROW_LABEL_ROI) if row_name_matches(text, name)
        ]
        return hits[0] if len(hits) == 1 else None

    def row_state(self, name):
        row = self.row(name)
        if row is None:
            return "missing"
        y = row[1]
        if any(
            "可解锁" in text or "可解鎖" in text
            for text, _, _ in self.labels_in((0.13, y, 0.94, y + 0.08))
        ):
            return "locked"
        if self.contains("完成", (0.89, y - 0.015, 0.95, y + 0.065)):
            return "done"
        # A zero-cost active button is also grey. A finished row dims the title
        # as well and has a light checkmark above the dark button text.
        title = region(self.frame, 0.135, y - 0.018, 0.211, y + 0.019)
        check = region(self.frame, 0.899, y - 0.016, 0.937, y + 0.014)
        fill = region(self.frame, 0.90, y + 0.026, 0.937, y + 0.052)
        if (
            self.settlement_page
            and 65 < np.percentile(title, 95) < 100
            and np.percentile(check, 95) > 125
            and np.median(fill) < 55
        ):
            return "done"
        return "active"

    def menu(self, name):
        row = self.row(name)
        if row and self.row_state(name) == "active":
            return menu_icon_point(self.frame, row[1])
        return None

    def row_action_point(self, name, x):
        if not self.settlement_page or self.row_state(name) != "active":
            return None
        y = self.row(name)[1]
        if x == PLUS_X:
            # The single-increment button sits above the MAX segment.
            if self.find("max", (0.80, y + 0.015, 0.87, y + 0.068))[1]:
                return x, y
            return None
        label = {MAX_X: "max", MIN_X: "min", PLUS_TEN_X: r"\+10"}[x]
        return self.find(label, (x - 0.03, y + 0.012, x + 0.03, y + 0.07))[1]

    def row_count(self, name: str):
        row = self.row(name)
        if row is None:
            return None
        bounds = (
            COUNT_X[0],
            row[1] - 0.028,
            COUNT_X[1],
            row[1] + 0.030,
        )
        counts = {
            count
            for text, _, _ in self.labels_in(bounds)
            if (count := parse_count(text)) is not None
        }
        return counts.pop() if len(counts) == 1 else None

    def row_sublabel(self, name: str) -> str:
        row = self.row(name)
        if row is None:
            return ""
        bounds = (0.09, row[1] + 0.020, 0.30, row[1] + 0.060)
        return " ".join(text for text, _, _ in self.labels_in(bounds))

    def row_card_cost(self, name: str) -> int | None:
        row = self.row(name)
        if not row:
            return None
        y = row[1]
        # OCR can attach a glyph from the resource icon (e.g. "à6") to the price.
        amounts = {int(match[1].replace(",", ""))
                   for text, _, _ in self.labels_in((.895, y - .020, .948, y + .035))
                   if (match := re.fullmatch(r"[^\d+%\-]{0,2}([0-9][0-9,]*)", text))
                   and int(match[1].replace(",", "")) > 0}
        return amounts.pop() if len(amounts) == 1 else None

    def _top_bar_labels(self):
        # 同一框内的两组余额用空格分隔，整页文字归一化会把分母和下一组分子粘在一起。
        left, top, right, bottom = TOP_BAR_ROI
        labels = []
        for box in self.boxes:
            x = (box.x + box.width / 2) / self.width
            y = (box.y + box.height / 2) / self.height
            if left < x < right and top < y < bottom:
                text = re.sub(r"\s*/\s*", "/", box.name.replace("／", "/"))
                labels.append((text, x))
        return sorted(labels, key=lambda label: label[1])

    def resource_balances(self):
        if top_banner_present(self.frame) or self.modal_page:
            return None
        labels = self._top_bar_labels()
        pairs = []
        base = []
        for text, x in labels:
            for current, start in free_resource_pairs(text):
                # OCR may merge the medicine count with the rice capsule.
                if start and not pairs:
                    number = parse_amount(text[:start].replace(".", ","))
                    if number is not None:
                        base.append(number)
                # 当前值可以高于上限（如 210/180），不拿上限限制当前值。
                pairs.append((current, x))
        if len(pairs) != 2:
            return None
        # 资源栏从左到右固定是 米饭、火把；按位置认，不按上限认。
        rice, torch = pairs
        for text, x in labels:
            if x < rice[1] and "/" not in text and ":" not in text:
                number = parse_amount(text.replace(".", ","))
                if number is not None:
                    base.append(number)
        result = {"rice": rice[0], "torch": torch[0]}
        if len(base) == 1:
            result["base"] = base[0]
        return result

    def balances(self):
        values = self.resource_balances()
        return (values["rice"], values["torch"]) if values is not None else None

    def torch_balance(self):
        pairs = [
            current
            for text, _ in self._top_bar_labels()
            for current, _ in free_resource_pairs(text)
        ]
        return pairs[1] if len(pairs) == 2 else None

    _MODAL_TITLE_ROI = (0.38, 0.18, 0.62, 0.48)
    _MODAL_TITLE_SEP = r"[·•・.。,，、:：\-]?"

    def _modal_title_point(self, name: str):
        # 弹窗标题如「圣石洞穴 设置」中间空格偶发被 OCR 读成间隔点「圣石洞穴·设置」。
        return self.find(
            f"{re.escape(name)}{self._MODAL_TITLE_SEP}设置", self._MODAL_TITLE_ROI
        )[1]

    @property
    def modal_name(self):
        for name in HUNT_ROWS:
            if self._modal_title_point(name):
                return name
        return None

    @property
    def modal_page(self):
        return self.modal_name is not None

    def modal_tab(self, difficulty):
        name = self.modal_name
        title = self._modal_title_point(name) if name else None
        if not title:
            return None, None
        return self.find(difficulty, (0.40, title[1] + 0.02, 0.69, title[1] + 0.10))

    def selected_tab(self):
        selected = []
        for level in STONE_DIFFICULTIES:
            _, point = self.modal_tab(level)
            if point:
                x, y = point
                fill = region(self.frame, x - 0.034, y - 0.014, x - 0.016, y + 0.014)
                b, _, r = np.median(fill, axis=(0, 1))
                if b - r > 22:
                    selected.append(level)
        return selected[0] if len(selected) == 1 else None

    def modal_buttons(self):
        if not self.modal_page:
            return None
        _, cancel = self.find("取消", (0.36, 0.53, 0.49, 0.80))
        _, confirm = self.find("确认", (0.51, 0.53, 0.65, 0.80))
        return (
            (cancel, confirm)
            if cancel and confirm and abs(cancel[1] - confirm[1]) < 0.015
            else None
        )

    def confirm_enabled(self):
        pair = self.modal_buttons()
        if not pair:
            return False
        x, y = pair[1]
        return np.median(region(self.frame, x + 0.02, y - 0.008, x + 0.035, y + 0.008)) > 140

    def choices(self):
        pattern = (r"\d+[.、．,，·]?.+" if self.modal_name == ROW_HUNT
                   else "|".join(STONE_CAVES.values()))
        return [
            (text, (x, y))
            for text, x, y in self.labels_in((0.32, 0.35, 0.425, 0.71))
            if re.fullmatch(pattern, text)
        ]

    def radio_selected(self, y):
        return np.median(region(self.frame, 0.319, y - 0.003, 0.323, y + 0.003)) >= 155

    def lock_at(self, y):
        return any(
            "首领" in text or "消灭该难度" in text
            for text, _, _ in self.labels_in((0.45, y - 0.027, 0.70, y + 0.027))
        )

    def modal_resource(self):
        """Read the unobscured foreground free/reserve pair, including merged OCR boxes."""
        row = self.modal_name
        if not row:
            return None
        value = "".join(
            text
            for text, _, _ in sorted(
                self.labels_in((0.835, 0.025, 0.94, 0.065)), key=lambda item: item[1]
            )
        )
        m = re.fullmatch(r"(\d+)/(\d+)[|丨]?[+]([\d,]+(?:\.\d+)?[km]?)", value)
        if not m or int(m[2]) not in _FREE_CAP_RANGE:
            return None
        reserve = m[3].replace(",", "")
        factor = {"k": 1000, "m": 1000000}.get(reserve[-1], 1)
        return int(m[1]), round(float(reserve.rstrip("km")) * factor)

    @property
    def reward_dismiss(self):
        if self.contains("reward", (0.3, 0.15, 0.7, 0.45)):
            return self.find("点击画面即可返回[。.!！]?", (0.30, 0.80, 0.70, 0.98))[1]
        return None
