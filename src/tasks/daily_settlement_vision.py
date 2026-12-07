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

REFERENCE_WIDTH = 1920
REFERENCE_HEIGHT = 1080

# 主页左列第二行第一格：旧版「经营管理」，现在就是「每日结算」。
SETTLEMENT_ENTRY_REFERENCE_POINT = (165, 260)
BACK_POINT = (0.043, 0.028)
ONE_CLICK_POINT = (0.843, 0.949)
# 奖励弹窗写着「点击画面即可返回」，点画面下半部的空白处。
REWARD_DISMISS_POINT = (0.5, 0.86)

TITLE_ROI = (0.07, 0.005, 0.26, 0.065)
TOP_BAR_ROI = (0.60, 0.005, 0.99, 0.065)
ROW_LABEL_ROI = (0.09, 0.05, 0.38, 0.56)

ROW_HUNT = "狩猎场"
ROW_GOBLIN = "哥布林遗迹"
ROW_SLIME = "史莱姆王国"
ROW_STONE = "圣石洞穴"
RICE_ROWS = (ROW_HUNT, ROW_GOBLIN, ROW_SLIME)
DOUBLE_ROWS = (ROW_GOBLIN, ROW_SLIME)

# 行内按钮的横向位置来自截图量测；MAX 在 0.835，MIN 在 0.554，≡ 在 0.342。
MAX_X = 0.835
MIN_X = 0.554
SETTINGS_X = 0.342
COUNT_X = (0.665, 0.728)
# 次数行比行标题低约 0.042 帧高；MIN/MAX 胶囊按钮比左侧设置条略低，
# 点到按钮下半区（+0.050）才能稳定命中；次数文本与标题同一水平线。
ACTION_OFFSET_Y = 0.042
COUNT_ACTION_OFFSET_Y = 0.050
COUNT_OFFSET_Y = 0.002
SUBLABEL_OFFSET_Y = 0.041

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

MODAL_TITLE_ROI = (0.36, 0.22, 0.64, 0.29)
MODAL_TABS_ROI = (0.40, 0.27, 0.68, 0.34)
MODAL_LIST_ROI = (0.29, 0.35, 0.71, 0.74)
MODAL_CANCEL_POINT = (0.428, 0.761)
MODAL_CONFIRM_POINT = (0.547, 0.761)
MODAL_CONFIRM_FILL_ROI = (0.535, 0.747, 0.560, 0.756)
MODAL_CAVE_NAME_ROI = (0.30, 0.35, 0.43, 0.715)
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
_COUNT_RE = re.compile(r"^([0-9]+)次$")
# 「10次」在缩放帧里常被读成「105」：次字右半像 5，粘在数字后面。
_COUNT_MERGED_RE = re.compile(r"^([0-9]+)5$")
_DIGITS_RE = re.compile(r"^([0-9]+)$")


def parse_amount(text) -> int | None:
    """Read a plain resource count such as ``3,797``."""
    match = _AMOUNT_RE.fullmatch(normalize_ocr_text(text))
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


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
    """Read the ``N次`` count that sits on each rice/torch row.

    次数由 MIN / ±10 / MAX 设置，都是 10 的倍数；所以「105」这种以 5 收尾的
    读法按「10次」处理，而真正的 105 次不会出现。
    """
    normalized = normalize_ocr_text(text)
    match = _COUNT_RE.fullmatch(normalized)
    if match:
        return int(match.group(1))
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
        and "·" not in normalized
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


def stone_cave_identity(label: object) -> tuple[str, str] | None:
    text = normalize_ocr_text(label, alnum_only=True)
    elements = [element for element in STONE_ORDER if element in text]
    difficulties = [difficulty for difficulty in STONE_DIFFICULTIES if difficulty in text]
    if len(elements) == len(difficulties) == 1:
        return elements[0], difficulties[0]
    return None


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


def double_badge_present(frame, row_y: float, *, min_ratio: float = 0.010) -> bool:
    """Detect the warm orange UP ribbon at a row's left edge.

    角标是一小块橙金色丝带，位于行标题左侧；行图标和文字都是灰白色，
    所以整条左侧区域里出现足够多的暖色像素就视为双倍。
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    height, width = frame.shape[:2]
    top = int(max(0.0, row_y - 0.075) * height)
    bottom = int(min(1.0, row_y + 0.030) * height)
    right = int(0.17 * width)
    roi = frame[top:bottom, 0:right]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(int)
    saturation = hsv[:, :, 1].astype(int)
    value = hsv[:, :, 2].astype(int)
    warm = (hue >= 5) & (hue <= 40) & (saturation >= 70) & (value >= 50)
    return float(np.count_nonzero(warm)) / warm.size >= min_ratio


class SettlementScreen:
    """One OCR pass over the settlement page or the stone-cave modal."""

    def __init__(self, frame, boxes):
        self.frame = frame
        height, width = frame.shape[:2]
        self.width = width
        self.height = height
        self.boxes = list(boxes)
        self.labels = []
        for box in self.boxes:
            name = getattr(box, "name", "") or ""
            if not name.strip() or getattr(box, "width", 0) <= 0:
                continue
            self.labels.append(
                (
                    normalize_ocr_text(name),
                    (box.x + box.width / 2) / width,
                    (box.y + box.height / 2) / height,
                )
            )

    @property
    def text(self) -> str:
        return " ".join(text for text, _, _ in self.labels)

    def labels_in(self, bounds):
        left, top, right, bottom = bounds
        return [
            (text, x, y)
            for text, x, y in self.labels
            if left < x < right and top < y < bottom
        ]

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
        """The one-click button only exists on this page; the home column does not."""
        # OCR 有时把「一键进行」读成「键进行」，两种都认。
        clicked = self.contains("一键进行") or self.contains("键进行")
        return clicked or (self.contains(TITLE_KEYWORD) and self.contains(ROW_HUNT))

    def row(self, name: str):
        for text, x, y in self.labels_in(ROW_LABEL_ROI):
            if row_name_matches(text, name):
                return (x, y)
        return None

    def row_action_point(self, name: str, x: float):
        row = self.row(name)
        if row is None:
            return None
        offset_y = COUNT_ACTION_OFFSET_Y if x in (MIN_X, MAX_X) else ACTION_OFFSET_Y
        return (x, row[1] + offset_y)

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

    def row_completed(self, name: str) -> bool:
        row = self.row(name)
        if row is None:
            return False
        _, point = self.find("完成", (0.89, row[1] - 0.01, 0.95, row[1] + 0.063))
        return point is not None

    def row_sublabel(self, name: str) -> str:
        row = self.row(name)
        if row is None:
            return ""
        bounds = (0.09, row[1] + 0.020, 0.30, row[1] + 0.060)
        return " ".join(text for text, _, _ in self.labels_in(bounds))

    def balances(self, *, allow_partial=False):
        """Return ``(rice, torch)`` current amounts, or None when unreadable."""
        pairs = []
        for text, x, y in self.labels_in(TOP_BAR_ROI):
            pair = parse_balance_pair(text)
            if pair is not None:
                pairs.append((x, y, pair[0], pair[1]))
        rice = next((pair for pair in pairs if pair[3] == 180), None)
        torch = next((pair for pair in pairs if pair[3] == 60), None)
        if allow_partial:
            return rice[2] if rice is not None else None, torch[2] if torch is not None else None
        if rice is None or torch is None:
            pairs.sort(key=lambda pair: pair[0])
            if len(pairs) >= 2:
                rice = rice or pairs[0]
                torch = torch or pairs[-1]
        if rice is None or torch is None:
            return None
        return (rice[2], torch[2])

    @property
    def modal_page(self) -> bool:
        return self.contains("取消") and (
            self.contains("难度") or self.contains("圣石洞穴设置")
        )

    def modal_tab(self, difficulty: str):
        return self.find(re.escape(difficulty), MODAL_TABS_ROI)

    def cave_row(self, cave: str):
        return self.find(re.escape(cave), MODAL_CAVE_NAME_ROI)

    def cave_radio_point(self, cave: str):
        left, top, right, bottom = MODAL_CAVE_NAME_ROI
        names = []
        for box in self.boxes:
            if normalize_ocr_text(box.name) != cave:
                continue
            x = (box.x + box.width / 2) / self.width
            y = (box.y + box.height / 2) / self.height
            if left < x < right and top < y < bottom:
                # The radio follows the OCR label when the list moves.
                names.append(((box.x - 0.022 * self.height) / self.width, y))
        return names[0] if len(names) == 1 else None

    def cave_selected(self, cave: str) -> bool:
        point = self.cave_radio_point(cave)
        if point is None:
            return False
        x, y = round(point[0] * self.width), round(point[1] * self.height)
        radius = max(1, round(0.005 * self.height))
        fill = self.frame[y - radius:y + radius + 1, x - radius:x + radius + 1]
        return bool(fill.size and np.median(fill) >= 145)

    def stone_stock_expand_point(self):
        """Locate the bright downward chevron on the collapsed inventory control."""
        x = round(0.886 * self.width)
        y = round(0.095 * self.height)
        roi = self.frame[y:round(0.123 * self.height), x:round(0.907 * self.width)]
        mask = cv2.inRange(roi[:, :, :3], (190, 190, 190), (255, 255, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        matches = []
        for index, (left, top, width, height, _) in enumerate(stats[1:], start=1):
            if not (0.010 <= width / self.width <= 0.017
                    and 0.010 <= height / self.height <= 0.021):
                continue
            shape = labels[top:top + height, left:left + width] == index
            third = width // 3
            wings = (np.where(shape[:, :third])[0], np.where(shape[:, -third:])[0])
            center = np.where(shape[:, third:-third])[0]
            if center.size and all(
                wing.size and np.median(center) - np.median(wing) >= height * 0.20
                for wing in wings
            ):
                matches.append(((x + left + width / 2) / self.width,
                                (y + top + height / 2) / self.height))
        return matches[0] if len(matches) == 1 else None

    def lock_at(self, y: float, tolerance: float = 0.030) -> bool:
        for text, _, label_y in self.labels_in(MODAL_LIST_ROI):
            if abs(label_y - y) <= tolerance and LOCK_KEYWORD in text:
                return True
        return False
