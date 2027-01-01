"""Pure visual recognition for claiming free diamond packs in the paid shop.

All geometry uses normalized 0..1 coordinates so 720p, 1080p, 1440p and 4K
clients share the same recognition rules.  OCR text deliberately keeps
punctuation (``normalize_ocr_text(text)`` without ``alnum_only=True``) so
currency marks (``¥``, ``$``) and bundle slashes (``/``, ``／``) remain intact
for purchase safety checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.utils.image_utils import (
    crop_relative,
    read_template_image,
    relative_roi_frame,
    resize_mask,
    resize_template,
    to_gray,
)
from src.utils.ocr_utils import normalize_ocr_text, ocr_box_geometry
from src.utils.template_resolution import offline_template_scale

PAID_SHOP_FREE_PACK_NAME = "付费商店免费礼包"
PAID_SHOP_FREE_PACK_OWNER = "PaidShopFreePackTask"
PAID_SHOP_FREE_PACK_DESCRIPTION = (
    "进入付费商店常规礼包，领取每日、每周、每月免费钻石礼包（发往商品邮箱，绝不点击付费商品）。"
)
PAID_SHOP_SKIP_KEY = "商店跳过原因"
PAID_SHOP_CLAIM_STEP = "付费商店免费礼包领取"

# Bottom home bar (right half covers both 商店 and 付费商店 so 付费商店 can be
# verified as distinct from its neighbour 商店).
HOME_PAY_SHOP_LABEL_ROI = (0.46, 0.90, 0.72, 0.99)
HOME_PAY_SHOP_ICON_OFFSET_Y = 0.028

# Paid shop chrome (calibrated from 1080p & 720p PC frames).
SHOP_BACK_FALLBACK_POINT = (0.090, 0.046)
# 仅在最左侧大类竖条中查找「礼包」图标（同时作为付费商店确认信号与点击目标），
# 不依赖顶部随时可能变动的活动/促销大类标题文字。
SHOP_SIDEBAR_ROI = (0.050, 0.070, 0.145, 0.720)
PAID_SHOP_TEMPLATE_DIR = (
    Path(__file__).resolve().parents[2]
    / "recognition-assets"
    / "template-assets"
    / "paid_shop"
)
SIDEBAR_PACK_UNSELECTED_FILE = "sidebar_pack_unselected.png"
SIDEBAR_PACK_SELECTED_FILE = "sidebar_pack_selected.png"
SIDEBAR_SPECIAL_PACK_FILE = "sidebar_special_pack.png"
SIDEBAR_ICON_MIN_SCORE = 0.80
SIDEBAR_ICON_MIN_MARGIN = 0.03
SIDEBAR_COMPETITOR_RADIUS_1080 = 6.0
SHOP_SUBTAB_ROI = (0.095, 0.09, 0.265, 0.36)
SHOP_GRID_ROI = (0.225, 0.120, 0.960, 0.925)
SHOP_GRID_SCROLL_POINT = (0.59, 0.55)
SHOP_GRID_THUMB_SIZE = (80, 48)

# Relative intra-card offsets on the 5-column PC pack grid.
CARD_HALF_WIDTH = 0.072
TITLE_ABOVE_BUTTON_RANGE = (0.070, 0.225)
COUNT_ABOVE_BUTTON_RANGE = (0.004, 0.120)
DONE_ABOVE_BUTTON_RANGE = (0.0, 0.310)

# Modal dialog bounds (centered dark-slate dialog; excludes left sidebar,
# 5th shop column, top HUD bar, and dimmed row-2 card price buttons).
DIALOG_ROI = (0.215, 0.24, 0.785, 0.725)
DIALOG_ROW_TOLERANCE_Y = 0.048
DIALOG_PAIR_MAX_DX = 0.38
DIALOG_LOWER_PRICE_OFFSET_Y = 0.12
DIALOG_REWARD_BADGE_MAX_WIDTH = 0.045
DIALOG_REWARD_BADGE_MAX_HEIGHT = 0.038
DIALOG_REWARD_BADGE_X_RANGE = (0.480, 0.545)
DIALOG_REWARD_BADGE_MIN_BELOW_PRODUCT = 0.040
DIALOG_REWARD_BADGE_MIN_ABOVE_BUTTON = 0.055

# HSV thresholds for bright white text on dark buttons/tabs (mirrors MFABD2
# Sub_Ocr_Enable_Clr while normalizing by box area across resolutions).
BRIGHT_WHITE_MAX_SAT = 48
BRIGHT_WHITE_MIN_VAL = 205
BRIGHT_WHITE_MIN_RATIO = 0.035

FREE_BUTTON_WORD = "免费"
REGULAR_TAB_WORDS = frozenset({"常规礼包", "常态礼包"})
DONE_MARK_WORDS = ("购买完成", "购买成功")
DONE_MARK_MAX_CHARS = 6
CANCEL_WORDS = frozenset({"取消"})
CONFIRM_PURCHASE_WORDS = frozenset({"购买", "免费"})
BOUGHT_CONFIRM_WORDS = frozenset({"确认", "确定"})
GO_MAIL_WORDS = ("前往邮箱", "前往邮件")

# Any currency symbol or code inside a card or confirmation dialog immediately
# disqualifies purchase clicks.
CURRENCY_MARKS = (
    "¥",
    "￥",
    "$",
    "＄",
    "€",
    "₩",
    "£",
    "円",
    "원",
    "usd",
    "cny",
    "krw",
    "twd",
    "jpy",
    "rmb",
    "hk$",
    "nt$",
    "jp¥",
    "us$",
)
CURRENCY_CODE_PATTERN = re.compile(r"(?:^|[^a-z])(?:jp|nt|us|hk)(?:[^a-z]|$)")
DANGEROUS_DIALOG_WORDS = (
    "付费", "充值", "储值", "支付", "结账", "付款", "消耗", "花费", "扣除", "售价",
    "价格", "实付", "原价", "折后", "非免费", "不免费", "不是免费", "不可免费", "非赠品",
)
FREE_DIAMOND_TITLE_PATTERN = re.compile(
    r"(?P<period>每[日周月])?免费钻石?礼包(?P<number>[0-9]{0,2})"
)
PURCHASE_COUNT_PATTERN = re.compile(r"(每[日周月])可购买(\d{1,2})[/／](\d{1,2})次?")
PURCHASE_COUNT_HEAD_PATTERN = re.compile(r"(每[日周月])可购买(\d{1,2})[/／]?")
PURCHASE_COUNT_TAIL_PATTERN = re.compile(r"[/／]?(\d{1,2})次?")
PRICE_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")
REWARD_QTY_BADGE_PATTERN = re.compile(r"^[1-9]\d{0,2}$")


@dataclass(frozen=True)
class OcrLabel:
    """Normalized OCR box with 0..1 relative geometry."""

    text: str
    raw_text: str
    center: tuple[float, float]
    rect: tuple[float, float, float, float]


@dataclass(frozen=True)
class FreePackCard:
    """One recognized free-diamond pack card in the regular-pack grid."""

    title: str
    period: str
    bought: int | None
    limit: int | None
    button_point: tuple[float, float] | None
    button_bright: bool
    done_mark: bool
    title_point: tuple[float, float] | None = None

    @property
    def identity(self) -> tuple[str, str]:
        return self.title, self.period

    @property
    def used_up(self) -> bool:
        if self.done_mark:
            return True
        return self.bought is not None and self.limit is not None and self.bought >= self.limit

    @property
    def claimable(self) -> bool:
        return (
            bool(self.title)
            and self.button_point is not None
            and self.button_bright
            and self.bought is not None
            and self.limit is not None
            and self.bought < self.limit
            and not self.done_mark
        )

    @property
    def unclaimed_unread(self) -> bool:
        return (
            not self.title
            and self.button_point is not None
            and self.button_bright
            and self.bought is not None
            and self.limit is not None
            and self.bought < self.limit
            and not self.done_mark
        )


@dataclass(frozen=True)
class ConfirmDialogState:
    """Parsed modal state inside the paid shop."""

    kind: str  # "none" | "safe_free_confirm" | "unsafe_confirm" | "bought_complete"
    product_name: str = ""
    confirm_point: tuple[float, float] | None = None
    cancel_point: tuple[float, float] | None = None
    reject_reason: str = ""
    reject_detail: str = ""


def has_currency_mark(text: str) -> bool:
    """Return True if text contains any real-money currency symbol or code."""
    normalized = normalize_ocr_text(text)
    if any(mark in normalized for mark in CURRENCY_MARKS):
        return True
    return bool(CURRENCY_CODE_PATTERN.search(normalized))


def costs_something(text: str) -> bool:
    """Return True if a button or price label contains digits or currency marks."""
    normalized = normalize_ocr_text(text)
    return any(ch.isdigit() for ch in normalized) or has_currency_mark(normalized)


def is_free_pack_title(text: str) -> bool:
    return FREE_DIAMOND_TITLE_PATTERN.fullmatch(normalize_ocr_text(text)) is not None


def dialog_matches_card(card_title: str, card_period: str, dialog_product: str) -> bool:
    card = FREE_DIAMOND_TITLE_PATTERN.fullmatch(normalize_ocr_text(card_title))
    product = FREE_DIAMOND_TITLE_PATTERN.fullmatch(normalize_ocr_text(dialog_product))
    return bool(
        card and product and card_period
        and card["number"] == product["number"]
        and card["period"] in (None, card_period)
        and product["period"] in (None, card_period)
    )


def _load_masked_template(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    image = read_template_image(path)
    if image is None or image.size == 0:
        return None
    gray = to_gray(image)
    if image.ndim == 3 and image.shape[2] >= 4:
        mask = np.where(image[:, :, 3] > 0, 255, 0).astype(np.uint8)
    else:
        mask = np.full(gray.shape[:2], 255, dtype=np.uint8)
    return gray, mask


@lru_cache(maxsize=1)
def _sidebar_templates() -> (
    tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]
    | None
):
    loaded = [
        _load_masked_template(PAID_SHOP_TEMPLATE_DIR / name)
        for name in (
            SIDEBAR_PACK_UNSELECTED_FILE,
            SIDEBAR_PACK_SELECTED_FILE,
            SIDEBAR_SPECIAL_PACK_FILE,
        )
    ]
    if any(item is None for item in loaded):
        return None
    return loaded[0], loaded[1], loaded[2]  # type: ignore[return-value]


def _masked_ncc(
    search: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Compute finite-safe zero-mean masked normalized cross-correlation."""
    out_h = search.shape[0] - template.shape[0] + 1
    out_w = search.shape[1] - template.shape[1] + 1
    if out_h <= 0 or out_w <= 0:
        return np.empty((0, 0), dtype=np.float32)

    img = search.astype(np.float32, copy=False)
    tpl = template.astype(np.float32, copy=False)
    weights = (mask > 0).astype(np.float32)
    count = float(weights.sum())
    if count < 2.0:
        return np.full((out_h, out_w), -1.0, dtype=np.float32)

    tpl_mean = float((tpl * weights).sum() / count)
    tpl_zero = (tpl - tpl_mean) * weights
    tpl_norm = float(np.sqrt((tpl_zero * tpl_zero).sum()))
    if tpl_norm <= 1e-5:
        return np.full((out_h, out_w), -1.0, dtype=np.float32)

    numerator = cv2.matchTemplate(img, tpl_zero, cv2.TM_CCORR)
    sum_img = cv2.matchTemplate(img, weights, cv2.TM_CCORR)
    sum_img_sq = cv2.matchTemplate(img * img, weights, cv2.TM_CCORR)
    variance = np.maximum(0.0, sum_img_sq - (sum_img * sum_img) / count)
    denominator = np.sqrt(variance) * tpl_norm

    response = np.full_like(numerator, -1.0)
    valid = denominator > 1e-4
    response[valid] = numerator[valid] / denominator[valid]
    return np.clip(response, -1.0, 1.0)


def find_pack_section_icon(
    frame: np.ndarray,
    *,
    min_score: float = SIDEBAR_ICON_MIN_SCORE,
    min_margin: float = SIDEBAR_ICON_MIN_MARGIN,
) -> tuple[float, float] | None:
    """Locate the ``礼包`` icon strictly within the left sidebar vertical strip.

    Top-right notification dots are masked out via the template alpha channel,
    and every peak must beat the neighbouring ``特别礼包`` (shooting-star gift)
    competitor template within a small local window so the two gift-box icons
    are never confused regardless of selection state or slot index.
    """
    if frame is None or frame.size == 0:
        return None
    templates = _sidebar_templates()
    if templates is None:
        return None

    height, width = frame.shape[:2]
    scale = offline_template_scale(
        f"paid_shop/{SIDEBAR_PACK_UNSELECTED_FILE}", width, height
    )
    if scale < 0.25:
        return None

    left, top, strip = relative_roi_frame(frame, SHOP_SIDEBAR_ROI)
    if strip.size == 0:
        return None
    strip_gray = to_gray(strip)

    (pack_u, mask_u), (pack_s, mask_s), (special_u, mask_sp) = templates
    s_pack_u = resize_template(pack_u, scale)
    s_pack_s = resize_template(pack_s, scale)
    s_special = resize_template(special_u, scale)
    s_mask_u = resize_mask(mask_u, scale)
    s_mask_s = resize_mask(mask_s, scale)
    s_mask_sp = resize_mask(mask_sp, scale)
    if s_mask_u is None or s_mask_s is None or s_mask_sp is None:
        return None

    th, tw = s_pack_u.shape[:2]
    if (
        th < 8
        or tw < 8
        or strip_gray.shape[0] < th
        or strip_gray.shape[1] < tw
        or s_pack_s.shape[:2] != (th, tw)
        or s_special.shape[:2] != (th, tw)
    ):
        return None

    pack_map = np.maximum(
        _masked_ncc(strip_gray, s_pack_u, s_mask_u),
        _masked_ncc(strip_gray, s_pack_s, s_mask_s),
    )
    competitor_map = _masked_ncc(strip_gray, s_special, s_mask_sp)
    if pack_map.size == 0 or competitor_map.shape != pack_map.shape:
        return None

    working = pack_map.copy()
    suppress_y = max(4, th // 2)
    suppress_x = max(4, tw // 2)
    comp_radius = max(2, round(SIDEBAR_COMPETITOR_RADIUS_1080 * scale))
    best: tuple[float, float, tuple[float, float]] | None = None

    for _ in range(8):
        _, score, _, location = cv2.minMaxLoc(working)
        if score < min_score:
            break
        px, py = int(location[0]), int(location[1])
        ly0 = max(0, py - comp_radius)
        ly1 = min(competitor_map.shape[0], py + comp_radius + 1)
        lx0 = max(0, px - comp_radius)
        lx1 = min(competitor_map.shape[1], px + comp_radius + 1)
        competitor = float(competitor_map[ly0:ly1, lx0:lx1].max())
        margin = float(score) - competitor
        if margin >= min_margin:
            center = ((left + px + tw / 2.0) / width, (top + py + th / 2.0) / height)
            if best is None or (float(score), margin) > (best[0], best[1]):
                best = (float(score), margin, center)
        working[
            max(0, py - suppress_y) : min(working.shape[0], py + suppress_y + 1),
            max(0, px - suppress_x) : min(working.shape[1], px + suppress_x + 1),
        ] = -1.0

    return best[2] if best is not None else None


def parse_purchase_count(text: str) -> tuple[str, int, int] | None:
    """Parse ``每[日周月]可购买a/b次`` into ``(period, bought, limit)``."""
    match = PURCHASE_COUNT_PATTERN.search(normalize_ocr_text(text))
    if not match:
        return None
    period, bought, limit = match.group(1), int(match.group(2)), int(match.group(3))
    if limit <= 0 or bought > limit:
        return None
    return period, bought, limit


def bright_white_text_ratio(frame: np.ndarray, rect: tuple[float, float, float, float]) -> float:
    """Measure the fraction of bright white text pixels inside a relative OCR box."""
    if frame is None or frame.size == 0:
        return 0.0
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = rect
    pad_x = 2 / max(1, width)
    pad_y = 2 / max(1, height)
    crop = crop_relative(
        frame,
        (max(0.0, x0 - pad_x), max(0.0, y0 - pad_y), min(1.0, x1 + pad_x), min(1.0, y1 + pad_y)),
    )
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] <= BRIGHT_WHITE_MAX_SAT) & (hsv[:, :, 2] >= BRIGHT_WHITE_MIN_VAL)
    min_pixels = max(4, round(10 * (height / 1080.0) ** 2))
    if int(white.sum()) < min_pixels:
        return 0.0
    return float(white.mean())


def is_bright_white_text(frame: np.ndarray, rect: tuple[float, float, float, float]) -> bool:
    """Return True when the text box renders in active bright white."""
    return bright_white_text_ratio(frame, rect) >= BRIGHT_WHITE_MIN_RATIO


def _in_bounds(point: tuple[float, float], bounds: tuple[float, float, float, float]) -> bool:
    left, top, right, bottom = bounds
    return left <= point[0] <= right and top <= point[1] <= bottom


def _format_offending_labels(labels: list[OcrLabel], limit: int = 3) -> str:
    return ", ".join(
        f"{label.raw_text!r}@({label.center[0]:.3f},{label.center[1]:.3f})"
        for label in labels[:limit]
    )


def _contiguous_slate_run(
    line_bgr: np.ndarray,
    reference: np.ndarray,
    seed_index: int,
    tolerance: int = 7,
) -> tuple[int, int] | None:
    diff = np.max(np.abs(line_bgr.astype(np.int16) - reference), axis=1)
    if int(diff[seed_index]) > tolerance:
        return None
    low = high = seed_index
    length = len(diff)
    while low > 0 and int(diff[low - 1]) <= tolerance:
        low -= 1
    while high + 1 < length and int(diff[high + 1]) <= tolerance:
        high += 1
    return low, high


def _stable_panel_edge(values: list[int], tolerance_px: int) -> float | None:
    if len(values) < 4:
        return None
    median = float(np.median(values))
    inliers = [value for value in values if abs(value - median) <= tolerance_px]
    if len(inliers) < max(4, (len(values) + 1) // 2):
        return None
    return float(np.median(inliers))


def detect_modal_panel_bounds(
    frame: np.ndarray,
) -> tuple[float, float, float, float] | None:
    """Detect the centered dark-slate paid-shop modal rectangle when clearly visible.

    Returns normalized ``(left, top, right, bottom)`` bounds strictly enclosing the
    modal panel so dimmed background shop-grid cards (even when scrolled near the
    modal border) never leak into modal safety OCR.  Returns ``None`` when no sharp
    centered modal panel is detected so callers fall back to ``DIALOG_ROI``.
    """
    if frame is None or frame.size == 0 or frame.ndim < 3:
        return None
    height, width = frame.shape[:2]
    if height < 180 or width < 320:
        return None

    probes = np.asarray(
        [
            frame[int(height * ry), int(width * rx), :3]
            for ry in (0.40, 0.50, 0.60)
            for rx in (0.25, 0.28, 0.72, 0.75)
        ],
        dtype=np.int16,
    )
    reference = np.median(probes, axis=0)
    if float(np.percentile(np.max(np.abs(probes - reference), axis=1), 75)) > 6.0:
        return None

    blue, green, red = float(reference[0]), float(reference[1]), float(reference[2])
    luminance = (blue + green + red) / 3.0
    if not (25.0 <= luminance <= 85.0 and blue >= red - 2.0 and abs(blue - red) <= 25.0):
        return None

    lefts: list[int] = []
    rights: list[int] = []
    for ry in (0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62):
        row = frame[int(height * ry), :, :3]
        left_run = _contiguous_slate_run(row, reference, int(width * 0.26))
        right_run = _contiguous_slate_run(row, reference, int(width * 0.74))
        if left_run is not None:
            lefts.append(left_run[0])
        if right_run is not None:
            rights.append(right_run[1])

    tops: list[int] = []
    bottoms: list[int] = []
    for rx in (0.25, 0.28, 0.31, 0.34, 0.66, 0.69, 0.72, 0.75):
        column = frame[:, int(width * rx), :3]
        vert_run = _contiguous_slate_run(column, reference, int(height * 0.50))
        if vert_run is not None:
            tops.append(vert_run[0])
            bottoms.append(vert_run[1])

    left_px = _stable_panel_edge(lefts, max(4, int(width * 0.008)))
    right_px = _stable_panel_edge(rights, max(4, int(width * 0.008)))
    top_px = _stable_panel_edge(tops, max(4, int(height * 0.012)))
    bottom_px = _stable_panel_edge(bottoms, max(4, int(height * 0.012)))
    if None in (left_px, right_px, top_px, bottom_px):
        return None

    x0 = left_px / width
    x1 = right_px / width
    y0 = top_px / height
    y1 = bottom_px / height
    if not (
        0.18 <= x0 <= 0.32
        and 0.68 <= x1 <= 0.82
        and abs((x0 + x1) / 2.0 - 0.5) <= 0.03
    ):
        return None
    if not (0.18 <= y0 <= 0.42 and 0.58 <= y1 <= 0.82 and (y1 - y0) >= 0.22):
        return None
    return (x0, y0, x1, y1)


def _is_centered_reward_quantity_badge(
    label: OcrLabel,
    product: OcrLabel,
    cancel: OcrLabel,
) -> bool:
    """Return True only for the single small quantity badge on the centered reward icon."""
    raw = label.raw_text.strip()
    if not REWARD_QTY_BADGE_PATTERN.fullmatch(raw) or not REWARD_QTY_BADGE_PATTERN.fullmatch(
        label.text
    ):
        return False
    width = label.rect[2] - label.rect[0]
    height = label.rect[3] - label.rect[1]
    if width > DIALOG_REWARD_BADGE_MAX_WIDTH or height > DIALOG_REWARD_BADGE_MAX_HEIGHT:
        return False
    min_x, max_x = DIALOG_REWARD_BADGE_X_RANGE
    if not (min_x <= label.center[0] <= max_x):
        return False
    min_y = product.center[1] + DIALOG_REWARD_BADGE_MIN_BELOW_PRODUCT
    max_y = cancel.center[1] - DIALOG_REWARD_BADGE_MIN_ABOVE_BUTTON
    return min_y <= label.center[1] <= max_y


class PaidShopScreen:
    """Read-only view of one captured frame and its OCR boxes in the paid shop."""

    def __init__(self, frame: np.ndarray, boxes: list | tuple):
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        labels: list[OcrLabel] = []
        for box in boxes:
            geometry = ocr_box_geometry(box)
            if geometry is None:
                continue
            x, y, w, h = geometry
            if w <= 0 or h <= 0:
                continue
            raw = str(getattr(box, "name", "") or "")
            text = normalize_ocr_text(raw)
            if not text:
                continue
            rect = (
                x / self.width,
                y / self.height,
                (x + w) / self.width,
                (y + h) / self.height,
            )
            center = ((x + w / 2.0) / self.width, (y + h / 2.0) / self.height)
            labels.append(OcrLabel(text=text, raw_text=raw, center=center, rect=rect))
        self.labels = tuple(labels)

    def labels_in(self, bounds: tuple[float, float, float, float]) -> list[OcrLabel]:
        return [label for label in self.labels if _in_bounds(label.center, bounds)]

    @cached_property
    def loading(self) -> bool:
        if self.in_paid_shop or self.regular_tab is not None or self.dialog_state.kind != "none":
            return False
        if any(
            any(word in label.text for word in ("touch", "登录", "登入", "点击开始", "标题"))
            for label in self.labels
        ):
            return False
        gray = np.max(self.frame[::8, ::8, :3], axis=2)
        return bool(np.percentile(gray, 95) < 55 and len(self.labels) <= 8)

    @cached_property
    def home_pay_shop_point(self) -> tuple[float, float] | None:
        """Locate the home-bar ``付费商店`` button, never matching neighbour ``商店``."""
        bar = self.labels_in(HOME_PAY_SHOP_LABEL_ROI)
        exact = [label for label in bar if label.text == "付费商店"]
        if len(exact) != 1:
            return None
        target = exact[0]
        plain_shops = [label for label in bar if label.text == "商店"]
        if plain_shops and any(target.center[0] <= shop.center[0] for shop in plain_shops):
            return None
        return (target.center[0], max(0.88, target.center[1] - HOME_PAY_SHOP_ICON_OFFSET_Y))

    @cached_property
    def pack_section_icon_point(self) -> tuple[float, float] | None:
        """Locate the ``礼包`` icon in the far-left vertical sidebar strip."""
        return find_pack_section_icon(self.frame)

    @cached_property
    def in_paid_shop(self) -> bool:
        return self.pack_section_icon_point is not None

    @cached_property
    def in_pack_section(self) -> bool:
        return self.in_paid_shop and self.regular_tab is not None

    @cached_property
    def regular_tab(self) -> tuple[bool, tuple[float, float]] | None:
        """Return ``(is_bright_selected, center)`` for the ``常规礼包`` sub-tab."""
        matches = [
            label
            for label in self.labels_in(SHOP_SUBTAB_ROI)
            if label.text in REGULAR_TAB_WORDS
        ]
        if len(matches) != 1:
            return None
        tab = matches[0]
        return is_bright_white_text(self.frame, tab.rect), tab.center

    @cached_property
    def on_regular_pack_page(self) -> bool:
        tab = self.regular_tab
        return (
            self.in_pack_section
            and tab is not None
            and tab[0]
            and self.dialog_state.kind == "none"
        )

    @cached_property
    def grid_labels(self) -> tuple[OcrLabel, ...]:
        return tuple(self.labels_in(SHOP_GRID_ROI))

    @cached_property
    def grid_rendered(self) -> bool:
        """Confirm that cards actually rendered rather than a blank/loading grid."""
        for label in self.grid_labels:
            if (
                label.text.startswith("购买")
                or has_currency_mark(label.text)
                or parse_purchase_count(label.text) is not None
                or is_free_pack_title(label.text)
            ):
                return True
        return False

    def grid_thumbnail(self) -> np.ndarray:
        """Compact downsampled thumbnail of the product grid for settle/scroll diffs."""
        crop = crop_relative(self.frame, SHOP_GRID_ROI)
        if crop.size == 0:
            return np.zeros((SHOP_GRID_THUMB_SIZE[1], SHOP_GRID_THUMB_SIZE[0], 3), dtype=np.uint8)
        return cv2.resize(crop[:, :, :3], SHOP_GRID_THUMB_SIZE, interpolation=cv2.INTER_AREA)

    def _find_card_count(
        self,
        grid: tuple[OcrLabel, ...],
        anchor_x: float,
        anchor_y: float,
        dy_range: tuple[float, float],
        *,
        above: bool,
    ) -> tuple[str, int, int] | None:
        """Find ``每[日周月]可购买a/b次`` in one card column, joining split OCR pairs.

        Production PP-OCRv6 frequently drops the slash and splits the counter into
        two adjacent boxes on the same line (e.g. ``每日可购买0`` + ``1次``).
        """
        low, high = dy_range
        in_band: list[OcrLabel] = []
        for candidate in grid:
            dy = (anchor_y - candidate.center[1]) if above else (candidate.center[1] - anchor_y)
            if abs(candidate.center[0] - anchor_x) <= CARD_HALF_WIDTH and low <= dy <= high:
                in_band.append(candidate)
        in_band.sort(key=lambda c: abs(anchor_y - c.center[1]))

        for candidate in in_band:
            parsed = parse_purchase_count(candidate.text)
            if parsed is not None:
                return parsed

        for head in in_band:
            head_match = PURCHASE_COUNT_HEAD_PATTERN.fullmatch(head.text)
            if not head_match:
                continue
            period, bought = head_match.group(1), int(head_match.group(2))
            tails = [
                tail
                for tail in in_band
                if tail is not head
                and abs(tail.center[1] - head.center[1]) <= 0.015
                and -0.005 <= tail.rect[0] - head.rect[2] <= 0.032
                and PURCHASE_COUNT_TAIL_PATTERN.fullmatch(tail.text)
            ]
            if not tails:
                continue
            tail = min(tails, key=lambda c: c.rect[0] - head.rect[2])
            tail_match = PURCHASE_COUNT_TAIL_PATTERN.fullmatch(tail.text)
            if not tail_match:
                continue
            limit = int(tail_match.group(1))
            if limit > 0 and bought <= limit:
                return period, bought, limit
        return None

    @cached_property
    def free_cards(self) -> tuple[FreePackCard, ...]:
        """Parse all recognized free-diamond pack cards in the visible grid."""
        grid = self.grid_labels
        cards: list[FreePackCard] = []
        used_titles: set[int] = set()

        def nearest_above(
            button: OcrLabel,
            dy_range: tuple[float, float],
            predicate,
        ) -> OcrLabel | None:
            low, high = dy_range
            found = [
                candidate
                for candidate in grid
                if candidate is not button
                and abs(candidate.center[0] - button.center[0]) <= CARD_HALF_WIDTH
                and low <= button.center[1] - candidate.center[1] <= high
                and predicate(candidate)
            ]
            if not found:
                return None
            return min(found, key=lambda c: button.center[1] - c.center[1])

        for button in grid:
            if button.text != FREE_BUTTON_WORD:
                continue
            title_label = nearest_above(
                button, TITLE_ABOVE_BUTTON_RANGE, lambda c: is_free_pack_title(c.text)
            )
            parsed_count = self._find_card_count(
                grid, button.center[0], button.center[1], COUNT_ABOVE_BUTTON_RANGE, above=True
            )
            done_label = nearest_above(
                button,
                DONE_ABOVE_BUTTON_RANGE,
                lambda c: len(c.text) <= DONE_MARK_MAX_CHARS
                and any(word in c.text for word in DONE_MARK_WORDS),
            )
            if title_label is None and parsed_count is None and done_label is None:
                continue
            period, bought, limit = parsed_count if parsed_count else ("", None, None)
            if title_label is not None:
                used_titles.add(id(title_label))
            cards.append(
                FreePackCard(
                    title=title_label.text if title_label else "",
                    period=period,
                    bought=bought,
                    limit=limit,
                    button_point=button.center,
                    button_bright=is_bright_white_text(self.frame, button.rect),
                    done_mark=done_label is not None,
                    title_point=title_label.center if title_label else None,
                )
            )

        for title_label in grid:
            if id(title_label) in used_titles or not is_free_pack_title(title_label.text):
                continue
            low, high = TITLE_ABOVE_BUTTON_RANGE
            parsed_count = self._find_card_count(
                grid, title_label.center[0], title_label.center[1], (0.04, high), above=False
            )
            done_label = next(
                (
                    candidate
                    for candidate in grid
                    if abs(candidate.center[0] - title_label.center[0]) <= CARD_HALF_WIDTH
                    and abs(candidate.center[1] - title_label.center[1]) <= low
                    and len(candidate.text) <= DONE_MARK_MAX_CHARS
                    and any(word in candidate.text for word in DONE_MARK_WORDS)
                ),
                None,
            )
            period, bought, limit = parsed_count if parsed_count else ("", None, None)
            cards.append(
                FreePackCard(
                    title=title_label.text,
                    period=period,
                    bought=bought,
                    limit=limit,
                    button_point=None,
                    button_bright=False,
                    done_mark=done_label is not None,
                    title_point=title_label.center,
                )
            )

        cards.sort(
            key=lambda card: (
                (card.title_point or card.button_point or (1.0, 1.0))[1],
                (card.title_point or card.button_point or (1.0, 1.0))[0],
            )
        )
        return tuple(cards)

    def claimable_card(self) -> FreePackCard | None:
        """Return the highest-priority claimable free diamond pack card, or None."""
        claimable = [card for card in self.free_cards if card.claimable]
        if not claimable:
            return None
        return claimable[0]

    @cached_property
    def dialog_state(self) -> ConfirmDialogState:
        """Classify active paid-shop dialogs with strict anti-mis-purchase guards."""
        bounds = detect_modal_panel_bounds(self.frame) or DIALOG_ROI
        modal = self.labels_in(bounds)
        if not modal:
            return ConfirmDialogState("none")

        # 1. "购买完成，请查看邮箱" dialog: click only the right-hand 确认, never 前往邮箱.
        bought_titles = [
            label
            for label in modal
            if any(word in label.text for word in DONE_MARK_WORDS)
            and 0.32 <= label.center[0] <= 0.68
            and 0.24 <= label.center[1] <= 0.56
        ]
        if bought_titles and not any(label.text in CANCEL_WORDS for label in modal):
            confirms = [
                label
                for label in modal
                if label.text in BOUGHT_CONFIRM_WORDS
                and 0.48 <= label.center[0] <= 0.72
                and 0.44 <= label.center[1] <= 0.76
                and not any(word in label.text for word in GO_MAIL_WORDS)
                and any(
                    0.02 <= label.center[1] - title.center[1] <= 0.28
                    for title in bought_titles
                )
            ]
            if len(confirms) == 1:
                return ConfirmDialogState(
                    kind="bought_complete",
                    confirm_point=confirms[0].center,
                )

        # 2. Confirmation dialog containing 取消: default to unsafe unless every
        # whitelist and blacklist check passes simultaneously.
        cancels = [
            label
            for label in modal
            if label.text in CANCEL_WORDS
            and 0.22 <= label.center[0] <= 0.58
            and 0.45 <= label.center[1] <= 0.85
        ]
        if not cancels:
            return ConfirmDialogState("none")
        if len(cancels) != 1:
            return ConfirmDialogState("unsafe_confirm", reject_reason="确认弹窗取消按钮不唯一")
        cancel = cancels[0]

        currency_hits = [label for label in modal if has_currency_mark(label.text)]
        if currency_hits:
            return ConfirmDialogState(
                kind="unsafe_confirm",
                cancel_point=cancel.center,
                reject_reason="确认弹窗出现货币符号",
                reject_detail=_format_offending_labels(currency_hits),
            )
        dangerous_hits = [
            label
            for label in modal
            if label.text in {"非", "不", "并非", "不可", "不是", "钻石"}
            or any(word in label.text for word in DANGEROUS_DIALOG_WORDS)
        ]
        if dangerous_hits:
            return ConfirmDialogState(
                kind="unsafe_confirm",
                cancel_point=cancel.center,
                reject_reason="确认弹窗出现付费或否定提示",
                reject_detail=_format_offending_labels(dangerous_hits),
            )
        # Confirm button must sit on the same row to the right of 取消.
        same_row_buttons = [
            label
            for label in modal
            if label is not cancel
            and abs(label.center[1] - cancel.center[1]) <= DIALOG_ROW_TOLERANCE_Y
            and 0.04 <= label.center[0] - cancel.center[0] <= DIALOG_PAIR_MAX_DX
        ]
        confirm_candidates = [
            label
            for label in same_row_buttons
            if label.text in CONFIRM_PURCHASE_WORDS and not costs_something(label.raw_text)
        ]
        if len(confirm_candidates) != 1:
            return ConfirmDialogState(
                kind="unsafe_confirm",
                cancel_point=cancel.center,
                reject_reason="确认弹窗未读到无价格的购买按钮",
                reject_detail=_format_offending_labels(same_row_buttons),
            )
        confirm = confirm_candidates[0]

        # Check the entire label, including any prefix, price suffix or second product.
        product_labels = [
            label for label in modal if "礼包" in label.text or "免费钻" in label.text
        ]
        if not (
            len(product_labels) == 1
            and is_free_pack_title(product_labels[0].text)
            and 0.28 <= product_labels[0].center[0] <= 0.74
            and 0.22 <= product_labels[0].center[1] < cancel.center[1] - 0.04
        ):
            return ConfirmDialogState(
                kind="unsafe_confirm",
                cancel_point=cancel.center,
                reject_reason="确认弹窗商品名不是免费钻石礼包",
                reject_detail=_format_offending_labels(product_labels),
            )
        product = product_labels[0]

        # Reject any stray price digits in the product/action strip of the dialog,
        # allowing at most one compact pure-integer reward quantity badge on the centered
        # reward icon strictly between the whitelisted product title and the button row.
        price_floor_y = min(cancel.center[1] - DIALOG_LOWER_PRICE_OFFSET_Y, product.center[1])
        lower_price_labels = [
            label
            for label in modal
            if label not in (cancel, confirm, product)
            and label.center[1] >= price_floor_y
            and parse_purchase_count(label.text) is None
            and PRICE_NUMBER_PATTERN.search(label.text)
        ]
        if lower_price_labels and not (
            len(lower_price_labels) == 1
            and _is_centered_reward_quantity_badge(lower_price_labels[0], product, cancel)
        ):
            return ConfirmDialogState(
                kind="unsafe_confirm",
                cancel_point=cancel.center,
                reject_reason="确认弹窗价格区出现数字",
                reject_detail=_format_offending_labels(lower_price_labels),
            )

        return ConfirmDialogState(
            kind="safe_free_confirm",
            product_name=product.text,
            confirm_point=confirm.center,
            cancel_point=cancel.center,
        )
