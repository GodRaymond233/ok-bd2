import tempfile
import threading
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history, scheduler
from src.tasks.DailyBatchTask import (
    DAILY_BATCH_CHILDREN,
    DailyBatchChild,
    DailyBatchTask,
)
from src.tasks.MissionRewardTask import MissionRewardTask
from src.tasks.paid_shop_vision import (
    PAID_SHOP_CLAIM_STEP,
    PAID_SHOP_FREE_PACK_NAME,
    PAID_SHOP_FREE_PACK_OWNER,
    PAID_SHOP_SKIP_KEY,
    PAID_SHOP_TEMPLATE_DIR,
    SIDEBAR_PACK_SELECTED_FILE,
    SIDEBAR_PACK_UNSELECTED_FILE,
    SIDEBAR_SPECIAL_PACK_FILE,
    PaidShopScreen,
    costs_something,
    detect_modal_panel_bounds,
    dialog_matches_card,
    find_pack_section_icon,
    has_currency_mark,
    is_free_pack_title,
    parse_purchase_count,
)
from src.tasks.PaidShopFreePackTask import PaidShopFreePackTask
from src.utils.beijing_time import BEIJING_TZ
from src.utils.image_utils import read_template_image, resize_template
from src.utils.template_resolution import offline_template_scale


def _make_boxes(items, width=1920, height=1080):
    boxes = []
    for item in items:
        text, rx, ry = item[:3]
        rw, rh = item[3] if len(item) > 3 else (0.04, 0.022)
        bw, bh = rw * width, rh * height
        boxes.append(
            SimpleNamespace(
                name=text,
                x=rx * width - bw / 2.0,
                y=ry * height - bh / 2.0,
                width=bw,
                height=bh,
            )
        )
    return boxes


def _paste_sidebar_icon(
    frame: np.ndarray,
    template_file: str,
    center: tuple[float, float],
    *,
    red_dot: bool = False,
) -> None:
    image = read_template_image(PAID_SHOP_TEMPLATE_DIR / template_file)
    assert image is not None, f"missing template {template_file}"
    height, width = frame.shape[:2]
    scale = offline_template_scale(f"paid_shop/{template_file}", width, height)
    scaled = resize_template(image[:, :, :3], scale)
    th, tw = scaled.shape[:2]
    cx, cy = round(center[0] * width), round(center[1] * height)
    x0, y0 = cx - tw // 2, cy - th // 2
    frame[y0 : y0 + th, x0 : x0 + tw] = scaled
    if red_dot:
        dot_x = x0 + round(tw * 0.80)
        dot_y = y0 + round(th * 0.16)
        cv2.circle(frame, (dot_x, dot_y), max(2, round(6 * scale)), (30, 30, 235), -1)


def _make_screen(
    items,
    *,
    width=1920,
    height=1080,
    bg=40,
    bright_texts=(),
    gray_texts=(),
    sidebar_pack: tuple[float, float] | None = None,
    sidebar_pack_selected: bool = False,
    sidebar_special: tuple[float, float] | None = None,
    sidebar_red_dot: bool = False,
):
    frame = np.full((height, width, 3), bg, dtype=np.uint8)
    if sidebar_special is not None:
        _paste_sidebar_icon(frame, SIDEBAR_SPECIAL_PACK_FILE, sidebar_special)
    if sidebar_pack is not None:
        tpl_name = (
            SIDEBAR_PACK_SELECTED_FILE
            if sidebar_pack_selected
            else SIDEBAR_PACK_UNSELECTED_FILE
        )
        _paste_sidebar_icon(frame, tpl_name, sidebar_pack, red_dot=sidebar_red_dot)
    boxes = _make_boxes(items, width=width, height=height)
    bright_set = set(bright_texts)
    gray_set = set(gray_texts)
    for box in boxes:
        x0 = max(0, round(box.x))
        y0 = max(0, round(box.y))
        x1 = min(width, round(box.x + box.width))
        y1 = min(height, round(box.y + box.height))
        if box.name in bright_set:
            # Draw white strokes covering ~25% of the box (white text on dark button).
            stripe_y0 = y0 + max(1, (y1 - y0) // 4)
            stripe_y1 = y0 + max(2, (y1 - y0) * 3 // 4)
            stripe_x0 = x0 + max(1, (x1 - x0) // 4)
            stripe_x1 = x0 + max(2, (x1 - x0) * 3 // 4)
            frame[stripe_y0:stripe_y1, stripe_x0:stripe_x1] = (245, 245, 245)
        elif box.name in gray_set:
            frame[y0:y1, x0:x1] = (115, 115, 115)
    return PaidShopScreen(frame, boxes)


class PaidShopVisionTest(unittest.TestCase):
    def test_home_entry_selects_paid_shop_and_never_plain_shop(self):
        both = _make_screen([("商店", 0.520, 0.945), ("付费商店", 0.572, 0.945)])
        point = both.home_pay_shop_point
        self.assertIsNotNone(point)
        self.assertAlmostEqual(0.572, point[0], places=3)
        self.assertLess(point[1], 0.945)

        plain_only = _make_screen([("商店", 0.520, 0.945)])
        self.assertIsNone(plain_only.home_pay_shop_point)

        duplicate = _make_screen([("付费商店", 0.55, 0.945), ("付费商店", 0.60, 0.945)])
        self.assertIsNone(duplicate.home_pay_shop_point)

        reversed_order = _make_screen([("付费商店", 0.50, 0.945), ("商店", 0.58, 0.945)])
        self.assertIsNone(reversed_order.home_pay_shop_point)

    def test_sidebar_icon_identifies_paid_shop_and_pack_slot_without_header_text(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            for selected, red_dot in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(size=size, selected=selected, red_dot=red_dot):
                    screen = _make_screen(
                        [("任意限时促销标题", 0.20, 0.046)],
                        width=size[0],
                        height=size[1],
                        sidebar_special=(0.093, 0.222),
                        sidebar_pack=(0.093, 0.320),
                        sidebar_pack_selected=selected,
                        sidebar_red_dot=red_dot,
                    )
                    self.assertTrue(screen.in_paid_shop)
                    self.assertFalse(screen.in_pack_section)
                    point = screen.pack_section_icon_point
                    self.assertIsNotNone(point)
                    self.assertAlmostEqual(0.093, point[0], delta=0.005)
                    self.assertAlmostEqual(0.320, point[1], delta=0.006)

        # Without a limited-time tab ahead of it, 礼包 shifts to slot #2 and still matches directly.
        slot2 = _make_screen(
            [],
            sidebar_special=(0.091, 0.142),
            sidebar_pack=(0.091, 0.227),
        )
        self.assertTrue(slot2.in_paid_shop)
        self.assertIsNotNone(slot2.pack_section_icon_point)
        self.assertAlmostEqual(0.227, slot2.pack_section_icon_point[1], delta=0.006)

        # Competitor 特别礼包 icon alone or text headers without sidebar icon must never match.
        special_only = _make_screen(
            [("付费钻石商店", 0.20, 0.046)],
            sidebar_special=(0.093, 0.222),
        )
        self.assertIsNone(special_only.pack_section_icon_point)
        self.assertFalse(special_only.in_paid_shop)

        header_only = _make_screen([("礼包", 0.18, 0.04), ("常规礼包", 0.15, 0.20)])
        self.assertFalse(header_only.in_paid_shop)
        self.assertFalse(header_only.in_pack_section)

        # Same icon placed outside the far-left vertical strip must be ignored.
        outside_strip = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        _paste_sidebar_icon(outside_strip, SIDEBAR_PACK_UNSELECTED_FILE, (0.50, 0.32))
        self.assertIsNone(find_pack_section_icon(outside_strip))

        pack = _make_screen(
            [("常规礼包", 0.15, 0.20)],
            bright_texts=("常规礼包",),
            sidebar_pack=(0.093, 0.320),
            sidebar_pack_selected=True,
        )
        self.assertTrue(pack.in_paid_shop)
        self.assertTrue(pack.in_pack_section)
        self.assertTrue(pack.on_regular_pack_page)

        unselected = _make_screen(
            [("常规礼包", 0.15, 0.20)],
            gray_texts=("常规礼包",),
            sidebar_pack=(0.093, 0.320),
            sidebar_pack_selected=True,
        )
        self.assertTrue(unselected.in_pack_section)
        self.assertFalse(unselected.on_regular_pack_page)

    def test_free_pack_title_and_count_reject_paid_copy(self):
        for valid in (
            "免费钻石礼包1",
            "免费钻石礼包2",
            "免费钻石礼包3",
            "免费钻礼包1",
            "每日免费钻石礼包",
        ):
            self.assertTrue(is_free_pack_title(valid), valid)
        for invalid in (
            "抽抽乐券2／免费钻石500／付费米饭60",
            "抽抽乐券2/免费钻石500",
            "日常礼包",
            "月度钻石礼包1",
            "免费钻石礼包¥6",
            "特别礼包",
        ):
            self.assertFalse(is_free_pack_title(invalid), invalid)

        self.assertEqual(("每日", 0, 1), parse_purchase_count("每日可购买0/1次"))
        self.assertEqual(("每周", 1, 1), parse_purchase_count("每周可购买 1／1 次"))
        self.assertEqual(("每月", 0, 1), parse_purchase_count("每月可购买0/1次"))
        self.assertIsNone(parse_purchase_count("每日可购买2/1次"))

        for price in ("JP¥120", "¥6", "$0.99", "USD 4.99", "NT$33", "KRW 1,200"):
            self.assertTrue(has_currency_mark(price), price)
            self.assertTrue(costs_something(price), price)
        self.assertFalse(costs_something("购买"))
        self.assertFalse(costs_something("免费"))

    def test_grid_cards_require_four_elements_and_ignore_paid_or_claimed_cards(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                screen = _make_screen(
                    [
                        ("礼包", 0.18, 0.04),
                        ("常规礼包", 0.15, 0.20),
                        # Col 1: paid daily pack (JP¥120, also reads 每日可购买0/1次)
                        ("日常礼包", 0.30, 0.28),
                        ("每日可购买0/1次", 0.30, 0.39),
                        ("JP¥120", 0.30, 0.42),
                        # Col 2: claimable daily free diamond pack
                        ("免费钻石礼包1", 0.44, 0.28),
                        ("每日可购买0/1次", 0.44, 0.39),
                        ("免费", 0.44, 0.42),
                        # Col 3: claimable weekly free diamond pack
                        ("免费钻石礼包2", 0.58, 0.28),
                        ("每周可购买0/1次", 0.58, 0.39),
                        ("免费", 0.58, 0.42),
                        # Col 4: paid pack with slash copy containing 免费钻石500
                        ("抽抽乐券2／免费钻石500／米饭60", 0.72, 0.28),
                        ("每周可购买0/1次", 0.72, 0.39),
                        ("¥68", 0.72, 0.42),
                        # Row 2 Col 1: already claimed monthly card (gray 免费 + 购买完成)
                        ("购买完成", 0.30, 0.62),
                        ("每月可购买1/1次", 0.30, 0.73),
                        ("免费", 0.30, 0.76),
                    ],
                    width=size[0],
                    height=size[1],
                    bright_texts=("常规礼包",),
                )
                # Paint bright white only on the two active free buttons, gray on the claimed one.
                for box in screen.labels:
                    if box.text == "免费":
                        x0 = round(box.rect[0] * size[0])
                        y0 = round(box.rect[1] * size[1])
                        x1 = round(box.rect[2] * size[0])
                        y1 = round(box.rect[3] * size[1])
                        if box.center[1] < 0.5:
                            screen.frame[
                                y0 + (y1 - y0) // 4 : y0 + (y1 - y0) * 3 // 4,
                                x0 + (x1 - x0) // 4 : x0 + (x1 - x0) * 3 // 4,
                            ] = (245, 245, 245)
                        else:
                            screen.frame[y0:y1, x0:x1] = (110, 110, 110)

                cards = screen.free_cards
                claimable = [c for c in cards if c.claimable]
                used = [c for c in cards if c.used_up]
                self.assertEqual(["免费钻石礼包1", "免费钻石礼包2"], [c.title for c in claimable])
                self.assertEqual(1, len(used))
                self.assertEqual("每月", used[0].period)
                self.assertTrue(screen.grid_rendered)

    def test_unclaimed_card_with_unread_title_is_not_claimable(self):
        screen = _make_screen(
            [
                ("礼包", 0.18, 0.04),
                ("常规礼包", 0.15, 0.20),
                ("每日可购买0/1次", 0.44, 0.39),
                ("免费", 0.44, 0.42),
            ],
            bright_texts=("常规礼包", "免费"),
        )
        self.assertIsNone(screen.claimable_card())
        self.assertEqual(1, len(screen.free_cards))
        self.assertTrue(screen.free_cards[0].unclaimed_unread)

    def test_split_purchase_count_boxes_from_production_ocr_join_cleanly(self):
        # Mirrors PP-OCRv6 dropping the slash: "每日可购买0" + "1次" as adjacent boxes.
        screen = _make_screen(
            [
                ("礼包", 0.163, 0.046),
                ("常规礼包", 0.148, 0.213),
                ("免费钻石礼包1", 0.445, 0.296, (0.08, 0.022)),
                ("每日可购买0", 0.434, 0.399, (0.055, 0.018)),
                ("1次", 0.477, 0.399, (0.017, 0.014)),
                ("免费", 0.446, 0.431, (0.03, 0.02)),
            ],
            bright_texts=("常规礼包", "免费"),
        )
        card = screen.claimable_card()
        self.assertIsNotNone(card)
        self.assertEqual(
            ("免费钻石礼包1", "每日", 0, 1),
            (card.title, card.period, card.bought, card.limit),
        )

    def test_dialog_double_gate_accepts_only_safe_free_confirm(self):
        safe = _make_screen(
            [
                # Top HUD diamond balance outside DIALOG_ROI must not trip price blacklist
                ("62,400", 0.58, 0.05),
                ("确定购买", 0.50, 0.26),
                ("免费钻石礼包1", 0.50, 0.46),
                ("取消", 0.42, 0.65),
                ("购买", 0.56, 0.65),
            ]
        )
        state = safe.dialog_state
        self.assertEqual("safe_free_confirm", state.kind)
        self.assertEqual("免费钻石礼包1", state.product_name)
        self.assertIsNotNone(state.confirm_point)
        self.assertIsNotNone(state.cancel_point)

        unsafe_cases = [
            (
                "currency",
                [
                    ("确定购买", 0.50, 0.26),
                    ("免费钻石礼包1", 0.50, 0.46),
                    ("JP¥120", 0.50, 0.56),
                    ("取消", 0.42, 0.65),
                    ("购买", 0.56, 0.65),
                ],
            ),
            (
                "paid_keyword",
                [
                    ("确定购买", 0.50, 0.26),
                    ("免费钻石礼包1", 0.50, 0.46),
                    ("使用付费钻石", 0.50, 0.55),
                    ("取消", 0.42, 0.65),
                    ("购买", 0.56, 0.65),
                ],
            ),
            (
                "wrong_product",
                [
                    ("确定购买", 0.50, 0.26),
                    ("日常礼包", 0.50, 0.46),
                    ("取消", 0.42, 0.65),
                    ("购买", 0.56, 0.65),
                ],
            ),
            (
                "lower_price_digits",
                [
                    ("确定购买", 0.50, 0.26),
                    ("免费钻石礼包1", 0.50, 0.46),
                    ("1,000", 0.50, 0.58),
                    ("取消", 0.42, 0.65),
                    ("购买", 0.56, 0.65),
                ],
            ),
            (
                "priced_button",
                [
                    ("确定购买", 0.50, 0.26),
                    ("免费钻石礼包1", 0.50, 0.46),
                    ("取消", 0.42, 0.65),
                    ("购买120", 0.56, 0.65),
                ],
            ),
        ]
        for label, boxes in unsafe_cases:
            with self.subTest(case=label):
                dialog = _make_screen(boxes).dialog_state
                self.assertEqual("unsafe_confirm", dialog.kind)
                self.assertIsNone(dialog.confirm_point)
                self.assertIsNotNone(dialog.cancel_point)

    def test_bought_complete_dialog_clicks_only_right_confirm_never_go_mail(self):
        bought = _make_screen(
            [
                ("购买完成，请查看邮箱", 0.50, 0.46),
                ("前往邮箱", 0.43, 0.54),
                ("确认", 0.54, 0.54),
            ]
        )
        dialog = bought.dialog_state
        self.assertEqual("bought_complete", dialog.kind)
        self.assertAlmostEqual(0.54, dialog.confirm_point[0], places=2)

        # Background card "购买完成" without a dialog 确认 button must stay "none".
        bg_card = _make_screen([("购买完成", 0.45, 0.35), ("每日可购买1/1次", 0.45, 0.44)])
        self.assertEqual("none", bg_card.dialog_state.kind)

    def test_dialog_allows_single_centered_reward_badge_and_ignores_background_prices(self):
        # Reproduces BUG-20270101-01: dimmed shop cards behind the confirmation modal carry
        # real-money and diamond prices while the free diamond reward icon carries "10".
        for qty in ("10", "30", "100"):
            with self.subTest(reward_qty=qty):
                screen = _make_screen(
                    [
                        ("时礼包", 0.155, 0.151),
                        ("规礼包", 0.155, 0.214),
                        ("Weekly", 0.834, 0.304),
                        ("购买 $2,780.00", 0.860, 0.439),
                        ("确定购买", 0.499, 0.360),
                        ("购买商品将发送至邮箱。", 0.497, 0.403),
                        ("是否购买?", 0.497, 0.433),
                        ("免费钻石礼包1", 0.499, 0.470),
                        (qty, 0.515, 0.572, (0.014, 0.020)),
                        ("取消", 0.445, 0.653),
                        ("购买", 0.554, 0.653),
                        ("各账号可购买0/5次", 0.305, 0.753),
                        ("购买1,500", 0.304, 0.785),
                        ("购买 $30.00", 0.588, 0.785),
                        ("购买 $230.00", 0.730, 0.785),
                    ]
                )
                state = screen.dialog_state
                self.assertEqual("safe_free_confirm", state.kind)
                self.assertEqual("免费钻石礼包1", state.product_name)
                self.assertIsNotNone(state.confirm_point)
                self.assertIsNotNone(state.cancel_point)

    def test_dialog_panel_bounds_exclude_scrolled_background_prices_near_modal_border(self):
        # Even if the dimmed shop grid scrolled so a paid price button sits just above or below
        # the centered dark-slate modal panel (inside static DIALOG_ROI), panel detection
        # excludes it cleanly without loosening interior safety checks.
        height, width = 1080, 1920
        frame = np.full((height, width, 3), (18, 12, 8), dtype=np.uint8)
        frame[307:759, 426:1494] = (49, 42, 36)
        detected = detect_modal_panel_bounds(frame)
        self.assertIsNotNone(detected)
        assert detected is not None
        self.assertAlmostEqual(426 / width, detected[0], delta=0.005)
        self.assertAlmostEqual(307 / height, detected[1], delta=0.005)
        self.assertAlmostEqual(1493 / width, detected[2], delta=0.005)
        self.assertAlmostEqual(758 / height, detected[3], delta=0.005)

        boxes = _make_boxes(
            [
                ("购买 $30.00", 0.588, 0.265),
                ("购买 $230.00", 0.730, 0.715),
                ("确定购买", 0.499, 0.360),
                ("免费钻石礼包1", 0.499, 0.470),
                ("10", 0.515, 0.572, (0.014, 0.020)),
                ("取消", 0.445, 0.653),
                ("购买", 0.554, 0.653),
            ],
            width=width,
            height=height,
        )
        state = PaidShopScreen(frame, boxes).dialog_state
        self.assertEqual("safe_free_confirm", state.kind)
        self.assertEqual("免费钻石礼包1", state.product_name)

        # Currency or price inside the same detected modal panel is still immediately rejected.
        unsafe_boxes = _make_boxes(
            [
                ("确定购买", 0.499, 0.360),
                ("免费钻石礼包1", 0.499, 0.470),
                ("$10", 0.515, 0.572, (0.024, 0.020)),
                ("取消", 0.445, 0.653),
                ("购买", 0.554, 0.653),
            ],
            width=width,
            height=height,
        )
        unsafe_state = PaidShopScreen(frame, unsafe_boxes).dialog_state
        self.assertEqual("unsafe_confirm", unsafe_state.kind)
        self.assertIn("$10", unsafe_state.reject_detail)

        # Uniform synthetic frames without a distinct modal border return None (fallback).
        uniform = np.full((height, width, 3), 40, dtype=np.uint8)
        self.assertIsNone(detect_modal_panel_bounds(uniform))

    def test_dialog_still_rejects_non_badge_numbers_and_records_detail(self):
        adversarial_cases = [
            (
                "four_digit_price_in_icon_slot",
                [("1500", 0.515, 0.572, (0.026, 0.020))],
                "确认弹窗价格区出现数字",
            ),
            (
                "decimal_price_in_icon_slot",
                [("9.99", 0.515, 0.572, (0.026, 0.020))],
                "确认弹窗价格区出现数字",
            ),
            (
                "number_near_button_row",
                [("10", 0.515, 0.610, (0.014, 0.020))],
                "确认弹窗价格区出现数字",
            ),
            (
                "number_on_confirm_button_row",
                [("10", 0.590, 0.653, (0.014, 0.020))],
                "确认弹窗价格区出现数字",
            ),
            (
                "off_center_number",
                [("10", 0.620, 0.572, (0.014, 0.020))],
                "确认弹窗价格区出现数字",
            ),
            (
                "multiple_numeric_badges",
                [
                    ("10", 0.505, 0.572, (0.014, 0.020)),
                    ("20", 0.525, 0.572, (0.014, 0.020)),
                ],
                "确认弹窗价格区出现数字",
            ),
        ]
        for case_name, extra, expected_reason in adversarial_cases:
            with self.subTest(case=case_name):
                screen = _make_screen(
                    [
                        ("确定购买", 0.499, 0.360),
                        ("免费钻石礼包1", 0.499, 0.470),
                        ("取消", 0.445, 0.653),
                        ("购买", 0.554, 0.653),
                        *extra,
                    ]
                )
                state = screen.dialog_state
                self.assertEqual("unsafe_confirm", state.kind)
                self.assertEqual(expected_reason, state.reject_reason)
                self.assertTrue(bool(state.reject_detail))
                self.assertIsNone(state.confirm_point)
                self.assertIsNotNone(state.cancel_point)

    def test_dialog_full_title_validation_rejects_negation_cost_duplicates_and_partials(self):
        for valid_title in (
            "免费钻石礼包1",
            "免费钻礼包1",
            "每日免费钻石礼包",
            "每周免费钻石礼包2",
            "每月免费钻石礼包3",
        ):
            with self.subTest(valid_title=valid_title):
                screen = _make_screen(
                    [
                        ("确定购买", 0.499, 0.360),
                        (valid_title, 0.499, 0.470),
                        ("取消", 0.445, 0.653),
                        ("购买", 0.554, 0.653),
                    ]
                )
                state = screen.dialog_state
                self.assertEqual("safe_free_confirm", state.kind)
                self.assertEqual(valid_title, state.product_name)

        title = ("免费钻石礼包1", .499, .445)
        unsafe_cases = [
            [title, ("1500钻石", .50, .40)],
            [("非免费钻石礼包1", .499, .47)],
            [("免费钻石礼包1不可免费", .499, .47)],
            [("免费钻石礼包1需消耗1500钻石", .499, .47)],
            *[[title, (other, .499, .495)] for other in (
                "需消耗1500钻石", "1500钻石", "非免费", "非",
                "免费钻石礼包2", "免费钻石礼包1", "免费钻石",
            )],
        ]
        for body_boxes in unsafe_cases:
            with self.subTest(body=body_boxes):
                screen = _make_screen(
                    [
                        ("确定购买", 0.499, 0.360),
                        *body_boxes,
                        ("取消", 0.445, 0.653),
                        ("购买", 0.554, 0.653),
                    ]
                )
                state = screen.dialog_state
                self.assertEqual("unsafe_confirm", state.kind)
                self.assertIsNone(state.confirm_point)
                self.assertIsNotNone(state.cancel_point)

    def test_free_pack_identity_compatibility(self):
        self.assertTrue(dialog_matches_card("免费钻石礼包1", "每日", "免费钻石礼包1"))
        self.assertTrue(dialog_matches_card("免费钻礼包1", "每日", "免费钻石礼包1"))
        self.assertTrue(dialog_matches_card("每日免费钻石礼包1", "每日", "免费钻石礼包1"))
        self.assertTrue(dialog_matches_card("每日免费钻石礼包", "每日", "免费钻石礼包"))

        self.assertFalse(dialog_matches_card("免费钻石礼包1", "每日", "免费钻石礼包2"))
        self.assertFalse(dialog_matches_card("免费钻石礼包1", "每日", "每周免费钻石礼包1"))
        self.assertFalse(dialog_matches_card("免费钻石礼包1", "每日", "免费钻石礼包"))
        self.assertFalse(dialog_matches_card("免费钻石礼包", "每日", "免费钻石礼包1"))
        self.assertFalse(dialog_matches_card("免费钻石礼包1", "", "每周免费钻石礼包1"))
        self.assertFalse(dialog_matches_card("每日免费钻石礼包1", "每周", "免费钻石礼包1"))
        self.assertFalse(dialog_matches_card("", "每日", "免费钻石礼包1"))


class PaidShopFreePackFlowTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        run_history.set_default_store(run_history.RunHistoryStore(Path(directory.name) / "runs"))
        self.addCleanup(run_history.set_default_store, None)
        scheduler.set_default_store(scheduler.TaskScheduleStore(Path(directory.name) / "sched"))
        self.addCleanup(scheduler.set_default_store, None)

    def _task(self):
        task = object.__new__(PaidShopFreePackTask)
        task.name = PAID_SHOP_FREE_PACK_NAME
        task.config = {"启用": True}
        task.info = {}
        task.info_set = lambda key, value: task.info.__setitem__(key, value)
        task.log_info = Mock()
        task.log_warning = Mock()
        task.log_completion = Mock()
        task.sleep = Mock()
        task.operate_click = Mock(return_value=True)
        task.scroll_client = Mock()
        task.prepare_home = Mock(return_value=True)
        task.recover_daily_home = Mock(return_value=True)
        task._frame_confirms_home = Mock(return_value=False)
        task._click_top_left_back = Mock(return_value=True)
        task._grid_scrolled = False
        return task

    def _regular_page(self, *cards_spec):
        items = [("礼包", 0.18, 0.04), ("常规礼包", 0.15, 0.20), ("购买¥30", 0.85, 0.42)]
        bright = ["常规礼包"]
        for col, (title, period, bought, limit, active) in enumerate(cards_spec):
            cx = 0.30 + col * 0.14
            if title:
                items.append((title, cx, 0.28))
            else:
                items.append(("购买完成", cx, 0.28))
            items.append((f"{period}可购买{bought}/{limit}次", cx, 0.39))
            items.append(("免费", cx, 0.42))
            if active:
                bright.append("免费")
        screen = _make_screen(
            items,
            bright_texts=tuple(bright),
            sidebar_pack=(0.093, 0.320),
            sidebar_pack_selected=True,
        )
        # Ensure inactive "免费" boxes stay dimmed if both active and inactive exist.
        for box in screen.labels:
            if box.text == "免费":
                col = round((box.center[0] - 0.30) / 0.14)
                if 0 <= col < len(cards_spec) and not cards_spec[col][4]:
                    x0 = round(box.rect[0] * screen.width)
                    y0 = round(box.rect[1] * screen.height)
                    x1 = round(box.rect[2] * screen.width)
                    y1 = round(box.rect[3] * screen.height)
                    screen.frame[y0:y1, x0:x1] = (100, 100, 100)
        return screen

    def test_claims_daily_weekly_and_monthly_packs_in_one_run(self):
        task = self._task()
        remaining = [
            ("免费钻石礼包1", "每日", 0, 1, True),
            ("免费钻石礼包2", "每周", 0, 1, True),
            ("免费钻石礼包3", "每月", 0, 1, True),
        ]
        claimed_cards = []
        state = {"phase": "grid", "active_title": ""}

        def current_screen():
            if state["phase"] == "confirm":
                return _make_screen(
                    [
                        ("确定购买", 0.50, 0.26),
                        (state["active_title"], 0.50, 0.46),
                        ("取消", 0.42, 0.65),
                        ("购买", 0.56, 0.65),
                    ]
                )
            if state["phase"] == "bought":
                return _make_screen(
                    [
                        ("购买完成，请查看邮箱", 0.50, 0.46),
                        ("前往邮箱", 0.43, 0.54),
                        ("确认", 0.54, 0.54),
                    ]
                )
            if state["phase"] == "home":
                return _make_screen([("抽抽乐", 0.08, 0.95)])
            return self._regular_page(*remaining, *claimed_cards)

        def on_click(rx, ry, **kwargs):
            name = kwargs.get("name", "")
            if name.startswith("点击免费礼包 "):
                state["active_title"] = name.split(" ", 1)[1]
                state["phase"] = "confirm"
            elif name.startswith("确认免费领取 "):
                state["phase"] = "bought"
                done = remaining.pop(0)
                claimed_cards.append(("", done[1], 1, 1, False))
            elif "关闭购买完成弹窗" in name:
                state["phase"] = "grid"
            return True

        task.operate_click.side_effect = on_click
        task._read_shop = Mock(side_effect=current_screen)
        task.capture_frame = Mock(side_effect=lambda: current_screen().frame)
        task._read_region = Mock(side_effect=lambda _f, _b, _n, **_kw: current_screen())
        task._frame_confirms_home = Mock(side_effect=lambda _f, _ctx: state["phase"] == "home")

        def back_click(_frame, _step):
            state["phase"] = "home"
            return True

        task._click_top_left_back.side_effect = back_click

        with patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0):
            self.assertTrue(task.run())

        self.assertEqual([], remaining)
        self.assertEqual(3, len(claimed_cards))
        self.assertIn("已领取 3 份免费钻石礼包", task.info["状态"])
        self.assertEqual("", task.info[PAID_SHOP_SKIP_KEY])
        stage = run_history.default_store().stage(PAID_SHOP_FREE_PACK_OWNER, PAID_SHOP_CLAIM_STEP)
        self.assertEqual("done", stage["state"])
        self.assertEqual("免费钻石礼包3", stage["evidence"]["title"])

    def test_already_claimed_today_succeeds_without_clicking_purchase(self):
        task = self._task()
        claimed_page = self._regular_page(
            ("", "每日", 1, 1, False),
            ("", "每周", 1, 1, False),
            ("", "每月", 1, 1, False),
        )
        task._read_shop = Mock(return_value=claimed_page)
        task.capture_frame = Mock(return_value=claimed_page.frame)
        task._read_region = Mock(return_value=claimed_page)
        task._leave_paid_shop_to_home = Mock(return_value=True)

        with patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0):
            self.assertTrue(task.run())

        task.operate_click.assert_not_called()
        self.assertIn("均已领完", task.info["状态"])

    def test_blank_unrendered_page_never_marks_complete(self):
        task = self._task()
        blank = _make_screen(
            [("常规礼包", 0.15, 0.20)],
            bright_texts=("常规礼包",),
            sidebar_pack=(0.093, 0.320),
            sidebar_pack_selected=True,
        )
        task._read_shop = Mock(return_value=blank)
        task.capture_frame = Mock(return_value=blank.frame)
        task._read_region = Mock(return_value=blank)
        task._leave_paid_shop_to_home = Mock(return_value=True)

        with (
            patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0),
            patch("src.tasks.PaidShopFreePackTask.capture_failure_frame"),
            patch(
                "src.tasks.PaidShopFreePackTask.monotonic",
                side_effect=[0.0, 1.0, 10.0, 20.0, 30.0],
            ),
        ):
            self.assertFalse(task.run())

        self.assertTrue(task.info[PAID_SHOP_SKIP_KEY])
        task.operate_click.assert_not_called()

    def test_unsafe_confirm_dialog_clicks_cancel_only_and_never_buys(self):
        task = self._task()
        page = self._regular_page(("免费钻石礼包1", "每日", 0, 1, True))
        unsafe = _make_screen(
            [
                ("确定购买", 0.50, 0.26),
                ("日常礼包", 0.50, 0.46),
                ("JP¥120", 0.50, 0.56),
                ("取消", 0.42, 0.65),
                ("购买", 0.56, 0.65),
            ]
        )
        mode = {"show_dialog": False}

        def read_now():
            return unsafe if mode["show_dialog"] else page

        def on_click(rx, ry, **kwargs):
            name = kwargs.get("name", "")
            if name.startswith("点击免费礼包"):
                mode["show_dialog"] = True
            elif "取消" in name:
                mode["show_dialog"] = False
            elif "确认免费领取" in name:
                raise AssertionError("unsafe confirm dialog must never click purchase")
            return True

        task.operate_click.side_effect = on_click
        task._read_shop = Mock(side_effect=read_now)
        task.capture_frame = Mock(side_effect=lambda: read_now().frame)
        task._read_region = Mock(side_effect=lambda _f, _b, _n, **_kw: read_now())
        task._leave_paid_shop_to_home = Mock(return_value=True)

        with (
            patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0),
            patch("src.tasks.PaidShopFreePackTask.capture_failure_frame") as cap,
        ):
            self.assertFalse(task.run())

        self.assertTrue(cap.called)
        names = [call.kwargs.get("name", "") for call in task.operate_click.call_args_list]
        self.assertTrue(any("取消" in name for name in names))
        self.assertFalse(any("确认免费领取" in name for name in names))
        self.assertIn("货币符号", task.info[PAID_SHOP_SKIP_KEY])

    def test_unsent_purchase_click_retires_pending_and_reconcile_blocks_duplicate_submit(self):
        task = self._task()
        page = self._regular_page(("免费钻石礼包1", "每日", 0, 1, True))
        safe = _make_screen(
            [
                ("确定购买", 0.50, 0.26),
                ("免费钻石礼包1", 0.50, 0.46),
                ("取消", 0.42, 0.65),
                ("购买", 0.56, 0.65),
            ]
        )
        state = {"dialog": True}
        task._read_shop = Mock(side_effect=lambda: safe if state["dialog"] else page)
        task.capture_frame = Mock(side_effect=lambda: (safe if state["dialog"] else page).frame)
        task._read_region = Mock(
            side_effect=lambda _f, _b, _n, **_kw: safe if state["dialog"] else page
        )

        def fail_unsent(*_args, **kwargs):
            if "确认免费领取" in kwargs.get("name", ""):
                raise InputTargetChanged("window moved")
            state["dialog"] = False
            return True

        task.operate_click.side_effect = fail_unsent
        card = page.claimable_card()
        with patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0):
            ok, reason, _ = task._handle_confirm_dialog(card, "100.0")
        self.assertFalse(ok)
        self.assertIn("未发送", reason)
        self.assertEqual(
            {},
            run_history.default_store().pending_stages(PAID_SHOP_FREE_PACK_OWNER, ""),
        )

        # Now seed an active pending stage while the same card is still claimable: must not re-buy.
        run_history.save_stage(
            task,
            PAID_SHOP_CLAIM_STEP,
            "pending",
            scope="100.0",
            evidence={"title": "免费钻石礼包1", "period": "每日"},
        )
        task.operate_click.reset_mock()
        task.operate_click.side_effect = None
        state["dialog"] = False
        task._leave_paid_shop_to_home = Mock(return_value=True)
        with (
            patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0),
            patch("src.tasks.PaidShopFreePackTask.capture_failure_frame"),
        ):
            self.assertFalse(task.run())
        task.operate_click.assert_not_called()
        # With an unresolved pending stage, skip key stays empty so batch does not silently skip.
        self.assertEqual("", task.info[PAID_SHOP_SKIP_KEY])

    def test_product_and_button_must_stay_consistent_until_dispatch(self):
        ambiguous = self._regular_page(
            ("每日免费钻石礼包1", "每日", 0, 1, True), ("每周免费钻石礼包1", "每周", 0, 1, True),
        )
        task = self._task()
        task._read_shop = Mock(return_value=ambiguous)
        self.assertFalse(task._claim_single_card(ambiguous.claimable_card(), "100.0")[0])
        task.operate_click.assert_not_called()

        page = self._regular_page(("免费钻石礼包1", "每日", 0, 1, True))
        card = page.claimable_card()

        def dialog(title, x=.554):
            screen = _make_screen([
                ("确定购买", .499, .360), (title, .499, .470),
                ("取消", .445, .653), ("购买", x, .653),
            ])
            return screen, screen.dialog_state

        safe = dialog(card.title)
        other = dialog("免费钻石礼包2")
        gone = page, page.dialog_state
        for sequence in (
            [dialog("非免费钻石礼包1")], [dialog("免费钻石礼包1需消耗1500钻石")], [other],
            [safe, safe, other], [safe, safe, dialog(card.title, .61)], [safe, gone, safe],
        ):
            with self.subTest(sequence=[state for _, state in sequence]):
                task = self._task()
                task._dismiss_unsafe_dialog = Mock()
                task._read_dialog = Mock(side_effect=[*sequence, gone])
                with (
                    patch("src.tasks.PaidShopFreePackTask._shop_cycle", return_value=100.0),
                    patch("src.tasks.PaidShopFreePackTask.capture_failure_frame"),
                    patch("src.tasks.PaidShopFreePackTask.monotonic", side_effect=[0, 1, 2, 3, 10]),
                ):
                    self.assertFalse(task._handle_confirm_dialog(card, "100.0")[0])
                task.operate_click.assert_not_called()
                store = run_history.default_store()
                self.assertFalse(store.pending_stages(PAID_SHOP_FREE_PACK_OWNER, ""))

    def test_receipt_close_rejects_replacement_purchase_and_pending_needs_evidence(self):
        task = self._task()
        receipt = _make_screen([("购买完成", .5, .46), ("确认", .54, .54)])
        purchase = _make_screen([
            ("免费钻石礼包1", .50, .38), ("取消", .42, .54), ("购买", .54, .54),
        ])
        task._read_dialog = Mock(side_effect=[(v, v.dialog_state) for v in (receipt, purchase)])
        self.assertFalse(task._dismiss_bought_dialog())
        task.operate_click.assert_not_called()
        page = self._regular_page(("免费钻石礼包1", "每日", 1, 1, False))
        evidence = dict(title="免费钻石礼包1", period="每日", bought=0, limit=1)
        pending = {PAID_SHOP_CLAIM_STEP: {"evidence": evidence}}
        self.assertFalse(task._reconcile_pending(pending, "100.0", page, [])[0])
        self.assertTrue(task._reconcile_pending(pending, "100.0", page, page.free_cards)[0])

    def test_open_pack_section_clicks_detected_sidebar_icon_regardless_of_slot_or_title(self):
        for slot_y in (0.227, 0.320):
            with self.subTest(slot_y=slot_y):
                task = self._task()
                landing = _make_screen(
                    [],
                    sidebar_special=(0.093, slot_y - 0.10),
                    sidebar_pack=(0.093, slot_y),
                    sidebar_red_dot=True,
                )
                pack_limited = _make_screen(
                    [("限时礼包", 0.150, 0.149), ("常规礼包", 0.149, 0.213)],
                    gray_texts=("常规礼包",),
                    sidebar_special=(0.093, slot_y - 0.10),
                    sidebar_pack=(0.093, slot_y),
                    sidebar_pack_selected=True,
                )
                state = {"view": landing}
                clicks = []

                def on_click(rx, ry, **_kw):
                    clicks.append((rx, ry))
                    if abs(rx - 0.093) < 0.01 and abs(ry - slot_y) < 0.01:
                        state["view"] = pack_limited
                    return True

                task.operate_click.side_effect = on_click
                task._read_shop = Mock(side_effect=lambda: state["view"])
                task._frame_confirms_home = Mock(return_value=False)

                opened = task._open_pack_section(landing)
                self.assertIs(pack_limited, opened)
                self.assertEqual(1, len(clicks))
                self.assertAlmostEqual(0.093, clicks[0][0], delta=0.005)
                self.assertAlmostEqual(slot_y, clicks[0][1], delta=0.006)

    def test_eight_am_refresh_cycle_and_batch_skip_continuation(self):
        store = run_history.default_store()
        before_reset = datetime(2026, 12, 31, 7, 59, tzinfo=BEIJING_TZ).timestamp()
        after_reset = datetime(2026, 12, 31, 8, 1, tzinfo=BEIJING_TZ).timestamp()
        cycle = run_history.task_day_start_ts(PAID_SHOP_FREE_PACK_NAME, before_reset)

        dummy = SimpleNamespace(
            name=PAID_SHOP_FREE_PACK_NAME,
            config={"启用": True},
            start_time=before_reset - 30,
            info={"状态": "已领取 1 份免费钻石礼包。", "日常周期": cycle},
        )
        store.record_task_done(dummy, finished=before_reset, started=before_reset - 30, ok=True)
        self.assertTrue(store.is_completed_today(PAID_SHOP_FREE_PACK_NAME, now=before_reset))
        self.assertFalse(store.is_completed_today(PAID_SHOP_FREE_PACK_NAME, now=after_reset))

        # Verify DailyBatchTask enables activity, equipment and paid shop by default in fixed order,
        # continues to MissionRewardTask when paid shop fails safely at home, and stops otherwise.
        enabled_by_key = {child.config_key: child.default_enabled for child in DAILY_BATCH_CHILDREN}
        self.assertTrue(enabled_by_key["每日活动"])
        self.assertTrue(enabled_by_key["装备分解与精炼"])
        self.assertTrue(enabled_by_key[PAID_SHOP_FREE_PACK_NAME])
        self.assertEqual(
            [
                "公会与小屋签到",
                "每日结算",
                "每日活动",
                "装备分解与精炼",
                "跑图",
                "跑商",
                "付费商店免费礼包",
                "领取每日及每周奖励",
            ],
            [child.config_key for child in DAILY_BATCH_CHILDREN],
        )
        self.assertIs(DAILY_BATCH_CHILDREN[-1].task_class, MissionRewardTask)

        for at_home in (True, False):
            with self.subTest(at_home=at_home):
                calls = []
                shop = SimpleNamespace(
                    name=PAID_SHOP_FREE_PACK_NAME,
                    config={"启用": True},
                    info={},
                    start_time=0,
                    info_clear=lambda: None,
                    recover_daily_home=Mock(return_value=at_home),
                )

                def shop_run(shop_obj=shop, home_ok=at_home):
                    calls.append("shop")
                    shop_obj.info = (
                        {PAID_SHOP_SKIP_KEY: "常规礼包未确认", "状态": "付费商店免费礼包未完成。"}
                        if home_ok
                        else {"状态": "付费商店免费礼包失败：未回到主页。"}
                    )
                    return False

                shop.run = shop_run
                rewards = SimpleNamespace(
                    name="每日及每周奖励",
                    config={"启用": True},
                    info={"状态": "领奖完成。"},
                    start_time=0,
                    info_clear=lambda: None,
                    recover_daily_home=Mock(return_value=True),
                    run=lambda **_kw: calls.append("rewards") or True,
                )

                batch = object.__new__(DailyBatchTask)
                batch.lock = threading.Lock()
                batch.child_tasks = (
                    DailyBatchChild(PAID_SHOP_FREE_PACK_NAME, PaidShopFreePackTask),
                    DailyBatchChild("领取每日及每周奖励", MissionRewardTask),
                )
                batch.config = {
                    "启用": True,
                    PAID_SHOP_FREE_PACK_NAME: True,
                    "领取每日及每周奖励": True,
                }
                batch.info = {}
                batch.info_set = lambda k, v: batch.info.__setitem__(k, v)
                batch.log_info = lambda *_a, **_kw: None
                batch.log_warning = lambda *_a, **_kw: None
                batch.log_error = lambda *_a, **_kw: None
                batch._executor = SimpleNamespace(
                    get_task_by_class=lambda cls: {
                        PaidShopFreePackTask: shop,
                        MissionRewardTask: rewards,
                    }.get(cls),
                    reset_scene=lambda **_kw: None,
                )

                result = batch.run()
                self.assertEqual(at_home, result)
                self.assertEqual(["shop", "rewards"] if at_home else ["shop"], calls)
                if at_home:
                    skip_info = batch.skip_reasons()[PAID_SHOP_FREE_PACK_NAME]
                    self.assertEqual("shop", skip_info["reason"])
                    next_ts = scheduler.default_store().next_run(PAID_SHOP_FREE_PACK_NAME)
                    self.assertIsNotNone(next_ts)
                else:
                    reward_skip = batch.skip_reasons()["领取每日及每周奖励"]
                    self.assertEqual("stopped", reward_skip["reason"])


if __name__ == "__main__":
    unittest.main()
