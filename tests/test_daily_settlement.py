import ast
import json
import unittest
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.BD2Interaction import MAX_UNSENT_RETRIES, InputTargetChanged, retry_unsent_step
from src.tasks import quick_hunt_plan as plans
from src.tasks.daily_settlement_vision import (
    HIGHEST,
    HUNT_ROWS,
    RICE_ROWS,
    ROW_GOBLIN,
    ROW_HUNT,
    ROW_SLIME,
    ROW_STONE,
    STONE_LEAST,
    STONE_OFF,
    STONE_STOCK_FIRST_Y,
    STONE_STOCK_ROW_GAP,
    SettlementScreen,
    choose_least_stone,
    clean_sublabel,
    double_badge_present,
    mask_dim_stone_stock_backdrop,
    parse_amount,
    parse_balance_pair,
    parse_count,
    parse_stone_stock,
    pick_rice_row,
    row_name_matches,
    stone_target,
)
from src.tasks.DailySettlementTask import DailySettlementTask, cave_identity
from src.tasks.settlement_costs import footer_costs
from src.tasks.task_vision_mixin import TaskVisionMixin
from src.utils.top_banner import top_banner_present

FRAME_W = 1920
FRAME_H = 1080


def box(text, x=0.5, y=0.5, width=0.02, height=0.02):
    """A frame-relative OCR box, the shape ``SettlementScreen`` reads."""
    pixel_w = width * FRAME_W
    pixel_h = height * FRAME_H
    return SimpleNamespace(
        name=text,
        x=x * FRAME_W - pixel_w / 2,
        y=y * FRAME_H - pixel_h / 2,
        width=pixel_w,
        height=pixel_h,
    )


def screen(*boxes):
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    return SettlementScreen(frame, list(boxes))


def stock_boxes(values, x=0.921, start_y=STONE_STOCK_FIRST_Y, gap=STONE_STOCK_ROW_GAP):
    return [box(f"{value:,}", x=x, y=start_y + index * gap) for index, value in enumerate(values)]


class NumberParsingTest(unittest.TestCase):
    def test_balance_pair_needs_a_slash(self):
        self.assertEqual(parse_balance_pair("210/180"), (210, 180))
        self.assertEqual(parse_balance_pair("0 / 60"), (0, 60))
        self.assertIsNone(parse_balance_pair("64,926"))

    def test_amount_keeps_thousands_separators(self):
        self.assertEqual(parse_amount("3,797"), 3797)
        self.assertEqual(parse_amount("5,468"), 5468)
        self.assertIsNone(parse_amount("913.3K"))

    def test_count_tolerates_the_merged_ci_glyph(self):
        # 「10次」在缩放帧里会被读成「105」；次数都是 10 的倍数。
        self.assertEqual(parse_count("105"), 10)
        self.assertEqual(parse_count("1805"), 180)
        self.assertEqual(parse_count("0次"), 0)
        self.assertEqual(parse_count("12次"), 12)
        self.assertEqual(parse_count("6"), 6)
        self.assertIsNone(parse_count("+10"))
        self.assertIsNone(parse_count("-10"))

    def test_row_title_tolerates_a_leading_icon_glyph(self):
        self.assertTrue(row_name_matches("狩猎场", ROW_HUNT))
        self.assertTrue(row_name_matches("风狩猎场", ROW_HUNT))
        self.assertFalse(row_name_matches("1.野猪洞穴·中游", ROW_HUNT))
        self.assertFalse(row_name_matches("哥布林遗迹·极难", ROW_GOBLIN))
        self.assertFalse(row_name_matches("快速狩猎", ROW_HUNT))
        for label in ("1.野猪洞穴·中游", "1，野猪洞穴 中游", "野猪洞穴中游"):
            self.assertEqual("野猪洞穴中游", clean_sublabel(label))


class StrategyTest(unittest.TestCase):
    def test_double_badge_wins_and_preference_breaks_the_tie(self):
        self.assertEqual(pick_rice_row("双倍图优先", {ROW_GOBLIN}, ROW_GOBLIN), ROW_GOBLIN)
        self.assertEqual(pick_rice_row("双倍图优先", {ROW_SLIME}, ROW_GOBLIN), ROW_SLIME)
        self.assertEqual(
            pick_rice_row("双倍图优先", {ROW_GOBLIN, ROW_SLIME}, ROW_SLIME),
            ROW_SLIME,
        )

    def test_no_badge_falls_back_to_the_hunting_ground(self):
        self.assertEqual(pick_rice_row("双倍图优先", set(), ROW_GOBLIN), ROW_HUNT)

    def test_fixed_rows_and_off(self):
        self.assertEqual(pick_rice_row("史莱姆王国 MAX", set(), ROW_GOBLIN), ROW_SLIME)
        self.assertEqual(pick_rice_row("狩猎场 MAX", set(), ROW_GOBLIN), ROW_HUNT)
        self.assertIsNone(pick_rice_row("不动米饭", {ROW_GOBLIN}, ROW_GOBLIN))

    def test_least_stone_uses_the_fixed_order_for_ties(self):
        stock = {"火": 5, "水": 5, "风": 10, "光": 10, "暗": 0}
        self.assertEqual(choose_least_stone(stock), "暗")
        tie = {"火": 5, "水": 5, "风": 10, "光": 10, "暗": 6}
        self.assertEqual(choose_least_stone(tie), "火")
        self.assertIsNone(choose_least_stone({"火": 5}))

    def test_stone_target_resolves_configured_strategies(self):
        stock = {"火": 5, "水": 5, "风": 10, "光": 10, "暗": 0}
        self.assertEqual(stone_target(STONE_LEAST, stock), "暗")
        self.assertEqual(stone_target("光", stock), "光")
        self.assertIsNone(stone_target(STONE_OFF, stock))
        self.assertIsNone(stone_target(STONE_LEAST, None))


class StoneStockTest(unittest.TestCase):
    def test_reads_modal_inventory_by_row_with_zero_and_thousands(self):
        boxes = stock_boxes([3797, 2426, 2312, 863, 0])
        boxes += [box("60/60", x=0.914, y=0.045), box("12", x=0.80, y=0.171)]
        self.assertEqual(
            {"火": 3797, "水": 2426, "风": 2312, "光": 863, "暗": 0},
            parse_stone_stock(reversed(boxes), FRAME_W, FRAME_H),
        )

    def test_rejects_missing_duplicate_and_implausible_rows(self):
        good = stock_boxes([1, 2, 3, 4, 5])
        for boxes in (
            good[:2] + good[3:],
            good + [box("55", x=0.931, y=0.171)],
            good[:4] + stock_boxes([2_000_001], start_y=0.249),
            good[:4] + [box("K", x=0.92, y=0.249)],
            stock_boxes([1, 2, 3, 4, 5], start_y=0.12, gap=0.062),
        ):
            with self.subTest(boxes=boxes):
                self.assertIsNone(parse_stone_stock(boxes, FRAME_W, FRAME_H))

    def test_retries_a_missed_read_and_requires_two_matching_modal_frames(self):
        page = SimpleNamespace(modal_page=True, frame=object(), width=FRAME_W, height=FRAME_H)
        boxes = stock_boxes([10, 9, 8, 7, 0])
        task = SimpleNamespace(
            _ocr_threshold=lambda: 0.5,
            ocr=Mock(side_effect=[[], boxes, boxes]),
            _read=Mock(return_value=page),
            sleep=Mock(),
        )
        stock, final = DailySettlementTask._read_stone_stock(task, page)
        self.assertEqual({"火": 10, "水": 9, "风": 8, "光": 7, "暗": 0}, stock)
        self.assertIs(page, final)
        self.assertEqual(3, task.ocr.call_count)
        for entry in task.ocr.call_args_list:
            self.assertIs(entry.kwargs.get("frame_processor"), mask_dim_stone_stock_backdrop)

    def test_mask_dim_stone_stock_backdrop_drops_dim_badges_and_keeps_bright_digits(self):
        crop = np.zeros((20, 40, 3), dtype=np.uint8)
        crop[4:14, 4:18] = (255, 255, 255)
        crop[6:12, 18:22] = (180, 180, 180)
        crop[8:16, 26:34] = (59, 57, 56)
        crop[2:6, 34:39] = (95, 85, 70)
        original = crop.copy()

        masked = mask_dim_stone_stock_backdrop(crop)

        np.testing.assert_array_equal(crop, original)
        self.assertTrue(np.all(masked[4:14, 4:18] == 255))
        self.assertTrue(np.all(masked[6:12, 18:22] == 180))
        self.assertTrue(np.all(masked[8:16, 26:34] == 0))
        self.assertTrue(np.all(masked[2:6, 34:39] == 0))

    def test_closed_modal_never_reads_background_amounts(self):
        page = SimpleNamespace(modal_page=False)
        task = SimpleNamespace(ocr=Mock())
        self.assertEqual((None, page), DailySettlementTask._read_stone_stock(task, page))
        task.ocr.assert_not_called()

    def test_modal_title_tolerates_middle_dot_punctuation_and_rejects_unrelated_titles(self):
        for title, expected in (
            ("圣石洞穴 设置", ROW_STONE),
            ("圣石洞穴·设置", ROW_STONE),
            ("圣石洞穴・设置", ROW_STONE),
            ("圣石洞穴.设置", ROW_STONE),
            ("狩猎场·设置", ROW_HUNT),
            ("哥布林遗迹·设置", ROW_GOBLIN),
            ("史莱姆王国·设置", ROW_SLIME),
            ("圣石洞穴极难设置", None),
            ("购买设置", None),
        ):
            with self.subTest(title=title):
                view = screen(
                    box(title, 0.50, 0.25),
                    box("极难", 0.64, 0.30),
                )
                self.assertEqual(expected, view.modal_name)
                self.assertEqual(expected is not None, view.modal_page)
                if expected is not None:
                    self.assertIsNotNone(view.modal_tab("极难")[1])
                else:
                    self.assertIsNone(view.modal_tab("极难")[1])

    def test_stone_stock_recovers_mid_read_modal_glitch_but_stops_on_settlement(self):
        good = SimpleNamespace(
            modal_page=True, settlement_page=False, paid=False,
            frame=object(), width=FRAME_W, height=FRAME_H,
        )
        glitch = SimpleNamespace(
            modal_page=False, settlement_page=False, paid=False,
            frame=object(), width=FRAME_W, height=FRAME_H,
        )
        back_to_settlement = SimpleNamespace(
            modal_page=False, settlement_page=True, paid=False,
            frame=object(), width=FRAME_W, height=FRAME_H,
        )
        boxes = stock_boxes([28041, 26149, 27861, 28092, 32712])

        # Frame 0 ok -> Frame 1 transient title glitch (skipped, no OCR) -> Frame 2 ok matches!
        task = SimpleNamespace(
            _ocr_threshold=lambda: 0.5,
            ocr=Mock(side_effect=[boxes, boxes]),
            _read=Mock(side_effect=[glitch, good]),
            sleep=Mock(),
        )
        stock, final = DailySettlementTask._read_stone_stock(task, good)
        self.assertEqual(
            {"火": 28041, "水": 26149, "风": 27861, "光": 28092, "暗": 32712},
            stock,
        )
        self.assertIs(good, final)
        self.assertEqual(2, task.ocr.call_count)

        # Returning to settlement page mid-read still aborts immediately without retrying.
        task_exit = SimpleNamespace(
            _ocr_threshold=lambda: 0.5,
            ocr=Mock(side_effect=[boxes]),
            _read=Mock(side_effect=[back_to_settlement]),
            sleep=Mock(),
        )
        self.assertEqual(
            (None, back_to_settlement),
            DailySettlementTask._read_stone_stock(task_exit, good),
        )
        self.assertEqual(1, task_exit.ocr.call_count)

    def test_set_count_corrects_max_overshoot_and_retries_lost_clicks_and_missing_counts(self):
        from src.tasks.daily_settlement_vision import MAX_X, MIN_X, PLUS_TEN_X, PLUS_X

        for maximum, missed, hidden in ((10, 0, 0), (50, 0, 1), (1, 2, 2)):
            with self.subTest(maximum=maximum, missed=missed, hidden=hidden):
                state = {"count": 1, "missed": missed, "hidden": hidden}
                task = object.__new__(DailySettlementTask)
                task.sleep = Mock()
                clicks = []

                def read():
                    count = state["count"] if state["hidden"] == 0 else None
                    state["hidden"] = max(0, state["hidden"] - 1)
                    return SimpleNamespace(
                        settlement_page=True, paid=False,
                        row_state=lambda _: "active", row_count=lambda _: count,
                        row_sublabel=lambda _: "光明洞穴·极难" if clicks else "光明洞穴极难",
                        row_action_point=lambda _, x: (x, .5),
                    )

                def click(point, **_):
                    x = point[0]
                    clicks.append(x)
                    if state["missed"]:
                        state["missed"] -= 1
                    elif x == MAX_X:
                        state["count"] = maximum
                    elif x == MIN_X:
                        state["count"] = 0
                    else:
                        state["count"] += 10 if x == PLUS_TEN_X else 1

                task._read, task._click = read, click
                self.assertTrue(task._set_count(ROW_STONE, 10, use_max=True))
                self.assertEqual(10, state["count"])
                self.assertEqual(1, clicks.count(MAX_X))
                if maximum == 50:
                    self.assertEqual([MAX_X, MIN_X, PLUS_TEN_X], clicks)
                self.assertTrue(set(clicks) <= {MAX_X, MIN_X, PLUS_TEN_X, PLUS_X})

    def test_set_count_relocates_unsent_clicks_and_bounds_no_progress(self):
        def make_view(count, sublabel="风之洞穴·极难"):
            return SimpleNamespace(
                settlement_page=True,
                paid=False,
                row_state=lambda _row: "active",
                row_count=lambda _row: count,
                row_sublabel=lambda _row: sublabel,
                row_action_point=lambda _row, _x: (0.835, 0.50),
            )

        task = object.__new__(DailySettlementTask)
        task.info_set = Mock()
        task.sleep = Mock()
        task._click = Mock(side_effect=[InputTargetChanged("未发送"), None])
        task._read = Mock(side_effect=[make_view(1), make_view(1), make_view(10)])
        self.assertTrue(task._set_count(ROW_STONE, 10, use_max=True))
        self.assertEqual(2, task._click.call_count)
        self.assertEqual(3, task._read.call_count)
        task._click = Mock()
        task._read = Mock(return_value=make_view(1))
        self.assertFalse(task._set_count(ROW_STONE, 10))
        self.assertEqual(3, task._click.call_count)


class FooterRecognitionTest(unittest.TestCase):
    def fixture(self, name="three_costs.png", height=1080):
        frame = cv2.imread(str(Path(__file__).parent / "fixtures/daily_settlement" / name))
        if height != FRAME_H:
            frame = cv2.resize(
                frame, (round(FRAME_W * height / FRAME_H), height),
                interpolation=cv2.INTER_AREA if height < FRAME_H else cv2.INTER_LINEAR,
            )
        return frame

    def view(self, frame, *, button=None, extra=()):
        labels = [box("每日结算", .18, .04), box(ROW_STONE, .18, .457),
                  button or box("一键进行", .787, .948, .051), *extra]
        for label in labels:
            label.x *= frame.shape[1] / FRAME_W
            label.width *= frame.shape[1] / FRAME_W
            label.y *= frame.shape[0] / FRAME_H
            label.height *= frame.shape[0] / FRAME_H
        return SettlementScreen(frame, labels)

    def test_shifted_material_and_three_currencies_at_five_sizes(self):
        for name, costs in (("three_costs.png", {"base": 30, "rice": 180, "torch": 6}),
                            ("rice_torch_base.png", {"rice": 180, "torch": 6, "base": 30}),
                            ("shifted_base.png", {"base": 30})):
            for height in (720, 900, 1080, 1440, 2160):
                with self.subTest(name=name, height=height):
                    reader = Mock(side_effect=[[(str(value), .99)] for value in costs.values()])
                    button = (box("一键进行", .7974, .949074, .05417)
                              if name == "shifted_base.png" else None)
                    self.assertEqual(costs, footer_costs(
                        self.view(self.fixture(name, height), button=button), reader,
                    ))

    def test_footer_reads_independently_of_top_capsules_and_row_icons(self):
        frame = self.fixture()
        frame[:78] = 0
        frame[491:516, 1745:1769] = 0
        reader = Mock(side_effect=[[("30", .99)], [("180", .99)], [("6", .99)]])
        self.assertEqual({"base": 30, "rice": 180, "torch": 6},
                         footer_costs(self.view(frame), reader))

    def test_currency_groups_can_appear_in_any_order_at_five_sizes(self):
        original = self.fixture()
        segments = [(key, value, original[1005:1045, left:right].copy())
                    for key, value, left, right in (("base", 30, 1588, 1644),
                                                    ("rice", 180, 1654, 1723),
                                                    ("torch", 6, 1730, 1779))]
        for size in (1, 2, 3):
            for order in permutations(segments, size):
                frame = original.copy()
                frame[1005:1045, 1588:1790] = original[1040, 1785]
                x = 1588
                for _, _, tile in order:
                    frame[1005:1045, x:x + tile.shape[1]] = tile
                    x += tile.shape[1] + 5
                for height in (720, 900, 1080, 1440, 2160):
                    expected = {key: value for key, value, _ in order}
                    with self.subTest(costs=expected, height=height):
                        scaled = cv2.resize(frame, (round(height * 16 / 9), height))
                        reader = Mock(side_effect=[[(str(v), .99)] for v in expected.values()])
                        self.assertEqual(expected, footer_costs(self.view(scaled), reader))

    def test_footer_requires_unique_known_icons_and_complete_ends(self):
        original = self.fixture()
        centers = (1603, 1666, 1743)
        tiles = [original[1011:1039, x - 13:x + 14].copy() for x in centers]
        for case in ("duplicate", "split_duplicate", "unknown", "right_ink", "truncated",
                     "banner", "disabled", "wide_title", "merged_title", "paid"):
            with self.subTest(case=case):
                frame = original.copy()
                button, extra = None, ()
                if case in ("duplicate", "split_duplicate"):
                    order = {"duplicate": (0, 0, 2), "split_duplicate": (2, 1, 2)}[case]
                    for x, index in zip(centers, order):
                        frame[1011:1039, x - 13:x + 14] = tiles[index]
                elif case == "unknown":
                    frame[1011:1039, 1590:1617] = frame[1040, 1603]
                    cv2.fillConvexPoly(frame, np.array([(1593, 1023), (1603, 1014),
                                                       (1613, 1023), (1603, 1035)]), (220, 198, 70))
                elif case == "right_ink":
                    frame[1018:1031, 1796:1805] = (40, 150, 230)
                elif case == "truncated":
                    frame[995:1058, 1770:] = 0
                elif case == "banner":
                    frame[28:68, 420:1490] = (20, 50, 230)
                elif case == "disabled":
                    frame[1035:1047, 1480:1550] = 85
                elif case == "wide_title":
                    button = box("一键进行", .823, .948, .125)
                elif case == "merged_title":
                    button = box("一键进行", .823, .948, .05)
                elif case == "paid":
                    extra = (box("钻石购买", .5, .5),)
                reader = Mock()
                self.assertIsNone(footer_costs(
                    self.view(frame, button=button, extra=extra), reader,
                ))
                reader.assert_not_called()

    def test_empty_footer_requires_a_complete_button(self):
        frame = self.fixture()
        frame[1005:1045, 1580:1780] = frame[1025, 1785]
        reader = Mock()
        self.assertEqual({}, footer_costs(self.view(frame), reader))
        frame[995:1058, 1770:] = 0
        self.assertIsNone(footer_costs(self.view(frame), reader))
        reader.assert_not_called()


class SettlementFlowTest(unittest.TestCase):
    def rice_view(self, row, label):
        return screen(
            box("每日结算", .18, .04), box("一键进行", .81, .95),
            box(row, .18, .235), box(label, .18, .275),
            box(ROW_STONE, .18, .46), box("风之洞穴·极难", .18, .50),
        )

    def test_extreme_rice_row_skips_settings_but_keeps_submission_check(self):
        for row in (ROW_GOBLIN, ROW_SLIME):
            self.task._read.return_value = self.rice_view(row, row + "，极难")
            self.assertTrue(self.task._configure_rice_row(row))
            self.assertEqual(self.task._rice_labels[row], (None, "极难"))
        self.task.operate_click.assert_not_called()

    def test_rice_difficulty_can_recover_on_fifth_retry(self):
        missing = self.rice_view(ROW_GOBLIN, ROW_GOBLIN)
        good = self.rice_view(ROW_GOBLIN, "哥布林遗迹·极难")
        self.task._read.side_effect = [missing] * 5 + [good]
        self.assertTrue(self.task._configure_rice_row(ROW_GOBLIN))
        self.assertEqual(self.task._read.call_count, 6)
        self.task.operate_click.assert_not_called()

    def test_ambiguous_difficulty_stops_after_five_retries(self):
        self.task._read.return_value = self.rice_view(ROW_GOBLIN, "困难 极难")
        self.assertFalse(self.task._configure_rice_row(ROW_GOBLIN))
        self.assertEqual(self.task._read.call_count, 6)
        self.task.operate_click.assert_not_called()

    def test_other_row_extreme_does_not_skip_difficulty_change(self):
        self.task._read.return_value = self.rice_view(ROW_GOBLIN, "哥布林遗迹·困难")
        self.task._open_settings = Mock(return_value=None)
        self.assertFalse(self.task._configure_rice_row(ROW_GOBLIN))
        self.task._open_settings.assert_called_once()

    def test_explicit_hunt_stage_still_needs_settings(self):
        self.task.config.update({"每日结算狩猎场关卡": "野猪洞穴", "每日结算狩猎场难度": "极难"})
        self.task._read.return_value = self.rice_view(ROW_HUNT, "其他洞穴·极难")
        self.task._open_settings = Mock(return_value=None)
        self.assertFalse(self.task._configure_rice_row(ROW_HUNT))
        self.task._open_settings.assert_called_once()

    def test_entry_clears_counts_before_planning_with_any_talent_cost_or_unreadable_footer(self):
        view = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                      box(ROW_HUNT, .18, .12))
        self.task._enter_settlement = Mock(return_value=view)
        self.task._stable_balances = Mock(return_value=(view, (180, 60)))
        self.task._set_count = Mock(return_value=True)
        self.task._read.return_value = view
        self.task._spend_rice = Mock(return_value={ROW_HUNT: 1})
        self.task._spend_torches = Mock(return_value=(None, 0, 0))
        self.task._one_click = Mock(return_value=True)
        self.task._return_home = Mock(return_value=True)
        for costs in (None, {"base": 20}):
            self.task._set_count.reset_mock()
            self.task._read_costs = Mock(return_value=(view, costs))
            self.assertTrue(self.task._run_settlement())
            self.assertEqual(4, self.task._set_count.call_count)
            self.task._one_click.assert_called_with(
                (180, 60), {ROW_HUNT: 1}, (None, 0, 0), costs or {},
            )

    def test_default_plan_uses_one_hunt_and_gold_regardless_of_badges(self):
        view = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                      box(ROW_HUNT, .18, .15), box(ROW_GOBLIN, .18, .29))
        self.task._read.return_value = view
        self.task._configure_rice_row = Mock(return_value=True)
        self.task._set_count = Mock(return_value=True)
        self.task._read_rice_badges = Mock(side_effect=AssertionError("固定方案不读取 UP"))
        for balance, hunt, gold in ((5, 0, 0), (6, 1, 0), (90, 1, 14), (180, 1, 29)):
            with self.subTest(balance=balance):
                self.assertEqual(self.task._spend_rice(balance),
                                 {ROW_HUNT: hunt, ROW_GOBLIN: gold, ROW_SLIME: 0})
        book = plans.load_book({"每日结算米饭策略": "自定义刷取方案"})
        self.assertIn(book["plans"][book["active"]], plans.preset_plans())

    def setUp(self):
        class Task(DailySettlementTask):
            config = {}

        self.task = object.__new__(Task)
        self.task._scope = "1"
        self.task._rice_labels = {}
        self.task.info_set = Mock()
        self.task.log_warning = Mock()
        self.task.screenshot = Mock()
        self.task.save_frame = Mock()
        self.task.sleep = Mock()
        self.task._read = Mock()
        self.task._stop = Mock(return_value=False)
        self.task._top = lambda v: v
        self.task.click_relocating_unsent = lambda fn: fn()
        self.task.operate_click = Mock()
        self.history = self.enterContext(patch("src.tasks.DailySettlementTask.run_history"))
        self.history.day_start_ts.return_value = 1
        self.record = {}
        self.history.read_stage.side_effect = lambda *_: self.record.copy()

        def save(_task, _name, state, *, scope, evidence):
            self.record.update(state=state, scope=scope, time=4, evidence=evidence)

        self.history.save_stage.side_effect = save

    def test_plan_reserve_and_locked_target_fallback(self):
        plan = {
            "name": "留米饭",
            "reserve": 12,
            "rules": [],
            "fallback": [plans.step("hunt", "budget", 18), plans.step("exp")],
        }
        self.task.config.update(
            {
                "每日结算米饭策略": "自定义刷取方案",
                plans.PLAN_KEY: json.dumps({"version": 1, "active": 0, "plans": [plan]}),
            }
        )
        view = screen(
            box("每日结算", 0.18, 0.04),
            box("一键进行", 0.82, 0.95),
            box(ROW_HUNT, 0.18, 0.12),
            box(ROW_SLIME, 0.18, 0.34),
            box("完成前置后可解锁", 0.40, 0.37),
        )
        self.task._read.return_value = view
        self.task._configure_rice_row = Mock(return_value=True)
        self.task._set_count = Mock(return_value=True)
        self.assertEqual(self.task._spend_rice(60), {ROW_HUNT: 8, ROW_GOBLIN: 0, ROW_SLIME: 0})
        self.task._set_count.assert_called_once_with(ROW_HUNT, 8, use_max=False)

        self.task._read.return_value = screen(
            box("每日结算", .18, .04), box("一键进行", .82, .95), box(ROW_HUNT, .18, .12),
        )
        self.task._set_count.reset_mock()
        self.assertIsNone(self.task._spend_rice(60))
        self.task._set_count.assert_not_called()

    def test_unconfirmed_rice_settings_stop_before_count_changes(self):
        self.task._read.return_value = screen(
            box("每日结算", .18, .04), box("一键进行", .82, .95), box(ROW_GOBLIN, .18, .29),
        )
        self.task.config["每日结算米饭策略"] = "哥布林遗迹 MAX"
        self.task._open_settings = Mock(return_value=None)
        self.task._set_count = Mock()
        self.assertIsNone(self.task._spend_rice(60))
        self.task._set_count.assert_not_called()

    def test_entry_rechecks_home_before_using_fallback_point(self):
        self.task.prepare_home = Mock(return_value=True)
        self.task._read.return_value = screen()
        self.task._frame_confirms_home = Mock(return_value=False)
        self.task._click_reference = Mock()
        self.assertIsNone(self.task._enter_settlement())
        self.task._click_reference.assert_not_called()
        self.task.operate_click.assert_not_called()

    def test_submit_checks_cost_and_cave_and_persists_before_uncertain_input(self):
        view = Mock(paid=False, button=(0.8, 0.95), button_enabled=True)
        view.balances.return_value = (60, 60)
        self.task._stable_balances = lambda _: (view, (60, 60))
        plan = dict.fromkeys((ROW_HUNT, ROW_GOBLIN, ROW_SLIME), 0)
        self.task._counts = lambda _: {**plan, ROW_STONE: 10}
        view.row_sublabel.return_value = "黑暗洞穴·极难"
        torch = (("黑暗洞穴", "极难"), 10, 60)
        for cost, cave in ((59, "黑暗洞穴·极难"), (60, "光明洞穴·极难")):
            self.task._costs = lambda _: {"torch": cost}
            view.row_sublabel.return_value = cave
            self.assertFalse(self.task._one_click((60, 60), plan, torch, {}))
        self.task.operate_click.assert_not_called()
        view.row_sublabel.return_value = "黑暗洞穴·极难"

        def disconnect(*_, **__):
            self.assertEqual(self.record["evidence"]["phase"], "armed")
            self.assertEqual(self.record["evidence"]["costs"], [0, 60])
            raise RuntimeError("连接断开")

        self.task.operate_click.side_effect = disconnect
        with self.assertRaisesRegex(RuntimeError, "连接断开"):
            self.task._one_click((60, 60), plan, torch, {})
        self.task.operate_click.assert_called_once()

    def test_submit_accepts_regeneration_and_unreadable_footer_with_exact_free_plan(self):
        rice = {ROW_HUNT: 1, ROW_GOBLIN: 0, ROW_SLIME: 0}
        wanted = {**rice, ROW_STONE: 10}
        self.task.config["每日结算执行等待秒数"] = 0
        self.task._reconcile_settlement = Mock(return_value=True)
        self.task._cancel_paid_prompt = Mock(return_value=True)
        for change, succeeds in (({}, True), ({"costs": None}, True),
                                 ({"costs": {"base": 20, "rice": 6, "torch": 60}}, True),
                                 ({"balances": (5, 60)}, False),
                                 ({"balances": (7, 59)}, False),
                                 ({"counts": {**wanted, ROW_STONE: 11}}, False),
                                 ({"counts": {**wanted, ROW_SLIME: None}}, False),
                                 ({"enabled": False}, False), ({"paid": True}, False),
                                 ({"costs": {"rice": 6, "torch": 66}}, False)):
            with self.subTest(change=change):
                self.record.clear()
                case = dict(balances=(7, 60), counts=wanted, enabled=True, paid=False,
                            costs={"rice": 6, "torch": 60}) | change
                view = Mock(settlement_page=True, paid=case["paid"], button=(.8, .95),
                            button_enabled=case["enabled"])
                view.balances.return_value = case["balances"]
                view.row_sublabel.return_value = "光明洞穴，极难"
                self.task._read.return_value = view
                self.task._stable_balances = lambda _: (view, case["balances"])
                self.task._counts = lambda _: case["counts"]
                self.task._costs = lambda _: case["costs"]
                self.task.operate_click.reset_mock()
                self.assertEqual(succeeds, self.task._one_click(
                    (6, 60), rice, (("光明洞穴", "极难"), 10, 60), {"base": 30},
                ))
                self.assertEqual(int(succeeds), self.task.operate_click.call_count)
                if succeeds:
                    self.assertEqual([7, 60], self.record["evidence"]["before"])
                else:
                    self.assertEqual({}, self.record)
        self.task._cancel_paid_prompt.assert_called_once()

    def test_hidden_zero_rows_rely_on_footer_costs_and_keep_guards(self):
        rice = {ROW_HUNT: 1, ROW_GOBLIN: 14, ROW_SLIME: 0}
        torch = (("光明洞穴", "极难"), 20, 120)
        self.task.config["每日结算执行等待秒数"] = 0
        self.task._reconcile_settlement = Mock(return_value=True)
        for states, counts, costs, plan_rice, plan_torch, succeeds in (
            ({ROW_HUNT: "active", ROW_GOBLIN: "active", ROW_SLIME: "missing", ROW_STONE: "active"},
             {ROW_HUNT: 1, ROW_GOBLIN: 14, ROW_SLIME: None, ROW_STONE: 20},
             {"rice": 90, "torch": 120, "base": 30}, rice, torch, True),
            ({ROW_HUNT: "active", ROW_GOBLIN: "active", ROW_SLIME: "missing", ROW_STONE: "active"},
             {ROW_HUNT: 1, ROW_GOBLIN: 14, ROW_SLIME: None, ROW_STONE: 20},
             None, rice, torch, False),
            ({ROW_HUNT: "active", ROW_GOBLIN: "active", ROW_SLIME: "missing", ROW_STONE: "active"},
             {ROW_HUNT: 1, ROW_GOBLIN: 14, ROW_SLIME: None, ROW_STONE: 20},
             {"rice": 96, "torch": 120, "base": 30}, rice, torch, False),
            ({ROW_HUNT: "active", ROW_GOBLIN: "active", ROW_SLIME: "active", ROW_STONE: "active"},
             {ROW_HUNT: 1, ROW_GOBLIN: 14, ROW_SLIME: None, ROW_STONE: 20},
             {"rice": 90, "torch": 120, "base": 30}, rice, torch, False),
            ({ROW_HUNT: "active", ROW_GOBLIN: "missing", ROW_SLIME: "active", ROW_STONE: "active"},
             {ROW_HUNT: 1, ROW_GOBLIN: None, ROW_SLIME: 0, ROW_STONE: 20},
             {"rice": 90, "torch": 120, "base": 30}, rice, torch, False),
            (dict.fromkeys((*RICE_ROWS, ROW_STONE), "missing"),
             dict.fromkeys((*RICE_ROWS, ROW_STONE), None),
             {"base": 30}, dict.fromkeys(RICE_ROWS, 0), (None, 0, 0), False),
        ):
            with self.subTest(states=states, costs=costs):
                self.record.clear()
                view = Mock(settlement_page=True, paid=False, button=(.8, .95), button_enabled=True)
                view.balances.return_value = (90, 120)
                view.row_state.side_effect = states.get
                view.row_count.side_effect = counts.get
                view.row_sublabel.return_value = "光明洞穴极难"
                self.task._read.return_value = view
                self.task._stable_balances = lambda _: (view, (90, 120))
                self.task._costs = lambda _: costs
                self.task.operate_click.reset_mock()
                self.assertEqual(
                    succeeds,
                    self.task._one_click((90, 120), plan_rice, plan_torch, {"base": 30}),
                )
                self.assertEqual(int(succeeds), self.task.operate_click.call_count)

        partial_done = Mock(settlement_page=True, button_enabled=False)
        partial_done.row_state.side_effect = {
            ROW_HUNT: "done", ROW_GOBLIN: "done", ROW_SLIME: "missing", ROW_STONE: "done",
        }.get
        self.assertTrue(self.task._finished(partial_done))
        all_missing = Mock(settlement_page=True, button_enabled=False)
        all_missing.row_state.return_value = "missing"
        self.assertFalse(self.task._finished(all_missing))

        for clear_cost, enabled, ok in (
            ({"base": 30}, True, True),
            (None, False, True),
            ({"base": 30, "rice": 6}, True, False),
            (None, True, False),
        ):
            with self.subTest(clear_cost=clear_cost, enabled=enabled):
                view = Mock(settlement_page=True, paid=False, button_enabled=enabled)
                view.row_state.side_effect = {
                    ROW_HUNT: "active", ROW_GOBLIN: "active",
                    ROW_SLIME: "missing", ROW_STONE: "active",
                }.get
                self.task._enter_settlement = Mock(return_value=view)
                self.task._top = lambda v: v
                self.task._stable_balances = Mock(return_value=(view, (90, 120)))
                self.task._set_count = Mock(side_effect=lambda r, _c: r != ROW_SLIME)
                self.task._read.return_value = view
                self.task._read_costs = Mock(return_value=(view, clear_cost))
                self.task._spend_rice = Mock(
                    return_value={ROW_HUNT: 1, ROW_GOBLIN: 0, ROW_SLIME: 0}
                )
                self.task._spend_torches = Mock(return_value=(None, 0, 0))
                self.task._one_click = Mock(return_value=True)
                self.task._return_home = Mock(return_value=True)
                self.assertEqual(ok, self.task._run_settlement())

    def test_settlement_returns_to_list_top_after_allocation_and_before_submit(self):
        view = Mock(settlement_page=True, paid=False, button_enabled=True)
        view.row_state.return_value = "active"
        self.task._read.return_value = view
        self.task._enter_settlement = Mock(return_value=view)
        self.task._stable_balances = Mock(return_value=(view, (90, 120)))
        self.task._set_count = Mock(return_value=True)
        self.task._read_costs = Mock(return_value=(view, {"base": 30}))
        self.task._return_home = Mock(return_value=True)
        steps = []
        self.task._top = lambda current: steps.append("top") or current
        self.task._spend_rice = lambda _: steps.append("rice") or {ROW_HUNT: 1}
        self.task._spend_torches = lambda _: steps.append("torch") or (None, 0, 0)
        self.task._one_click = lambda *_: steps.append("submit") or True
        self.assertTrue(self.task._run_settlement())
        self.assertEqual(["top", "rice", "torch", "top", "submit"], steps)

    def test_unsent_submission_refreshes_durable_baseline_before_second_dispatch(self):
        rice = {ROW_HUNT: 1, ROW_GOBLIN: 0, ROW_SLIME: 0}
        view = Mock(settlement_page=True, paid=False, button=(.8, .95), button_enabled=True)
        self.task._stable_balances = lambda _: (view, view.balances())
        self.task._counts = lambda _: {**rice, ROW_STONE: 0}
        self.task._costs = Mock(side_effect=[{"base": 30, "rice": 6}, {"base": 20, "rice": 6}])
        view.balances = Mock(return_value=(6, 0))
        self.task.click_relocating_unsent = lambda fn: retry_unsent_step(self.task, fn)
        snapshots = []

        def click(*_, **__):
            snapshots.append(self.record["evidence"].copy())
            if len(snapshots) == 1:
                view.balances.return_value = (7, 0)
                raise InputTargetChanged("未发送")
            raise RuntimeError("投递途中断连")

        self.task.operate_click.side_effect = click
        with self.assertRaisesRegex(RuntimeError, "投递途中断连"):
            self.task._one_click((6, 0), rice, (None, 0, 0), {"base": 30})
        self.assertEqual([[6, 0], [7, 0]], [s["before"] for s in snapshots])
        self.assertEqual([30, 20], [s["footer"]["base"] for s in snapshots])
        self.assertEqual("armed", self.record["evidence"]["phase"])

    def test_reconcile_terminal_states_and_resubmission(self):
        view = Mock(settlement_page=True, paid=False, reward_dismiss=None, button_enabled=True)
        view.row_state.return_value = "active"
        self.task._read.return_value = view
        self.task._finished = Mock(return_value=False)
        data = {
            "phase": "submitted",
            "before": [60, 60],
            "costs": [6, 60],
            "rows": {ROW_HUNT: 1, ROW_STONE: 10},
            "footer": {"rice": 6, "torch": 60},
        }
        self.task._counts = lambda _: data["rows"]
        self.task._costs = lambda _: data["footer"]
        record = {"time": 4, "state": "pending", "scope": "1", "evidence": data}
        for balances, phase, outcome in (
            ((60, 60), "not_executed", "retry"),
            ((55, 0), "verified", True),
            ((50, 0), "verified", True),
        ):
            self.task._stable_balances = lambda _: (view, balances)
            view.balances.return_value = balances
            self.assertEqual(self.task._reconcile_settlement(record, view, True), outcome)
            self.assertEqual(self.record["evidence"]["phase"], phase)
        data["phase"] = "over_consumed"
        self.assertTrue(self.task._reconcile_settlement(record, view))
        self.assertEqual(self.task._reconcile_settlement(dict(record, scope="0"), view), "retry")
        self.history.default_store.return_value.retire_stages.assert_called_once()

        self.task._stable_balances = lambda _: None
        view.balances.return_value = None
        data["phase"] = "submitted"
        self.assertFalse(self.task._reconcile_settlement(record, view))
        data["phase"] = "rewarded"
        self.assertTrue(self.task._reconcile_settlement(record, view))
        self.assertEqual(self.record["evidence"]["phase"], "verified_soft")

    def test_submission_waits_for_delayed_and_multiple_rewards_or_stable_completion(self):
        for gap, rewards in ((0.5, 1), (3.0, 1), (0, 0), (0.5, 2)):
            with self.subTest(gap=gap, rewards=rewards):
                self.record.clear()
                clock = [0.0]
                submitted = [None]
                dismissed = []
                page = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                              box("0/180", .75, .028), box("0/60", .83, .028))
                reward = screen(box("REWARD", .5, .31), box("点击画面即可返回。", .5, .91))
                before = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                                box("6/180", .75, .028), box("0/60", .83, .028))
                before.frame[1020:1060, 1500:1600] = 220
                progress = screen(box("正在进行每日结算。"))

                def read():
                    if submitted[0] is None:
                        return before
                    since = dismissed[-1] if dismissed else submitted[0]
                    elapsed = clock[0] - since
                    if not dismissed and elapsed < 0.5:
                        return progress
                    if len(dismissed) < rewards and elapsed >= gap + 0.5:
                        return reward
                    return page

                def click(*_, name=None, **__):
                    if name == "每日结算 一键进行":
                        submitted[0] = clock[0]
                    elif name == "每日结算 关闭奖励":
                        dismissed.append(clock[0])

                def sleep(seconds):
                    clock[0] += seconds

                self.task.sleep.side_effect = sleep
                self.task._read.side_effect = read
                self.task.operate_click.side_effect = click
                self.task._finished = lambda view: view is page
                rice = {ROW_HUNT: 1, ROW_GOBLIN: 0, ROW_SLIME: 0}
                self.task._counts = lambda _: {**rice, ROW_STONE: 0}
                self.task._costs = lambda _: {"rice": 6}
                with patch("src.tasks.DailySettlementTask.monotonic",
                           side_effect=lambda: clock[0]):
                    self.assertTrue(self.task._one_click((6, 0), rice, (None, 0, 0), {}))
                self.assertEqual(rewards, len(dismissed))
                self.assertEqual("verified", self.record["evidence"]["phase"])
                if not rewards:
                    self.assertGreaterEqual(clock[0] - submitted[0], 5.0)

    def test_late_reward_is_dismissed_during_submission_and_recovery(self):
        reward = screen(box("REWARD", .5, .31), box("点击画面即可返回。", .5, .91))
        page = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                      box("0/180", .75, .028), box("0/60", .83, .028))
        data = {"phase": "submitted", "before": [6, 0], "costs": [6, 0]}
        for recovering in (False, True):
            with self.subTest(recovering=recovering):
                self.record.clear()
                self.task.operate_click.reset_mock()
                self.task._read.side_effect = [reward, page]
                result = self.task._reconcile_settlement(
                    {"scope": "1", "evidence": data}, reward, recovering=recovering,
                )
                self.assertTrue(result)
                self.task.operate_click.assert_called_once()
                self.assertEqual("verified", self.record["evidence"]["phase"])

    def test_resume_submitted_settlement_rechecks_stale_counts_before_replanning(self):
        reward = screen(box("REWARD", .5, .31), box("点击画面即可返回。", .5, .91))
        page = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                      box("0/180", .75, .028), box("0/60", .83, .028))
        stale = screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                       box("6/180", .75, .028), box("0/60", .83, .028),
                       box(ROW_HUNT, .18, .12))
        self.task._counts = lambda _: {ROW_HUNT: 1}
        self.task._return_home = Mock(return_value=True)
        self.task._set_count = Mock(return_value=False)
        for frames, reenter, clicks in (([reward, reward, page], False, 1),
                                        ([page], False, 0), ([stale], True, 0)):
            with self.subTest(reenter=reenter, clicks=clicks):
                self.record.update(scope="1", state="pending", evidence={
                    "phase": "submitted", "before": [6, 0], "costs": [6, 0], "rows": {ROW_HUNT: 1},
                })
                self.task._read.side_effect = frames
                self.task.operate_click.reset_mock()
                self.task._enter_settlement = Mock(return_value=page)
                self.assertTrue(self.task._run_settlement())
                self.assertEqual(self.task._enter_settlement.called, reenter)
                self.assertEqual(self.task.operate_click.call_count, clicks)
                self.task._set_count.assert_not_called()
                self.assertEqual(self.record["evidence"]["phase"], "verified")

    def test_blocked_reward_rechecks_and_avoids_taskbar(self):
        from src.compat.child_session import ChildSessionClickBlocked

        self.retry_real_inputs()
        reward = screen(box("REWARD", .5, .31), box("点击画面即可返回。", .5, .91))
        self.task.operate_click.side_effect = [ChildSessionClickBlocked(), True]
        self.task._read.return_value = reward
        self.assertIsNotNone(self.task._dismiss_reward_popup(reward, {}, 0))
        self.assertEqual(self.task._read.call_count, 2)
        self.assertEqual(self.task.operate_click.call_count, 2)
        self.assertEqual(self.task.operate_click.call_args.args, (.5, .67))

    def test_matching_extreme_stone_closes_stock_without_reselecting(self):
        page = self.rice_view(ROW_GOBLIN, "哥布林遗迹·极难")
        modal = Mock(modal_name=ROW_STONE, paid=False)
        modal.modal_resource.return_value = None
        self.task.config["每日结算圣石目标"] = "风"
        self.task._read.side_effect = [page, modal, page]
        self.task._open_settings = Mock(return_value=modal)
        self.task._close_settings = Mock(return_value=page)
        self.task._configure_modal = Mock()
        self.task._set_count = Mock(return_value=True)
        self.task._read_costs = lambda v: (v, {"torch": 6})
        self.assertEqual(self.task._spend_torches(60), (("风之洞穴", "极难"), 10, 60))
        self.task._close_settings.assert_called_once_with(modal, False)
        self.task._configure_modal.assert_not_called()

    def test_reward_dismissal_keeps_paid_unsent_and_popup_limit_guards(self):
        reward = screen(box("REWARD", .5, .31), box("点击画面即可返回。", .5, .91))
        paid = screen(box("购买"), box("取消", .4, .7))
        for view, sent, popups in ((paid, True, 0), (reward, False, 0), (reward, True, 8)):
            with self.subTest(paid=view.paid, sent=sent, popups=popups):
                self.record.clear()
                self.task._read.return_value = view
                self.task.operate_click.return_value = sent
                self.assertIsNone(self.task._dismiss_reward_popup(reward, {}, popups))
                self.assertEqual({}, self.record)

    def test_reentry_retries_unspent_active_rows_and_recognizes_completion(self):
        for changes, expected in (
            ({"phase": "armed"}, "retry"),
            ({}, "retry"),
            ({"recovering": False}, False),
            ({"phase": "rewarded"}, True),
            ({"row_state": "done"}, True),
            ({"row_state": "locked"}, False),
            ({"row_state": "missing"}, False),
            ({"count": 1}, False),
            ({"balances": (61, 60)}, "retry"),
            ({"balances": (59, 60)}, True),
            ({"balances": None}, False),
            ({"rows": {}}, False),
        ):
            with self.subTest(changes=changes):
                case = dict(
                    phase="submitted", recovering=True, balances=(60, 60),
                    row_state="active", count=0, rows={ROW_HUNT: 1, ROW_STONE: 10},
                    costs=[6, 60],
                ) | changes
                self.record.clear()
                view = Mock(settlement_page=True, paid=False, reward_dismiss=None,
                            button_enabled=False)
                view.row_state.return_value = case["row_state"]
                view.row_count.side_effect = lambda row: case["count"] if row == ROW_STONE else 0
                view.balances.return_value = case["balances"]
                self.task._read.return_value = view
                self.task._stable_balances = lambda _: (
                    (view, case["balances"]) if case["balances"] else None
                )
                self.task._finished = Mock(return_value=False)

                data = {
                    "phase": case["phase"], "before": [60, 60], "costs": case["costs"],
                    "rows": case["rows"],
                    "footer": {"rice": 6, "torch": 60},
                }
                record = {"time": 4, "state": "pending", "scope": "1", "evidence": data}
                self.assertEqual(expected, self.task._reconcile_settlement(
                    record, view, case["recovering"],
                ))
                if expected == "retry":
                    self.assertEqual("not_executed", self.record["evidence"]["phase"])
                elif expected is True:
                    self.assertEqual("verified", self.record["evidence"]["phase"])
                else:
                    self.assertEqual({}, self.record)
                self.task.operate_click.assert_not_called()

    def test_base_only_recovery_distinguishes_completed_unsubmitted_and_unknown_pages(self):
        for phase in ("armed", "submitted"):
            for state, count, enabled, after, expected in (
                ("active", 0, False, (60, 60), True),
                ("done", 0, False, None, True),
                ("locked", 0, True, (61, 60), "retry"),
                ("active", 0, True, (60, 60), "retry"),
                ("active", 1, True, (60, 60), False),
                ("missing", None, False, (60, 60), False),
                ("active", 0, None, (60, 60), False),
                ("active", 0, True, None, False),
            ):
                with self.subTest(phase=phase, state=state, enabled=enabled, after=after):
                    self.record.clear()
                    view = Mock(settlement_page=True, paid=False, reward_dismiss=None,
                                button_enabled=enabled)
                    view.row_state.return_value = state
                    view.row_count.return_value = count
                    view.balances.return_value = after
                    self.task._stable_balances = lambda _: (view, after) if after else None
                    data = dict(phase=phase, before=[60, 60], costs=[0, 0],
                                rows=dict.fromkeys((*RICE_ROWS, ROW_STONE), 0))
                    self.assertEqual(expected, self.task._reconcile_settlement(
                        {"scope": "1", "evidence": data}, view, recovering=True,
                    ))
                    if expected:
                        self.assertEqual("not_executed" if expected == "retry" else
                                         "verified" if after else "verified_soft",
                                         self.record["evidence"]["phase"])
                    else:
                        self.assertFalse(self.record)
                    self.task.operate_click.assert_not_called()

    def test_return_home_requires_current_page_and_recorded_arrow(self):
        self.task.prepare_home = Mock(return_value=True)
        self.task._read.return_value = screen(box("每日结算", 0.18, 0.04))
        self.assertFalse(self.task._return_home())
        self.task.operate_click.assert_not_called()
        self.task._read.return_value = screen(
            box("每日结算", 0.18, 0.04), box("一键进行", 0.82, 0.95)
        )
        self.assertTrue(self.task._return_home())
        self.assertEqual(self.task.operate_click.call_args.args, (0.09, 0.046))
        self.assertTrue(self.task.operate_click.call_args.kwargs["require_fresh_target"])

    def test_footer_uses_the_normalized_button_inside_its_region(self):
        button = box("一 键 进 行", 0.81, 0.95)
        view = screen(box("每日结算", 0.18, 0.04), box("一键进行", 0.3, 0.4), button)
        view.frame[:] = 215
        self.assertIs(view.button_box, button)
        self.assertEqual(view.button, (0.81, 0.95))
        reader = Mock()
        self.assertIsNone(footer_costs(view, reader))
        reader.assert_not_called()

    def test_torch_option_uses_observed_unit_even_when_rice_is_empty(self):
        modal = Mock(modal_name=ROW_STONE)
        modal.modal_resource.return_value = (60, 570)
        page = Mock()
        page.row_state.return_value = "active"
        page.row_sublabel.return_value = "风之洞穴·极难"
        page.row_card_cost.return_value = 6
        self.task._open_settings = Mock(return_value=modal)
        self.task._configure_modal = Mock(return_value=("黑暗洞穴", "极难"))
        self.task._set_count = Mock(return_value=True)
        self.task._costs = lambda _: {"torch": 6}
        for option, wanted in (("只刷一次", 1), ("用完可用火把", 10)):
            self.task.config.update({"每日结算圣石目标": "暗", "每日结算火把分配": option})
            self.task._read.side_effect = [page, page]
            self.assertEqual(
                self.task._spend_torches(60), (("黑暗洞穴", "极难"), wanted, wanted * 6)
            )
            self.task._set_count.assert_called_with(ROW_STONE, wanted, use_max=wanted > 1)

    def test_cost_read_recovers_after_redraw_and_torch_row_only_plans_free_resources(self):
        page = screen(box("每日结算", .18, .04), box("一键进行", .81, .95))
        self.task._costs = Mock(side_effect=[None, {"torch": 6}])
        self.task._read.return_value = page
        self.assertEqual((page, {"torch": 6}), self.task._read_costs(page))
        self.task.sleep.assert_called_once_with(.4)

        modal = Mock(modal_name=ROW_STONE)
        modal.modal_resource.return_value = (60, 570)
        for rice_count, price, succeeds in ((0, 6, True), (1, 6, True), (0, 61, False)):
            with self.subTest(rice_count=rice_count, price=price):
                labels = [box("每日结算", .18, .04), box("一键进行", .81, .95),
                          box(ROW_STONE, .18, .46), box("1次", .695, .46),
                          box(str(price), .925, .47)]
                for row, y in zip(RICE_ROWS, (.12, .23, .34)):
                    labels += [box(row, .18, y), box(f"{rice_count}次", .695, y)]
                page = screen(*labels)
                page.frame[1030:1055, 1500:1600] = 220
                self.task.config.update({"每日结算圣石目标": "暗"})
                self.task._open_settings = Mock(return_value=modal)
                self.task._configure_modal = Mock(return_value=("黑暗洞穴", "极难"))
                self.task._set_count = Mock(return_value=True)
                self.task._costs = Mock(return_value=None)
                self.task._read.side_effect = [page, page, page, page]
                result = self.task._spend_torches(60)
                self.assertEqual((("黑暗洞穴", "极难"), 10, 60) if succeeds else None, result)
                self.task.operate_click.assert_not_called()

    def retry_real_inputs(self):
        self.task.click_relocating_unsent = lambda fn: retry_unsent_step(self.task, fn)

    def modal(self, *, point=(.5, .5), **changes):
        view = Mock(modal_name=ROW_HUNT, paid=False, settlement_page=False)
        view.modal_buttons.return_value = ((.4, .8), point)
        view.confirm_enabled.return_value = True
        view.selected_tab.return_value = "中游"
        view.choices.return_value = [("1.测试", point)]
        view.lock_at.return_value = False
        view.radio_selected.return_value = True
        return view.configure_mock(**changes) or view

    def test_settings_clicks_relocate_after_unsent_input(self):
        self.retry_real_inputs()
        first, moved = self.modal(), self.modal(point=(.6, .6))
        for closing in (False, True):
            with self.subTest(closing=closing):
                if not closing:
                    for view, point in ((first, (.5, .5)), (moved, (.6, .6))):
                        view.settlement_page = True
                        view.menu.return_value = point
                self.task.operate_click.reset_mock()
                self.task.operate_click.side_effect = [InputTargetChanged("未发送"), None]
                self.task._read.side_effect = [moved] if closing else [first, moved]
                self.task._wait_page = Mock(return_value=moved)
                result = (self.task._close_settings(first, True, level="中游", selected="1.测试")
                          if closing else self.task._open_settings(ROW_HUNT))
                self.assertIs(result, moved)
                self.assertEqual([(.5, .5), (.6, .6)],
                                 [call.args for call in self.task.operate_click.call_args_list])
                self.assertEqual(
                    closing, self.task.operate_click.call_args.kwargs["require_fresh_target"],
                )

        for tab in (True, False):
            with self.subTest(tab=tab):
                self.task.config[f"每日结算{ROW_HUNT}难度"] = "中游"
                first, moved, after = self.modal(), self.modal(point=(.6, .6)), self.modal()
                first.selected_tab.return_value = "困难" if tab else "中游"
                first.modal_tab.return_value = (None, (.5, .5))
                moved.selected_tab.return_value = "困难" if tab else "中游"
                moved.modal_tab.return_value = (None, (.6, .6))
                first.radio_selected.return_value = False
                moved.radio_selected.return_value = False
                self.task._choice = Mock(return_value=(first, "1.测试", (.5, .5)))
                self.task._read.side_effect = [first, moved, after]
                closed = Mock()
                closed.row_sublabel.return_value = "1，测试·中游"
                self.task._close_settings = Mock(return_value=closed)
                self.task.operate_click.reset_mock()
                self.task.operate_click.side_effect = [InputTargetChanged("未发送"), None]
                self.assertEqual((None if tab else "1.测试", "中游"),
                                 self.task._configure_modal(
                                     ROW_HUNT, first, None if tab else "1.测试"))
                self.assertEqual([(.5, .5), (.6, .6)],
                                 [call.args for call in self.task.operate_click.call_args_list])

    def test_settings_confirm_retry_rejects_drift(self):
        self.retry_real_inputs()
        for drift in ("row", "paid", "buttons", "enabled", "tab", "missing",
                      "locked", "selected", "closed"):
            with self.subTest(drift=drift):
                first, moved = self.modal(), self.modal()
                if drift == "row":
                    moved.modal_name = ROW_STONE
                elif drift == "paid":
                    moved.paid = True
                elif drift == "buttons":
                    moved.modal_buttons.return_value = None
                elif drift == "enabled":
                    moved.confirm_enabled.return_value = False
                elif drift == "tab":
                    moved.selected_tab.return_value = "困难"
                elif drift == "missing":
                    moved.choices.return_value = []
                elif drift == "locked":
                    moved.lock_at.return_value = True
                elif drift == "selected":
                    moved.radio_selected.return_value = False
                else:
                    moved.modal_name = None
                    moved.settlement_page = True
                self.task._read.side_effect = None
                self.task._read.return_value = moved
                self.task.operate_click.reset_mock()
                self.task.operate_click.side_effect = InputTargetChanged("未发送")
                self.assertIsNone(self.task._close_settings(
                    first, True, level="中游", selected="1.测试"))
                self.task.operate_click.assert_called_once()

    def test_settings_cancel_accepts_already_closed_modal(self):
        self.retry_real_inputs()
        page = screen(box("每日结算", .18, .04), box("一键进行", .81, .95))
        self.task._read.return_value = page
        self.task._wait_page = Mock(return_value=page)
        self.task.operate_click.side_effect = InputTargetChanged("未发送")
        self.assertIs(self.task._close_settings(self.modal(), False), page)
        self.task.operate_click.assert_called_once()

    def test_paid_prompt_cancel_relocates_and_only_clicks_cancel(self):
        self.retry_real_inputs()
        first = screen(box("购买"), box("取消", .4, .7), box("确认", .6, .7))
        moved = screen(box("购买"), box("取消", .3, .6), box("确认", .6, .7))
        self.task._read.side_effect = [moved, screen()]
        self.task.operate_click.side_effect = [InputTargetChanged("未发送"), None]
        self.assertTrue(self.task._cancel_paid_prompt(first))
        clicks = self.task.operate_click.call_args_list
        self.assertEqual([(.4, .7), (.3, .6)], [c.args for c in clicks])
        self.assertTrue(all(c.kwargs["require_fresh_target"] for c in clicks))
        self.task._read.side_effect = None
        self.task._read.return_value = first
        self.task.operate_click.reset_mock()
        self.task.operate_click.side_effect = None
        self.assertIsNone(self.task._dismiss_reward_popup(first, {}, 0))
        self.task._stop.assert_called_once()
        self.assertEqual({}, self.record)

    def test_reward_dismiss_unsent_branches(self):
        self.retry_real_inputs()
        reward = screen(box("REWARD", .5, .31), box("点击画面即可返回。", .5, .91))
        paid = screen(box("购买"), box("取消", .4, .7))
        for after in (reward, paid, screen()):
            with self.subTest(paid=after.paid, reward=bool(after.reward_dismiss)):
                self.task._stop.reset_mock()
                self.task._read.side_effect = [reward] + [after] * (MAX_UNSENT_RETRIES + 5)
                self.task.operate_click.side_effect = InputTargetChanged("未发送")
                result = self.task._dismiss_reward_popup(reward, {}, 0)
                self.assertEqual({}, self.record)
                if after.paid or after.reward_dismiss:
                    self.assertIsNone(result)
                    self.task._stop.assert_called_once()
                else:
                    self.assertEqual((after, None, 0), result)
                    self.task._stop.assert_not_called()

    def test_unsent_budget_exhaustion_stops_without_exception(self):
        self.retry_real_inputs()
        view = screen(box("每日结算", .18, .04), box("一键进行", .81, .95))
        self.task._read.return_value = view
        self.task.operate_click.side_effect = InputTargetChanged("未发送")
        self.assertFalse(self.task._click_located(view, lambda _: (.4, .5), name="测试"))
        self.assertEqual(MAX_UNSENT_RETRIES + 1, self.task.operate_click.call_count)
        for marker in (False, 1, "true"):
            error = RuntimeError("未知投递状态")
            error.input_not_dispatched = marker
            self.task.operate_click.side_effect = error
            with self.assertRaises(RuntimeError):
                self.task._click_located(view, lambda _: (.4, .5), name="测试")

    def test_choice_and_top_scroll_unsent_recheck_screen(self):
        self.retry_real_inputs()
        page = screen(box("每日结算", .18, .04), box("一键进行", .81, .95))
        for modal in (False, True):
            with self.subTest(modal=modal):
                first = self.modal() if modal else page
                invalid = self.modal(paid=True) if modal else screen()
                self.task._read.side_effect = [first, invalid, invalid]
                self.task.scroll_client = Mock(side_effect=InputTargetChanged("未发送"))
                result = (self.task._choice(ROW_HUNT, first, "1.测试", "中游") if modal
                          else DailySettlementTask._top(self.task, first))
                self.assertIs(result, None if modal else invalid)
                self.task.scroll_client.assert_called_once()

    def test_run_converts_escaped_unsent_input_into_stop(self):
        self.task._save_flow_diagnostic = Mock()
        for error in (InputTargetChanged("未发送"), RuntimeError("未知状态"),
                      TaskDisabledException(), FinishedException()):
            with self.subTest(error=type(error).__name__):
                self.task._run_settlement = Mock(side_effect=error)
                if isinstance(error, InputTargetChanged):
                    self.assertFalse(self.task.run())
                    self.task._save_flow_diagnostic.assert_called_once_with("settlement_input_unsent")
                else:
                    with self.assertRaises(type(error)):
                        self.task.run()

    def test_control_flow_exceptions_are_never_unsent(self):
        from src.compat.child_session import ChildSessionInputStopped

        view = Mock(paid=False, button=(.8, .95), button_enabled=True)
        view.balances.return_value = (6, 0)
        self.task._stable_balances = lambda _: (view, (6, 0))
        rice = {ROW_HUNT: 1, ROW_GOBLIN: 0, ROW_SLIME: 0}
        self.task._counts = lambda _: {**rice, ROW_STONE: 0}
        self.task._costs = lambda _: {"rice": 6}
        for exception in (TaskDisabledException, FinishedException, ChildSessionInputStopped):
            for unsent in (False, True):
                with self.subTest(exception=exception.__name__, unsent=unsent):
                    self.record.clear()
                    retire = self.history.default_store.return_value.retire_stages
                    retire.reset_mock()
                    error = exception("停止")
                    error.input_not_dispatched = unsent
                    self.task.operate_click.side_effect = error
                    with self.assertRaises(exception) as raised:
                        self.task._one_click((6, 0), rice, (None, 0, 0), {})
                    self.assertIs(error, raised.exception)
                    self.assertEqual("armed", self.record["evidence"]["phase"])
                    self.assertEqual(int(unsent), retire.call_count)
                    with self.assertRaises(exception):
                        self.task._click_located(view, lambda _: (.4, .5), name="测试")

    def test_settlement_pointer_calls_are_guarded(self):
        path = Path(__file__).parents[1] / "src/tasks/DailySettlementTask.py"
        allowed = {"_click", "_click_located.step", "_scroll_checked.step", "_set_count.click_step",
                   "_enter_settlement.enter", "_one_click.submit", "_return_home.leave"}
        failures = []

        def inspect(node, scope=()):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope += (node.name,)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
                    and node.func.attr in {
                        "_click", "operate_click", "scroll_client", "drag_client",
                    }
                    and ".".join(scope) not in allowed):
                failures.append((scope, node.lineno))
            for child in ast.iter_child_nodes(node):
                inspect(child, scope)

        inspect(ast.parse(path.read_text(encoding="utf-8")))
        self.assertEqual([], failures)


class SettlementScreenTest(unittest.TestCase):
    def test_cave_identity_requires_one_complete_cave_name_and_one_difficulty(self):
        self.assertEqual(("风之洞穴", "极难"), cave_identity("风之洞穴·极难"))
        for label in ("火风 极难", "风 极难", "风之洞穴 极难困难", "风之洞穴", None):
            with self.subTest(label=label):
                self.assertIsNone(cave_identity(label))

    def test_balances_pick_rice_and_torch_by_position_not_by_their_caps(self):
        for labels, expected in (
            ([box("232.088", .65, .045), box("90/90", .74, .045), box("120/120", .82, .045)],
             {"base": 232088, "rice": 90, "torch": 120}),
            ([box("232,088 42/90", .70, .045), box("114/120", .82, .045)],
             {"base": 232088, "rice": 42, "torch": 114}),
            ([box("64,926", .682, .028), box("210/180", .757, .028),
              box("60/60", .827, .028)], {"base": 64926, "rice": 210, "torch": 60}),
            ([box("3.054.669", .655, .045), box("180/180", .745, .045),
              box("60/60", .818, .045)], {"base": 3054669, "rice": 180, "torch": 60}),
            ([box("155,022 180/180", .70, .045), box("60/60", .818, .045)],
             {"base": 155022, "rice": 180, "torch": 60}),
            # 上限随版本/活动变化（90/120），读数不应因分母变化而失败。
            ([box("201,101", .655, .028), box("90/90", .757, .028),
              box("120/120", .827, .028)],
             {"base": 201101, "rice": 90, "torch": 120}),
            ([box("7/200", .757, .028), box("3/75", .827, .028)],
             {"rice": 7, "torch": 3}),
        ):
            with self.subTest(expected=expected):
                view = screen(*labels, box("持有物资", .892, .028))
                self.assertEqual(expected, view.resource_balances())
                self.assertEqual((expected["rice"], expected["torch"]), view.balances())
                self.assertEqual(expected["torch"], view.torch_balance())

        for row, value, free in ((ROW_GOBLIN, "42/90", 42), (ROW_STONE, "114/120", 114)):
            view = screen(box(row + "设置", .50, .30), box(value + "+1,234", .88, .045))
            self.assertEqual((free, 1234), view.modal_resource())

    def test_modal_resource_requires_plausible_cap(self):
        view = screen(box("圣石洞穴设置", 0.5, 0.25), box("90/120", 0.89, 0.045),
                      box("+570", 0.91, 0.045))
        self.assertEqual((90, 570), view.modal_resource())
        for cap in (0, 29, 1806):
            view = screen(box("圣石洞穴设置", .5, .25), box(f"90/{cap}+570", .89, .045))
            self.assertIsNone(view.modal_resource())

    def test_balances_need_exactly_two_pairs_read_left_to_right(self):
        self.assertEqual((90, 120), screen(box("90/90 120/120", .78, .045)).balances())
        merged = screen(box("120/120 90/90", .78, .045))
        self.assertEqual((120, 90), merged.balances())
        self.assertEqual(90, merged.torch_balance())
        for labels, expected in (
            (("90/90", "60/60"), (90, 60)),
            (("180/180", "120/120"), (180, 120)),
            (("120/120", "90/90"), (120, 90)),
            (("90/90", "20/50"), (90, 20)),
            (("90/90", "90/90", "120/120"), None),
            # 截断、粘连或漏读一侧时不能凑成一对余额。
            (("180/1", "60/60"), None),
            (("0/0", "60/60"), None),
            (("180/1806 0/60",), None),
            (("60/60", "3/5"), None),
        ):
            view = screen(*(box(t, .67 + i * .08, .045) for i, t in enumerate(labels)))
            self.assertEqual(expected, view.balances())
        self.assertIsNone(screen(box("210/180", 0.757, 0.028)).balances())

    def test_row_ignores_the_dot_suffix_and_reads_the_count(self):
        view = screen(
            box("风狩猎场", 0.149, 0.108),
            box("1.野猪洞穴·中游", 0.152, 0.149),
            box("105", 0.695, 0.106),
        )
        self.assertEqual(view.row(ROW_HUNT), (0.149, 0.108))
        self.assertEqual(view.row_count(ROW_HUNT), 10)
        self.assertEqual(view.row_sublabel(ROW_HUNT), "1.野猪洞穴·中游")
        self.assertIsNone(view.row_card_cost(ROW_HUNT))
        for price in ("6", "à6"):
            priced = SettlementScreen(view.frame, [*view.boxes, box(price, .925, .12),
                                                  box("↑+100%", .925, .09)])
            self.assertEqual(6, priced.row_card_cost(ROW_HUNT))

    def test_settlement_page_accepts_the_truncated_one_click_label(self):
        self.assertTrue(
            screen(box("每日结算", 0.18, 0.04), box("键进行", 0.843, 0.949)).settlement_page
        )
        self.assertFalse(screen(box("每日结算", 0.145, 0.031)).settlement_page)
        self.assertFalse(screen(box("每日结算", .18, .04), box("一键进行", .81, .95),
                                box("点击画面即可返回。", .5, .91)).settlement_page)

    def test_modal_reads_tabs_caves_and_lock_phrases(self):
        view = screen(
            box("圣石洞穴设置", 0.5, 0.25),
            box("确认", 0.56, 0.761),
            box("取消", 0.428, 0.761),
            box("难度", 0.310, 0.302),
            box("极难", 0.635, 0.302),
            box("黑暗洞穴", 0.339, 0.669),
            box("消灭该难度的首领后即可进行", 0.561, 0.669),
            box("水之洞穴", 0.338, 0.392),
        )
        self.assertTrue(view.modal_page)
        self.assertIsNotNone(view.modal_tab("极难")[1])
        rows = dict(view.choices())
        self.assertTrue(view.lock_at(rows["黑暗洞穴"][1]))
        self.assertFalse(view.lock_at(rows["水之洞穴"][1]))


class DoubleBadgeTest(unittest.TestCase):
    @staticmethod
    def _frame(patch=None):
        frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        if patch is not None:
            top = int((0.22 - 0.05) * FRAME_H)
            bottom = int(0.22 * FRAME_H)
            frame[top:bottom, round(0.122 * FRAME_W) : round(0.142 * FRAME_W)] = patch
        return frame

    def test_orange_ribbon_is_detected(self):
        self.assertTrue(double_badge_present(self._frame((0, 120, 230)), 0.22))

    def test_grey_icon_is_not_a_badge(self):
        self.assertFalse(double_badge_present(self._frame((120, 120, 120)), 0.22))
        self.assertFalse(double_badge_present(self._frame(None), 0.22))


class TaskWiringTest(unittest.TestCase):
    def test_entry_click_uses_the_shared_reference_helper(self):
        # 入口点击走 _click_reference；少继承视觉基类会在实机才暴露 AttributeError。
        self.assertTrue(issubclass(DailySettlementTask, TaskVisionMixin))
        self.assertTrue(hasattr(DailySettlementTask, "_click_reference"))

    def test_all_hunt_rows_default_to_highest_unlocked_difficulty(self):
        task = DailySettlementTask(Mock(), Mock())
        for row in HUNT_ROWS:
            with self.subTest(row=row):
                self.assertEqual(HIGHEST, task.default_config[f"每日结算{row}难度"])


class BannerTest(unittest.TestCase):
    def test_occluded_balance_is_rejected_even_with_both_ocr_pairs(self):
        view = screen(box("180/180", 0.75, 0.045), box("60/60", 0.83, 0.045))
        view.frame[25:70, 400:1520] = (120, 20, 185)
        self.assertTrue(top_banner_present(view.frame))
        self.assertIsNone(SettlementScreen(view.frame, [
            box("90/90", .75, .045), box("120/120", .83, .045),
        ]).balances())
        self.assertIsNone(view.balances())
        self.assertEqual(view.torch_balance(), 60)
        view = SettlementScreen(view.frame, [*view.boxes,
            box("使用火把60／60完成！", 0.5, 0.045),
            box("圣石洞穴", 0.15, 0.7),
            box("完成", 0.92, 0.7),
        ])
        self.assertIsNone(view.balances())
        self.assertEqual("done", view.row_state(ROW_STONE))
        for label, value in (("10회", 10), ("O회", 0), ("9回", 9)):
            self.assertEqual(parse_count(label), value)


if __name__ == "__main__":
    unittest.main()
