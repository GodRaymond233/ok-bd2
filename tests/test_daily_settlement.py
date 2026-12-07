import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.tasks.daily_settlement_vision import (
    MODAL_CONFIRM_FILL_ROI,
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
    double_badge_present,
    mask_dim_stone_stock_backdrop,
    parse_amount,
    parse_balance_pair,
    parse_count,
    parse_stone_stock,
    pick_rice_row,
    row_name_matches,
    stone_cave_identity,
    stone_target,
)
from src.tasks.DailySettlementTask import SETTLEMENT_SUBMISSION, DailySettlementTask
from src.tasks.task_vision_mixin import TaskVisionMixin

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
    return [
        box(f"{value:,}", x=x, y=start_y + index * gap)
        for index, value in enumerate(values)
    ]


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


class StrategyTest(unittest.TestCase):
    def test_double_badge_wins_and_preference_breaks_the_tie(self):
        self.assertEqual(
            pick_rice_row("双倍图优先", {ROW_GOBLIN}, ROW_GOBLIN), ROW_GOBLIN
        )
        self.assertEqual(
            pick_rice_row("双倍图优先", {ROW_SLIME}, ROW_GOBLIN), ROW_SLIME
        )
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

    def test_stone_identity_ignores_formatting_but_rejects_ambiguous_types(self):
        for label in ("风之洞穴 · 极难", "风极难", "风之洞穴极难"):
            with self.subTest(label=label):
                self.assertEqual(("风", "极难"), stone_cave_identity(label))
        for label in ("火风 极难", "风之洞穴 极难困难", "风之洞穴", "极难", None):
            with self.subTest(label=label):
                self.assertIsNone(stone_cave_identity(label))

    def test_stone_target_resolves_configured_strategies(self):
        stock = {"火": 5, "水": 5, "风": 10, "光": 10, "暗": 0}
        self.assertEqual(stone_target(STONE_LEAST, stock), "暗")
        self.assertEqual(stone_target("光", stock), "光")
        self.assertIsNone(stone_target(STONE_OFF, stock))
        self.assertIsNone(stone_target(STONE_LEAST, None))


class StoneStockTest(unittest.TestCase):
    def test_reads_modal_inventory_by_row_with_zero_and_thousands(self):
        boxes = stock_boxes([3797, 2426, 2312, 863, 0])
        boxes += [box("60/60", x=.914, y=.045), box("12", x=.80, y=.171)]
        self.assertEqual(
            {"火": 3797, "水": 2426, "风": 2312, "光": 863, "暗": 0},
            parse_stone_stock(reversed(boxes), FRAME_W, FRAME_H),
        )

    def test_rejects_missing_duplicate_and_implausible_rows(self):
        good = stock_boxes([1, 2, 3, 4, 5])
        for boxes in (
            good[:2] + good[3:],
            good + [box("55", x=.931, y=.171)],
            good[:4] + stock_boxes([2_000_001], start_y=.249),
            good[:4] + [box("K", x=.92, y=.249)],
            stock_boxes([1, 2, 3, 4, 5], start_y=.12, gap=.062),
        ):
            with self.subTest(boxes=boxes):
                self.assertIsNone(parse_stone_stock(boxes, FRAME_W, FRAME_H))

    def test_retries_a_missed_read_and_requires_two_matching_modal_frames(self):
        page = SimpleNamespace(
            modal_page=True, frame=object(), width=FRAME_W, height=FRAME_H,
            stone_stock_expand_point=lambda: None,
        )
        boxes = stock_boxes([10, 9, 8, 7, 0])
        task = SimpleNamespace(
            _ocr_threshold=lambda: .5, ocr=Mock(side_effect=[[], boxes, boxes]),
            _read=Mock(return_value=page), sleep=Mock(),
        )
        stock, final = DailySettlementTask._read_stone_stock(task, page)
        self.assertEqual({"火": 10, "水": 9, "风": 8, "光": 7, "暗": 0}, stock)
        self.assertIs(page, final)
        self.assertEqual(3, task.ocr.call_count)
        for call in task.ocr.call_args_list:
            self.assertIs(call.kwargs.get("frame_processor"), mask_dim_stone_stock_backdrop)

    def test_mask_dim_stone_stock_backdrop_drops_dim_badges_and_keeps_bright_digits(self):
        crop = np.zeros((20, 40, 3), dtype=np.uint8)
        crop[4:14, 4:18] = (255, 255, 255)      # bright foreground HUD digit
        crop[6:12, 18:22] = (180, 180, 180)     # anti-aliased digit edge
        crop[8:16, 26:34] = (59, 57, 56)        # dimmed +100% backdrop badge
        crop[2:6, 34:39] = (95, 85, 70)         # nearby brighter dimmed backdrop
        original = crop.copy()

        masked = mask_dim_stone_stock_backdrop(crop)

        np.testing.assert_array_equal(crop, original)
        self.assertTrue(np.all(masked[4:14, 4:18] == 255))
        self.assertTrue(np.all(masked[6:12, 18:22] == 180))
        self.assertTrue(np.all(masked[8:16, 26:34] == 0))
        self.assertTrue(np.all(masked[2:6, 34:39] == 0))

    def test_expands_collapsed_inventory_once_then_reads_all_rows(self):
        frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        cv2.polylines(frame, [np.array([(1712, 111), (1722, 121), (1732, 111)])],
                      False, (255, 255, 255), thickness=4)
        collapsed = SettlementScreen(frame, [box("圣石洞穴设置"), box("取消")])
        opened = screen(box("圣石洞穴设置"), box("取消"))
        point = collapsed.stone_stock_expand_point()
        self.assertIsNotNone(point)
        self.assertIsNone(opened.stone_stock_expand_point())
        numbers = stock_boxes([14047, 13841, 11320, 14363, 15267])
        task = SimpleNamespace(
            _read=Mock(side_effect=[collapsed, opened, opened]),
            _ocr_threshold=lambda: .5, ocr=Mock(side_effect=[[], numbers, numbers]),
            _click=Mock(), sleep=Mock(), click_relocating_unsent=lambda fn: fn(),
        )
        stock, _ = DailySettlementTask._read_stone_stock(task, collapsed)
        self.assertEqual(11320, stock["风"])
        task._click.assert_called_once_with(point, after_sleep=0.5, name="每日结算 展开圣石库存")

    def test_closed_modal_never_reads_background_amounts(self):
        page = SimpleNamespace(modal_page=False)
        task = SimpleNamespace(ocr=Mock())
        self.assertEqual((None, page), DailySettlementTask._read_stone_stock(task, page))
        task.ocr.assert_not_called()


class SettlementTorchFlowTest(unittest.TestCase):
    def test_selects_radio_from_current_name_and_requires_it_to_light_up(self):
        old_cave = box("黑暗洞穴", x=.35, y=.67, width=.04)
        desired_cave = box("风之洞穴", x=.35, y=.48, width=.04)

        def make_page(selected):
            page = screen(box("圣石洞穴设置"), box("取消"), box("极难", x=.64, y=.30),
                          old_cave, desired_cave)
            point = page.cave_radio_point(selected)
            x, y = round(point[0] * FRAME_W), round(point[1] * FRAME_H)
            page.frame[y - 7:y + 8, x - 7:x + 8] = 230
            return page

        before, after = make_page("黑暗洞穴"), make_page("风之洞穴")
        self.assertFalse(before.cave_selected("风之洞穴"))
        self.assertTrue(after.cave_selected("风之洞穴"))
        for clicked in (False, True):
            with self.subTest(clicked=clicked):
                current = [before]

                def click(_point, *, name, **_kwargs):
                    if name == "每日结算 选择 风之洞穴" and clicked:
                        current[0] = after

                closed = SimpleNamespace(
                    modal_page=False, settlement_page=True,
                    row_sublabel=lambda _row: "风之洞穴·极难",
                )
                task = SimpleNamespace(
                    _read=lambda: current[0], _find_cave=lambda view, name: (
                        view, view.cave_row(name)[1],
                    ),
                    _click=Mock(side_effect=click), _stop=Mock(), info_set=Mock(),
                    _confirm_enabled=Mock(return_value=True),
                    _wait_page=lambda predicate, _timeout: closed if predicate(closed) else None,
                    click_relocating_unsent=lambda fn: fn(),
                )
                result = DailySettlementTask._select_cave(task, "风之洞穴", before)
                names = [call.kwargs["name"] for call in task._click.call_args_list]
                self.assertIn("每日结算 选择 风之洞穴", names)
                self.assertEqual(clicked, "每日结算 确认" in names)
                self.assertEqual("极难" if clicked else None, result)
                self.assertEqual(before.cave_radio_point("风之洞穴"),
                                 task._click.call_args_list[1].args[0])

    def test_searches_cave_list_in_both_directions(self):
        def modal(*names):
            return screen(box("圣石洞穴设置"), box("取消"),
                          *(box(name, x=.35, y=.39 + idx * .09)
                            for idx, name in enumerate(names)))

        upper = modal("火之洞穴", "水之洞穴", "风之洞穴", "光明洞穴")
        lower = modal("水之洞穴", "风之洞穴", "光明洞穴", "黑暗洞穴")
        for start, sequence, target, expected in (
            (lower, [upper], "火之洞穴", [2]),
            (upper, [upper, upper, lower], "黑暗洞穴", [2, 2, -2]),
        ):
            with self.subTest(target=target):
                task = SimpleNamespace(_read=Mock(side_effect=sequence), scroll_client=Mock())
                found = DailySettlementTask._find_cave(task, start, target)
                self.assertEqual(sequence[-1].cave_row(target)[1], found[1])
                offsets = [call.args[1] for call in task.scroll_client.call_args_list]
                self.assertEqual(expected, offsets)

    def test_torches_are_planned_even_when_rice_is_empty(self):
        page = SimpleNamespace(balances=Mock(return_value=(0, 60)))
        for torch_plan in ((("暗", "极难"), 10), None):
            with self.subTest(torch_plan=torch_plan), patch(
                "src.tasks.DailySettlementTask.run_history.read_stage", return_value={},
            ):
                task = SimpleNamespace(
                    _enter_settlement=Mock(return_value=page), info_set=Mock(),
                    _spend_torches=Mock(return_value=torch_plan),
                    _spend_rice=Mock(return_value=(None, 0)),
                    _one_click=Mock(return_value=True), _return_home=Mock(return_value=True),
                )
                self.assertEqual(torch_plan is not None, DailySettlementTask._run_settlement(task))
                task._spend_torches.assert_called_once_with(60)
                if torch_plan is None:
                    task._spend_rice.assert_not_called()
                    task._one_click.assert_not_called()
                else:
                    task._one_click.assert_called_once_with((0, 60), (None, 0), torch_plan)

    def test_least_stock_selects_the_matching_cave_and_sets_max(self):
        modal = object()
        view = SimpleNamespace(
            settlement_page=True, modal_page=False, row_action_point=Mock(return_value=(.83, .50)),
            row_count=Mock(return_value=10), row_sublabel=Mock(return_value="黑暗洞穴·极难"),
        )
        task = SimpleNamespace(
            config={}, info_set=Mock(), _open_stone_settings=Mock(return_value=modal),
            _read_stone_stock=Mock(
                return_value=({"火": 1, "水": 5, "风": 2, "光": 6, "暗": 0}, modal),
            ),
            _select_cave=Mock(return_value="极难"), _read=Mock(return_value=view),
            _click=Mock(), _stop=Mock(), sleep=Mock(),
            click_relocating_unsent=lambda callback: callback(),
        )
        self.assertEqual((("暗", "极难"), 10), DailySettlementTask._spend_torches(task, 60))
        task._select_cave.assert_called_once_with("黑暗洞穴", modal)
        task._click.assert_called_once_with((.83, .50), name="每日结算 圣石洞穴 MAX")
        view.row_action_point.assert_called_once_with(ROW_STONE, .835)
        view.row_sublabel.return_value = "光明洞穴·极难"
        task._click.reset_mock()
        self.assertIsNone(DailySettlementTask._spend_torches(task, 60))
        task._click.assert_not_called()

    def test_stone_max_retries_when_first_click_leaves_zero(self):
        modal = object()
        zero_view = SimpleNamespace(
            settlement_page=True, modal_page=False, row_action_point=Mock(return_value=(.83, .50)),
            row_count=Mock(return_value=0), row_sublabel=Mock(return_value="风之洞穴·极难"),
        )
        ten_view = SimpleNamespace(
            settlement_page=True, modal_page=False, row_action_point=Mock(return_value=(.83, .50)),
            row_count=Mock(return_value=10), row_sublabel=Mock(return_value="风之洞穴·极难"),
        )
        task = SimpleNamespace(
            config={}, info_set=Mock(), _open_stone_settings=Mock(return_value=modal),
            _read_stone_stock=Mock(
                return_value=({"火": 14, "水": 13, "风": 12, "光": 14, "暗": 15}, modal),
            ),
            _select_cave=Mock(return_value="极难"),
            _read=Mock(side_effect=[zero_view, zero_view, zero_view, ten_view]),
            _click=Mock(), _stop=Mock(), sleep=Mock(),
            click_relocating_unsent=lambda callback: callback(),
        )
        self.assertEqual((("风", "极难"), 10), DailySettlementTask._spend_torches(task, 60))
        self.assertEqual(2, task._click.call_count)
        task._stop.assert_not_called()

    def test_row_action_point_aims_lower_half_for_min_and_max(self):
        page = screen(box("圣石洞穴", x=.18, y=.457))
        settings_pt = page.row_action_point(ROW_STONE, .342)
        min_pt = page.row_action_point(ROW_STONE, .554)
        max_pt = page.row_action_point(ROW_STONE, .835)
        self.assertAlmostEqual(settings_pt[1], .457 + .042, places=3)
        self.assertAlmostEqual(min_pt[1], .457 + .050, places=3)
        self.assertAlmostEqual(max_pt[1], .457 + .050, places=3)

    def test_submit_saves_checked_plan_and_never_uses_a_changed_cave(self):
        for cave in ("黑暗洞穴·极难", "光明洞穴·极难", "黑暗洞穴·困难"):
            with self.subTest(cave=cave), patch(
                "src.tasks.DailySettlementTask.run_history",
            ) as history:
                valid = cave == "黑暗洞穴·极难"
                page = SimpleNamespace(
                    settlement_page=True, modal_page=False,
                    balances=lambda: (0, 60), row_sublabel=lambda _row: cave,
                    row_count=lambda _row: 10, contains=lambda _label: False,
                )
                record = {}

                def save(_task, _step, state, *, scope, evidence):
                    record.update(state=state, scope=scope, evidence=evidence)

                def click(*_args, **_kwargs):
                    self.assertEqual({"before": [0, 60], "counts": [0, 10],
                                      "rice_target": None, "cave": "暗·极难"}, record["evidence"])
                    self.assertEqual("pending", record["state"])
                    raise RuntimeError("模拟点击后连接断开，结果待核对")

                history.day_start_ts.return_value = 1
                history.read_stage.side_effect = lambda *_: dict(record)
                history.save_stage.side_effect = save
                task = SimpleNamespace(
                    _read=Mock(return_value=page), _click=Mock(side_effect=click),
                    _rice_counts=lambda _page: {ROW_HUNT: 0, ROW_GOBLIN: 0, ROW_SLIME: 0},
                    _stop=Mock(return_value=False), click_relocating_unsent=lambda fn: fn(),
                )
                torch_plan = (("暗", "极难"), 10)
                if valid:
                    with self.assertRaisesRegex(RuntimeError, "结果待核对"):
                        DailySettlementTask._one_click(task, (0, 60), (None, 0), torch_plan)
                    self.assertEqual("pending", record["state"])
                    task._click.assert_called_once()
                else:
                    self.assertFalse(
                        DailySettlementTask._one_click(task, (0, 60), (None, 0), torch_plan),
                    )
                    task._click.assert_not_called()
                    history.save_stage.assert_not_called()

    def test_result_can_use_completed_row_when_a_reward_toast_covers_one_balance(self):
        for balances, reward, completed, count, ok in (
            ((0, 0), False, False, 0, True),
            ((None, 0), True, True, 0, True),
            ((None, 0), False, True, 0, False),
            ((None, 0), True, False, 0, False),
            ((None, 0), True, True, 30, False),
            ((180, 0), True, True, 0, False),
        ):
            with self.subTest(balances=balances, reward=reward, count=count), patch(
                "src.tasks.DailySettlementTask.run_history",
            ) as history:
                page = SimpleNamespace(
                    settlement_page=True, modal_page=False, contains=lambda _label: False,
                    balances=lambda **_: balances,
                    row_completed=lambda row: completed and row == ROW_HUNT,
                    row_count=lambda _row: count,
                )
                task = SimpleNamespace(
                    _wait_page=lambda predicate, _timeout: page if predicate(page) else None,
                    _stop=Mock(return_value=False), info_set=Mock(),
                )
                evidence = {"before": [180, 60], "counts": [30, 10], "cave": "风·极难"}
                record = {"scope": "1.0", "evidence": evidence}
                self.assertEqual(
                    ok, DailySettlementTask._finish_settlement(
                        task, record, (180, 60), (ROW_HUNT, 30), (("风", "极难"), 10),
                        saw_reward=reward,
                    ),
                )
                if ok:
                    history.save_stage.assert_called_once_with(
                        task, SETTLEMENT_SUBMISSION, "done", scope="1.0", evidence=evidence,
                    )
                else:
                    history.save_stage.assert_not_called()

    def test_old_submission_uses_todays_game_balances_and_continues(self):
        for scope, balances, stable, proceed in (
            ("1", (180, 60), False, True),
            ("2", (180, 0), True, True),
            ("2", (180, 0), False, False),
        ):
            with self.subTest(scope=scope, balances=balances, stable=stable), patch(
                "src.tasks.DailySettlementTask.run_history",
            ) as history:
                page = SimpleNamespace(
                    settlement_page=True, modal_page=False, contains=lambda _label: False,
                    balances=lambda: balances,
                )
                pending = {"state": "pending", "scope": scope, "evidence": {}}
                history.day_start_ts.return_value = 2
                history.stage_owner.return_value = "DailySettlementTask"
                history.read_stage.return_value = pending
                task = SimpleNamespace(
                    _enter_settlement=Mock(return_value=page), _stop=Mock(return_value=False),
                    _wait_page=Mock(
                        side_effect=lambda fn, _timeout: page if stable and fn(page) else None,
                    ),
                    _spend_torches=Mock(return_value=(None, 0)),
                    _spend_rice=Mock(return_value=(ROW_HUNT, 30)),
                    _one_click=Mock(return_value=True), _return_home=Mock(return_value=True),
                    info_set=Mock(),
                )
                self.assertEqual(proceed, DailySettlementTask._run_settlement(task))
                retire = history.default_store.return_value.retire_stages
                if proceed:
                    retire.assert_called_once_with(
                        "DailySettlementTask", {SETTLEMENT_SUBMISSION: pending},
                        "依据本轮游戏页面与当前余额重新生成结算计划",
                    )
                    task._spend_torches.assert_called_once_with(balances[1])
                    task._one_click.assert_called_once_with(balances, (ROW_HUNT, 30), (None, 0))
                else:
                    retire.assert_not_called()
                    task._one_click.assert_not_called()

    def test_zero_torches_never_opens_stone_settings(self):
        task = SimpleNamespace(config={}, info_set=Mock(), _open_stone_settings=Mock())
        self.assertEqual((None, 0), DailySettlementTask._spend_torches(task, 0))
        task._open_stone_settings.assert_not_called()


class SettlementScreenTest(unittest.TestCase):
    def test_balances_pick_rice_and_torch_by_their_caps(self):
        view = screen(
            box("64,926", 0.682, 0.028),
            box("210/180", 0.757, 0.028),
            box("60/60", 0.827, 0.028),
            box("持有物资", 0.892, 0.028),
        )
        self.assertEqual(view.balances(), (210, 60))

    def test_balances_are_unreadable_without_both_pairs(self):
        self.assertIsNone(screen(box("210/180", 0.757, 0.028)).balances())

    def test_completion_toast_is_not_a_balance_and_row_status_is_local(self):
        view = screen(
            box("使用火把60／60完成！", .72, .045), box("0/60", .83, .045),
            box("狩猎场", .17, .12), box("0次", .70, .12), box("完成", .91, .16),
            box("圣石洞穴", .18, .46), box("10次", .70, .46),
        )
        self.assertIsNone(view.balances())
        self.assertEqual((None, 0), view.balances(allow_partial=True))
        self.assertTrue(view.row_completed(ROW_HUNT))
        self.assertFalse(view.row_completed(ROW_STONE))

    def test_row_ignores_the_dot_suffix_and_reads_the_count(self):
        view = screen(
            box("风狩猎场", 0.149, 0.108),
            box("1.野猪洞穴·中游", 0.152, 0.149),
            box("105", 0.695, 0.106),
        )
        self.assertEqual(view.row(ROW_HUNT), (0.149, 0.108))
        self.assertEqual(view.row_count(ROW_HUNT), 10)
        self.assertEqual(view.row_sublabel(ROW_HUNT), "1.野猪洞穴·中游")

    def test_settlement_page_accepts_the_truncated_one_click_label(self):
        self.assertTrue(screen(box("键进行", 0.843, 0.949)).settlement_page)
        self.assertFalse(screen(box("每日结算", 0.145, 0.031)).settlement_page)

    def test_modal_reads_tabs_caves_and_lock_phrases(self):
        view = screen(
            box("取消", 0.428, 0.761),
            box("难度", 0.310, 0.302),
            box("极难", 0.635, 0.302),
            box("黑暗洞穴", 0.339, 0.669),
            box("消灭该难度的首领后即可进行", 0.561, 0.669),
            box("水之洞穴", 0.338, 0.392),
        )
        self.assertTrue(view.modal_page)
        self.assertIsNotNone(view.modal_tab("极难")[1])
        dark = view.cave_row("黑暗洞穴")[1]
        self.assertTrue(view.lock_at(dark[1]))
        water = view.cave_row("水之洞穴")[1]
        self.assertFalse(view.lock_at(water[1]))


class DoubleBadgeTest(unittest.TestCase):
    @staticmethod
    def _frame(patch=None):
        frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        if patch is not None:
            top = int((0.22 - 0.05) * FRAME_H)
            bottom = int(0.22 * FRAME_H)
            frame[top:bottom, 10:70] = patch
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


class ConfirmButtonTest(unittest.TestCase):
    def test_light_pill_is_enabled_and_dark_one_is_locked(self):
        frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        left, top, right, bottom = MODAL_CONFIRM_FILL_ROI
        frame[
            round(top * FRAME_H) : round(bottom * FRAME_H),
            round(left * FRAME_W) : round(right * FRAME_W),
        ] = 220
        self.assertTrue(DailySettlementTask._confirm_enabled(frame))
        frame[:] = 80
        self.assertFalse(DailySettlementTask._confirm_enabled(frame))


if __name__ == "__main__":
    unittest.main()
