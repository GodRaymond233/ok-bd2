import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.ActivityDailyTask import ACKNOWLEDGED_AP_DAY, ActivityDailyTask
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.equipment_daily import (
    DISMANTLE_GRADE_FILES,
    DISMANTLE_SKIPPED,
    DISMANTLE_STEP,
    EQUIPMENT_DAILY_OWNER,
    GEAR_BADGE_OFFSET,
    REFINE_GRID_ORIGIN,
    REFINE_GRID_SIZE,
    REFINE_MODE_KEY,
    REFINE_MODE_UNDER_17,
    REFINE_SKIPPED,
    REFINE_STEP,
    EquipmentScreen,
    dismantle_grade_points,
)
from src.tasks.EquipmentDailyTask import EquipmentDailyTask
from src.tasks.QuickSuppressionTask import (
    NEW_CARTRIDGE_NOTICE,
    SUPPRESSION_POINTS,
    QuickSuppressionTask,
)
from src.utils.activity_screen import (
    ACTIVITY_DAILY_OWNER,
    ADVANCE_STEP,
    BATTLE_BACK_POINT,
    MENU_BACK_POINT,
    MODES,
    QUICK_BATTLE_STEP,
    QUICK_ONLY,
    STAGES,
    ActivityScreen,
)
from src.utils.image_utils import read_template_image

REFINEMENT_RESULT_LABELS = (
    ("321,581", 0.815, 0.053),
    ("2,820,083", 0.903, 0.053),
    ("装备分数●", 0.643, 0.258),
    ("所需材料", 0.75, 0.839),
    ("精炼痕迹", 0.127, 0.932),
)

DISMANTLE_RESULT_LABELS = (
    ("RESULT", 0.50, 0.30),
    ("获得1种", 0.50, 0.37),
    ("点击画面即可返回。", 0.495, 0.915),
)

# OCR centers from PR #23 report RPT-20261121-000627-57FE8241.
EXCLUSIVE_DETAIL_LABELS = (
    ("设置自定义标记", 0.336, 0.449),
    ("专用装备", 0.284, 0.540),
    ("精炼", 0.708, 0.679),
)


def equipment_boxes(labels):
    return [
        SimpleNamespace(name=text, x=x * 1920 - 12, y=y * 1080 - 8, width=24, height=16)
        for text, x, y in labels
    ]


def equipment_screen(labels, *, fill=220):
    frame = np.full((1080, 1920, 3), fill, dtype=np.uint8)
    return EquipmentScreen(frame, equipment_boxes(labels))


def refinement_grid(count, *, tone=100):
    screen = equipment_screen((("装备105/500", .2, .05), ("一键分解", .89, .93)), fill=30)
    screen.frame[970:1030, 1650:1850] = 220
    yy, xx = np.ogrid[:38, :38]
    radius = (yy - 19) ** 2 + (xx - 19) ** 2
    for index in range(count):
        x = REFINE_GRID_ORIGIN[0] + (index % 8 + .5) * REFINE_GRID_SIZE[0]
        y = REFINE_GRID_ORIGIN[1] + (index // 8 + .5) * REFINE_GRID_SIZE[1]
        px, py = round(x * 1920), round(y * 1080)
        screen.frame[py-55:py+55, px-55:px+55] = tone
        screen.frame[py-30:py, px-30:px] = 200
        bx = round((x + GEAR_BADGE_OFFSET[0]) * 1920)
        by = round((y + GEAR_BADGE_OFFSET[1]) * 1080)
        badge = screen.frame[by-19:by+19, bx-19:bx+19]
        badge[(radius >= 36) & (radius <= 324)] = (180, 100, 180)
        badge[13:25, 14:24] = 240
    return screen


def badge_boxes(*numbers):
    return [SimpleNamespace(name=text, x=40, y=40, width=20, height=20) for text in numbers]


def attach_batch_ocr(task, batch_ocr):
    task._executor = SimpleNamespace(ocr_lib=Mock(return_value=SimpleNamespace(ocr=batch_ocr)))
    return batch_ocr


CHALLENGE, NORMAL = MODES
CYCLE = "1.0"
MENU_LABELS = (
    ("普通战斗", 0.352, 0.886),
    ("挑战战斗", 0.450, 0.886),
    ("活动商店", 0.744, 0.886),
    ("帮助", 0.180, 0.044),
    ("行程", 0.264, 0.044),
)


def activity_screen(labels, fill=0):
    frame = np.full((1080, 1920, 3), fill, dtype=np.uint8)
    boxes = [
        SimpleNamespace(name=text, x=x * 1920 - 10, y=y * 1080 - 8, width=20, height=16)
        for text, x, y in labels
    ]
    return ActivityScreen(frame, boxes)


def event_menu(ribbon_offset=0):
    labels = [(text, x, y + ribbon_offset if y > 0.8 else y) for text, x, y in MENU_LABELS]
    menu = activity_screen(labels, fill=255)
    menu.frame[44:55, 165:170] = 70
    return menu


def challenge_list(selected, rows):
    return activity_screen(
        (
            (CHALLENGE, 0.174, 0.038),
            ("活动服装", 0.636, 0.038),
            (f"挑战战斗{selected}", 0.508, 0.122),
            *((str(stage), 0.14, y) for stage, y in rows),
        )
    )


@contextmanager
def isolated_stage_history():
    with tempfile.TemporaryDirectory() as directory:
        store = run_history.RunHistoryStore(Path(directory) / "runs")
        with patch.object(run_history, "default_store", return_value=store):
            yield store


def activity_battle(mode, stage, ap, *, reward=False):
    labels = [
        (mode, .174, .046), ("活动服装", .64, .046),
        (f"{mode}{stage}", .51, .13), (f"{ap}/5", .91, .046),
    ]
    if reward:
        labels.extend((("REWARD", .50, .31), ("角点击画面即可返回。", .49, .916)))
    return activity_screen(labels)


def activity_dialog(mode, stage, runs, cost, free, ap):
    view = activity_screen((
        ("快速战斗", .499, .266), (f"{mode}{stage}", .5, .297),
        ("仅使用免费活动AP", .386, .332), (f"战斗{runs}次奖励", .5, .416),
        ("MAX", .609, .549), (f"战斗{cost}", .541, .751), (f"{ap}/5", .91, .046),
        ("取消", .419, .751),
    ), fill=215)
    if free is not None:
        x = round((.644 if free else .656) * view.width)
        y = round(.351 * view.height)
        view.frame[y-6:y+6, x-7:x+7] = 40
    return view


class EquipmentFlowTest(unittest.TestCase):
    def test_enhancement_entry_retries_only_an_unchanged_bag_before_any_selection(self):
        from src.tasks.EquipmentDailyTask import ENHANCE_ENTRY_FAILED
        from tests.helpers import FakeClock

        labels = [("装备908/2000", .2, .05), ("一键强化", .78, .93), ("一键分解", .89, .93)]
        bag = equipment_screen(labels)
        selecting = equipment_screen([("请选择需要强化的装备。", .42, .92), ("0/30", .4, .96)])
        for scenario, clicks, entered, cleanup in (
            ("normal", 1, True, False), ("slow", 1, True, False), ("retry", 2, True, False),
            ("stuck", 2, False, True), ("pending", 1, False, False), ("day", 1, False, False),
            ("cancel", 1, False, False), ("changed", 1, False, False),
            ("quote", 1, False, False), ("bar", 1, False, False),
        ):
            with self.subTest(scenario=scenario), isolated_stage_history(), patch(
                "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value=CYCLE,
            ) as cycle:
                task = self.task()
                clock = FakeClock()
                task.sleep = clock.sleep
                task.save_frame = Mock()
                task._leave_equipment = Mock(return_value=False)
                changed = equipment_screen(labels)
                changed.frame[980:1050, 700:1300] = 10
                other = {
                    "cancel": equipment_screen([*labels, ("取消", .88, .93)]),
                    "changed": equipment_screen([("装备907/2000", .2, .05), *labels[1:]]),
                    "quote": equipment_screen([*labels, ("金额上限", .35, .6)]),
                    "bar": changed,
                }.get(scenario, bag)

                def read():
                    if scenario == "day":
                        cycle.return_value = "2.0"
                    if scenario == "pending":
                        task._record_step(DISMANTLE_STEP, CYCLE, "pending", {})
                    if (scenario == "normal" or (scenario == "slow" and clock() >= 2)
                            or (scenario == "retry" and task.operate_click.call_count == 2)):
                        return selecting
                    return other

                task._read_equipment = read
                with patch("src.tasks.EquipmentDailyTask.monotonic", clock):
                    result = task._enter_enhancement(bag, CYCLE)
                self.assertIs(result, selecting if entered else ENHANCE_ENTRY_FAILED)
                self.assertEqual(clicks, task.operate_click.call_count)
                self.assertEqual(cleanup, task._leave_equipment.called)
                self.assertLess(clock(), 8.5)
                if not entered:
                    self.assertIs(other.frame, task.save_frame.call_args.args[1])

    def test_enhancement_relocates_only_an_unsent_entry_on_the_same_inventory(self):
        def bag(count, x, *extra):
            return equipment_screen([(f"装备{count}/500", .2, .05), ("一键强化", x, .93),
                                     ("一键分解", .89, .93), *extra])

        inventory = bag(168, .78)
        for fresh, expected in (
            (bag(168, .77), [.78, .77]),
            (bag(167, .77), [.78]),
            (bag(168, .77, ("请选择需要强化的装备。", .42, .92)), [.78]),
            (bag(168, .77, ("强化设置", .35, .24)), [.78]),
        ):
            task = self.task()
            task._read_equipment = Mock(return_value=fresh)
            task.operate_click.side_effect = [InputTargetChanged(), True]
            task._wait_equipment = Mock(return_value=None)
            self.assertIsNone(task._select_enhancement(inventory))
            self.assertEqual(expected, [c.args[0] for c in task.operate_click.call_args_list])
            self.assertEqual(len(expected) == 2, task._wait_equipment.called)

    def test_enhancement_selects_one_on_first_screen_or_scans_up_from_full_bag_bottom(self):
        bag = SimpleNamespace(inventory=(2000, 2000))
        for match, moves in (("first", []), ("bottom", [-4]*27),
                             ("above", [-4]*27 + [1]), ("none", [-4]*27 + [1, 1])):
            with self.subTest(match=match):
                task = self.task()
                task.config["强化件数上限"] = 3
                position = 0
                actual = []

                def scroll(_, amount, **kwargs):
                    nonlocal position
                    actual.append(amount)
                    position = min(25, position + 1) if amount < 0 else 25

                def read():
                    return SimpleNamespace(
                        frame=np.full((40, 80, 3), position * 5, np.uint8),
                        inventory=bag.inventory, enhance_selection_count=0,
                    )

                task.scroll_client = scroll
                task._enter_enhancement = lambda *_: read()
                task._read_equipment = read
                task._eligible_enhancement_items = lambda _: (
                    [("N", (.4, .5)), ("R", (.6, .5))]
                    if actual == moves and match != "none" else []
                )
                selected = SimpleNamespace(
                    frame=read().frame, inventory=bag.inventory,
                    enhance_selection_count=1, enhance_mark=lambda p: p == (.4, .5),
                )
                task._wait_equipment = lambda check: selected if check(selected) else None
                with (patch("src.tasks.EquipmentDailyTask.grid_blank_rows", return_value=[False]),
                      patch("src.tasks.EquipmentDailyTask.dismantle_check_point",
                            return_value=(.9, .9))):
                    result = task._select_enhancement(bag, CYCLE)
                self.assertEqual(actual, moves)
                self.assertEqual(result, DISMANTLE_SKIPPED if match == "none" else ["N"])
                self.assertEqual(task.operate_click.call_count, 0 if match == "none" else 2)

    def test_enhancement_reads_split_total_and_isolated_digit_after_switch_relayout(self):
        task = self.task()
        frame = np.full((1080, 1920, 3), 220, np.uint8)
        task.capture_frame = Mock(return_value=frame)
        task.ocr = Mock(return_value=equipment_boxes([
            ("强化设置", .35, .237), ("总计1件装备，", .351, .275),
            ("将按照选择顺序进行强化。", .452, .275),
            ("单个目标强化值", .35, .313), ("①", .316, .341),
            ("已选择装备", .344, .53), ("1", .316, .56), ("1,200", .34, .60),
            ("系统会按该固定次数将装备强化至目标值", .5, .44),
            ("9,000", .895, .052), ("取消", .455, .765), ("强化", .544, .765),
        ]))
        vision = Mock()
        task._shared_vision = Mock(return_value=vision)
        off = equipment_screen([
            ("强化设置", .35, .237), ("总计1件装备，将按照选择顺序进行强化。", .42, .275),
            ("金额上限", .335, .539), ("113,293,075", .35, .573),
        ])
        off.enhance_switch = Mock(return_value=(False, (.67, .65)))
        task.drag_client = Mock(side_effect=AssertionError)
        for digits in ([], ["①"], ["1", "2"], ["2"], ["1"]):
            vision.ocr_boxes.return_value = equipment_boxes([(v, .316, .341) for v in digits])
            view = task._read_equipment()
            self.assertIs(vision.ocr_boxes.call_args.args[0], frame)
            view.enhance_switch = Mock(return_value=(True, (.68, .65)))
            high = EquipmentScreen(
                frame,
                task.ocr.return_value + equipment_boxes([("9", .316, .341), ("min", .45, .36)]),
            )
            high.enhance_switch = view.enhance_switch
            frames = iter([off, high, view])
            task._wait_equipment = lambda check: next((s for s in frames if check(s)), None)
            task.operate_click.reset_mock()
            self.assertIs(task._set_enhancement_limits(10000), view if digits == ["1"] else None)
            clicks = [c.args for c in task.operate_click.call_args_list]
            self.assertEqual(clicks, [(.67, .65), (.45, .36)])

    def test_enhancement_records_only_matching_result_count_and_stable_quoted_spend(self):
        from src.tasks.equipment_daily import ENHANCE_BUDGET, ENHANCE_MODE

        task = self.task()
        task._select_enhancement = Mock(return_value=["R"])
        bag = SimpleNamespace(inventory=(9, 50))
        for invalid in (-1, False, "0", 0.0):
            task.config[ENHANCE_BUDGET] = invalid
            self.assertFalse(task._enhance_once(bag, CYCLE, "first"))
        task._select_enhancement.assert_not_called()

        labels = [
            ("强化结果", 0.5, 0.27),
            ("尝试强化所选1个装备中的1个", 0.5, 0.32),
            ("已分解共1个装备中，已达到目标强化值的1个装备。", 0.5, 0.4),
            ("确认", 0.5, 0.74),
        ]

        def result(gold):
            return equipment_screen([*labels, (str(gold), 0.895, 0.052)])

        task.config[ENHANCE_BUDGET] = 0
        dialog = Mock()
        dialog.enhance_quote.return_value = (9000, 1200, (0.54, 0.76))
        task._set_enhancement_limits = Mock(return_value=dialog)
        task._read_equipment = Mock(return_value=dialog)
        task._submit_equipment_click = Mock()
        observations = [result(8800), result(7800), result(7800)]
        task._wait_equipment = lambda check, **_: next((v for v in observations if check(v)), None)
        with patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value=CYCLE):
            self.assertTrue(task._enhance_once(bag, CYCLE, "first"))
        evidence = run_history.default_store().stage(EQUIPMENT_DAILY_OWNER, DISMANTLE_STEP)[
            "evidence"
        ]
        self.assertEqual(20000, evidence["cap"])
        self.assertEqual(
            (ENHANCE_MODE, 9000, 7800, 1200),
            tuple(evidence[k] for k in ("mode", "gold_before", "gold_after", "spent")),
        )
        task._submit_equipment_click.assert_called_once()
        for changed in ({"count": 2}, {"cap": 1100}, {"gold_before": 9100}):
            self.assertFalse(task._reconcile_submission(DISMANTLE_STEP, {**evidence, **changed}))

    def test_enhancement_requires_fixed_quote_within_cap_after_switch_relayout(self):
        labels = [
            ("强化设置", 0.35, 0.24),
            ("总计1件装备，将按照选择顺序进行强化。", 0.42, 0.275),
            ("已选择装备", 0.34, 0.53),
            ("1", 0.316, 0.56),
            ("1,200", 0.34, 0.60),
            ("系统会按该固定次数将装备强化至目标值", 0.5, 0.44),
            ("单个目标强化值", 0.35, 0.313),
            ("1", 0.316, 0.341),
            ("自动分解", 0.34, 0.65),
            ("9,000", 0.895, 0.052),
            ("取消", 0.455, 0.765),
            ("强化", 0.544, 0.765),
        ]
        screen = equipment_screen(labels)
        screen.enhance_switch = Mock(return_value=(True, (0.68, 0.65)))
        self.assertEqual((9000, 1200, (0.544, 0.765)), screen.enhance_quote(1, 1200))
        task = self.task()
        task.config["强化金币上限"] = 1199
        task._select_enhancement = Mock(return_value=["N"])
        task._read_equipment = Mock(return_value=screen)
        task._wait_equipment = lambda check: screen if check(screen) else None
        task._submit_equipment_click = Mock()
        self.assertFalse(task._enhance_once(SimpleNamespace(inventory=(5, 10)), CYCLE, "first"))
        task._submit_equipment_click.assert_not_called()
        self.assertEqual([c.args for c in task.operate_click.call_args_list], [(.455, .765)])
        for count, cap in ((2, 1500), (1, 1199), (1, 0)):
            self.assertIsNone(screen.enhance_quote(count, cap))
        screen.enhance_switch.return_value = False, (0.67, 0.65)
        self.assertIsNone(screen.enhance_quote(1,1500))

        prefix = ("总计1件装备，", .351, .275)
        suffix = ("将按照选择顺序进行强化。", .452, .275)
        screen.enhance_switch.return_value = True, (.68, .65)
        for parts in ([prefix], [suffix], [prefix, (suffix[0], .45, .31)],
                      [prefix, suffix, ("总计2件装备，", .352, .275)], [prefix, suffix, suffix]):
            screen.labels = [labels[0], *parts, *labels[2:]]
            self.assertIsNone(screen.enhance_quote(1, 1200))

    def test_enhancement_recheck_tolerates_button_jitter_but_not_changed_amounts(self):
        first = (94267586, 60, (0.54375, 827 / 1080))
        jitter = (94267586, 60, (0.54375, 828 / 1080))
        for rereads, submitted in (
            ([jitter], True),
            ([None, jitter], True),
            ([None, None, None], False),
            ([(94267586, 61, first[2])], False),
            ([(94267526, 60, first[2])], False),
            ([(94267586, 60, (0.54375, 0.80))], False),
        ):
            with self.subTest(rereads=rereads):
                task = self.task()
                task._select_enhancement = Mock(return_value=["R"])
                task._set_enhancement_limits = Mock(
                    return_value=Mock(enhance_quote=Mock(return_value=first))
                )
                task._read_equipment = Mock(
                    side_effect=[Mock(enhance_quote=Mock(return_value=q)) for q in rereads]
                )
                task._cancel_enhancement = Mock()
                task._submit_equipment_click = Mock()
                task._record_step = Mock()
                task._confirm_enhancement = Mock(return_value=True)
                bag = SimpleNamespace(inventory=(926, 2000))
                with patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle",
                           return_value=CYCLE):
                    self.assertIs(submitted, task._enhance_once(bag, CYCLE, "first"))
                self.assertEqual(int(submitted), task._submit_equipment_click.call_count)
                self.assertEqual(int(not submitted), task._cancel_enhancement.call_count)
                self.assertEqual(len(rereads), task._read_equipment.call_count)
                if submitted:
                    self.assertEqual(jitter[2], task._submit_equipment_click.call_args.args[3])

    def test_equipment_retry_requires_same_confirmation_and_retires_only_unsent_submission(self):
        task = self.task()
        frame = np.full((16, 16, 3), 90, dtype=np.uint8)
        screen = SimpleNamespace(frame=frame)
        point = (.5, .5)
        pending = {"state": "pending", "scope": "cycle", "evidence": {"inventory": [10, 30]}}
        for retry_frame, error in (
            (frame.copy(), None),
            (frame + 1, InputTargetChanged()),
            (frame.copy(), RuntimeError("delivery unknown")),
        ):
            with self.subTest(error=type(error).__name__):
                store = Mock()
                store.stage.return_value = pending
                task.capture_frame = Mock(return_value=retry_frame)

                def click(*_, retry_target, **_kwargs):
                    result = retry_target()
                    self.assertEqual(point if np.array_equal(frame, retry_frame) else None, result)
                    if error is not None:
                        raise error

                task.operate_click.side_effect = click
                with (
                    patch.object(run_history, "default_store", return_value=store),
                    patch(
                        "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="cycle",
                    ),
                ):
                    if error is None:
                        task._submit_equipment_click(DISMANTLE_STEP, "cycle", screen, point, "分解")
                    else:
                        with self.assertRaises(type(error)):
                            task._submit_equipment_click(
                                DISMANTLE_STEP, "cycle", screen, point, "分解",
                            )
                if isinstance(error, InputTargetChanged):
                    store.retire_stages.assert_called_once_with(
                        EQUIPMENT_DAILY_OWNER, {DISMANTLE_STEP: pending},
                        "输入保护确认未发送装备提交",
                    )
                else:
                    store.retire_stages.assert_not_called()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        run_history.set_default_store(run_history.RunHistoryStore(Path(directory.name) / "runs"))
        self.addCleanup(run_history.set_default_store, None)

    def task(self):
        task = object.__new__(EquipmentDailyTask)
        task.config = {}
        task.name = "装备分解与精炼"
        task.info_set = Mock()
        task.log_completion = Mock()
        task.operate_click = Mock()
        task.log_warning = Mock()
        task.sleep = Mock()
        task._grade_templates = {grade: object() for grade in DISMANTLE_GRADE_FILES}
        task.capture_frame = Mock(side_effect=RuntimeError("no frame"))
        task._open_inventory = Mock(return_value=object())
        task._leave_equipment = Mock(return_value=True)
        return task

    def test_dismantle_recognizes_all_three_eligible_grades_and_skips_dim_badges(self):
        frame = np.full((1080, 1920, 3), 65, dtype=np.uint8)
        templates = {
            grade: read_template_image(path) for grade, path in DISMANTLE_GRADE_FILES.items()
        }
        for grade, x, y, lit in (
            ("SR", 821, 690, True),
            ("N", 821, 815, True),
            ("R", 947, 815, True),
            ("SR", 1073, 815, False),
        ):
            template = templates[grade]
            height, width = template.shape[:2]
            left, top = x - width // 2, y - height // 2
            frame[top : top + height, left : left + width] = template if lit else template // 2
        points = dismantle_grade_points(frame, templates)
        self.assertEqual(
            [(0.473, 0.795), (0.407, 0.795), (0.407, 0.680)],
            [(round(x, 3), round(y, 3)) for x, y in points],
        )
        inventory = equipment_screen((("装备100/500", 0.20, 0.05), ("一键分解", 0.89, 0.93)))
        title, cancel = ("分解", .5, .419), ("取消", .455, .589)
        confirm = ("分解", .544, .589)
        one, two = ("共分解1个装备。", .496, .468), ("共分解2个装备。", .496, .49)
        for labels, expected_count in (
            ((title, ("共分解?个装备。", .496, .468), cancel, confirm), None),
            ((title, one, cancel, ("分解", .544, .63)), None),
            ((title, one, two, cancel, confirm), None),
            ((title, two, cancel, confirm), 2),
        ):
            with self.subTest(labels=labels):
                task = self.task()
                selecting = SimpleNamespace(
                    inventory=(100, 500), frame=frame, selection_count=0, dismantle_dialog=None,
                )
                selected = SimpleNamespace(inventory=(100, 500), frame=frame, selection_count=1)
                dialog = equipment_screen(labels)
                parsed = dialog.dismantle_dialog
                if expected_count is None:
                    self.assertIsNone(parsed)
                else:
                    self.assertEqual(expected_count, parsed[0])
                observations = iter((selecting, selected, dialog))
                task._wait_equipment = Mock(side_effect=lambda predicate, **_: next(
                    (view for view in observations if predicate(view)), None))
                task._read_equipment = Mock(return_value=selecting)
                task._scroll_to_bottom = Mock(return_value=selecting)
                task._grade_points = Mock(return_value=points)
                task._record_step = Mock()
                with patch(
                    "src.tasks.EquipmentDailyTask.dismantle_check_point",
                    return_value=(0.93, 0.93),
                ):
                    self.assertFalse(task._dismantle_once(inventory, "cycle"))
                task._record_step.assert_not_called()
                self.assertEqual(3, task.operate_click.call_count)

    def test_dismantle_prefers_n_on_same_screen_and_accepts_r_without_n(self):
        frame = np.full((1080, 1920, 3), 65, dtype=np.uint8)
        for n_visible, expected in ((True, "N"), (False, "R")):
            with self.subTest(n_visible=n_visible):
                task = self.task()
                selecting = SimpleNamespace(frame=frame, inventory=(331, 500), selection_count=0)
                selected = SimpleNamespace(frame=frame, inventory=(331, 500), selection_count=1)
                task._scroll_to_bottom = Mock(return_value=selecting)
                task._read_equipment = Mock(return_value=selecting)
                task._wait_equipment = Mock(return_value=selected)
                points = {("R",): [(.47, .8)], ("N",): [(.40, .8)] if n_visible else []}
                task._grade_points = Mock(side_effect=lambda _, grade: points[grade])
                result = task._scan_selection_tab(selecting, selecting.inventory)
                self.assertEqual((selected, expected), result)
                task._scroll_to_bottom.assert_not_called()
                task.operate_click.assert_called_once_with(
                    *points[(expected,)][0], name=f"选择一件 {expected} 级装备", after_sleep=.45,
                )

    def test_dismantle_dialog_retries_once_when_selection_remains_unchanged(self):
        frame = np.full((1080, 1920, 3), 65, dtype=np.uint8)
        before = (438, 1000)
        selected = SimpleNamespace(inventory=before, frame=frame, selection_count=1)
        dialog = equipment_screen(
            (
                ("分解", 0.5, 0.419),
                ("共分解1个装备。", 0.496, 0.468),
                ("取消", 0.455, 0.589),
                ("分解", 0.544, 0.589),
            )
        )
        for reread, expected_dialog, expected_clicks in (
            (SimpleNamespace(inventory=before, frame=frame, selection_count=1), dialog, 2),
            (SimpleNamespace(inventory=before, frame=frame, selection_count=0), None, 1),
            (SimpleNamespace(inventory=(437, 1000), frame=frame, selection_count=1), None, 1),
        ):
            with self.subTest(selection_count=reread.selection_count, inventory=reread.inventory):
                task = self.task()
                task._wait_equipment = Mock(side_effect=[None, dialog])
                task._read_equipment = Mock(return_value=reread)
                reread.dismantle_dialog = None
                with patch(
                    "src.tasks.EquipmentDailyTask.dismantle_check_point",
                    return_value=(0.926, 0.931),
                ):
                    result = task._open_dismantle_dialog(selected, before)
                self.assertIs(expected_dialog, result)
                self.assertEqual(
                    ["核对分解选择"] * expected_clicks,
                    [c.kwargs["name"] for c in task.operate_click.call_args_list],
                )

    def test_dismantle_reward_distinguishes_n_and_r_from_sr_and_ur(self):
        title, cancel = ("分解", 0.5, 0.419), ("取消", 0.455, 0.589)
        confirm = ("分解", 0.544, 0.589)
        powder_only = "共分解1个装备。通过分解可以获得3个精炼粉末。"
        with_stone = "共分解1个装备。通过分解可以获得55个精炼粉末 / 5个精炼石。"
        with_crystal = "共分解1个装备。通过分解可以获得156个精炼粉末 / 45个精炼水晶。"
        garbled_stone = "共分解1个装备。通过分解可以获得55个精炼粉末 / 5个精炼右。"
        ur = "共分解1个装备。通过分解可以获得720个精炼粉末 / 45个精炼水晶。"
        sr_warning = (("SR以上装备", 0.5, 0.5),)
        exclusive_warning = (("专用装备", 0.5, 0.5),)
        for text, extra, grade in (
            (powder_only, (), "N"),
            (with_stone, exclusive_warning, "R"),
            (with_crystal, (*exclusive_warning, *sr_warning), None),
            (ur, sr_warning, None),
            (garbled_stone, (), None),
            (powder_only, sr_warning, None),
        ):
            with self.subTest(text=text):
                screen = equipment_screen((title, (text, 0.496, 0.468), *extra, cancel, confirm))
                reward = screen.dismantle_reward
                self.assertEqual(1, reward[0])
                self.assertEqual(grade, reward[3])
                self.assertEqual(screen.dismantle_dialog, reward[:2])

    def test_dismantle_cancels_mismatched_dialog_and_reselects_r(self):
        before = (438, 1000)
        bag = equipment_screen((("装备438/1000", 0.20, 0.05), ("一键分解", 0.89, 0.93)))
        selecting = equipment_screen(
            (
                ("装备438/1000", 0.20, 0.05),
                ("请选择需要分解的装备。", 0.45, 0.915),
                ("1/2000", 0.40, 0.96),
            )
        )
        selected = SimpleNamespace(inventory=before, frame=selecting.frame, selection_count=1)
        headers = (("分解", 0.5, 0.419),  ("取消", 0.455, 0.589), ("分解", 0.544, 0.589))
        crystal = equipment_screen(
            (
                headers[0],
                ("共分解1个装备。通过分解可以获得156个精炼粉末 / 45个精炼水晶。", 0.496, 0.468),
                *headers[1:],
            )
        )
        stone = equipment_screen(
            (
                headers[0],
                ("共分解1个装备。通过分解可以获得55个精炼粉末 / 5个精炼石。", 0.496, 0.468),
                *headers[1:],
            )
        )
        task = self.task()
        task._enter_dismantle_selection = Mock(return_value=selecting)
        task._scan_selection_tab = Mock(side_effect=[(selected, "N"), (selected, "R")])
        task._open_dismantle_dialog = Mock(side_effect=[crystal, stone])
        task._read_equipment = Mock(return_value=selecting)
        task._leave_selection_page = Mock(return_value=bag)
        task._record_step = Mock()
        task._close_dismantle_result = Mock(return_value=bag)
        with (
            patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="cycle"),
            patch("src.tasks.EquipmentDailyTask.capture_failure_frame") as capture,
        ):
            self.assertTrue(task._dismantle_once(bag, "cycle"))
        self.assertEqual(
            ["dismantle_after_selection", "dismantle_reward_mismatch"],
            [entry.args[1] for entry in capture.call_args_list],
        )
        self.assertEqual(
            [call(selecting, before, 0.5), call(selecting, before, 2.0)],
            task._scan_selection_tab.call_args_list,
        )
        self.assertEqual(
            ["取消品质未确认的分解", "分解一件装备"],
            [c.kwargs["name"] for c in task.operate_click.call_args_list],
        )
        task._leave_selection_page.assert_called_once_with(selecting)
        self.assertEqual(1, task._record_step.call_count)

    def test_refine_page_no_longer_reads_balances(self):
        # 2026-12-10 实机：全屏 OCR 已读到两个余额，全屏已读到时裁开重读会让同一个数出现两次，
        # 余额被当成读不到，精炼因此放弃。现在精炼页不再读余额，只看页面和亮着的按钮。
        task = self.task()
        task.capture_frame = Mock(return_value=np.full((1080, 1920, 3), 220, dtype=np.uint8))

        def box(name, x, y, width=24):
            return [SimpleNamespace(name=name, x=x * 1920 - width / 2, y=y * 1080 - 8,
                                    width=width, height=16)]

        task.ocr = Mock(side_effect=lambda *a, **k: box("精炼装备分数", 0.194, 0.048) + box(
            "1,094,2106,041,447", 0.87, 0.053, width=300
        ) + box("精炼80", 0.8385, 0.928))
        screen = task._read_equipment()
        self.assertTrue(screen.refinement_page)
        self.assertEqual(1, task.ocr.call_count)
        self.assertIsNone(task.ocr.call_args.kwargs.get("name"))
        self.assertIsNotNone(screen.refine_ready)

    def test_refine_button_accepts_split_or_glued_cost_and_requires_a_lit_button(self):
        # 2026-12-10 实机：同一个小圆钮有时读成「精炼」「80」两个词，有时连成「精炼80」，
        # 旧逻辑只认前一种，结果在精炼页白白放弃。现在只认按钮位置和它是亮着的。
        def page(*button):
            return equipment_screen((("精炼装备分数", 0.194, 0.048), *REFINEMENT_RESULT_LABELS[:2],
                                     *button))

        for labels, ready in (
            ((("精炼", 0.8385, 0.928), ("80", 0.8525, 0.928)), True),
            ((("精炼80", 0.8385, 0.928),), True),
            ((("精炼80", 0.8385, 0.928), ("30", 0.807, 0.839)), True),
            ((("连续精炼", 0.688, 0.928),), False),
        ):
            with self.subTest(labels=labels):
                self.assertEqual(ready, page(*labels).refine_ready is not None)
        dim = page(("精炼80", 0.8385, 0.928))
        dim.frame = np.full((1080, 1920, 3), 60, dtype=np.uint8)
        self.assertIsNone(dim.refine_ready)

    def test_refine_reopens_equipment_when_zero_selection_returns_home(self):
        selection = equipment_screen((
            ("装备331/500", .20, .05), ("请选择需要分解的装备。", .45, .915),
            ("0/2000", .40, .96),
        ))
        home = equipment_screen((("我的小屋", .10, .92), ("背包", .19, .92), ("抽抽乐", .30, .92)))
        bag = equipment_screen((("装备331/500", .20, .05), ("一键分解", .89, .93)))
        for destination, reopened in ((home, bag), (bag, None), (home, None)):
            with self.subTest(home=destination is home, reopened=reopened is not None):
                task = self.task()
                del task._open_inventory
                task._click_top_left_back = Mock(return_value=True)
                task._read_equipment = Mock(return_value=home)
                task._frame_confirms_home = Mock(return_value=True)
                views = iter((destination, reopened))

                def observe(predicate, **_):
                    view = next(views, None)
                    return view if view is not None and predicate(view) else None

                task._wait_equipment = Mock(side_effect=observe)
                task._apply_refinement_filter = Mock(return_value=False)
                self.assertFalse(task._refine_once(selection, "cycle"))
                task._click_top_left_back.assert_called_once_with(selection.frame, 1)
                if destination is home:
                    self.assertEqual(["打开背包"], [
                        click.kwargs["name"] for click in task.operate_click.call_args_list
                    ])
                else:
                    task.operate_click.assert_not_called()
                if destination is bag or reopened is not None:
                    task._apply_refinement_filter.assert_called_once_with(bag, False)
                else:
                    task._apply_refinement_filter.assert_not_called()

    def test_refine_once_requires_matching_scores_and_exclusive_detail(self):
        grid = refinement_grid(2)
        good = equipment_screen(
            (
                *REFINEMENT_RESULT_LABELS,
                ("30", 0.807, 0.839),
                ("精炼80", 0.84, 0.93),
            )
        )
        conflict = equipment_screen(
            (
                *REFINEMENT_RESULT_LABELS[:3],
                REFINEMENT_RESULT_LABELS[-1],
                ("所需材料30", 0.77, 0.839),
                ("50", 0.808, 0.839),
                ("80", 0.822, 0.839),
                ("精炼80", 0.84, 0.93),
            )
        )
        marker, exclusive, button = EXCLUSIVE_DETAIL_LABELS
        for detail_labels, upper, first, lower, accepted in (
            ((marker, exclusive, button), ["22"], good, "22", True),
            ((marker, ("基本能力+9", 0.284, 0.51), button), [], good, "22", True),
            ((exclusive, button), [], good, "22", False),
            ((marker, ("专用装备", 0.61, 0.54), button), [], good, "22", False),
            ((marker, ("基本能力+8", 0.284, 0.51), button), [], good, "22", False),
            ((marker, exclusive, button), ["22"], conflict, "22", True),
        ):
            with self.subTest(
                detail=detail_labels, upper=upper, lower=lower, unreadable_cost=first is conflict
            ):
                task = self.task()
                detail = equipment_screen(detail_labels)
                task._read_equipment = Mock(return_value=grid)
                attach_batch_ocr(task, Mock(return_value=[[("24", .99), ("22", .99)]]))
                task._apply_refinement_filter = Mock(return_value=True)
                observations = iter((grid, detail, first, good))
                task._wait_equipment = Mock(
                    side_effect=lambda predicate, **_: next(
                        (v for v in observations if predicate(v)), None
                    )
                )
                task._record_step = Mock()

                def score(value):
                    return SimpleNamespace(name=value, x=40, y=40, width=20, height=20)

                task.ocr = Mock(side_effect=[[score(n) for n in upper], [score(lower)], [], []])
                task._scan_scored_gear = Mock(wraps=task._scan_scored_gear)

                def click(*_, name, **kwargs):
                    if name == "精炼一次":
                        task._record_step.assert_called_once_with(
                            REFINE_STEP,
                            "cycle",
                            "pending",
                            {"clicked": True},
                            attempt=None,
                        )

                task.operate_click.side_effect = click
                with patch(
                    "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="cycle"
                ):
                    self.assertEqual(accepted, task._refine_once(grid, "cycle"))
                actions = [c.kwargs["name"] for c in task.operate_click.call_args_list]
                self.assertEqual(int(accepted), actions.count("精炼一次"))
                self.assertEqual(int(accepted), task._record_step.call_count)
                task._scan_scored_gear.assert_called_once()

    def test_gear_detail_retry_rechecks_original_cell_and_preserves_submission_count(self):
        grid = refinement_grid(1)
        point = grid.occupied_badge_cells()[0][0][0]
        bx, by = (p + offset for p, offset in zip(point, GEAR_BADGE_OFFSET))
        other = refinement_grid(1)
        other.labels.append(("22", bx, by))
        moved = refinement_grid(1)
        moved.frame = np.roll(grid.frame, 126, axis=1)
        detail = equipment_screen(EXCLUSIVE_DETAIL_LABELS)
        forge = equipment_screen((*REFINEMENT_RESULT_LABELS, ("30", .807, .839),
                                  ("精炼80", .84, .93)))
        for scenario, recheck, second_detail, retry_count, success in (
            ("same cell", [grid, grid], detail, 1, True),
            ("late detail", [grid, detail], None, 0, True),
            ("different score", [grid, other], None, 0, False),
            ("moved cell", [grid, moved], None, 0, False),
            ("still closed", [grid, grid], None, 1, False),
            ("window changed", [grid, grid], None, 1, False),
        ):
            with self.subTest(scenario=scenario):
                task = self.task()
                attach_batch_ocr(task, Mock(return_value=[[("21", .99)]]))
                task.ocr = Mock(return_value=badge_boxes("21"))
                task._apply_refinement_filter = Mock(return_value=True)
                task._read_equipment = Mock(side_effect=[grid, *recheck])
                task._wait_equipment = Mock(side_effect=[grid, forge])
                task._wait_gear_detail = Mock(side_effect=[None, second_detail])
                task._record_step = Mock()
                if scenario == "window changed":
                    task.operate_click.side_effect = [None, InputTargetChanged()]
                with patch(
                    "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="day",
                ):
                    self.assertIs(task._refine_once(grid, "day"), success)
                calls = task.operate_click.call_args_list
                retries = [c for c in calls if c.kwargs["name"] == "重新查看原格装备"]
                self.assertEqual(retry_count, len(retries))
                self.assertEqual(point, calls[0].args)
                for click in [calls[0], *retries]:
                    self.assertEqual(point, click.args)
                    self.assertTrue(click.kwargs["require_fresh_target"])
                self.assertEqual(int(success), sum(c.kwargs["name"] == "精炼一次" for c in calls))
                self.assertEqual(int(success), task._record_step.call_count)

    def test_local_badge_scan_recovers_full_frame_misses_and_retries_one_click(self):
        grid = refinement_grid(3)
        self.assertEqual([], grid.scored_gear())
        point = grid.occupied_badge_cells()[0][2][0]
        detail = equipment_screen(EXCLUSIVE_DETAIL_LABELS)
        forge = equipment_screen((*REFINEMENT_RESULT_LABELS, ("精炼80", .84, .93)))
        for dropped in (False, True):
            with self.subTest(dropped=dropped):
                task = self.task()
                batch_ocr = attach_batch_ocr(
                    task, Mock(return_value=[[("24", 0.99), ("21", 0.99), ("6", 0.99)]])
                )
                task._apply_refinement_filter = Mock(return_value=True)
                task._wait_equipment = Mock(side_effect=[grid, forge])
                task._read_equipment = Mock(return_value=grid)
                task._wait_gear_detail = Mock(side_effect=[None, detail] if dropped else [detail])
                task.ocr = Mock(side_effect=[badge_boxes("6"), badge_boxes("6")])
                task._submit_equipment_click = Mock()
                task._record_step = Mock()
                with patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle",
                           return_value=CYCLE):
                    self.assertTrue(task._refine_once(grid, CYCLE))
                calls = task.operate_click.call_args_list
                self.assertEqual(point, calls[0].args)
                self.assertEqual(int(dropped), sum(
                    c.kwargs["name"] == "重新查看原格装备" for c in calls))
                batch_ocr.assert_called_once()
                self.assertEqual(3, len(batch_ocr.call_args.args[0]))
                self.assertEqual(
                    {"det": False, "cls": False},
                    batch_ocr.call_args.kwargs,
                )
                self.assertEqual(2 * int(dropped), task.ocr.call_count)
                task._submit_equipment_click.assert_called_once()
                task._record_step.assert_called_once()

    def test_local_badge_scan_rejects_ambiguous_scores_and_empty_cells(self):
        grid = refinement_grid(8)
        large = EquipmentScreen(np.repeat(np.repeat(grid.frame, 2, axis=0), 2, axis=1), [])
        point = grid.occupied_badge_cells()[0][0][0]
        np.testing.assert_array_equal(grid.gear_badge_reading(point)[1],
                                      large.gear_badge_reading(point)[1])
        task = self.task()
        batch_ocr = attach_batch_ocr(task, Mock(return_value=[[
            ("24", 0.99), ("+6", 0.99), ("47", 0.99), ("6", 0.89),
            ("21", 0.99), ("21a", 0.99), ("5", 0.99), ("6", 0.95),
        ]]))
        found = task._scan_scored_gear(grid, 23, [])
        self.assertEqual([6, 21], [score for score, _ in found])
        batch_ocr.assert_called_once()
        self.assertEqual(8, len(batch_ocr.call_args.args[0]))
        batch_ocr = attach_batch_ocr(task, Mock(return_value=[[("6", 0.99)] * 7]))
        task._scan_scored_gear(grid, 17, [found[0][1]])
        batch_ocr.assert_called_once()
        self.assertEqual(7, len(batch_ocr.call_args.args[0]))
        for fill in (30, 220):
            batch_ocr.reset_mock()
            blank = equipment_screen((("装备105/500", .2, .05), ("一键分解", .89, .93)), fill=fill)
            self.assertEqual([], task._scan_scored_gear(blank, 23, []))
            batch_ocr.assert_not_called()
        batch_ocr = attach_batch_ocr(task, Mock(return_value=[[("24", 0.99)] * 8]))
        task._apply_refinement_filter = Mock(return_value=True)
        task._wait_equipment = Mock(return_value=grid)
        task._record_step = Mock()
        self.assertIs(False, task._refine_once(grid, CYCLE))
        task._record_step.assert_not_called()
        task.operate_click.assert_not_called()

    def test_local_scan_rechecks_list_and_allows_only_one_rescan(self):
        grid, moved, moving = (refinement_grid(1, tone=tone) for tone in (100, 140, 180))
        home = equipment_screen(())
        changed_inventory = refinement_grid(1)
        changed_inventory.labels[0] = ("装备104/500", .2, .05)
        detail = equipment_screen(EXCLUSIVE_DETAIL_LABELS)
        forge = equipment_screen((*REFINEMENT_RESULT_LABELS, ("精炼80", .84, .93)))
        for fresh, accepted, scans in (
            ([moved, moved], True, 2), ([moved, moving], False, 2),
            ([home], False, 1), ([changed_inventory], False, 1),
        ):
            with self.subTest(accepted=accepted, scans=scans, last=fresh[-1].inventory):
                task = self.task()
                batch_ocr = attach_batch_ocr(task, Mock(return_value=[[("6", 0.99)]]))
                task._apply_refinement_filter = Mock(return_value=True)
                task._wait_equipment = Mock(side_effect=[grid, forge])
                task._read_equipment = Mock(side_effect=fresh)
                task._wait_gear_detail = Mock(return_value=detail)
                task._submit_equipment_click = Mock()
                with patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle",
                           return_value=CYCLE):
                    self.assertIs(accepted, task._refine_once(grid, CYCLE))
                self.assertEqual(scans, batch_ocr.call_count)
                if not accepted:
                    task.operate_click.assert_not_called()
                    task._submit_equipment_click.assert_not_called()

    def test_local_retry_requires_agreement_with_all_full_and_local_digits(self):
        grid = refinement_grid(1)
        point = grid.occupied_badge_cells()[0][0][0]
        original = grid.gear_retry_images(point)
        bx, by = (p + offset for p, offset in zip(point, GEAR_BADGE_OFFSET))
        for full, local, accepted in (
            (("21",), ("21", "21"), True), (("21",), ("22",), False),
            (("21",), ("21", "197"), False), (("21", "197"), ("21",), False),
            ((), ("2", "1"), False),
        ):
            with self.subTest(full=full, local=local):
                view = refinement_grid(1)
                view.labels.extend((number, bx, by) for number in full)
                task = self.task()
                task._read_equipment = Mock(return_value=view)
                task.ocr = Mock(return_value=badge_boxes(*local))
                result = task._check_gear_retry(grid.inventory, point, 21, original,
                                               require_local_badge=True)
                self.assertIs(view if accepted else None, result)
                self.assertEqual(2 if accepted else 1, task.ocr.call_count)
                task.operate_click.assert_not_called()

    def test_under_17_falls_back_to_untried_first_cell_after_local_candidate_rejected(self):
        grid = refinement_grid(2)
        first, second = [point for point, _ in grid.occupied_badge_cells()[0]]
        rejected = equipment_screen((("设置自定义标记", .336, .449), ("X", .741, .300)))
        detail = equipment_screen(EXCLUSIVE_DETAIL_LABELS)
        forge = equipment_screen((*REFINEMENT_RESULT_LABELS, ("精炼80", .84, .93)))
        task = self.task()
        task.config[REFINE_MODE_KEY] = REFINE_MODE_UNDER_17
        attach_batch_ocr(
            task, Mock(side_effect=[[[("", 0.0), ("6", 0.99)]], [[("", 0.0)]]])
        )
        task._apply_refinement_filter = Mock(return_value=True)
        task._wait_equipment = Mock(side_effect=[grid, forge])
        task._wait_gear_detail = Mock(side_effect=[rejected, detail])
        task._close_equipment_detail = Mock(return_value=grid)
        task._read_equipment = Mock(return_value=grid)
        task._submit_equipment_click = Mock()
        with patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value=CYCLE):
            self.assertTrue(task._refine_once(grid, CYCLE))
        selected = [c.args for c in task.operate_click.call_args_list
                    if c.kwargs["name"] == "查看筛选后的装备"]
        self.assertEqual([second, grid.first_equipment_cell], selected)
        self.assertTrue(task._same_gear_cell(first, [grid.first_equipment_cell]))
        task._submit_equipment_click.assert_called_once()

    def test_batch_badge_scan_beats_higher_full_frame_score_and_overrides_same_cell(self):
        grid = refinement_grid(2)
        first, second = [point for point, _ in grid.occupied_badge_cells()[0]]
        task = self.task()
        # Full-frame saw only 18 on the second cell; batch scan finds 6 on the first.
        grid.scored_gear = Mock(return_value=[(18, second)])
        batch_ocr = attach_batch_ocr(task, Mock(return_value=[[("6", 0.99), ("18", 0.99)]]))
        task._read_equipment = Mock(return_value=grid)
        score, point, _, _, _, from_local = task._pick_refine_candidate(
            grid, False, 23, [], True,
        )
        self.assertEqual((6, first, True), (score, point, from_local))

        # Full-frame misread 6 on the first cell; batch scan reads 18 on first and 17 on second.
        grid.scored_gear = Mock(return_value=[(6, first)])
        batch_ocr.return_value = [[("18", 0.99), ("17", 0.99)]]
        score, point, _, _, _, from_local = task._pick_refine_candidate(
            grid, False, 23, [], True,
        )
        self.assertEqual((17, second, True), (score, point, from_local))
        batch_ocr.return_value = [[("24", .99), ("18", .99)]]
        self.assertIsNone(task._pick_refine_candidate(grid, True, 17, [], True)[1])

    def test_batch_badge_scan_aborts_on_misaligned_count_without_first_cell_fallback(self):
        grid = refinement_grid(2)
        for bad_reads in ([[("6", 0.99)]], [[("6", 0.99), ("17", 0.99), ("18", 0.99)]], []):
            with self.subTest(bad_reads=bad_reads):
                task = self.task()
                task.config[REFINE_MODE_KEY] = REFINE_MODE_UNDER_17
                attach_batch_ocr(task, Mock(return_value=bad_reads))
                task._apply_refinement_filter = Mock(return_value=True)
                task._wait_equipment = Mock(return_value=grid)
                task._record_step = Mock()
                self.assertIs(False, task._refine_once(grid, CYCLE))
                task.operate_click.assert_not_called()
                task._record_step.assert_not_called()

    def test_batch_badge_scan_returns_empty_on_non_grid_pages(self):
        non_grid_screens = (
            equipment_screen(()),
            equipment_screen((("装备105/500", .2, .05), ("请选择需要分解的装备。", .45, .915))),
            equipment_screen((("装备105/500", .2, .05), ("装备筛选", .50, .25))),
            equipment_screen((("装备105/500", .2, .05), ("一键分解", .89, .93)), fill=30),
        )
        for screen in non_grid_screens:
            task = self.task()
            batch_ocr = attach_batch_ocr(task, Mock())
            score, point, _, _, _, _ = task._pick_refine_candidate(screen, True, 17, [], True)
            self.assertIsNone(score)
            self.assertIsNone(point)
            batch_ocr.assert_not_called()

    def test_first_cell_retry_requires_two_occupied_matching_frames(self):
        labels = (("装备523/2000", .2, .05), ("一键分解", .89, .93))
        grid = equipment_screen(labels)
        point = grid.first_equipment_cell
        x, y = round(point[0] * 1920), round(point[1] * 1080)
        grid.frame[y-16:y, x-16:x] = 35
        original = grid.gear_retry_images(point)
        for last in (grid, equipment_screen(labels, fill=30)):
            task = self.task()
            task._read_equipment = Mock(side_effect=[grid, last])
            confirmed = task._check_gear_retry(grid.inventory, point, None, original)
            self.assertIs(confirmed, grid if last is grid else None)
            task.operate_click.assert_not_called()

    def test_refinement_filter_confirms_requested_toggles_and_closes_on_failure(self):
        grid = equipment_screen((("装备766/814", .20, .05), ("一键分解", .89, .93)))

        def filter_screen(enhance, score):
            screen = equipment_screen((
                ("装备筛选", .50, .25), ("强化阶段", .54, .29), ("+9▲", .714, .327),
                ("强化分数", .54, .39), ("17▼", .633, .436),
                ("保存", .633, .750), ("确认", .715, .750), ("X", .72, .236),
            ))
            for x, y, state in ((.714, .327, enhance), (.633, .436, score)):
                px, py = round(x * 1920), round(y * 1080)
                screen.frame[py - 15:py + 15, px - 37:px + 37] = 35
                screen.frame[py - 5:py + 5, px - 17:px + 17] = (
                    220 if state is True else 60 if state is False else 95
                )
            return screen

        for wanted, initial, observed, actions, accepted in (
            (True, (False, False), ((True, False), (True, True)),
             ("筛选+9以上装备", "筛选17分以下装备", "确认装备筛选"), True),
            (False, (True, True), ((True, False),), ("取消17分筛选", "确认装备筛选"), True),
            (True, (True, True), (), ("确认装备筛选",), True),
            (False, (None, False), (), ("关闭装备筛选",), False),
        ):
            with self.subTest(wanted=wanted, initial=initial):
                task = self.task()
                dialog = filter_screen(*initial)
                reads = iter((dialog, *(filter_screen(*states) for states in observed), grid))
                task._wait_equipment = Mock(
                    side_effect=lambda predicate, **_: next(
                        (view for view in reads if predicate(view)), None
                    )
                )
                task._read_equipment = Mock(return_value=dialog)
                self.assertIs(accepted, task._apply_refinement_filter(grid, wanted))
                self.assertEqual(
                    ["打开装备筛选", *actions],
                    [c.kwargs["name"] for c in task.operate_click.call_args_list],
                )

    def test_refinement_requires_two_confirmed_empty_frames_to_skip(self):
        inventory_label = ("装备766/814", .20, .05)
        empty = equipment_screen((inventory_label, ("一键分解", .89, .93)), fill=35)
        missing_control = equipment_screen((inventory_label,), fill=35)
        occupied = equipment_screen((inventory_label, ("一键分解", .89, .93)))
        for views, expected in (
            ((missing_control, empty), False),
            ((empty, missing_control, empty), False),
            ((empty, empty), REFINE_SKIPPED),
            ((occupied,), False),
        ):
            with self.subTest(expected=expected, frames=len(views)):
                task = self.task()
                task._apply_refinement_filter = Mock(return_value=True)
                task._read_equipment = Mock(return_value=empty)
                task._wait_equipment = Mock(
                    side_effect=lambda predicate, **_: next(
                        (view for view in views if predicate(view)), None
                    )
                )
                task._record_step = Mock()
                self.assertIs(expected, task._refine_once(occupied, "cycle"))
                task._record_step.assert_not_called()
                task.operate_click.assert_not_called()

    def test_refinement_after_maxed_closes_detail_and_reads_new_candidate_positions(self):
        before = refinement_grid(2)
        after = refinement_grid(3)
        detail = equipment_screen((*EXCLUSIVE_DETAIL_LABELS, ("X", .741, .300)))
        maxed = equipment_screen((*REFINEMENT_RESULT_LABELS, ("达到最大强化级别", .75, .93)))
        ready = equipment_screen(
            (*REFINEMENT_RESULT_LABELS, ("30", .807, .839), ("精炼80", .84, .93)),
        )
        for mode in (None, REFINE_MODE_UNDER_17):
            with self.subTest(mode=mode):
                task = self.task()
                task.config[REFINE_MODE_KEY] = mode
                task._read_equipment = Mock(side_effect=[before, after])
                attach_batch_ocr(task, Mock(side_effect=[
                    [[("9", .99), ("16", .99)]], [[("24", .99), ("16", .99)]],
                ]))
                task._apply_refinement_filter = Mock(return_value=True)
                task._leave_refinement = Mock(return_value=detail)
                task._record_step = Mock()
                observations = iter((before, detail, maxed, after, detail, ready))
                task._wait_equipment = Mock(
                    side_effect=lambda predicate, **_: next(
                        (v for v in observations if predicate(v)), None
                    )
                )
                with patch(
                    "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="cycle"
                ):
                    self.assertTrue(task._refine_once(before, "cycle"))
                task._leave_refinement.assert_called_once_with(maxed)
                clicks = task.operate_click.call_args_list
                self.assertEqual("关闭装备详情", clicks[2].kwargs["name"])
                self.assertEqual(after.occupied_badge_cells()[0][2][0], clicks[3].args)
                self.assertEqual(1, task._record_step.call_count)

    def test_legacy_refinement_evidence_reconciles(self):
        task = self.task()
        for legacy in ({"remaining": [100, 200]}, {"before": [130, 280]}):
            with self.subTest(legacy=legacy):
                self.assertTrue(task._reconcile_submission(REFINE_STEP, legacy))

    def test_pending_dismantle_requires_result_and_inventory_delta_before_refinement(self):
        task = self.task()
        cycle = "1.0"
        task._open_inventory = EquipmentDailyTask._open_inventory.__get__(task)
        task._dismantle_once = Mock()
        task._refine_once = Mock(return_value=True)
        inventory = equipment_screen((("装备738/814", 0.20, 0.05), ("键分解", 0.889, 0.928)))
        wrong_count = equipment_screen((("装备737/814", .20, .05), ("键分解", .889, .928)))
        for labels, reads, ok, expected_clicks in (
            (DISMANTLE_RESULT_LABELS, [inventory] * 3, True, 1),
            (DISMANTLE_RESULT_LABELS[:2], [inventory] * 3, True, 1),
            (DISMANTLE_RESULT_LABELS, [inventory, wrong_count, wrong_count, inventory], False, 1),
            (DISMANTLE_RESULT_LABELS[1:2], [], False, 0),
            (DISMANTLE_RESULT_LABELS[2:], [], False, 0),
            (DISMANTLE_RESULT_LABELS, [], False, 3),
        ):
            with (
                self.subTest(labels=labels, stable=bool(reads)),
                isolated_stage_history(),
            ):
                task._record_step(DISMANTLE_STEP, cycle, "pending", {"inventory": [739, 814]})
                result = equipment_screen(labels)
                task._read_equipment = Mock(side_effect=[result, inventory])
                observations = iter([result, result, *reads] if reads else [result] * 12)
                task._wait_equipment = Mock(
                    side_effect=lambda predicate, **_: next(
                        (v for v in observations if predicate(v)), None
                    )
                )
                task.operate_click.reset_mock()
                task._refine_once.reset_mock()
                with patch(
                    "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value=cycle
                ):
                    self.assertEqual(ok, task.run())
                task._dismantle_once.assert_not_called()
                self.assertEqual(int(ok), task._refine_once.call_count)
                if ok:
                    task._refine_once.assert_called_once_with(inventory, cycle, None)
                self.assertEqual(
                    ["关闭分解结果"] * expected_clicks,
                    [c.kwargs["name"] for c in task.operate_click.call_args_list],
                )
                stage = run_history.default_store().stage("EquipmentDailyTask", DISMANTLE_STEP)
                self.assertEqual("done" if ok else "pending", stage["state"])
                self.assertEqual({"inventory": [739, 814]}, stage["evidence"])

    def test_retry_only_dismantles_after_a_zero_selection_failure_and_confirmed_refine(self):
        task = self.task()
        bag = equipment_screen((("装备301/500", .20, .05), ("一键分解", .89, .93)))
        selecting = equipment_screen((
            ("装备301/500", .20, .05), ("请选择需要分解的装备。", .45, .915),
            ("0/2000", .40, .96),
        ))
        task._open_inventory = Mock(return_value=bag)
        task._read_equipment = Mock(return_value=selecting)
        task._dismantle_once = Mock(side_effect=(False, True))
        task._refine_once = Mock(return_value=True)
        with patch("src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="1.0"):
            self.assertFalse(task.run())
            self.assertEqual("deferred", run_history.default_store().stage(
                "EquipmentDailyTask", DISMANTLE_STEP)["state"])
            self.assertTrue(task.run())
        self.assertEqual(2, task._dismantle_once.call_count)
        task._refine_once.assert_called_once()

    def test_pending_refinement_is_closed_without_rereading_the_forge_page(self):
        # 点击精炼后不再核对结果：上次留在「已点击待确认」的记录直接记为完成，
        # 不再读精炼页、不重复点击；旧版带点击前余额的记录同样按已点击处理。
        for evidence in ({"clicked": True}, {"before": [321581, 2820083]}):
            with self.subTest(evidence=evidence):
                task = self.task()
                task._record_step(DISMANTLE_STEP, "1.0", "done")
                task._record_step(REFINE_STEP, "1.0", "pending", evidence)
                with patch.object(BaseBD2Task, "recover_daily_home") as leave:
                    self.assertFalse(task.recover_daily_home())
                    leave.assert_not_called()
                task._refine_once = Mock()
                task._read_equipment = Mock()
                task.ocr = Mock()
                with patch(
                    "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="1.0"
                ):
                    self.assertTrue(task.run())
                record = run_history.default_store().stage("EquipmentDailyTask", REFINE_STEP)
                self.assertEqual(("done", evidence), (record["state"], record["evidence"]))
                task._refine_once.assert_not_called()
                task._read_equipment.assert_not_called()
                task.ocr.assert_not_called()
                task.operate_click.assert_not_called()

    def test_equipment_round_resumes_only_the_unfinished_step(self):
        for case in ("completed_round", "no_eligible_equipment", "legacy_done"):
            with self.subTest(case=case), isolated_stage_history() as store:
                task = self.task()
                task._dismantle_once = Mock(
                    return_value=DISMANTLE_SKIPPED if case == "no_eligible_equipment" else True)
                task._refine_once = Mock(side_effect=[True, False, True])
                with patch(
                    "src.tasks.EquipmentDailyTask.equipment_daily_cycle", return_value="1.0"
                ):
                    if case == "legacy_done":
                        task.config["_仅执行未完成步骤"] = True
                        task._record_step(DISMANTLE_STEP, "1.0", "done")
                        task._record_step(REFINE_STEP, "1.0", "done")
                        self.assertTrue(task.run())
                        task._open_inventory.assert_not_called()
                        task._dismantle_once.assert_not_called()
                        task._refine_once.assert_not_called()
                    elif case == "no_eligible_equipment":
                        task._refine_once.side_effect = [False, True]
                        self.assertFalse(task.run())
                        self.assertTrue(task.run())
                        task._dismantle_once.assert_called_once()
                        self.assertEqual(2, task._refine_once.call_count)
                        record = store.stage("EquipmentDailyTask", DISMANTLE_STEP)
                        self.assertEqual(("done", "no_eligible_equipment"),
                                         (record["state"], record["evidence"]["skipped"]))
                    else:
                        self.assertTrue(task.run())
                        self.assertFalse(task.run())
                        self.assertTrue(task.run())
                        first, second = [c.args[2] for c in task._dismantle_once.call_args_list]
                        self.assertNotEqual(first, second)
                        self.assertEqual([first, second, second],
                                         [c.args[2] for c in task._refine_once.call_args_list])
                task.operate_click.assert_not_called()


class ActivityFlowTest(unittest.TestCase):
    def test_navigation_waits_through_loading_and_limits_only_source_retries(self):
        menu = event_menu()
        loading = activity_screen((("Honest", .5, .45), ("Clause", .5, .52)), fill=22)
        target = challenge_list(1, ((1, .14),))
        for scenario in ("slow", "dropped", "stuck", "unknown", "timeout", "return"):
            with self.subTest(scenario=scenario):
                task = self.task()
                tick = [0.0]
                sent = []
                task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
                task.operate_click.side_effect = lambda *_, **__: sent.append(tick[0])
                source, destination = menu, target
                if scenario == "return":
                    source, destination = target, menu
                    source.frame[30:70, 150:180] = 220
                    source.frame[30:70, 150:170] = 0

                def read():
                    if not sent or scenario == "stuck":
                        return source
                    if scenario == "unknown":
                        return activity_screen((), fill=150)
                    if scenario == "timeout":
                        return loading
                    if scenario == "dropped" and len(sent) < 2:
                        return source
                    return loading if tick[0] < sent[-1] + 30 else destination

                task._read_activity = Mock(side_effect=read)
                with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                    result = (task._back_to_menu(source) if scenario == "return"
                              else task._open_mode(source, CHALLENGE))
                self.assertIs(result, None if scenario in ("stuck", "unknown", "timeout")
                              else destination)
                self.assertEqual(3 if scenario == "stuck" else 2 if scenario == "dropped" else 1,
                                 len(sent))
                self.assertGreaterEqual(sent[0], 1.5)
                self.assertTrue(all(b-a >= 3 for a, b in zip(sent, sent[1:])))
                self.assertLessEqual(tick[0], 62)
        self.assertFalse(menu.loading)
        self.assertFalse(target.loading)
        self.assertTrue(loading.loading)

    def test_resource_guard_blocks_all_pending_steps_and_refresh_window(self):
        task = self.task()
        run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE, evidence={})
        self.assertFalse(task._fight(activity_battle(CHALLENGE, 15, 5), (.5, .9), (5, 5), CYCLE))
        task.operate_click.assert_not_called()
        for hour, minute, blocked in ((7, 57, False), (7, 58, True), (8, 1, True), (8, 2, False)):
            stamp = datetime(2026, 12, 6, hour, minute, tzinfo=run_history.BEIJING_TZ).timestamp()
            with patch("src.tasks.ActivityDailyTask.time", return_value=stamp):
                self.assertEqual(blocked, ActivityDailyTask._submission_window(task, 0) is not None)
                if hour == 7 and minute == 57:
                    self.assertIsNotNone(ActivityDailyTask._submission_window(task, 1260))

    def test_pending_reward_relocates_before_dismiss_and_reconciles_without_resubmitting(self):
        evidence = dict(mode=NORMAL, stage=5, before=5, capacity=5, amount=5)
        reward = activity_battle(NORMAL, 5, 0, reward=True)
        spent = activity_battle(NORMAL, 6, 0)
        for scenario in ("retry", "gone", "exhausted", "ambiguous"):
            with self.subTest(scenario=scenario):
                task = self.task()
                task.sleep = Mock()
                run_history.save_stage(task, QUICK_BATTLE_STEP, "pending", scope=CYCLE,
                                       evidence=evidence)
                frames = [reward, reward, reward]
                if scenario == "retry":
                    frames.extend([reward] * 4 + [spent, spent])
                elif scenario == "gone":
                    frames.extend([spent] * 3)
                else:
                    frames.extend([reward] * 20)
                task._read_activity = Mock(side_effect=frames)
                delivered = []

                def click(*point, name, retry_target, **kwargs):
                    self.assertEqual("关闭活动战斗结果", name)
                    fresh = retry_target()
                    if scenario == "gone":
                        self.assertIsNone(fresh)
                    else:
                        self.assertEqual(point, fresh)
                    if scenario == "retry" and task.operate_click.call_count == 2:
                        delivered.append(point)
                        return
                    error = InputTargetChanged("interrupted")
                    error.input_not_dispatched = scenario != "ambiguous"
                    raise error

                task.operate_click.side_effect = click
                if scenario == "ambiguous":
                    with self.assertRaises(InputTargetChanged):
                        task._run_activity()
                else:
                    self.assertEqual(scenario != "exhausted", task._run_activity())
                state = run_history.read_stage(task, QUICK_BATTLE_STEP)["state"]
                self.assertEqual("done" if scenario in ("retry", "gone") else "pending", state)
                self.assertEqual(int(scenario == "retry"), len(delivered))

    def test_pending_auto_advance_waits_for_stable_list_balance_without_resubmitting(self):
        task = self.task()
        tick = [0.0]
        task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
        screen = SimpleNamespace(stage_page=(NORMAL, 2), find=lambda *_: (None, None),
                                 labels=[], advance_entry=(.9, .9), loading=False,
                                 advance_progress=None, advancing=False, advance_result=None)
        task._read_activity = Mock(return_value=screen)
        task._ap = Mock(return_value=(4, 5))
        evidence = dict(mode=NORMAL, stage=1, before=5, capacity=5, amount=5, advance=True)
        run_history.save_stage(task, QUICK_BATTLE_STEP, "pending", scope=CYCLE, evidence=evidence)
        with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
            self.assertFalse(task._run_activity())
        record = run_history.read_stage(task, QUICK_BATTLE_STEP)
        self.assertEqual(("deferred", 4), (record["state"], record["evidence"]["after"]))
        self.assertTrue(record["evidence"]["partial"])
        self.assertGreaterEqual(tick[0], 3)
        task.config["_仅执行未完成步骤"] = True
        task._read_activity.reset_mock()
        self.assertFalse(task._run_activity())
        task._read_activity.assert_not_called()
        task.operate_click.assert_not_called()

    def test_auto_advance_returns_from_victory_and_verifies_list_without_new_battle(self):
        labels = (("VICTORY", .77, .065), ("MISSION COMPLETED", .76, .135),
                  ("普通战斗10", .81, .18), ("0/5", .92, .055),
                  ("返回", .76, .935), ("前往下一个战斗", .85, .935))
        for scenario in ("complete", "partial", "wrong_stage", "running", "unreadable_ap", "final",
                         "challenge", "wrong_mode", "defeat"):
            with self.subTest(scenario=scenario):
                task = self.task()
                tick, clicked = [0.0], []
                task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
                victory = activity_screen(labels, fill=180)
                mode = CHALLENGE if scenario in ("challenge", "wrong_mode", "defeat") else NORMAL
                if scenario == "challenge":
                    victory = activity_screen([*labels[:2], ("挑战战斗10", .81, .18), *labels[3:]])
                if scenario == "defeat":
                    victory = activity_screen([("DEFEAT", .77, .06), ("重新挑战", .91, .935)])
                if scenario == "final":
                    victory = activity_screen((
                        ("VICTORY,", .77, .065), ("ISSIONCOMPLETED", .76, .135),
                        ("普通战斗15", .81, .18), ("0/5", .92, .055),
                        ("返回", .8203, .935), ("重新挑战", .914, .935),
                    ), fill=180)
                if scenario == "wrong_stage":
                    victory = activity_screen([*labels[:2], ("普通战斗11", .81, .18), *labels[3:]])
                running = activity_screen((
                    ("自动战斗进行中：第5次", .14, .88), ("结束自动战斗", .44, .90),
                ), fill=180)
                self.assertTrue(running.advancing)
                self.assertIsNone(running.advance_progress)
                self.assertIsNone(running.advance_result)
                if scenario not in ("wrong_stage", "final", "challenge", "defeat"):
                    self.assertEqual(((NORMAL, 10), (.76, .935)), victory.advance_result)
                spent = activity_battle(mode, 10, 0)
                spent.quick_button = lambda: None if scenario == "complete" else (True, (.58, .92))
                task._ap = Mock(return_value=(None if scenario == "unreadable_ap" else
                                             (1 if scenario == "partial" else 0, 5)))

                def click(*point, **_):
                    self.assertGreaterEqual(tick[0], 1.5)
                    clicked.append(point)

                task.operate_click.side_effect = click
                task._read_activity = lambda: (spent if clicked else
                                              running if scenario == "running" and tick[0] < 12
                                              else activity_screen([], fill=180)
                                              if scenario == "final" and tick[0] == 1.0
                                              else victory)
                evidence = dict(mode=mode, stage=11 if scenario == "final" else 6,
                                before=5, capacity=5, amount=5,
                                advance=True)
                if scenario == "complete":
                    evidence["submitted_at"] = 1
                run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE,
                                       evidence=evidence)
                with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                    self.assertEqual(scenario in ("complete", "running", "final", "challenge"),
                                     task._run_activity())
                record = run_history.read_stage(task, ADVANCE_STEP)
                self.assertEqual({"complete": "done", "running": "done", "final": "done",
                                  "partial": "deferred",
                                  "challenge": "done", "wrong_mode": "pending", "defeat": "pending",
                                  "wrong_stage": "pending", "unreadable_ap": "pending"}[scenario],
                                 record["state"])
                rejected = scenario in ("wrong_stage", "unreadable_ap", "wrong_mode", "defeat")
                self.assertEqual([] if rejected
                                 else [(.8203 if scenario == "final" else .76, .935)], clicked)

    def test_victory_labels_require_stage_mission_and_paired_footer(self):
        labels = [("VICTORY,", .77, .065), ("MISSION", .71, .135),
                  ("COMPLETED", .80, .135), ("普通战斗15", .81, .18),
                  ("返回", .8203, .935), ("重新挑战", .914, .935)]
        for changed, accepted in (
            (labels, True),
            ([("IVICTORY", .7615, .0644), *labels[1:]], True),
            ([("IVICTORY-", .7677, .0634), *labels[1:]], True),
            ([("I VICTORY", .7615, .0644), *labels[1:]], True),
            ([("lVICTORY", .7615, .0644), *labels[1:]], True),
            ([("1VICTORY", .7615, .0644), *labels[1:]], True),
            ([("|VICTORY", .7615, .0644), *labels[1:]], True),
            ([("AVICTORY", .7615, .0644), *labels[1:]], False),
            ([("IIVICTORY", .7615, .0644), *labels[1:]], False),
            ([("VICTORY2", .7615, .0644), *labels[1:]], False),
            ([("DEFEAT", .7615, .0644), *labels[1:]], False),
            ([*labels[:3], ("普通战斗10", .81, .18), *labels[4:]], True),
            ([labels[0], ("MISSION COMPLETED", .76, .135), *labels[3:]], True),
            ([labels[0], ("ISSIONCOMPLETED", .76, .135), *labels[3:]], True),
            ([*labels, ("T", .75, .135)], False),
            ([labels[0], *labels[2:]], False),
            (labels[1:], False),
            ([*labels[:-1], ("重新挑战", .5, .935)], False),
            ([*labels[:-1], ("重新挑战", .80, .935)], False),
            ([*labels[:-1], ("重新挑战", .95, .935)], False),
            ([*labels, ("返回", .76, .935)], False),
        ):
            with self.subTest(labels=changed):
                self.assertEqual(accepted, activity_screen(changed).advance_result is not None)

    def test_victory_bar_prefix_returns_and_timeout_records_diagnostic_summary(self):
        # BUG-20261231-02: decorative vertical bar beside VICTORY yields IVICTORY / IVICTORY-.
        victory_frames = [
            activity_screen((
                ("IVICTORY", .7615, .0644),
                ("MISSION COMPLETED", .7625, .1333),
                ("普通战斗5", .8063, .1782),
                ("0/5", .9203, .0514),
                ("返回", .7620, .9329),
                ("前往下一个战斗", .8562, .9329),
            ), fill=180),
            activity_screen((
                ("IVICTORY-", .7677, .0634),
                ("MISSION COMPLETED", .7630, .1333),
                ("普通战斗5", .8057, .1773),
                ("0/5", .9203, .0505),
                ("返回", .7620, .9329),
                ("前往下一个战斗", .8557, .9329),
            ), fill=180),
        ]
        spent = activity_battle(NORMAL, 5, 0)
        spent.quick_button = lambda: (True, (.58, .92))
        evidence = dict(mode=NORMAL, stage=1, before=5, capacity=5, amount=5, advance=True)

        with isolated_stage_history():
            task = self.task()
            tick, clicked, info = [0.0], [], {}
            task.info_set.side_effect = info.__setitem__
            task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
            frame_index = [0]

            def read_ok():
                if clicked:
                    return spent
                current = victory_frames[frame_index[0] % len(victory_frames)]
                frame_index[0] += 1
                return current

            task._read_activity = read_ok
            task.operate_click.side_effect = lambda *point, **_: clicked.append(point)
            run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE, evidence=evidence)
            with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                ok = task._wait_advance(evidence, CYCLE, step=ADVANCE_STEP)
            self.assertTrue(ok)
            self.assertEqual([(.7620, .9329)], clicked)
            self.assertEqual("done", run_history.read_stage(task, ADVANCE_STEP)["state"])
            self.assertNotIn("活动结算复核", info)

        unrecognized = activity_screen((
            ("AVICTORY", .7615, .0644),
            ("MISSION COMPLETED", .7625, .1333),
            ("普通战斗5", .8063, .1782),
            ("0/5", .9203, .0514),
            ("返回", .7620, .9329),
            ("前往下一个战斗", .8562, .9329),
        ), fill=180)
        with isolated_stage_history():
            task = self.task()
            tick, clicked, info = [0.0], [], {}
            task.info_set.side_effect = info.__setitem__
            task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
            task._read_activity = lambda: unrecognized
            task.operate_click.side_effect = lambda *point, **_: clicked.append(point)
            run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE, evidence=evidence)
            with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                returned = task._return_from_advance_result(
                    victory_frames[0], evidence, CYCLE, ADVANCE_STEP, NORMAL,
                    5, 5, 5, victory_frames[0].advance_result, None,
                )
            self.assertIsNone(returned)
            self.assertEqual([], clicked)
            self.assertEqual("pending", run_history.read_stage(task, ADVANCE_STEP)["state"])
            self.assertIn("活动结算复核", info)
            self.assertIn("avictory", info["活动结算复核"])
            self.assertIn("ap=(0, 5)", info["活动结算复核"])

    def test_defeat_requires_centered_title_and_bright_paired_return_controls(self):
        labels = [("DEFEAT", .4984, .4616), ("返回", .4542, .9194),
                  ("重新挑战", .5536, .9185), ("1/5", .9125, .0523)]
        for changed, fill, accepted in (
            (labels, 219, True),
            ([("战斗失败", .4984, .4616), *labels[1:]], 219, True),
            ([("DEFEAT!", .4984, .4616), *labels[1:]], 219, True),
            (labels[1:], 219, False),
            ([labels[0], *labels[2:]], 219, False),
            ([*labels[:2], labels[3]], 219, False),
            ([("DEFEAT", .77, .06), *labels[1:]], 219, False),
            ([*labels, labels[0]], 219, False),
            ([*labels, labels[1]], 219, False),
            ([*labels[:2], ("重新挑战", .50, .9185), labels[3]], 219, False),
            ([*labels[:2], ("重新挑战", .64, .9185), labels[3]], 219, False),
            ([*labels[:2], ("重新挑战", .5536, .95), labels[3]], 219, False),
            (labels, 159, False),
            ([*labels, ("自动战斗进行中", .14, .88)], 219, False),
            ([*labels, ("VICTORY", .77, .065), ("MISSION COMPLETED", .76, .135),
              ("挑战战斗15", .81, .18), ("返回", .82, .935),
              ("重新挑战", .914, .935)], 219, False),
        ):
            with self.subTest(labels=changed, fill=fill):
                view = activity_screen(changed, fill=fill)
                self.assertEqual((.4542, .9194) if accepted else None, view.advance_defeat)
                if accepted:
                    self.assertFalse(view.loading)

    def test_advancing_and_defeat_fallback_ignore_battle_copy_victory_retry_and_fade_flash(self):
        # BUG-20261217-04: skill cut-in splits bottom-left auto-battle copy into an isolated
        # "战败" box while "结束自动战斗" stays at bottom-right; victory also shows bottom-right
        # "重新挑战".
        cutin_both = activity_screen((
            ("自动战斗进行中：", .0849, .8704),
            ("自动进行下一场战", .0875, .8981),
            ("战败", .1812, .8963),
            ("结束自动战斗", .9187, .9245),
        ), fill=180)
        cutin_right_only = activity_screen((
            ("战败", .1812, .8963),
            ("结束自动战斗", .9187, .9245),
        ), fill=180)
        cutin_bottom_only = activity_screen((("战败", .1812, .8963),), fill=180)
        auto_short = activity_screen((("自动战斗中", .12, .89),), fill=180)
        self.assertTrue(cutin_both.advancing)
        self.assertTrue(cutin_right_only.advancing)
        self.assertTrue(auto_short.advancing)
        self.assertFalse(cutin_bottom_only.advancing)
        self.assertIsNone(activity_screen((
            ("DEFEAT", .4984, .4616),
            ("返回", .4542, .9194),
            ("重新挑战", .5536, .9185),
            ("结束自动战斗", .9187, .9245),
        ), fill=219).advance_defeat)

        victory = activity_screen((
            ("VICTORY", .7672, .0644),
            ("MISSION COMPLETED", .7620, .1333),
            ("普通战斗15", .8177, .1801),
            ("0/5", .9193, .0514),
            ("返回", .8198, .9319),
            ("重新挑战", .9141, .9319),
        ), fill=180)
        victory_partial = activity_screen((
            ("VICTORY", .7672, .0644),
            ("返回", .8198, .9319),
            ("重新挑战", .9141, .9319),
        ), fill=180)
        defeat_fade = activity_screen((("DEFEAT!", .4990, .4625),), fill=100)
        defeat_ready = activity_screen((
            ("DEFEAT", .4990, .4625),
            ("返回", .4536, .9185),
            ("重新挑战", .5526, .9185),
            ("3/5", .9187, .0523),
        ), fill=219)
        defeat_retry_only = activity_screen((("重新挑战", .5526, .9185),), fill=180)

        for scenario, intro, end_screen, tail_ap, expected_state in (
            (
                "cutin_split_defeat",
                [cutin_both, cutin_right_only, cutin_bottom_only],
                victory,
                0,
                "done",
            ),
            (
                "victory_partial_retry",
                [victory_partial, victory_partial, victory_partial],
                victory,
                0,
                "done",
            ),
            ("defeat_fade_then_ready", [defeat_fade], defeat_ready, 3, "deferred"),
            ("persistent_defeat_title", [defeat_fade, defeat_fade], defeat_fade, 3, "pending"),
            (
                "persistent_center_retry",
                [defeat_retry_only, defeat_retry_only],
                defeat_retry_only,
                3,
                "pending",
            ),
        ):
            with self.subTest(scenario=scenario), isolated_stage_history():
                task = self.task()
                tick, clicked = [0.0], []
                task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
                task._ap = Mock(return_value=(tail_ap, 5))
                spent = activity_battle(NORMAL, 15, tail_ap)
                spent.quick_button = lambda: (True, (.58, .92))
                frames = iter(intro)

                def read():
                    if clicked:
                        return spent
                    return next(frames, end_screen)

                task._read_activity = read
                task.operate_click.side_effect = lambda *point, **_: clicked.append(point)
                evidence = dict(mode=NORMAL, stage=11, before=5, capacity=5, amount=5, advance=True)
                run_history.save_stage(
                    task, ADVANCE_STEP, "pending", scope=CYCLE, evidence=evidence
                )
                with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                    ok = task._wait_advance(evidence, CYCLE, step=ADVANCE_STEP)
                record = run_history.read_stage(task, ADVANCE_STEP)
                self.assertEqual(expected_state == "done", ok)
                self.assertEqual(expected_state, record["state"])
                if scenario == "defeat_fade_then_ready":
                    self.assertTrue(record["evidence"]["defeated"])
                    self.assertEqual([(.4536, .9185)], clicked)
                elif expected_state == "pending":
                    self.assertEqual([], clicked)
                    self.assertEqual(1.0, tick[0])
                else:
                    self.assertEqual([(.8198, .9319)], clicked)

    def test_defeat_reconciles_pending_and_preserves_remaining_ap_across_restart(self):
        for scenario in ("partial", "first", "tail", "zero", "restart", "unreadable",
                         "out_of_range", "unresponsive", "unknown_list"):
            with self.subTest(scenario=scenario):
                task = self.task()
                tick, clicks, info = [0.0], [], {}
                task.info_set.side_effect = info.__setitem__
                task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
                before = 1 if scenario == "zero" else 5
                amount = 2 if scenario in ("tail", "restart") else before
                after = (0 if scenario == "zero" else 5 if scenario == "first"
                         else 3 if scenario in ("tail", "restart") else 1)
                defeat = activity_screen((("DEFEAT", .4984, .4616),
                                          ("返回", .4542, .9194),
                                          ("重新挑战", .5536, .9185),
                                          (f"{after}/5", .9125, .0523)), fill=219)
                spent = activity_battle(CHALLENGE, 15, after)
                spent.quick_button = lambda: (False, (.58, .92))
                unknown = activity_screen((), fill=180)
                task._read_activity = Mock(side_effect=lambda: (
                    defeat if not clicks or scenario == "unresponsive"
                    else unknown if scenario == "unknown_list" else spent))
                task._ap = Mock(return_value=None if scenario == "unreadable" else
                                (6, 5) if scenario == "out_of_range" else (after, 5))
                task._advance = Mock()
                task._fight = Mock()
                evidence = dict(mode=CHALLENGE, stage=14 if amount == 2 else 11,
                                before=before, capacity=5, amount=amount, advance=True)
                run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE,
                                       evidence=evidence)

                def click(*point, **_):
                    self.assertGreaterEqual(tick[0], 1.5)
                    self.assertEqual((.4542, .9194), point)
                    pending = run_history.read_stage(task, ADVANCE_STEP)
                    self.assertEqual("pending", pending["state"])
                    self.assertTrue(pending["evidence"]["defeated"])
                    clicks.append(tick[0])
                    if scenario == "restart":
                        raise RuntimeError("process interrupted after return")

                task.operate_click.side_effect = click
                with (patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]),
                      patch.object(BaseBD2Task, "recover_daily_home", return_value=True) as home):
                    task.recover_daily_home = lambda: ActivityDailyTask.recover_daily_home(task)
                    if scenario == "restart":
                        with self.assertRaisesRegex(RuntimeError, "process interrupted"):
                            task.run()
                    result = task.run()
                    rejected = scenario in ("unreadable", "out_of_range", "unresponsive",
                                            "unknown_list")
                    self.assertEqual(scenario == "zero", result)
                    record = run_history.read_stage(task, ADVANCE_STEP)
                    self.assertEqual("pending" if rejected else "done" if result else "deferred",
                                     record["state"])
                    if rejected:
                        self.assertNotIn("活动跳过原因", {k: v for k, v in info.items() if v})
                        home.assert_not_called()
                        self.assertLessEqual(tick[0], 21)
                    else:
                        self.assertTrue(record["evidence"]["defeated"])
                        self.assertEqual(after, record["evidence"]["after"])
                        self.assertGreaterEqual(tick[0] - clicks[-1], 3)
                        home.assert_called_once()
                        if after:
                            self.assertTrue(record["evidence"]["partial"])
                            self.assertIn("战败", info["活动跳过原因"])
                            task.config["_仅执行未完成步骤"] = True
                            task._read_activity.reset_mock()
                            self.assertFalse(task._run_activity())
                            task._read_activity.assert_not_called()
                    self.assertIsNone(task._advance_remainder)
                    task._advance.assert_not_called()
                    task._fight.assert_not_called()
                    self.assertEqual(0 if scenario in ("unreadable", "out_of_range")
                                     else 3 if scenario == "unresponsive" else 1, len(clicks))

    def test_pending_advance_reopens_known_activity_pages_for_balance_review_only(self):
        for scenario in ("home", "menu", "other_mode", "dialog", "unknown", "navigation_failed"):
            with self.subTest(scenario=scenario):
                task = self.task()
                tick = [0.0]
                task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
                source = (event_menu() if scenario == "menu" else
                          activity_battle(NORMAL, 1, 1) if scenario == "other_mode" else
                          activity_dialog(CHALLENGE, 15, 1, 1, True, 1)
                          if scenario == "dialog" else activity_screen((), fill=180))
                spent = activity_battle(CHALLENGE, 15, 1)
                spent.quick_button = lambda: (False, (.58, .92))
                task._read_activity = Mock(return_value=source)
                task._frame_confirms_home = Mock(
                    return_value=scenario in ("home", "navigation_failed"))
                task._open_menu = Mock(return_value=None if scenario == "navigation_failed"
                                       else event_menu())

                def open_mode(_, mode):
                    self.assertEqual(CHALLENGE, mode)
                    task._read_activity.return_value = spent
                    return spent

                task._open_mode = Mock(side_effect=open_mode)
                task._advance = Mock()
                task._fight = Mock()
                evidence = dict(mode=CHALLENGE, stage=11, before=5, capacity=5, amount=5,
                                advance=True)
                run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE,
                                       evidence=evidence)
                with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                    self.assertFalse(task._run_activity())
                rejected = scenario in ("unknown", "navigation_failed")
                record = run_history.read_stage(task, ADVANCE_STEP)
                self.assertEqual("pending" if rejected else "deferred", record["state"])
                if scenario == "unknown":
                    task._open_menu.assert_not_called()
                elif not rejected:
                    self.assertEqual(1, record["evidence"]["after"])
                    task._open_mode.assert_called_once()
                task.operate_click.assert_not_called()
                task._advance.assert_not_called()
                task._fight.assert_not_called()

    def test_free_activity_ap_counter_handles_adjacent_bonus_without_adding_it(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        for text, x, expected in (
            ("0/5", .886, (0, 5)),
            ("0/5 +24", .903, (0, 5)),
            ("3/5+24", .903, (3, 5)),
            ("5+24", .912, None),
            ("6/5+24", .903, None),
            ("12:55", .885, None),
            ("0/5", .832, None),
        ):
            with self.subTest(text=text, x=x):
                box = SimpleNamespace(
                    name=text, x=x*1920-12, y=.046*1080-8, width=24, height=16,
                )
                self.assertEqual(expected, ActivityScreen(frame, [box]).ap)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        run_history.set_default_store(run_history.RunHistoryStore(Path(directory.name) / "runs"))
        self.addCleanup(run_history.set_default_store, None)
        clock = patch("src.tasks.ActivityDailyTask.run_history.day_start_ts", return_value=1.0)
        clock.start()
        self.addCleanup(clock.stop)

    def task(self):
        task = object.__new__(ActivityDailyTask)
        task.config = {}
        task.info_set = Mock()
        task.log_warning = Mock()
        task.log_completion = Mock()
        task.operate_click = Mock()
        task.recover_daily_home = Mock(return_value=True)
        task._submission_window = Mock(return_value=None)
        return task

    def home_task(self, views, home=None):
        task = object.__new__(BaseBD2Task)
        task.config = {}
        task.info_set = Mock()
        task.log_info = Mock()
        task.log_warning = Mock()
        task.sleep = Mock()
        task.back = Mock()
        task.operate_click = Mock()
        view_by_frame = {id(view.frame): view for view in views}
        task.capture_frame = Mock(side_effect=[view.frame for view in views])
        task._read_home_confirmation_signals = lambda frame, _: (
            home is not None and frame is home.frame,
            0,
            255.0,
            "",
        )
        task._home_scan = lambda frame, signals=None: (signals[0], False)
        task._activity_return_control = Mock(
            side_effect=lambda frame: view_by_frame[id(frame)].home_return_control
        )
        return task

    def setup_menu(self, task, eligible=None, normal_stage=6, cleared=5, challenge_cleared=0):
        menu = event_menu()
        pages = {}
        for mode in MODES:
            for stage in range(1, 16):
                target = (mode, stage)
                done = cleared if mode == NORMAL else challenge_cleared
                pages[target] = SimpleNamespace(
                    stage_page=target,
                    quick_button=Mock(return_value=(target == eligible or stage <= done,
                                                    (0.58, 0.92)) if stage % 5 == 0 else None),
                    cleared_non_milestone=stage % 5 != 0 and stage <= done,
                    advance_entry=(.9, .9) if stage == done + 1 else None,
                )
        task._read_activity = Mock(return_value=menu)
        task._open_menu = Mock(return_value=menu)
        task._open_mode = Mock(side_effect=lambda _, mode: pages[
            mode, min(15, challenge_cleared + 1) if mode == CHALLENGE else normal_stage])
        task._back_to_menu = Mock(return_value=menu)
        task._ap = Mock(return_value=(5, 5))
        task._select_stage = Mock(side_effect=lambda _, mode, stage: pages[mode, stage])

        def quick_stage(target):
            page = pages[target]
            return page, page.quick_button()

        task._quick_stage = Mock(side_effect=quick_stage)
        task._fight = Mock(return_value=True)
        task._advance = Mock(return_value=True)
        return pages

    def test_select_stage_retries_after_input_target_changed(self):
        task = self.task()
        task.sleep = Mock()
        before = challenge_list(10, ((15, 0.88), (10, 0.42)))
        after = challenge_list(15, ((15, 0.88), (10, 0.42)))
        task._read_activity = Mock(return_value=before)
        task._wait_activity = Mock(return_value=after)
        task.operate_click.side_effect = [InputTargetChanged("focus changed"), None]
        selected = task._select_stage(before, CHALLENGE, 15)
        self.assertIs(after, selected)
        self.assertEqual(2, task.operate_click.call_count)
        task._read_activity.assert_called_once()
        task.sleep.assert_called_once_with(0.2)

    def test_stage_five_verification_crop_isolates_the_digit_at_client_scale(self):
        task = self.task()
        digit_ocr = Mock(return_value=[[("5", 0.97)] * 10])
        task._executor = SimpleNamespace(ocr_lib=lambda: SimpleNamespace(ocr=digit_ocr))
        for width, height, x, y, w, h in (
            (1920, 1080, 263, 522, 19, 41),
            (1280, 720, 175, 348, 13, 28),
        ):
            with self.subTest(size=(width, height)):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[y : y + h, x : x + w] = 255
                view = ActivityScreen(frame, [])
                point = task._read_stage_digit(view, {10: (0.14, 1037 / 1080)}, 5)
                self.assertIsNotNone(point)
                verify = digit_ocr.call_args.args[0][1]
                self.assertEqual((h, w), verify.shape[:2])
                self.assertTrue((verify == 255).all())
        task = self.task()
        view = challenge_list(10, ((10, 0.961),))
        digit_ocr = Mock(return_value=[[("5", 0.97), ("15", 0.99)] * 5])
        task._executor = SimpleNamespace(ocr_lib=lambda: SimpleNamespace(ocr=digit_ocr))
        self.assertIsNone(task._read_stage_digit(view, view.stage_rows(), 5))
        self.assertIsNone(task._read_stage_digit(view, view.stage_rows(), 15))
        digit_ocr.assert_called_once()

    def test_quick_battle_stage_choice_follows_auto_advance_setting(self):
        for eligible, advance, cleared, action in (
            (QUICK_ONLY, True, 5, "quick"), (QUICK_ONLY, False, 5, "quick"),
            ((NORMAL, 10), False, 0, "ladder"), (None, False, 0, "skip"),
            (None, True, 5, "advance"), (None, True, 4, "advance"), (None, True, 15, "advance"),
        ):
            with self.subTest(eligible=eligible, advance=advance, cleared=cleared):
                task = self.task()
                task.config["未通关时自动推关"] = advance
                pages = self.setup_menu(task, eligible=eligible, cleared=cleared,
                                        normal_stage=min(15, cleared + 1))
                self.assertEqual(action != "skip", task.run())
                if action in ("quick", "ladder"):
                    task._fight.assert_called_once_with(
                        pages[eligible], (0.58, 0.92), (5, 5), CYCLE
                    )
                else:
                    task._fight.assert_not_called()
                if action == "advance":
                    target = (CHALLENGE, 1) if cleared == 15 else (NORMAL, cleared + 1)
                    task._advance.assert_called_once_with(pages[target], (5, 5), CYCLE)
                else:
                    task._advance.assert_not_called()
                if action == "quick":
                    self.assertEqual([CHALLENGE],
                                     [c.args[1] for c in task._open_mode.call_args_list])
                elif action in ("ladder", "skip"):
                    self.assertEqual([CHALLENGE, NORMAL],
                                     [c.args[1] for c in task._open_mode.call_args_list])
                task.operate_click.assert_not_called()

    def test_quick_battle_ladder_order_without_auto_advance(self):
        task = self.task()
        task.config["未通关时自动推关"] = False
        self.setup_menu(task, eligible=None, cleared=0)
        self.assertFalse(task.run())
        self.assertEqual(
            [(mode, stage) for mode in MODES for stage in STAGES],
            [c.args[0] for c in task._quick_stage.call_args_list],
        )

    def test_unconfirmed_stage_defers_even_when_a_lower_stage_offers_quick_battle(self):
        for mode, stage in ((CHALLENGE, 15), (NORMAL, 10)):
            with self.subTest(mode=mode, stage=stage):
                task = self.task()
                task.config["未通关时自动推关"] = False
                lower = (mode, stage - 5)
                pages = self.setup_menu(task, eligible=lower, cleared=0)
                task._read_activity.return_value = pages[lower]
                task._select_stage.side_effect = lambda _, m, s: (
                    None if (m, s) == (mode, stage) else pages[m, s]
                )
                self.assertFalse(task.run())
                task._fight.assert_not_called()
                task._advance.assert_not_called()
                self.assertEqual((mode, stage), task._select_stage.call_args.args[1:])
                record = run_history.read_stage(task, QUICK_BATTLE_STEP)
                self.assertEqual("deferred", record["state"])
                self.assertIn(f"{mode}{stage}关", record["evidence"]["reason"])

    def test_quick_battle_ladder_is_not_used_when_auto_advance_is_on(self):
        task = self.task()
        task.config["未通关时自动推关"] = True
        self.setup_menu(task, eligible=(NORMAL, 10), cleared=5)
        self.assertTrue(task.run())
        targets = [c.args[0] for c in task._quick_stage.call_args_list]
        self.assertNotIn((CHALLENGE, 10), targets)
        self.assertNotIn((NORMAL, 10), targets)
        task._advance.assert_called_once()

    def test_both_modes_verify_previous_stage_and_reject_false_row_anchor(self):
        for mode in MODES:
            for cleared in (0, 4, 5, 10, 14):
                with self.subTest(mode=mode, cleared=cleared):
                    task = self.task()
                    pages = self.setup_menu(task, cleared=cleared, challenge_cleared=cleared)
                    current = pages[mode, cleared + 1]
                    self.assertEqual(("frontier", current), task._frontier(current))
                    if cleared == 4:
                        pages[mode, 4].cleared_non_milestone = False
                        self.assertEqual(("unknown", None), task._frontier(current))
        rows = ((4,.19), (5,.28), (1,.46), (10,.74), (12,.92))
        view = challenge_list(7, rows)
        task = self.task()
        self.assertNotIn(1, task._stage_rows(view, 1))

    def test_one_or_two_star_milestone_advances_past_5_10_and_reports_challenge_15_clearly(self):
        locked_c15 = activity_screen((
            ("挑战战斗？", .17, .045), ("活动服装", .66, .05), ("挑战战斗15", .51, .13),
            ("5/5", .92, .05), ("快速战斗", .58, .92), ("战斗", .78, .92),
        ), fill=95)
        self.assertFalse(locked_c15.cleared_stage)
        frontier_c1 = activity_screen((
            ("挑战战斗？", .17, .045), ("活动服装", .66, .05), ("挑战战斗1", .51, .13),
            ("5/5", .92, .05), ("在战斗中获胜", .47, .31),
            ("战斗1", .67, .92), ("OFF", .89, .91), ("自动战斗", .89, .95),
        ), fill=210)
        self.assertFalse(frontier_c1.cleared_stage)
        self.assertIsNotNone(frontier_c1.advance_entry)
        two_star_n5 = activity_screen((
            ("普通战斗？", .17, .045), ("活动服装", .66, .05), ("普通战斗5", .51, .13),
            ("5/5", .92, .05), ("快速战斗", .58, .92), ("战斗1", .78, .92),
        ), fill=210)
        two_star_n5.frame[960:1010, 1080:1150] = 95
        self.assertEqual((False, (.58, .92)), two_star_n5.quick_button())
        self.assertTrue(two_star_n5.cleared_stage)
        self.assertFalse(two_star_n5.cleared_non_milestone)

        for mode, cleared in ((NORMAL, 5), (CHALLENGE, 10)):
            with self.subTest(mode=mode, cleared=cleared):
                task = self.task()
                pages = self.setup_menu(task, cleared=cleared, challenge_cleared=cleared)
                pages[mode, cleared].quick_button = Mock(return_value=(False, (.58, .92)))
                pages[mode, cleared].cleared_stage = True
                self.assertEqual(("frontier", pages[mode, cleared + 1]),
                                 task._frontier(pages[mode, cleared + 1]))
                self.assertEqual(("frontier", pages[mode, cleared + 1]),
                                 task._frontier(pages[mode, cleared]))

        for auto_advance, ladder_blocked in ((True, False), (False, True), (False, False)):
            with self.subTest(auto_advance=auto_advance, ladder_blocked=ladder_blocked):
                task = self.task()
                task.config["未通关时自动推关"] = auto_advance
                pages = self.setup_menu(task, eligible=None, cleared=15, challenge_cleared=15)
                if ladder_blocked:
                    for mode in MODES:
                        for stage in STAGES:
                            pages[mode, stage].quick_button = Mock(
                                return_value=(False, (.58, .92))
                            )
                pages[QUICK_ONLY].quick_button = Mock(return_value=(False, (.58, .92)))
                pages[QUICK_ONLY].cleared_stage = True
                if not auto_advance and not ladder_blocked:
                    self.assertTrue(task.run())
                    task._fight.assert_called_once_with(
                        pages[CHALLENGE, 10], (.58, .92), (5, 5), CYCLE,
                    )
                    task._advance.assert_not_called()
                    continue
                self.assertFalse(task.run())
                task._fight.assert_not_called()
                task._advance.assert_not_called()
                step = ADVANCE_STEP if auto_advance else QUICK_BATTLE_STEP
                record = run_history.read_stage(task, step)
                self.assertEqual("deferred", record["state"])
                self.assertIn("未满三星", record["evidence"]["reason"])

    def test_tail_advance_chains_across_modes_and_into_challenge_15_quick_battle(self):
        def make_dialog(mode, stage, cost, ap_left):
            dialog = Mock(repeat_target=(mode, stage), height=1080)
            dialog.repeat_free_switch.return_value = (True, (.65, .34))
            dialog.repeat_submission.return_value = (cost, (.55, .76))
            dialog.find.return_value = (None, (.60, .43))
            dialog.ap = (ap_left, 5)
            return dialog

        def make_victory(mode, stage, ap_left):
            return activity_screen((
                ("VICTORY", .77, .065), ("MISSION COMPLETED", .76, .135),
                (f"{mode}{stage}", .81, .18), (f"{ap_left}/5", .92, .055),
                ("返回", .8203, .935), ("重新挑战", .914, .935),
            ), fill=180)

        for max_cost in (5, 2):
            with (
                self.subTest(scenario="normal_tail_to_challenge", max_cost=max_cost),
                isolated_stage_history(),
            ):
                task = self.task()
                tick = [0.0]
                task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
                pages = self.setup_menu(task, eligible=None, cleared=13,
                                        normal_stage=14, challenge_cleared=0)
                ap_state = [(5, 5)]
                task._ap = Mock(side_effect=lambda *_: ap_state[0])
                normal_done = activity_battle(NORMAL, 15, 3)
                normal_done.quick_button = lambda: (True, (.58, .92))
                challenge_done = activity_battle(CHALLENGE, 3, 0)
                dialogs = iter([
                    make_dialog(NORMAL, 14, 1, 5),
                    make_dialog(NORMAL, 14, max_cost, 5),
                    make_dialog(CHALLENGE, 1, 1, 3),
                    make_dialog(CHALLENGE, 1, 3, 3),
                ])

                def wait_dialog(predicate):
                    screen = next(dialogs)
                    return screen if predicate(screen) else None

                task._wait_activity = wait_dialog
                phase = ["menu"]

                def on_click(*_, name="", **__):
                    if name == "开始活动自动战斗":
                        if phase[0] == "menu":
                            ap_state[0] = (3, 5)
                            phase[0] = "normal_victory"
                        else:
                            ap_state[0] = (0, 5)
                            phase[0] = "challenge_victory"
                    elif name == "返回活动普通战斗列表":
                        phase[0] = "normal_list"
                    elif name == "返回活动挑战战斗列表":
                        phase[0] = "challenge_list"

                task.operate_click.side_effect = on_click
                normal_victory = make_victory(NORMAL, 15, 3)
                challenge_victory = make_victory(CHALLENGE, 3, 0)
                task._read_activity = Mock(side_effect=lambda: {
                    "menu": event_menu(),
                    "normal_victory": normal_victory,
                    "normal_list": normal_done,
                    "challenge_victory": challenge_victory,
                    "challenge_list": challenge_done,
                }[phase[0]])
                task._advance = ActivityDailyTask._advance.__get__(task, ActivityDailyTask)
                with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                    self.assertTrue(task.run())
                record = run_history.read_stage(task, ADVANCE_STEP)
                self.assertEqual(("done", CHALLENGE, 1, 3, 0), (
                    record["state"], record["evidence"]["mode"], record["evidence"]["stage"],
                    record["evidence"]["before"], record["evidence"]["after"],
                ))
                self.assertEqual(1, len(record["evidence"]["history"]))
                self.assertEqual((NORMAL, 14, 5, 2, 3), (
                    record["evidence"]["history"][0]["mode"],
                    record["evidence"]["history"][0]["stage"],
                    record["evidence"]["history"][0]["before"],
                    record["evidence"]["history"][0]["amount"],
                    record["evidence"]["history"][0]["after"],
                ))
                task._fight.assert_not_called()

        with self.subTest(scenario="challenge_tail_to_quick_battle"), isolated_stage_history():
            task = self.task()
            tick = [0.0]
            task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
            pages = self.setup_menu(task, eligible=None, cleared=15,
                                    normal_stage=15, challenge_cleared=13)
            ap_state = [(5, 5)]
            task._ap = Mock(side_effect=lambda *_: ap_state[0])
            dialogs = iter([
                make_dialog(CHALLENGE, 14, 1, 5),
                make_dialog(CHALLENGE, 14, 5, 5),
            ])
            task._wait_activity = lambda predicate: (
                screen if predicate(screen := next(dialogs)) else None
            )
            phase = ["menu"]

            def on_click(*_, name="", **__):
                if name == "开始活动自动战斗":
                    ap_state[0] = (3, 5)
                    phase[0] = "victory"
                elif name == "返回活动挑战战斗列表":
                    pages[QUICK_ONLY].quick_button = Mock(return_value=(True, (.58, .92)))
                    pages[QUICK_ONLY].cleared_stage = True
                    phase[0] = "list"

            task.operate_click.side_effect = on_click
            victory = make_victory(CHALLENGE, 15, 3)
            challenge_returned = activity_battle(CHALLENGE, 14, 3)
            challenge_returned.cleared_stage = True
            task._read_activity = Mock(side_effect=lambda: {
                "menu": event_menu(),
                "victory": victory,
                "list": challenge_returned,
            }[phase[0]])
            task._advance = ActivityDailyTask._advance.__get__(task, ActivityDailyTask)
            with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                self.assertTrue(task.run())
            task._fight.assert_called_once_with(pages[QUICK_ONLY], (.58, .92), (3, 5), CYCLE)
            adv_record = run_history.read_stage(task, ADVANCE_STEP)
            self.assertEqual(("done", 5, 2, 3), (
                adv_record["state"], adv_record["evidence"]["before"],
                adv_record["evidence"]["amount"], adv_record["evidence"]["after"],
            ))

        with self.subTest(scenario="swallowed_max_click_is_rejected"), isolated_stage_history():
            task = self.task()
            task._ap = Mock(return_value=(5, 5))
            page = SimpleNamespace(stage_page=(NORMAL, 13), advance_entry=(.9, .9))
            dialogs = iter([make_dialog(NORMAL, 13, 1, 5), make_dialog(NORMAL, 13, 1, 5)])
            task._wait_activity = lambda predicate: (
                screen if predicate(screen := next(dialogs)) else None
            )
            self.assertFalse(task._advance(page, (5, 5), CYCLE))
            self.assertEqual({}, run_history.read_stage(task, ADVANCE_STEP))

        with (
            self.subTest(scenario="pending_tail_recovery_defers_without_new_battle"),
            isolated_stage_history(),
        ):
            task = self.task()
            tick = [0.0]
            task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
            page = activity_battle(NORMAL, 15, 3)
            page.quick_button = lambda: (True, (.58, .92))
            task._read_activity = Mock(return_value=page)
            task._ap = Mock(return_value=(3, 5))
            evidence = dict(mode=NORMAL, stage=14, before=5, capacity=5, amount=2, advance=True)
            run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE, evidence=evidence)
            with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
                self.assertFalse(task._run_activity())
            record = run_history.read_stage(task, ADVANCE_STEP)
            self.assertEqual(("deferred", 3), (record["state"], record["evidence"]["after"]))
            task.operate_click.assert_not_called()

    def test_zero_ap_skips_navigation_and_keeps_history_empty(self):
        task = self.task()
        task._read_activity = Mock(return_value=activity_battle(NORMAL, 6, 0))
        self.assertTrue(task._run_activity())
        task.operate_click.assert_not_called()
        self.assertEqual({}, run_history.read_stage(task, QUICK_BATTLE_STEP))

    def test_advance_submit_revalidates_unsent_clicks_and_retires_only_safe_failures(self):
        page = SimpleNamespace(stage_page=(NORMAL, 6), advance_entry=(.9, .9))
        for case in ("retry", "exhausted", "free_changed", "ap_changed", "record_changed",
                     "unknown", "dispatched"):
            with self.subTest(case=case), isolated_stage_history():
                dialogs = [Mock(repeat_target=(NORMAL, 6)) for _ in range(3)]
                for cost, point, dialog in zip(
                    (1, 5, 5), ((.55, .76), (.55, .76), (.57, .77)), dialogs,
                ):
                    dialog.repeat_free_switch.return_value = (True, (.65, .34))
                    dialog.repeat_submission.return_value = (cost, point)
                    dialog.find.return_value = (None, (.60, .43))
                    dialog.height = 1080
                if case == "free_changed":
                    dialogs[-1].repeat_free_switch.return_value = (False, (.65, .34))
                task = self.task()
                task.sleep = Mock()
                task._stop = Mock(return_value=False)
                task._wait_advance = Mock(return_value=True)
                task._ap = Mock(return_value=(5, 5))
                reads = []
                def wait(predicate):
                    screen = dialogs[min(len(reads), 2)]
                    reads.append(True)
                    if len(reads) > 2 and case == "unknown":
                        return None
                    return screen if predicate(screen) else None
                task._wait_activity = wait
                submits = []
                def click(*_, name, **kwargs):
                    if name == "开始活动自动战斗":
                        submits.append(_)
                        self.assertTrue(kwargs["retry_guard"]())
                        if case == "retry" and len(submits) > 1:
                            return True
                        if case == "ap_changed":
                            task._ap.return_value = (4, 5)
                        if case == "record_changed":
                            run_history.save_stage(task, ADVANCE_STEP, "pending", scope=CYCLE,
                                                   evidence={"phase": "external"})
                        error = InputTargetChanged("interrupted")
                        error.input_not_dispatched = case != "dispatched"
                        raise error
                task.operate_click.side_effect = click
                if case in ("dispatched", "record_changed"):
                    exception = InputTargetChanged if case == "dispatched" else RuntimeError
                    with self.assertRaises(exception):
                        task._advance(page, (5, 5), CYCLE)
                else:
                    self.assertEqual(case == "retry", task._advance(page, (5, 5), CYCLE))
                if case == "retry":
                    self.assertEqual([(.55, .76), (.57, .77)], submits)
                self.assertEqual(6 if case == "exhausted" else 2 if case == "retry" else 1,
                                 len(submits))
                pending = case in ("retry", "dispatched", "record_changed")
                self.assertEqual("pending" if pending else None,
                                 run_history.read_stage(task, ADVANCE_STEP).get("state"))
                self.assertEqual(int(case == "retry"), task._wait_advance.call_count)

    def test_shared_home_return_uses_the_dialog_cancel_and_not_the_battle_button(self):
        dialog = activity_dialog(NORMAL, 15, 5, 5, True, 5)
        battle = challenge_list(15, ((15, 0.958),))
        battle.frame[38:52, 157:164] = 220
        menu = event_menu()
        home = activity_screen(())
        task = self.home_task((dialog, dialog, battle, battle, menu, menu, home), home)
        self.assertTrue(task.auto_return_main_home())
        self.assertEqual(
            [dialog.dialog_cancel, BATTLE_BACK_POINT, MENU_BACK_POINT],
            [call.args for call in task.operate_click.call_args_list],
        )
        run_history.default_store().save_stage(
            ACTIVITY_DAILY_OWNER, QUICK_BATTLE_STEP, "pending", CYCLE
        )
        menu = event_menu()
        task = self.home_task((menu,))
        self.assertFalse(task.auto_return_main_home(notify_failure=False))
        task.operate_click.assert_not_called()
        task.back.assert_not_called()

    def test_confirmed_quick_battle_never_reopens_after_failed_home_return(self):
        task = self.task()
        evidence = {"mode": CHALLENGE, "stage": 15, "before": 5, "amount": 5, "after": 0}
        run_history.save_stage(task, QUICK_BATTLE_STEP, "done", scope=CYCLE, evidence=evidence)
        task._fight = Mock()
        task._read_activity = Mock()
        task.recover_daily_home.side_effect = [False, True]
        with patch("src.tasks.ActivityDailyTask.capture_failure_frame") as capture:
            self.assertFalse(task.run())
            task.log_warning.assert_any_call("速战已完成，返回主页未确认")
            self.assertEqual(0, capture.call_args.kwargs["recognition"]["after"])
            self.assertTrue(capture.call_args.kwargs["terminal"])
            self.assertTrue(task.run())
            capture.assert_called_once()
        self.assertEqual("done", run_history.read_stage(task, QUICK_BATTLE_STEP)["state"])
        task._read_activity.assert_not_called()
        task._fight.assert_not_called()
        task.operate_click.assert_not_called()

    def test_unsent_quick_battle_retires_pending_spend(self):
        with isolated_stage_history():
            task = self.task()
            dialog = activity_dialog(CHALLENGE, 15, 5, 5, True, 5)
            task._wait_activity = Mock(side_effect=lambda pred: dialog if pred(dialog) else None)
            task._confirm_spend = Mock()
            task.sleep = Mock()

            def click(*args, name, **kwargs):
                if name == "快速战斗 5 次":
                    raise InputTargetChanged("focus changed")

            task.operate_click.side_effect = click
            self.assertFalse(task._fight(
                activity_battle(CHALLENGE, 15, 5), (.58, .92), (5, 5), CYCLE))
            submits = [item for item in task.operate_click.call_args_list
                       if item.kwargs["name"] == "快速战斗 5 次"]
            self.assertEqual(6, len(submits))
            self.assertEqual({}, run_history.read_stage(task, QUICK_BATTLE_STEP))
            task._confirm_spend.assert_not_called()

    def test_max_and_free_ap_are_verified_before_a_single_submission(self):
        for mode, runs, cost, free, ap, accepted in (
            (CHALLENGE, 5, 5, True, 5, True), (CHALLENGE, 5, 5, True, 5, True),
            (CHALLENGE, 5, 1, True, 5, False), (CHALLENGE, 1, 1, True, 5, False),
            (CHALLENGE, 5, 5, False, 5, False), (CHALLENGE, 5, 5, None, 5, False),
            (CHALLENGE, 5, 5, True, 4, False),
        ):
            with self.subTest(mode=mode, runs=runs, cost=cost, free=free, ap=ap):
                with isolated_stage_history() as store:
                    task = self.task()
                    stage = 15
                    dialog = activity_dialog(mode, stage, runs, cost, free, ap)
                    self.assertEqual((mode, stage), dialog.dialog)
                    parsed = dialog.submission()
                    if cost == runs:
                        self.assertEqual(runs, parsed[0])
                    else:
                        self.assertIsNone(parsed)
                    task._wait_activity = Mock(
                        side_effect=lambda pred: dialog if pred(dialog) else None)
                    task._confirm_spend = Mock(return_value=False)
                    evidence = dict(mode=mode, stage=stage, before=5, capacity=5, amount=5)
                    submit_name = "快速战斗 5 次"
                    def click(*point, name, **kwargs):
                        if name == submit_name:
                            pending = run_history.RunHistoryStore(store.path).stage(
                                ACTIVITY_DAILY_OWNER, QUICK_BATTLE_STEP)
                            self.assertEqual(("pending", CYCLE),
                                             (pending["state"], pending["scope"]))
                            for key, value in evidence.items():
                                self.assertEqual(value, pending["evidence"][key])
                            self.assertTrue(kwargs["require_fresh_target"])
                            np.testing.assert_allclose(point, (.541, .751))
                    task.operate_click.side_effect = click
                    battle = activity_battle(mode, stage, 5)
                    self.assertFalse(task._fight(battle, (.58, .92), (5, 5), CYCLE))
                    actions = [c.kwargs["name"] for c in task.operate_click.call_args_list]
                    expected = ["打开活动快速战斗"]
                    if free is False:
                        expected.append("仅使用免费活动AP")
                    if free is True:
                        expected.append("活动快速战斗 MAX")
                    self.assertEqual(expected + ([submit_name] if accepted else []), actions)
                    self.assertEqual(int(accepted), task._confirm_spend.call_count)
                    if not accepted:
                        self.assertEqual({}, run_history.read_stage(task, QUICK_BATTLE_STEP))
                        continue
                    task = self.task()
                    reward = activity_battle(mode, stage, 0, reward=True)
                    spent = activity_battle(mode, stage, 0)
                    views = ([reward, reward, reward, spent, spent] if mode == CHALLENGE
                             else [battle, spent, battle, spent, spent])
                    task._read_activity = Mock(side_effect=views)
                    task.sleep = Mock()
                    self.assertTrue(task.run())
                    self.assertEqual(5, task._read_activity.call_count)
                    if mode == CHALLENGE:
                        task.operate_click.assert_called_once_with(
                            .49, .916, name="关闭活动战斗结果", after_sleep=1.2, retry_target=ANY)
                    else:
                        task.operate_click.assert_not_called()
                    record = run_history.read_stage(task, QUICK_BATTLE_STEP)
                    self.assertEqual("done", record["state"])
                    self.assertEqual(0, record["evidence"]["after"])

                    task = self.task()
                    task.recover_daily_home.side_effect = [False, True]
                    with patch("src.tasks.ActivityDailyTask.capture_failure_frame"):
                        self.assertFalse(task.run())
                        self.assertTrue(task.run())
                    task.operate_click.assert_not_called()
                    self.assertEqual(record, run_history.read_stage(task, QUICK_BATTLE_STEP))

    def test_only_older_cycles_are_archived_automatically(self):
        task = self.task()
        prior = datetime(2026, 11, 22, 4, tzinfo=run_history.BEIJING_TZ).timestamp()
        today = prior + 86400
        evidence = {"mode": NORMAL, "stage": 15, "before": 5, "capacity": 5, "amount": 5}
        run_history.save_stage(
            task, QUICK_BATTLE_STEP, "pending", scope=str(prior), evidence=evidence
        )
        self.setup_menu(task, eligible=(CHALLENGE, 15))
        with patch.object(
            run_history, "day_start_ts",
            side_effect=lambda stamp=None, **_: stamp if stamp is not None else today
        ):
            task.config[ACKNOWLEDGED_AP_DAY] = ""
            self.assertTrue(task.waits_for_login)
            menu, home = event_menu(), activity_screen(())
            login = self.home_task((menu, menu, home), home)
            login._executor = SimpleNamespace(get_task_by_class=lambda _: task)
            self.assertTrue(login.auto_return_main_home())
            self.assertEqual("pending", run_history.read_stage(task, QUICK_BATTLE_STEP)["state"])
            self.assertTrue(task.run())
            task._fight.assert_called_once()
            self.assertEqual(str(today), task._fight.call_args.args[-1])
            self.assertEqual({}, run_history.read_stage(task, QUICK_BATTLE_STEP))
            store = run_history.default_store()
            self.assertEqual(evidence, store._retired_stages[-1]["record"]["evidence"])
            self.assertEqual("跨日退役", store._retired_stages[-1]["reason"])
            for scope in ("", str(today + 86400)):
                run_history.save_stage(task, QUICK_BATTLE_STEP, "pending", scope=scope,
                                       evidence=evidence)
                self.assertFalse(task.waits_for_login)
                self.assertFalse(task.run())
                record = run_history.read_stage(task, QUICK_BATTLE_STEP)
                self.assertEqual("pending", record["state"])
            run_history.save_stage(
                task, QUICK_BATTLE_STEP, "pending", scope=str(today), evidence=evidence
            )
            task.config[ACKNOWLEDGED_AP_DAY] = "2026-11-23"
            task._read_activity.return_value = SimpleNamespace(
                battle=(NORMAL, 15), stage_page=(NORMAL, 15), dialog=None, result=(False, None)
            )
            self.assertFalse(task.waits_for_login)
            task._confirm_spend = Mock(return_value=False)
            self.assertFalse(task.run())
            self.assertEqual("pending", run_history.read_stage(task, QUICK_BATTLE_STEP)["state"])
            task._fight.assert_called_once()


class QuickSuppressionTaskTest(unittest.TestCase):
    def test_slot_cycle_waits_for_each_confirmed_chapter_transition(self):
        for slot in ("4号位", "5号位"):
            for loaded in (True, False):
                with self.subTest(slot=slot, loaded=loaded):
                    task = object.__new__(QuickSuppressionTask)
                    task.info_set = task.log_info = Mock()
                    task.sleep = Mock()
                    task.capture_frame = Mock(return_value=np.zeros((10, 10, 3), np.uint8))
                    task._ocr_text = Mock(return_value=NEW_CARTRIDGE_NOTICE)
                    task._wait_for_loading_cycle = Mock(return_value=loaded)
                    task.operate_click = Mock()
                    task._shared_vision = Mock()
                    with patch("src.tasks.map_trade.navigator.Navigator") as navigator:
                        self.assertEqual(loaded, task._run_cycle(slot))
                    self.assertEqual(
                        [call(2), call(1)] if loaded else [call(2)],
                        navigator.return_value.click_chapter_from_sandbox.call_args_list,
                    )
                    self.assertEqual(
                        [SUPPRESSION_POINTS[slot]] * (2 if loaded else 1),
                        [c.args for c in task.operate_click.call_args_list],
                    )
                    self.assertEqual(2 if loaded else 0, task._ocr_text.call_count)
                    self.assertEqual([call(2.0)] * (2 if loaded else 0), task.sleep.call_args_list)


class DismantleScrollBounceAndClipTest(unittest.TestCase):
    def test_scroll_to_bottom_settles_bounce_and_scan_tolerates_snap_back(self):
        def grid_frame(row_y_list):
            frame = np.full((1080, 1920, 3), 25, dtype=np.uint8)
            for y in row_y_list:
                frame[y : y + 80, 740:1700] = 180
            return SimpleNamespace(inventory=(100, 500), selection_count=0, frame=frame)

        task = EquipmentDailyTask.__new__(EquipmentDailyTask)
        task.sleep = Mock()
        task.scroll_client = Mock()
        task._read_equipment = Mock()
        bottom_already = grid_frame([150])
        self.assertIs(
            bottom_already,
            task._scroll_to_bottom(bottom_already, lambda view: view.selection_count == 0),
        )
        task.sleep.assert_not_called()

        full_page = grid_frame([150, 280, 410, 540, 670, 800])
        overshot = grid_frame([150])
        snapped_1 = grid_frame([220])
        snapped_2 = grid_frame([220])
        task._read_equipment = Mock(side_effect=[overshot, snapped_1, snapped_2])
        result = task._scroll_to_bottom(full_page, lambda view: view.selection_count == 0)
        self.assertIs(snapped_2, result)
        self.assertEqual(2, task.sleep.call_count)

        moving = [grid_frame([y]) for y in (152, 188, 224, 260, 296)]
        task._read_equipment = Mock(side_effect=moving)
        self.assertIsNone(task._scroll_to_bottom(full_page, lambda view: view.selection_count == 0))

        task._grade_templates = {
            grade: read_template_image(path) for grade, path in DISMANTLE_GRADE_FILES.items()
        }
        badge = task._grade_templates["N"]
        h, w = badge.shape[:2]
        before = grid_frame([])
        before.frame[485:485 + h, 811:811 + w] = badge
        # 选中计数变成 1 就是画面实证：列表滚到哪一行、卡片被选中的高亮怎么画，
        # 都不再影响判定；品质交给分解确认弹窗的奖励文字复核。
        for shift in (32, -98):
            with self.subTest(shift=shift):
                after = grid_frame([])
                after.selection_count = 1
                top = 485 + shift
                after.frame[top:top + h, 811:811 + w] = badge // 2
                task._wait_equipment = Mock(return_value=after)
                task._read_equipment = Mock(return_value=before)
                task.operate_click = Mock()
                task._leave_selection_page = Mock()
                selected = task._scan_selection_tab(before, before.inventory)
                self.assertEqual((after, "N"), selected)
                self.assertEqual(1, task.operate_click.call_count)
                task._leave_selection_page.assert_not_called()

    def test_selection_page_recovers_inventory_count_from_header_reread(self):
        task = EquipmentDailyTask.__new__(EquipmentDailyTask)
        task.info_set = Mock()
        frame = np.full((1080, 1920, 3), 220, np.uint8)
        task.capture_frame = Mock(return_value=frame)
        task.ocr = Mock(side_effect=[
            equipment_boxes([("请选择需要分解的装备。", .42, .92), ("0/30", .40, .96)]),
            equipment_boxes([("装备908/2000", .20, .05)]),
        ])
        view = task._read_equipment()
        self.assertEqual((908, 2000), view.inventory)
        self.assertIsNotNone(view.selection_page)
        self.assertEqual(2, task.ocr.call_count)
        self.assertEqual("装备数量标题复核", task.ocr.call_args.kwargs.get("name"))

    def test_scroll_to_bottom_rereads_when_list_refreshes_after_scroll(self):
        def grid_frame(row_y_list, selection_count=0):
            frame = np.full((1080, 1920, 3), 25, dtype=np.uint8)
            for y in row_y_list:
                frame[y : y + 80, 740:1700] = 180
            return SimpleNamespace(
                inventory=(100, 500), selection_count=selection_count, frame=frame
            )

        task = EquipmentDailyTask.__new__(EquipmentDailyTask)
        task.sleep = Mock()
        task.scroll_client = Mock()
        full_page = grid_frame([150, 280, 410, 540, 670, 800])
        # 滚动后的首帧还是旧页面，等一拍再读才刷新成列表底页。
        transient = grid_frame([150], selection_count=1)
        settled = grid_frame([150])
        task._read_equipment = Mock(side_effect=[transient, settled, settled])
        result = task._scroll_to_bottom(full_page, lambda view: view.selection_count == 0)
        self.assertIs(settled, result)
        self.assertEqual(2, task.sleep.call_count)


class ActivityBannerFallbackTest(unittest.TestCase):
    def test_activity_banner_tolerates_noisy_countdown_and_roi_fallback(self):
        def make_screen(items):
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            boxes = [
                SimpleNamespace(
                    name=name, x=round(x * 1920), y=round(y * 1080), width=40, height=20
                )
                for name, x, y in items
            ]
            return ActivityScreen(frame, boxes)

        clean = make_screen([("D-6", 0.84, 0.50), ("魔兽追踪者解锁", 0.84, 0.58)])
        self.assertIsNotNone(clean.banner)
        self.assertAlmostEqual(0.549, clean.banner[1], places=2)

        noisy = make_screen([("S D-6", 0.83, 0.50), ("魔兽追踪者解锁", 0.84, 0.58)])
        self.assertIsNotNone(noisy.banner)
        self.assertAlmostEqual(0.549, noisy.banner[1], places=2)

        merged = make_screen([("S D-6 魔兽追踪者解锁", 0.84, 0.55)])
        self.assertIsNotNone(merged.banner)
        self.assertAlmostEqual(0.559, merged.banner[1], places=2)

        unlock_only = make_screen([("魔兽追踪者解锁", 0.84, 0.58)])
        self.assertIsNotNone(unlock_only.banner)
        self.assertAlmostEqual(0.534, unlock_only.banner[1], places=2)

        announcement = make_screen([("魔兽追踪者战斗活动任务已开始", 0.35, 0.10)])
        self.assertIsNone(announcement.banner)

        wrong_side = make_screen([("D-20", 0.20, 0.50), ("魔兽追踪者解锁", 0.20, 0.58)])
        self.assertIsNone(wrong_side.banner)
        mixed = make_screen([("D-6 魔兽追踪者解锁", 0.22, 0.18), ("魔兽追踪者解锁", 0.84, 0.58)])
        self.assertEqual(unlock_only.banner, mixed.banner)

        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        home_no_banner = make_screen([("D-6 魔兽追踪者解锁", 0.22, 0.18)])
        home_no_banner.frame[:] = 150
        region_banner = ActivityScreen(
            frame,
            [SimpleNamespace(name="魔兽追踪者解锁", x=1600, y=620, width=160, height=30)],
        )
        menu_screen = event_menu()
        act_task = ActivityDailyTask.__new__(ActivityDailyTask)
        act_task.info_set = Mock()
        act_task.operate_click = Mock()
        tick = [0.0]
        act_task.sleep = lambda delay: tick.__setitem__(0, tick[0] + delay)
        act_task._frame_confirms_home = Mock(return_value=True)
        act_task._read_activity = Mock(side_effect=lambda: (
            menu_screen if act_task.operate_click.called else home_no_banner))
        act_task._region = Mock(return_value=region_banner)
        with patch("src.tasks.ActivityDailyTask.monotonic", side_effect=lambda: tick[0]):
            self.assertIs(menu_screen, act_task._open_menu(home_no_banner))
        act_task.operate_click.assert_called_once_with(
            *region_banner.banner, name="打开每日活动", down_time=.12, require_fresh_target=True,
        )


if __name__ == "__main__":
    unittest.main()
