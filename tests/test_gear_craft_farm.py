"""Focused safety tests for GearCraftFarmTask orchestration (no live UI/OCR)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.equipment_daily import (
    BULK_TARGET_STATE,
    DISMANTLE_BULK_CHECKBOXES,
    DISMANTLE_BULK_LEVEL_CENTERS,
    DISMANTLE_BULK_SWITCH_CENTERS,
    BulkControl,
)
from src.tasks.gear_craft_vision import read_craft_screen
from src.tasks.GearCraftFarmTask import (
    BULK_MAX_ADJUST_CLICKS,
    BULK_OUTCOME_DIALOG,
    CRAFT_NO_REACTION_POLLS,
    CRAFT_STEP,
    DISMANTLE_STEP,
    OWNER,
    SCROLL_POINT,
    BulkConfirmResult,
    GearCraftFarmTask,
    powder_from_labels,
)


def craft_detail(*, quantity=1, owned=0, enabled=True, cost=3, point=(0.70, 0.94),
                 materials=((404985, 3), (98877, 3))):
    return SimpleNamespace(
        kind="detail", max_point=(0.368, 0.85), quantity=quantity, target_verified=True,
        owned_count=owned, materials=materials,
        craft=SimpleNamespace(point=point, enabled=enabled, cost=cost),
    )


def craft_screen_from_ocr(materials_text, qty_text="2000个"):
    width, height = 960, 540

    def box(name, cx, cy, bw=80.0, bh=24.0):
        return SimpleNamespace(
            name=name,
            x=cx * width - bw / 2.0,
            y=cy * height - bh / 2.0,
            width=bw,
            height=bh,
        )

    frame = np.full((height, width, 3), 220, dtype=np.uint8)
    boxes = [
        box("装备制作传说", 0.19, 0.045, bw=120),
        box("N佣兵剑", 0.158, 0.094),
        box("拥有0个", 0.148, 0.162),
        box(materials_text, 0.165, 0.737, bw=180),
        box(qty_text, 0.267, 0.889),
        box("制作6,000", 0.758, 0.935),
    ]
    return read_craft_screen(frame, boxes)


BULK_POINTS = {
    **dict(DISMANTLE_BULK_LEVEL_CENTERS),
    **dict(DISMANTLE_BULK_SWITCH_CENTERS),
    **{spec["key"]: spec["point"] for spec in DISMANTLE_BULK_CHECKBOXES},
}
_KEEP = object()


def bulk_state_from(overrides=None):
    overrides = overrides or {}
    return {
        key: BulkControl(overrides.get(key, BULK_TARGET_STATE[key]), BULK_POINTS[key])
        for key in BULK_TARGET_STATE
    }


def bulk_check_frame():
    frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    points = np.array([[1758, 1006], [1774, 1020], [1798, 992]], dtype=np.int32)
    cv2.polylines(frame, [points], False, (70, 220, 90), 6)
    return frame


class FakeBulkScreen:
    """Stateful synthetic selection screen for GearCraftFarmTask bulk tests."""

    def __init__(
        self,
        inventory,
        *,
        state=None,
        panel=False,
        panel_open=True,
        outcome="dialog",
        reward_grade="N",
        reward_count=3,
        selection_count_override=_KEEP,
        ignore_click_keys=(),
        auto_link_n=False,
        link_conflict=False,
        button=(0.8423, 0.9309),
        confirm_point=(0.55, 0.63),
        cancel_point=(0.42, 0.63),
    ):
        self.inventory = inventory
        self.frame = bulk_check_frame()
        self.selection_page = (0.45, 0.915)
        self.dismantle_entry = None
        self.craft_entry = None
        self.dismantle_bulk_panel = panel
        self.panel_visible = panel
        self.dismantle_bulk_button = button
        self.dismantle_reward = None
        self.dismantle_empty_toast = False
        self.selection_count = 0
        self.labels = []
        state = state or bulk_state_from()
        self.enabled = {
            key: state[key].enabled if key in state else None for key in BULK_TARGET_STATE
        }
        self.points = {
            key: state[key].point if key in state else BULK_POINTS[key]
            for key in BULK_TARGET_STATE
        }
        self.outcome = outcome
        self.reward_grade = reward_grade
        self.reward_count = reward_count
        self.selection_count_override = selection_count_override
        self.ignore_click_keys = set(ignore_click_keys)
        self.auto_link_n = auto_link_n
        self.link_conflict = link_conflict
        self.panel_open = panel_open
        self.button = button
        self.confirm_point = confirm_point
        self.cancel_point = cancel_point
        self.clicks = []
        self.confirmed = False

    def dismantle_bulk_state(self):
        if not self.panel_visible or self.dismantle_reward is not None:
            return None
        return {
            key: BulkControl(self.enabled[key], self.points[key])
            for key in BULK_TARGET_STATE
        }

    def click(self, x, y, **kwargs):
        name = kwargs.get("name", "")
        self.clicks.append((x, y, name))
        if (abs(x - self.button[0]) < 1e-6 and abs(y - self.button[1]) < 1e-6):
            if not self.panel_visible:
                if self.panel_open:
                    self.panel_visible = True
                    self.dismantle_bulk_panel = True
            else:
                self.panel_visible = False
                self.dismantle_bulk_panel = False
            return
        if not self.panel_visible:
            return
        if self.dismantle_reward is not None:
            if (
                abs(x - self.confirm_point[0]) < 1e-6
                and abs(y - self.confirm_point[1]) < 1e-6
            ):
                self.confirmed = True
                self.dismantle_reward = None
            return
        if name == "核对批量筛选选择":
            if self.outcome == "toast":
                self.dismantle_empty_toast = True
                self.selection_count = 0
            elif self.outcome == "dialog":
                self.dismantle_reward = (
                    self.reward_count,
                    self.confirm_point,
                    self.cancel_point,
                    self.reward_grade,
                )
                self.selection_count = (
                    self.reward_count
                    if self.selection_count_override is _KEEP
                    else self.selection_count_override
                )
                self.labels = [
                    (f"通过分解可以获得{self.reward_count * 30}个精炼粉末。",)
                ]
            return
        key = next(
            (
                key
                for key, point in self.points.items()
                if abs(point[0] - x) < 1e-6 and abs(point[1] - y) < 1e-6
            ),
            None,
        )
        if key is None or key in self.ignore_click_keys or self.enabled[key] is None:
            return
        if self.link_conflict and key in ("N", "common_normal"):
            if key == "N":
                self.enabled["N"] = not self.enabled["N"]
                if self.enabled["N"]:
                    self.enabled["common_normal"] = False
            else:
                self.enabled["common_normal"] = not self.enabled["common_normal"]
                if self.enabled["common_normal"]:
                    self.enabled["N"] = False
            return
        self.enabled[key] = not self.enabled[key]
        if self.auto_link_n and key == "N" and self.enabled["N"]:
            for common in ("common_normal", "common_high", "common_top", "common_legend"):
                self.enabled[common] = True


class PowderAndCraftTests(unittest.TestCase):
    def test_powder_number_is_read_from_dismantle_dialog_labels(self):
        labels = [("共分解 3 个装备。通过分解可以获得 90 个精炼粉末。", 0, 0, 1, 1)]
        self.assertEqual(powder_from_labels(labels), 90)
        self.assertEqual(powder_from_labels([("获得12个精炼粉末",)]), 12)
        self.assertEqual(powder_from_labels([("获得0个精炼粉末",)]), None)
        self.assertEqual(powder_from_labels([("没有奖励文字",)]), None)

    def test_finished_craft_requires_exact_inventory_increment(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        task._read_craft = Mock(side_effect=[
            SimpleNamespace(kind="progress", progress_done=600, progress_total=2000),
            SimpleNamespace(kind="detail", owned_count=1000),
            SimpleNamespace(kind="detail", owned_count=1999),
            SimpleNamespace(kind="detail", owned_count=2000),
        ])
        result = task._wait_craft_finished(0, 2000, timeout=10.0)
        self.assertEqual(result.owned_count, 2000)
        self.assertEqual(task._read_craft.call_count, 4)

    def test_craft_submits_once_after_persisting_pending_and_reconciles_done(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        events = []
        task._open_craft_detail = Mock(return_value=craft_detail())
        picked = craft_detail(quantity=2000, owned=0, cost=6000,
                              materials=((404985, 6000), (98877, 6000)))
        task._wait_max_applied = Mock(return_value=picked)
        task._wait_craft_finished = Mock(return_value=SimpleNamespace(owned_count=2000))
        task.operate_click = Mock(side_effect=lambda *a, **k: events.append(
            "click:" + k.get("name", "")))
        task._record_step = Mock(side_effect=lambda step, cycle, state, evidence=None, **kw:
                                  events.append(state))
        result = task._craft_once("cycle-1")
        self.assertEqual(result["quantity"], 2000)
        self.assertEqual(result["owned_before"], 0)
        self.assertEqual(result["owned_after"], 2000)
        self.assertEqual(result["cost"], 6000)
        self.assertEqual(events, [
            "click:制作数量设为MAX", "pending", "click:制作2000个装备", "done",
        ])
        task._wait_craft_finished.assert_called_once_with(0, 2000)
        # One MAX click and one craft click, never a retry of the submission.
        self.assertEqual(task.operate_click.call_count, 2)

    def test_invalid_quantity_or_missing_button_point_never_submits(self):
        for picked in (craft_detail(quantity=0), craft_detail(point=None)):
            with self.subTest(picked=picked):
                task = object.__new__(GearCraftFarmTask)
                task.info_set = Mock()
                task._open_craft_detail = Mock(return_value=craft_detail())
                task._wait_max_applied = Mock(return_value=picked)
                task._wait_craft_finished = Mock()
                task.operate_click = Mock()
                task._record_step = Mock()
                self.assertIsNone(task._craft_once("cycle"))
                self.assertEqual(task.operate_click.call_count, 1)  # MAX only, no craft submit
                task._record_step.assert_not_called()
                task._wait_craft_finished.assert_not_called()

    def test_empty_or_insufficient_materials_submit_and_trust_game_reaction(self):
        cases = (
            ((), []),
            (((2, 3), (98877, 3)), [[2, 3], [98877, 3]]),
        )
        for materials, expected in cases:
            with self.subTest(materials=materials):
                task = object.__new__(GearCraftFarmTask)
                task.info_set = Mock()
                task.sleep = Mock()
                task._open_craft_detail = Mock(return_value=craft_detail())
                picked = craft_detail(
                    quantity=2000, owned=0, enabled=False, cost=6000, materials=materials,
                )
                progress = SimpleNamespace(
                    kind="progress", progress_done=100, progress_total=2000,
                )
                finished = SimpleNamespace(kind="detail", owned_count=2000)
                task._read_craft = Mock(side_effect=[picked, picked, progress, finished])
                task.operate_click = Mock()
                task._record_step = Mock()
                result = task._craft_once("cycle")
                self.assertIsNotNone(result)
                self.assertEqual(result["quantity"], 2000)
                self.assertEqual(result["materials"], expected)
                self.assertIs(result["craft_enabled"], False)
                self.assertEqual(task.operate_click.call_count, 2)
                self.assertEqual(task._record_step.call_count, 2)
                self.assertEqual(task._record_step.call_args_list[0].args[2], "pending")
                self.assertEqual(task._record_step.call_args_list[1].args[2], "done")

    def test_disabled_button_no_reaction_fails_fast_keeps_pending_without_retry(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        task._open_craft_detail = Mock(return_value=craft_detail())
        stuck = craft_detail(
            quantity=2000, owned=2000, enabled=False, cost=6000,
            materials=((393360, 6000), (87192, 6000)),
        )
        task._read_craft = Mock(return_value=stuck)
        task.operate_click = Mock()
        task._record_step = Mock()
        self.assertIsNone(task._craft_once("cycle"))
        self.assertEqual(
            [call.kwargs.get("name") for call in task.operate_click.call_args_list],
            ["制作数量设为MAX", "制作2000个装备"],
        )
        self.assertEqual(task._record_step.call_count, 1)
        self.assertEqual(task._record_step.call_args.args[2], "pending")
        self.assertLessEqual(task._read_craft.call_count, 2 + CRAFT_NO_REACTION_POLLS)
        messages = [str(call.args[1]) for call in task.info_set.call_args_list]
        self.assertTrue(
            any(
                "无反应" in message and "按钮状态=False" in message
                and "拥有=2000" in message and "保留pending" in message
                for message in messages
            ),
            messages,
        )

    def test_uncertain_submit_keeps_pending_without_retry(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task._open_craft_detail = Mock(return_value=craft_detail())
        task._wait_max_applied = Mock(return_value=craft_detail(
            quantity=2000, owned=0, cost=6000,
            materials=((404985, 6000), (98877, 6000)),
        ))
        task._wait_craft_finished = Mock()
        task.operate_click = Mock(side_effect=[None, InputTargetChanged("changed")])
        task._record_step = Mock()
        self.assertIsNone(task._craft_once("cycle"))
        task._record_step.assert_called_once()
        self.assertEqual(task._record_step.call_args.args[2], "pending")
        self.assertEqual(task.operate_click.call_count, 2)
        task._wait_craft_finished.assert_not_called()

    def test_pending_craft_is_reconciled_only_after_exact_delta(self):
        with tempfile.TemporaryDirectory() as temp:
            run_history.set_default_store(
                run_history.RunHistoryStore(str(Path(temp) / "history.json"))
            )
            try:
                task = object.__new__(GearCraftFarmTask)
                task.info_set = Mock()
                task._record_step = GearCraftFarmTask._record_step.__get__(task)
                store = run_history.default_store()
                evidence = {"quantity": 2000, "owned_before": 0, "attempt": "abc"}
                store.save_stage(OWNER, CRAFT_STEP, "pending", "cycle-1", evidence=evidence)
                record = store.stage(OWNER, CRAFT_STEP)
                task._read_craft = Mock(return_value=SimpleNamespace(
                    kind="detail", owned_count=1500))
                self.assertFalse(task._reconcile_craft(record))
                self.assertEqual(store.stage(OWNER, CRAFT_STEP)["state"], "pending")
                task._read_craft.return_value = SimpleNamespace(kind="detail", owned_count=2000)
                self.assertTrue(task._reconcile_craft(record))
                done = store.stage(OWNER, CRAFT_STEP)
                self.assertEqual(done["state"], "done")
                self.assertEqual(done["evidence"]["owned_after"], 2000)
                self.assertEqual(done["evidence"]["attempt"], "abc")
            finally:
                run_history.set_default_store(None)

    def test_reconcile_rejects_multiple_pending_actions(self):
        with tempfile.TemporaryDirectory() as temp:
            run_history.set_default_store(
                run_history.RunHistoryStore(str(Path(temp) / "history.json"))
            )
            try:
                task = object.__new__(GearCraftFarmTask)
                task.info_set = Mock()
                task._reconcile_craft = Mock()
                task._reconcile_dismantle = Mock()
                store = run_history.default_store()
                store.save_stage(OWNER, CRAFT_STEP, "pending", "c", evidence={"quantity": 1})
                store.save_stage(OWNER, DISMANTLE_STEP, "pending", "c", evidence={"count": 1})
                self.assertFalse(task._reconcile_pending())
                task._reconcile_craft.assert_not_called()
                task._reconcile_dismantle.assert_not_called()
            finally:
                run_history.set_default_store(None)


class SelectionAndDismantleTests(unittest.TestCase):
    @staticmethod
    def _bag(inventory=(10, 100)):
        return SimpleNamespace(
            inventory=inventory,
            dismantle_entry=(0.892, 0.927),
            craft_entry=(0.6521, 0.9516),
            selection_page=None,
        )

    @staticmethod
    def _click_names(events):
        return [
            event[1] for event in events
            if isinstance(event, tuple) and event[0] == "click"
        ]

    @staticmethod
    def _stages(events):
        return [
            event[1] for event in events
            if isinstance(event, tuple) and event[0] == "stage"
        ]

    @staticmethod
    def _messages(events):
        return [
            str(event[2]) for event in events
            if isinstance(event, tuple) and event[0] == "info"
        ]

    def _setup_task(self, selection, *, bag=None, events=None):
        events = [] if events is None else events
        bag = self._bag() if bag is None else bag
        view = {"name": "bag"}

        def read_equipment():
            return bag if view["name"] == "bag" else selection

        def wait_equipment(predicate, timeout=8.0):
            screen = read_equipment()
            return screen if predicate(screen) else None

        def operate_click(x, y, **kwargs):
            events.append(("click", kwargs.get("name"), (x, y)))
            if view["name"] == "selection":
                selection.click(x, y, **kwargs)
            return True

        def enter_selection(inventory):
            events.append("enter_selection")
            view["name"] = "selection"
            return selection

        def leave_selection(screen):
            events.append("leave_selection")
            view["name"] = "bag"
            return bag

        def after_dismantle(evidence):
            events.append(("after_dismantle",))
            view["name"] = "bag"
            bag.inventory = tuple(evidence["inventory_after"])
            return bag

        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock(
            side_effect=lambda key, message=None: events.append(("info", key, message))
        )
        task.log_completion = Mock()
        task._fail = Mock(return_value="FAILED")
        task.sleep = Mock()
        task._open_inventory = Mock(return_value=bag)
        task._read_equipment = Mock(side_effect=read_equipment)
        task._wait_equipment = Mock(side_effect=wait_equipment)
        task.operate_click = Mock(side_effect=operate_click)
        task._record_step = Mock(
            side_effect=lambda step, cycle, state, evidence=None, **kw:
            events.append(("stage", state, evidence))
        )
        task._enter_dismantle_selection = Mock(side_effect=enter_selection)
        task._leave_selection_page = Mock(side_effect=leave_selection)
        task._after_dismantle = Mock(side_effect=after_dismantle)
        task._leave_equipment = Mock(return_value=True)
        return task, events, bag, view

    def test_batch_dismantle_persists_pending_before_confirm_and_reconciles_inventory(self):
        initial = bulk_state_from({key: False for key in BULK_TARGET_STATE})
        selection = FakeBulkScreen(
            (10, 100), state=initial, panel=False, outcome="dialog",
            reward_grade="N", reward_count=3,
        )
        task, events, _, _ = self._setup_task(selection)
        result = task._dismantle_batch("cycle-1")

        self.assertIsNotNone(result)
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["grade"], "N")
        self.assertEqual(result["inventory_before"], [10, 100])
        self.assertEqual(result["inventory_after"], [7, 100])
        self.assertEqual(result["inventory_confirmed"], [7, 100])
        self.assertEqual(result["expected_powder"], 90)
        names = self._click_names(events)
        self.assertEqual(names[0], "打开批量筛选面板")
        self.assertEqual(
            names[1:6],
            [
                "批量筛选调整：N级",
                "批量筛选调整：普通",
                "批量筛选调整：高级",
                "批量筛选调整：顶级",
                "批量筛选调整：传说",
            ],
        )
        self.assertEqual(names[6], "核对批量筛选选择")
        self.assertEqual(names[7], "确认分解3件N装备")
        clicks = [
            event for event in events
            if isinstance(event, tuple) and event[0] == "click"
        ]
        self.assertAlmostEqual(clicks[0][2][0], selection.button[0], delta=0.002)
        expected_points = bulk_state_from()
        for index, key in enumerate(
            ("N", "common_normal", "common_high", "common_top", "common_legend"),
            start=1,
        ):
            self.assertEqual(clicks[index][2], expected_points[key].point)
        self.assertTrue(all(
            selection.enabled[key] is value for key, value in BULK_TARGET_STATE.items()
        ))
        self.assertTrue(selection.confirmed)
        self.assertIsNone(selection.dismantle_reward)
        self.assertEqual(self._stages(events), ["pending", "done"])
        pending = next(
            event[2] for event in events
            if isinstance(event, tuple) and event[0] == "stage" and event[1] == "pending"
        )
        self.assertEqual(pending["count"], 3)
        self.assertEqual(pending["grade"], "N")
        index_pending = next(
            index for index, event in enumerate(events)
            if isinstance(event, tuple) and event[0] == "stage" and event[1] == "pending"
        )
        index_confirm = next(
            index for index, event in enumerate(events)
            if isinstance(event, tuple) and event[0] == "click"
            and event[1] == "确认分解3件N装备"
        )
        index_after = next(
            index for index, event in enumerate(events)
            if isinstance(event, tuple) and event[0] == "after_dismantle"
        )
        index_done = next(
            index for index, event in enumerate(events)
            if isinstance(event, tuple) and event[0] == "stage" and event[1] == "done"
        )
        self.assertLess(index_pending, index_confirm)
        self.assertLess(index_confirm, index_after)
        self.assertLess(index_after, index_done)
        task._leave_selection_page.assert_not_called()

    def test_n_click_auto_linking_commons_is_reread_without_overclicking(self):
        initial = bulk_state_from({key: False for key in BULK_TARGET_STATE})
        selection = FakeBulkScreen(
            (10, 100), state=initial, panel=True, outcome="dialog",
            reward_count=2, auto_link_n=True,
        )
        task, events, _, _ = self._setup_task(selection)
        result = task._dismantle_batch("cycle-auto")

        self.assertIsNotNone(result)
        self.assertEqual(result["count"], 2)
        adjustments = [
            name for name in self._click_names(events)
            if name and name.startswith("批量筛选调整")
        ]
        self.assertEqual(adjustments, ["批量筛选调整：N级"])
        self.assertTrue(all(
            selection.enabled[key] is value for key, value in BULK_TARGET_STATE.items()
        ))

    def test_bulk_flow_corrects_misselected_controls_before_check(self):
        cases = (
            ("R", {"R": True}, "批量筛选调整：R级"),
            ("UR", {"UR": True}, "批量筛选调整：UR级"),
            ("enhanced", {"enhanced": True}, "批量筛选调整：存在已强化装备"),
            ("exclusive_3", {"exclusive_3": True}, "批量筛选调整：3★"),
        )
        for key, overrides, expected_name in cases:
            with self.subTest(key=key):
                selection = FakeBulkScreen(
                    (10, 100), state=bulk_state_from(overrides), panel=True,
                    outcome="dialog", reward_count=3,
                )
                task, events, _, _ = self._setup_task(selection)
                result = task._dismantle_batch("cycle-fix")

                self.assertIsNotNone(result, key)
                names = [name for name in self._click_names(events) if name]
                self.assertEqual(
                    names,
                    [expected_name, "核对批量筛选选择", "确认分解3件N装备"],
                )
                self.assertIs(selection.enabled[key], BULK_TARGET_STATE[key])
                self.assertTrue(all(
                    selection.enabled[k] is v for k, v in BULK_TARGET_STATE.items()
                ))

    def test_bulk_flow_rejects_unknown_or_uncorrectable_control_without_check(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from({"common_legend": None}), panel=True,
            outcome="dialog",
        )
        task, events, _, _ = self._setup_task(selection)
        self.assertIsNone(task._dismantle_batch("cycle-unknown"))
        self.assertEqual(selection.clicks, [])
        self.assertFalse(any(
            name == "核对批量筛选选择" for name in self._click_names(events)
        ))
        self.assertFalse(any(
            name and name.startswith("确认分解") for name in self._click_names(events)
        ))
        self.assertEqual(self._stages(events), [])
        failure_messages = self._messages(events)
        self.assertTrue(any(
            "无法确认" in message and "传说" in message
            for message in failure_messages
        ), failure_messages)

        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from({"R": True}), panel=True,
            outcome="dialog", ignore_click_keys=("R",),
        )
        task, events, _, _ = self._setup_task(selection)
        self.assertIsNone(task._dismantle_batch("cycle-stuck"))
        names = [name for name in self._click_names(events) if name]
        self.assertEqual(names, ["批量筛选调整：R级"])
        self.assertFalse(any(name == "核对批量筛选选择" for name in names))
        self.assertEqual(self._stages(events), [])

        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from({"common_normal": False}), panel=True,
            outcome="dialog", link_conflict=True,
        )
        task, events, _, _ = self._setup_task(selection)
        self.assertIsNone(task._dismantle_batch("cycle-limit"))
        adjustments = [
            name for name in self._click_names(events)
            if name and name.startswith("批量筛选调整")
        ]
        self.assertEqual(len(adjustments), BULK_MAX_ADJUST_CLICKS)
        self.assertFalse(any(
            name == "核对批量筛选选择" for name in self._click_names(events)
        ))
        self.assertEqual(self._stages(events), [])

    def test_bulk_flow_toast_completes_zero_and_exits_to_bag(self):
        for allow_empty in (False, True):
            with self.subTest(allow_empty=allow_empty):
                selection = FakeBulkScreen(
                    (10, 100), state=bulk_state_from(), panel=True, outcome="toast",
                )
                task, events, _, view = self._setup_task(selection)
                result = task._dismantle_batch("cycle-toast", allow_empty=allow_empty)

                self.assertIsNotNone(result)
                self.assertEqual(result["count"], 0)
                self.assertEqual(result["grade"], "N")
                self.assertEqual(result["inventory_before"], [10, 100])
                self.assertEqual(result["inventory_after"], [10, 100])
                self.assertIsNone(result["expected_powder"])
                self.assertEqual(result["skipped"], "no_n_equipment")
                self.assertIn(
                    "批量筛选提示无待分解N装，视为分解阶段完成（0件）",
                    self._messages(events),
                )
                self.assertEqual(self._stages(events), [])
                self.assertTrue(selection.dismantle_empty_toast)
                self.assertIsNone(selection.dismantle_reward)
                self.assertFalse(selection.confirmed)
                task._leave_selection_page.assert_called_once_with(selection)
                names = [name for name in self._click_names(events) if name]
                self.assertEqual(names, ["核对批量筛选选择"])
                self.assertEqual(view["name"], "bag")

    def test_toast_exit_failure_returns_none_without_stage_record(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome="toast",
        )
        task, events, _, _ = self._setup_task(selection)
        task._leave_selection_page = Mock(return_value=None)
        task._wait_equipment = Mock(return_value=None)

        self.assertIsNone(task._dismantle_batch("cycle-toast", allow_empty=True))
        self.assertTrue(task._leave_selection_page.called)
        messages = self._messages(events)
        self.assertIn("无待分解N装提示后未能回到装备背包主界面", messages)
        self.assertNotIn(
            "批量筛选提示无待分解N装，视为分解阶段完成（0件）", messages,
        )
        self.assertEqual(self._stages(events), [])

    def test_leave_bulk_selection_prefers_red_cancel_button_to_bag(self):
        bag = self._bag()
        selection = SimpleNamespace(
            inventory=(10, 100),
            dismantle_entry=None,
            craft_entry=None,
            selection_page=(0.45, 0.915),
            dismantle_bulk_panel=False,
            dismantle_cancel_button=(0.8842, 0.9309),
        )
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        state = {"screen": selection}
        clicks = []

        def operate_click(x, y, **kwargs):
            clicks.append((x, y, kwargs.get("name")))
            if (x, y) == selection.dismantle_cancel_button:
                state["screen"] = bag
            return True

        task._read_equipment = Mock(side_effect=lambda: state["screen"])
        task._wait_equipment = Mock(
            side_effect=lambda predicate, timeout=8.0: (
                state["screen"] if predicate(state["screen"]) else None
            )
        )
        task.operate_click = Mock(side_effect=operate_click)
        task._leave_selection_page = Mock(
            side_effect=AssertionError("must not click top-left back")
        )
        task._open_inventory = Mock(return_value=bag)

        self.assertIs(task._leave_bulk_selection_to_bag(selection), bag)
        self.assertEqual(
            clicks,
            [(0.8842, 0.9309, "点红色[×]退出批量选择")],
        )
        task._leave_selection_page.assert_not_called()
        task._open_inventory.assert_not_called()

    def test_leave_bulk_selection_retries_cancel_then_falls_back_to_open_inventory(self):
        bag = self._bag()
        home = SimpleNamespace(
            inventory=None,
            dismantle_entry=None,
            craft_entry=None,
            selection_page=None,
        )
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome="toast",
        )
        selection.dismantle_cancel_button = (0.8842, 0.9309)
        selection.frame = np.zeros((4, 4, 3), dtype=np.uint8)
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        state = {"screen": selection, "cancel_clicks": 0}
        clicks = []

        def operate_click(x, y, **kwargs):
            clicks.append((x, y, kwargs.get("name")))
            if (x, y) == selection.dismantle_cancel_button:
                state["cancel_clicks"] += 1
                if state["cancel_clicks"] == 1:
                    selection.dismantle_bulk_panel = False
            return True

        def leave_selection(view):
            state["screen"] = home
            return home

        task._read_equipment = Mock(side_effect=lambda: state["screen"])
        task._wait_equipment = Mock(
            side_effect=lambda predicate, timeout=8.0: (
                state["screen"] if predicate(state["screen"]) else None
            )
        )
        task.operate_click = Mock(side_effect=operate_click)
        task._leave_selection_page = Mock(side_effect=leave_selection)
        task._open_inventory = Mock(
            side_effect=lambda: state.__setitem__("screen", bag) or bag
        )

        self.assertIs(task._leave_bulk_selection_to_bag(selection), bag)
        self.assertEqual(
            [name for _, _, name in clicks],
            ["点红色[×]退出批量选择", "点红色[×]退出批量选择"],
        )
        task._leave_selection_page.assert_called_once_with(selection)
        task._open_inventory.assert_called_once_with()

    def test_bulk_flow_rejects_non_n_reward_without_confirm_or_pending(self):
        cases = (
            ("grade-R", {"reward_grade": "R", "reward_count": 3}),
            ("grade-None", {"reward_grade": None, "reward_count": 3}),
            ("count-zero", {"reward_grade": "N", "reward_count": 0}),
            (
                "selection-count-mismatch",
                {
                    "reward_grade": "N",
                    "reward_count": 2,
                    "selection_count_override": 3,
                },
            ),
        )
        for label, options in cases:
            with self.subTest(label=label):
                selection = FakeBulkScreen(
                    (10, 100), state=bulk_state_from(), panel=True,
                    outcome="dialog", **options,
                )
                task, events, _, _ = self._setup_task(selection)
                self.assertIsNone(task._dismantle_batch("cycle-bad"))
                names = [name for name in self._click_names(events) if name]
                self.assertIn("核对批量筛选选择", names)
                self.assertFalse(any(name.startswith("确认分解") for name in names))
                self.assertFalse(selection.confirmed)
                self.assertEqual(self._stages(events), [])
                task._after_dismantle.assert_not_called()
                task._record_step.assert_not_called()

    def test_bulk_flow_rejects_missing_reward_dialog(self):
        selection = FakeBulkScreen((10, 100), state=bulk_state_from(), panel=True)
        task, events, _, _ = self._setup_task(selection)
        task._configure_bulk_select_n = Mock(
            return_value=BulkConfirmResult(
                BULK_OUTCOME_DIALOG,
                SimpleNamespace(dismantle_reward=None, selection_count=None),
            )
        )

        self.assertIsNone(task._dismantle_batch("cycle-none"))
        self.assertEqual(self._click_names(events), [])
        self.assertEqual(self._stages(events), [])
        task._after_dismantle.assert_not_called()

    def test_reward_count_with_unreadable_selection_count_is_accepted(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome="dialog",
            reward_count=2, selection_count_override=None,
        )
        task, events, _, _ = self._setup_task(selection)
        result = task._dismantle_batch("cycle-ok")

        self.assertIsNotNone(result)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["inventory_after"], [8, 100])
        self.assertEqual(self._stages(events), ["pending", "done"])

    def test_bulk_confirm_timeout_without_dialog_or_toast_fails_without_pending(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome=None,
        )
        task, events, _, _ = self._setup_task(selection)
        task._wait_bulk_confirmation = Mock(return_value=None)

        self.assertIsNone(task._dismantle_batch("cycle-timeout"))
        self.assertEqual(self._stages(events), [])
        self.assertFalse(selection.confirmed)
        self.assertFalse(any(
            name and name.startswith("确认分解") for name in self._click_names(events)
        ))

    def test_wait_bulk_confirmation_times_out_without_waiting_forever(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        task._read_equipment = Mock(return_value=SimpleNamespace(
            dismantle_reward=None, dismantle_empty_toast=False,
        ))
        with patch("src.tasks.GearCraftFarmTask.monotonic", side_effect=[0.0, 6.0]):
            self.assertIsNone(task._wait_bulk_confirmation(timeout=5.0))
        task.sleep.assert_not_called()
        task.info_set.assert_called_once()

    def test_bulk_panel_open_is_bounded_when_button_does_not_open_panel(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=False, panel_open=False,
            outcome="dialog",
        )
        task, events, _, _ = self._setup_task(selection)

        self.assertIsNone(task._dismantle_batch("cycle-no-panel"))
        names = [name for name in self._click_names(events) if name]
        self.assertEqual(names, ["打开批量筛选面板", "打开批量筛选面板"])
        self.assertFalse(any(name == "核对批量筛选选择" for name in names))
        self.assertEqual(self._stages(events), [])

    def test_dismantle_already_in_bag_skips_open_inventory(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome="dialog",
            reward_count=3,
        )
        task, events, _, _ = self._setup_task(selection)
        result = task._dismantle_batch("cycle-1", already_in_bag=True)

        self.assertIsNotNone(result)
        task._open_inventory.assert_not_called()
        task._read_equipment.assert_called()
        self.assertEqual(self._stages(events), ["pending", "done"])

    def test_dismantle_leave_after_calls_leave_equipment(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome="dialog",
            reward_count=3,
        )
        task, events, _, _ = self._setup_task(selection)

        result = task._dismantle_batch(
            "cycle-1", already_in_bag=True, leave_after=True,
        )
        self.assertIsNotNone(result)
        task._leave_equipment.assert_called_once_with()

    def test_batch_dismantle_blocks_when_selection_inventory_mismatches(self):
        selection = FakeBulkScreen((9, 100), state=bulk_state_from(), panel=False)
        task, events, _, _ = self._setup_task(selection)

        self.assertIsNone(task._dismantle_batch("cycle-1"))
        task.operate_click.assert_not_called()
        self.assertEqual(self._stages(events), [])

    def test_missing_result_evidence_keeps_pending_and_does_not_confirm_again(self):
        selection = FakeBulkScreen(
            (10, 100), state=bulk_state_from(), panel=True, outcome="dialog",
            reward_count=3,
        )
        task, events, _, _ = self._setup_task(selection)
        task._after_dismantle = Mock(return_value=None)

        self.assertIsNone(task._dismantle_batch("cycle-1"))
        self.assertEqual(self._stages(events), ["pending"])
        confirm_clicks = [
            name for name in self._click_names(events)
            if name and name.startswith("确认分解")
        ]
        self.assertEqual(confirm_clicks, ["确认分解3件N装备"])
        task._after_dismantle.assert_called_once()


class RunFlowTests(unittest.TestCase):
    def _run_fixture(self):
        task = object.__new__(GearCraftFarmTask)
        task.name = "制作N装刷精炼粉末"
        task.config = {"启用": True, "制作轮数": 1}
        events = []
        task.info_set = Mock(side_effect=lambda key, value=None: events.append(("info", key)))
        task.log_completion = Mock()
        task._fail = Mock(return_value="FAILED")
        task._reconcile_pending = Mock(side_effect=lambda: events.append("reconcile") or True)
        task._open_inventory = Mock(
            side_effect=lambda: events.append("open_bag") or SimpleNamespace(inventory=(10, 100))
        )

        def dismantle(cycle, **kwargs):
            pre = bool(kwargs.get("allow_empty"))
            events.append("pre_dismantle" if pre else "dismantle")
            return {
                "count": 0 if pre else 55,
                "grade": "N",
                "expected_powder": None if pre else 1234,
                "skipped": "no_n_equipment" if pre else None,
            }

        task._dismantle_batch = Mock(side_effect=dismantle)
        task._enter_craft_from_bag = Mock(side_effect=lambda **kw: events.append("enter") or True)
        task._craft_once = Mock(side_effect=lambda cycle: events.append("craft") or {
            "quantity": 2000, "owned_before": 0, "owned_after": 2000})
        task._back_to_equipment_bag = Mock(
            side_effect=lambda **kw: events.append("back") or True
        )
        task._leave_equipment = Mock(side_effect=lambda **kw: events.append("leave") or True)
        task.enter_craft_list = Mock(side_effect=AssertionError("must not use tavern entry"))
        task.return_to_tavern = Mock(side_effect=AssertionError("must not return to tavern"))
        return task, events

    def test_success_orders_craft_backpack_dismantle_and_logs_powder(self):
        task, events = self._run_fixture()
        self.assertIs(GearCraftFarmTask.run(task), True)
        self.assertEqual([e for e in events if isinstance(e, str)],
                         ["reconcile", "open_bag", "pre_dismantle", "enter", "craft",
                          "back", "dismantle", "leave"])
        task.log_completion.assert_called_once()
        self.assertIn("1234", task.log_completion.call_args.args[0])
        task._fail.assert_not_called()
        task.enter_craft_list.assert_not_called()
        task.return_to_tavern.assert_not_called()
        task._dismantle_batch.assert_any_call(
            task._dismantle_batch.call_args_list[0].args[0],
            allow_empty=True, already_in_bag=True,
        )
        self.assertTrue(task._dismantle_batch.call_args_list[1].kwargs.get("already_in_bag"))

    def test_failed_dismantle_never_reports_success_or_leaves_batch(self):
        task, events = self._run_fixture()
        task._dismantle_batch = Mock(return_value=None)
        self.assertEqual(GearCraftFarmTask.run(task), "FAILED")
        task._leave_equipment.assert_not_called()
        task.log_completion.assert_not_called()
        task._fail.assert_called_once()
        task._craft_once.assert_not_called()

    def test_failed_post_dismantle_never_reports_success_or_leaves_batch(self):
        task, events = self._run_fixture()
        task._dismantle_batch = Mock(side_effect=[
            {"count": 0, "grade": "N", "expected_powder": None, "skipped": "no_n_equipment"},
            None,
        ])
        self.assertEqual(GearCraftFarmTask.run(task), "FAILED")
        task._craft_once.assert_called_once()
        task._back_to_equipment_bag.assert_called_once()
        task._leave_equipment.assert_not_called()
        task.log_completion.assert_not_called()
        task._fail.assert_called_once_with("批量分解阶段未完成")

    def test_entry_failure_blocks_craft_or_dismantle_submission(self):
        task, events = self._run_fixture()
        task._enter_craft_from_bag = Mock(return_value=None)
        self.assertEqual(GearCraftFarmTask.run(task), "FAILED")
        task._enter_craft_from_bag.assert_called_once_with()
        task._dismantle_batch.assert_called_once()
        task._craft_once.assert_not_called()
        task._back_to_equipment_bag.assert_not_called()
        task.enter_craft_list.assert_not_called()
        task.log_completion.assert_not_called()
        task._leave_equipment.assert_not_called()

    def test_pre_dismantle_failure_blocks_craft_or_leave(self):
        task, events = self._run_fixture()
        task._dismantle_batch = Mock(return_value=None)
        self.assertEqual(GearCraftFarmTask.run(task), "FAILED")
        task._enter_craft_from_bag.assert_not_called()
        task._craft_once.assert_not_called()
        task._leave_equipment.assert_not_called()
        task._fail.assert_called_once_with("开造前批量分解阶段未完成")

    def test_pending_or_invalid_config_blocks_new_crafting(self):
        for config, reconcile_ok in (
            ({"启用": True, "制作轮数": 1}, False),
            ({"启用": False, "制作轮数": 1}, True),
            ({"启用": True, "制作轮数": 0}, True),
            ({"启用": True, "制作轮数": 21}, True),
            ({"启用": True, "制作轮数": "x"}, True),
        ):
            with self.subTest(config=config):
                task, events = self._run_fixture()
                task.config = config
                task._reconcile_pending = Mock(return_value=reconcile_ok)
                self.assertEqual(GearCraftFarmTask.run(task), "FAILED")
                task._open_inventory.assert_not_called()
                task._craft_once.assert_not_called()
                task._dismantle_batch.assert_not_called()
                task._leave_equipment.assert_not_called()

    def test_task_class_no_longer_uses_tavern_entry_mixin(self):
        self.assertFalse(hasattr(GearCraftFarmTask, "enter_craft_list"))
        self.assertFalse(hasattr(GearCraftFarmTask, "return_to_tavern"))


class BagEntryFlowTests(unittest.TestCase):
    @staticmethod
    def _bag(inventory=(10, 100)):
        return SimpleNamespace(
            inventory=inventory,
            dismantle_entry=(0.89, 0.94),
            craft_entry=(0.6521, 0.9516),
            selection_page=None,
        )

    def _flow_fixture(
        self,
        *,
        rounds=1,
        pre_toast=False,
        pre_count=3,
        post_count=3,
        leave_to_home=False,
    ):
        task = object.__new__(GearCraftFarmTask)
        task.name = "制作N装刷精炼粉末"
        task.config = {"启用": True, "制作轮数": rounds}
        events = []
        state = {"view": "bag", "selection": None}
        bag = self._bag(inventory=(20, 200))
        home = SimpleNamespace(
            inventory=None, dismantle_entry=None, craft_entry=None,
            selection_page=None,
        )
        craft_list = SimpleNamespace(kind="list", back_point=(0.09, 0.046))
        craft_detail = SimpleNamespace(kind="detail", back_point=(0.09, 0.046))
        selection_plan = []
        if pre_toast:
            selection_plan.append(("toast", 0))
        else:
            selection_plan.append(("dialog", pre_count))
        for _ in range(rounds):
            selection_plan.append(("dialog", post_count))
        counts = {"selection": 0}

        task.info_set = Mock(
            side_effect=lambda key, value=None: events.append(("info", key, value))
        )
        task.log_completion = Mock()
        task._fail = Mock(return_value="FAILED")
        task.sleep = Mock()
        task._reconcile_pending = Mock(side_effect=lambda: events.append("reconcile") or True)
        def open_inventory():
            events.append("open_inventory")
            state["view"] = "bag"
            return bag

        task._open_inventory = Mock(side_effect=open_inventory)

        def read_equipment():
            if state["view"] == "bag":
                return bag
            if state["view"] == "selection":
                return state["selection"]
            return home

        task._read_equipment = Mock(side_effect=read_equipment)

        def read_craft():
            if state["view"] == "detail":
                return craft_detail
            if state["view"] == "list":
                return craft_list
            return SimpleNamespace(kind="unknown")

        task._read_craft = Mock(side_effect=read_craft)

        def wait_craft(predicate, timeout=8.0):
            view = read_craft()
            return view if predicate(view) else None

        task._wait_craft = Mock(side_effect=wait_craft)

        def operate_click(x, y, **kwargs):
            events.append(("click", kwargs.get("name"), (x, y)))
            if state["view"] == "bag" and (x, y) == bag.craft_entry:
                self.assertEqual("bag", state["view"])
                state["view"] = "list"
            elif state["view"] == "detail" and (x, y) == craft_detail.back_point:
                self.assertEqual("detail", state["view"])
                state["view"] = "list"
            elif state["view"] == "list" and (x, y) == craft_list.back_point:
                self.assertEqual("list", state["view"])
                state["view"] = "bag"
            elif state["view"] == "selection":
                state["selection"].click(x, y, **kwargs)
            return True

        task.operate_click = Mock(side_effect=operate_click)

        def enter_dismantle(inv):
            events.append("enter_selection")
            kind, count = selection_plan[counts["selection"]]
            counts["selection"] += 1
            initial = bulk_state_from({key: False for key in BULK_TARGET_STATE})
            selection = FakeBulkScreen(
                bag.inventory,
                state=initial,
                panel=False,
                outcome=kind,
                reward_grade="N",
                reward_count=count,
                auto_link_n=True,
            )
            state["selection"] = selection
            state["view"] = "selection"
            return selection

        task._enter_dismantle_selection = Mock(side_effect=enter_dismantle)
        task._wait_equipment = Mock(
            side_effect=lambda predicate, timeout=8.0: (
                read_equipment() if predicate(read_equipment()) else None
            )
        )

        def leave_selection(view):
            events.append("leave_selection")
            if leave_to_home:
                state["view"] = "home"
                return home
            state["view"] = "bag"
            return bag

        task._leave_selection_page = Mock(side_effect=leave_selection)

        def after_dismantle(evidence):
            events.append("after_dismantle")
            state["view"] = "bag"
            bag.inventory = tuple(evidence["inventory_after"])
            return bag

        task._after_dismantle = Mock(side_effect=after_dismantle)
        task._record_step = Mock(
            side_effect=lambda step, cycle, stage, evidence=None, **kw: events.append(
                f"stage_{stage}"
            )
        )

        def craft_once(cycle):
            events.append("craft")
            state["view"] = "detail"
            return {"quantity": 2000, "owned_before": 0, "owned_after": 2000,
                    "cost": 6000, "materials": []}

        task._craft_once = Mock(side_effect=craft_once)
        task._leave_equipment = Mock(side_effect=lambda: events.append("leave") or True)
        task.enter_craft_list = Mock(side_effect=AssertionError("must not use tavern entry"))
        task.return_to_tavern = Mock(side_effect=AssertionError("must not return to tavern"))
        return task, events, state, bag, counts

    def test_bag_pre_dismantle_with_items_then_two_rounds_via_craft_entry(self):
        task, events, state, bag, counts = self._flow_fixture(
            rounds=2, pre_count=2, post_count=3,
        )
        self.assertIs(GearCraftFarmTask.run(task), True)
        self.assertEqual(events.count("open_inventory"), 1)
        self.assertEqual(events.count("enter_selection"), 3)
        self.assertEqual(events.count("craft"), 2)
        self.assertEqual(events.count("after_dismantle"), 3)
        self.assertEqual(task._record_step.call_count, 6)
        click_names = [
            event[1] for event in events
            if isinstance(event, tuple) and event[0] == "click"
        ]
        self.assertEqual(click_names.count("打开批量筛选面板"), 3)
        self.assertEqual(click_names.count("批量筛选调整：N级"), 3)
        self.assertEqual(click_names.count("核对批量筛选选择"), 3)
        self.assertEqual(click_names.count("确认分解2件N装备"), 1)
        self.assertEqual(click_names.count("确认分解3件N装备"), 2)
        craft_clicks = [
            event for event in events
            if isinstance(event, tuple) and event[0] == "click"
            and event[1] == "进入装备制作列表"
        ]
        self.assertEqual(len(craft_clicks), 2)
        self.assertTrue(all(event[2] == bag.craft_entry for event in craft_clicks))
        back_clicks = [
            event for event in events
            if isinstance(event, tuple) and event[0] == "click"
            and event[1] == "返回装备背包"
        ]
        self.assertEqual(len(back_clicks), 4)
        first_open = events.index("open_inventory")
        first_craft_click = events.index(craft_clicks[0])
        self.assertLess(first_open, first_craft_click)
        task.enter_craft_list.assert_not_called()
        task.return_to_tavern.assert_not_called()
        task._fail.assert_not_called()
        task.log_completion.assert_called_once()

    def test_pre_dismantle_zero_n_returns_bag_then_crafts_and_dismantles(self):
        task, events, state, bag, counts = self._flow_fixture(
            rounds=1, pre_toast=True, post_count=3,
        )
        self.assertIs(GearCraftFarmTask.run(task), True)
        self.assertEqual(events.count("open_inventory"), 1)
        self.assertEqual(events.count("leave_selection"), 1)
        self.assertEqual(events.count("enter_selection"), 2)
        self.assertEqual(events.count("craft"), 1)
        self.assertEqual(events.count("after_dismantle"), 1)
        self.assertEqual(task._record_step.call_count, 2)
        messages = [
            str(event[2]) for event in events
            if isinstance(event, tuple) and event[0] == "info"
        ]
        self.assertIn(
            "批量筛选提示无待分解N装，视为分解阶段完成（0件）", messages,
        )
        click_names = [
            event[1] for event in events
            if isinstance(event, tuple) and event[0] == "click"
        ]
        self.assertEqual(click_names.count("打开批量筛选面板"), 2)
        self.assertEqual(click_names.count("核对批量筛选选择"), 2)
        craft_clicks = [
            event for event in events
            if isinstance(event, tuple) and event[0] == "click"
            and event[1] == "进入装备制作列表"
        ]
        self.assertEqual(len(craft_clicks), 1)
        self.assertEqual(craft_clicks[0][2], bag.craft_entry)
        task.enter_craft_list.assert_not_called()
        task.return_to_tavern.assert_not_called()
        task._leave_selection_page.assert_called_once()
        task._fail.assert_not_called()
        task.log_completion.assert_called_once()

    def test_selection_leave_to_home_reopens_inventory_and_continues_craft(self):
        task, events, state, bag, counts = self._flow_fixture(
            rounds=1, pre_toast=True, post_count=3, leave_to_home=True,
        )
        self.assertIs(GearCraftFarmTask.run(task), True)
        self.assertEqual(events.count("open_inventory"), 2)
        self.assertEqual(events.count("leave_selection"), 1)
        self.assertEqual(events.count("craft"), 1)
        open_inventory_indices = [
            index for index, event in enumerate(events) if event == "open_inventory"
        ]
        craft_index = events.index("craft")
        self.assertLess(open_inventory_indices[0], craft_index)
        self.assertLess(open_inventory_indices[1], craft_index)
        self.assertTrue(any(
            len(call.args) > 1
            and call.args[1] == "退出选择页后已离开装备背包，安全回退重新打开装备背包"
            for call in task.info_set.call_args_list
        ))
        task.enter_craft_list.assert_not_called()
        task.return_to_tavern.assert_not_called()
        task._fail.assert_not_called()
        task.log_completion.assert_called_once()

    def test_craft_entry_retries_are_bounded_and_never_click_non_bag_screen(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        bag = self._bag()
        task._read_equipment = Mock(return_value=bag)
        task._wait_craft = Mock(return_value=None)
        task.operate_click = Mock(return_value=True)
        self.assertIsNone(task._enter_craft_from_bag(attempts=2))
        self.assertEqual(task.operate_click.call_count, 2)
        for call in task.operate_click.call_args_list:
            self.assertEqual(call.args, bag.craft_entry)

        task2 = object.__new__(GearCraftFarmTask)
        task2.info_set = Mock()
        task2._read_equipment = Mock(side_effect=[
            bag, SimpleNamespace(inventory=None, dismantle_entry=None, craft_entry=None),
        ])
        task2._wait_craft = Mock(return_value=None)
        task2.operate_click = Mock(return_value=True)
        self.assertIsNone(task2._enter_craft_from_bag(attempts=2))
        task2.operate_click.assert_called_once()

    def test_back_to_bag_over_backed_falls_back_to_open_inventory(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        bag = self._bag()
        detail = SimpleNamespace(kind="detail", back_point=(0.09, 0.046))
        task._read_craft = Mock(
            side_effect=[detail] + [SimpleNamespace(kind="unknown")] * 3
        )
        task._read_equipment = Mock(return_value=SimpleNamespace(
            inventory=None, dismantle_entry=None, craft_entry=None, selection_page=None,
        ))
        task._open_inventory = Mock(return_value=bag)
        task.operate_click = Mock(return_value=True)
        self.assertIs(task._back_to_equipment_bag(), bag)
        task.operate_click.assert_called_once()
        self.assertEqual(task.operate_click.call_args.args, (0.09, 0.046))
        task._open_inventory.assert_called_once_with()


class CraftSafetyRegressionTests(unittest.TestCase):
    def _task(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        return task

    def test_unverified_recipe_stops_before_even_the_max_click(self):
        task = self._task()
        task._open_craft_detail = Mock(return_value=craft_detail())
        task._open_craft_detail.return_value.target_verified = False
        task.operate_click = Mock()
        task._record_step = Mock()
        self.assertIsNone(task._craft_once("cycle"))
        task.operate_click.assert_not_called()
        task._record_step.assert_not_called()

    def test_max_requires_two_identical_changed_complete_readings(self):
        task = self._task()
        task._read_craft = Mock()
        picked = craft_detail(quantity=2000, owned=0, cost=6000,
                              materials=((404985, 6000), (98877, 6000)))
        noisy = craft_detail(quantity=2000, owned=0, cost=5999,
                             materials=((404985, 6000), (98877, 6000)))
        task._read_craft.side_effect = [picked, noisy, picked, picked]
        self.assertIs(task._wait_max_applied(craft_detail(), timeout=4.0), picked)
        self.assertEqual(task._read_craft.call_count, 4)

    def test_material_or_cost_change_alone_never_proves_max_applied(self):
        task = self._task()
        unchanged_qty = craft_detail(quantity=1, owned=0, cost=99,
                                     materials=((404985, 999), (98877, 999)))
        task._read_craft = Mock(return_value=unchanged_qty)
        self.assertIsNone(task._wait_max_applied(craft_detail(), timeout=0.02))
        self.assertGreater(task._read_craft.call_count, 0)

    def test_glued_materials_no_longer_block_max_confirmation(self):
        task = self._task()
        parsed = craft_screen_from_ocr("399360/600093192/6000")
        self.assertEqual("detail", parsed.kind)
        self.assertEqual(((399360, 6000), (93192, 6000)), parsed.materials)
        task._read_craft = Mock(return_value=parsed)
        self.assertIs(task._wait_max_applied(craft_detail(), timeout=1.0), parsed)

    def test_glued_insufficient_materials_still_allow_stable_max(self):
        task = self._task()
        parsed = craft_screen_from_ocr("100/600093192/6000")
        self.assertEqual(((100, 6000), (93192, 6000)), parsed.materials)
        self.assertLess(parsed.materials[0][0], parsed.materials[0][1])
        task._read_craft = Mock(return_value=parsed)
        self.assertIs(task._wait_max_applied(craft_detail(), timeout=1.0), parsed)

    def test_empty_ambiguous_materials_do_not_block_stable_max(self):
        task = self._task()
        parsed = craft_screen_from_ocr("999999999999/200020004000/6000")
        self.assertEqual((), parsed.materials)
        task._read_craft = Mock(return_value=parsed)
        self.assertIs(task._wait_max_applied(craft_detail(), timeout=1.0), parsed)

    def test_max_failure_summary_reports_quantity_owned_materials_and_button(self):
        task = self._task()
        unchanged = craft_detail(
            quantity=1, owned=0, enabled=False, cost=99,
            materials=((100, 6000), (93192, 6000)),
        )
        task._read_craft = Mock(return_value=unchanged)
        self.assertIsNone(task._wait_max_applied(craft_detail(), timeout=0.02))
        key, message = task.info_set.call_args.args
        self.assertEqual("制作核对", key)
        self.assertIn("数量=1", message)
        self.assertIn("拥有=0", message)
        self.assertIn("材料=((100, 6000), (93192, 6000))", message)
        self.assertIn("费用=99", message)
        self.assertIn("按钮状态=False", message)

    def test_wait_craft_finished_reports_no_reaction_without_waiting_full_timeout(self):
        task = self._task()
        stuck = craft_detail(
            quantity=2000, owned=2000, enabled=False, cost=6000,
            materials=((393360, 6000), (87192, 6000)),
        )
        task._read_craft = Mock(return_value=stuck)
        self.assertIsNone(task._wait_craft_finished(2000, 2000, timeout=180.0))
        self.assertEqual(task._read_craft.call_count, CRAFT_NO_REACTION_POLLS)
        key, message = task.info_set.call_args.args
        self.assertEqual("制作", key)
        self.assertIn("无反应", message)
        self.assertIn("拥有=2000", message)
        self.assertIn("材料=((393360, 6000), (87192, 6000))", message)
        self.assertIn("按钮状态=False", message)
        self.assertIn("保留pending", message)

    def test_confirmed_unsent_submission_retires_only_its_own_pending(self):
        with tempfile.TemporaryDirectory() as temp:
            run_history.set_default_store(
                run_history.RunHistoryStore(str(Path(temp) / "history.json"))
            )
            try:
                task = self._task()
                task._open_craft_detail = Mock(return_value=craft_detail())
                picked = craft_detail(quantity=2000, owned=0, cost=6000,
                                      materials=((404985, 6000), (98877, 6000)))
                task._wait_max_applied = Mock(return_value=picked)
                task._wait_craft_finished = Mock()
                task._record_step = GearCraftFarmTask._record_step.__get__(task)
                task.operate_click = Mock(side_effect=[None, InputTargetChanged("not sent")])
                self.assertIsNone(task._craft_once("cycle-unsent"))
                store = run_history.default_store()
                self.assertEqual({}, store.pending_stages(OWNER, CRAFT_STEP))
                retired = store._retired_stages[-1]
                self.assertEqual(CRAFT_STEP, retired["step"])
                self.assertEqual("pending", retired["record"]["state"])
                task._wait_craft_finished.assert_not_called()
            finally:
                run_history.set_default_store(None)

    def test_uncertain_delivery_keeps_pending_and_never_retries(self):
        class UncertainChanged(InputTargetChanged):
            input_not_dispatched = False

        with tempfile.TemporaryDirectory() as temp:
            run_history.set_default_store(
                run_history.RunHistoryStore(str(Path(temp) / "history.json"))
            )
            try:
                task = self._task()
                task._open_craft_detail = Mock(return_value=craft_detail())
                picked = craft_detail(quantity=2000, owned=0, cost=6000,
                                      materials=((404985, 6000), (98877, 6000)))
                task._wait_max_applied = Mock(return_value=picked)
                task._wait_craft_finished = Mock()
                task._record_step = GearCraftFarmTask._record_step.__get__(task)
                task.operate_click = Mock(side_effect=[None, UncertainChanged("unknown")])
                self.assertIsNone(task._craft_once("cycle-unknown"))
                store = run_history.default_store()
                pending = store.pending_stages(OWNER, CRAFT_STEP)
                self.assertIn(CRAFT_STEP, pending)
                self.assertEqual("cycle-unknown", pending[CRAFT_STEP]["scope"])
                self.assertEqual([], store._retired_stages)
                self.assertEqual(2, task.operate_click.call_count)
                task._wait_craft_finished.assert_not_called()
            finally:
                run_history.set_default_store(None)


class CraftListScrollTests(unittest.TestCase):
    @staticmethod
    def _list_screen(frame, point=(0.4072, 0.7363)):
        return SimpleNamespace(
            kind="list", frame=frame, first_n_recipe_point=point, target_verified=False,
        )

    @staticmethod
    def _frame(shade=10):
        return np.full((540, 960, 3), shade, dtype=np.uint8)

    def _scrolling_task(self):
        task = object.__new__(GearCraftFarmTask)
        task.info_set = Mock()
        task.sleep = Mock()
        state = {"screen": self._list_screen(self._frame(10))}
        events = []

        def scroll(*args, **kwargs):
            events.append("scroll")
            state["screen"] = state["after_scroll"].pop(0)

        task._read_craft = Mock(side_effect=lambda: state["screen"])
        task.scroll_client = Mock(side_effect=scroll)
        task.operate_click = Mock(side_effect=lambda *a, **k: events.append("click"))
        task._wait_craft = Mock(return_value=craft_detail())
        return task, state, events

    def test_recipe_click_waits_until_list_scrolls_and_settles_at_bottom(self):
        task, state, events = self._scrolling_task()
        moved = self._list_screen(self._frame(70))
        bottom = self._list_screen(self._frame(140), point=(0.42, 0.77))
        state["after_scroll"] = [moved, bottom, bottom, bottom]

        self.assertIs(task._open_craft_detail(), task._wait_craft.return_value)

        # Four wheel bursts: reach the bottom, then confirm two stable bursts
        # with no further movement before any recipe is clicked.
        self.assertEqual(events, ["scroll", "scroll", "scroll", "scroll", "click"])
        self.assertEqual(task.scroll_client.call_count, 4)
        for call in task.scroll_client.call_args_list:
            self.assertEqual(call.args, (SCROLL_POINT, -4))
            self.assertEqual(call.kwargs, {"count": 2, "after_sleep": 0.55})
        self.assertEqual(task.operate_click.call_args.args, (0.42, 0.77))
        self.assertTrue(task._wait_craft.call_args.args[0](
            SimpleNamespace(kind="detail", target_verified=True)))

    def test_list_that_keeps_moving_never_clicks_a_guessed_recipe(self):
        task, state, events = self._scrolling_task()
        state["after_scroll"] = [
            self._list_screen(self._frame(20 + i * 3)) for i in range(24)
        ]

        self.assertIsNone(task._open_craft_detail())

        self.assertEqual(events, ["scroll"] * 24)
        task.operate_click.assert_not_called()
        task._wait_craft.assert_not_called()

    def test_scroll_settle_ignores_inertia_and_requires_three_matching_readings(self):
        task, state, events = self._scrolling_task()
        frames = [10, 70, 140, 110, 140, 140, 140]
        task._read_craft = Mock(side_effect=[
            self._list_screen(self._frame(shade)) for shade in frames
        ])

        settled = task._craft_list_settled()

        self.assertEqual(settled.frame[0, 0, 0], 140)
        self.assertEqual(task._read_craft.call_count, len(frames))

    def test_list_changing_page_while_scrolling_never_clicks(self):
        task, state, events = self._scrolling_task()
        state["after_scroll"] = [SimpleNamespace(kind="detail", target_verified=False)]

        self.assertIsNone(task._open_craft_detail())

        self.assertEqual(events, ["scroll"])
        task.operate_click.assert_not_called()
        task._wait_craft.assert_not_called()


if __name__ == "__main__":
    unittest.main()
