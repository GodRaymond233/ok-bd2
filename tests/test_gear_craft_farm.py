from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
from ok.task.exceptions import TaskDisabledException

from src.tasks import run_history
from src.tasks.EquipmentDailyTask import EquipmentDailyTask
from src.tasks.gear_craft_vision import CraftScreen
from src.tasks.GearCraftFarmTask import CLEAR, OWNER, PREVIEW, STEP, GearCraftFarmTask
from tests.helpers import FakeClock, StageHistoryTestCase


def page(kind, *, count=1, level=5, name="佣兵剑", enabled=True, gold=6000000,
         tonic=8500, material=9000, price=135, made=1, total=None):
    frame = np.zeros((720, 1280, 3), np.uint8)
    labels = [("装备制作", .18, .046), ("N", .125, .095), (name, .18, .095),
              (str(gold), .81, .052), (str(tonic), .91, .052),
              (f"{material}/3", .14, .74), (f"{material + 10}/3", .20, .74)]
    if kind == "detail":
        labels.append(("强化设置", .59, .937))
        frame[650:705, 690:820] = 220
    elif kind == "settings":
        labels += [("强化设置", .36, .235), (f"总计{total or count}件装备，", .39, .272),
                   ("自动分解", .35, .655), ("装备制作数量", .355, .532),
                   (str(level), .315, .345), (str(count), .322, .561), (str(price), .34, .597),
                   ("取消", .455, .768), ("强化", .544, .768)]
        cv2.circle(frame, (872 if enabled else 856, 472), 7, (240, 240, 240), -1)
        frame[537:569, 645:747] = 220
    else:
        labels += [("强化结果", .5, .25), (f"尝试强化所选{count}个装备中的{count}个", .5, .33),
                   (f"已分解共{count}个装备中，已达到目标强化值的{made}个装备", .5, .4),
                   ("确认", .5, .745)]
    boxes = [SimpleNamespace(name=text, x=x*1280-8, y=y*720-6, width=16, height=12)
             for text, x, y in labels]
    return CraftScreen(frame, boxes)


class GearCraftTest(StageHistoryTestCase):
    def setUp(self):
        super().setUp()
        self.clock = FakeClock()
        self.enterContext(patch("src.tasks.GearCraftFarmTask.monotonic", self.clock))
        self.task = GearCraftFarmTask(MagicMock(), MagicMock())
        self.task.config = dict(self.task.default_config)
        self.task._fail = Mock(return_value=False)
        self.task.sleep = self.clock.sleep
        self.task.info_set = Mock()
        self.task._leave_craft = Mock(return_value=True)
        self.task.operate_click = Mock(return_value=True)
        self.settings = page("settings")
        self.detail = page("detail")
        self.result = page("result", gold=5999865, tonic=8497)
        self.after = page("detail", material=8997)

    def test_quote_requires_recipe_switch_count_price_stock_and_active_button(self):
        quote = self.settings.settings()
        self.assertTrue(quote.affordable(5, 1, 135, 5999865))
        for changes in (dict(quote=134), dict(total=2), dict(level=4), dict(tonic=2),
                        dict(count=2), dict(gold=5999999), dict(materials=(100, 2))):
            with self.subTest(changes=changes):
                self.assertFalse(replace(quote, **changes).affordable(5, 1, 135, 5999865))
        self.assertFalse(quote.affordable(5, 1, 134, 0))
        self.assertIsNone(page("settings", enabled=False).settings())
        self.assertIsNone(page("settings", name="佣兵手杖").settings())
        self.settings.frame[537:569, 645:747] = 30
        self.assertIsNone(self.settings.settings())

    def test_preview_adjusts_and_cancels_one_stable_batch(self):
        self.task.config.update({"制作件数": 2000, "强化金币上限": 270000})
        target = page("settings", count=2000, price=270000)
        self.task._read_craft = Mock(side_effect=[
            self.detail, *[page("settings", enabled=False)] * 2,
            *[page("settings", level=1)] * 2, *[page("settings", level=6)] * 2,
            self.settings, self.settings, target, target, target, target, self.detail, self.detail,
        ])
        self.assertTrue(self.task.run())
        actions = [c.kwargs["name"] for c in self.task.operate_click.call_args_list]
        self.assertNotIn(STEP, actions)
        self.assertEqual(actions[-1], "取消强化设置")
        self.assertFalse(self.history.stage(OWNER, STEP))

    def test_mismatched_frames_never_submit(self):
        self.task.config[PREVIEW] = False
        other = page("settings", price=130)
        self.task._read_craft = Mock(side_effect=[self.detail, *[other, self.settings] * 40])
        self.assertFalse(self.task.run())
        self.task.operate_click.assert_called_once()
        self.assertFalse(self.history.stage(OWNER, STEP))

    def test_result_is_saved_before_close_and_both_materials_must_reconcile(self):
        self.task.config[PREVIEW] = False
        frames = iter([self.detail, *[self.settings] * 4, self.result, self.result])
        self.task._read_craft = Mock(side_effect=lambda: next(frames, self.detail))
        self.assertFalse(self.task.run())
        record = self.history.stage(OWNER, STEP)
        self.assertEqual("pending", record["state"])
        self.assertEqual(5999865, record["evidence"]["gold_after"])
        self.after.frame.fill(0)
        self.task._read_craft = Mock(return_value=self.after)
        self.assertTrue(self.task.run())
        self.assertEqual("done", self.history.stage(OWNER, STEP)["state"])
        self.assertEqual(["打开强化设置", STEP, "关闭已核对的强化结果"],
                         [call.kwargs["name"] for call in self.task.operate_click.call_args_list])

    def test_submitted_batch_reconciles_once_after_restart_and_retries_only_exit(self):
        self.task.config[PREVIEW] = False
        self.task._read_craft = Mock(side_effect=[self.detail, *[self.settings] * 4])

        def click(*_, name, **options):
            if name == STEP:
                self.assertTrue(options["require_fresh_target"])
                self.assertEqual("pending", self.history.stage(OWNER, STEP)["state"])
                raise TaskDisabledException()

        self.task.operate_click.side_effect = click
        with self.assertRaises(TaskDisabledException):
            self.task.run()
        self.assertFalse(self.task.waits_for_login)
        self.assertFalse(EquipmentDailyTask.__new__(EquipmentDailyTask).waits_for_login)
        self.task.config["制作件数"] = 20
        self.task.operate_click.reset_mock()
        for wrong in (page("result", gold=5999865, tonic=8497, name="佣兵手杖"),
                      page("result", gold=5999865, tonic=8497, made=0),
                      page("result", gold=5999865), page("result", tonic=8497)):
            self.task._read_craft = Mock(return_value=wrong)
            self.assertFalse(self.task.run())
            self.assertEqual("pending", self.history.stage(OWNER, STEP)["state"])
        self.task.operate_click.assert_not_called()
        self.task._read_craft = Mock(side_effect=[self.result, self.result, self.after, self.after])
        self.task._leave_craft.side_effect = [False, True]
        self.assertFalse(self.task.run())
        self.assertTrue(self.task.run())
        self.task.operate_click.assert_called_once()
        self.assertEqual(self.task.operate_click.call_args.kwargs["name"], "关闭已核对的强化结果")
        self.assertTrue(self.history.stage(OWNER, STEP)["evidence"]["returned"])

    def test_unsent_input_retires_only_its_own_record_and_manual_review_needs_code(self):
        for error in (TaskDisabledException(), TimeoutError()):
            error.input_not_dispatched = True
            self.task.operate_click.side_effect = error
            with self.assertRaises(type(error)):
                self.task._submit(self.history, self.settings, self.settings.settings())
            self.assertFalse(self.history.stage(OWNER, STEP))
        self.task.operate_click.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.task._submit(self.history, self.settings, self.settings.settings())
        self.task.config[CLEAR] = "wrong"
        self.assertFalse(self.task.run())
        self.task.config[CLEAR] = self.history.stage(OWNER, STEP)["scope"]
        self.assertFalse(self.task.run())
        self.assertFalse(run_history.read_stage(self.task, STEP))
        self.assertEqual(self.task.operate_click.call_count, 3)
