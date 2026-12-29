import json
import unittest
from unittest.mock import Mock

import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.quick_hunt_plan import (
    PLAN_KEY,
    legacy_plan,
    load_book,
    preset_plans,
    select_steps,
    step,
    validate_plan,
)
from src.utils.home_confirmation import modal_panel_bbox


class QuickHuntPlanValidationTest(unittest.TestCase):
    def test_legacy_configuration_and_saved_plan_validation(self):
        for hunt in (False, True):
            for adventure in (False, True):
                config = {
                    "快速狩猎狩猎场": hunt,
                    "快速狩猎冒险航线": adventure,
                    "快速狩猎双倍策略": "强制双倍",
                    "快速狩猎资源倾向": "经验",
                }
                plan = legacy_plan(config)
                _, steps = select_steps(plan, {"金币": True, "经验": True})
                self.assertEqual(
                    (["hunt"] if hunt else []) + (["exp"] if adventure else []),
                    [s["target"] for s in steps],
                )
                _, steps = select_steps(plan, {"金币": False, "经验": False})
                self.assertEqual([step(mode="count")] if hunt else [], steps)
        plan = preset_plans()[0]
        plan["fallback"].append(step("gold"))
        with self.assertRaisesRegex(ValueError, "最后一步"):
            validate_plan(plan)
        for raw in ("{", '{"version": 2}', '{"version": 1, "active": 3, "plans": []}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                load_book({PLAN_KEY: raw})
        book = {"version": 1, "active": 0, "plans": preset_plans()[:2]}
        book["plans"][1]["rules"].insert(0, {"condition": "always", "steps": []})
        with self.assertRaisesRegex(ValueError, "方案 2.*规则 1.*最后"):
            load_book({PLAN_KEY: json.dumps(book)})
        book["plans"][1] = preset_plans()[1]
        book["plans"][1]["reserve"] = 10000
        with self.assertRaisesRegex(ValueError, "方案 2.*免费米饭.*付费米饭无需填写"):
            load_book({PLAN_KEY: json.dumps(book)})


class HomePopupRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.task = object.__new__(BaseBD2Task)
        self.task.info_set = Mock()
        self.task.log_info = Mock()
        self.task.operate_click = Mock()
        self.task.sleep = Mock()
        self.frame = np.full((540, 960, 3), 24, dtype=np.uint8)
        self.frame[130:420, 240:750] = 210
        self.assertIsNotNone(modal_panel_bbox(self.frame))

    def test_keeps_retrying_fixed_left_point_with_a_fresh_frame_after_interruption(self):
        self.task.operate_click.side_effect = [InputTargetChanged(), None]
        changed = self.frame.copy()
        changed[130:420, 240:750] = 180
        self.assertTrue(self.task.dismiss_home_modal_popup(self.frame))
        self.assertTrue(self.task.dismiss_home_modal_popup(changed))
        self.assertEqual(2, self.task.operate_click.call_count)
        for click in self.task.operate_click.call_args_list:
            self.assertEqual((.01, .5), click.args)
            self.assertEqual("主页弹窗关闭", click.kwargs["name"])
            self.assertEqual(.6, click.kwargs["after_sleep"])
            self.assertTrue(click.kwargs["require_fresh_target"])
        self.assertEqual(0, self.task._home_modal_retry.unchanged)
        self.assertIsNotNone(self.task._home_modal_retry.pending)


if __name__ == "__main__":
    unittest.main()
