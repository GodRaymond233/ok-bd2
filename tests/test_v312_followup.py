import unittest
from unittest.mock import Mock, patch

from src.tasks.ActivityDailyTask import ActivityDailyTask
from src.tasks.map_trade.models import NavigationResult, ScreenState
from src.tasks.MapTradeTask import MapTradeTask
from src.utils.activity_screen import QUICK_BUTTON_BOUNDS, QUICK_BUTTON_TEXT_BOUNDS
from tests import test_equipment_and_activity_daily as activity
from tests import test_home_and_modals as home


class QuickButtonTest(unittest.TestCase):
    def test_noisy_label_keeps_brightness_and_uniqueness_gates(self):
        for labels, fill, expected in (
            ([("快速战斗", .58, .92)], 200, True), ([("4快速战斗", .675, .92)], 200, True),
            ([("快速战斗", .58, .92)], 100, False), ([("快速战斗", .58, .92)], 140, None),
            ([("快速战斗", .69, .92)], 200, None), ([("快速战斗结果页", .58, .92)], 200, None),
            ([("战斗", .58, .92)], 200, None),
            ([("快速战斗", .55, .92), ("快速战斗5", .62, .92)], 200, None),
        ):
            with self.subTest(labels=labels, fill=fill):
                button = activity.activity_screen(labels, fill).quick_button()
                self.assertEqual(expected, button and button[0])

    def quick_stage(self, reads):
        """reads: per frame (stage number, text found by the text-only region)."""
        task = object.__new__(ActivityDailyTask)
        task.info, clock, frames = {}, home.FakeClock(), iter(reads)
        task.info_set, task.sleep = task.info.__setitem__, clock.sleep
        regions = []

        def read():
            stage, text = next(frames, reads[-1])
            view = activity.activity_battle(activity.CHALLENGE, stage, 5)
            view.frame[:] = 200
            view.found = text
            return view

        def region(view, bounds, name, threshold=.55):
            regions.append((bounds, threshold))
            found = view.found if bounds == QUICK_BUTTON_TEXT_BOUNDS else ""
            boxes = activity.activity_screen([(found, .60, .92)] if found else [], 200)
            return boxes

        task._read_activity, task._region = read, region
        with patch("src.tasks.ActivityDailyTask.monotonic", clock):
            return task._quick_stage((activity.CHALLENGE, 10)), task.info, regions

    def test_text_region_confirms_two_frames_and_leaves_no_stale_note(self):
        result, info, regions = self.quick_stage([(9, ""), (10, ""), (10, "快速战斗")])
        self.assertTrue(result[1][0])
        self.assertNotIn("活动速战复核", info)
        self.assertEqual({(QUICK_BUTTON_BOUNDS, .55), (QUICK_BUTTON_TEXT_BOUNDS, .45)},
                         set(regions))

    def test_unread_button_and_wrong_page_report_once_after_timeout(self):
        for reads, reason in (([(10, "")], "按钮未读出"), ([(9, "快速战斗")], "关卡页=")):
            result, info, _ = self.quick_stage(reads)
            self.assertIsNone(result)
            self.assertIn(reason, info["活动速战复核"])


class FailureReasonTest(unittest.TestCase):
    def run_phase(self, action, warning=""):
        task = object.__new__(MapTradeTask)
        task.config, task.info = {}, {"Warning": warning}
        task.info_set, task.log_info = task.info.__setitem__, Mock()
        task.log_warning = lambda text: task.info_set("Warning", text)
        task._save_diagnostic = Mock()
        home_result = NavigationResult(True, ScreenState.HOME)
        self.assertFalse(task._run_phases(
            Mock(), (("卖", "卖", lambda: action(task)),), return_home=lambda: home_result))
        return task.info

    def test_banner_shows_the_reason_the_phase_reported(self):
        from src.ui.failure_alert import failure_detail

        info = self.run_phase(lambda task: task.log_warning("卖：特效药不足"))
        self.assertEqual("卖", info["失败"])
        self.assertIn("停止后续阶段", info["Warning"])
        self.assertEqual("卖：特效药不足", failure_detail({"info": info}))

    def test_an_older_warning_is_not_reported_as_the_reason(self):
        from src.ui.failure_alert import failure_detail

        info = self.run_phase(lambda task: False, warning="买：旧警告")
        self.assertEqual("-", info["失败原因"])
        self.assertEqual("卖", failure_detail({"info": info}))
        self.assertEqual("卖", failure_detail({"info": {"失败": "卖"}}))
