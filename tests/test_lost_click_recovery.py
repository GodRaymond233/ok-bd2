import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.interaction.BD2Interaction import InputTargetChanged
from tests import test_equipment_and_activity_daily as activity


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ActivityTest(unittest.TestCase):
    def navigate(self, waits):
        clock, point = Clock(), (.05, .05)
        task = activity.ActivityDailyTask.__new__(activity.ActivityDailyTask)
        task.info_set, task.sleep = Mock(), clock.sleep
        pages = [SimpleNamespace(loading=False, name=name) for name in ("list", "menu")]
        landed = []
        waits = iter(waits)

        def click(*_args, **_kwargs):
            wait = next(waits, None)
            if wait is None:
                landed.append(clock.now)
                return
            clock.sleep(wait)
            raise InputTargetChanged("user pointer input")

        task.operate_click = Mock(side_effect=click)
        task._read_activity = lambda: pages[bool(landed)]
        with patch("src.tasks.ActivityDailyTask.monotonic", clock):
            view = task._navigate_activity(
                pages[0], lambda v: v.name == "menu",
                lambda v: point if v.name == "list" else None, "返回活动菜单")
        return view, task.operate_click.call_count

    def test_unsent_clicks_do_not_use_up_the_first_click_budget(self):
        view, clicks = self.navigate([4.0, 4.0, 4.0])
        self.assertEqual("menu", view.name)
        self.assertEqual(4, clicks)

    def test_repeated_interruption_still_ends_after_the_shared_retry_limit(self):
        with self.assertRaises(InputTargetChanged):
            self.navigate([.3] * 20)

    def test_interrupted_result_close_still_reaches_the_ap_check(self):
        clock = Clock()
        task = activity.ActivityDailyTask.__new__(activity.ActivityDailyTask)
        task.info_set, task.sleep = Mock(), clock.sleep
        reward = activity.activity_battle("挑战战斗", 15, 0, reward=True)
        done = activity.activity_battle("挑战战斗", 15, 0)
        closed = []
        task._input_wait_seconds = 0.0

        def click(*_args, **_kwargs):
            clock.sleep(8.0)
            task._input_wait_seconds += 8.0
            if task.operate_click.call_count <= 2:
                raise InputTargetChanged("user pointer input")
            closed.append(True)

        task.operate_click = Mock(side_effect=click)
        task._read_activity = lambda: done if closed else reward
        evidence = {"mode": "挑战战斗", "before": 5, "capacity": 5, "amount": 5}
        with patch("src.tasks.ActivityDailyTask.monotonic", clock):
            self.assertTrue(task._confirm_spend(evidence))
        self.assertEqual(3, task.operate_click.call_count)

    def test_failed_menu_list_and_ap_checks_are_reported_apart(self):
        view = activity.activity_battle("挑战战斗", 10, 5)
        for menu, page, ap, text in ((None, None, (5, 5), "未能退出活动战斗列表"),
                                     (object(), None, (5, 5), "未能打开普通战斗列表"),
                                     (object(), view, (4, 5), "活动AP发生变化")):
            with self.subTest(text=text), activity.isolated_stage_history():
                task = activity.ActivityDailyTask.__new__(activity.ActivityDailyTask)
                task.config, task.info_set, task.name = {}, Mock(), "每日活动"
                task._submission_window = Mock(return_value=None)
                task._stop = Mock(return_value=False)
                task._read_activity = Mock(return_value=view)
                task._open_menu = task._back_to_menu = Mock(side_effect=[object(), menu])
                task._open_mode = Mock(side_effect=[view, page])
                task._select_stage = Mock(return_value=None)
                task._ap = Mock(side_effect=[(5, 5), (5, 5), ap])
                self.assertFalse(task._run_activity())
                self.assertIn(text, task._stop.call_args.args[0])
