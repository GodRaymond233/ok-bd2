import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.tasks.DailyTask import (
    GUILD_SIGN_IN_ENTRY_REFERENCE_POINT,
    GUILD_SIGNUP_SUCCESS_TEMPLATE,
    GUILD_SUCCESS_KEYWORDS,
    GUILD_TEMPLATE,
    MY_HOME_BACK_REFERENCE_POINT,
    DailyTask,
)
from src.tasks.map_trade.models import MatchResult
from tests.helpers import StageHistoryTestCase


class DailyTaskHelperTest(StageHistoryTestCase):
    def test_guild_entry_requires_home_and_a_matching_trigger(self):
        for at_home, matched, stayed, expected in (
            (False, True, True, []),
            (True, False, True, []),
            (True, True, False, [GUILD_SIGN_IN_ENTRY_REFERENCE_POINT]),
            (True, True, True, [GUILD_SIGN_IN_ENTRY_REFERENCE_POINT, (0.3, 0.3), (0.3, 0.3)]),
        ):
            with self.subTest(home=at_home, matched=matched, stayed=stayed):
                task = object.__new__(DailyTask)
                task.config = {"公会进入最大点击次数": 3}
                task.info_set = task.log_info = task.sleep = Mock()
                task.prepare_home = Mock(return_value=at_home)
                task.capture_frame = Mock(return_value=np.zeros((10, 10, 3), np.uint8))
                task._match_best = Mock(
                    return_value=(MatchResult(0.95, (2, 2), (2, 2)), GUILD_TEMPLATE)
                )
                task._passes = Mock(return_value=matched)
                task._frame_confirms_home = Mock(return_value=stayed)
                task._wait_loading_or_template_or_ocr = Mock(return_value=("none", False, ""))
                task._wait_for_template_or_ocr = Mock(return_value=(False, ""))
                task._wait_for_existing_guild_visit = Mock(return_value=False)
                task._return_home_from_guild = Mock(return_value=True)
                task._save_flow_diagnostic = Mock()
                clicks = []
                task._click_reference = task.operate_click = lambda x, y, **_: clicks.append((x, y))
                self.assertFalse(task.run_guild_sign_in())
                self.assertEqual(expected, clicks)
                if not at_home:
                    task.capture_frame.assert_not_called()

    def test_guild_success_needs_a_popup_or_unobscured_member_page(self):
        member = "公告事项 公会商店 进入公会联合战 公会成员 退出 请检查网络连接"
        for home, text, template, visited in (
            (True, "我的小屋 公会 抽抽乐", False, False),
            (False, "", True, False),
            (False, member, True, True),
            (False, member.replace("退出", "解散"), True, True),
            (False, member.replace("退出", "不要解散公会"), True, False),
            (False, member.replace("退出", "解散 是否解散公会 确定"), True, False),
            (False, member + " 解散", True, False),
            (False, member + " 确认", True, False),
            (False, "搜索公会 公会商店 公告事项 申请加入", True, False),
        ):
            with self.subTest(home=home, text=text):
                task = object.__new__(DailyTask)
                task.config = {"loading 出现等待秒数": 0.5}
                task.capture_frame = Mock(return_value=object())
                task.info_set = task.sleep = task.log_info = Mock()
                task._ocr_text = Mock(return_value=text)
                task._read_home_confirmation_signals = Mock(return_value=(home, 3, 255.0, "抽抽乐"))
                task._match = lambda _, spec: MatchResult(
                    0.771 if spec is GUILD_SIGNUP_SUCCESS_TEMPLATE else -1,
                    (0, 0),
                    (1, 1),
                    pixel_score=0.771,
                )
                with patch("src.tasks.task_vision_mixin.monotonic", side_effect=[0.0, 0.1, 10.0]):
                    state, hit, _ = task._wait_loading_or_template_or_ocr(
                        "公会签到",
                        GUILD_SIGNUP_SUCCESS_TEMPLATE,
                        GUILD_SUCCESS_KEYWORDS,
                        name="guild_sign_in_early",
                        reject_template_on_home=True,
                    )
                self.assertEqual(("target", True) if template else ("none", False), (state, hit))
                task._ocr_labels = Mock(return_value=text.split())
                with patch("src.tasks.DailyTask.monotonic", side_effect=[0, 0, 4]):
                    self.assertEqual(visited, task._wait_for_existing_guild_visit())

    def test_guild_return_retries_only_from_a_recognized_guild_page(self):
        for keywords, backs in (("", 0), ("公告事项 进入公会联合战 公会商店", 3)):
            with self.subTest(keywords=keywords):
                task = object.__new__(DailyTask)
                task.config = {}
                task.capture_frame = Mock(return_value=object())
                task.info_set = task.log_info = task.sleep = Mock()
                task._frame_confirms_home = Mock(return_value=False)
                task._ocr_text = Mock(return_value=keywords)
                task.prepare_home = Mock(side_effect=[False, False, True])
                task._click_reference = Mock()
                task._return_home_from_guild()
                self.assertEqual(
                    [(100, 50)] * backs, [c.args for c in task._click_reference.call_args_list]
                )

    def test_my_home_sign_in_recovers_from_template_miss_with_header_ocr(self):
        from unittest.mock import patch

        from src.tasks.map_trade.models import MatchResult
        from tests.helpers import FakeClock

        for title, expected in (("我的小屋", True), ("其他页面", False)):
            with self.subTest(title=title):
                clock = FakeClock()
                task = object.__new__(DailyTask)
                task.config = {"小屋页面等待秒数": 0.8}
                task.log_info = lambda *_args, **_kwargs: None
                task._status_set = lambda *_args, **_kwargs: None
                task._sleep_after_recognition = lambda: None
                task.sleep = clock.sleep
                task.capture_frame = lambda: np.zeros((1080, 1920, 3), dtype=np.uint8)
                task._wait_loading_or_template = lambda *_args, **_kwargs: ("none", False)
                task._match = lambda *_args, **_kwargs: MatchResult(-1.0, (0, 0), (0, 0))
                task._passes = lambda *_args, **_kwargs: False
                task.prepare_home = lambda *_args, **_kwargs: True
                task._frame_confirms_home = lambda *_args, **_kwargs: False
                clicks = []
                task._click_reference = lambda x, y, **_kwargs: clicks.append((x, y))
                ocr_calls = []

                def ocr_text(_frame, _name, **kwargs):
                    ocr_calls.append(kwargs)
                    return title

                task._shared_vision = lambda: SimpleNamespace(ocr_text=ocr_text)

                with patch("src.tasks.DailyTask.monotonic", clock):
                    self.assertIs(expected, DailyTask.run_my_home_sign_in(task))
                # 小屋的返回条比自己更宽，箭头在参考 (172,48)；
                # 旧值 (100,50) 点在返回条左侧空白上，实机点不动。
                self.assertEqual(
                    [(166, 158), MY_HOME_BACK_REFERENCE_POINT] if expected else [(166, 158)], clicks
                )
                self.assertEqual(1 if expected else 3, len(ocr_calls))
                self.assertEqual((0.11, 0.01, 0.25, 0.10), ocr_calls[0]["relative_roi"])

    def test_stop_preserves_done_substep_for_incomplete_resume(self):
        from ok.task.exceptions import TaskDisabledException

        from src.tasks import run_history

        task = object.__new__(DailyTask)
        task.config = {"_仅执行未完成步骤": True}
        task.info_set = Mock()
        task.log_info = Mock()
        task.log_error = Mock()
        task.log_completion = Mock()
        task.recover_daily_home = Mock(return_value=True)
        task.run_guild_sign_in = Mock(return_value=True)
        task.run_my_home_sign_in = Mock(side_effect=TaskDisabledException())
        with self.assertRaises(TaskDisabledException):
            task.run()
        self.assertEqual("done", run_history.read_stage(task, "公会签到")["state"])
        task.recover_daily_home.return_value = False
        self.assertFalse(task.run())
        task.run_guild_sign_in.assert_called_once()
        task.recover_daily_home.return_value = True
        task.run_my_home_sign_in = Mock(return_value=True)
        self.assertTrue(task.run())
        task.run_guild_sign_in.assert_called_once()

    def test_daily_completion_keeps_cycle_across_refresh(self):
        from datetime import datetime

        from src.tasks import run_history, scheduler

        before = datetime(2026, 10, 20, 3, 59, tzinfo=run_history.BEIJING_TZ).timestamp()
        after = before + 120
        clock = [before]
        task = object.__new__(DailyTask)
        task.name = "公会、小屋"
        task.config = {"_仅执行未完成步骤": True, "执行小屋签到": True}
        task.info = {}
        task.info_set = lambda key, value: task.info.__setitem__(key, value)
        task.info_snapshot = lambda: dict(task.info)
        task.log_info = task.log_completion = Mock()
        task.recover_daily_home = Mock(return_value=True)
        task.run_guild_sign_in = Mock(return_value=True)
        task.run_my_home_sign_in = Mock(side_effect=lambda: clock.__setitem__(0, after) or True)
        schedule = scheduler.TaskScheduleStore(str(self.history.path) + ".schedule")
        with patch("time.time", side_effect=lambda: clock[0]):
            self.assertTrue(task.run())
            self.history.record_task_done(task, started=before, ok=True)
            schedule.delay_after_record(task.name, True, self.history)
            self.assertFalse(self.history.is_completed_today(task.name))
            self.assertTrue(schedule.is_due(task.name, scope=run_history.configuration_scope(task)))
            self.assertTrue(task.run())
            self.history.record_task_done(task, started=after, ok=True)
            self.assertTrue(self.history.is_completed_today(task.name))
        self.assertEqual(2, task.run_guild_sign_in.call_count)


if __name__ == "__main__":
    unittest.main()
