import json
import threading
import unittest
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok.task.exceptions import CaptureException
from pywintypes import error as WindowsError

from src.compat.executor_cleanup import _execute, _finish_task
from src.interaction.BD2Interaction import InputTargetChanged
from src.scene.BD2Scene import BD2Scene
from src.tasks.BaseBD2Task import FrameContextUnstable, GameFrameUnavailable, HomeModalStuck
from src.tasks.DailyBatchTask import RUN_MODE_INCOMPLETE, DailyBatchTask
from src.tasks.DailySettlementTask import DailySettlementTask
from src.tasks.DailyTask import DailyTask
from src.tasks.login_gate import defer_until_login
from src.tasks.trigger.AutoLoginTask import (
    BROWNDUSTX_TEMPLATE,
    TOUCH_TO_START_TEMPLATE,
    AutoLoginTask,
    MatchResult,
    title_boot_screen,
)
from tests.helpers.modal_glyph import draw_close_glyph


class AutoLoginTest(unittest.TestCase):
    def _task(self):
        executor = SimpleNamespace(scene=None, get_task_by_class=lambda _: None)
        task = AutoLoginTask(executor, SimpleNamespace())
        task.config = dict(task.default_config)
        task.info_set = Mock()
        task.log_info = Mock()
        task.log_warning = Mock()
        task.sleep = Mock()
        task._save_flow_diagnostic = Mock()
        task._sleep_after_recognition = Mock()
        task._read_home_confirmation_signals = lambda *_: (False, 0, 0, "")
        task._match = lambda *_: MatchResult(-1.0, (0, 0), (0, 0))
        task.ocr = lambda **_: []
        task.capture_frame = Mock(return_value=np.zeros((108, 192, 3), np.uint8))
        task.operate_click = Mock()
        task._title_on_screen = Mock(return_value=False)
        return task

    def test_window_instability_preserves_the_switch_and_unknown_errors_propagate(self):
        unsent_timeout = TimeoutError("锁屏，未发送")
        unsent_timeout.input_not_dispatched = True
        for error in (FrameContextUnstable("拖窗"), InputTargetChanged("窗口变化"), unsent_timeout):
            with self.subTest(error=error):
                task = self._task()
                task._enabled = True
                task._state = "clearing"
                task._touch_candidate = (.7, .65)
                task._home_bright_since = 1
                task.capture_frame.side_effect = error
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=100):
                    self.assertFalse(task.run())
                self.assertTrue(task.enabled)
                self.assertTrue(task.config["_enabled"])
                self.assertEqual("clearing", task._state)
                self.assertIsNone(task._touch_candidate)
                self.assertIsNone(task._home_bright_since)
                self.assertEqual(102, task._login_retry_not_before)
                task.capture_frame.reset_mock()
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=101):
                    task.run()
                task.capture_frame.assert_not_called()
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=161):
                    task.run()
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=164):
                    task.run()
                task._save_flow_diagnostic.assert_called_once_with("auto_login_window_unstable")
                task.log_warning.assert_called_once()
        for error in (ValueError("unknown"), TimeoutError("unclassified"),
                      WindowsError(5, "window", "denied")):
            task = self._task()
            task.dismiss_home_announcement = Mock(side_effect=error)
            with self.subTest(error=error), self.assertRaises(type(error)):
                task.run()
        task = self._task()
        task.capture_frame.side_effect = RuntimeError("unknown capture bug")
        with self.assertRaisesRegex(RuntimeError, "unknown capture bug"):
            task.run()
        for error in (CaptureException("capture lost"), GameFrameUnavailable("no frame"),
                      WindowsError(1400, "window", "gone")):
            task = self._task()
            task.capture_frame.side_effect = error
            task.run()
            self.assertIn(call("阶段", "等待游戏启动"), task.info_set.call_args_list)

    def test_unsent_login_and_download_clicks_are_reobserved_after_backoff(self):
        for download in (False, True):
            with self.subTest(download=download):
                task = self._task()
                if download:
                    task._find_update_download_button = Mock(return_value=SimpleNamespace(
                        x=80, y=60, width=6, height=4,
                    ))
                else:
                    task._match = lambda _, spec: MatchResult(
                        1. if spec is TOUCH_TO_START_TEMPLATE else -1., (0, 0), (1, 1),
                    )
                task.operate_click.side_effect = [InputTargetChanged("未发送"), None]
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=100):
                    task.run()
                self.assertEqual(1, task.operate_click.call_count)
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=103):
                    task.run()
                self.assertEqual(2, task.capture_frame.call_count)
                self.assertEqual(2, task.operate_click.call_count)
                self.assertEqual("downloading" if download else "waiting_loading", task._state)
                self.assertIsNone(task._return_home_wait_since)
                self.assertEqual(0, task._return_home_attempts)

    def test_complete_window_changes_reset_each_login_state_but_dropouts_do_not(self):
        for state in ("clearing", "waiting_loading", "modal_stuck", "waiting", "done"):
            with self.subTest(state=state):
                task = self._task()
                task._state = state
                task._enabled = True
                task.trigger_interval = 0
                window = SimpleNamespace(pid=1, hwnd=2)
                task.executor.device_manager = SimpleNamespace(hwnd_window=window)
                task._sync_session_window()
                self.assertEqual((1, 2), task._session_window)
                task._return_home_wait_since = 10
                task._auto_return_home_cooldown_until = 999
                task._known_popup_attempts = {"old": 4}
                task._login_retry_not_before = 99999999999
                window.hwnd = 0
                task._sync_session_window()
                self.assertEqual(state, task._state)
                self.assertEqual(state != "done", bool(task.login_pending))
                window.pid, window.hwnd = 3, 4
                self.assertTrue(task.should_trigger())
                self.assertEqual("waiting", task._state)
                self.assertEqual((3, 4), task._session_window)
                self.assertIsNone(task._return_home_wait_since)
                self.assertEqual(0, task._auto_return_home_cooldown_until)
                self.assertEqual({}, task._known_popup_attempts)
                self.assertEqual(0, task._login_retry_not_before)
        task = self._task()
        task._state, task._enabled, task._return_home_attempts = "clearing", False, 3
        task.ensure_capture = Mock()
        task.executor.interaction = SimpleNamespace(on_run=Mock())
        task.executor.enqueue_onetime_task = Mock()
        task.enable()
        self.assertEqual("waiting", task._state)
        self.assertEqual(0, task._return_home_attempts)

    def test_title_requires_both_signals_in_their_regions_across_resolutions(self):
        directory = Path(__file__).parent / "fixtures" / "auto_login"
        cases = json.loads((directory / "title_screens.json").read_text(encoding="utf-8"))["cases"]
        for case in cases:
            with self.subTest(fixture=case["image"]):
                frame = cv2.imread(str(directory / case["image"]))
                self.assertIsNotNone(frame)
                boxes = [SimpleNamespace(**box) for box in case["ocr"]]
                self.assertTrue(title_boot_screen(frame, boxes))
        for width, height in ((1280, 720), (1440, 810), (1600, 900), (1920, 1080), (2560, 1440)):
            frame = np.zeros((height, width, 3), np.uint8)
            version = SimpleNamespace(name="v2.40.16(FHD)", x=.14 * width, y=.04 * height,
                                      width=.15 * width, height=.03 * height)
            logo = SimpleNamespace(name="BROWN DUST II", x=.60 * width, y=.30 * height,
                                   width=.24 * width, height=.10 * height)
            for boxes, expected in (([version, logo], True), ([version], False),
                                    ([logo], False), ([], False)):
                with self.subTest(size=(width, height), expected=expected):
                    self.assertEqual(expected, title_boot_screen(frame, boxes))
            logo.y = .8 * height
            self.assertFalse(title_boot_screen(frame, [version, logo]))
            logo.y, version.y = .3 * height, .8 * height
            self.assertFalse(title_boot_screen(frame, [version, logo]))

    def test_title_bypasses_stale_modals_and_never_returns_home_during_fade(self):
        for state, elapsed, expected in (("clearing", 20, "waiting"),
                                        ("modal_stuck", 20, "waiting"),
                                        ("waiting_loading", 2, "waiting_loading"),
                                        ("waiting_loading", 10, "waiting_loading")):
            with self.subTest(state=state, elapsed=elapsed):
                task = self._task()
                task._state = state
                task._login_clicked_at = 100 - elapsed
                task._title_on_screen.return_value = True
                task._retry_title_prompt = Mock(return_value=False)
                task._wait_browndustx_then_login = Mock(return_value=False)
                task.dismiss_home_announcement = Mock(return_value=True)
                task.auto_return_main_home = Mock()
                with patch("src.tasks.trigger.AutoLoginTask.monotonic", return_value=100):
                    task.run()
                self.assertEqual(expected, task._state)
                task.dismiss_home_announcement.assert_not_called()
                task.auto_return_main_home.assert_not_called()
        task = self._task()
        task._return_home_wait_since = 1
        task.auto_return_main_home = Mock()
        with patch("src.tasks.trigger.AutoLoginTask.title_boot_screen", return_value=True):
            task.run()
        self.assertIsNone(task._return_home_wait_since)
        task.auto_return_main_home.assert_not_called()

    def test_age_notice_waits_for_manual_input_once_then_resumes_login(self):
        task = self._task()
        task._enabled = True
        task._state = "waiting_loading"
        task._login_clicked_at = monotonic() - 301
        task._touch_candidate = (.72, .65)
        task.dismiss_home_announcement = Mock(return_value=False)
        task.mark_logged_in = Mock()
        modal = np.zeros((720, 1280, 3), np.uint8)
        modal[284:311, 480:770] = 255
        clear = np.zeros_like(modal)
        task.capture_frame.return_value = modal
        notice = [SimpleNamespace(name=t) for t in ("请输入您的出生", "日期。", "仅用于年龄验证")]
        task.ocr = Mock(return_value=notice)
        task.run()
        self.assertIn(call("阶段", "等待手动确认年龄"), task.info_set.call_args_list)
        self.assertFalse(task.ocr.call_args.kwargs["frame"].any())
        task.ocr.return_value = []
        for _ in range(3):
            task.run()
        task.capture_frame.return_value = clear
        task.run()
        task.capture_frame.return_value = modal
        task.ocr.return_value = notice
        task.run()
        task.log_warning.assert_called_once()
        self.assertTrue(task.log_warning.call_args.kwargs["notify"])
        self.assertIn("手动填写出生日期", task.log_warning.call_args.args[0])
        self.assertTrue(task.login_pending)
        self.assertIsNone(task._touch_candidate)
        task._save_flow_diagnostic.assert_not_called()
        task.dismiss_home_announcement.assert_not_called()
        task.operate_click.assert_not_called()

        task.capture_frame.return_value = clear
        task._read_home_confirmation_signals = lambda *_: (True, 2, 250, "抽抽乐")
        with patch("src.tasks.trigger.AutoLoginTask.monotonic") as clock:
            for now in (400, 401, 405):
                clock.return_value = now
                task.run()
        task.mark_logged_in.assert_called_once()
        self.assertFalse(task.login_pending)

    def test_age_notice_requires_specific_instructions(self):
        task = self._task()
        task.capture_frame.return_value[:] = 220
        task._match = lambda _, spec: MatchResult(
            1. if spec is TOUCH_TO_START_TEMPLATE else -1., (0, 0), (1, 1),
        )
        task.ocr = Mock(return_value=[SimpleNamespace(name="请输入您的出生日期")])
        task.run()
        task.log_warning.assert_not_called()
        task.operate_click.assert_called_once()

    def test_update_download_requires_context_and_a_paired_button(self):
        boxes = [
            SimpleNamespace(name=name, x=x, y=y, width=w, height=h, confidence=1.0)
            for name, x, y, w, h in (
                ("下载", 930, 300, 65, 38),
                ("将下载游戏所需数据。", 850, 360, 200, 30),
                ("下载容量", 680, 560, 90, 30),
                ("可用空间 224,592 MB", 825, 680, 270, 34),
                ("取消", 850, 755, 50, 32),
                ("下载", 1025, 755, 48, 32),
            )
        ]
        for indices, state, clicks in (
            (range(6), "downloading", [call(1049, 771, after_sleep=1.0)]),
            ((0, 2, 3), "waiting_update", []),
            ((2, 4, 5), "waiting_update", []),
        ):
            with self.subTest(boxes=indices):
                task = self._task()
                task._state = "waiting_update"
                task.ocr = Mock(return_value=[boxes[i] for i in indices])
                task.run()
                self.assertEqual(state, task._state)
                self.assertEqual(clicks, task.operate_click.call_args_list)

    def test_alternate_cover_requires_stable_prompt_and_rechecks_a_missed_click_once(self):
        task = self._task()
        frame = task.capture_frame()
        prompt = [SimpleNamespace(name=name, x=x, y=73, width=w, height=4)
                  for name, x, w in (("T0UCH", 112, 15), ("TO START", 130, 22))]
        task.ocr = Mock(return_value=prompt)
        task.run()
        task.operate_click.assert_not_called()
        task.run()
        self.assertEqual(1, task.operate_click.call_count)
        task._login_clicked_at -= 10
        task.run()
        task.run()
        self.assertEqual(2, task.operate_click.call_count)
        task._login_clicked_at -= 10
        for _ in range(4):
            task.run()
        self.assertEqual(2, task.operate_click.call_count)
        self.assertEqual("waiting", task._state)
        task._reset_login_state()
        task.ocr.return_value = [*prompt, SimpleNamespace(name="取消")]
        for _ in range(2):
            task._wait_browndustx_then_login(frame)
        self.assertEqual(2, task.operate_click.call_count)

    def test_full_title_prompt_scales_across_resolutions(self):
        from src.tasks.trigger.AutoLoginTask import touch_prompt_point

        for height in (720, 1080, 1440, 2160):
            width = round(height * 16 / 9)
            frame = np.zeros((height, width, 3), np.uint8)
            box = SimpleNamespace(name="TOUCH TO START", x=width * .4, y=height * .7,
                                  width=width * .2, height=height * .04)
            x, y = touch_prompt_point(frame, [box])
            self.assertAlmostEqual(.5, x)
            self.assertAlmostEqual(.72, y)

    def test_login_retains_user_switch_after_stuck_modal(self):
        task = self._task()
        task.config["_enabled"] = task._enabled = True
        task.dismiss_home_announcement = Mock(side_effect=HomeModalStuck("请手动关闭"))
        self.assertFalse(task.run())
        self.assertTrue(task.config["_enabled"])
        self.assertTrue(task.enabled)
        self.assertTrue(task.log_warning.call_args.kwargs["notify"])
        task.capture_frame.reset_mock()
        task.run()
        task.capture_frame.assert_not_called()

    def test_title_template_can_coexist_with_browndustx_and_late_update(self):
        task = self._task()
        task._match = lambda _, spec: MatchResult(
            1.0 if spec in (BROWNDUSTX_TEMPLATE, TOUCH_TO_START_TEMPLATE) else -1.,
            (0, 0), (1, 1), pixel_score=1.,
        )
        task._is_browndustx_present = Mock(return_value=True)
        task.run()
        self.assertEqual("waiting_loading", task._state)
        task._login_clicked_at -= 26
        button = SimpleNamespace(name="下载", x=80, y=60, width=6, height=4)
        task._find_update_download_button = Mock(return_value=button)
        task.run()
        self.assertEqual("downloading", task._state)
        task.operate_click.assert_called_with(83, 62, after_sleep=1.0)

    def test_idle_home_observer_releases_input_for_daily_dispatch(self):
        scene = BD2Scene()
        login = self._task()
        login._enabled = True
        login._state = "done"
        login._session_window = (None, None)
        observing, release, queued, ran = (threading.Event() for _ in range(4))
        executor = Mock(scene=scene, current_task=None, paused=False, _exclusive_owner=None)
        executor.exit_event = threading.Event()
        executor.trigger_tasks = [login]
        executor._ocr_lib = {"default": object()}
        executor._last_frame_time = 0
        executor._pop_job.return_value = None
        executor._wait_for_activity.side_effect = lambda *_: queued.wait(2)
        executor.method.get_frame.return_value = np.zeros((10, 10, 3), np.uint8)
        login._executor = executor
        login.ocr_fun = Mock(return_value=Mock(return_value=([], [])))
        executor.device_manager.hwnd_window = None
        daily = Mock(waits_for_login=False, exit_after_task=False, config={})

        def run_daily():
            ran.set()
            executor.exit_event.set()

        daily.run.side_effect = run_daily
        executor.next_task.side_effect = lambda: (daily if queued.is_set() else None, False, False)

        def slow_ocr(frame, vision, *_):
            vision.task.ocr(frame=frame, threshold=0.2, target_height=720)
            observing.set()
            release.wait(5)
            return False, 0, 0, ""

        with (
            patch("src.scene.BD2Scene.read_home_signals", side_effect=slow_ocr),
            patch("src.compat.executor_cleanup.prevent_sleeping"),
            patch("src.tasks.run_history.record_finished_task"),
            patch("src.compat.executor_cleanup.communicate"),
        ):
            thread = threading.Thread(target=_execute, args=(executor,), daemon=True)
            thread.start()
            try:
                self.assertTrue(observing.wait(2))
                self.assertIsNone(executor.current_task)
                scene.record_home(True)
                queued.set()
                self.assertTrue(ran.wait(1))
            finally:
                release.set()
                queued.set()
                executor.exit_event.set()
                thread.join(2)
            scene._pending_home_sample[0].result(timeout=2)
            executor.exit_event.clear()
            executor.current_task = None
            scene.observe_home(executor)
        self.assertIs(scene.at_home, True)
        self.assertFalse(thread.is_alive())
        daily.run.assert_called_once()
        login.ocr_fun.assert_called_once_with("home_observer")
        login.operate_click.assert_not_called()
        self.assertTrue(login._finished)

    def test_home_timeout_records_evidence_then_backs_off(self):
        task = self._task()
        task._state = "waiting_home"
        task._login_clicked_at = monotonic() - 301.0
        task._waiting_home_since = task._login_clicked_at
        task.run()
        self.assertEqual("waiting", task._state)
        task._save_flow_diagnostic.assert_called_once_with("auto_login_home_timeout_failed")
        self.assertIsNone(task._login_clicked_at)
        self.assertIn(call("状态", "登录后等待主页超时"), task.info_set.call_args_list)
        self.assertIn(call("阶段", "等待登录页"), task.info_set.call_args_list)
        task.log_warning.assert_called_once()
        self.assertTrue(task.log_warning.call_args.kwargs["notify"])
        self.assertGreaterEqual(task._login_retry_not_before, monotonic() + 59)
        task.capture_frame.reset_mock()
        self.assertFalse(task.run())
        task.capture_frame.assert_not_called()
        task.operate_click.assert_not_called()

    def test_check_in_card_covering_the_left_hud_interrupts_home_confirmation(self):
        def ocr_text(_frame, name, **_):
            return "我的小屋 格鲁TALK" if "左列" in name else "抽抽乐"

        for width, height in ((1920, 1080), (1280, 720)):
            with self.subTest(size=(width, height)):
                task = self._task()
                del task._read_home_confirmation_signals
                task._shared_vision = lambda: SimpleNamespace(ocr_text=ocr_text)
                task.operate_click = Mock()
                task.mark_logged_in = Mock()
                popup = np.full((height, width, 3), 55, np.uint8)
                popup[
                    round(0.24 * height) : round(0.76 * height),
                    round(0.22 * width) : round(0.78 * width),
                ] = 255
                # Bright home artwork with an illuminated gacha label also crosses the OCR region.
                home = popup.copy()
                home[
                    round(0.90 * height) : round(0.98 * height),
                    round(0.05 * width) : round(0.12 * width),
                ] = 230
                no_cross = popup.copy()
                # A cross-shaped HUD icon remains visible beyond the card's right edge.
                draw_close_glyph(
                    no_cross,
                    (round(0.816 * width), round(0.26 * height)),
                    size=round(0.02 * height),
                    value=120,
                )
                cross = (round(0.76 * width), round(0.26 * height))
                draw_close_glyph(popup, cross, size=round(0.025 * height))
                bright_hud = popup.copy()
                bright_hud[height // 6 : height // 4, width // 12 : width // 6] = 255
                frames = iter((home, popup, bright_hud, no_cross, home, home))
                task.capture_frame = lambda: next(frames)
                with (
                    patch("src.tasks.trigger.AutoLoginTask.monotonic") as clock,
                    patch("src.tasks.BaseBD2Task.monotonic", new=clock),
                ):
                    for now in (10, 12, 16, 17, 19):
                        clock.return_value = now
                        task.run()
                        task.mark_logged_in.assert_not_called()
                    clock.return_value = 22.1
                    task.run()
                task.mark_logged_in.assert_called_once()
                self.assertTrue(task._finished)
                self.assertEqual(3, task.operate_click.call_count)
                for click in task.operate_click.call_args_list[:2]:
                    x, y = click.args
                    self.assertAlmostEqual(cross[0], x * width, delta=2)
                    self.assertAlmostEqual(cross[1], y * height, delta=2)
                    self.assertTrue(click.kwargs["require_fresh_target"])
                self.assertEqual((.01, .5), task.operate_click.call_args_list[2].args)

    def test_stable_home_releases_live_requests_in_order_after_executor_is_free(self):
        login = self._task()
        login._enabled = True
        login._read_home_confirmation_signals = lambda *_: (True, 2, 250, "抽抽乐")
        login.mark_logged_in = Mock()
        executor = login.executor
        batch, cancelled, settlement = (
            object.__new__(cls) for cls in (DailyBatchTask, DailyTask, DailySettlementTask)
        )
        executor.onetime_tasks = [batch, cancelled, settlement]
        executor.get_task_by_class = lambda cls: login if cls is AutoLoginTask else None
        executor.current_task = login
        owners = []
        executor.enqueue_onetime_task = lambda t: owners.append((t, executor.current_task)) or True
        for task in (settlement, cancelled, batch):
            task.lock = threading.Lock()
            task._executor = executor
            task._enabled = True
            task.info_set = Mock()
            task.log_info = Mock()
            self.assertTrue(defer_until_login(task))
        cancelled._start_after_login = False
        batch.request_run_mode(RUN_MODE_INCOMPLETE)
        batch.park_run_mode()
        login.running = True
        with patch("src.tasks.trigger.AutoLoginTask.monotonic", side_effect=[10, 10, 13, 13]):
            login.run()
            self.assertFalse(login._finished)
            login.run()
        self.assertTrue(login._finished)
        self.assertEqual([], owners)
        with patch("src.compat.executor_cleanup.communicate.task.emit"):
            _finish_task(executor, login, True)
            _finish_task(executor, login, True)
        self.assertEqual([(settlement, None), (batch, None)], owners)
        self.assertEqual(RUN_MODE_INCOMPLETE, batch._take_run_mode(None))
        login.operate_click.assert_not_called()
        login.trigger_interval = 0
        self.assertFalse(login.should_trigger())
        self.assertFalse(login.run())
        executor.device_manager = SimpleNamespace(hwnd_window=SimpleNamespace(hwnd=32, pid=5))
        self.assertTrue(login.should_trigger())
        self.assertEqual("waiting", login._state)
