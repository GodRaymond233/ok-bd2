"""Unit tests for hot restart command building, one-shot relaunch and shutdown."""

from __future__ import annotations

import importlib
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok import App

from src.ui import hot_restart

main_window_module = importlib.import_module("ok.ui.qt.MainWindow")


class FakeEvent:
    def __init__(self):
        self.accepted = False

    def accept(self):
        self.accepted = True


class FakeThread:
    def __init__(self, *, alive=False):
        self.alive = alive
        self.join_calls = []

    def join(self, timeout=None):
        self.join_calls.append(timeout)

    def is_alive(self):
        return self.alive


class HotRestartTestCase(unittest.TestCase):
    def setUp(self):
        hot_restart.reset_hot_restart_state()
        self.addCleanup(hot_restart.reset_hot_restart_state)


class BuildRelaunchCommandTest(unittest.TestCase):
    def test_relative_main_script_becomes_absolute_and_keeps_extra_arguments(self):
        command = hot_restart.build_relaunch_command(
            "python.exe", ["main.py", "--headless", "-t", "3"],
        )
        expected = str((hot_restart.PROJECT_ROOT / "main.py").resolve())
        self.assertEqual(command, ["python.exe", expected, "--headless", "-t", "3"])

    def test_empty_argv_falls_back_to_project_main(self):
        command = hot_restart.build_relaunch_command("pythonw.exe", [])
        self.assertEqual(
            command,
            ["pythonw.exe", str(hot_restart.PROJECT_ROOT / "main.py")],
        )

    def test_defaults_use_sys_executable_and_sys_argv(self):
        with patch.object(sys, "argv", ["main.py", "-e"]), \
             patch.object(sys, "executable", "C:/Python/python.exe"):
            command = hot_restart.build_relaunch_command()
        self.assertEqual(command[0], "C:/Python/python.exe")
        self.assertEqual(command[1], str((hot_restart.PROJECT_ROOT / "main.py").resolve()))
        self.assertEqual(command[2:], ["-e"])

    def test_unknown_relative_entry_is_left_untouched(self):
        command = hot_restart.build_relaunch_command("python.exe", ["missing.py", "--x"])
        self.assertEqual(command, ["python.exe", "missing.py", "--x"])

    def test_spawn_relaunch_defaults_cwd_to_project_root(self):
        process = SimpleNamespace(pid=4321)
        with patch.object(hot_restart.subprocess, "Popen", return_value=process) as popen:
            spawned = hot_restart.spawn_relaunch(["python.exe", "main.py"])
        self.assertIs(spawned, process)
        self.assertEqual(popen.call_args.kwargs["cwd"], str(hot_restart.PROJECT_ROOT))
        self.assertIs(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)


class RequestHotRestartTest(HotRestartTestCase):
    def make_objects(self):
        events = []
        app = SimpleNamespace(
            start_controller=SimpleNamespace(starting=False),
            diagnostic_pause=False,
        )
        client = SimpleNamespace(close=lambda: events.append("client_close"))
        device_manager = SimpleNamespace(
            _child_session_ended=False,
            _child_session_client=client,
        )
        executor = SimpleNamespace(
            current_job=None,
            exclusive_owner=None,
            onetime_tasks=[],
            pause=lambda: events.append("pause"),
            request_destroy=lambda: events.append("request_destroy"),
        )
        tray = SimpleNamespace(hide=lambda: events.append("tray_hide"))
        view = SimpleNamespace(disconnect_session=lambda: events.append("disconnect"))
        window = SimpleNamespace(
            tray=tray,
            child_session_tab=SimpleNamespace(view=view),
        )
        return events, app, executor, device_manager, window

    def test_busy_states_block_hot_restart(self):
        def set_starting(app, executor):
            app.start_controller.starting = True

        def set_diagnostic_pause(app, executor):
            app.diagnostic_pause = True

        def set_current_job(app, executor):
            executor.current_job = object()

        def set_exclusive_owner(app, executor):
            executor.exclusive_owner = "remote"

        def set_enabled_task(app, executor):
            executor.onetime_tasks = [SimpleNamespace(enabled=True, running=False,
                                                      _start_after_login=False)]

        for label, mutate in (
            ("starting", set_starting),
            ("diagnostic_pause", set_diagnostic_pause),
            ("current_job", set_current_job),
            ("exclusive_owner", set_exclusive_owner),
            ("enabled_task", set_enabled_task),
        ):
            with self.subTest(label=label):
                events, app, executor, device_manager, window = self.make_objects()
                mutate(app, executor)
                with patch.object(hot_restart.og, "app", app), \
                     patch.object(hot_restart.og, "executor", executor), \
                     patch.object(hot_restart.og, "device_manager", device_manager), \
                     patch.object(hot_restart.og, "main_window", window), \
                     patch.object(hot_restart, "show_toast") as toast, \
                     patch.object(hot_restart, "arm_hot_restart_fallback") as arm, \
                     patch.object(hot_restart.communicate.quit, "emit") as emit:
                    self.assertFalse(hot_restart.request_hot_restart(window))
                self.assertFalse(getattr(app, "bd2_hot_restart", False))
                self.assertEqual(events, [])
                toast.assert_called_once()
                arm.assert_not_called()
                emit.assert_not_called()

    def test_request_preserves_session_hides_tray_arms_fallback_and_exits(self):
        events, app, executor, device_manager, window = self.make_objects()
        fake_qt_app = SimpleNamespace(exit=Mock())
        arm_calls = []

        def arm(*, executor=None):
            arm_calls.append(executor)
            events.append("arm")
            return SimpleNamespace()

        def emit():
            events.append("quit_emit")

        single_shots = []

        def single_shot(delay, callback):
            single_shots.append((delay, callback))
            events.append("single_shot")

        with patch.object(hot_restart.og, "app", app), \
             patch.object(hot_restart.og, "executor", executor), \
             patch.object(hot_restart.og, "device_manager", device_manager), \
             patch.object(hot_restart.og, "main_window", window), \
             patch.object(hot_restart, "arm_hot_restart_fallback", side_effect=arm), \
             patch.object(hot_restart.communicate.quit, "emit", side_effect=emit), \
             patch.object(hot_restart.QApplication, "instance", return_value=fake_qt_app), \
             patch.object(hot_restart.QTimer, "singleShot", side_effect=single_shot):
            result = hot_restart.request_hot_restart(window)

        self.assertTrue(result)
        self.assertTrue(app.bd2_hot_restart)
        self.assertTrue(device_manager._child_session_ended)
        self.assertEqual(arm_calls, [executor])
        self.assertEqual(len(single_shots), 1)
        self.assertEqual(single_shots[0][0], 0)
        self.assertIs(single_shots[0][1], fake_qt_app.exit)
        self.assertEqual(
            events,
            [
                "disconnect",
                "client_close",
                "tray_hide",
                "pause",
                "request_destroy",
                "arm",
                "quit_emit",
                "single_shot",
            ],
        )

    def test_request_without_qt_application_skips_timer_exit(self):
        _, app, executor, device_manager, window = self.make_objects()
        with patch.object(hot_restart.og, "app", app), \
             patch.object(hot_restart.og, "executor", executor), \
             patch.object(hot_restart.og, "device_manager", device_manager), \
             patch.object(hot_restart, "arm_hot_restart_fallback"), \
             patch.object(hot_restart.communicate.quit, "emit"), \
             patch.object(hot_restart.QApplication, "instance", return_value=None), \
             patch.object(hot_restart.QTimer, "singleShot") as single_shot:
            self.assertTrue(hot_restart.request_hot_restart(window))
        single_shot.assert_not_called()


class FinishHotRestartTest(HotRestartTestCase):
    def test_releases_lock_before_launch_and_runs_only_once(self):
        events = []

        def release():
            events.append("release")

        def relaunch():
            events.append("relaunch")

        self.assertTrue(hot_restart.finish_hot_restart(
            release_lock=release, relaunch=relaunch,
        ))
        self.assertFalse(hot_restart.finish_hot_restart(
            release_lock=release, relaunch=relaunch,
        ))
        self.assertEqual(events, ["release", "relaunch"])
        self.assertTrue(hot_restart._relaunch_completed)

    def test_concurrent_calls_release_and_launch_once(self):
        barrier = threading.Barrier(6)
        events = []
        events_lock = threading.Lock()

        def record(name):
            with events_lock:
                events.append(name)

        results = []
        results_lock = threading.Lock()

        def worker():
            barrier.wait(timeout=2)
            result = hot_restart.finish_hot_restart(
                release_lock=lambda: record("release"),
                relaunch=lambda: record("relaunch"),
            )
            with results_lock:
                results.append(result)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())

        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), 5)
        self.assertEqual(events, ["release", "relaunch"])

    def test_default_release_and_relaunch_use_guard_and_project_root(self):
        with patch("src.executor_guard.release_executor_lock") as release, \
             patch.object(hot_restart, "spawn_relaunch") as spawn:
            self.assertTrue(hot_restart.finish_hot_restart())
        release.assert_called_once_with()
        spawn.assert_called_once_with(cwd=hot_restart.PROJECT_ROOT)

    def test_live_executor_thread_cancels_without_relaunch(self):
        thread = FakeThread(alive=True)
        executor = SimpleNamespace(thread=thread)
        release = Mock()
        relaunch = Mock()

        self.assertFalse(hot_restart.finish_hot_restart(
            executor=executor,
            wait_timeout=1.5,
            release_lock=release,
            relaunch=relaunch,
        ))
        self.assertFalse(hot_restart.finish_hot_restart(
            executor=executor,
            wait_timeout=0.5,
            release_lock=release,
            relaunch=relaunch,
        ))
        self.assertEqual(thread.join_calls, [1.5, 0.5])
        release.assert_not_called()
        relaunch.assert_not_called()
        self.assertFalse(hot_restart._relaunch_completed)

    def test_exited_executor_thread_allows_relaunch(self):
        thread = FakeThread(alive=False)
        events = []
        self.assertTrue(hot_restart.finish_hot_restart(
            executor=SimpleNamespace(thread=thread),
            wait_timeout=2.0,
            release_lock=lambda: events.append("release"),
            relaunch=lambda: events.append("relaunch"),
        ))
        self.assertEqual(thread.join_calls, [2.0])
        self.assertEqual(events, ["release", "relaunch"])


class ArmHotRestartFallbackTest(HotRestartTestCase):
    def test_fallback_releases_launches_and_force_exits_after_timeout(self):
        events = []
        thread = hot_restart.arm_hot_restart_fallback(
            grace_period=0.05,
            wait_timeout=0.05,
            force_exit=lambda code: events.append(("force_exit", code)),
            release_lock=lambda: events.append("release"),
            relaunch=lambda: events.append("relaunch"),
        )
        self.assertTrue(thread.daemon)
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(events, ["release", "relaunch", ("force_exit", 0)])

    def test_completed_normal_path_skips_fallback_and_force_exit(self):
        normal_events = []
        self.assertTrue(hot_restart.finish_hot_restart(
            release_lock=lambda: normal_events.append("release"),
            relaunch=lambda: normal_events.append("relaunch"),
        ))
        fallback_release = Mock()
        fallback_relaunch = Mock()
        force_exit = Mock()
        thread = hot_restart.arm_hot_restart_fallback(
            grace_period=0.05,
            wait_timeout=0.05,
            force_exit=force_exit,
            release_lock=fallback_release,
            relaunch=fallback_relaunch,
        )
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(normal_events, ["release", "relaunch"])
        fallback_release.assert_not_called()
        fallback_relaunch.assert_not_called()
        force_exit.assert_not_called()

    def test_armed_fallback_skips_when_normal_path_completes_first(self):
        fallback_release = Mock()
        fallback_relaunch = Mock()
        force_exit = Mock()
        thread = hot_restart.arm_hot_restart_fallback(
            grace_period=0.15,
            wait_timeout=0.05,
            force_exit=force_exit,
            release_lock=fallback_release,
            relaunch=fallback_relaunch,
        )
        events = []
        self.assertTrue(hot_restart.finish_hot_restart(
            release_lock=lambda: events.append("release"),
            relaunch=lambda: events.append("relaunch"),
        ))
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(events, ["release", "relaunch"])
        fallback_release.assert_not_called()
        fallback_relaunch.assert_not_called()
        force_exit.assert_not_called()


class CloseEventAndAppExecTest(unittest.TestCase):
    def setUp(self):
        self.main_window_cls = main_window_module.MainWindow
        self.original_close_event = self.main_window_cls.closeEvent
        hot_restart.install_close_handler(self.main_window_cls)

    def tearDown(self):
        self.main_window_cls.closeEvent = self.original_close_event

    def test_close_event_on_exit_hides_tray_and_exits_qt_loop(self):
        exit_event = threading.Event()
        exit_event.set()
        tray = SimpleNamespace(hide=Mock())
        window = SimpleNamespace(
            app=SimpleNamespace(exit_event=exit_event),
            tray=tray,
        )
        event = FakeEvent()
        qt_app = SimpleNamespace(exit=Mock())
        with patch.object(main_window_module.QApplication, "instance", return_value=qt_app):
            main_window_module.MainWindow.closeEvent(window, event)
        self.assertTrue(event.accepted)
        tray.hide.assert_called_once_with()
        qt_app.exit.assert_called_once_with(0)

    def test_close_event_on_exit_tolerates_missing_tray_and_qt_app(self):
        exit_event = threading.Event()
        exit_event.set()
        window = SimpleNamespace(app=SimpleNamespace(exit_event=exit_event))
        event = FakeEvent()
        with patch.object(main_window_module.QApplication, "instance", return_value=None):
            main_window_module.MainWindow.closeEvent(window, event)
        self.assertTrue(event.accepted)

    def test_app_exec_skips_generic_watchdog_for_active_hot_restart(self):
        class FakeTimer:
            def __init__(self):
                self.started = None
                self.timeout = SimpleNamespace(connect=lambda callback: None)

            def start(self, interval):
                self.started = interval

        class FakeQtApp:
            def exec(self):
                return 7

        from ok.util import process as ok_process

        with patch.object(ok_process, "start_exit_watchdog") as watchdog:
            hot_restart.install_exit_watchdog_guard()
            for hot_restart_flag in (True, False):
                with self.subTest(hot_restart_flag=hot_restart_flag):
                    app = App.__new__(App)
                    app.app = FakeQtApp()
                    app.bd2_hot_restart = hot_restart_flag
                    with patch.object(hot_restart.og, "app", app), \
                         patch("PySide6.QtCore.QTimer", FakeTimer), \
                         patch("signal.signal"):
                        watchdog.reset_mock()
                        with self.assertRaises(SystemExit) as captured:
                            App.exec(app)
                    self.assertEqual(captured.exception.code, 7)
                    self.assertEqual(app.timer.started, 1000)
                    if hot_restart_flag:
                        watchdog.assert_not_called()
                    else:
                        watchdog.assert_called_once_with(exit_code=7)


if __name__ == "__main__":
    unittest.main()
