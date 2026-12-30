import inspect
import json
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ok.util.shortcut as shortcut

import src.config  # noqa: F401  (installs the compat patches, as the entry points do)
from src.compat import starter_guard, startup
from src.compat.app_shortcuts import disable_framework_shortcuts
from src.compat.starter_guard import (
    StarterWaitPolicy,
    StarterWizardWatcher,
)
from src.compat.starter_launch import (
    wrap_starter_execute,
)
from src.compat.starter_update import (
    StarterObservation,
)
from src.config import config
from src.game_path import (
    CLIENT_001,
    CLIENT_002,
    LaunchClientError,
    calculate_pc_exe_path,
    default_launch_client,
    discover_client_installs,
    game_id_for_exe,
    get_launch_game_id,
    resolve_game_exe_path,
    resolve_launcher_exe_path,
)


class StartApplicationTest(unittest.TestCase):
    def test_starter_wgc_failure_falls_back_with_original_signed_hwnd(self):
        import numpy as np
        from ok.device.capture_methods import bitblt_utils
        from ok.device.capture_methods.bitblt import BitBltCaptureMethod

        from src.compat.starter_update import StarterWindowCapture

        hwnd = -1407449566
        window = SimpleNamespace(hwnd=hwnd, pid=321)
        pixels = np.arange(20 * 16 * 4, dtype=np.uint8).reshape(16, 20, 4)
        bitmap = Mock()
        bitmap.GetBitmapBits.return_value = pixels.tobytes()
        capture = StarterWindowCapture(threading.Event())
        fallback = bitblt_utils.capture_by_bitblt
        with (patch("win32gui.IsWindow", return_value=True) as alive,
              patch("win32gui.IsIconic", return_value=False),
              patch("win32process.GetWindowThreadProcessId", return_value=(10, 321)),
              patch("win32gui.GetClientRect", return_value=(0, 0, 20, 16)),
              patch("win32gui.GetWindowRect", return_value=(0, 0, 20, 16)),
              patch("ok.device.capture_methods.windows_graphics.WindowsGraphicsCaptureMethod",
                    side_effect=RuntimeError("WGC unavailable")),
              patch.object(bitblt_utils, "capture_by_bitblt", wraps=fallback) as bitblt,
              patch("win32gui.GetWindowDC", return_value=7001) as acquire,
              patch("win32ui.CreateDCFromHandle", return_value=Mock()),
              patch("win32ui.CreateBitmap", return_value=bitmap),
              patch.object(bitblt_utils.ctypes.windll.user32, "PrintWindow"),
              patch("win32gui.ReleaseDC") as release,
              patch("win32gui.DeleteObject")):
            np.testing.assert_array_equal(pixels, capture.get_frame(window))
            self.assertIsInstance(capture.bitblt, BitBltCaptureMethod)
            bitblt.assert_called_once_with(capture.bitblt, hwnd, 20, 16, 0, 0, True)
            alive.assert_called_once_with(hwnd)
            acquire.assert_called_once_with(hwnd)
            capture.close()
            capture.close()
            release.assert_called_once_with(hwnd, 7001)

    def test_scheduled_failure_registers_toast_identity_and_survives_registry_denial(self):
        import subprocess
        import winreg

        for denied, has_icon in ((False, True), (False, False), (True, True)):
            with (self.subTest(denied=denied, has_icon=has_icon),
                  patch.object(startup, "_in_console_session", return_value=True),
                  patch.object(Path, "is_file", return_value=has_icon),
                  patch.object(winreg, "CreateKey", side_effect=OSError("denied") if denied
                               else None) as create_key,
                  patch.object(winreg, "SetValueEx") as write_value,
                  patch("subprocess.Popen") as launch):
                startup._notify_headless_failure(SimpleNamespace(task="daily"), "test failure")
                create_key.assert_called_once()
                expected_writes = 0 if denied else (2 if has_icon else 1)
                self.assertEqual(write_value.call_count, expected_writes)
                if not denied:
                    self.assertEqual(write_value.call_args_list[0].args[1:],
                                     ("DisplayName", 0, winreg.REG_SZ, "ok-bd2"))
                    if has_icon:
                        expected_icon = str(
                            Path(startup.__file__).resolve().parents[2] / "icons/icon.ico"
                        )
                        self.assertEqual(write_value.call_args_list[1].args[1:],
                                         ("IconUri", 0, winreg.REG_SZ, expected_icon))
                launch.assert_called_once()
                self.assertEqual(launch.call_args.kwargs["env"]["OKBD2_START_FAILURE"],
                                 "test failure")
                launch.return_value.wait.assert_called_once_with(timeout=3)

        with (patch.object(startup, "_in_console_session", return_value=True),
              patch.object(Path, "is_file", return_value=False),
              patch.object(winreg, "CreateKey"),
              patch.object(winreg, "SetValueEx"),
              patch("subprocess.Popen") as launch):
            launch.return_value.wait.side_effect = subprocess.TimeoutExpired("powershell", 3)
            startup._notify_headless_failure(SimpleNamespace(task="daily"), "slow toast")
            launch.return_value.kill.assert_called_once_with()

        with (patch.object(startup, "_in_console_session", return_value=False),
              patch("subprocess.Popen") as launch):
            startup._notify_headless_failure(SimpleNamespace(task="daily"), "child session")
            launch.assert_not_called()

    def test_launch_modes_reuse_windows_and_dispatch_only_the_selected_target(self):
        from src.compat.starter_launch import (
            ATTACH,
            CUSTOM,
            LAUNCH_MODE,
            LAUNCH_TARGET,
            start_with_launch_mode,
        )
        target = "browndust2:games/10000001?usn=0"
        for mode, connected, ready, launches in (
            (ATTACH, False, False, 0), (ATTACH, True, True, 0),
            (CUSTOM, False, True, 1), (CUSTOM, True, True, 0),
        ):
            with self.subTest(mode=mode, connected=connected):
                module, controller, default = Mock(), Mock(), Mock()
                module.og.global_config.get_config.return_value = {
                    LAUNCH_MODE: mode, LAUNCH_TARGET: target,
                }
                module.og.device_manager.get_preferred_device.return_value = {
                    "device": "windows", "connected": connected,
                }
                module.og.device_manager.uses_child_session.return_value = False
                controller._cancel_requested.is_set.return_value = False
                controller._wait_until_device_ready.return_value = True
                with patch("src.compat.starter_launch.os.startfile") as launch:
                    self.assertIs(ready, start_with_launch_mode(controller, module, default))
                self.assertEqual(launches, launch.call_count)
                if launches:
                    self.assertEqual((target,), launch.call_args.args)
                default.assert_not_called()

    def test_child_custom_target_launches_inside_session_and_attach_never_launches(self):
        from src.compat.starter_launch import (
            ATTACH,
            CUSTOM,
            LAUNCH_MODE,
            LAUNCH_TARGET,
            start_with_launch_mode,
        )

        for mode, launch, expected in ((CUSTOM, True, True), (ATTACH, False, False)):
            with self.subTest(mode=mode), patch("os.startfile") as host_launch:
                module, controller = Mock(), Mock()
                target = "browndust2:games/10000001?usn=0"
                module.og.global_config.get_config.return_value = {
                    LAUNCH_MODE: mode, LAUNCH_TARGET: target,
                }
                manager = module.og.device_manager
                manager.uses_child_session.return_value = True
                # The host can have a game window even when the child does not.
                manager.get_preferred_device.return_value = {"device": "windows", "connected": True}
                manager.hwnd_window.exists = False
                controller._cancel_requested.is_set.return_value = False
                controller._wait_until_device_ready.return_value = True
                self.assertIs(expected, start_with_launch_mode(controller, module, Mock()))
                agent = manager.child_session_client.return_value
                self.assertEqual(launch, agent.call.called)
                if launch:
                    agent.call.assert_called_once_with("launch", path=target, args="")
                host_launch.assert_not_called()

    def guarded_startup(
        self, events, *, acquired=True, legacy=None, argv=("main.py", "--headless")
    ):
        """Patch the executor guard so tests never take a real session lock."""
        legacy_guard = SimpleNamespace(blocking_message=lambda force=False: legacy)
        holder = None if acquired else SimpleNamespace(describe=lambda: "进程 7（qt）")
        directory = self.enterContext(tempfile.TemporaryDirectory())
        patches = [
            patch.object(startup, "SCHEDULED_FAILURE_DIR", Path(directory) / "failures"),
            patch.object(sys, "argv", list(argv)),
            patch.object(startup, "open_crash_log"),
            patch.object(startup.faulthandler, "enable"),
            patch.object(startup.faulthandler, "disable"),
            patch("src.executor_guard.mark_current_process"),
            patch(
                "src.executor_guard.release_executor_lock",
                side_effect=lambda: events.append("released"),
            ),
            patch.object(
                startup,
                "_notify_headless_failure",
                side_effect=lambda arguments, message: events.append(("notice", message)),
            ),
            patch(
                "src.executor_guard.acquire_executor_lock",
                side_effect=lambda mode: events.append(("lock", mode)) or (acquired, holder),
            ),
            patch(
                "src.executor_guard.install_executor_guards",
                side_effect=lambda: events.append("guards"),
            ),
            patch("src.executor_guard.legacy_guard", return_value=legacy_guard),
            patch(
                "src.executor_guard.show_refusal_dialog",
                side_effect=lambda message: events.append(("dialog", message)),
            ),
            patch(
                "src.compat.dependency_guard.ensure_core_dependencies",
                side_effect=lambda *, interactive: events.append(("dependencies", interactive)),
            ),
        ]
        for item in patches:
            self.enterContext(item)

    def fake_ok(self, events):
        class FakeOk:
            def __init__(self, config):
                events.append(("ok_init", dict(config)))
                task = startup.parse_entry_arguments().task
                self.args = {
                    "task": int(task) if task and task.isdigit() else task,
                    "exit": "-e" in sys.argv,
                }

            def start(self):
                events.append("start")

            def start_mcp_server(self):
                events.append("mcp")

            def run_task(self, task, exit_after=False):
                events.append(("run_task", task, exit_after))

            def wait_task(self, task=None):
                pass

            def quit(self):
                events.append("quit")

        return SimpleNamespace(OK=FakeOk)

    def test_headless_start_requires_lock_before_loading_runtime(self):
        for acquired in (False, True):
            with self.subTest(acquired=acquired):
                events = []
                flag = "--task" if acquired else "-t"
                self.guarded_startup(events, acquired=acquired, argv=("main.py", flag, "1", "-e"))

                def config():
                    events.append("load_config")
                    return {"debug": False, "onetime_tasks": [
                        ["src.tasks.DailyBatchTask", "DailyBatchTask"],
                    ]}

                with patch.dict(sys.modules, {"ok": self.fake_ok(events)}):
                    if acquired:
                        startup.start_application(config)
                        self.assertEqual(
                            events[:4],
                            [("lock", "headless"), ("dependencies", False),
                             "load_config", "guards"],
                        )
                        self.assertEqual(
                            events[-4:],
                            ["mcp", ("run_task", "src.tasks.DailyBatchTask.DailyBatchTask", True),
                             "quit", "released"],
                        )
                        startup.open_crash_log.return_value.close.assert_called_once()
                    else:
                        with self.assertRaises(SystemExit) as failure:
                            startup.start_application(config)
                        self.assertEqual(failure.exception.code, 11)
                        self.assertEqual(events[0], ("lock", "headless"))
                        self.assertNotIn("dependencies", events)
                        self.assertNotIn("load_config", events)
                        self.assertEqual(
                            startup.scheduled_start_failures()[0]["details"]["退出码"], "11"
                        )

    def test_numeric_schedule_without_gui_uses_legacy_task_identity(self):
        from src.compat.scheduled_tasks import LEGACY_LAUNCHER, resolve_schedule

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = {**config, "config_folder": str(root)}
        retired = {"FreeGachaTask", "QuickHuntTask", "SquareGoddessTask"}
        for index, name in enumerate((
            "DailyBatchTask", "DailyTask", "FreeGachaTask", "QuickHuntTask",
            "BargainLevelTask", "QuickSuppressionTask", "SquareGoddessTask", "MapCollectionTask",
            "MapTradeTask", "PVPTask", "EquipmentDailyTask", "ActivityDailyTask",
            "MissionRewardTask", "MailRewardTask", "MainStoryFarmTask", "GlutalkTask",
        ), start=1):
            if name in retired:
                with self.assertRaisesRegex(ValueError, "已下线|每日结算"):
                    resolve_schedule(str(index), settings)
            else:
                self.assertEqual(
                    f"src.tasks.{name}.{name}", resolve_schedule(str(index), settings),
                )
        self.assertEqual(resolve_schedule("19", settings), LEGACY_LAUNCHER)
        self.assertEqual(resolve_schedule(LEGACY_LAUNCHER, settings), LEGACY_LAUNCHER)
        for selector in ("17", "18"):
            with self.assertRaises(ValueError):
                resolve_schedule(selector, settings)
        path = r"\ok-bd2\Legacy launcher"
        (root / "schedule_tasks_cache.json").write_text(json.dumps({path: {
            "path": path, "actions": "main.py -t 19", "task_identifier": "OtherTask",
        }}), encoding="utf-8")
        with self.assertRaises(ValueError):
            resolve_schedule("19", settings)

    def test_scheduled_wait_keeps_task_alive_until_login_handoff(self):
        from src.compat.scheduled_tasks import wait_through_login

        for mode in ("login", "already logged in", "timeout", "timeout_stage",
                     "modal_stuck", "cancel"):
            with self.subTest(mode=mode):
                exit_event = Mock(wraps=threading.Event())
                waiting = mode != "already logged in"
                task = SimpleNamespace(lock=threading.Lock(), waits_for_login=True,
                                       _start_after_login=waiting, enabled=False)
                login = None
                if mode == "modal_stuck":
                    login = SimpleNamespace(
                        _state="modal_stuck",
                        config={},
                        info={"最后动作": "自动登录：签到卡超过 12 秒未确认关闭位置，请手动检查。"},
                    )
                elif mode == "timeout_stage":
                    login = SimpleNamespace(_state="downloading", config={},
                                            info={"阶段": "更新下载中"})
                executor = SimpleNamespace(current_task=None, thread=None,
                                           get_task_by_class=lambda cls: login)
                engine = SimpleNamespace(exit_event=exit_event, task_executor=executor)
                pending = []

                def tick(seconds):
                    pending.append((task._start_after_login, task.enabled))
                    if mode == "cancel":
                        exit_event.set()
                    elif mode == "login" and len(pending) == 1:
                        task.enabled = True
                        task._start_after_login = False
                    elif mode == "login":
                        task.enabled = False

                exit_event.wait.side_effect = tick
                original = Mock()
                with patch("src.compat.scheduled_tasks.time.monotonic", side_effect=(0, 301)):
                    if mode in ("timeout", "timeout_stage", "modal_stuck", "cancel"):
                        with self.assertRaises(RuntimeError) as error:
                            wait_through_login(engine, original, task)
                        if mode == "modal_stuck":
                            self.assertIn("签到卡超过 12 秒", str(error.exception))
                            self.assertEqual(pending, [])
                        elif mode == "timeout_stage":
                            self.assertIn("当前阶段：更新下载中", str(error.exception))
                    else:
                        wait_through_login(engine, original, task)
                original.assert_not_called()
                self.assertTrue(exit_event.is_set())
                if mode == "login":
                    self.assertEqual(pending, [(True, False), (False, True)])
                if mode == "already logged in":
                    self.assertEqual(pending, [])

    def test_scheduled_onetime_task_propagates_failure_exit_code_and_error_log(self):
        for failed, info, expect_stop in (
            (False, {"状态": "任务完成。"}, False),
            (True, {"状态": "跑商部分流程未完成。"}, False),
            (True, {"Error": "连接中断", "需要你处理": "请检查游戏窗口"}, True),
        ):
            with self.subTest(failed=failed, info=info):
                events = []
                self.guarded_startup(events, argv=("main.py", "-t", "1", "-e"))
                onetime = SimpleNamespace(
                    name="一键完成日常", _last_run_failed=failed, info=dict(info),
                )
                stop_hwnd = Mock()
                logged_errors = []

                class OutcomeOk:
                    def __init__(self, _config):
                        self.args = {"task": 1, "exit": True}
                        self.device_manager = SimpleNamespace(stop_hwnd=stop_hwnd)

                    def start_mcp_server(self):
                        pass

                    def get_task(self, _target):
                        return onetime, False

                    def run_task(self, _target, exit_after=False):
                        events.append(("run", exit_after))

                    def wait_task(self, task=None):
                        pass

                    def quit(self):
                        events.append("quit")

                fake_logger = SimpleNamespace(
                    get_logger=lambda _name: SimpleNamespace(error=logged_errors.append),
                )
                fake_module = SimpleNamespace(OK=OutcomeOk, Logger=fake_logger)
                cfg = lambda: {"debug": False, "onetime_tasks": [  # noqa: E731
                    ["src.tasks.DailyBatchTask", "DailyBatchTask"],
                ]}
                with patch.dict(sys.modules, {"ok": fake_module}):
                    if failed:
                        with self.assertRaises(SystemExit) as exc:
                            startup.start_application(cfg)
                        self.assertEqual(startup.EXIT_STARTUP_FAILED, exc.exception.code)
                        self.assertEqual(1, len(logged_errors))
                        expected_text = info.get("需要你处理") or info.get("状态")
                        self.assertIn(expected_text, logged_errors[0])
                        self.assertEqual(int(expect_stop), stop_hwnd.call_count)
                        self.assertEqual(
                            str(startup.EXIT_STARTUP_FAILED),
                            startup.scheduled_start_failures()[0]["details"]["退出码"],
                        )
                    else:
                        startup.start_application(cfg)
                        self.assertEqual([], logged_errors)
                        stop_hwnd.assert_not_called()


def make_window() -> starter_guard.StarterWindow:
    return starter_guard.StarterWindow(
        pid=4242,
        exe_name="browndust2starter.exe",
        title="BrownDust II",
        width=302,
        height=193,
    )


class StarterWizardWatcherTest(unittest.TestCase):
    def test_wizard_notifications_follow_observed_progress(self):
        for state, expected in (
            ("wizard", (0, 0, 1, 1)),
            ("unknown", (0, 0, 0, 0)),
            ("updating", (0, 0, 0, 0)),
        ):
            now = [1000]
            notify = Mock()
            observation = StarterObservation(state, "解压", (0.5, 0.9), (4242, 1), 100)
            watcher = StarterWizardWatcher(
                grace_seconds=30,
                find_windows=lambda: [make_window()],
                notify=notify,
                observe=lambda _: observation,
                clock=lambda: now[0],
            )
            for elapsed, count in zip((0, 29, 31, 200), expected, strict=True):
                with self.subTest(state=state, elapsed=elapsed):
                    now[0] = 1000 + elapsed
                    watcher.poll_once()
                    self.assertEqual(count, notify.call_count)
            if state == "updating":
                for elapsed, next_observation in (
                    (201, replace(observation, bars=(0.5, 0.05))),
                    (400, replace(observation, io_bytes=100000)),
                ):
                    observation = next_observation
                    now[0] = 1000 + elapsed
                    watcher.poll_once()
                    self.assertEqual(watcher.latest.progress_at, now[0])


class StarterWaitPolicyTest(unittest.TestCase):
    def test_observations_control_launch_budget_and_recovery(self):
        # Each sequence uses one clock and one policy so loss of a previously seen
        # update and the subsequent game-launch grace exercise real state transitions.
        for sequence in (
            (
                (0, "updating", 0, 0, 0, "解压", False),
                (1800, "updating", 1800, 1800, 0, "解压", False),
                (1802, "absent", 1802, 0, 120, "", False),
                (1921, "absent", 1921, 0, 1, "", False),
                (1922, "absent", 1922, 0, 0, "", True),
            ),
            (
                (0, "unknown", 0, 0, 120, "", False),
                (119, "unknown", 119, 0, 1, "", False),
                (120, "unknown", 120, 0, 0, "", True),
            ),
            (
                (301, "updating", 301, 0, 0, "5 分钟", False),
                (302, "updating", 302, 302, 0, "解压", False),
            ),
            (
                (10, "updating", 10, 0, 0, "解压", False),
                (309, "unknown", 309, 0, 0, "无法读取", False),
                (310, "unknown", 310, 0, 0, "", True),
            ),
            (
                (0, "updating", 0, 0, 0, "解压", False),
                (16, "updating", 0, 0, 0, "无法读取", False),
                (301, "updating", 0, 0, 0, "", True),
            ),
            ((900, "wizard", 900, 0, 0, "安装向导", False), (902, "error", 902, 0, 0, "", True)),
        ):
            policy = StarterWaitPolicy(120, 0)
            for now, state, observed, progress, remaining, text, failed in sequence:
                with self.subTest(state=state, now=now):
                    obs = StarterObservation(
                        state, "解压", observed_at=observed, progress_at=progress
                    )
                    seconds, message, error = policy.evaluate(obs, now)
                    self.assertEqual(remaining, seconds)
                    self.assertIn(text, message)
                    self.assertEqual(failed, bool(error))


class GameWindowWaitTest(unittest.TestCase):
    def test_mcp_device_prepare_starts_cold_and_recovers_after_cancellation(self):
        from ok.core import start_controller as upstream
        from ok.core.mcp_server import LocalMcpServer

        class Controller(upstream.StartController):
            pass

        for name in ("start", "do_start", "start_device", "cancel_start"):
            setattr(Controller, name, inspect.unwrap(getattr(Controller, name)))
        module = types.SimpleNamespace(StartController=Controller, communicate=Mock())
        starter_guard._patch_start_cancellation(module)
        with patch.object(upstream, "Handler"):
            controller = Controller({"windows": {"start_exe": True}}, Mock())
        manager = Mock()
        manager.get_preferred_device.return_value = {"device": "windows", "connected": True}
        runtime = types.SimpleNamespace(task_executor=Mock(), device_manager=manager)
        app = types.SimpleNamespace(start_controller=controller)
        server = types.SimpleNamespace(runtime=runtime, runner=types.SimpleNamespace(app=app))

        def ready(**_kwargs):
            return not controller._cancel_requested.is_set()

        with patch.object(upstream.og, "device_manager", manager):
            controller._wait_until_device_ready = ready
            LocalMcpServer._prepare_device(server)
            controller._wait_until_device_ready = lambda **_: controller.cancel_start() and ready()
            with self.assertRaisesRegex(RuntimeError, "could not be started"):
                LocalMcpServer._prepare_device(server)
            controller._wait_until_device_ready = ready
            LocalMcpServer._prepare_device(server)

    def test_cancellation_stops_queued_and_waiting_starts_and_rejects_activation(self):
        from ok.core.start_controller import StartController

        for phase in ("queued", "waiting", "activation"):
            with self.subTest(phase=phase):
                # A subclass keeps ok-script's pending-task helpers (3.0.5+) while the
                # patched entry points start from the unpatched originals.
                controller_class = type(
                    "Controller",
                    (StartController,),
                    {
                        name: inspect.unwrap(getattr(StartController, name))
                        for name in ("start", "do_start", "cancel_start")
                    },
                )
                controller_class.start_device = lambda self, **_kwargs: (
                    (self.cancel_start() if phase == "waiting" else None) or True
                )
                events = Mock()
                starter_guard._patch_start_cancellation(
                    types.SimpleNamespace(
                        StartController=controller_class,
                        communicate=events,
                    )
                )
                controller = controller_class.__new__(controller_class)
                controller.starting = False
                queue = []
                controller.handler = types.SimpleNamespace(post=queue.append)
                activations = []

                def activate(*_args):
                    if not controller.start_device():
                        return False
                    self.assertFalse(controller.cancel_start())
                    activations.append(True)
                    return True

                controller._do_start = activate
                controller.start()
                if phase == "queued":
                    self.assertTrue(controller.cancel_start())
                result = queue.pop()()
                self.assertEqual(result, phase == "activation")
                self.assertEqual(activations, [True] if phase == "activation" else [])
                self.assertFalse(controller.starting)
                self.assertFalse(controller.cancel_start())
                controller.start_device = lambda **_kwargs: True
                controller.start()
                self.assertTrue(queue.pop()())
                self.assertFalse(controller.starting)

    def test_finishing_start_preserves_a_new_queued_request(self):
        from ok.core.start_controller import StartController

        original_do_start = inspect.unwrap(StartController.do_start)
        first, second = object(), object()

        def finish_first_then_queue_second(controller, task, exit_after, **kwargs):
            result = original_do_start(controller, task, exit_after, **kwargs)
            if task is first:
                controller.start(second)
            return result

        controller_class = type(
            "Controller",
            (StartController,),
            {
                "start": inspect.unwrap(StartController.start),
                "do_start": finish_first_then_queue_second,
                "cancel_start": inspect.unwrap(StartController.cancel_start),
            },
        )
        starter_guard._patch_start_cancellation(
            types.SimpleNamespace(
                StartController=controller_class,
                communicate=Mock(),
            )
        )
        controller = controller_class.__new__(controller_class)
        controller.starting = False
        queue = []
        controller.handler = types.SimpleNamespace(post=queue.append)
        controller._do_start = Mock(return_value=True)

        controller.start(first)
        self.assertTrue(queue.pop(0)())
        self.assertTrue(controller.starting)
        self.assertTrue(controller.is_task_pending(second))
        self.assertFalse(controller.start(object()))
        self.assertTrue(controller.cancel_start())
        self.assertFalse(queue.pop(0)())
        self.assertFalse(controller.starting)


class GamePathTest(unittest.TestCase):
    def test_launcher_resolution_prefers_running_then_programdata_then_registered(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            registry = root / "registered"
            programdata = root / "Neowiz/Browndust2Starter"
            for parent in (registry, programdata):
                parent.mkdir(parents=True)
                (parent / "Browndust2Starter.exe").touch()
            for running, data, expected in (
                (registry / "Browndust2Starter.exe", root, registry),
                ("", root, programdata),
                ("", root / "absent", registry),
            ):
                with (
                    self.subTest(running=running, data=data),
                    patch("src.game_path.find_running_launcher_path", return_value=str(running)),
                    patch("src.game_path._registry_install_values", return_value=[str(registry)]),
                ):
                    self.assertEqual(
                        str(expected / "Browndust2Starter.exe"),
                        resolve_launcher_exe_path(env={"PROGRAMDATA": str(data)}),
                    )
        with patch("src.game_path.resolve_launcher_exe_path", return_value=""):
            self.assertEqual("", calculate_pc_exe_path(Path("D:/Games/BrownDust II.exe")))

    def test_game_id_and_path_from_registration_and_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            game = Path(folder) / "BrownDust II.exe"
            game.touch()
            records = [
                ("10000001", folder + "-missing", game.name),
                ("10000002", folder, game.name),
            ]
            for env, registered, expected in (
                ({}, records, "10000002"),
                ({"OK_BD2_LAUNCH_GAME_ID": "10000009"}, records, "10000009"),
            ):
                with (
                    self.subTest(expected=expected),
                    patch("src.game_path._neowiz_registered_games", return_value=registered),
                ):
                    self.assertEqual(expected, get_launch_game_id(env))
            with (
                patch("src.game_path.find_running_game_path", return_value=""),
                patch("src.game_path._registry_install_values", return_value=[]),
                patch("src.game_path._neowiz_registered_games", return_value=records),
            ):
                self.assertEqual(str(game), resolve_game_exe_path(env={}))
                self.assertEqual(str(game), resolve_game_exe_path(running_path=game, env={}))

    def test_explicit_client_selection_validates_registration_and_never_changes_version(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, new = root / "Browndust2_10000001", root / "BrownDust2_10000002"
            for path, service in ((old, "bd2_gpg"), (new, "bd2")):
                path.mkdir()
                (path / "BrownDust II.exe").touch()
                (path / "launcher.settings").write_text(json.dumps({"service": service}), "utf-8")
            records = [
                ("10000001", str(old), "BrownDust II.exe"),
                ("10000002", str(new), "BrownDust II.exe"),
            ]
            with (
                patch("src.game_path._windows_drive_roots", return_value=[]),
                patch("src.game_path._neowiz_registered_games", return_value=records),
            ):
                env = {"OK_BD2_INSTALL_DIR": str(new)}
                self.assertEqual(CLIENT_002, default_launch_client(discover_client_installs(env)))
                for choice, gid in ((CLIENT_001, "10000001"), (CLIENT_002, "10000002")):
                    self.assertEqual(gid, get_launch_game_id(env, choice))
                    self.assertEqual(
                        gid,
                        game_id_for_exe(
                            str((old if gid.endswith("1") else new) / "BrownDust II.exe")
                        ),
                    )
                (new / "BrownDust II.exe").unlink()
                self.assertEqual("exe_missing", discover_client_installs(env)["10000002"].status)
                with self.assertRaises(LaunchClientError):
                    get_launch_game_id(env, CLIENT_002)
                self.assertEqual(
                    "10000009",
                    get_launch_game_id({"OK_BD2_LAUNCH_GAME_ID": "10000009"}, CLIENT_002),
                )
                (new / "BrownDust II.exe").touch()
                (new / "launcher.settings").write_text('{"service":"bd2_gpg"}', "utf-8")
                self.assertEqual(
                    "identity_mismatch", discover_client_installs(env)["10000002"].status
                )
                with self.assertRaises(LaunchClientError):
                    get_launch_game_id(env, CLIENT_002)

                shared = root / "custom"
                shared.mkdir()
                (shared / "BrownDust II.exe").touch()
                records[:] = [(gid, str(shared), exe) for gid, _, exe in records]
                installs = discover_client_installs(env)
                self.assertEqual({"identity_mismatch"}, {v.status for v in installs.values()})
                self.assertEqual("", game_id_for_exe(str(shared / "BrownDust II.exe"), installs))

    def test_client_directory_discovery_and_first_run_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, new = root / "Browndust2_10000001", root / "BrownDust2_10000002"
            old.mkdir()
            (old / "BrownDust II.exe").touch()
            records = [("10000001", str(old), "BrownDust II.exe")]
            env = {"OK_BD2_INSTALL_DIR": str(root / "absent")}
            with (
                patch("src.game_path._windows_drive_roots", return_value=[]),
                patch("src.game_path._neowiz_registered_games", return_value=records),
            ):
                self.assertEqual(CLIENT_001, default_launch_client(discover_client_installs(env)))
                new.mkdir()
                (new / "BrownDust II.exe").touch()
                installs = discover_client_installs(env)
                self.assertEqual("unregistered_dir", installs["10000002"].status)
                self.assertEqual(CLIENT_002, default_launch_client(installs))
                with self.assertRaisesRegex(LaunchClientError, "未登记"):
                    get_launch_game_id(env, CLIENT_002)
                self.assertTrue(
                    config["global_configs"][0].validator("启动客户端版本", CLIENT_002)[0]
                )
                self.assertFalse(config["global_configs"][0].validator("启动客户端版本", "auto")[0])
                records[0] = ("10000001", str(old), "other.exe")
                self.assertEqual("bad_execute", discover_client_installs(env)["10000001"].status)
                records[0] = ("10000001", str(new), "BrownDust II.exe")
                self.assertEqual(
                    "identity_mismatch", discover_client_installs(env)["10000001"].status
                )
                self.assertEqual("10000002", game_id_for_exe(str(new / "BrownDust II.exe"), {}))
                self.assertEqual(CLIENT_002, default_launch_client({}))
                (old / "launcher.settings").write_text('{"service":"bd2"}', "utf-8")
                records.clear()
                env["OK_BD2_INSTALL_DIR"] = str(old)
                # Simulate only the old installation being present.
                (new / "BrownDust II.exe").unlink()
                self.assertEqual("missing", discover_client_installs(env)["10000002"].status)
                self.assertEqual("", game_id_for_exe(str(old / "BrownDust II.exe"), {}))

    def test_drive_roots_skip_network_drives_and_unreadable_roots(self):
        from src import game_path

        checked = []
        drive_types = {"V:\\": game_path.DRIVE_REMOTE, "X:\\": game_path.DRIVE_REMOTE}

        def fake_exists(path):
            checked.append(str(path))
            if str(path) == "D:\\":
                raise OSError(1326, "logon failure")
            return str(path) in {"C:\\", "E:\\"}

        with (
            patch("src.game_path.os.name", "nt"),
            patch(
                "src.game_path._drive_type",
                side_effect=lambda path: drive_types.get(str(path), 3),
            ),
            patch.object(Path, "exists", fake_exists),
        ):
            self.assertEqual([Path("C:\\"), Path("E:\\")], game_path._windows_drive_roots())

        self.assertNotIn("V:\\", checked)
        self.assertNotIn("X:\\", checked)

    def test_starter_failure_stops_launch_but_connected_game_can_continue(self):
        from src.compat.starter_launch import LAUNCH_CLIENT, start_with_launch_mode

        for connected in (False, True):
            with self.subTest(connected=connected):
                module, original = Mock(), Mock(return_value=True)
                module.og.global_config.get_config.return_value = {LAUNCH_CLIENT: CLIENT_002}
                module.og.device_manager.get_preferred_device.return_value = {
                    "device": "windows",
                    "connected": connected,
                }
                with patch(
                    "src.compat.starter_launch.get_launch_game_id",
                    side_effect=LaunchClientError("未登记"),
                ):
                    self.assertEqual(connected, start_with_launch_mode(Mock(), module, original))
                self.assertEqual(connected, original.called)
                if not connected:
                    module.communicate.starting_emulator.emit.assert_called_once_with(
                        True, "未登记", 0
                    )


class LauncherUpdateConfigTest(unittest.TestCase):
    def starter_uri_context(self, game_id: str = "10000001"):
        return patch("src.compat.starter_launch.get_launch_game_id", return_value=game_id)

    def test_starter_execute_wrapper_forwards_uri_to_ok_script(self):
        original_execute = Mock(return_value=True)
        wrapped_execute = wrap_starter_execute(original_execute)

        options = config["global_configs"][0]
        self.assertTrue(options.config_type["Launch with DX11"]["hidden"])
        self.assertFalse(options.validator("Launch with DX11", True)[0])
        self.assertTrue(options.validator("Launch with DX11", False)[0])
        with self.starter_uri_context():
            self.assertTrue(
                wrapped_execute(
                    r"C:\ProgramData\Neowiz\Browndust2Starter\Browndust2Starter.exe",
                    start_method="start",
                )
            )
        original_execute.assert_called_once_with(
            r"C:\ProgramData\Neowiz\Browndust2Starter\Browndust2Starter.exe",
            arguments='"browndust2:games/10000001?usn=0"',
            start_method="start",
        )


class FrameworkShortcutTest(unittest.TestCase):
    def test_headless_start_leaves_shortcuts_to_the_launcher(self):
        disable_framework_shortcuts()
        with patch("pyappify.create_shortcut", create=True) as create:
            self.assertIsNone(shortcut.create_app_shortcut({}))
        create.assert_not_called()
