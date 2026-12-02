import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
from ok.child_session import protocol
from ok.device import DeviceManager as device_module

from src.child_session.agent import BD2Agent, private_json
from src.child_session.compat import (
    BD2AgentClient,
    BD2ChildSessionCapture,
    ChildAgentCommandError,
    authorize_starter_arguments,
    normalized_path,
)
from src.child_session.controller import ChildSessionController
from src.child_session.input import MouseInput, MouseInputNotSent
from src.child_session.interaction import (
    BD2ChildSessionInteraction,
    ChildInputNotSent,
    window_context,
)
from src.child_session.paradesk import ParaDeskViewer
from src.config import config
from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks.BaseBD2Task import BaseBD2Task
from tests.helpers.desktop import make_client

INFO = {"session": 3, "pid": 22, "hwnd": 44, "width": 1280, "height": 720, "exists": True}


class ChildSessionTest(unittest.TestCase):
    def interaction(self):
        window = SimpleNamespace(is_child_session=True, width=1280, height=720,
                                 info=Mock(return_value=dict(INFO)))
        capture = SimpleNamespace(hwnd_window=window, client=Mock(),
                                  input_context=window_context(INFO))
        capture.client.call.return_value = {"ok": True}
        return BD2ChildSessionInteraction(capture, window)

    def test_click_drag_and_scroll_use_only_child_agent_and_reject_changed_targets(self):
        interaction = self.interaction()
        task = BaseBD2Task.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction, method=interaction.capture)
        task.sleep = Mock()
        task.capture_frame = Mock(return_value=np.zeros((720, 1280, 3), np.uint8))
        with (
            patch("win32api.SetCursorPos") as cursor,
            patch("win32api.mouse_event") as host_mouse,
        ):
            interaction.click(10, 20)
            task.drag_client((10, 20), (30, 40), 0.1)
            task.scroll_client((0.5, 0.5), -4)
            calls = interaction.capture.client.call.call_args_list
            self.assertEqual(["click", "swipe", "scroll"],
                             [call.kwargs["operation"] for call in calls])
            for call in calls:
                self.assertEqual("bd2_mouse", call.args[0])
                self.assertEqual(list(window_context(INFO)), call.kwargs["context"])
            interaction.capture.hwnd_window.info.return_value = dict(INFO, pid=23)
            with self.assertRaises(InputTargetChanged):
                interaction.click(10, 20)
            self.assertEqual(3, interaction.capture.client.call.call_count)
            # A preview may have captured the new window while a task kept an older target.
            interaction.capture.input_context = window_context(dict(INFO, pid=23))
            task._frame_input_context = (0, window_context(INFO))
            with self.assertRaises(InputTargetChanged):
                task.operate(lambda: interaction.click(10, 20))
            task._executor.interaction = SimpleNamespace()
            with self.assertRaises(RuntimeError):
                task.drag_client((10, 20), (30, 40))
            cursor.assert_not_called()
            host_mouse.assert_not_called()

    def test_capture_attaches_only_the_context_of_the_returned_frame(self):
        client = Mock()
        window = SimpleNamespace(is_child_session=True)
        capture = BD2ChildSessionCapture(client, window, threading.Event())
        frame = np.zeros((720, 1280, 3), np.uint8)
        reply = {"w": 1280, "h": 720, "context": list(window_context(INFO))}
        client.request.return_value = reply, frame.tobytes()
        self.assertEqual(frame.shape, capture.do_get_frame().shape)
        self.assertEqual(window_context(INFO), capture.input_context)
        client.request.return_value = dict(reply, context=[3, 22, 44, 1920, 1080]), frame.tobytes()
        self.assertIsNone(capture.do_get_frame())
        self.assertIsNone(capture.input_context)
        with self.assertRaises(RuntimeError):
            capture.get_abs_cords(10, 20)

    def test_agent_limits_commands_and_does_not_dispatch_stale_coordinates(self):
        agent = BD2Agent.__new__(BD2Agent)
        agent._command_lock = threading.Lock()
        agent.window_info = Mock(return_value=dict(INFO))
        agent.input = Mock()
        agent.project_dir = "."
        for command in (
            "configure", "restart", "close_windows", "send_key", "key_down", "input_text"
        ):
            with self.subTest(command=command), self.assertRaises(ValueError):
                agent.handle(command, {})
        with patch.object(protocol, "read_json", return_value={}), patch("os.startfile") as launch:
            reply, _ = agent.handle("launch", {"path": "C:\\Windows\\System32\\cmd.exe"})
            self.assertEqual("launch_mismatch", reply["error_code"])
            launch.assert_not_called()
        reply, _ = agent.handle("bd2_mouse", {
            "context": [3, 99, 44, 1280, 720], "operation": "click", "x": 10, "y": 20,
        })
        self.assertTrue(reply["target_changed"])
        agent.input.click.assert_not_called()
        agent.handle("bd2_mouse", {"context": list(window_context(INFO)), "operation": "click",
                                    "x": 10, "y": 20})
        agent.input.click.assert_called_once_with(44, x=10, y=20)

    def test_mouse_activation_failure_never_presses_a_button(self):
        mouse = MouseInput.__new__(MouseInput)
        mouse.mouse = Mock()
        mouse.buttons = SimpleNamespace(left="left")
        with (
            patch("win32gui.GetClientRect", return_value=(0, 0, 1280, 720)),
            patch("win32gui.ClientToScreen", return_value=(10, 20)),
            patch("win32gui.GetForegroundWindow", return_value=1),
            patch("win32gui.SetForegroundWindow"),
            patch.object(mouse, "_button_down", return_value=False),
        ):
            with self.assertRaisesRegex(MouseInputNotSent, "foreground_unavailable"):
                mouse.click(44, 10, 20)
        mouse.mouse.press.assert_not_called()

    def test_mouse_recalculates_after_activation_and_rejects_a_new_overlay(self):
        mouse = MouseInput.__new__(MouseInput)
        mouse.mouse = Mock()
        mouse.buttons = SimpleNamespace(left="left")
        with (
            patch.object(mouse, "_button_down", return_value=False),
            patch("win32gui.GetClientRect", return_value=(0, 0, 1280, 720)),
            patch("win32gui.ClientToScreen", return_value=(200, 300)) as to_screen,
            patch.object(mouse, "bring_to_front") as activate,
            patch("win32gui.GetForegroundWindow", return_value=44),
            patch("win32api.GetCursorPos", return_value=(200, 300)),
            patch("win32gui.WindowFromPoint", side_effect=[44, 99, 44, 44]),
            patch("win32gui.GetAncestor", side_effect=lambda hwnd, _: hwnd),
            patch("time.sleep"),
        ):
            activate.side_effect = lambda _: not to_screen.called
            with self.assertRaisesRegex(MouseInputNotSent, "target_obscured") as blocked:
                mouse.click(44, 10, 20)
            self.assertIn("hit=99", blocked.exception.detail or "")
            mouse.mouse.press.assert_not_called()
            to_screen.reset_mock()
            mouse.click(44, 10, 20)
        mouse.mouse.press.assert_called_once_with("left")

    def test_mouse_keeps_the_blocking_window_geometry_for_diagnosis(self):
        with (
            patch("win32gui.WindowFromPoint", return_value=99),
            patch("win32gui.GetAncestor", return_value=99),
            patch("win32gui.GetClassName", return_value="TrayNotifyWnd"),
            patch(
                "win32gui.GetWindowRect",
                side_effect=[(2400, 1380, 2560, 1440), (0, 0, 2560, 1440)],
            ),
        ):
            code, detail = MouseInput._obscured(44, (2480, 1400))
        self.assertEqual("target_obscured", code)
        for expected in (
            "point=(2480, 1400)", "hit=99", "class=TrayNotifyWnd",
            "rect=(2400, 1380, 2560, 1440)", "game_rect=(0, 0, 2560, 1440)",
        ):
            self.assertIn(expected, detail)

    def test_agent_raises_the_game_above_the_taskbar_only_once(self):
        import win32con

        agent = BD2Agent.__new__(BD2Agent)
        agent.log = Mock()
        with (
            patch("win32gui.GetWindowLong", return_value=0),
            patch("win32gui.SetWindowPos") as set_pos,
        ):
            agent._keep_on_top(44)
        self.assertEqual(44, agent._topmost_hwnd)
        self.assertEqual(win32con.HWND_TOPMOST, set_pos.call_args.args[1])
        set_pos.reset_mock()
        with patch("win32gui.GetWindowLong", return_value=win32con.WS_EX_TOPMOST):
            agent._keep_on_top(44)
        set_pos.assert_not_called()
        with patch("win32gui.SetWindowPos") as restore:
            agent.restore_window_level()
        self.assertEqual(win32con.HWND_NOTOPMOST, restore.call_args.args[1])
        self.assertIsNone(agent._topmost_hwnd)

    def test_mouse_reports_an_off_screen_target_instead_of_a_fake_overlay(self):
        mouse = MouseInput.__new__(MouseInput)
        mouse.mouse = Mock()
        with (
            patch.object(mouse, "_button_down", return_value=False),
            patch.object(mouse, "bring_to_front", return_value=True),
            patch("win32gui.GetClientRect", return_value=(0, 0, 2560, 1440)),
            patch("win32gui.ClientToScreen", return_value=(3000, 1500)),
            patch("win32gui.WindowFromPoint", return_value=0),
        ):
            with self.assertRaisesRegex(MouseInputNotSent, "outside_screen") as blocked:
                mouse.click(44, 10, 20)
        self.assertIn("point=(3000, 1500)", blocked.exception.detail or "")
        mouse.mouse.press.assert_not_called()

    def test_mouse_waits_for_manual_release_and_requires_a_fresh_frame(self):
        mouse = MouseInput.__new__(MouseInput)
        mouse.mouse = Mock()
        with (
            patch.object(mouse, "_button_down", side_effect=[True, True, False]),
            patch.object(mouse, "bring_to_front") as activate,
            patch("time.sleep") as sleep,
        ):
            with self.assertRaisesRegex(MouseInputNotSent, "manual_input"):
                mouse.click(44, 10, 20)
        sleep.assert_called_once_with(.05)
        activate.assert_not_called()
        mouse.mouse.press.assert_not_called()

    def test_child_input_only_marks_explicit_predispatch_rejection_unsent(self):
        interaction = self.interaction()
        client = interaction.capture.client
        client.call.return_value = {
            "ok": False,
            "input_not_sent": "target_obscured",
            "input_not_sent_detail": "hit=99 root=99 class=GameOverlay",
        }
        with self.assertRaisesRegex(ChildInputNotSent, "遮挡.*GameOverlay"):
            interaction.click(10, 20)
        client.call.return_value = {"ok": False, "input_not_sent": "foreground_unavailable"}
        with self.assertRaisesRegex(ChildInputNotSent, "未取得前台"):
            interaction.click(10, 20)
        client.call.side_effect = protocol.AgentError("结果未知")
        with self.assertRaisesRegex(protocol.AgentError, "结果未知"):
            interaction.click(10, 20)

    def test_mouse_bring_to_front_restores_iconic_window(self):
        mouse = MouseInput.__new__(MouseInput)
        with (
            patch("win32gui.GetForegroundWindow", side_effect=[0, 44]),
            patch("win32gui.IsIconic", return_value=True),
            patch("win32gui.ShowWindow") as show,
            patch("win32gui.SetForegroundWindow") as set_fg,
        ):
            self.assertTrue(mouse.bring_to_front(44))
        show.assert_called_once_with(44, 9)
        set_fg.assert_called_once_with(44)

    def test_mouse_titlebar_fallback_never_clicks_a_borderless_window(self):
        mouse = MouseInput.__new__(MouseInput)
        mouse.mouse = Mock()
        mouse.buttons = SimpleNamespace(left="left")
        with (
            patch("win32gui.GetForegroundWindow", side_effect=[1] * 5),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.BringWindowToTop"),
            patch("win32gui.GetWindowRect", return_value=(0, 0, 800, 640)),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 640)),
            patch("time.sleep"),
        ):
            self.assertFalse(mouse.bring_to_front(44))
        mouse.mouse.press.assert_not_called()

    def test_mouse_titlebar_fallback_clicks_only_a_verified_title_bar(self):
        mouse = MouseInput.__new__(MouseInput)
        mouse.mouse = Mock()
        mouse.buttons = SimpleNamespace(left="left")
        with (
            patch("win32gui.GetForegroundWindow", side_effect=[1, 1, 1, 1, 1, 44]),
            patch("win32gui.IsIconic", return_value=False),
            patch("win32gui.SetForegroundWindow"),
            patch("win32gui.BringWindowToTop"),
            patch("win32gui.GetWindowRect", return_value=(0, 0, 800, 660)),
            patch("win32gui.GetClientRect", return_value=(0, 0, 800, 640)),
            patch("ctypes.windll.user32.SwitchToThisWindow"),
            patch("win32gui.WindowFromPoint", return_value=44),
            patch("win32gui.GetAncestor", side_effect=lambda hwnd, _: hwnd),
            patch("win32gui.SendMessageTimeout", return_value=(1, 2)) as hit_test,
            patch("win32api.GetCursorPos", return_value=(80, 12)),
            patch.object(mouse, "_button_down", return_value=False),
            patch("time.sleep"),
        ):
            self.assertTrue(mouse.bring_to_front(44))
        mouse.mouse.press.assert_called_once_with("left")
        mouse.mouse.release.assert_called_once_with("left")
        self.assertEqual(2, hit_test.call_count)

    def test_caption_click_skips_controls_and_rechecks_after_the_pointer_moves(self):
        for regions, hits, cursor, buttons in (
            ([(1, 20)], [44], (80, 12), [False]),
            ([(0, 2)], [44], (80, 12), [False]),
            ([(1, 2)], [44, 99], (80, 12), [False]),
            ([(1, 2), (1, 2)], [44, 44], (81, 12), [False]),
            ([(1, 2), (1, 2)], [44, 44], (80, 12), [False, True]),
        ):
            with self.subTest(regions=regions, hits=hits, cursor=cursor, buttons=buttons):
                mouse = MouseInput.__new__(MouseInput)
                mouse.mouse = Mock()
                mouse.buttons = SimpleNamespace(left="left")
                with (
                    patch("win32gui.GetWindowRect", return_value=(0, 0, 800, 660)),
                    patch("win32gui.GetClientRect", return_value=(0, 0, 800, 640)),
                    patch("win32gui.WindowFromPoint", side_effect=hits),
                    patch("win32gui.GetAncestor", side_effect=lambda hwnd, _: hwnd),
                    patch("win32gui.GetClassName", return_value="Overlay"),
                    patch("win32gui.SendMessageTimeout", side_effect=regions),
                    patch("win32api.GetCursorPos", return_value=cursor),
                    patch.object(mouse, "_button_down", side_effect=buttons),
                    patch("time.sleep"),
                ):
                    self.assertFalse(mouse._click_titlebar(44))
                mouse.mouse.press.assert_not_called()

    def test_starter_launch_accepts_windows_path_case_only(self):
        agent = BD2Agent.__new__(BD2Agent)
        agent._command_lock = threading.Lock()
        agent.session = 3
        agent.project_dir = "."
        configured = {
            "path": r"C:\ProgramData\Neowiz\BrownDust2Starter\Browndust2Starter.exe",
            "args": '"browndust2:games/10000002?usn=0"',
            "cwd": r"C:\ProgramData\Neowiz\BrownDust2Starter",
        }
        request = dict(configured, cwd=r"C:\ProgramData\Neowiz\Browndust2Starter")
        with (
            patch.object(protocol, "read_json", return_value={"bd2_launch": configured}),
            patch("src.compat.starter_guard.starter_preflight_warning", return_value=None),
            patch("psutil.process_iter", return_value=[]),
            patch("os.startfile") as launch,
        ):
            reply, _ = agent.handle("launch", dict(request, cwd=r"C:\Other"))
            self.assertEqual("launch_mismatch", reply["error_code"])
            launch.assert_not_called()
            reply, _ = agent.handle("launch", request)
            self.assertTrue(reply["ok"])
            launch.assert_called_once_with(
                configured["path"], arguments=configured["args"], cwd=configured["cwd"],
            )

    def test_registered_starter_path_matches_the_resolved_form(self):
        configured = normalized_path(r"C:\Games\Sub\..\Browndust2Starter.exe")
        self.assertEqual(configured, normalized_path(r"c:\games\Browndust2Starter.exe"))
        self.assertNotEqual(configured, normalized_path(r"C:\Games\Other\Browndust2Starter.exe"))

    def test_client_does_not_repeat_input_when_the_reply_is_lost(self):
        client = BD2AgentClient(".")
        client._sock, client._reader = Mock(), Mock()
        with (
            patch.object(client, "_connect"),
            patch.object(protocol, "send_message") as send,
            patch.object(protocol, "read_message", side_effect=ConnectionError),
        ):
            with self.assertRaisesRegex(protocol.AgentError, "结果未知"):
                client.call("bd2_mouse", operation="click", x=10, y=20)
        send.assert_called_once()
        self.assertIsNone(client._sock)

    def test_idle_socket_recovers_before_sending_one_command(self):
        client = BD2AgentClient(".")
        old_socket, new_socket = Mock(), Mock()
        client._sock, client._reader = old_socket, Mock()
        client._last_reply_at = 1

        def connect():
            if client._sock is None:
                client._sock, client._reader = new_socket, Mock()

        with (
            patch.object(client, "_connect", side_effect=connect) as connects,
            patch.object(protocol, "send_message") as send,
            patch.object(protocol, "read_message", side_effect=[
                ConnectionError, ({"ok": True}, b""),
            ]),
            patch("src.child_session.compat.monotonic", return_value=17),
        ):
            self.assertTrue(client.call("bd2_mouse", operation="click")["ok"])
        self.assertEqual(2, connects.call_count)
        self.assertEqual([
            call(old_socket, {"cmd": "ping"}),
            call(new_socket, {"cmd": "bd2_mouse", "operation": "click"}),
        ], send.call_args_list)

    def test_public_agent_error_preserves_specific_reason_and_open_connection(self):
        client = BD2AgentClient(".")
        client._sock = old_socket = Mock()
        with (
            patch.object(client, "_connect"),
            patch.object(protocol, "send_message"),
            patch.object(protocol, "read_message", return_value=(
                {"error_code": "close_timeout", "error": "游戏仍在运行"}, b"",
            )),
        ):
            with self.assertRaisesRegex(ChildAgentCommandError, "游戏仍在运行") as error:
                client.call("close_game")
        self.assertEqual("close_timeout", error.exception.code)
        self.assertIs(old_socket, client._sock)

    def test_request_requires_authentication_and_matching_protocol(self):
        agent = BD2Agent.__new__(BD2Agent)
        agent.exit_event = threading.Event()
        agent._connections = threading.BoundedSemaphore(4)
        agent.token = "example-test-token"
        agent.handle = Mock(return_value=({"ok": True}, None))
        for token, version in (("wrong", 1), (agent.token, -1)):
            with self.subTest(token=token, version=version):
                client, server = socket.socketpair()
                worker = threading.Thread(target=agent.serve_connection, args=(server,))
                worker.start()
                with client:
                    client.settimeout(2)
                    protocol.send_message(client, {
                        "cmd": "hello", "token": token, "version": version
                    })
                    self.assertEqual(b"", client.recv(1))
                worker.join(2)
                self.assertFalse(worker.is_alive())
        agent.handle.assert_not_called()

    def test_lifecycle_keeps_game_on_disconnect_and_requires_explicit_logoff(self):
        manager = SimpleNamespace(config={"capture": "ChildSession"}, set_capture=Mock())
        with patch("src.child_session.controller.Config", return_value={}):
            controller = ChildSessionController(manager)
        self.addCleanup(controller.close)
        controller.client = Mock()
        controller.viewer = Mock()
        viewer = controller.viewer
        controller.viewer.poll.return_value = None
        with (
            patch("src.child_session.controller.host.remove_autostart"),
            patch("src.child_session.controller.win_api.child_session_id", return_value=3),
            patch("src.child_session.controller.win_api.logoff", return_value=True) as logoff,
            patch.object(controller, "state", return_value={}),
        ):
            controller.close()
            logoff.assert_not_called()
            controller.client.try_call.assert_called_once_with("ping")
            viewer.run.assert_called_once_with("--detach")
            controller.logoff()
            logoff.assert_called_once_with(3, wait=False)
            manager.set_capture.assert_called_once_with("windows")

    def test_existing_foreign_session_is_neither_opened_nor_logged_off(self):
        controller = ChildSessionController.__new__(ChildSessionController)
        controller.lock = threading.RLock()
        controller.viewer = None
        controller.client = Mock()
        controller.client.try_call.return_value = None
        controller.disconnect = Mock()
        with (
            patch("src.child_session.controller.win_api.is_enabled", return_value=True),
            patch(
                "src.child_session.controller.win_api.in_child_session", return_value=(False, ""),
            ),
            patch("src.child_session.controller.win_api.child_session_id", return_value=3),
            patch("src.child_session.controller.subprocess.Popen") as launch,
            patch("src.child_session.controller.win_api.logoff") as logoff,
        ):
            for action in (controller.connect, controller.logoff):
                with self.assertRaisesRegex(ValueError, "已被占用"):
                    action()
            launch.assert_not_called()
            logoff.assert_not_called()
            controller.disconnect.assert_not_called()

    def test_auto_open_waits_for_agent_and_uses_manual_viewer(self):
        controller = ChildSessionController.__new__(ChildSessionController)
        controller.manager = Mock()
        controller.viewer = None
        controller.client = Mock()
        controller.client.try_call.side_effect = [None, {"ok": True}]
        viewer = Mock()
        viewer.poll.return_value = None
        controller.connect = Mock(side_effect=lambda **_: setattr(controller, "viewer", viewer))
        controller.disconnect = Mock()
        cancel = threading.Event()
        with (
            patch("src.child_session.controller.win_api.is_enabled", return_value=True),
            patch("src.child_session.controller.win_api.child_session_id", return_value=7),
        ):
            self.assertTrue(controller.prepare_start(cancel, Mock()))
        controller.connect.assert_called_once_with(view_only=False, select_capture=False)
        viewer.compact_preview.assert_called_once_with()
        controller.manager.set_capture.assert_called_once_with("ChildSession")
        controller.disconnect.assert_not_called()

    def test_logged_in_preview_compacts_before_scheduler_fallback_and_agent_handshake(self):
        controller = ChildSessionController.__new__(ChildSessionController)
        controller.project = "project"
        controller.manager = Mock()
        controller.viewer = None
        controller.client = Mock()
        viewer = Mock()
        viewer.poll.return_value = None
        controller.connect = Mock(side_effect=lambda **_: setattr(controller, "viewer", viewer))
        controller.disconnect = Mock()
        time_now = [0.0]
        events = []
        viewer.compact_preview.side_effect = lambda: events.append("compact")
        cancel = threading.Event()

        def advance(seconds):
            time_now[0] += seconds

        def ping(_):
            events.append("ping")
            return {"ok": True} if "start" in events else None

        controller.client.try_call.side_effect = ping
        launcher = MagicMock()
        launcher.return_value.__enter__.side_effect = lambda *_: events.append("start")
        with (
            patch.object(cancel, "wait", side_effect=advance),
            patch.object(controller, "viewer_python", return_value="pythonw.exe"),
            patch("src.child_session.controller.monotonic", side_effect=lambda: time_now[0]),
            patch("src.child_session.controller.win_api.is_enabled", return_value=True),
            patch("src.child_session.controller.win_api.child_session_id", return_value=7),
            patch("src.child_session.controller.launch_agent_in_session", launcher),
        ):
            self.assertTrue(controller.prepare_start(cancel, Mock()))
        self.assertEqual("compact", events[0])
        self.assertLess(events.index("ping"), events.index("start"))
        launcher.assert_called_once_with("project", "pythonw.exe", 7)
        launcher.return_value.__exit__.assert_called_once()
        controller.manager.set_capture.assert_called_once_with("ChildSession")
        controller.disconnect.assert_not_called()

    def test_paradesk_viewer_uses_official_start_and_manual_mode_commands(self):
        executable = Path("ParaDesk.exe").resolve()
        with (
            patch.object(ParaDeskViewer, "find_executable", return_value=executable),
            patch.object(ParaDeskViewer, "run", return_value=0) as cli,
            patch("src.child_session.paradesk.win_api.child_session_id", return_value=None),
            patch("src.child_session.paradesk.subprocess.Popen") as launch,
        ):
            launch.return_value.poll.side_effect = [None, 0]
            viewer = ParaDeskViewer(".", view_only=False, expected_session=None)
            self.assertIsNone(viewer.poll())
            self.assertFalse(viewer.connected)
            self.assertIsNone(viewer.poll())
            self.assertTrue(viewer.connected)
            self.assertEqual([executable, "--start", "--wait", "--json"], launch.call_args.args[0])
            cli.assert_any_call("--view-only", "off")
            cli.assert_called_with("--topmost", "off")

    def test_optional_preview_compaction_preserves_connection_on_old_or_unresponsive_paradesk(self):
        viewer = object.__new__(ParaDeskViewer)
        viewer.connected = True
        for result in (2, RuntimeError("timeout")):
            with self.subTest(result=result), self.assertLogs("src.child_session.paradesk"):
                viewer.run = Mock(side_effect=[result])
                viewer.compact_preview()
                viewer.run.assert_called_once_with("--compact-preview")
                self.assertTrue(viewer.connected)

    def test_auto_open_cancellation_closes_only_the_new_viewer(self):
        controller = ChildSessionController.__new__(ChildSessionController)
        controller.manager = Mock()
        controller.viewer = None
        controller.client = Mock()
        cancel = threading.Event()
        controller.client.try_call.side_effect = lambda *_: cancel.set()
        viewer = Mock()
        viewer.poll.return_value = None
        controller.connect = Mock(side_effect=lambda **_: setattr(controller, "viewer", viewer))
        controller.disconnect = Mock()
        with (
            patch("src.child_session.controller.win_api.is_enabled", return_value=True),
            patch("src.child_session.controller.win_api.child_session_id", return_value=7),
        ):
            self.assertFalse(controller.prepare_start(cancel, Mock()))
        controller.manager.set_capture.assert_not_called()
        controller.disconnect.assert_called_once()

    def test_agent_state_file_is_private_to_the_current_user(self):
        import win32security

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "agent.json")
            private_json(path, {"token": "test-token"})
            self.assertEqual({"token": "test-token"}, json.loads(Path(path).read_text()))
            descriptor = win32security.GetFileSecurity(
                path, win32security.DACL_SECURITY_INFORMATION
            )
            acl = descriptor.GetSecurityDescriptorDacl()
            self.assertEqual(1, acl.GetAceCount())

    def test_child_capture_and_input_stay_paired(self):
        self.assertTrue(config["child_session"])
        manager = device_module.DeviceManager.__new__(device_module.DeviceManager)
        manager.config = {"capture": "ChildSession", "interaction": "ChildSession"}
        with self.assertRaises(ValueError):
            manager.set_interaction("BD2Interaction")
        manager.config["capture"] = "windows"
        with self.assertRaises(ValueError):
            manager.set_interaction("ChildSession")

    def test_child_starter_keeps_uri_and_accepts_remote_window_identity(self):
        from ok.core import start_controller

        from src.compat import starter_guard
        from src.compat.starter_launch import starter_launch_uri
        from src.compat.starter_update import StarterObservation

        window = SimpleNamespace(is_child_session=True, hwnd=0, exists=True,
                                 width=1920, height=1080, capture_target_signature=(44, 1920, 1080),
                                 do_update_window_size=Mock())
        manager = Mock(hwnd_window=window)
        manager.get_exe_path.return_value = "C:\\Games\\Browndust2Starter.exe"
        manager.uses_child_session.return_value = True
        controller = SimpleNamespace()
        controller.config = {"windows": {}}
        controller.start_timeout = 10
        controller.exit_event = threading.Event()
        controller._cancel_requested = threading.Event()
        controller.STARTED_WINDOW_MIN_SIZE = (1280, 720)
        controller.STARTED_WINDOW_STABLE_SECONDS = 1
        controller.STARTED_WINDOW_POLL_INTERVAL = 0
        remote = Mock()
        remote.__enter__ = Mock(return_value=remote)
        remote.__exit__ = Mock(return_value=False)
        remote.latest = StarterObservation()
        module = SimpleNamespace(og=SimpleNamespace(device_manager=manager), communicate=Mock())
        with (
            patch.object(start_controller.og, "device_manager", manager),
            patch.object(start_controller.og, "global_config") as global_config,
            patch("src.child_session.compat.RemoteStarterWatcher", return_value=remote),
            patch.object(starter_guard, "StarterWizardWatcher") as host_watcher,
            patch.object(starter_guard, "monotonic", side_effect=[0, 0, 2]),
            patch.object(protocol, "config_file", return_value="viewer-config"),
            patch.object(protocol, "read_json", return_value={"bd2_launch": {
                "path": manager.get_exe_path.return_value, "cwd": "C:\\Games",
            }}),
            patch("src.child_session.agent.private_json") as write_config,
        ):
            for dx11 in (False, True):
                global_config.get_config.return_value = {"Launch with DX11": dx11}
                args = start_controller.StartController._launch_arguments(
                    controller, {"device": "windows"}
                )
                flags = " -dx11 -d3d11 -force-d3d11" if dx11 else ""
                self.assertEqual(f'"{starter_launch_uri()}"{flags}', args)
                launch = write_config.call_args.args[1]["bd2_launch"]
                self.assertEqual(args, launch["args"])
            with self.assertRaisesRegex(ValueError, "启动路径已变化"):
                authorize_starter_arguments(".", "C:\\Other\\Other.exe", "")
            self.assertTrue(starter_guard._wait_for_game_window(controller, module))
            host_watcher.assert_not_called()

    def test_desktop_rejects_logoff_without_confirmation_and_while_a_task_runs(self):
        client = make_client(self)
        runtime = client.app.state.runtime
        runtime.child_session = Mock()
        url = "/api/bd2/child-session/logoff"
        self.assertEqual(400, client.post(url, json={}).status_code)
        runtime.child_session.logoff.assert_not_called()
        self.executor.current_task = object()
        self.assertEqual(400, client.post(url, json={"confirm": True}).status_code)
        runtime.child_session.logoff.assert_not_called()
