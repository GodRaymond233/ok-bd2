import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import win32con

from src.compat.task_topmost import TaskTopmost


class TaskTopmostTest(unittest.TestCase):
    def setUp(self):
        self.window = SimpleNamespace(hwnd=1)
        self.guard = TaskTopmost(self.window, Mock(), True)
        self.gui = self.enterContext(patch("src.compat.task_topmost.win32gui"))
        self.gui.GetWindowLong.return_value = 0
        self.enterContext(patch("src.compat.task_topmost.win32process.GetWindowThreadProcessId",
                                return_value=(1, 2)))

    def test_only_repin_if_missing_and_restore_after_last_owner(self):
        self.guard.start("first")
        self.gui.GetWindowLong.return_value = win32con.WS_EX_TOPMOST
        self.guard.check()
        self.guard.start("second")
        self.guard.stop("first")
        self.assertEqual(self.gui.SetWindowPos.call_count, 1)
        self.gui.GetWindowLong.return_value = 0
        self.guard.check()
        self.guard.stop("second")
        self.guard.check()
        self.assertEqual([c.args[1] for c in self.gui.SetWindowPos.call_args_list],
                         [win32con.HWND_TOPMOST, win32con.HWND_TOPMOST, win32con.HWND_NOTOPMOST])

    def test_no_host_change_or_unpin_of_originally_topmost_game(self):
        self.assertFalse(TaskTopmost(self.window, Mock(), False).start(1))
        self.gui.GetWindowLong.return_value = win32con.WS_EX_TOPMOST
        self.guard.start(1)
        self.guard.stop()
        self.gui.SetWindowPos.assert_not_called()

    def test_window_replacement(self):
        self.guard.start(1)
        self.window.hwnd = 2
        self.guard.check()
        self.guard.stop()
        self.assertEqual([c.args[0] for c in self.gui.SetWindowPos.call_args_list], [1, 1, 2, 2])

    def test_disconnect_restores_window_through_real_agent_protocol(self):
        import socket
        import threading

        from ok.child_session.client import AgentClient
        from ok.device.interaction_methods.child_session import ChildSessionInteraction

        from src.compat.agent import TaskAgent
        from src.compat.executor_cleanup import _pin_child_game

        agent = object.__new__(TaskAgent)
        agent.log = Mock()
        agent.window = self.window
        agent.topmost = self.guard
        agent.exit_event = threading.Event()
        agent.token = "test"
        agent.session = 1
        agent.elevated = False
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            server.settimeout(3)
            worker = threading.Thread(
                target=lambda: agent.serve_connection(server.accept()[0]), daemon=True
            )
            worker.start()
            info = {"token": agent.token, "pid": 1, "port": server.getsockname()[1]}
            interaction = ChildSessionInteraction(None, client=AgentClient("test"))
            with patch.object(AgentClient, "agent_info", return_value=info):
                pin = _pin_child_game(SimpleNamespace(interaction=interaction))
                self.assertIsNotNone(pin)
                pin.close()
            worker.join(3)
            self.assertFalse(worker.is_alive())
        self.assertEqual([c.args[1] for c in self.gui.SetWindowPos.call_args_list],
                         [win32con.HWND_TOPMOST, win32con.HWND_NOTOPMOST])

    def test_overlay_after_hover_prevents_press(self):
        from src.compat.agent import TaskInput, agent_input

        device = object.__new__(TaskInput)
        device.mouse = Mock()
        device._front = Mock()
        device._land = Mock()
        device._screen = Mock(return_value=(100, 200))
        device._blocker = Mock(return_value=7)
        device._describe = Mock(return_value="TaskbarExtendedUIFlyout")
        with self.assertRaises(agent_input.NotInFront):
            device.click(1, 100, 200)
        device.mouse.press.assert_not_called()
