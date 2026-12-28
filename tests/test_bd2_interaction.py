import logging
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import win32api
import win32con
from ok.device.intercation import PostMessageInteraction
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction import BD2Interaction as win_input
from src.interaction.BD2Interaction import (
    CLICK_MODE_BACKGROUND,
    CLICK_MODE_STANDARD,
    MAX_UNSENT_RETRIES,
    BD2Interaction,
    InputTargetChanged,
    PointerInputInterrupted,
    retry_unsent_step,
)
from src.tasks.BaseBD2Task import BaseBD2Task, task_info_snapshot
from src.tasks.BD2InputTestTask import (
    BACKGROUND_MOUSE_MOVE_KEY,
    CLICK_MODE_KEY,
    REFERENCE_POINT_MODE_KEY,
    REFERENCE_POINT_X_KEY,
    REFERENCE_POINT_Y_KEY,
    BD2BackgroundMouseClickInputTestTask,
    BD2ClickModeSelectorTask,
    BD2MouseWheelInputTestTask,
)
from src.tasks.task_notifications import log_task_completion, suppress_task_completion_notifications


class ChildSessionDeliveryTest(unittest.TestCase):
    def test_only_refused_child_click_is_classified_as_blocked(self):
        from ok.child_session.client import AgentClient

        from src.compat.child_session import (
            ChildSessionClickBlocked,
            ChildSessionInputStopped,
            request_once,
        )

        blocked = "game window is not in front (foreground: 'UnityWndClass' 'BrownDust II')"
        for cmd, message, expected in (
            ("click", blocked, ChildSessionClickBlocked),
            ("swipe", blocked, ChildSessionInputStopped),
            ("click", "input failed", ChildSessionInputStopped),
        ):
            client = AgentClient("test")
            client._connect = Mock()
            with (patch("ok.child_session.protocol.send_message") as dispatch,
                  patch("ok.child_session.protocol.read_message",
                        return_value=({"error": message}, b"")),
                  self.assertRaises(ChildSessionInputStopped) as error):
                request_once(client, cmd)
            self.assertIs(type(error.exception), expected)
            dispatch.assert_called_once()

    def test_lost_input_reply_stops_task_without_replay(self):
        from ok.child_session.client import AgentClient
        from ok.device.interaction_methods.child_session import ChildSessionInteraction

        from src.compat.child_session import ChildSessionInputStopped, request_once

        for outcome in (ConnectionResetError("lost after click"), ({}, b"")):
            with self.subTest(outcome=outcome):
                client = AgentClient("test")
                client.request = request_once.__get__(client)
                client._connect = Mock(side_effect=(OSError("before dispatch"), None))
                interaction = ChildSessionInteraction(None, client=client)
                with (patch("ok.child_session.protocol.send_message") as dispatch,
                      patch("ok.child_session.protocol.read_message", side_effect=(outcome,))):
                    with self.assertRaises(ChildSessionInputStopped):
                        interaction.click(12, 23)
                dispatch.assert_called_once()
                self.assertEqual(dispatch.call_args.args[1]["cmd"], "click")
                self.assertEqual(client._connect.call_count, 2)

    def test_read_only_request_reconnects_after_lost_reply(self):
        from ok.child_session.client import AgentClient

        from src.compat.child_session import request_once

        client = AgentClient("test")
        client._connect = Mock()
        with (patch("ok.child_session.protocol.send_message") as dispatch,
              patch("ok.child_session.protocol.read_message",
                    side_effect=(ConnectionResetError(), ({"ok": True}, b"")))):
            self.assertEqual(request_once(client, "ping"), ({"ok": True}, b""))
        self.assertEqual(dispatch.call_count, 2)


def make_interaction():
    """Build a BD2Interaction without running its device ``__init__``."""
    interaction = object.__new__(BD2Interaction)
    interaction._input_lock = threading.RLock()
    interaction._operating = False
    interaction._click_mode_provider = None
    interaction.cursor_position = (1, 2)
    calls = []
    interaction._restore_cursor = lambda: calls.append("restore_cursor")
    interaction.block_input = lambda: calls.append("block_input") or True
    interaction.unblock_input = lambda: calls.append("unblock_input") or True
    interaction._mouse_buttons_down = lambda: False
    return interaction, calls


class InputTest(unittest.TestCase):
    def test_signed_foreground_handle_passes_idle_and_settle_guards_until_focus_changes(self):
        from ok.device.capture_methods.hwnd_window import HwndWindow

        hwnd = -1407449566
        interaction, _ = make_interaction()
        wait = Mock()
        with (patch.object(win_input.win32gui, "GetForegroundWindow", return_value=hwnd) as focus,
              patch.object(win_input.win32gui, "IsWindowVisible", return_value=True)):
            interaction.require_pointer_idle((1, 2), hwnd)
            interaction.wait_for_pointer_settle(wait)
            wait.assert_called_once()
            window = object.__new__(HwndWindow)
            window.hwnd, window.hwnds = hwnd, []
            self.assertTrue(window.is_foreground())
            focus.return_value = 123
            self.assertFalse(window.is_foreground())
            with self.assertRaises(PointerInputInterrupted) as caught:
                interaction.require_pointer_idle((1, 2), hwnd)
            self.assertTrue(caught.exception.input_not_dispatched)

    def test_idle_guard_names_its_trigger_and_keeps_exact_position_check(self):
        interaction, _ = make_interaction()
        interaction.hwnd_window = SimpleNamespace(hwnd=100, top_hwnd=0)
        self.get_cursor.return_value = (990, 467)
        with (patch.object(win_input.win32gui, "GetForegroundWindow", return_value=200),
              patch.object(win_input.win32gui, "GetClassName", return_value="Overlay",
                           create=True)):
            for args, landed, pressed, detail in (
                (((990, 467), 200), None, False, None),
                (((989, 467), 200), (989, 467), False,
                 "指针应在(989, 467)，实际(990, 467)，移动后立即读到(989, 467)"),
                (((990, 467), 100), None, False, "前台由游戏窗口变为其他窗口[Overlay]"),
                (((990, 467), 200), None, True, "鼠标按键或修饰键按下"),
            ):
                with self.subTest(detail=detail):
                    interaction._mouse_buttons_down = lambda pressed=pressed: pressed
                    if detail is None:
                        interaction.require_pointer_idle(*args, landed=landed)
                        continue
                    with self.assertRaises(PointerInputInterrupted) as caught:
                        interaction.require_pointer_idle(*args, landed=landed)
                    self.assertIn(detail, str(caught.exception))
                    self.assertTrue(caught.exception.input_not_dispatched)

    def test_invalid_window_context_blocks_pointer_dispatch(self):
        interaction, _ = make_interaction()
        interaction.hwnd_window = SimpleNamespace(top_hwnd=0, hwnd=0)
        self.assertEqual((0, None, None), interaction.target_context())
        interaction.hwnd_window.hwnd = 12
        with patch.object(win_input.win32gui, "GetClientRect",
                          side_effect=win_input.WindowsError(1400, "window", "gone")):
            self.assertEqual((12, None, None), interaction.target_context())
        for valid, minimized, size in ((False, False, (0, 0, 1920, 1080)),
                                       (True, True, (0, 0, 1920, 1080)),
                                       (True, False, (0, 0, 0, 0))):
            with (self.subTest(valid=valid, minimized=minimized, size=size),
                  patch.object(win_input.win32gui, "IsWindow", return_value=valid),
                  patch.object(win_input.win32gui, "IsIconic", return_value=minimized),
                  patch.object(win_input.win32gui, "GetClientRect", return_value=size)):
                self.assertEqual((12, None, None), interaction.target_context())
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task._input_target_context = lambda: (0., (12, None, None))
        task.operate = Mock()
        action = Mock()
        for block in (False, True):
            with self.subTest(block=block), self.assertRaises(InputTargetChanged):
                task._operate_pointer_action(action, block=block, restore_cursor=False)
        action.assert_not_called()
        task.operate.assert_not_called()

    def test_unsent_retry_uses_one_budget_across_nested_actions(self):
        task = SimpleNamespace(info_set=Mock(), sleep=Mock())
        dispatched = []

        def blocked():
            dispatched.append(False)
            raise InputTargetChanged("未发送")

        def attempt():
            if not dispatched:
                blocked()
            return retry_unsent_step(task, blocked)

        with self.assertRaises(InputTargetChanged):
            retry_unsent_step(task, attempt)
        self.assertEqual(MAX_UNSENT_RETRIES + 1, len(dispatched))
        self.assertEqual(MAX_UNSENT_RETRIES, task.sleep.call_count)

        task.sleep.reset_mock()
        uncertain = InputTargetChanged("结果未知")
        uncertain.input_not_dispatched = False
        click = Mock(side_effect=uncertain)
        with self.assertRaises(InputTargetChanged):
            retry_unsent_step(task, click)
        click.assert_called_once_with()
        task.sleep.assert_not_called()

    def test_failed_result_retry_is_opt_in_bounded_and_reports_each_retry(self):
        task = SimpleNamespace(info_set=Mock(), sleep=Mock())
        failed = Mock(return_value=False)
        self.assertIs(False, retry_unsent_step(task, failed))
        failed.assert_called_once_with()
        task.sleep.assert_not_called()

        task.sleep.reset_mock()
        action = Mock(side_effect=[False, False, True])
        on_retry = Mock()
        self.assertTrue(retry_unsent_step(
            task, action, on_retry=on_retry, retry_on_result=lambda confirmed: not confirmed,
        ))
        self.assertEqual(3, action.call_count)
        self.assertEqual([call(1, MAX_UNSENT_RETRIES), call(2, MAX_UNSENT_RETRIES)],
                         on_retry.call_args_list)
        self.assertEqual(2, task.sleep.call_count)

        task.sleep.reset_mock()
        action = Mock(return_value=False)
        on_retry.reset_mock()
        self.assertFalse(retry_unsent_step(
            task, action, on_retry=on_retry, retry_on_result=lambda confirmed: not confirmed,
        ))
        self.assertEqual(MAX_UNSENT_RETRIES + 1, action.call_count)
        self.assertEqual(
            [call(used, MAX_UNSENT_RETRIES) for used in range(1, MAX_UNSENT_RETRIES + 1)],
            on_retry.call_args_list,
        )
        self.assertEqual(MAX_UNSENT_RETRIES, task.sleep.call_count)

    def test_failed_result_and_unsent_input_share_the_same_retry_budget(self):
        task = SimpleNamespace(info_set=Mock(), sleep=Mock())
        outcomes = [False, InputTargetChanged("未发送"), False, True]
        attempts = []

        def observe_and_act():
            attempts.append(len(attempts) + 1)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        on_retry = Mock()
        self.assertTrue(retry_unsent_step(
            task,
            observe_and_act,
            on_retry=on_retry,
            retry_on_result=lambda confirmed: not confirmed,
        ))
        self.assertEqual([1, 2, 3, 4], attempts)
        self.assertEqual(
            [call(used, MAX_UNSENT_RETRIES) for used in range(1, 4)],
            on_retry.call_args_list,
        )
        self.assertEqual(3, task.sleep.call_count)

        uncertain = InputTargetChanged("已发送但结果未知")
        uncertain.input_not_dispatched = False
        action = Mock(side_effect=uncertain)
        task.sleep.reset_mock()
        with self.assertRaises(InputTargetChanged):
            retry_unsent_step(
                task, action, on_retry=on_retry, retry_on_result=lambda _: True,
            )
        action.assert_called_once_with()
        task.sleep.assert_not_called()

    def setUp(self):
        self.enterContext(patch.object(win_input.logger, "error"))
        self.get_cursor = self.enterContext(
            patch.object(win_input, "GetCursorPos", return_value=(1, 2))
        )
        self.set_cursor = self.enterContext(patch.object(win_input, "SetCursorPos"))
        self.api_set = self.enterContext(patch.object(win32api, "SetCursorPos"))
        self.enterContext(patch.object(win32api, "GetCursorPos", return_value=(1, 2)))
        self.enterContext(patch.object(win32api, "GetAsyncKeyState", return_value=0))
        self.enterContext(patch.object(win_input.win32gui, "IsWindow", return_value=True))
        self.enterContext(patch.object(win_input.win32gui, "IsIconic", return_value=False))
        self.enterContext(patch.object(win_input.win32gui, "ClientToScreen",
                                      side_effect=lambda _hwnd, point: point))

    def test_standard_input_waits_for_alt_without_blocking_windows_input(self):
        interaction, calls = make_interaction()
        alt_down = True

        def read_key(key):
            return 0x8000 if key == win32con.VK_MENU and alt_down else 0

        def release_alt(_):
            nonlocal alt_down
            alt_down = False
            calls.append("released")

        with patch.object(win32api, "GetAsyncKeyState", side_effect=read_key):
            interaction.operate(
                lambda: calls.append("click"), block=True, input_wait=release_alt,
            )
        self.assertEqual(["released", "click", "restore_cursor"], calls)

    def test_child_session_drag_and_wheel_use_only_the_child_mouse(self):
        from ok.device.interaction_methods.child_session import ChildSessionInteraction

        client = Mock()
        interaction = ChildSessionInteraction(Mock(), client=client)
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task.capture_frame = lambda: np.zeros((720, 1280, 3), np.uint8)
        task.sleep = Mock()
        with patch.object(win32api, "mouse_event") as host_button:
            task.drag_client((10, 20), (60, 80), .5)
            task.scroll_client((.5, .25), -1)
            host_button.assert_not_called()
        self.api_set.assert_not_called()
        self.assertEqual(client.call.call_args_list, [
            call("swipe", from_x=10, from_y=20, to_x=60, to_y=80,
                 duration=.5, settle_time=0.0),
            call("scroll", x=640, y=180, amount=-1),
        ])

    def test_prepared_click_accepts_translation_and_rejects_stale_input_or_window_changes(self):
        for mode in (CLICK_MODE_STANDARD, CLICK_MODE_BACKGROUND):
            changes = ("window", "client", "target", "foreground", "none")
            if mode == CLICK_MODE_STANDARD:
                changes += ("held",)
            for changed in changes:
                with (
                    self.subTest(mode=mode, changed=changed),
                    patch(
                        "src.interaction.BD2Interaction.win32gui.GetForegroundWindow",
                        return_value=456,
                    ) as foreground,
                    patch(
                        "src.interaction.BD2Interaction.win32gui.GetWindowRect",
                        return_value=(0, 0, 1920, 1080),
                    ) as rect,
                    patch(
                        "src.interaction.BD2Interaction.win32gui.GetClientRect",
                        return_value=(0, 0, 1920, 1080),
                    ) as client,
                ):
                    interaction, calls = make_interaction()
                    interaction.set_click_mode_provider(lambda: mode)
                    interaction.hwnd_window = SimpleNamespace(top_hwnd=123, hwnd=123)
                    interaction._mouse_buttons_down = Mock(
                        side_effect=[True, False, False] if changed == "held" else None,
                        return_value=False,
                    )
                    task = object.__new__(BaseBD2Task)
                    task.info_set = Mock()
                    task.sleep = Mock()
                    task.click = Mock()
                    task._check_action_interval = lambda *_: True
                    task._executor = SimpleNamespace(interaction=interaction)
                    task._frame_input_context = task._input_target_context()
                    task._wait_for_input = lambda _: setattr(task, "_input_wait_seconds", 1.0)
                    if changed == "window":
                        rect.return_value = (10, 10, 1930, 1090)
                    elif changed == "client":
                        client.return_value = (0, 0, 1280, 720)
                    elif changed == "target":
                        interaction.hwnd_window.top_hwnd = 124
                    elif changed == "foreground":
                        foreground.return_value = 789
                    accepted = changed in {"foreground", "none", "window"}
                    if accepted:
                        task.operate_click(0.5, 0.5, require_fresh_target=True)
                    else:
                        with self.assertRaises(InputTargetChanged) as caught:
                            task.operate_click(0.5, 0.5, require_fresh_target=True)
                        self.assertTrue(caught.exception.input_not_dispatched)
                    self.assertEqual(int(accepted), task.click.call_count)
                    self.assertNotIn("block_input", calls)
                    self.assertFalse(interaction._operating)

    def test_capture_only_publishes_frames_from_an_accessible_input_desktop(self):
        denied = win32api.error(5, "GetCursorPos", "access denied")
        for mode in (CLICK_MODE_STANDARD, CLICK_MODE_BACKGROUND):
            for positions, count, waited in (
                ([denied, (1, 2), (1, 2)], 1, 0.25),
                ([(1, 2), denied, (1, 2), (1, 2), (1, 2)], 2, 0.25),
                ([(1, 2), (1, 2)], 1, 0.0),
            ):
                with self.subTest(mode=mode, reads=positions):
                    interaction, calls = make_interaction()
                    interaction.hwnd_window = SimpleNamespace(top_hwnd=123, hwnd=123)
                    interaction.set_click_mode_provider(lambda: mode)
                    task = object.__new__(BaseBD2Task)
                    task.info_set = Mock()
                    now = [0.0]

                    def wait(seconds):
                        now[0] += seconds

                    task._executor = SimpleNamespace(
                        interaction=interaction,
                        check_enabled=lambda: None,
                        reset_scene=lambda **_: None,
                        exit_event=SimpleNamespace(wait=wait),
                        device_manager=SimpleNamespace(capture_method="test"),
                    )
                    frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(count)]
                    task.next_frame = Mock(side_effect=frames)
                    self.get_cursor.side_effect = positions
                    with (
                        patch.object(
                            win_input.win32gui, "GetForegroundWindow", side_effect=range(100, 116)
                        ),
                        patch.object(
                            win_input.win32gui, "GetWindowRect", return_value=(0, 0, 1920, 1080)
                        ),
                        patch.object(
                            win_input.win32gui, "GetClientRect", return_value=(0, 0, 1920, 1080)
                        ),
                        patch("src.tasks.BaseBD2Task.monotonic", side_effect=lambda: now[0]),
                        patch("src.tasks.BaseBD2Task.observe_frame") as observe,
                    ):
                        self.assertIs(frames[-1], task.capture_frame())
                    observe.assert_called_once_with(task, frames[-1])
                    self.assertEqual(count, task.next_frame.call_count)
                    self.assertEqual(waited, now[0])
                    self.assertEqual(0.0, task._active_time(lambda: now[0]))
                    self.assertEqual([], calls)

    def test_operate_waits_for_mouse_and_propagates_cancellation_and_callback_errors(self):
        for name, buttons, error, expected in (
            ("held", [True, False, False], None, ["wait", "outer", "restore"]),
            ("cancel", [True], TaskDisabledException, ["wait", "restore"]),
            ("nested", [False, False, False], ValueError, ["outer", "inner", "restore"]),
        ):
            with self.subTest(scenario=name):
                interaction, calls = make_interaction()
                interaction._mouse_buttons_down = Mock(side_effect=buttons)
                interaction._restore_cursor = lambda: calls.append("restore")

                def wait(_):
                    calls.append("wait")
                    if name == "cancel":
                        raise TaskDisabledException()

                def outer():
                    calls.append("outer")
                    if name == "nested":
                        interaction.operate(lambda: calls.append("inner"), block=True)
                        self.assertTrue(interaction._operating)
                        raise ValueError("callback failed")

                with self.assertRaises(error) if error else nullcontext():
                    interaction.operate(outer, block=True, input_wait=wait)
                self.assertEqual(expected, calls)
                self.assertFalse(interaction._operating)
                self.assertTrue(interaction.wait_until_idle(0))

    def test_cursor_admission_recovers_times_out_or_propagates_cancellation(self):
        locked = win32api.error(5, "GetCursorPos", "denied")
        bad_window = win32api.error(1400, "GetCursorPos", "invalid window")
        for label, reads, writes, interruption, error, waits in (
            ("locked read", [locked, locked, (7, 8)], None, None, None, 2),
            ("locked write", None, [OSError("SetCursorPos"), None], None, None, 1),
            ("timeout", locked, None, None, TimeoutError, 120),
            ("disabled", locked, None, TaskDisabledException, TaskDisabledException, 1),
            ("finished", locked, None, FinishedException, FinishedException, 1),
            ("bad window", bad_window, None, None, win32api.error, 0),
        ):
            with self.subTest(case=label):
                interaction, calls = make_interaction()
                self.get_cursor.side_effect = (
                    chain(reads, repeat(reads[-1])) if isinstance(reads, list) else reads
                )
                self.set_cursor.reset_mock()
                self.set_cursor.side_effect = writes
                now = [0.0]

                def wait(seconds):
                    self.assertFalse(interaction._operating)
                    self.assertEqual([], calls)
                    now[0] += seconds
                    if interruption:
                        raise interruption()

                status = Mock()
                with patch.object(win_input.time, "monotonic", side_effect=lambda: now[0]):
                    with self.assertRaises(error) if error else nullcontext():
                        interaction.operate(
                            lambda: calls.append("click"),
                            block=True,
                            input_wait=wait,
                            input_status=status,
                        )
                self.assertEqual(waits * 0.25, now[0])
                self.assertFalse(interaction._operating)
                if error:
                    self.assertEqual([], calls)
                    self.set_cursor.assert_not_called()
                    self.assertEqual(0 if error is win32api.error else 1, status.call_count)
                else:
                    self.assertEqual(["click", "restore_cursor"], calls)
                    self.assertTrue(interaction._activate_required)
                    self.assertEqual((7, 8) if reads else (1, 2), interaction.cursor_position)
                    self.assertEqual(2, status.call_count)

    def test_failed_mouse_down_posts_release_once_and_propagates_error(self):
        interaction, calls = make_interaction()
        interaction.try_activate = Mock()
        interaction._dynamic_target_hwnd = 0
        interaction.hwnd_window = SimpleNamespace(top_hwnd=123, hwnd=123)
        error = win32api.error(5, "PostMessage", "access denied")
        with (
            patch.object(win_input.win32gui, "PostMessage", side_effect=[error, None]) as post,
            patch.object(win_input.time, "sleep"),
            self.assertRaises(win32api.error) as caught,
        ):
            interaction.operate(lambda: interaction.click(10, 10, move=False), block=True)
        self.assertIs(error, caught.exception)
        self.assertFalse(error.input_not_dispatched)
        self.assertEqual(
            [win32con.WM_LBUTTONDOWN, win32con.WM_LBUTTONUP],
            [c.args[1] for c in post.call_args_list],
        )
        self.assertEqual(["restore_cursor"], calls)

    def test_user_pointer_move_cancels_prepared_click_and_keeps_new_position(self):
        interaction, _ = make_interaction()
        interaction._restore_cursor = BD2Interaction._restore_cursor.__get__(interaction)
        interaction.capture = SimpleNamespace(get_abs_cords=lambda x, y: (x, y))
        interaction.try_activate = Mock()
        interaction.post = Mock()
        self.get_cursor.side_effect = [(1, 2)] * 4 + [(40, 50), (40, 50)]
        with patch.object(win_input.time, "sleep"), self.assertRaises(InputTargetChanged):
            interaction.operate(lambda: interaction.click(10, 20), block=True)
        interaction.post.assert_not_called()
        self.assertEqual([call((1, 2)), call((10, 20))], self.set_cursor.call_args_list)

    def test_pointer_retry_finishes_through_background_animation(self):
        for changed in (False, True):
            with self.subTest(changed=changed):
                interaction, _ = make_interaction()
                interaction.target_context = Mock(
                    return_value=(123, (0, 0, 100, 100), (0, 0, 100, 100)),
                )
                interaction.wait_for_pointer_settle = Mock()
                original = np.full((32, 32, 3), 100, np.uint8)
                task = object.__new__(BaseBD2Task)
                task._executor = SimpleNamespace(interaction=interaction, _last_frame=original)
                task._wait_for_input = Mock()
                task.info_set = Mock()
                task.capture_frame = Mock(return_value=original + 1 if changed else original.copy())
                action = Mock(side_effect=[PointerInputInterrupted()] * 3 + [True])
                self.assertTrue(task._operate_pointer_action(
                    action, block=True, restore_cursor=True,
                ))
                self.assertEqual(4, action.call_count)
                self.assertEqual(3, interaction.wait_for_pointer_settle.call_count)
                task.capture_frame.assert_not_called()

    def test_held_modifier_times_out_before_dispatch_and_during_settle(self):
        for settling in (False, True):
            with self.subTest(settling=settling):
                interaction, calls = make_interaction()
                interaction._user_pointer_input_active = lambda: True
                clock = [0.0]

                def wait(seconds):
                    clock[0] += seconds

                with patch.object(win_input.time, "monotonic", side_effect=lambda: clock[0]):
                    with self.assertRaises(TimeoutError) as caught:
                        if settling:
                            interaction.wait_for_pointer_settle(wait)
                        else:
                            interaction.operate(
                                lambda: calls.append("sent"), block=True, input_wait=wait,
                            )
                self.assertEqual(win_input.INPUT_WAIT_TIMEOUT, clock[0])
                self.assertTrue(caught.exception.input_not_dispatched)
                self.assertNotIn("sent", calls)

    def test_pointer_wait_does_not_finish_until_position_and_focus_are_stable(self):
        interaction, _ = make_interaction()
        self.get_cursor.side_effect = [(1, 2), (3, 4), (3, 4), (3, 4)]
        wait = Mock()
        with patch.object(
            win_input.win32gui, "GetForegroundWindow", side_effect=[100, 100, 200, 200],
        ):
            interaction.wait_for_pointer_settle(wait)
        self.assertEqual(3, wait.call_count)

    def test_click_retry_uses_the_newly_recognized_target(self):
        interaction, _ = make_interaction()
        interaction.target_context = Mock(
            return_value=(123, (0, 0, 100, 100), (0, 0, 100, 100)),
        )
        interaction.wait_for_pointer_settle = Mock()
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task._wait_for_input = Mock()
        task._check_action_interval = Mock(return_value=True)
        task.info_set = Mock()
        task.sleep = Mock()
        task.click = Mock(side_effect=[PointerInputInterrupted(), True])
        retry_target = Mock(return_value=(30, 40))
        self.assertTrue(task.operate_click(10, 20, retry_target=retry_target))
        self.assertEqual([(10, 20), (30, 40)], [entry.args for entry in task.click.call_args_list])
        retry_target.assert_called_once()

    def test_fresh_target_click_accounts_for_each_pointer_interruption_once(self):
        interaction, _ = make_interaction()
        interaction.target_context = Mock(return_value=(123, (0, 0, 100, 100), (0, 0, 100, 100)))
        interaction.wait_for_pointer_settle = Mock()
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task._check_action_interval = Mock(return_value=True)
        task.info_set = task.sleep = Mock()
        for count in (3, MAX_UNSENT_RETRIES, MAX_UNSENT_RETRIES + 1):
            interruptions = [PointerInputInterrupted() for _ in range(count)]
            task.click = Mock(side_effect=[*interruptions, True])
            points = iter(range(10, 20))

            def locate():
                return task.operate_click(next(points), 20, require_fresh_target=True)

            if count > MAX_UNSENT_RETRIES:
                with self.assertRaises(InputTargetChanged):
                    retry_unsent_step(task, locate)
            else:
                self.assertTrue(retry_unsent_step(task, locate))
            expected = min(count, MAX_UNSENT_RETRIES) + 1
            self.assertEqual(list(range(10, 10 + expected)),
                             [c.args[0] for c in task.click.call_args_list])

    def test_moving_pointer_settles_before_click_and_restores_final_position(self):
        interaction, _ = make_interaction()
        interaction._restore_cursor = BD2Interaction._restore_cursor.__get__(interaction)
        interaction.capture = SimpleNamespace(get_abs_cords=lambda x, y: (x, y))
        interaction.try_activate = Mock()
        interaction.post = Mock()
        cursor = [(1, 2)]
        self.get_cursor.side_effect = lambda: cursor[0]
        self.set_cursor.side_effect = lambda position: cursor.__setitem__(0, position)
        moved = [False]

        def pause(seconds):
            if seconds == win_input.POINTER_MOTION_PROBE_SECONDS and not moved[0]:
                cursor[0] = (40, 50)
                moved[0] = True

        wait = Mock()
        with patch.object(win_input.time, "sleep", side_effect=pause):
            interaction.operate(lambda: interaction.click(10, 20), block=True, input_wait=wait)
        wait.assert_called_once()
        self.assertEqual((40, 50), cursor[0])
        self.assertEqual((40, 50), interaction.cursor_position)
        self.assertEqual(
            [win32con.WM_MOUSEMOVE, win32con.WM_LBUTTONDOWN, win32con.WM_LBUTTONUP],
            [sent.args[0] for sent in interaction.post.call_args_list],
        )

    def test_click_uses_live_window_origin_after_translation(self):
        interaction, _ = make_interaction()
        interaction.hwnd_window = SimpleNamespace(hwnd=123, top_hwnd=123)
        interaction.capture = SimpleNamespace(get_abs_cords=Mock(return_value=(10, 20)))
        interaction.try_activate = Mock()
        interaction.post = Mock()
        cursor = [(1, 2)]
        self.get_cursor.side_effect = lambda: cursor[0]
        self.set_cursor.side_effect = lambda position: cursor.__setitem__(0, position)
        with (
            patch.object(win_input.win32gui, "ClientToScreen", return_value=(310, 420)) as convert,
            patch.object(win_input.time, "sleep"),
        ):
            interaction.operate(lambda: interaction.click(10, 20), block=True)
        convert.assert_called_once_with(123, (10, 20))
        interaction.capture.get_abs_cords.assert_not_called()
        self.assertIn(call((310, 420)), self.set_cursor.call_args_list)

    def test_fresh_target_relocates_in_retry_loop_and_preserves_explicit_guards(self):
        for wrapped, target, guard in ((False, None, None), (True, None, None),
                                       (False, None, False), (False, None, True),
                                       (False, False, None)):
            with self.subTest(wrapped=wrapped, target=target, guard=guard):
                interaction, _ = make_interaction()
                interaction.target_context = lambda: (123, 1920, 1080)
                task = object.__new__(BaseBD2Task)
                task._executor = SimpleNamespace(interaction=interaction)
                task.info_set = Mock()
                task.sleep = Mock()
                task._check_action_interval = lambda *_: True
                task.click = Mock(return_value=True)
                task._input_wait_seconds = 0
                task._frame_input_context = (0, interaction.target_context())

                def operate(action, **_):
                    if task._input_wait_seconds == 0:
                        task._input_wait_seconds = 1
                    return action()

                task.operate = operate
                reads = []

                def step():
                    reads.append(True)
                    task._frame_input_context = task._input_target_context()
                    return task.operate_click(
                        .5, .5, require_fresh_target=True,
                        retry_target=(lambda: None) if target is False else None,
                        retry_guard=(lambda: guard) if guard is not None else None,
                    )

                if guard is False or target is False or (not wrapped and guard is None):
                    with self.assertRaises(InputTargetChanged):
                        step()
                    task.click.assert_not_called()
                else:
                    self.assertTrue(retry_unsent_step(task, step) if wrapped else step())
                    task.click.assert_called_once()
                    self.assertEqual(2 if wrapped else 1, len(reads))

    def test_scroll_places_pointer_at_live_client_origin_before_wheel_delivery(self):
        interaction, _ = make_interaction()
        interaction.target_context = lambda: (123, 1920, 1080)
        interaction.capture = SimpleNamespace(get_abs_cords=Mock(return_value=(10, 20)))
        interaction.client_to_screen = Mock(return_value=(780, 940))
        interaction.force_activate = Mock()
        interaction.require_pointer_idle = Mock()
        interaction.place_cursor = Mock()
        interaction.scroll = Mock()
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task.capture_frame = lambda: np.zeros((1080, 1920, 3), np.uint8)
        task._operate_pointer_action = lambda action, **_: action()
        task.sleep = Mock()
        with patch.object(win_input.win32gui, "GetForegroundWindow", return_value=123):
            task.scroll_client((.25, .5), 1)
        interaction.client_to_screen.assert_called_once_with(480, 540)
        interaction.capture.get_abs_cords.assert_not_called()
        interaction.place_cursor.assert_called_once_with((780, 940))
        interaction.scroll.assert_called_once_with(480, 540, 1)

    def test_covered_drag_posts_only_to_game_and_releases_even_on_interruption(self):
        interaction, calls = make_interaction()
        interaction.hwnd_window = SimpleNamespace(top_hwnd=123, hwnd=123)
        interaction.try_activate = Mock()
        interaction.post = Mock()
        self.get_cursor.side_effect = lambda: interaction._cursor_target or (1, 2)
        interaction._cursor_target = None
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task._wait_for_input = task.info_set = task.sleep = Mock()
        with (patch.object(win_input.win32gui, "WindowFromPoint", return_value=200),
              patch.object(win_input.win32gui, "GetAncestor", return_value=200),
              patch.object(win_input.win32gui, "GetClientRect", return_value=(0, 0, 100, 100)),
              patch.object(win_input.win32gui, "GetClassName", return_value="cover"),
              patch("win32process.GetWindowThreadProcessId", return_value=(1, 2)),
              patch.object(win32api, "mouse_event") as event,
              patch.object(win_input.time, "sleep")):
            task.drag_client((10, 20), (30, 40))
            sent = [c.args for c in interaction.post.call_args_list]
            self.assertTrue(all(c[3] == 123 for c in sent))
            self.assertEqual(sent[1][0], win32con.WM_LBUTTONDOWN)
            self.assertEqual(sent[-1][:3], (win32con.WM_LBUTTONUP, 0, win32api.MAKELONG(30, 40)))
            self.assertIn("restore_cursor", calls)
            interaction.post.reset_mock()
            interaction.post.side_effect = [None, None, RuntimeError("move"), None]
            with self.assertRaisesRegex(RuntimeError, "move"):
                task.drag_client((10, 20), (30, 40))
            self.assertEqual(interaction.post.call_args.args[0], win32con.WM_LBUTTONUP)
            interaction.post.reset_mock()
            with (patch.object(win_input.win32gui, "IsIconic", return_value=True),
                  self.assertRaises(InputTargetChanged)):
                task.drag_client((10, 20), (30, 40))
            interaction.post.assert_not_called()
            event.assert_not_called()

    def test_native_drag_rejects_unknown_hit_and_releases_after_user_moves_pointer(self):
        for covered in (True, False):
            with self.subTest(covered=covered):
                interaction, _ = make_interaction()
                interaction.target_context = Mock(
                    return_value=(123, (0, 0, 100, 100), (0, 0, 100, 100)),
                )
                interaction.wait_for_pointer_settle = Mock()
                interaction.hwnd_window = SimpleNamespace(top_hwnd=123, hwnd=123)
                interaction.capture = SimpleNamespace(get_abs_cords=lambda x, y: (x, y))
                interaction.try_activate = Mock()
                self.get_cursor.side_effect = chain([(1, 2)] * 4, repeat((10, 20)))
                task = object.__new__(BaseBD2Task)
                task._executor = SimpleNamespace(interaction=interaction)
                task._wait_for_input = Mock()
                task.info_set = Mock()
                task.sleep = Mock()
                with (
                    patch.object(win_input.win32gui, "WindowFromPoint",
                                 return_value=0 if covered else 200),
                    patch.object(
                        win_input.win32gui, "GetAncestor", return_value=200 if covered else 123,
                    ),
                    patch.object(win32api, "mouse_event") as event,
                    patch.object(win_input.time, "sleep"),
                    self.assertRaises(InputTargetChanged if covered else RuntimeError) as caught,
                ):
                    task.drag_client((10, 20), (30, 40))
                self.assertEqual(covered, caught.exception.input_not_dispatched)
                self.assertEqual(
                    [] if covered else [win32con.MOUSEEVENTF_LEFTDOWN, win32con.MOUSEEVENTF_LEFTUP],
                    [sent.args[0] for sent in event.call_args_list],
                )

    def test_background_click_scroll_and_drag_send_only_window_input(self):
        interaction, calls = make_interaction()
        interaction.target_context = Mock(
            return_value=(123, (0, 0, 1920, 1080), (0, 0, 1920, 1080)),
        )
        interaction.set_click_mode_provider(lambda: CLICK_MODE_BACKGROUND)
        with patch.object(PostMessageInteraction, "click", autospec=True) as post:
            interaction.click(320, 540, move_back=True, down_time=0.02)
        post.assert_called_once_with(
            interaction, 320, 540, move_back=False, name=None, down_time=0.02, move=True, key="left"
        )
        self.set_cursor.assert_not_called()
        interaction.scroll = Mock()
        interaction.move = Mock()
        interaction.mouse_down = Mock()
        interaction.mouse_up = Mock()
        interaction.try_activate = Mock()
        interaction.capture = SimpleNamespace(get_abs_cords=lambda x, y: (x, y))
        task = object.__new__(BaseBD2Task)
        task._executor = SimpleNamespace(interaction=interaction)
        task.capture_frame = lambda: np.zeros((1080, 1920, 3), dtype=np.uint8)
        task._wait_for_input = Mock()
        task.info_set = Mock()
        task.sleep = Mock()
        with patch("win32api.mouse_event") as mouse, patch("time.sleep"):
            task.scroll_client((0.25, 0.5), 1, count=2)
            task.drag_client((100, 100), (200, 300), duration=0.1)
        self.api_set.assert_not_called()
        self.assertEqual([call((1, 2)), call((1, 2))], self.set_cursor.call_args_list)
        mouse.assert_not_called()
        self.assertEqual([], calls)
        self.assertEqual(2, interaction.scroll.call_count)
        interaction.scroll.assert_called_with(480, 540, 1)
        interaction.mouse_down.assert_called_once_with(100, 100)
        interaction.mouse_up.assert_called_once()
        self.assertEqual((200, 300), interaction.move.call_args.args)

    def test_activation_retries_each_background_input_until_foreground(self):
        interaction, _ = make_interaction()
        interaction._activated_hwnds = (100,)
        interaction.hwnd_window = SimpleNamespace(
            hwnd=100, top_hwnd=200, is_foreground=Mock(), visible_monitors=[]
        )
        interaction._dynamic_target_hwnd = 0
        interaction.on_visible(False)
        self.assertEqual((), interaction._activated_hwnds)
        self.assertTrue(interaction._activate_required)
        with patch.object(PostMessageInteraction, "activate", autospec=True) as activate:
            for samples, required, hwnds in (
                ([False, False], True, [100, 200]),
                ([False, True], False, [100, 200]),
                ([True], False, []),
                ([False, False], True, [100, 200]),
            ):
                with self.subTest(foreground=samples):
                    interaction.hwnd_window.is_foreground.side_effect = samples
                    activate.reset_mock()
                    interaction.try_activate()
                    self.assertEqual(required, interaction._activate_required)
                    self.assertEqual(hwnds, [c.args[-1] for c in activate.call_args_list])
        interaction.on_visible(True)
        self.assertFalse(interaction._activate_required)

    def test_input_probes_dispatch_configured_mouse_events(self):
        interaction, _ = make_interaction()
        frame = np.zeros((1080, 1920, 3), np.uint8)
        executor = SimpleNamespace(scene=None, interaction=None)
        selector = BD2ClickModeSelectorTask(executor, SimpleNamespace())
        selector.config = {CLICK_MODE_KEY: CLICK_MODE_STANDARD}
        selector.on_create()
        executor.interaction = interaction
        self.assertFalse(selector.should_trigger())
        self.assertFalse(interaction.background_click_enabled())
        selector.config[CLICK_MODE_KEY] = CLICK_MODE_BACKGROUND
        self.assertTrue(interaction.background_click_enabled())
        for kind, config, posts, scrolls in (
            (
                BD2BackgroundMouseClickInputTestTask,
                {
                    REFERENCE_POINT_MODE_KEY: True,
                    REFERENCE_POINT_X_KEY: 173,
                    REFERENCE_POINT_Y_KEY: 54,
                    BACKGROUND_MOUSE_MOVE_KEY: False,
                },
                [
                    call(
                        interaction,
                        173,
                        54,
                        move_back=False,
                        name="bd2_background_mouse_click",
                        down_time=0.02,
                        move=False,
                        key="left",
                    )
                ],
                [],
            ),
            (
                BD2MouseWheelInputTestTask,
                {},
                [
                    call(
                        interaction,
                        346,
                        538,
                        move_back=False,
                        name="bd2_mouse_wheel_focus",
                        down_time=0.02,
                        move=True,
                        key="left",
                    )
                ],
                [call(346, 538, 1)] * 9,
            ),
        ):
            with self.subTest(probe=kind.__name__):
                task = object.__new__(kind)
                task._executor = executor
                task.config = config
                task.run_input_probe = lambda _, details, action: action(frame)
                task.operate = lambda action, **_: action()
                task.sleep = Mock()
                interaction.scroll = Mock()
                with patch.object(PostMessageInteraction, "click", autospec=True) as post:
                    task.run()
                self.assertEqual(posts, post.call_args_list)
                self.assertEqual(scrolls, interaction.scroll.call_args_list)
                self.assertEqual([call(0.1)] * max(0, len(scrolls) - 1), task.sleep.call_args_list)
                self.set_cursor.assert_not_called()


class TaskFeedbackTest(unittest.TestCase):
    def test_snapshots_are_independent_during_concurrent_info_updates(self):
        for instance_lock in (False, True):
            with self.subTest(instance_lock=instance_lock):
                task = object.__new__(BaseBD2Task)
                task.info = {}
                task.logger = Mock(spec=logging.Logger)
                if instance_lock:
                    task._info_lock = threading.RLock()
                start = threading.Barrier(3)

                def update():
                    start.wait(timeout=5)
                    for i in range(300):
                        task.info_set(f"k{i % 20}", i)
                        task.info_incr("counter", 2)
                        task.info_add("added", 3)
                        task.info_add_to_list("items", i)

                def clear():
                    start.wait(timeout=5)
                    for _ in range(200):
                        task.info_clear()

                with ThreadPoolExecutor(2) as pool:
                    writes = [pool.submit(update), pool.submit(clear)]
                    start.wait(timeout=5)
                    for _ in range(200):
                        self.assertIsInstance(task_info_snapshot(task), dict)
                    for writer in writes:
                        writer.result(timeout=5)
                task.info_set("状态", "运行中")
                snapshot = task_info_snapshot(task)
                self.assertEqual("运行中", snapshot["状态"])
                snapshot["状态"] = "修改"
                self.assertEqual("运行中", task.info["状态"])

        class RacyInfo(dict):
            def keys(self):
                raise RuntimeError("dictionary changed size during iteration")

            __iter__ = keys

        self.assertEqual({}, task_info_snapshot(SimpleNamespace(info=RacyInfo(a=1))))

    def test_completion_notification_resumes_after_child_finishes(self):
        task = SimpleNamespace(log_info=Mock())
        with suppress_task_completion_notifications(task):
            log_task_completion(task, "子任务完成")
        log_task_completion(task, "任务完成")
        self.assertEqual(
            [call("子任务完成", notify=False), call("任务完成", notify=True)],
            task.log_info.call_args_list,
        )
