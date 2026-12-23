import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.interaction import BD2Interaction as win_input
from src.scene.BD2Scene import IDLE_CAPTURE_SECONDS, BD2Scene
from src.tasks.ActivityDailyTask import ActivityDailyTask
from src.tasks.BaseBD2Task import BaseBD2Task, HomeModalStuck
from src.tasks.map_trade.models import MapPageMode, NavigationResult, ScreenState
from src.tasks.map_trade.navigator import Navigator
from src.tasks.MapTradeTask import MapTradeTask
from src.utils.activity_screen import QUICK_BUTTON_BOUNDS, QUICK_BUTTON_TEXT_BOUNDS
from tests import test_bd2_interaction as pointer
from tests import test_equipment_and_activity_daily as activity
from tests import test_home_and_modals as home

ROOT = Path(__file__).resolve().parents[1]
win32con = win_input.win32con


class ClickDeliveryTest(unittest.TestCase):
    setUp = pointer.InputTest.setUp

    def click(self, *, move=True, root=100, foreground=100, cursor=None):
        interaction, _ = pointer.make_interaction()
        interaction.hwnd_window = SimpleNamespace(hwnd=100, top_hwnd=0)
        interaction.capture = SimpleNamespace(get_abs_cords=lambda x, y: (x, y))
        interaction.try_activate = Mock()
        interaction.post = Mock()
        spot = [(1, 2)]
        self.get_cursor.side_effect = lambda: cursor or spot[0]
        self.set_cursor.side_effect = lambda point: spot.__setitem__(0, point)
        with (patch.object(win_input.win32gui, "GetForegroundWindow", return_value=foreground),
              patch.object(win_input.win32gui, "WindowFromPoint", return_value=root),
              patch.object(win_input.win32gui, "GetAncestor", return_value=root),
              patch.object(win_input.win32gui, "GetClassName", return_value="Cover"),
              patch.object(win_input.time, "sleep")):
            try:
                interaction.click(10, 20, move=move)
            except win_input.PointerInputInterrupted:
                pass
        return interaction, [sent.args for sent in interaction.post.call_args_list]

    def test_move_precedes_press_at_the_same_point(self):
        for root in (100, 300):
            _, sent = self.click(root=root)
            self.assertEqual([win32con.WM_MOUSEMOVE, win32con.WM_LBUTTONDOWN,
                              win32con.WM_LBUTTONUP], [args[0] for args in sent])
            self.assertEqual(0, sent[0][1])
            self.assertEqual(sent[1][2], sent[0][2])

    def test_refused_or_stationary_click_sends_no_move(self):
        self.assertEqual([], self.click(cursor=(40, 50))[1])
        self.assertEqual([win32con.WM_LBUTTONDOWN, win32con.WM_LBUTTONUP],
                         [args[0] for args in self.click(move=False)[1]])

    def test_delivery_names_focus_and_cover_without_changing_input(self):
        for foreground, root, expected in (
            (100, 100, "正式，前台=游戏窗口，点位可见"),
            (200, 100, "正式，前台=其他窗口[Cover]，点位可见"),
            (200, 300, "正式，前台=其他窗口[Cover]，点位被其他窗口[Cover]遮挡"),
            (100, 0, "正式，前台=游戏窗口，点位窗口未知"),
        ):
            interaction, sent = self.click(foreground=foreground, root=root)
            self.assertEqual(3, len(sent))
            self.assertEqual(expected, interaction.last_click_delivery)


class CaptureTest(unittest.TestCase):
    def test_missing_frame_names_only_an_undersized_window(self):
        task = object.__new__(BaseBD2Task)
        for size, named in (((1279, 719), True), ((1280, 719), True), ((1280, 720), False),
                            ((1920, 1080), False), ((0, 0), False)):
            window = SimpleNamespace(width=size[0], height=size[1])
            task._executor = SimpleNamespace(device_manager=SimpleNamespace(hwnd_window=window))
            message = task._missing_frame_message()
            self.assertTrue(message.startswith("未能从 BD2 截取画面。"))
            self.assertEqual(named, f"{size[0]}×{size[1]}" in message)

    def test_idle_probe_is_bounded_and_backs_off_until_a_frame_returns(self):
        class Probe:
            frame, calls = None, []

            def get_frame_for_probe(self, timeout):
                self.calls.append(timeout)
                return self.frame

        scene, probe, delays = BD2Scene(), Probe(), []
        with patch("src.scene.BD2Scene.monotonic", return_value=100.0):
            for _ in range(6):
                self.assertIsNone(scene._idle_frame(probe))
                delays.append(scene._next_idle_capture - 100.0)
            probe.frame = np.zeros((20, 20, 3), np.uint8)
            self.assertIs(probe.frame, scene._idle_frame(probe))
        self.assertEqual([4, 8, 16, 30, 30, 30], delays)
        self.assertEqual(0, scene._next_idle_capture)
        self.assertEqual({IDLE_CAPTURE_SECONDS}, set(probe.calls))
        self.assertEqual(0, scene._idle_capture_misses)


class LoginCalendarTest(unittest.TestCase):
    def dismiss(self, swallowed, reread=True):
        clock = home.FakeClock()
        clock.sleep(10)
        panel = home._popup_frame(with_glyph=False)
        panel[:, :round(home.WIDTH * .03)] = 30
        panel[:, round(home.WIDTH * .16):home.REAL_PANEL[0]] = 195
        task = self.task = home.home_task()
        after = home._dimmed_frame(250)
        with (patch("src.tasks.BaseBD2Task.monotonic", clock),
              patch("src.tasks.BaseBD2Task.time.monotonic_ns", return_value=123)):
            for _ in range(6):
                frame = panel if len(task.clicks) <= swallowed else after
                if frame is after:
                    return task
                task._dismiss_login_calendar(frame, "登录", reread or not task.clicks)
                clock.sleep(1.1)
        return task

    def test_one_swallowed_click_is_supplemented_once(self):
        self.assertEqual(1, len(self.dismiss(0).clicks))
        self.assertEqual([(.01, .5)] * 2, self.dismiss(1).clicks)

    def test_second_miss_or_unread_calendar_stops_without_more_clicks(self):
        for reread, clicks in ((True, 2), (False, 1)):
            with self.assertRaisesRegex(HomeModalStuck, "请手动检查"):
                self.dismiss(9, reread)
            self.assertEqual(clicks, len(self.task.clicks))


class FieldMapTest(unittest.TestCase):
    def navigator(self, headers, *, small=True, mode=MapPageMode.UNKNOWN, battle=False, dark=False):
        nav = object.__new__(Navigator)
        nav.task = SimpleNamespace(operate_click=Mock(), sleep=Mock())
        nav.vision = SimpleNamespace(capture=lambda: np.full((9, 9, 3), 0 if dark else 90, "u1"))
        nav._status = Mock()
        nav._field_map_header = lambda *_: headers[min(nav.task.operate_click.call_count,
                                                       len(headers)) - 1]
        nav._detect_map_page_mode = lambda _: SimpleNamespace(mode=mode, header_text="")
        nav._optional_match = lambda *_: object() if small else None
        nav._field_battle_visible = lambda _: battle
        return nav

    def test_only_a_confirmed_field_gets_one_more_click(self):
        for headers, extra, clicks, result in (
            (["战斗区域1"], {}, 1, "战斗区域1"),
            (["", "战斗区域1"], {}, 2, "战斗区域1"),
            (["", "", "战斗区域1"], {}, 2, None),
            (["", "战斗区域1"], {"small": False}, 1, None),
            (["", "战斗区域1"], {"battle": True}, 1, None),
            (["", "战斗区域1"], {"dark": True}, 1, None),
            (["", "战斗区域1"], {"mode": MapPageMode.GENERATE_TELEPORT}, 1, None),
        ):
            with (self.subTest(headers=headers, extra=extra),
                  patch("src.tasks.map_trade.navigator_sandbox.WALK_MAP_OPEN_TIMEOUT", 0)):
                nav = self.navigator(headers, **extra)
                self.assertEqual(result, nav._open_field_map())
                self.assertEqual(clicks, nav.task.operate_click.call_count)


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


class TelemetryTest(unittest.TestCase):
    def test_openvino_loads_with_its_telemetry_client_blocked(self):
        code = ("import src, sys, openvino; "
                "assert sys.modules['openvino_telemetry'] is None")
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)


class CardMenuRetryTest(unittest.TestCase):
    def _nav(self, states, *, spinner_frames=(), clock_step=0.5):
        now = [0.0]

        def clock():
            return now[0]

        def sleep(seconds):
            now[0] += seconds

        frame = np.full((36, 64, 3), 120, dtype=np.uint8)
        index = [0]
        seq = list(states)

        def capture():
            i = min(index[0], len(seq) - 1)
            index[0] += 1
            return seq[i][1] if isinstance(seq[i], tuple) else frame

        def classify(_frame):
            i = min(max(0, index[0] - 1), len(seq) - 1)
            item = seq[i]
            return item[0] if isinstance(item, tuple) else item

        task = SimpleNamespace(
            config={"加载页面等待秒数": 15.0},
            sleep=sleep,
            info_set=Mock(),
            log_info=Mock(),
            log_warning=Mock(),
            _handle_recent_cartridge_special_pages=Mock(return_value=None),
        )
        vision = SimpleNamespace(capture=capture, click_client=Mock())
        nav = Navigator(task, vision)
        nav.classify = classify
        nav._black_frame = lambda f: bool(np.max(f) < 5)
        nav._field_battle_visible = Mock(return_value=False)
        nav._auto_moving = Mock(return_value=False)
        nav._handle_story_card_intermediate = Mock(return_value=False)
        return nav, clock, now, index, spinner_frames

    def test_story_card_menu_retry_limits_loading_spinner_and_recheck(self):
        bright = np.full((36, 64, 3), 120, dtype=np.uint8)
        black = np.zeros((36, 64, 3), dtype=np.uint8)
        for case, states, retry_returns, spinner_at, want_ok, want_retries in (
            ("second_click_enters",
             [(ScreenState.CARD_MENU, bright)] * 8
             + [(ScreenState.SANDBOX, bright)] * 3,
             [True], (), True, 1),
            ("third_click_enters",
             [(ScreenState.CARD_MENU, bright)] * 16
             + [(ScreenState.SANDBOX, bright)] * 3,
             [True, True], (), True, 2),
            ("never_leaves_caps_at_two",
             [(ScreenState.CARD_MENU, bright)] * 40,
             [True, True, True], (), False, 2),
            ("slow_loading_never_retries",
             [(ScreenState.CARD_MENU, bright)] * 2
             + [(ScreenState.LOADING, black)] * 2
             + [(ScreenState.CARD_MENU, bright)] * 10
             + [(ScreenState.SANDBOX, bright)] * 3,
             [True], (), True, 0),
            ("spinner_blocks_retry_until_fresh_wait",
             [(ScreenState.CARD_MENU, bright)] * 10
             + [(ScreenState.SANDBOX, bright)] * 3,
             [True], (0, 1, 2, 3, 4, 5, 6, 7), True, 0),
            ("badge_recheck_failed_stops_immediately",
             [(ScreenState.CARD_MENU, bright)] * 20,
             [None], (), False, 1),
        ):
            with self.subTest(case=case):
                nav, clock, _now, index, _ = self._nav(states)
                calls = []

                def retry_cb(_frame, *, _calls=calls, _rets=tuple(retry_returns)):
                    _calls.append(clock())
                    return _rets[min(len(_calls) - 1, len(_rets) - 1)]

                def spinner(_frame, *, _at=frozenset(spinner_at), _idx=index):
                    return (_idx[0] - 1) in _at

                with (
                    patch("src.tasks.map_trade.navigator_sandbox.monotonic", clock),
                    patch("src.tasks.map_trade.navigator_sandbox.network_spinner_visible", spinner),
                ):
                    res = nav._wait_for_story_sandbox(
                        12, timeout=15.0, interval=0.5, retry_card_menu=retry_cb,
                    )
                self.assertIs(want_ok, res.success)
                self.assertEqual(want_retries, len(calls))

    def test_wait_for_story_sandbox_without_callback_never_retries(self):
        bright = np.full((36, 64, 3), 120, dtype=np.uint8)
        nav, clock, _, _, _ = self._nav([(ScreenState.CARD_MENU, bright)] * 12)
        with (
            patch("src.tasks.map_trade.navigator_sandbox.monotonic", clock),
            patch("src.tasks.map_trade.navigator_sandbox.network_spinner_visible",
                  return_value=False),
        ):
            res = nav._wait_for_story_sandbox(12, timeout=5.0, interval=0.5)
        self.assertFalse(res.success)
        nav.vision.click_client.assert_not_called()

    def test_trade_card_confirms_leaving_menu_with_bounded_retry(self):
        bright = np.full((36, 64, 3), 120, dtype=np.uint8)
        badge = SimpleNamespace(best=SimpleNamespace(result=SimpleNamespace(center=(500, 400))))
        for case, menu_seq, reconfirm, want_ok, want_clicks in (
            ("leaves_immediately", [False], (bright, badge), True, 0),
            ("retries_once_then_leaves", [True] * 8 + [False], (bright, badge), True, 1),
            ("badge_lost_stops", [True] * 12, None, False, 0),
            ("stuck_caps_at_two", [True] * 30, (bright, badge), False, 2),
        ):
            with self.subTest(case=case):
                now = [0.0]
                idx = [0]

                def clock():
                    return now[0]

                def sleep(s):
                    now[0] += s

                task = SimpleNamespace(sleep=sleep, info_set=Mock(), log_warning=Mock())
                vision = SimpleNamespace(capture=lambda: bright, click_client=Mock())
                nav = Navigator(task, vision)
                nav._black_frame = Mock(return_value=False)

                def visible(_f, *, _seq=menu_seq, _i=idx):
                    val = _seq[min(_i[0], len(_seq) - 1)]
                    _i[0] += 1
                    return val

                nav._card_menu_visible = visible
                nav._confirm_story_badge_before_click = Mock(return_value=reconfirm)
                with (
                    patch("src.tasks.map_trade.navigator_trade.monotonic", clock),
                    patch("src.tasks.map_trade.navigator_trade.network_spinner_visible",
                          return_value=False),
                ):
                    res = nav._confirm_left_trade_card_menu("Q_sp6", badge)
                self.assertIs(want_ok, res.success)
                self.assertEqual(want_clicks, vision.click_client.call_count)


class BlankSaleListTest(unittest.TestCase):
    def _sale_trader(self, grid_seq, *, title="出售", dialog="", spinner=False):
        from tests import test_map_trade_trader as trade_test

        trader = trade_test.create_trader()
        trader.task.sleep = Mock()
        trader.task.log_info = Mock()
        trader.task.log_warning = Mock()
        trader.task.info_set = Mock()
        frame = np.zeros((1080, 1920, 3), np.uint8)
        trader.vision.capture = Mock(return_value=frame)
        grids = iter(grid_seq)
        last_grid = [grid_seq[-1]]

        def ocr_text(_frame, name, **_kwargs):
            if "商品区" in name:
                val = next(grids, last_grid[0])
                last_grid[0] = val
                return val
            if "标题" in name or "继续页面" in name:
                return title
            if "弹窗" in name:
                return dialog
            return ""

        trader.vision.ocr_text = ocr_text
        return trader, spinner

    def test_blank_grid_refreshes_once_and_recovers_or_fails_safely(self):
        # 空白后刷新恢复
        trader, _ = self._sale_trader(["", "", "", "食物"])
        trader.refresh_shop_cartridge = Mock(return_value=True)
        with patch("src.tasks.map_trade.trader_sell.network_spinner_visible", return_value=False):
            self.assertTrue(trader._ensure_cartridge_goods_loaded("S5"))
        trader.refresh_shop_cartridge.assert_called_once_with("S5")
        self.assertTrue(trader._sale_goods_ready)

        # 转圈时不触发刷新
        trader, _ = self._sale_trader(["", "", ""])
        trader.refresh_shop_cartridge = Mock(return_value=True)
        with patch("src.tasks.map_trade.trader_sell.network_spinner_visible", return_value=True):
            self.assertFalse(trader._ensure_cartridge_goods_loaded("S5"))
        trader.refresh_shop_cartridge.assert_not_called()
        self.assertEqual("unreadable", trader._last_sale_grid_state)

        # 刷新后仍空白：同卡带最多刷新一次，无未决出售时继续下一张卡带
        from src.tasks import run_history
        from src.tasks.map_trade.models import CalendarEntry

        trader, _ = self._sale_trader(["", "", "", "", "", "", "食物"])
        trader.select_shop_tab = Mock(return_value=True)
        trader.refresh_shop_cartridge = Mock(return_value=True)
        trader._sell_selected_entry = Mock(return_value=True)
        entries = [
            CalendarEntry("兽肉", "S3"),
            CalendarEntry("小麦", "S3"),
            CalendarEntry("海苔", "S13"),
        ]
        store = SimpleNamespace(pending_stages=Mock(return_value=[]))
        with (
            patch.object(run_history, "default_store", return_value=store),
            patch("src.tasks.map_trade.trader_sell.network_spinner_visible", return_value=False),
        ):
            self.assertFalse(trader._sell_resolved_entries(entries))
        trader.refresh_shop_cartridge.assert_called_once_with("S3")
        self.assertEqual("未出售：出售清单未加载", trader._sale_not_sold[entries[0]])
        self.assertEqual("未出售：出售清单未加载", trader._sale_not_sold[entries[1]])
        trader._sell_selected_entry.assert_called_once_with(entries[2])

    def test_blank_grid_never_settles_pending_sale(self):
        from src.tasks import run_history
        from src.tasks.map_trade.models import CalendarEntry
        from tests import test_map_trade_trader as trade_test

        entry = CalendarEntry("兽肉", "S3")
        frame = np.zeros((1080, 1920, 3), np.uint8)
        # 1) 真实搜索路径：标题区有 OCR 框但商品区完全空白 -> 不置 empty、不结清 pending
        clock = trade_test.FakeClock()
        trader = trade_test.sale_harness()
        trader.task.sleep = clock.sleep
        trader.vision.capture = Mock(return_value=frame)
        # 坐标 (260, 50) 位于顶部标题栏，落在 SALE_ITEMS_GRID_REGION 外
        trader.vision.ocr_boxes = Mock(return_value=[trade_test.text_box("出售", 260, 40, 60, 24)])
        stage = "出售:S3:兽肉"
        saved = {"state": "pending", "evidence": {"owned": 100, "selected": 10}}
        save_mock = Mock()
        with (
            patch("src.tasks.map_trade.trader_sell.monotonic", clock),
            patch.object(run_history, "read_stage", return_value=saved),
            patch.object(run_history, "save_stage", save_mock),
            patch.object(run_history, "default_store",
                         return_value=SimpleNamespace(pending_stages=Mock(return_value=[stage]))),
        ):
            self.assertFalse(trader._sell_selected_entry(entry))
        save_mock.assert_not_called()
        self.assertFalse(trader._last_sale_unavailable)
        self.assertIn("出售清单未加载", trader._last_sale_reason)
        self.assertFalse(trader._sale_goods_ready)

        # 2) _sale_goods_ready=False 时即使 _last_sale_page_empty=True 也不得结清 pending
        trader._sale_goods_ready = False

        def force_empty(_entry):
            trader._last_sale_page_empty = True
            return None

        trader._wait_sale_item_candidates = force_empty
        with (
            patch.object(run_history, "read_stage", return_value=saved),
            patch.object(run_history, "save_stage", save_mock),
            patch.object(run_history, "default_store",
                         return_value=SimpleNamespace(pending_stages=Mock(return_value=[stage]))),
        ):
            self.assertFalse(trader._sell_selected_entry(entry))
        save_mock.assert_not_called()
        self.assertIn("保留未决出售记录", trader._last_sale_reason)


class UserActionHintTest(unittest.TestCase):
    def test_priority_and_legacy_fallback(self):
        from src.ui.failure_alert import failure_detail
        from src.utils.user_action_hint import USER_ACTION_KEY

        self.assertEqual(
            "特效药不足；请补充后重试",
            failure_detail({"info": {
                USER_ACTION_KEY: "特效药不足；请补充后重试",
                "失败原因": "卖：砍价失败",
                "Error": "RuntimeError",
                "失败": "卖",
                "状态": "跑商部分流程未完成。",
            }}),
        )
        self.assertEqual(
            "RuntimeError: boom",
            failure_detail({"info": {
                USER_ACTION_KEY: "-",
                "失败原因": "-",
                "Error": "RuntimeError: boom",
                "失败": "卖",
                "状态": "跑商部分流程未完成。",
            }}),
        )
        self.assertEqual("卖", failure_detail({"info": {"失败": "卖", "状态": "停止"}}))
        self.assertEqual("任务执行失败", failure_detail({"info": {}}))

    def test_later_warnings_do_not_overwrite_user_action_hint(self):
        from src.ui.failure_alert import failure_detail
        from src.utils.user_action_hint import USER_ACTION_KEY, report_user_action

        task = object.__new__(MapTradeTask)
        task.config, task.info = {}, {}
        task.info_set, task.log_info = task.info.__setitem__, Mock()
        task.log_warning = lambda text: task.info_set("Warning", text)
        task._save_diagnostic = Mock()
        home_result = NavigationResult(True, ScreenState.HOME)

        def fail_sell():
            report_user_action(task, "天赋特效药不足，无法砍价进入商店", "请补充天赋特效药后重试")
            task.log_warning("卖：天赋特效药不足")
            return False

        self.assertFalse(task._run_phases(
            Mock(), (("卖", "卖", fail_sell),), return_home=lambda: home_result,
        ))
        self.assertIn("停止后续阶段", task.info["Warning"])
        self.assertEqual(
            "天赋特效药不足，无法砍价进入商店；请补充天赋特效药后重试",
            task.info[USER_ACTION_KEY],
        )
        self.assertEqual(task.info[USER_ACTION_KEY], failure_detail({"info": task.info}))

    def test_daily_batch_propagates_child_user_action_on_failure_and_exception(self):
        from src.tasks.DailyBatchTask import DailyBatchChild, DailyBatchTask
        from src.ui.failure_alert import failure_detail
        from src.utils.user_action_hint import USER_ACTION_KEY, report_user_action

        for raise_exc in (False, True):
            with self.subTest(raise_exc=raise_exc):
                batch = object.__new__(DailyBatchTask)
                batch.info = {}
                batch.info_set = batch.info.__setitem__
                batch.log_info = Mock()
                batch.log_warning = Mock()
                batch.log_error = Mock()
                batch.config = {"启用": True, "跑商": True}
                batch._skip_reasons = {}
                batch._requested_run_mode = "all"
                batch._power_requested = Mock(return_value=False)

                class FakeChild:
                    name = "每日跑商"

                    def __init__(self):
                        self.config = {}
                        self.info = {}

                    def info_clear(self):
                        self.info.clear()

                    def info_set(self, key, value):
                        self.info[key] = value

                    def run(self):
                        report_user_action(self, "天赋特效药不足", "请补充天赋特效药后重试")
                        self.info_set("失败原因", "卖：天赋特效药不足")
                        if raise_exc:
                            raise RuntimeError("stop")
                        return False

                child = FakeChild()
                batch.child_tasks = (DailyBatchChild("跑商", FakeChild),)
                batch._executor = SimpleNamespace(
                    get_task_by_class=lambda cls: child if cls is FakeChild else None,
                    reset_scene=Mock(),
                )
                with (
                    patch("src.tasks.run_history.default_store",
                          return_value=SimpleNamespace(
                              record_task_done=Mock(),
                              last_run=Mock(return_value=None),
                              is_completed=Mock(return_value=False),
                          )),
                    patch("src.tasks.scheduler.default_store",
                          return_value=SimpleNamespace(
                              delay_after_record=Mock(),
                              is_due=Mock(return_value=True),
                          )),
                ):
                    self.assertFalse(DailyBatchTask.run.__wrapped__(batch, "all"))
                self.assertEqual(
                    "跑商：天赋特效药不足；请补充天赋特效药后重试",
                    batch.info[USER_ACTION_KEY],
                )
                self.assertEqual(
                    "跑商：天赋特效药不足；请补充天赋特效药后重试",
                    failure_detail({"info": batch.info}),
                )

    def test_summary_text_prepends_redacted_user_action(self):
        import tempfile

        from src.diagnostics.bundle import ReportBundleBuilder
        from src.diagnostics.models import DiagnosticSnapshot
        from src.utils.user_action_hint import USER_ACTION_KEY

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builder = ReportBundleBuilder(project_root=root, output_dir=root, app_version="3.1.2")
            snap = DiagnosticSnapshot(
                captured_at="2026-12-23T20:00:00+08:00",
                frame=None,
                frame_age_seconds=None,
                capture_method="wgc",
                task={
                    "class": "MapTradeTask",
                    "状态": "跑商部分流程未完成。",
                    USER_ACTION_KEY: "天赋特效药不足；请补充 C:\\Users\\Alice\\bag 后重试",
                },
                executor_was_running=False,
                safe_point_reached=True,
                warnings=(),
            )
            text = builder._summary_text(
                "RPT-1", snap, "跑商失败", user_action=snap.task[USER_ACTION_KEY],
            )
            first_line = text.splitlines()[0]
            self.assertTrue(first_line.startswith("需要你处理：天赋特效药不足；请补充"))
            self.assertNotIn("Alice", first_line)

            plain = builder._summary_text("RPT-2", snap, "跑商失败")
            self.assertTrue(plain.startswith("ok-bd2 标准问题报告"))


class TaskFilterWrapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _build_page(self):
        from ok.ui.qt.kit.labels import Label
        from ok.ui.qt.kit.tabs import TabStrip
        from ok.ui.qt.kit.theme import theme
        from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

        page = QWidget()
        page.title_label = Label("任务", "display")
        page.filter_tabs = TabStrip("pill")
        tabs = (
            ("all", "全部", 33),
            ("onetime", "手动", 31),
            ("trigger", "触发任务", 2),
            None,
            ("group:daily", "日常/周常", 8),
            ("group:farm", "自动刷级", 3),
            ("group:claim", "领奖与互动", 2),
            ("group:test", "测试", 9),
            ("group:lab", "上游扩展", 10),
            ("group:start", "启动", 1),
        )
        for entry in tabs:
            if entry is None:
                page.filter_tabs.add_separator()
            else:
                page.filter_tabs.add_tab(*entry, icon="bolt")
        top = QHBoxLayout()
        top.setSpacing(16)
        top.addWidget(page.title_label)
        top.addWidget(page.filter_tabs)
        top.addStretch(1)
        page.body_placeholder = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(16)
        root.addLayout(top)
        root.addWidget(page.body_placeholder, 1)
        theme.install(page)
        return page

    def test_tabs_wrap_without_clipping_and_survive_rebuild(self):
        from src.ui.task_filter_wrap import TabFlowLayout, apply_filter_wrap

        page = self._build_page()
        self.addCleanup(page.deleteLater)
        self.assertTrue(apply_filter_wrap(page))
        self.assertTrue(apply_filter_wrap(page))
        self.assertIsInstance(page.filter_tabs.layout(), TabFlowLayout)

        # Narrow width (similar to 1280px minus sidebar): wraps into rows, zero clipping
        page.resize(980, 600)
        page.show()
        self.app.processEvents()
        items = [page.filter_tabs.item(k) for k in page.filter_tabs.keys()]
        ys = sorted({item.geometry().y() for item in items})
        self.assertGreaterEqual(len(ys), 2)
        for item in items:
            self.assertGreaterEqual(item.width(), item.sizeHint().width())
            self.assertGreaterEqual(item.text_label.width(), item.text_label.sizeHint().width())
            self.assertGreaterEqual(item.count_label.width(), item.count_label.sizeHint().width())
        self.assertGreaterEqual(page.filter_tabs.height(), 64)
        self.assertGreaterEqual(
            page.body_placeholder.geometry().top(),
            page.filter_tabs.geometry().bottom(),
        )
        # Selecting a tab on row 2 aligns the indicator rect with row 2
        row2_item = next(item for item in items if item.geometry().y() == ys[-1])
        page.filter_tabs.set_current(row2_item.key)
        self.app.processEvents()
        self.assertEqual(
            row2_item.geometry().y(),
            round(page.filter_tabs._indicator_rect(row2_item).y()),
        )

        # Wide width: collapses cleanly back to a single compact row with visible separator
        page.resize(1500, 600)
        self.app.processEvents()
        ys_wide = {item.geometry().y() for item in items}
        self.assertEqual(1, len(ys_wide))
        self.assertLessEqual(page.filter_tabs.height(), 42)
        seps = [
            page.filter_tabs.layout().itemAt(i).widget()
            for i in range(page.filter_tabs.layout().count())
            if page.filter_tabs.layout().itemAt(i).widget().objectName() == "tabSeparator"
        ]
        self.assertEqual(1, len(seps))
        self.assertTrue(seps[0].isVisible())

        # Rebuilding tabs via TabStrip.clear() + add_tab() preserves flow wrapping
        page.filter_tabs.clear()
        rebuilt = (("all", "全部", 33), ("onetime", "手动", 31), ("trigger", "触发任务", 2))
        for key, label, cnt in rebuilt:
            page.filter_tabs.add_tab(key, label, cnt, icon="bolt")
        page.filter_tabs.add_separator()
        page.filter_tabs.add_tab("group:daily", "日常/周常", 8, icon="bolt")
        # Force wrap exactly between the 3rd tab and group:daily using live sizeHints
        first_three_w = (
            sum(page.filter_tabs.item(k).sizeHint().width() for k, _, _ in rebuilt)
            + 4 * 2
            + 6
        )
        chrome_w = 40 + page.title_label.sizeHint().width() + 16
        page.resize(chrome_w + first_three_w + 12, 600)
        self.app.processEvents()
        self.assertGreater(
            page.filter_tabs.item("group:daily").geometry().y(),
            page.filter_tabs.item("trigger").geometry().y(),
        )
        seps_after = [
            page.filter_tabs.layout().itemAt(i).widget()
            for i in range(page.filter_tabs.layout().count())
            if page.filter_tabs.layout().itemAt(i).widget().objectName() == "tabSeparator"
        ]
        self.assertEqual(1, len(seps_after))
        self.assertFalse(seps_after[0].isVisible())


class SessionInterruptionTest(unittest.TestCase):
    @staticmethod
    def _navigator(ocr_map):
        info = {}
        task = SimpleNamespace(
            info=info,
            info_set=info.__setitem__,
            sleep=lambda _s: None,
            config={},
            log_warning=Mock(),
        )
        frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
        vision = SimpleNamespace(
            capture=lambda: frame,
            ocr_text=lambda _frame, name, **_kwargs: ocr_map.get(name, ""),
            simplify=lambda text: text,
            match=lambda *_args, **_kwargs: SimpleNamespace(score=-1.0, center=(0, 0)),
            passes=lambda *_args, **_kwargs: False,
            click_ocr=Mock(return_value=True),
        )
        nav = Navigator(task, vision)
        nav._black_frame = lambda _f: False
        nav._field_battle_visible = lambda _f: False
        nav._auto_moving = lambda _f: False
        nav._recover_return_home_battle = lambda: False
        nav.classify = lambda _f=None: ScreenState.UNKNOWN
        return nav, task, vision, frame

    def test_disconnect_dialog_blocks_first_card_confirm_click_and_stops_wait_early(self):
        nav, task, vision, frame = self._navigator(
            {
                "首次卡带确认": "确认",
                "游戏断线弹窗": "说明 与服务器断开连接。 重新开始游戏（-8） 确认",
            }
        )
        self.assertFalse(nav._handle_story_card_intermediate(frame))
        vision.click_ocr.assert_not_called()

        result = nav._wait_for_field_hud(
            timeout=45.0,
            interval=0.0,
            success_message="Q_sp9",
            failure_message="剧情游戏卡9入场确认超时",
            handle_intermediate=True,
        )
        self.assertFalse(result.success)
        self.assertFalse(result.retryable)
        self.assertEqual(ScreenState.UNKNOWN, result.state)
        self.assertIn("断开连接", result.message)
        self.assertIn("断开连接", task.info["需要你处理"])
        vision.click_ocr.assert_not_called()

    def test_title_screen_stops_wait_and_return_home_without_settings_hint(self):
        self.assertFalse(Navigator._is_title_screen_text("browndustii棕色尘埃2"))
        self.assertTrue(Navigator._is_title_screen_text("browndustii棕色尘埃2touchtostart"))
        self.assertTrue(Navigator._is_title_screen_text("棕色尘埃2游戏启动中"))
        self.assertTrue(Navigator._is_title_screen_text("棕色尘埃2正在确认下载容量"))

        nav, task, _vision, _frame = self._navigator(
            {"游戏启动标题页": "BROWNDUSTII 棕色尘埃2 TOUCH TO START"}
        )
        wait_result = nav._wait_for_field_hud(
            timeout=45.0,
            interval=0.0,
            success_message="Q_sp9",
            failure_message="剧情游戏卡9入场确认超时",
            handle_intermediate=True,
        )
        self.assertFalse(wait_result.success)
        self.assertFalse(wait_result.retryable)
        self.assertIn("标题页", wait_result.message)
        self.assertIn("标题页", task.info["需要你处理"])

        returned = nav.return_home()
        self.assertFalse(returned.success)
        self.assertFalse(returned.retryable)
        self.assertIn("标题页", returned.message)
        self.assertNotIn("设置页", returned.message)


class IdleReportCaptureTest(unittest.TestCase):
    def test_idle_prepare_probes_live_frame_without_calling_blocking_get_frame(self):
        import tempfile
        import zipfile

        from src.diagnostics.service import DiagnosticsManager

        live_frame = np.full((36, 64, 3), 180, dtype=np.uint8)
        probe_calls = []

        class _ProbeCapture:
            @staticmethod
            def get_name():
                return "Windows Graphics Capture"

            @staticmethod
            def get_frame():
                raise AssertionError("prepare must not call blocking get_frame")

            def get_frame_for_probe(self, timeout):
                probe_calls.append(timeout)
                return live_frame

        executor = SimpleNamespace(
            current_task=None,
            paused=False,
            nullable_frame=lambda: None,
            can_capture=lambda: True,
            pause=lambda: setattr(executor, "paused", True),
            start=lambda: setattr(executor, "paused", False),
            method=_ProbeCapture(),
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = DiagnosticsManager(project_root=root, output_dir=root, app_version="test")
            snapshot = manager.prepare(executor=executor)
            self.assertEqual([1.0], probe_calls)
            self.assertIsNotNone(snapshot.frame)
            self.assertIsNot(snapshot.frame, live_frame)
            self.assertEqual(0.0, snapshot.frame_age_seconds)
            result = manager.build_report(snapshot, "空闲态问题报告测试", include_screenshot=True)
            with zipfile.ZipFile(result.archive_path) as archive:
                self.assertIn("screenshots/current.webp", archive.namelist())
                self.assertTrue(result.manifest["capture"]["included"])

    def test_idle_prepare_falls_back_to_recent_last_frame_and_rejects_stale_one(self):
        import tempfile
        import time

        from src.diagnostics.service import DiagnosticsManager

        cached = np.full((36, 64, 3), 90, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manager = DiagnosticsManager(project_root=root, output_dir=root, app_version="test")

            recent_exec = SimpleNamespace(
                current_task=None,
                paused=True,
                nullable_frame=lambda: None,
                _last_frame=cached,
                _last_frame_time=time.time() - 8.0,
            )
            recent = manager.prepare(executor=recent_exec)
            self.assertIsNotNone(recent.frame)
            self.assertGreater(recent.frame_age_seconds, 1.0)
            self.assertTrue(any("超过 1 秒" in w for w in recent.warnings))

            stale_exec = SimpleNamespace(
                current_task=None,
                paused=True,
                nullable_frame=lambda: None,
                _last_frame=cached,
                _last_frame_time=time.time() - 60.0,
            )
            stale = manager.prepare(executor=stale_exec)
            self.assertIsNone(stale.frame)
            self.assertTrue(any("未能获取当前游戏画面" in w for w in stale.warnings))

    def test_missing_frame_records_screenshot_unavailable_even_when_include_is_false(self):
        import json
        import tempfile
        import zipfile

        from src.diagnostics.bundle import ReportBundleBuilder
        from src.diagnostics.models import DiagnosticSnapshot

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            builder = ReportBundleBuilder(project_root=root, output_dir=root, app_version="test")
            missing = DiagnosticSnapshot(captured_at="2026-12-23T23:00:00+09:00", frame=None)
            res_missing = builder.build(missing, "无实时画面测试", include_screenshot=False)
            with zipfile.ZipFile(res_missing.archive_path) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                self.assertIn("screenshot_unavailable", manifest["omissions"])
                self.assertNotIn("screenshot_declined", manifest["omissions"])

            present = DiagnosticSnapshot(
                captured_at="2026-12-23T23:00:01+09:00",
                frame=np.full((36, 64, 3), 128, dtype=np.uint8),
            )
            res_declined = builder.build(present, "主动关闭附带画面", include_screenshot=False)
            with zipfile.ZipFile(res_declined.archive_path) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                self.assertIn("screenshot_declined", manifest["omissions"])
                self.assertNotIn("screenshot_unavailable", manifest["omissions"])
