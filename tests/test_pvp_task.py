import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.BaseBD2Task import (
    FIEND_HUNT_REWARD_DISMISS_TEXT,
    FIEND_HUNT_REWARD_TITLE,
    RECENT_PVP_CARTRIDGE_PIXEL_THRESHOLD,
    RECENT_PVP_CARTRIDGE_TEMPLATE_THRESHOLD,
    RECENT_PVP_CARTRIDGE_ZNCC_THRESHOLD,
    BaseBD2Task,
    CartridgeSpecialPageResult,
)
from src.tasks.BD2MapCollectionProbeTask import BD2MapCollectionProbeTask
from src.tasks.challenge_page import ChallengeRow, open_challenge_row
from src.tasks.map_trade.models import MatchResult, ScreenState
from src.tasks.map_trade.navigator import Navigator
from src.tasks.map_trade.navigator_constants import CHAPTER_HOME_POINT
from src.tasks.MapCollectionTask import MapCollectionTask
from src.tasks.MapTradeTask import MapTradeTask
from src.tasks.pvp_background import (
    RecentCartridgeState,
    can_claim_background,
    format_background_progress,
    home_background_pvp_state,
    is_mirror_wars_repeat_result,
    parse_background_indicator,
    stop_auto_battle_cancel_point,
)
from src.tasks.pvp_battle_menu import BACKGROUND, FREE, SKIP, BattleMenu
from src.tasks.PVPTask import (
    BACKGROUND_STAGE,
    CHALLENGE_ROUTE,
    PVP_AUTO_BATTLE_CANCEL_SCREEN_ROI,
    PVP_AUTO_BATTLE_CLICK_REFERENCE,
    PVP_AUTO_BATTLE_MENU_VERIFY_SECONDS,
    PVP_AUTO_BATTLE_SCREEN_ROI,
    PVP_BACK_HOME_REFERENCE_POINT,
    PVP_CLICK_VERIFY_ATTEMPTS,
    PVP_MEDALS_TEMPLATE,
    PVP_MULTIPLIER_1_OPTION_SCREEN_POINT,
    PVP_MULTIPLIER_40_OPTION_SCREEN_POINT,
    PVP_MULTIPLIER_BUTTON_SCREEN_POINT,
    PVP_MULTIPLIER_CONFIRM_SCREEN_POINT,
    PVP_MULTIPLIER_PLUS_SCREEN_POINT,
    PVP_RANK_CONFIRM_SETTLE_SECONDS,
    PVP_RESULT_CLOSE_AFTER_SECONDS,
    PVP_RESULT_CLOSE_SCREEN_POINT,
    PVP_RESULT_SCREEN_ROI,
    PVP_STAGE_CLICK_REFERENCE_OFFSET,
    QUICK_ROUTE,
    REFERENCE_HEIGHT,
    REFERENCE_WIDTH,
    TEMPLATE_DIR,
    PVPTask,
)
from src.tasks.SquareGoddessTask import SquareGoddessTask
from src.utils import task_vision
from tests.helpers import FakeClock
from tests.test_daily_settlement import box, screen


def pvp_task(**config):
    task = object.__new__(PVPTask)
    task.config = {"挑战玩法余量预检": False, "PVP 入口": QUICK_ROUTE, **config}
    task.info = {}
    task.info_set = task.info.__setitem__
    task.log_info = Mock()
    task.log_warning = Mock()
    task.log_completion = Mock()
    task.sleep = Mock()
    task.poll_background_pvp = Mock(return_value="missing")
    task._save_flow_diagnostic = Mock()
    return task


def auto_battle_harness(**config):
    task = pvp_task(**config)
    task._click_template_until = Mock(return_value=True)
    task._wait_for_ocr_patterns = Mock(return_value=(True, "自动战斗 鲜血鸡尾酒"))
    task._click_screen_reference = Mock()
    task._click_ocr_pattern_center = Mock(side_effect=lambda patterns, *a, **kw: "自动" in patterns)
    task.capture_frame = Mock()
    task._ocr_text = Mock(return_value="自动战斗 鲜血鸡尾酒 40/40")
    task._bd2_ocr_boxes = Mock(return_value=boxes("40/40"))
    task._ensure_menu_switch = Mock(return_value=True)
    menu = Mock(count=1)
    menu.controls_match.return_value = True
    menu.free_balance.return_value = 40
    menu.start_point.return_value = (.54, .75)
    task._read_battle_menu = Mock(return_value=menu)
    task.operate_click = Mock(return_value=True)
    task._ensure_multiplier = Mock(return_value=True)
    task._select_max_battle_count = Mock()
    task._wait_battle_start_or_ap_shortage = Mock(return_value="started")
    task._leave_unstarted_battle = Mock(return_value=True)
    return task


def boxes(*texts):
    return [SimpleNamespace(name=text, x=930, y=990, width=60, height=30) for text in texts]


class RecentCartridgeTest(unittest.TestCase):
    def test_pvp_switch_relocates_once_only_when_input_was_not_sent(self):
        for error, expected_attempts in (
            (InputTargetChanged("foreground"), 2), (RuntimeError("unknown"), 1),
        ):
            with self.subTest(error=error):
                task = pvp_task()
                task._click_template_until = Mock(side_effect=[error, False])
                task.open_cartridge_quick_switcher = lambda **kw: kw["click_quick_switch"]()
                if expected_attempts == 2:
                    self.assertFalse(task._enter_pvp_from_home())
                else:
                    with self.assertRaises(RuntimeError):
                        task._enter_pvp_from_home()
                self.assertEqual(expected_attempts, task._click_template_until.call_count)

    def make_task(self, screens, *, size=(1920, 1080), recent_pvp=False):
        task = object.__new__(SquareGoddessTask)
        task._executor = SimpleNamespace(method=SimpleNamespace(width=size[0], height=size[1]),
                                         get_task_by_class=lambda _: None)
        task.info_set = Mock()
        task._sleep_after_recognition = lambda: None
        task._recent_cartridge_state = lambda: RecentCartridgeState(template_passed=recent_pvp)
        task._save_flow_diagnostic = Mock()
        task.log_warning = Mock()
        task.capture_frame = Mock(return_value=np.zeros((size[1], size[0], 3), np.uint8))
        task._frame_confirms_home = Mock(return_value=True)
        task._recent_entry_click_lost = Mock(return_value=False)
        self.now = 0.0
        self.clicks = []
        self.screen_index = 0

        def sleep(seconds):
            self.now += seconds

        def click(x, y, after_sleep=0.0, **_):
            self.clicks.append((x, y))
            sleep(after_sleep)

        def ocr_boxes():
            screen = screens[min(self.screen_index, len(screens) - 1)]
            self.screen_index += 1
            return screen

        task.sleep = sleep
        task.operate_click = click
        task._recent_cartridge_ocr_boxes = ocr_boxes
        self.enterContext(patch("src.tasks.BaseBD2Task.monotonic", side_effect=lambda: self.now))
        return task

    def test_reward_pair_and_stable_closure_gate_the_quick_switch(self):
        normal = boxes("酒馆")
        for title, dismiss in (
            (FIEND_HUNT_REWARD_TITLE, FIEND_HUNT_REWARD_DISMISS_TEXT),
            ("黄金竞技场体验赛季42奖励", "奖励已通过邮件发放。"),
        ):
            reward = boxes(title, dismiss)
            for screens, handled, ready in (
                ([reward[:1]], 0, False),
                ([reward[1:]], 0, False),
                ([reward[:1], reward[1:]], 0, False),
                ([reward], 1, False),
                ([reward, []], 1, False),
                ([reward, normal, reward], 1, False),
                ([reward, normal, normal], 1, True),
            ):
                with self.subTest(title=title, screens=screens):
                    task = self.make_task(screens)
                    quick = Mock(return_value=True)
                    page = Mock(return_value=True)
                    self.assertIs(
                        task.open_cartridge_quick_switcher(lambda: True, quick, page), ready
                    )
                    self.assertEqual(1 + handled, len(self.clicks))
                    self.assertEqual([(0.5, 1005 / 1080)] * handled, self.clicks[1:])
                    self.assertEqual(int(ready), quick.call_count)
                    self.assertEqual(int(ready), page.call_count)
                    self.assertEqual(int(not ready), task._save_flow_diagnostic.call_count)

    def test_late_rank_dismissal_gets_fresh_reads_and_still_requires_closure(self):
        season = boxes("赛季奖励", "点击画面即可返回")
        rank = [box("段位下滑", .5, .5), box("确认", .5, .6)]
        normal = boxes("酒馆")
        for ending, expected in (
            ([normal, normal], CartridgeSpecialPageResult.HANDLED),
            ([rank], CartridgeSpecialPageResult.BLOCKED),
            ([[]], CartridgeSpecialPageResult.BLOCKED),
        ):
            with self.subTest(expected=expected, ending=ending):
                task = self.make_task(
                    [season, normal, normal, boxes("段位下滑"), rank, *ending],
                    recent_pvp=True,
                )
                original_read = task._recent_cartridge_ocr_boxes
                schedule = iter([0.08, 0.99, 1.6, 2.55, 3.9, 4.5, 4.85])

                def read():
                    self.now = max(self.now, next(schedule, self.now))
                    return original_read()

                task._recent_cartridge_ocr_boxes = read
                self.assertIs(
                    expected,
                    task._handle_recent_cartridge_special_pages(
                        timeout=3,
                        allow_season_reward=True,
                    ),
                )
                self.assertEqual(2, len(self.clicks))
                self.assertGreaterEqual(self.screen_index, 7)
                self.assertLess(self.now, 8)

    def test_shared_entry_scopes_pvp_pages_and_bounds_retries(self):
        absent = CartridgeSpecialPageResult.ABSENT
        handled = CartridgeSpecialPageResult.HANDLED
        for cls in (
            PVPTask,
            SquareGoddessTask,
            MapTradeTask,
            MapCollectionTask,
            BD2MapCollectionProbeTask,
        ):
            for pvp, home, overlays, quick, pages, ok, entries in (
                (True, [False], [], [], [], False, 0),
                (RuntimeError("封面缺失"), [True], [], [], [], False, 0),
                (True, [True], [handled], [True], [True], True, 1),
                (True, [True], [absent, handled], [False, True], [True], True, 1),
                (False, [True, True], [absent] * 3, [False, True], [True], True, 2),
                (False, [True, False], [absent] * 2, [False], [], False, 1),
                (False, [True], [absent], [True, False], [False], False, 1),
                (False, [True], [absent], [True, True], [False, True], True, 1),
            ):
                with self.subTest(cls=cls.__name__, pvp=pvp, home=home, quick=quick, pages=pages):
                    task = object.__new__(cls)
                    task.info_set = Mock()
                    task.log_warning = Mock()
                    task.operate_click = Mock()
                    task._sleep_after_recognition = Mock()
                    task._recent_entry_click_lost = Mock(return_value=False)
                    task._save_flow_diagnostic = Mock()
                    state = pvp if isinstance(pvp, Exception) else RecentCartridgeState(ocr_hit=pvp)
                    task._recent_cartridge_state = Mock(side_effect=[state, state])
                    task._handle_recent_cartridge_special_pages = Mock(side_effect=overlays)
                    ensure, click, confirm = (Mock(side_effect=seq) for seq in (home, quick, pages))
                    field = Mock()
                    self.assertIs(
                        task.open_cartridge_quick_switcher(
                            ensure, click, confirm, entry_ready=field
                        ),
                        ok,
                    )
                    self.assertEqual(entries, task.operate_click.call_count)
                    self.assertEqual(len(home), ensure.call_count)
                    self.assertEqual(len(quick), click.call_count)
                    self.assertEqual(len(pages), confirm.call_count)
                    options = {} if pvp else {"entry_ready": field}
                    self.assertEqual(
                        [call(allow_pvp_pages=pvp, **options)] * len(overlays),
                        task._handle_recent_cartridge_special_pages.call_args_list,
                    )

    def test_stop_dialog_fade_and_pending_are_terminal_for_cartridge_entry(self):
        title = box("是否要停止镜中之战自动战斗", .5, .48)
        progress = box("自动战斗进度", .5, .55)
        ready = [title, progress, box("取消", .457, .66), box("确认", .545, .66)]
        normal = boxes("我的小屋", "抽抽乐")
        for screens, expected, clicks in (
            ([ready[:2], ready, normal, normal],
             CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED, 1),
            ([[title]], CartridgeSpecialPageResult.BLOCKED_BG_RUNNING, 0),
            ([ready[:2] + [box("取消确认", .5, .66)]],
             CartridgeSpecialPageResult.BLOCKED_BG_RUNNING, 0),
        ):
            with self.subTest(expected=expected, screens=screens):
                task = self.make_task(screens)
                field = Mock(side_effect=lambda: self.now < 0)
                result = task._handle_recent_cartridge_special_pages(
                    timeout=3, allow_pvp_pages=False, entry_ready=field,
                )
                self.assertIs(expected, result)
                self.assertEqual([(.457, .66)] * clicks, self.clicks)
                field.assert_not_called()
                task = self.make_task([normal])
                task.config = {"后台PVP经珍藏集绕行": False}
                task._handle_recent_cartridge_special_pages = Mock(return_value=result)
                quick = Mock()
                self.assertFalse(task.open_cartridge_quick_switcher(lambda: True, quick, Mock()))
                self.assertEqual(1, len(self.clicks))
                quick.assert_not_called()
                task.log_warning.assert_called_once()

    def test_repeat_report_has_one_owner_and_a_shared_two_entry_click_budget(self):
        report = boxes("反复战斗结果", "已完成40次的战斗", "胜利分")
        task = self.make_task([report])
        self.assertIs(CartridgeSpecialPageResult.REPEAT_RESULT_SEEN,
                      task._handle_recent_cartridge_special_pages(allow_pvp_pages=False))
        self.assertEqual([], self.clicks)
        for results, succeeds in (
            ([CartridgeSpecialPageResult.REPEAT_RESULT_SEEN,
              CartridgeSpecialPageResult.ABSENT], True),
            ([CartridgeSpecialPageResult.REPEAT_RESULT_SEEN] * 2, False),
        ):
            task = self.make_task([boxes("酒馆")])
            task._handle_recent_cartridge_special_pages = Mock(side_effect=results)
            task._recent_cartridge_state = Mock(side_effect=[
                RecentCartridgeState(), RecentCartridgeState(ocr_hit=True)])
            home, quick = Mock(return_value=True), Mock(return_value=True)
            self.assertEqual(succeeds, task.open_cartridge_quick_switcher(
                home, quick, lambda: True))
            self.assertEqual(2, len(self.clicks))
            self.assertEqual(1 if succeeds else 0, quick.call_count)
            self.assertEqual([call(allow_pvp_pages=False), call(allow_pvp_pages=True)],
                             task._handle_recent_cartridge_special_pages.call_args_list)
            self.assertEqual(2 if succeeds else 3, home.call_count)

    def test_rank_dialog_is_handled_without_template_and_stop_words_veto_confirmation(self):
        rank = [box("段位下滑", .5, .5), box("确认", .5, .6)]
        for labels, expected, clicks in (
            (rank, CartridgeSpecialPageResult.HANDLED, 1),
            ([*rank, box("自动战斗进度", .5, .55)],
             CartridgeSpecialPageResult.BLOCKED_BG_RUNNING, 0),
            ([box("普通确认提示", .5, .5), rank[1]], CartridgeSpecialPageResult.ABSENT, 0),
        ):
            screens = ([labels] if expected is CartridgeSpecialPageResult.BLOCKED_BG_RUNNING
                       else [labels, boxes("酒馆"), boxes("酒馆")])
            task = self.make_task(screens)
            self.assertIs(expected, task._handle_recent_cartridge_special_pages(
                allow_pvp_pages=False))
            self.assertEqual(clicks, len(self.clicks))

    def test_background_home_hints_block_entry_and_pending_work_waits_before_click(self):
        labels = [box("MIRROR", .79, .88), box("WARS", .79, .90),
                  box("自动战斗中", .88, .92)]
        self.assertEqual((True, True), home_background_pvp_state(labels, 1920, 1080))
        self.assertEqual((False, False), home_background_pvp_state(
            [box("MIRROR 自动战斗", .5, .5)], 1920, 1080))
        self.assertEqual((False, False), home_background_pvp_state(
            [box("自动战斗", .24, .18), box("完成", .24, .16)], 1920, 1080))
        task = self.make_task([boxes("酒馆")])
        del task._recent_cartridge_state
        vision = SimpleNamespace(ocr_boxes=Mock(return_value=labels))
        task._quick_vision = lambda: vision
        self.assertTrue(task._recent_cartridge_is_pvp())
        task._frame_confirms_home.return_value = False
        vision.ocr_boxes.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "主页"):
            task._recent_cartridge_is_pvp()
        vision.ocr_boxes.assert_not_called()
        for pending, finishes in ((False, False), (True, True), (True, False)):
            task = self.make_task([boxes("酒馆")])
            pvp = Mock()
            pvp.background_pvp_pending.return_value = pending
            pvp.poll_background_pvp.return_value = "running"
            pvp.wait_background_pvp.return_value = finishes
            task._executor.get_task_by_class = lambda _: pvp
            task._recent_cartridge_state = Mock(return_value=RecentCartridgeState(
                ocr_hit=True, bg_running=True))
            task.config = {"后台PVP经珍藏集绕行": False}
            quick = Mock(return_value=True)
            self.assertEqual(finishes, task.open_cartridge_quick_switcher(
                lambda: True, quick, lambda: True))
            self.assertEqual(int(finishes), len(self.clicks))
            self.assertEqual(pending, pvp.wait_background_pvp.called)
            if pending:
                pvp.wait_background_pvp.call_args.kwargs["on_progress"]("18/40")
                task.info_set.assert_any_call("当前阶段", "18/40")
                task.info_set.assert_any_call("状态", "18/40")
            task._recent_cartridge_state = lambda: RecentCartridgeState(bg_running=True)
            pvp.wait_background_pvp.reset_mock()
            self.assertTrue(task.open_cartridge_quick_switcher(lambda: True, quick, lambda: True))
            pvp.wait_background_pvp.assert_not_called()

    def make_story_entry(self, scene, *, ambush=False, pvp=False, retreat_error=None):
        task = self.make_task([boxes("酒馆")], recent_pvp=pvp)
        frame = np.full((90, 160, 3), 120, dtype=np.uint8)
        events = []
        reads = 0

        def find(_frame):
            nonlocal reads, scene
            reads += 1
            if ambush and reads == 2:
                scene = "battle"
            return MatchResult(0.98, (60, 70), (10, 10)) if scene == "field" else None

        def retreat(_frame, *, stop_walk):
            nonlocal scene
            self.assertTrue(stop_walk)
            events.append("retreat")
            if retreat_error:
                raise retreat_error
            scene = "field"
            return frame

        def click(_point, _shape, after_sleep=0):
            self.assertEqual("field", scene)
            self.assertLess(self.now, 0.5)
            events.append("quick")
            task.sleep(after_sleep)

        nav = Navigator(task, SimpleNamespace(capture=lambda: frame, click_client=click))
        nav._loading_timeout = lambda: 1
        nav._black_frame = lambda _: scene == "black"
        nav._field_battle_visible = lambda _: scene == "battle"
        nav.classify = lambda *_: ScreenState.SANDBOX if scene == "field" else ScreenState.UNKNOWN
        nav._find_quick_switch_button = find
        nav._retreat_from_field_battle = retreat
        nav._wait_for_cartridge_home = Mock(side_effect=[True, False])
        nav._wait_for_quick_switch_page = Mock(return_value=True)
        nav._select_cartridge_category = Mock(return_value=True)
        return nav, events

    def test_story_recent_entry_confirms_field_and_recovers_before_quick_switch(self):
        for scene, options, expected_events, outcome in (
            ("field", {}, ["quick"], True),
            ("battle", {}, ["retreat", "quick"], True),
            ("field", {"ambush": True}, ["retreat", "quick"], True),
            ("unknown", {}, [], False),
            ("black", {}, [], False),
            ("battle", {"pvp": True}, [], False),
            (
                "battle",
                {"retreat_error": RuntimeError("遭遇战退出超时")},
                ["retreat"],
                RuntimeError,
            ),
            (
                "battle",
                {"retreat_error": TaskDisabledException()},
                ["retreat"],
                TaskDisabledException,
            ),
            ("battle", {"retreat_error": FinishedException()}, ["retreat"], FinishedException),
        ):
            with self.subTest(scene=scene, options=options):
                nav, events = self.make_story_entry(scene, **options)
                with patch("src.tasks.map_trade.navigator_story.monotonic", lambda: self.now):
                    if "retreat_error" in options:
                        with self.assertRaises(outcome) as caught:
                            nav._open_cartridge_quick_switcher()
                        self.assertIs(caught.exception, options["retreat_error"])
                    else:
                        self.assertIs(nav._open_cartridge_quick_switcher().success, outcome)
                self.assertEqual(1, len(self.clicks))
                self.assertEqual(expected_events, events)
                self.assertEqual(int(outcome is True), nav._wait_for_quick_switch_page.call_count)
                if outcome is True:
                    nav._wait_for_cartridge_home.assert_called_once()

    def test_recent_pvp_template_matches_live_home_fixture(self):
        fixture = Path(__file__).resolve().parent / "fixtures" / "pvp" / "recent_pvp_home_fhd.png"
        frame = cv2.imread(str(fixture), cv2.IMREAD_COLOR)
        self.assertIsNotNone(frame)
        self.assertEqual((1080, 1920, 3), frame.shape)

        task = object.__new__(SquareGoddessTask)
        task._recent_pvp_cartridge_template_cache = None
        result = task._match_recent_pvp_cartridge(frame)

        self.assertTrue(result.passed)
        self.assertEqual((1659, 935), result.position)
        self.assertEqual((94, 82), result.size)
        self.assertGreaterEqual(result.score, RECENT_PVP_CARTRIDGE_TEMPLATE_THRESHOLD)
        self.assertGreaterEqual(
            result.pixel_score,
            RECENT_PVP_CARTRIDGE_PIXEL_THRESHOLD,
        )
        self.assertGreaterEqual(
            result.zncc_score,
            RECENT_PVP_CARTRIDGE_ZNCC_THRESHOLD,
        )


class PVPHubMedalsFixtureTest(unittest.TestCase):
    """BUG-20260905-08（RPT-20260905-195025）：实机箱庭顶栏整体上移约 4px，
    旧 ROI 上边界零余量致勋章模板峰值 0.726<0.78、箱庭确认 30 秒超时。
    夹具为该上报诊断帧的黑底画布，仅按原始坐标保留模板搜索条带，
    匹配路径与线上完全一致（含 ROI 与像素门禁）。"""

    def test_shifted_top_bar_still_passes_medals_spec(self):
        frame = cv2.imread(
            str(Path(__file__).parent / "fixtures" / "pvp" / "pvp_hub_top_bar_shifted_fhd.png"),
            cv2.IMREAD_COLOR,
        )
        self.assertIsNotNone(frame)
        self.assertEqual((REFERENCE_HEIGHT, REFERENCE_WIDTH), frame.shape[:2])

        result = task_vision.match_template(frame, PVP_MEDALS_TEMPLATE, {}, TEMPLATE_DIR)
        self.assertTrue(
            task_vision.passes_match(result, PVP_MEDALS_TEMPLATE, {}),
            f"顶栏上移后应仍识别箱庭勋章图标，得到 score={result.score:.3f} "
            f"pixel={result.pixel_score:.3f}",
        )


class PVPTaskTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("src.tasks.PVPTask.pvp_settlement_end_ts", return_value=None))
        directory = self.enterContext(TemporaryDirectory())
        self.history_path = Path(directory) / "history.json"
        self.enterContext(patch.object(
            run_history, "default_store",
            side_effect=lambda: run_history.RunHistoryStore(self.history_path),
        ))

    def test_slot_one_requires_battle_category_and_confirmed_hub(self):
        slot = call("战斗玩法游戏卡带", 1, before_click=ANY)
        for highlighted, hub, ok, clicks in (
            (False, False, False, []),
            (True, False, False, [slot]),
            (True, True, True, [slot]),
        ):
            with self.subTest(highlighted=highlighted, hub=hub):
                task = pvp_task()
                task.open_cartridge_quick_switcher = Mock(return_value=True)
                task.quick_switch_panel = Mock()
                task.quick_switch_panel.return_value.select.return_value = highlighted
                task._wait_for_pvp_hub_after_cart = Mock(return_value=hub)
                task._clear_pvp_hub_notice_if_present = Mock()
                task.operate_click = Mock()
                self.assertIs(task._enter_pvp_from_home(), ok)
                selected_slots = task.quick_switch_panel.return_value.fixed_slot.call_args_list
                self.assertEqual(clicks, selected_slots)
                self.assertEqual(int(highlighted), task._wait_for_pvp_hub_after_cart.call_count)
                self.assertEqual(int(ok), task._clear_pvp_hub_notice_if_present.call_count)

    def test_cart_panel_blocks_background_medals_without_guessing_current_cartridge(self):
        for sequence, success in (
            ("panel", False), ("pinned", False), ("panel hidden panel", False),
            ("local_only", False),
            ("panel changed loading panel", False), ("panel panel hidden", True),
        ):
            with self.subTest(sequence=sequence):
                task = pvp_task()
                clock = FakeClock()
                task.sleep = clock.sleep
                task.operate_click = Mock()
                task.capture_frame = lambda: np.zeros((90, 160, 3), np.uint8)
                task._pvp_special_page_ocr_boxes = Mock(return_value=[])
                task._match = Mock(return_value=SimpleNamespace(score=.99))
                task.quick_switch_panel = Mock()
                task.quick_switch_panel.return_value.confirms.return_value = True
                initial = SimpleNamespace(
                    selected="战斗玩法游戏卡带", pinned_slots=(), row=Mock(y=.77),
                )
                states = sequence.split()

                def state():
                    return states[min(len(states) - 1, int(clock() * 2))]

                def layout(*_):
                    if state() in ("hidden", "loading", "local_only"):
                        return None
                    if state() == "pinned":
                        return SimpleNamespace(**{**vars(initial), "pinned_slots": (1,)})
                    if state() == "changed":
                        return SimpleNamespace(**{**vars(initial), "row": Mock(y=.82)})
                    return initial

                task.quick_switch_panel.return_value.observe.side_effect = (
                    lambda *_: initial if state() == "local_only" else None
                )
                task._passes = lambda _, spec: spec is PVP_MEDALS_TEMPLATE or state() == "loading"
                with patch("src.tasks.PVPTask.monotonic", clock), patch(
                    "src.tasks.PVPTask.read_layout", side_effect=layout,
                ):
                    result = task._wait_for_pvp_hub_after_cart(4, initial_panel=initial)
                    self.assertIs(result, success)
                task.operate_click.assert_not_called()
                task.quick_switch_panel.return_value.fixed_slot.assert_not_called()
                self.assertLessEqual(clock(), 4.5)

    def test_pvp_entry_retries_same_page_once_and_observes_late_close(self):
        from src.interaction.BD2Interaction import InputTargetChanged

        for scenario in ("second", "late", "stuck", "changed", "unknown"):
            with self.subTest(scenario=scenario):
                task = object.__new__(PVPTask)
                task.info_set = Mock()
                task.log_info = Mock()
                task._save_flow_diagnostic = Mock()
                task.capture_frame = lambda: np.zeros((1080, 1920, 3), dtype=np.uint8)
                task.quick_switch_panel = Mock()
                task.quick_switch_panel.return_value.observe.return_value = None
                rank_page = [
                    SimpleNamespace(name="段位下滑", x=820, y=700, width=180, height=50),
                    SimpleNamespace(name="确认", x=930, y=990, width=60, height=30),
                ]
                now = [0.0]
                clicks = []
                invalidated = []

                def page(*_args, **_kwargs):
                    closed = len(clicks) >= (2 if scenario == "second" else 1)
                    if scenario == "stuck":
                        return rank_page
                    return [] if closed else rank_page

                def click(*_args, after_sleep=0, **_kwargs):
                    if scenario == "changed" and not invalidated:
                        invalidated.append(True)
                        raise InputTargetChanged("input changed")
                    clicks.append(now[0])
                    now[0] += after_sleep

                task._pvp_special_page_ocr_boxes = page
                task.operate_click = click
                task._match = lambda *_args: SimpleNamespace(score=0.99)
                task._passes = lambda _, spec: spec is PVP_MEDALS_TEMPLATE and scenario != "unknown"
                task.sleep = lambda seconds: now.__setitem__(0, now[0] + seconds)
                with patch("src.tasks.PVPTask.monotonic", side_effect=lambda: now[0]):
                    result = task._wait_for_pvp_hub_after_cart(timeout=10)
                self.assertEqual(scenario not in {"stuck", "unknown"}, result)
                self.assertEqual(2 if scenario in {"stuck", "second"} else 1, len(clicks))
                self.assertLessEqual(now[0], 16.5)

    def test_return_from_hub_clears_paired_rank_pages_before_home(self):
        rank = [box("段位下滑。", .5, .5), *boxes("确认")]
        clear = boxes("胜利分2532", "确认")
        for screens, expected_clicks, succeeds, timeout in (
            ([rank, rank, clear], 1, True, 3),
            ([rank[:1]], 0, False, 3),
            ([clear], 0, True, 3),
            ([clear, clear, rank, rank, clear], 1, True, 3),
            ([rank], 2, False, 3),
            ([rank[:1]] * 5 + [rank, rank, clear], 1, True, 3),
        ):
            with self.subTest(screens=screens):
                task = pvp_task(**{"PVP 返回箱庭等待秒数": timeout})
                clock = FakeClock()
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
                task.capture_frame = Mock(return_value=frame)
                task._frame_confirms_home = Mock(return_value=False)
                task._pvp_special_page_ocr_boxes = Mock(
                    side_effect=screens + [screens[-1]] * 40,
                )
                task._match = Mock(return_value=SimpleNamespace(score=0.99))
                task._passes = Mock(return_value=True)
                task.sleep = clock.sleep
                task.operate_click = Mock(
                    side_effect=lambda *a, **kw: clock.sleep(kw["after_sleep"]),
                )
                task._click_pvp_home = Mock(return_value=True)
                task.prepare_home = Mock(
                    side_effect=lambda *a, **kw: bool(kw["exit_scene"] and kw["exit_scene"](frame)),
                )
                with patch("src.tasks.PVPTask.monotonic", clock):
                    self.assertIs(task._return_home_from_pvp_hub(), succeeds)
                self.assertEqual(expected_clicks, task.operate_click.call_count)
                for click in task.operate_click.call_args_list:
                    self.assertEqual((0.5, 1005 / 1080), click.args)
                    self.assertTrue(click.kwargs["require_fresh_target"])
                self.assertEqual(int(succeeds), task._click_pvp_home.call_count)
                if not succeeds:
                    task._save_flow_diagnostic.assert_called_once_with("pvp_hub_return_failed")

    def test_run_observes_settlement_from_sunday_2300_until_monday_0800(self):
        task = pvp_task(**{"竞技场战斗倍数": 1})
        task._ensure_pvp_hub = Mock(return_value=True)
        task._start_auto_battle = Mock(return_value=("started", 1))
        task._wait_result_and_leave = Mock(return_value=True)
        for moment, closed in (
            ("2026-11-01T22:59:59", False),
            ("2026-11-01T23:00:00", True),
            ("2026-11-02T07:59:59", True),
            ("2026-11-02T08:00:00", False),
        ):
            with self.subTest(time=moment):
                now = datetime.fromisoformat(moment + "+08:00").timestamp()
                with patch(
                    "src.tasks.PVPTask.pvp_settlement_end_ts",
                    lambda: run_history.pvp_settlement_end_ts(now),
                ):
                    self.assertTrue(task.run())
                self.assertIs(task.info["PVP 结算休战"], closed)
                self.assertEqual(closed, "2026-11-02 08:00" in task.info["状态"])
                self.assertEqual(int(not closed), task._ensure_pvp_hub.call_count)
                self.assertEqual(
                    [call(1)] * int(not closed), task._start_auto_battle.call_args_list
                )
                self.assertEqual(
                    [call(1)] * int(not closed), task._wait_result_and_leave.call_args_list
                )
                task._start_auto_battle.reset_mock()
                task._wait_result_and_leave.reset_mock()
                task._ensure_pvp_hub.reset_mock()

    def test_run_crossing_settlement_handles_entry_and_ap_retry(self):
        from src.tasks.run_history import is_successful_run

        opens = datetime(2026, 11, 2, 0, tzinfo=timezone.utc).timestamp()
        cases = [
            (entry_failed, ap_retry, recovered)
            for entry_failed, ap_retry in ((True, False), (False, False), (False, True))
            for recovered in (True, False)
        ]
        for entry_failed, ap_retry, recovered in cases:
            with self.subTest(entry_failed=entry_failed, ap_retry=ap_retry, recovered=recovered):
                task = object.__new__(PVPTask)
                task.config = {"竞技场战斗倍数": 40, "挑战玩法余量预检": False,
                               "PVP 入口": QUICK_ROUTE}
                task.info = {}
                task.info_set = task.info.__setitem__
                task.log_info = Mock()
                task.poll_background_pvp = Mock(return_value="missing")
                task._ensure_pvp_hub = Mock(return_value=not entry_failed)
                task.auto_return_main_home = Mock(return_value=recovered)
                task._wait_result_and_leave = Mock()
                if ap_retry:

                    def start(multiplier):
                        if multiplier == 40:
                            return "ap_shortage", 40
                        return PVPTask._start_auto_battle(task, 1)

                    task._start_auto_battle = start
                with patch("src.tasks.PVPTask.pvp_settlement_end_ts", side_effect=[None, opens]):
                    self.assertEqual(recovered, task.run())
                self.assertEqual(recovered, task.info["PVP 结算休战"])
                self.assertFalse(is_successful_run(task.info))
                task._wait_result_and_leave.assert_not_called()
                task.auto_return_main_home.assert_called_once_with(notify_failure=False)

    def test_auto_battle_uses_verified_menu_before_start(self):
        icon = call(*PVP_AUTO_BATTLE_CLICK_REFERENCE, after_sleep=1.0)
        for menu_attempt in (1, 2):
            with self.subTest(menu_attempt=menu_attempt):
                task = auto_battle_harness()
                reads = (
                    [(True, "自动战斗")]
                    + [(False, "")] * (menu_attempt - 1)
                    + [(True, "鲜血鸡尾酒")]
                )
                task._wait_for_ocr_patterns.side_effect = reads
                self.assertEqual(("started", 1), task._start_auto_battle(1))
                self.assertEqual(
                    PVP_STAGE_CLICK_REFERENCE_OFFSET,
                    task._click_template_until.call_args.kwargs["target_reference_offset"],
                )
                self.assertEqual([icon], task._click_screen_reference.call_args_list)
                task.operate_click.assert_called_once_with(
                    .54, .75, after_sleep=.8, require_fresh_target=True,
                )
                fallback = call(
                    ["自动战斗", "自动"],
                    name="PVP 自动战斗",
                    roi=PVP_AUTO_BATTLE_SCREEN_ROI,
                    after_sleep=1.0,
                )
                self.assertEqual(
                    [fallback] * (menu_attempt - 1),
                    task._click_ocr_pattern_center.call_args_list,
                )
                waits = task._wait_for_ocr_patterns.call_args_list[1:]
                self.assertEqual(
                    [PVP_AUTO_BATTLE_MENU_VERIFY_SECONDS] * menu_attempt,
                    [c.kwargs["timeout"] for c in waits],
                )

    def test_auto_battle_exhausts_retries_or_stops_before_an_unsafe_start(self):
        miss = (False, "")
        hit = (True, "自动战斗 鲜血鸡尾酒")
        for scenario, reads, selection, result, icons, diagnostics in (
            (
                "stage",
                [miss] * PVP_CLICK_VERIFY_ATTEMPTS,
                0,
                "failed",
                0,
                ["pvp_auto_battle_failed"],
            ),
            (
                "menu",
                [hit] + [miss] * PVP_CLICK_VERIFY_ATTEMPTS,
                0,
                "failed",
                2,
                ["pvp_auto_battle_failed"],
            ),
            ("multiplier", [hit, hit], 0, "failed", 1, []),
            ("settlement", [hit, hit], 1, "settlement", 1, []),
        ):
            with self.subTest(scenario=scenario):
                task = auto_battle_harness()
                task._wait_for_ocr_patterns.side_effect = reads
                task._ensure_multiplier.return_value = scenario != "multiplier"
                times = [None, 1793577600 if scenario == "settlement" else None]
                with patch("src.tasks.PVPTask.pvp_settlement_end_ts", side_effect=times):
                    self.assertEqual((result, 10), task._start_auto_battle(10))
                self.assertEqual(len(reads), task._wait_for_ocr_patterns.call_count)
                self.assertEqual(
                    [call(*PVP_AUTO_BATTLE_CLICK_REFERENCE, after_sleep=1.0)] * icons,
                    task._click_screen_reference.call_args_list,
                )
                self.assertEqual(selection, task._select_max_battle_count.call_count)
                self.assertEqual(
                    [call(d) for d in diagnostics], task._save_flow_diagnostic.call_args_list
                )
                task._wait_battle_start_or_ap_shortage.assert_not_called()

    def test_delivered_start_is_not_repeated_on_uncertain_result(self):
        for state in ("formation", "popup_stuck", "failed"):
            task = auto_battle_harness()
            task._wait_battle_start_or_ap_shortage.return_value = state
            self.assertEqual(("failed", 40), task._submit_auto_battle(40))
            task.operate_click.assert_called_once()

    def test_unsent_start_rechecks_menu_and_retires_only_its_armed_record(self):
        for background in (False, True):
            for second_unsent in (True, False):
                with self.subTest(background=background, second_unsent=second_unsent):
                    task = auto_battle_harness(**{"PVP 后台模式": background})
                    task.prepare_home = Mock(return_value=True)
                    task.operate_click.side_effect = [
                        InputTargetChanged(), InputTargetChanged() if second_unsent else True,
                    ]
                    expected = "free_ap_unavailable" if second_unsent else (
                        "background" if background else "started")
                    self.assertEqual((expected, 40), task._submit_auto_battle(40))
                    self.assertEqual(2, task._select_max_battle_count.call_count)
                    self.assertEqual(2, task._read_battle_menu.call_count)
                    self.assertEqual(2, task.operate_click.call_count)
                    if background:
                        record = run_history.read_stage(task, BACKGROUND_STAGE)
                        self.assertEqual("not_started" if second_unsent else "running",
                                         record["evidence"]["phase"])

    def test_button_multiplier_and_cost_match_the_selected_multiplier(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        for multiplier, label, valid in (
            (40, "40倍战斗开始40", True), (40, "战斗开始40", True),
            (40, "20倍战斗开始20", False), (40, "40倍战斗开始1", False),
            (40, "20倍开始战斗40", False), (1, "战斗开始1", True), (1, "战斗开始 1", True),
        ):
            with self.subTest(label=label):
                start, selected = boxes(label, f"{multiplier}倍")
                start.x, start.y, start.width, start.height = 50, 74, 6, 2
                selected.x, selected.y, selected.width, selected.height = 64, 31, 4, 2
                self.assertEqual((.53, .75) if valid else None,
                                 BattleMenu(frame, [start, selected]).start_point(multiplier))

    def test_uncertain_input_keeps_background_record_for_reconciliation(self):
        task = auto_battle_harness(**{"PVP 后台模式": True})
        error = InputTargetChanged()
        error.input_not_dispatched = False
        task.operate_click.side_effect = error
        with self.assertRaises(InputTargetChanged):
            task._submit_auto_battle(40)
        self.assertTrue(task.background_pvp_pending())
        task.operate_click.assert_called_once()

    def test_auto_battle_uses_only_confirmed_free_balance_unless_paid_is_enabled(self):
        for paid, readings, switch_ok, state, multiplier, enable, skip in (
            (
                False,
                ["0/40 +7", "0 / 40"],
                True,
                "free_ap_unavailable",
                40,
                0,
                "免费鲜血鸡尾酒已耗尽",
            ),
            (False, ["0/40", "7/40", "无法识别"], True, "free_ap_unavailable", 40, 0, "余额未确认"),
            (False, ["7/40", "7/40"], True, "started", 7, 1, ""),
            (False, ["10/40", "10/40"], True, "started", 10, 1, ""),
            (False, ["13/40", "13/40"], True, "started", 13, 1, ""),
            (False, ["37/40", "37/40"], True, "started", 37, 1, ""),
            (False, ["40/40", "40/40"], True, "started", 40, 1, ""),
            (
                False,
                ["40/40", "40/40"],
                False,
                "free_ap_unavailable",
                40,
                1,
                "免费鸡尾酒开关未确认",
            ),
            (True, [], True, "started", 40, 0, ""),
        ):
            with self.subTest(paid=paid, readings=readings, switch_ok=switch_ok):
                task = auto_battle_harness(**({"允许使用非免费鸡尾酒": True} if paid else {}))
                task._bd2_ocr_boxes.side_effect = [boxes(text) for text in readings]
                task._ensure_menu_switch.side_effect = (
                    lambda label, value: label == BACKGROUND or switch_ok
                )
                task._read_battle_menu.return_value.free_balance.return_value = multiplier
                self.assertEqual((state, multiplier), task._start_auto_battle(40))
                self.assertEqual(
                    len(readings), task.capture_frame.call_count,
                )
                calls = task._ensure_menu_switch.call_args_list
                free_calls = [c for c in calls if c.args[0] == FREE]
                self.assertEqual([call(FREE, not paid)] * (int(paid) or enable), free_calls)
                starts = [call(multiplier)] if state == "started" else []
                self.assertEqual(starts, task._ensure_multiplier.call_args_list)
                self.assertEqual(starts, task._wait_battle_start_or_ap_shortage.call_args_list)
                self.assertEqual(int(bool(skip)), task._leave_unstarted_battle.call_count)
                self.assertIn(
                    skip or "战斗开始", task.info["状态"] if skip else task.info["当前阶段"]
                )
                clicks = [call(*PVP_AUTO_BATTLE_CLICK_REFERENCE, after_sleep=1.0)]
                self.assertEqual(bool(starts), task.operate_click.called)
                self.assertEqual(clicks, task._click_screen_reference.call_args_list)

    def test_free_balance_requires_one_complete_ocr_box_and_scales_its_roi(self):
        task = auto_battle_harness()
        task._open_battle_menu = Mock(return_value=True)
        task._confirm_free_ap_balance = Mock(return_value=7)
        task._ensure_multiplier.return_value = False
        self.assertEqual(("failed", 7), task._submit_auto_battle(40))
        task._click_screen_reference.assert_not_called()

        for width, height in ((1920, 1080), (1280, 720), (2560, 1440)):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            left, top = round(1530 * width / 1920), round(36 * height / 1080)
            right, bottom = round(1815 * width / 1920), round(81 * height / 1080)
            frame[top:bottom, left:right] = 123
            task = pvp_task()
            task.capture_frame = Mock(return_value=frame)
            task.ocr = Mock(return_value=boxes("40/40"))
            self.assertEqual(40, task._confirm_free_ap_balance())
            crop = task.ocr.call_args.kwargs["frame"]
            self.assertEqual((bottom - top, right - left, 3), crop.shape)
            self.assertTrue(np.all(crop == 123))

        clipped = SimpleNamespace(name="0/40", x=2, height=20)
        for readings, expected in (
            (boxes("3", "40/40"), 40),
            (boxes("3", "0/40"), 0),
            ([clipped], None),
            (boxes("7/40", "40/40"), None),
            (boxes("40／40"), 40),
            (boxes("41/40"), None),
            (boxes("340/40"), None),
            (boxes("0/40 7/40"), None),
        ):
            with self.subTest(readings=readings):
                task = pvp_task()
                task.capture_frame = Mock()
                task._bd2_ocr_boxes = Mock(return_value=readings)
                self.assertEqual(expected, task._confirm_free_ap_balance())

    def test_switches_follow_their_labels_in_both_layouts(self):
        path = Path(__file__).parent / "fixtures" / "pvp" / "auto_switch_states.png"
        on, off, disabled, animation = np.vsplit(cv2.imread(str(path)), 4)
        for w, h in ((1280, 720), (1920, 1080)):
            for legacy in (True, False):
                frame = np.full((h, w, 3), (47, 40, 37), np.uint8)
                labels = []

                def label(name, x, y):
                    labels.append(SimpleNamespace(name=name, x=int(x*w), y=int((y-.012)*h),
                                                  width=int(.07*w), height=int(.024*h)))

                def switch(y, pixels):
                    crop = cv2.resize(pixels, (round(.05*w), round(32*h/812)))
                    top = round(y*h) - crop.shape[0]//2
                    left = round(940*w/1440)
                    frame[top:top+crop.shape[0], left:left+crop.shape[1]] = crop

                label("自动战斗", .465 if legacy else .31, .25)
                label(FREE, .31 if legacy else .545, .385 if legacy else .25)
                switch(.385 if legacy else .25, off)
                label(SKIP, .31, .475 if legacy else .38)
                switch(.475 if legacy else .389, on)
                if not legacy:
                    label(BACKGROUND, .31, .462)
                    switch(.471, on)
                menu = BattleMenu(frame, labels)
                self.assertFalse(menu.switch(FREE)[0])
                self.assertTrue(menu.switch(SKIP)[0])
                self.assertEqual(not legacy, menu.background()[0])
                self.assertTrue(menu.controls_match(False, not legacy))
                self.assertFalse(menu.controls_match(True, not legacy))
                if not legacy:
                    switch(.389, disabled)
                    self.assertTrue(menu.controls_match(False, True))
                    switch(.471, animation)
                    self.assertIsNone(menu.background())

    def test_background_switch_is_read_back_before_foreground_submission(self):
        task = pvp_task()
        menu = Mock()
        menu.background.side_effect = [(True, (.67, .47))] * 3 + [(False, (.67, .47))]
        task._read_battle_menu = Mock(return_value=menu)
        task.operate_click = Mock()
        self.assertTrue(task._ensure_menu_switch(BACKGROUND, False))
        self.assertEqual(3, task.operate_click.call_count)
        menu.background.side_effect = [None] * 4
        self.assertFalse(task._ensure_menu_switch(BACKGROUND, False))
        self.assertEqual(3, task.operate_click.call_count)

    def test_menu_switch_and_max_count_relocate_unsent_clicks_and_reject_uncertain_delivery(self):
        # _select_max_battle_count: relocate after unsent interrupt, stop if MAX vanished,
        # and propagate uncertain delivery without replaying.
        task = pvp_task()
        first_menu, second_menu, missing_menu = Mock(), Mock(), Mock()
        first_menu.find.return_value = (object(), (.64, .59))
        second_menu.find.return_value = (object(), (.65, .58))
        missing_menu.find.return_value = (None, None)
        task._read_battle_menu = Mock(side_effect=[first_menu, second_menu])
        task.operate_click = Mock(side_effect=[InputTargetChanged(), True])
        self.assertTrue(task._select_max_battle_count())
        self.assertEqual(
            [(.64, .59), (.65, .58)],
            [c.args for c in task.operate_click.call_args_list],
        )

        task._read_battle_menu = Mock(side_effect=[first_menu, missing_menu])
        task.operate_click = Mock(side_effect=[InputTargetChanged()])
        self.assertFalse(task._select_max_battle_count())
        self.assertEqual(1, task.operate_click.call_count)

        uncertain = InputTargetChanged("delivery unknown")
        uncertain.input_not_dispatched = False
        task._read_battle_menu = Mock(return_value=first_menu)
        task.operate_click = Mock(side_effect=[uncertain])
        with self.assertRaises(InputTargetChanged):
            task._select_max_battle_count()
        self.assertEqual(1, task.operate_click.call_count)

        # _ensure_menu_switch: relocate to fresh coords, skip clicking if already flipped,
        # and propagate uncertain delivery without toggling twice.
        task = pvp_task()
        menu = Mock()
        menu.background.side_effect = [
            (False, (.67, .47)), (False, (.68, .48)), (True, (.68, .48)),
        ]
        task._read_battle_menu = Mock(return_value=menu)
        task.operate_click = Mock(side_effect=[InputTargetChanged(), True])
        self.assertTrue(task._ensure_menu_switch(BACKGROUND, True))
        self.assertEqual(
            [(.67, .47), (.68, .48)],
            [c.args for c in task.operate_click.call_args_list],
        )

        menu = Mock()
        menu.background.side_effect = [(False, (.67, .47)), (True, (.67, .47))]
        task._read_battle_menu = Mock(return_value=menu)
        task.operate_click = Mock(side_effect=[InputTargetChanged()])
        self.assertTrue(task._ensure_menu_switch(BACKGROUND, True))
        self.assertEqual(1, task.operate_click.call_count)

        menu = Mock()
        menu.background.side_effect = [(False, (.67, .47))]
        task._read_battle_menu = Mock(return_value=menu)
        task.operate_click = Mock(side_effect=[uncertain])
        with self.assertRaises(InputTargetChanged):
            task._ensure_menu_switch(BACKGROUND, True)
        self.assertEqual(1, task.operate_click.call_count)

    def test_open_battle_menu_logs_available_calibration_click(self):
        task = pvp_task()
        task.operate_click = Mock(return_value=None)
        task._wait_for_ocr_patterns = Mock(return_value=(True, "自动战斗 鲜血鸡尾酒"))
        self.assertTrue(task._open_battle_menu())
        self.assertEqual("第1次图标校准点", task.info["PVP 自动战斗点击"])
        task.operate_click = Mock(return_value=False)
        self.assertFalse(task._click_screen_reference(*PVP_AUTO_BATTLE_CLICK_REFERENCE))

    def test_budget_and_start_need_one_confirmed_submission_frame(self):
        for reason in ("overspend", "changed balance", "missing OCR button", "wrong switches"):
            with self.subTest(reason=reason):
                task = auto_battle_harness()
                menu = task._read_battle_menu.return_value
                menu.count = 2 if reason == "overspend" else 1
                menu.free_balance.return_value = 39 if reason == "changed balance" else 40
                if reason == "missing OCR button":
                    menu.start_point.return_value = None
                menu.controls_match.return_value = reason != "wrong switches"
                self.assertEqual(("free_ap_unavailable", 40), task._submit_auto_battle(40))
                task.operate_click.assert_not_called()

    def test_restart_after_start_click_never_resubmits_pending_work(self):
        task = auto_battle_harness(**{"PVP 后台模式": True, "允许使用非免费鸡尾酒": True})
        def interrupt(*args, **kwargs):
            record = run_history.read_stage(task, BACKGROUND_STAGE)
            self.assertEqual("armed", record["evidence"]["phase"])
            raise FinishedException()
        task.operate_click.side_effect = interrupt
        with self.assertRaises(FinishedException):
            task._submit_auto_battle(40)
        restarted = pvp_task()
        restarted._daily_batch_active = True
        restarted._observe_background_balance = Mock(return_value=True)
        restarted._ensure_pvp_hub = Mock()
        self.assertTrue(restarted.run())
        restarted._ensure_pvp_hub.assert_not_called()
        restarted.note_background_result(2)
        self.assertTrue(restarted.background_pvp_pending())
        record = run_history.read_stage(restarted, BACKGROUND_STAGE)
        self.assertEqual("partial", record["evidence"]["phase"])
        restarted.note_background_result(1)
        self.assertTrue(restarted.wait_background_pvp(max_wait=0))
        self.assertTrue(restarted.run())
        restarted._ensure_pvp_hub.assert_not_called()

    def test_precheck_skips_empty_stock_and_direct_route_falls_back_to_cartridge(self):
        for balance, landing, recovered, expected in (
            (0, None, True, True), (40, "formation", False, True),
            (40, "hub", False, True), (40, None, True, True), (40, None, False, False),
            (None, None, True, True),
        ):
            task = pvp_task()
            task.config.pop("PVP 入口")
            row = ChallengeRow(balance, 40, (.89, .14)) if balance is not None else None
            task._enter_pvp_from_challenge = Mock(return_value=landing)
            task._clear_pvp_hub_notice_if_present = Mock()
            task._ensure_pvp_hub = Mock(return_value=True)
            task._start_auto_battle = Mock(return_value=("started", 1))
            task._wait_result_and_leave = Mock(return_value=True)
            with patch("src.tasks.PVPTask.open_challenge_row", return_value=row), \
                 patch("src.tasks.PVPTask.return_from_challenge", return_value=recovered) as leave:
                self.assertIs(task.run(), expected)
            self.assertEqual(balance == 0, bool(task.info.get("PVP 鸡尾酒耗尽")))
            self.assertEqual(bool(balance), task._enter_pvp_from_challenge.called)
            self.assertEqual(landing is None, leave.called)
            self.assertEqual(landing == "formation", task._direct_formation)
            self.assertEqual(bool(balance != 0 and expected and landing is None),
                             task._ensure_pvp_hub.called)
            self.assertEqual(landing == "hub", task._clear_pvp_hub_notice_if_present.called)
            self.assertEqual(int(bool(balance != 0 and expected)),
                             task._start_auto_battle.call_count)

    def test_direct_go_relocates_swallowed_clicks_and_bounds_retries(self):
        for swallowed in (1, 3):
            with self.subTest(swallowed=swallowed):
                task = pvp_task(**{"PVP 入口": CHALLENGE_ROUTE})
                task.capture_frame = Mock()
                task.operate_click = Mock(return_value=True)
                task._wait_direct_landing = Mock(return_value="hub")
                challenge = screen(box("挑战玩法", .18, .04), box("镜中之战", .2, .12),
                                   box("40/40", .78, .14), box("立刻前往", .89, .14))
                moved = screen(box("挑战玩法", .18, .04), box("镜中之战", .2, .12),
                               box("40/40", .78, .14), box("立刻前往", .91, .14))

                def read(*_):
                    count = task.operate_click.call_count
                    return screen() if count > swallowed else moved if count else challenge

                with patch("src.tasks.PVPTask.read_screen", side_effect=read):
                    self.assertEqual("hub" if swallowed == 1 else None,
                                     task._enter_pvp_from_challenge())
                self.assertEqual(2 if swallowed == 1 else 3, task.operate_click.call_count)
                self.assertEqual((.89, .14), task.operate_click.call_args_list[0].args)
                self.assertEqual((.91, .14), task.operate_click.call_args_list[1].args)
                self.assertEqual(swallowed == 1, task._wait_direct_landing.called)

    def test_challenge_navigation_reuses_pages_and_retries_the_tab_on_fresh_frames(self):
        settlement = screen(box("每日结算", .18, .04), box("一键进行", .81, .95))
        challenge = screen(box("挑战玩法", .18, .04), box("镜中之战", .2, .12),
                           box("40/40", .78, .14), box("立刻前往", .89, .14),
                           box("恶魔城救赎之塔", .2, .34),
                           box("10/10", .78, .36), box("立刻前往", .89, .36))
        home = screen(box("x每日结算", .2, .33))
        for initial, swallowed, name in (
            (home, 0, "镜中之战"), (screen(), 0, "救赎之塔"),
            (settlement, 1, "镜中之战"), (challenge, 0, "救赎之塔"),
            (settlement, 3, "镜中之战"),
        ):
            with self.subTest(initial=initial.text, swallowed=swallowed, name=name):
                task = pvp_task()
                task.prepare_home = Mock(return_value=True)
                task._frame_confirms_home = Mock(return_value=True)
                task.capture_frame = Mock()
                clock = FakeClock()
                task.sleep = clock.sleep
                current = [initial]
                tabs = []

                def click(x, y, after_sleep=0):
                    if (x, y) == (.09, .23):
                        tabs.append(clock.now)
                        if len(tabs) > swallowed:
                            current[0] = challenge
                    else:
                        current[0] = settlement
                    clock.sleep(after_sleep)

                task.operate_click = Mock(side_effect=click)
                task._click_reference = Mock(side_effect=lambda *_, **kw: click(.2, .18, **kw))
                with patch("src.tasks.challenge_page.monotonic", clock), \
                     patch("src.tasks.challenge_page.read_screen",
                           side_effect=lambda *_: current[0]):
                    row = open_challenge_row(task, name)
                self.assertEqual(swallowed < 3, row is not None)
                if initial in (settlement, challenge):
                    task.prepare_home.assert_not_called()
                else:
                    task.prepare_home.assert_called_once()
                self.assertLessEqual(len(tabs), 3)
                self.assertTrue(all(b - a >= 2 for a, b in zip(tabs, tabs[1:])))
                if initial is challenge:
                    task.operate_click.assert_not_called()
                if row:
                    self.assertEqual(40 if name == "镜中之战" else 10, row.balance)

    def test_direct_landing_requires_consecutive_hub_frames_and_overlay_clearance(self):
        for landing in ("hub", "formation", None):
            with self.subTest(landing=landing):
                task = pvp_task(**{"PVP 入场等待秒数": 8})
                clock = FakeClock()
                task.sleep = clock.sleep
                task.capture_frame = Mock(return_value=np.zeros((1080, 1920, 3), np.uint8))
                task.operate_click = Mock(
                    side_effect=lambda *_, **kw: clock.sleep(kw["after_sleep"]),
                )
                pages = [boxes("赛季奖励", "点击画面即可返回"),
                         [box("段位下滑", .5, .5), box("确认", .5, .6)]]
                task._pvp_special_page_ocr_boxes = lambda *_, **__: (
                    pages[min(task.operate_click.call_count, 1)] if landing is None
                    else pages[task.operate_click.call_count]
                    if task.operate_click.call_count < 2 else []
                )
                task._match = Mock(return_value=SimpleNamespace(score=.99))
                # A missing hub frame resets the stable observation window.
                task._passes = Mock(side_effect=[True, False] + [True] * 20)
                with patch("src.tasks.PVPTask.monotonic", clock), \
                     patch("src.tasks.PVPTask.read_screen"), \
                     patch("src.tasks.PVPTask.is_pvp_formation", side_effect=lambda _: (
                         landing == "formation" and task.operate_click.call_count >= 2
                     )):
                    self.assertEqual(landing, task._wait_direct_landing())
                self.assertEqual(3 if landing is None else 2, task.operate_click.call_count)
                if landing == "hub":
                    self.assertGreaterEqual(task._match.call_count, 7)

    def test_standalone_wait_timeout_and_completion_resume_the_same_record(self):
        task = auto_battle_harness(**{"PVP 后台模式": True})
        task.prepare_home = Mock(return_value=True)
        self.assertEqual(("background", 40), task._submit_auto_battle(40))
        record = run_history.read_stage(task, BACKGROUND_STAGE)
        self.assertEqual("running", record["evidence"]["phase"])
        task.poll_background_pvp.return_value = "running"
        self.assertFalse(task.wait_background_pvp(max_wait=0))
        self.assertTrue(task.background_pvp_pending())
        def verified():
            task._save_background(run_history.read_stage(task, BACKGROUND_STAGE), "verified")
            return "done"
        task.poll_background_pvp.side_effect = verified
        self.assertTrue(task.wait_background_pvp(max_wait=0))
        self.assertFalse(task.background_pvp_pending())
        self.assertEqual(1, task.operate_click.call_count)

    def test_balance_reconciliation_requires_exact_delta_even_after_restart(self):
        for age, remaining, phase in (
            (5, 30, "balance_verified"), (1000, 39, "running"), (901, 40, "running"),
        ):
            task = pvp_task()
            del task.poll_background_pvp
            task._daily_batch_active = True
            task._poll_background_frame = Mock(return_value="missing")
            task._ensure_pvp_hub = Mock()
            evidence = dict(phase="running", count=2, multiplier=5, balance=40, started=2000-age)
            run_history.save_stage(task, BACKGROUND_STAGE, "pending",
                                   scope=str(run_history.day_start_ts()), evidence=evidence)
            row = ChallengeRow(remaining, 40, (.895, .14))
            with patch("src.tasks.PVPTask.open_challenge_row", return_value=row), \
                 patch("src.tasks.PVPTask.return_from_challenge", return_value=True), \
                 patch("src.tasks.PVPTask.time", return_value=2000):
                self.assertTrue(task.run())
            self.assertEqual(3, task._poll_background_frame.call_count)
            task._ensure_pvp_hub.assert_not_called()
            record = run_history.read_stage(task, BACKGROUND_STAGE)
            self.assertEqual(phase, record["evidence"]["phase"])
            self.assertEqual(remaining == 30, task.background_pvp_verified())

    def test_previous_day_requires_stable_missing_icon_before_new_free_battle(self):
        today = run_history.day_start_ts()
        old = str(today - 86400)
        for scope, frames, start in (
            (old, ["missing"] * 3, True),
            (old, ["missing", "missing", "running"], False),
            (old, ["missing", "unavailable"], False),
            (old, ["pending"], False),
            (str(today + 86400), ["missing"] * 3, False),
            ("unknown", ["missing"] * 3, False),
        ):
            with self.subTest(scope=scope, frames=frames):
                task = auto_battle_harness(**{"PVP 后台模式": True, "竞技场战斗倍数": 1})
                del task.poll_background_pvp
                task._daily_batch_active = True
                task._poll_background_frame = Mock(side_effect=frames)
                task._ensure_pvp_hub = Mock(return_value=True)
                task._open_battle_menu = Mock(return_value=True)
                task._confirm_free_ap_balance = Mock(return_value=40)
                task._start_auto_battle = task._submit_auto_battle
                task.prepare_home = Mock(return_value=True)
                run_history.save_stage(task, BACKGROUND_STAGE, "pending", scope=scope,
                                       evidence={"phase": "running", "count": 40,
                                                 "multiplier": 1, "balance": 40})
                previous = run_history.read_stage(task, BACKGROUND_STAGE)
                self.assertTrue(task.run())
                self.assertEqual(start, task._ensure_pvp_hub.called)
                self.assertEqual(int(start), task.operate_click.call_count)
                current = run_history.read_stage(task, BACKGROUND_STAGE)
                if start:
                    self.assertEqual(str(today), current["scope"])
                    self.assertEqual("running", current["evidence"]["phase"])
                    task._confirm_free_ap_balance.assert_called_once()
                else:
                    self.assertEqual(previous, current)
                    self.assertIn("待核验", task.info["PVP 跳过原因"])

    def test_background_indicator_uses_valid_actual_counts_and_completion_words(self):
        for text, expected in (
            ("0/40 自动战斗", ("running", 0, 40)),
            ("17/40 自动战斗", ("running", 17, 40)),
            ("40/40 自动战斗", ("completed", 40, 40)),
            ("自动战斗 完成", ("completed", None, None)),
            ("重複戰鬥 完成", ("completed", None, None)),
            ("反复战斗结束", ("completed", None, None)),
            ("自动战斗 50/40", ("running", None, None)),
            ("自动战斗中 207/207", ("running", 207, 207)),
            ("自动战斗中 30/30", ("running", 30, 30)),
            ("自动战斗中 1/2071", ("running", 1, 2071)),
            ("自动战斗中 1/207", ("running", 1, 207)),
            ("自动战斗 完成 2071/2071", ("completed", 2071, 2071)),
            ("自动战斗 22/403", ("running", 22, 403)),
            ("自动战斗 22/4031", ("running", 22, 4031)),
            ("自动战斗 0/0", ("running", None, None)),
            ("131 0/40 自动战斗", ("running", 0, 40)),
            ("自动战斗 22/40 3", ("running", 22, 40)),
            ("4 0/40 自动战斗", ("running", 0, 40)),
            ("自动战斗 0 / 40", ("running", 0, 40)),
            ("自动战斗 (22/40)", ("running", 22, 40)),
            ("自动战斗 22/40.", ("running", 22, 40)),
            ("自动战斗 19%40", ("running", None, None)),
            ("自动战斗 19740", ("running", None, None)),
            ("自动战斗 07/40", ("running", None, None)),
            ("自动战斗 1/40 2/40", ("running", None, None)),
            ("自动战斗", ("running", None, None)),
            ("每日任务 已完成 40/40", None),
        ):
            with self.subTest(text=text):
                indicator = parse_background_indicator(text)
                actual = (indicator.status, indicator.done, indicator.total) if indicator else None
                self.assertEqual(expected, actual)
        mixed = parse_background_indicator("自动战斗中 完成 30/30")
        self.assertFalse(can_claim_background(mixed, 30))
        self.assertEqual("已完成 3/3", format_background_progress(
            parse_background_indicator("自动战斗 完成"), 3,
        ))

    def _background_harness(self, *, count=40, mode="mirror", stopped=False, closes=True):
        task = pvp_task(**{"PVP 后台模式": True})
        del task.poll_background_pvp
        clock = FakeClock()
        task.sleep = clock.sleep
        stage = ["completed"]
        frames = {name: np.full((1080, 1920, 3), index, np.uint8)
                  for index, name in enumerate(("completed", "report", "clean", "stop"))}
        task.capture_frame = lambda: frames[stage[0]]
        task._background_home = lambda f: f is frames["completed"] or f is frames["clean"]
        labels = [box("反复战斗结果", .5, .3), box(f"已完成{count}次的战斗", .5, .4),
                  box("胜利分" if mode == "mirror" else "黄金竞技场", .5, .45),
                  box("31胜9负", .5, .5)]
        vision = Mock()
        vision.ocr_boxes.side_effect = lambda frame, _, **kw: (
            [box("自动战斗", .24, .18), box("完成", .24, .16)]
            if frame is frames["completed"] else labels if frame is frames["report"]
            else [box("停止自动战斗", .5, .4), box("自动战斗进度", .5, .5),
                  box("取消", .457, .6), box("确认", .545, .6)]
            if frame is frames["stop"] else []
        )
        task._quick_vision = lambda: vision

        def click(*_, name=None, after_sleep=0, **__):
            if name == "PVP 后台完成图标":
                stage[0] = "stop" if stopped else "report"
            elif name == "关闭后台战报" and closes:
                stage[0] = "clean"
            elif name == "取消停止后台战斗":
                stage[0] = "clean"
            clock.sleep(after_sleep)

        task.operate_click = Mock(side_effect=click)
        run_history.save_stage(task, BACKGROUND_STAGE, "pending",
                               scope=str(run_history.day_start_ts()), evidence={
                                   "phase": "running", "count": 40, "multiplier": 1,
                                   "balance": 40, "started": 1,
                               })
        return task, clock, stage

    def test_background_claim_opens_completed_report_and_verifies_only_after_clean_home(self):
        for count, mode, stopped, closes, outcome in (
            (40, "mirror", False, True, "verified"),
            (12, "mirror", False, True, "partial"),
            (40, "other", False, True, "other_mode"),
            (40, "mirror", True, True, "aborted_stop_dialog"),
            (40, "mirror", False, False, "close_failed"),
        ):
            with self.subTest(outcome=outcome):
                task, clock, stage = self._background_harness(
                    count=count, mode=mode, stopped=stopped, closes=closes,
                )
                record = run_history.read_stage(task, BACKGROUND_STAGE)
                with patch("src.tasks.PVPTask.monotonic", clock), \
                     patch("src.utils.home_confirmation._result_close_point",
                           return_value=(.7, .3)):
                    self.assertEqual(outcome, task._claim_background_result(record))
                current = run_history.read_stage(task, BACKGROUND_STAGE)
                self.assertEqual(outcome != "verified", task.background_pvp_pending())
                if outcome == "verified":
                    self.assertEqual("clean", stage[0])
                    self.assertEqual("verified", current["evidence"]["phase"])
                if outcome == "partial":
                    self.assertEqual(12, current["evidence"]["result_count"])
                    task._observe_background_balance(current)
                    self.assertTrue(task.background_pvp_pending())
                names = [c.kwargs["name"] for c in task.operate_click.call_args_list]
                if stopped:
                    self.assertEqual(["PVP 后台完成图标", "取消停止后台战斗"], names)
                self.assertLessEqual(names.count("关闭后台战报"), 3)

    def test_background_stop_cancel_and_report_close_relocate_unsent_clicks(self):
        # Stop dialog cancel: unsent interrupt re-reads frame and retries cancel cleanly.
        for vanished_on_retry in (False, True):
            with self.subTest(vanished_on_retry=vanished_on_retry):
                task, clock, stage = self._background_harness(stopped=True)
                record = run_history.read_stage(task, BACKGROUND_STAGE)
                base_click = task.operate_click.side_effect
                cancel_attempts = [0]

                def flaky_cancel(*args, name=None, **kwargs):
                    if name == "取消停止后台战斗":
                        cancel_attempts[0] += 1
                        if cancel_attempts[0] == 1:
                            if vanished_on_retry:
                                stage[0] = "clean"
                            raise InputTargetChanged("mouse moved")
                    return base_click(*args, name=name, **kwargs)

                task.operate_click = Mock(side_effect=flaky_cancel)
                with patch("src.tasks.PVPTask.monotonic", clock):
                    self.assertEqual("aborted_stop_dialog", task._claim_background_result(record))
                self.assertEqual(1 if vanished_on_retry else 2, cancel_attempts[0])

        # Background report close: unsent interrupts do not burn the 3-click budget,
        # while uncertain delivery propagates immediately.
        task, clock, _ = self._background_harness(closes=True)
        record = run_history.read_stage(task, BACKGROUND_STAGE)
        base_click = task.operate_click.side_effect
        close_attempts = [0]

        def flaky_close(*args, name=None, **kwargs):
            if name == "关闭后台战报":
                close_attempts[0] += 1
                if close_attempts[0] <= 2:
                    raise InputTargetChanged("focus jitter")
            return base_click(*args, name=name, **kwargs)

        task.operate_click = Mock(side_effect=flaky_close)
        with patch("src.tasks.PVPTask.monotonic", clock), \
             patch("src.utils.home_confirmation._result_close_point", return_value=(.7, .3)):
            self.assertEqual("verified", task._claim_background_result(record))
        self.assertEqual(3, close_attempts[0])

        task, clock, _ = self._background_harness(closes=True)
        record = run_history.read_stage(task, BACKGROUND_STAGE)
        base_click = task.operate_click.side_effect
        uncertain = InputTargetChanged("delivery unknown")
        uncertain.input_not_dispatched = False

        def uncertain_close(*args, name=None, **kwargs):
            if name == "关闭后台战报":
                raise uncertain
            return base_click(*args, name=name, **kwargs)

        task.operate_click = Mock(side_effect=uncertain_close)
        with patch("src.tasks.PVPTask.monotonic", clock), \
             patch("src.utils.home_confirmation._result_close_point", return_value=(.7, .3)), \
             self.assertRaises(InputTargetChanged):
            task._claim_background_result(record)
        close_calls = [c for c in task.operate_click.call_args_list
                       if c.kwargs.get("name") == "关闭后台战报"]
        self.assertEqual(1, len(close_calls))

    def test_background_running_and_unstable_completion_never_click_the_icon(self):
        task, _, _ = self._background_harness()
        for readings in ([boxes("12740"), []], [[], [box("自动战斗中", .88, .92)]],
                         [RuntimeError("OCR unavailable")]):
            with self.subTest(readings=readings):
                task._quick_vision().ocr_boxes.side_effect = readings
                self.assertEqual("pending", task.poll_background_pvp(reconcile=True))
                self.assertTrue(task.background_pvp_pending())
                task.operate_click.assert_not_called()
        running = parse_background_indicator("自动战斗 17/40")
        task._read_background_indicator = Mock(return_value=(running, (.24, .18)))
        self.assertEqual("running", task.poll_background_pvp())
        self.assertEqual("17/40", task.info["PVP 后台进度"])
        task.operate_click.assert_not_called()
        task._read_background_indicator.side_effect = [
            (parse_background_indicator("自动战斗 完成"), (.24, .18)),
            (running, (.24, .18)),
        ]
        self.assertEqual("not_opened", task._claim_background_result())
        task.operate_click.assert_not_called()

        task, clock, _ = self._background_harness()
        with patch("src.tasks.PVPTask.monotonic", clock), \
             patch("src.utils.home_confirmation._result_close_point", return_value=(.7, .3)):
            self.assertEqual("done", task.poll_background_pvp())
        self.assertFalse(task.background_pvp_pending())

    def test_background_eta_only_changes_poll_interval_and_never_confirms_battle(self):
        from src.tasks.pvp_background import background_progress, background_summary

        task, clock, _ = self._background_harness()
        task._read_background_indicator = Mock(side_effect=[
            (parse_background_indicator(f"自动战斗 {text}"), None)
            for text in ("30/40", "38/40", "39740", "39/40")
        ])
        task.sleep = Mock(side_effect=clock.sleep)
        with patch("src.tasks.PVPTask.monotonic", clock):
            self.assertFalse(task.wait_background_pvp(max_wait=45, adaptive=True))
        self.assertEqual([call(30), call(10), call(5)], task.sleep.call_args_list)
        self.assertTrue(task.background_pvp_pending())
        task.operate_click.assert_not_called()
        record = run_history.read_stage(task, BACKGROUND_STAGE)
        self.assertEqual(("39/40", 21), background_progress(record, record["time"]))
        self.assertEqual(("战报待核验", None), background_summary(record, record["time"] + 22))
        record["evidence"]["multiplier"] = 2
        self.assertEqual(("39/40", None), background_progress(record, record["time"]))

    def test_completion_counts_must_match_record_even_on_final_click_read(self):
        for count_text, expected, final_text in (
            ("2/2", 40, "2/2"), ("40/40", None, "40/40"),
            ("40/40", 40, "2/2"),
        ):
            with self.subTest(count_text=count_text, expected=expected, final_text=final_text):
                task, _, _ = self._background_harness()
                initial = parse_background_indicator(f"自动战斗 {count_text}")
                final = parse_background_indicator(f"自动战斗 {final_text}")
                task._read_background_indicator = Mock(side_effect=[
                    (initial, (.24, .18)), (initial, (.24, .18)), (final, (.24, .18)),
                ])
                record = {"evidence": {"count": expected}} if expected else None
                self.assertEqual("not_opened", task._claim_background_result(record))
                task.operate_click.assert_not_called()

    def test_stop_dialog_requires_distinct_buttons_and_mirror_result_requires_mode_evidence(self):
        titles = [box("停止自动战斗", .5, .4), box("自动战斗进度", .5, .5)]
        cancel, confirm = box("取消", .457, .6), box("确认", .545, .6)
        for labels, expected in (
            ([*titles, cancel, confirm], "ready"),
            ([box("是否要停止黄金竞技场自动战斗", .5, .4), *titles[1:], cancel, confirm], "ready"),
            ([*titles, box("取消确认", .5, .6)], "pending"),
            ([*titles, cancel, cancel, confirm], "pending"),
            ([titles[0], cancel, confirm], "pending"),
            ([*titles, box("取消", .545, .6), box("确认", .457, .6)], "pending"),
            ([], "absent"),
        ):
            with self.subTest(labels=labels):
                state, point = stop_auto_battle_cancel_point(labels, 1920, 1080)
                self.assertEqual(expected, state)
                self.assertEqual((.457, .6) if expected == "ready" else None, point)
        for text, expected in (("胜利分2712", True), ("斗魂奖牌", True),
                               ("攻击战绩", False), ("黄金竞技胜利分", False)):
            self.assertEqual(expected, is_mirror_wars_repeat_result(text))

    def test_standalone_trade_can_claim_with_disabled_pvp_and_propagates_executor_stop(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                pvp, clock, stage = self._background_harness()
                pvp._enabled = False
                raw_click = pvp.operate_click
                del pvp.operate_click
                del pvp.sleep
                pvp.click = raw_click
                pvp._input_target_context = lambda: None
                pvp._operate_pointer_action = lambda action, **_: action()
                executor = SimpleNamespace(
                    sleep=Mock(side_effect=TaskDisabledException() if stopped else clock.sleep),
                    method=SimpleNamespace(width=1920, height=1080), interaction=None,
                    get_task_by_class=lambda _: pvp,
                )
                pvp._executor = executor
                trade = object.__new__(MapTradeTask)
                trade._executor = executor
                trade.info_set = Mock()
                trade.log_warning = Mock()
                trade._recent_cartridge_state = Mock(return_value=RecentCartridgeState())
                trade._sleep_after_recognition = Mock()
                trade._recent_entry_click_lost = Mock(return_value=False)
                trade.operate_click = Mock()
                trade._handle_recent_cartridge_special_pages = Mock(
                    return_value=CartridgeSpecialPageResult.ABSENT)
                with patch("src.tasks.PVPTask.monotonic", clock), patch(
                    "src.utils.home_confirmation._result_close_point", return_value=(.7, .3),
                ):
                    if stopped:
                        with self.assertRaises(TaskDisabledException):
                            trade.open_cartridge_quick_switcher(
                                lambda: True, lambda: True, lambda: True)
                        self.assertTrue(pvp.background_pvp_pending())
                        trade.operate_click.assert_not_called()
                    else:
                        self.assertTrue(trade.open_cartridge_quick_switcher(
                            lambda: True, lambda: True, lambda: True))
                        self.assertEqual("clean", stage[0])
                        self.assertFalse(pvp.background_pvp_pending())
                        self.assertEqual(2, raw_click.call_count)
                        self.assertIs(pvp.operate_click.__func__, BaseBD2Task.operate_click)

    def test_background_precheck_prevents_reentry_and_respects_standalone_wait_choice(self):
        for pending, state, wait in ((False, "running", False), (True, "running", False),
                                     (True, "missing", True), (False, "pending", False)):
            with self.subTest(pending=pending, state=state, wait=wait):
                task = pvp_task(**{"等待后台完成再结束": wait})
                self.history_path.unlink(missing_ok=True)
                if pending:
                    run_history.save_stage(task, BACKGROUND_STAGE, "pending",
                                           scope=str(run_history.day_start_ts()),
                                           evidence={"phase": "running", "count": 40})
                task.poll_background_pvp.return_value = state
                task.wait_background_pvp = Mock(return_value=True)
                task._observe_background_balance = Mock()
                task._ensure_pvp_hub = Mock()
                self.assertEqual(state != "pending", task.run())
                self.assertEqual(pending and wait, task.wait_background_pvp.called)
                task._observe_background_balance.assert_not_called()
                task._ensure_pvp_hub.assert_not_called()

    def test_missing_indicator_requires_three_home_observations_before_balance_fallback(self):
        for matched in (True, False):
            with self.subTest(matched=matched):
                task, clock, _ = self._background_harness()
                task.poll_background_pvp = Mock(side_effect=["missing", "unavailable"] +
                                                 ["missing"] * 3)
                task.prepare_home = Mock(return_value=True)

                def balance(record):
                    if matched:
                        task._save_background(record, "balance_verified")
                    return True

                task._observe_background_balance = Mock(side_effect=balance)
                with patch("src.tasks.PVPTask.monotonic", clock):
                    self.assertEqual(matched, task.wait_background_pvp(max_wait=100))
                self.assertEqual(5, task.poll_background_pvp.call_count)
                task._observe_background_balance.assert_called_once()
                self.assertEqual([10] * 4, clock.sleeps)

    def test_skipping_cocktails_closes_menu_before_formation_and_confirms_home(self):
        task = pvp_task()
        task._leave_unstarted_battle = Mock(side_effect=[InputTargetChanged(), True])
        self.assertEqual("free_ap_unavailable", task._skip_cocktail_battle("余额未确认"))
        self.assertEqual(2, task._leave_unstarted_battle.call_count)

        menu_text = "自动战斗 设置鲜血鸡尾酒消耗量"
        for faded, recovered in ((True, True), (True, False), (False, False)):
            with self.subTest(faded=faded, recovered=recovered):
                task = pvp_task()
                menu, formation, hub = object(), object(), object()
                task.capture_frame = Mock(side_effect=[menu, formation, hub])
                task._ocr_text = Mock(side_effect=[menu_text, "", ""] if faded else [menu_text] * 3)
                task._click_ocr_pattern_center = Mock(return_value=True)
                task._formation_return_arrow = Mock(return_value=(150, 74))
                task._click_frame_point = Mock()
                task._frame_confirms_home = Mock(return_value=False)
                task._match = Mock()
                task._passes = Mock(return_value=True)
                task._return_home_from_pvp_hub = Mock(return_value=recovered)
                task.recover_daily_home = Mock(return_value=False)
                task.back = Mock()
                self.assertEqual(
                    "free_ap_unavailable" if recovered else "home_recovery_failed",
                    task._skip_cocktail_battle("免费鸡尾酒不足"),
                )
                cancel_roi = task._screen_reference_roi_to_reference_roi(
                    PVP_AUTO_BATTLE_CANCEL_SCREEN_ROI
                )
                frames = [menu] if faded else [menu, formation]
                self.assertEqual(
                    [call(["^取消$"], "PVP 取消自动战斗", cancel_roi, after_sleep=.8, frame=f)
                     for f in frames], task._click_ocr_pattern_center.call_args_list,
                )
                self.assertEqual(
                    [call(formation)] * int(faded), task._formation_return_arrow.call_args_list
                )
                self.assertEqual(
                    [call(formation, (150, 74), after_sleep=1.0)] * int(faded),
                    task._click_frame_point.call_args_list,
                )
                self.assertEqual(int(not recovered), task.recover_daily_home.call_count)
                self.assertEqual(0.0, task._auto_return_home_cooldown_until)
                task.back.assert_not_called()

    def test_run_retries_shortage_at_one_and_requires_home_before_recording_skip(self):
        for recovery, expected in (
            (True, True),
            (False, False),
            (RuntimeError("capture unavailable"), False),
            (TaskDisabledException(), TaskDisabledException),
            (FinishedException(), FinishedException),
        ):
            with self.subTest(recovery=recovery):
                task = auto_battle_harness(**{"竞技场战斗倍数": 10})
                task._ensure_pvp_hub = Mock(return_value=True)
                task._leave_unstarted_battle.side_effect = [recovery]
                del task._wait_battle_start_or_ap_shortage
                task._ocr_text.side_effect = lambda _, name, **kw: {
                    "PVP AP不足": "鲜血鸡尾酒不足",
                    "PVP 提交前菜单": "自动战斗 鲜血鸡尾酒",
                    "PVP 战斗中": "",
                    "PVP 免费鸡尾酒余额": "40/40",
                }[name]
                task._wait_result_and_leave = Mock()
                if isinstance(expected, type):
                    with self.assertRaises(expected):
                        task.run()
                else:
                    self.assertIs(task.run(), expected)
                self.assertEqual([call(10), call(1)], task._ensure_multiplier.call_args_list)
                self.assertEqual("鲜血鸡尾酒不足", task.info["PVP AP不足 OCR"])
                task._wait_result_and_leave.assert_not_called()
                task.log_completion.assert_not_called()

    def _make_multiplier_harness(
        self, swallow_button=False, swallow_option=False, swallow_step=False
    ):
        task = object.__new__(PVPTask)
        task.config = {}
        task.info_set = lambda *_args, **_kwargs: None
        task.log_info = lambda *_args, **_kwargs: None
        state = {"clicks": [], "dialog_open": False, "setting": 40, "main": 40}

        def fake_click(x, y, after_sleep=0.0):
            state["clicks"].append((x, y))
            if (x, y) == PVP_MULTIPLIER_BUTTON_SCREEN_POINT:
                needed = 2 if swallow_button else 1
                state["dialog_open"] = state["clicks"].count((x, y)) >= needed
            elif (x, y) == PVP_MULTIPLIER_1_OPTION_SCREEN_POINT:
                needed = 2 if swallow_option else 1
                if state["clicks"].count((x, y)) >= needed:
                    state["setting"] = 1
            elif (x, y) == PVP_MULTIPLIER_40_OPTION_SCREEN_POINT:
                state["setting"] = 40
            elif (x, y) == PVP_MULTIPLIER_PLUS_SCREEN_POINT:
                if not swallow_step or state["clicks"].count((x, y)) > 1:
                    state["setting"] = min(40, state["setting"] + 1)
            elif (x, y) == PVP_MULTIPLIER_CONFIRM_SCREEN_POINT:
                state["main"] = state["setting"]
                state["dialog_open"] = False

        task._click_screen_reference = fake_click
        task._multiplier_matches = lambda multiplier, timeout=2.0: state["main"] == multiplier
        task._setting_multiplier_matches = lambda multiplier: (
            state["dialog_open"] and state["setting"] == multiplier
        )
        task._setting_multiplier_value = lambda: state["setting"]
        task._wait_for_ocr_patterns = lambda *args, **kwargs: (
            state["dialog_open"],
            "设置鲜血鸡尾酒消耗量",
        )
        return task, state

    def test_multiplier_selects_each_integer_and_recovers_lost_clicks(self):
        for target, swallow in [(i, False) for i in range(1, 41)] + [(1, True)]:
            with self.subTest(target=target, swallow=swallow):
                task, state = self._make_multiplier_harness(
                    swallow_button=swallow, swallow_option=swallow
                )
                state["main"] = 0
                self.assertTrue(task._ensure_multiplier(target))
                self.assertEqual(target, state["main"])
                self.assertEqual(
                    0 if target == 40 else target - 1,
                    state["clicks"].count(PVP_MULTIPLIER_PLUS_SCREEN_POINT),
                )
                self.assertEqual(
                    2 if swallow else 1, state["clicks"].count(PVP_MULTIPLIER_BUTTON_SCREEN_POINT)
                )
                self.assertEqual(1, state["clicks"].count(PVP_MULTIPLIER_CONFIRM_SCREEN_POINT))
                self.assertEqual(
                    2 if swallow else int(target != 40),
                    state["clicks"].count(PVP_MULTIPLIER_1_OPTION_SCREEN_POINT),
                )

    def test_multiplier_stops_on_unconfirmed_open_or_main_panel_readback(self):
        for dialog, main_readable, expected, confirm, plus in (
            (False, False, False, 0, 0),
            (True, False, False, 1, 1),
            (True, True, True, 1, 1),
        ):
            with self.subTest(dialog=dialog, main_readable=main_readable):
                task, state = self._make_multiplier_harness()
                task._setting_multiplier_value = lambda: None
                task._setting_multiplier_matches = lambda _: False
                task._multiplier_matches = lambda target, **_: (
                    main_readable and state["main"] == target
                )
                if not dialog:
                    task._wait_for_ocr_patterns = Mock(return_value=(False, ""))
                self.assertIs(task._ensure_multiplier(2), expected)
                self.assertEqual(plus, state["clicks"].count(PVP_MULTIPLIER_PLUS_SCREEN_POINT))
                self.assertEqual(
                    confirm, state["clicks"].count(PVP_MULTIPLIER_CONFIRM_SCREEN_POINT)
                )
                self.assertEqual(
                    1 if dialog else PVP_CLICK_VERIFY_ATTEMPTS,
                    state["clicks"].count(PVP_MULTIPLIER_BUTTON_SCREEN_POINT),
                )

    def test_rank_confirmation_requires_a_fresh_button_after_settling(self):
        for state, fresh, expected, hub_reads in (
            ("confirm", (970.0, 1040.0), True, 1),
            ("confirm", None, True, 0),
            ("timeout", None, False, 0),
        ):
            with self.subTest(state=state, fresh=fresh):
                task = pvp_task()
                task._wait_for_pvp_hub_or_confirm = Mock(
                    side_effect=[
                        (state, "恭喜晋级", (960.0, 1030.0)),
                        ("hub", "", None),
                    ]
                )
                task.capture_frame = Mock()
                task._confirm_button_ocr = Mock(return_value=("确认", fresh))
                task._click_frame_point = Mock()
                task._wait_for_template = Mock(return_value=True)
                self.assertIs(task._ensure_pvp_hub_after_leave(), expected)
                self.assertEqual(
                    [call(PVP_RANK_CONFIRM_SETTLE_SECONDS)] * int(state == "confirm"),
                    task.sleep.call_args_list,
                )
                self.assertEqual(int(state == "confirm"), task.capture_frame.call_count)
                self.assertEqual(
                    [call(task.capture_frame.return_value, fresh, after_sleep=1.0)]
                    * int(fresh is not None),
                    task._click_frame_point.call_args_list,
                )
                self.assertEqual(
                    [call(PVP_MEDALS_TEMPLATE, timeout=10.0, name="PVP 箱庭")] * hub_reads,
                    task._wait_for_template.call_args_list,
                )

    def test_departure_retries_visible_leave_once_within_the_original_deadline(self):
        for fresh, ending, expected in (
            ((1714.0, 1017.0), "hub", True),
            ((1714.0, 1017.0), "leave", False),
            (None, "hub", True),
        ):
            with self.subTest(fresh=fresh, ending=ending):
                task = pvp_task()
                task._wait_for_pvp_hub_or_confirm = Mock(
                    side_effect=[
                        ("leave", "成功页:离开", (1728.0, 1008.0)),
                        (ending, "", None),
                    ]
                )
                task.capture_frame = Mock()
                task._leave_button_ocr = Mock(return_value=("成功页:离开", fresh))
                task._click_frame_point = Mock()
                with patch("src.tasks.PVPTask.monotonic", side_effect=[100, 100, 102]):
                    self.assertIs(task._ensure_pvp_hub_after_leave(), expected)
                self.assertEqual(
                    [
                        call(timeout=10.0, return_on_leave=True),
                        call(timeout=8.0, return_on_leave=False),
                    ],
                    task._wait_for_pvp_hub_or_confirm.call_args_list,
                )
                self.assertEqual(
                    [call(task.capture_frame.return_value, fresh, after_sleep=2.0)]
                    * int(fresh is not None),
                    task._click_frame_point.call_args_list,
                )

    def test_result_majority_gates_leave_and_success_requires_confirmed_home(self):
        for visible, home in ((False, False), (True, False), (True, True)):
            with self.subTest(visible=visible, home=home):
                task = pvp_task()
                task._wait_for_ocr_pattern_majority = Mock(return_value=(visible, "反复战斗结果"))
                task._click_screen_reference = Mock()
                task._click_leave_button = Mock(return_value=True)
                task._ensure_pvp_hub_after_leave = Mock(return_value=True)
                task._return_home_from_pvp_hub = Mock(return_value=home)
                self.assertEqual(visible and home, task._wait_result_and_leave(4))
                wait = task._wait_for_ocr_pattern_majority.call_args
                self.assertEqual(4, wait.kwargs["min_matches"])
                self.assertEqual(300, wait.kwargs["timeout"])
                self.assertEqual(
                    task._screen_reference_roi_to_reference_roi(PVP_RESULT_SCREEN_ROI),
                    wait.kwargs["roi"],
                )
                self.assertEqual(
                    [
                        call(
                            *PVP_RESULT_CLOSE_SCREEN_POINT,
                            after_sleep=PVP_RESULT_CLOSE_AFTER_SECONDS,
                        )
                    ]
                    * int(visible),
                    task._click_screen_reference.call_args_list,
                )
                self.assertEqual(int(visible), task._click_leave_button.call_count)
                self.assertEqual(int(visible), task._return_home_from_pvp_hub.call_count)

    def test_return_home_retries_only_while_pvp_hub_remains_visible(self):
        self.assertEqual(
            CHAPTER_HOME_POINT,
            (
                PVP_BACK_HOME_REFERENCE_POINT[0] / REFERENCE_WIDTH,
                PVP_BACK_HOME_REFERENCE_POINT[1] / REFERENCE_HEIGHT,
            ),
        )
        for home_at, hub_visible_until, expected_clicks in ((1, 1, 1), (12, 12, 2), (12, 1, 1)):
            with self.subTest(home_at=home_at, hub_visible_until=hub_visible_until):
                clock = FakeClock()
                task = object.__new__(PVPTask)
                task.config = {}
                task.info_set = Mock()
                task.capture_frame = Mock()
                task._read_home_confirmation_signals = lambda *_: (clock() >= home_at, 0, 0, "")
                task.dismiss_home_announcement = Mock(return_value=False)
                task._wait_for_pvp_hub_clearing_overlays = Mock(return_value=True)
                task._match = Mock()
                task._passes = lambda *_: clock() < hub_visible_until
                task._click_reference = Mock()
                task._wait_loading_if_present = Mock()
                task.sleep = clock.sleep
                with patch("src.tasks.BaseBD2Task.monotonic", clock):
                    self.assertTrue(task._return_home_from_pvp_hub())
                task._wait_for_pvp_hub_clearing_overlays.assert_called_once_with(
                    10.0, phase="PVP 退出", diagnostic="pvp_hub_return_failed",
                )
                home_click = call(*PVP_BACK_HOME_REFERENCE_POINT, after_sleep=2.0)
                self.assertEqual(
                    [home_click] * expected_clicks, task._click_reference.call_args_list
                )
                self.assertEqual(
                    [call("PVP 返回主页")] * expected_clicks,
                    task._wait_loading_if_present.call_args_list,
                )

    def test_defaults_use_single_multiplier_background_mode_first(self):
        task = PVPTask(Mock(), None)
        self.assertEqual(1, task.default_config["竞技场战斗倍数"])
        self.assertTrue(task.default_config["PVP 后台模式"])
        self.assertEqual(
            ["启用", "竞技场战斗倍数", "PVP 后台模式", "后台 PVP 最长等待分钟"],
            list(task.default_config)[:4],
        )
        self.assertEqual(
            {"sub_configs": {True: ["后台 PVP 最长等待分钟"]}},
            task.config_type["PVP 后台模式"],
        )
        for raw, expected in (
            (None, 1),
            ("", 1),
            ("bad", 1),
            (0, 1),
            (41, 1),
            ("10倍", 10),
            (40, 40),
        ):
            probe = pvp_task()
            if raw is not None:
                probe.config["竞技场战斗倍数"] = raw
            self.assertEqual(expected, probe._target_multiplier())
