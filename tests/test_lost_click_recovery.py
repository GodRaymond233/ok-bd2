import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.BaseBD2Task import CartridgeSpecialPageResult
from src.tasks.map_trade.action_icons import ActionIconState
from src.tasks.map_trade.calendar import UTC_PLUS_8
from src.tasks.map_trade.collector import Collector
from src.tasks.map_trade.collector_constants import (
    ABSORB_ACTION,
    SEARCH_ACTION,
    SUPPRESS_ACTION,
    SkillExecutionResult,
    SkillFeedbackObservation,
)
from src.tasks.map_trade.models import CollectionMapRole
from src.utils.network_spinner import (
    NETWORK_IDLE_TIMEOUT,
    network_spinner_visible,
    wait_network_idle,
)
from tests import test_equipment_and_activity_daily as activity
from tests import test_map_collection as collection
from tests import test_map_trade_trader as trader_tests
from tests import test_pvp_task as pvp_tests

SPINNER = trader_tests.load_bgr(trader_tests.FIXTURES / "trade_shop" / "before_purchase.png")
CLEAR = np.zeros((1080, 1920, 3), np.uint8)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class SpinnerTest(unittest.TestCase):
    def test_recorded_spinner_survives_scaling_and_compression(self):
        for height in (720, 810, 900, 1080, 1440, 2160):
            frame = cv2.resize(SPINNER, (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
            self.assertTrue(network_spinner_visible(frame), height)
            packed = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])[1]
            self.assertTrue(network_spinner_visible(cv2.imdecode(packed, 1)), height)

    def test_health_bar_plain_ring_and_lone_star_are_not_the_spinner(self):
        bar, ring, star = (np.full((1080, 1920, 3), 60, np.uint8) for _ in range(3))
        cv2.rectangle(bar, (944, 421), (974, 423), (60, 220, 60), -1)
        cv2.circle(ring, (960, 420), 21, (255, 255, 255), 2)
        cv2.circle(star, (960, 420), 4, (255, 255, 255), -1)
        for frame in (bar, ring, star, CLEAR):
            self.assertFalse(network_spinner_visible(frame))

    def test_wait_reports_absent_finished_and_timed_out(self):
        for frames, expected in (([CLEAR], None), ([SPINNER, SPINNER, CLEAR, CLEAR], True),
                                 ([SPINNER, CLEAR, SPINNER, CLEAR, CLEAR], True),
                                 ([SPINNER], False)):
            clock, shown = Clock(), iter(frames)
            with patch("src.utils.network_spinner.monotonic", clock):
                self.assertIs(expected, wait_network_idle(
                    lambda: next(shown, frames[-1]), clock.sleep))
            self.assertLessEqual(clock.now, NETWORK_IDLE_TIMEOUT + .5)


class RecentEntryTest(unittest.TestCase):
    def entry(self, home_until, frame=CLEAR):
        """Home stays confirmed until the click that finally lands."""
        case = pvp_tests.RecentCartridgeTest()
        self.addCleanup(case.doCleanups)
        task = case.make_task([pvp_tests.boxes("普通页面")])
        del task._recent_entry_click_lost
        task.capture_frame = Mock(return_value=frame)
        task._frame_confirms_home = Mock(side_effect=lambda *_: len(case.clicks) < home_until)
        return task, case

    def test_home_that_never_reacts_is_clicked_again_within_a_fixed_budget(self):
        for lands_on, clicks, opened, home_calls in (
            (1, 1, True, 1), (2, 2, True, 1), (3, 3, True, 1), (5, 5, True, 2), (99, 6, False, 2),
        ):
            with self.subTest(lands_on=lands_on):
                task, case = self.entry(lands_on)
                home, quick = Mock(return_value=True), Mock(return_value=True)
                self.assertEqual(opened, task.open_cartridge_quick_switcher(
                    home, quick, lambda: True))
                self.assertEqual(clicks, len(case.clicks))
                self.assertEqual(home_calls, home.call_count)
                self.assertEqual(int(opened), quick.call_count)
                self.assertLess(case.now, 60)

    def test_a_visible_request_or_any_other_page_prevents_the_extra_click(self):
        task, case = self.entry(99, SPINNER)
        self.assertFalse(task._recent_entry_click_lost(2.0))
        self.assertGreater(case.now, NETWORK_IDLE_TIMEOUT)
        task, case = self.entry(99)
        self.assertTrue(task._recent_entry_click_lost(2.0))
        self.assertGreaterEqual(case.now, 2.0)
        task._frame_confirms_home = Mock(side_effect=[True, True, False])
        self.assertFalse(task._recent_entry_click_lost(12.0))
        for result in (CartridgeSpecialPageResult.REPEAT_RESULT_SEEN,
                       CartridgeSpecialPageResult.BLOCKED):
            task, _ = self.entry(99)
            task._recent_entry_click_lost = Mock()
            task._handle_recent_cartridge_special_pages = Mock(return_value=result)
            task.open_cartridge_quick_switcher(lambda: True, Mock(), Mock())
            task._recent_entry_click_lost.assert_not_called()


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


class PurchaseTest(trader_tests.StageHistoryTestCase):
    def test_unanswered_shop_click_is_repeated_once_and_only_on_the_same_button(self):
        for case, clicks, bought in (("answered", 1, True), ("lost", 2, True), ("dead", 2, False),
                                     ("late", 1, True), ("sold", 1, False), ("moved", 1, False),
                                     ("rollover", 1, False), ("unsent", 2, True)):
            with self.subTest(case=case):
                self.reset_stage_history()
                clock = Clock()
                trader = trader_tests.create_trader()
                trader.task.log_info = trader.task.log_warning = Mock()
                trader.task.sleep = clock.sleep
                trader.task.operate_click = Mock()
                trader.now_provider = lambda: datetime(2026, 12, 22, 12, tzinfo=UTC_PLUS_8)
                sent = []

                def dialog(sent=sent, case=case, clock=clock):
                    return (bool(sent) and case in ("answered", "unsent")
                            or len(sent) == 2 and case == "lost"
                            or bool(sent) and case == "late"
                            and trader._wait_for_buy_all_favorites_state.call_count > 1)

                def click(point, _shape, after_sleep=0, case=case, sent=sent):
                    if case == "unsent" and trader.vision.click_client.call_count == 1:
                        raise InputTargetChanged("user pointer input")
                    sent.append(point)
                    if case == "rollover":
                        trader.now_provider = lambda: datetime(2026, 12, 23, 9, tzinfo=UTC_PLUS_8)

                def button(*_args, case=case, sent=sent):
                    if case == "sold" and sent:
                        return None, CLEAR
                    if dialog():  # the dialog title carries the button text
                        return (960, 380), CLEAR
                    return ((1300, 1004) if case == "moved" and sent else (1445, 1004)), CLEAR

                trader.vision.capture = lambda: CLEAR
                trader.vision.click_client = Mock(side_effect=click)
                trader._wait_for_buy_all_favorites_state = Mock(side_effect=button)
                trader._purchase_confirmation_hits = lambda _f: (2 * dialog(), "")
                trader._wait_for_purchase_completion = Mock(return_value=True)
                with patch("src.tasks.map_trade.trader_buy.monotonic", clock):
                    self.assertEqual(bought, trader.buy_all_favorites())
                self.assertEqual(clicks, trader.vision.click_client.call_count)
                self.assertEqual(int(bought), trader.task.operate_click.call_count)
                record = run_history.read_stage(trader.task, "购买全部收藏")
                self.assertEqual("done" if bought else None, record.get("state"))


class CollectionTest(unittest.TestCase):
    role = CollectionMapRole.BATTLE_AREA_1

    def collector(self, action, spinner, counts, *, switch=False):
        """``spinner(clicks, now)`` says whether the request indicator is on screen."""
        case = collection.CollectionSkillTest()
        self.addCleanup(case.doCleanups)
        collector, clicks, _, progress = case._skill_collector(
            {action.icon.name: ActionIconState.AVAILABLE}, {})
        clock = Clock()
        collector.task.sleep = clock.sleep
        collector.task.config["未决吸收补点测试"] = switch
        collector.vision.capture = lambda: (
            SPINNER if spinner(len(clicks), clock.now) else CLEAR)
        collector.vision.ocr_text = lambda _f, name, **_: (
            "87" if name == "探查倒计时" else "" if "反馈" in name
            else counts(len(clicks), clock.now))
        collector._read_count_window = Collector._read_count_window.__get__(collector)
        collector._read_action_feedback = Mock(return_value=SkillFeedbackObservation("", None))
        collector._open_skill_menu = Mock(return_value=True)
        card = collection.CARD_BY_ID["Q_sp1"]
        target = next(item for item in card.targets if item.role == self.role)
        collector._collection_target = (card, target)
        collector.navigator.current_collection_target = lambda _card: target.key
        self.enterContext(patch("src.utils.network_spinner.monotonic", clock))
        progress.reconcile_pending(action.name, (4, 21 if action is ABSORB_ACTION else 80))
        return collector, clicks, progress, clock

    def run_action(self, collector, action):
        return collector._use_actions((action,), card_id="Q_sp1", map_role=self.role)

    def test_a_request_in_flight_blocks_the_first_press_until_it_ends(self):
        for ends, clicks, state in ((5.0, 1, "settled"), (1e9, 0, None)):
            with self.subTest(ends=ends):
                collector, sent, progress, _ = self.collector(
                    ABSORB_ACTION, lambda _n, now, ends=ends: now < ends,
                    lambda n, _now: f"{4 + n}/21")
                result = self.run_action(collector, ABSORB_ACTION)
                self.assertEqual(clicks, len(sent), result.message)
                self.assertEqual(bool(clicks), result.completed)
                record = progress.get_action_record("Q_sp1", self.role, "吸收")
                self.assertEqual(state, record and record["state"])
                self.assertEqual(4 + clicks, progress.effective_used("吸收"))
                if not clicks:
                    self.assertTrue(result.review_required)

    def test_late_deduction_is_settled_and_an_unknown_one_is_never_pressed_again(self):
        for action, limit in ((ABSORB_ACTION, 21), (SUPPRESS_ACTION, 80)):
            for deducted in (True, False):
                for switch in (False, True):
                    with self.subTest(action=action.name, deducted=deducted, switch=switch):
                        landed = []

                        def spinner(n, now, landed=landed):
                            if n and not landed:
                                landed.append(now)
                            return bool(n) and now < landed[0] + 12

                        collector, sent, progress, _ = self.collector(
                            action, spinner,
                            lambda n, now, landed=landed, limit=limit, deducted=deducted: (
                                f"{4 + int(bool(deducted and landed and now >= landed[0] + 12))}"
                                f"/{limit}"),
                            switch=switch)
                        result = self.run_action(collector, action)
                        self.assertEqual(1, len(sent), result.message)
                        self.assertEqual(deducted, result.completed, result.message)
                        record = progress.get_action_record("Q_sp1", self.role, action.name)
                        self.assertEqual("settled" if deducted else "blocked", record["state"])
                        self.assertEqual(5, progress.effective_used(action.name))

    def test_search_waits_for_the_request_and_a_lost_search_keeps_other_cards(self):
        collector, sent, _, clock = self.collector(
            SEARCH_ACTION, lambda _n, now: now < 5, lambda *_: "")
        collector._read_action_feedback = Mock(
            return_value=SkillFeedbackObservation("探查", "success", 1.0))
        collector._start_search(card_id="Q_sp1", map_role=self.role)
        self.assertEqual(1, len(sent))
        self.assertGreaterEqual(clock.now, 5)

        collector, sent, _, clock = self.collector(SEARCH_ACTION, lambda *_: False, lambda *_: "")
        collector._search_started_without_feedback = Mock(return_value=False)
        collector._search_running = Mock(return_value=False)
        collector.task.log_warning = Mock()
        result = collector._ensure_search(card_id="Q_sp1", map_role=self.role)
        self.assertIsInstance(result, SkillExecutionResult)
        self.assertEqual(2, len(sent))
        self.assertTrue(result.review_required)
        collector.task.log_warning.assert_called_once()
        self.assertTrue(collector._skill_failure("Q_sp1", "主区探查", result).retryable)


if __name__ == "__main__":
    unittest.main()
