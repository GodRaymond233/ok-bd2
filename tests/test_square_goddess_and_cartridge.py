import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks.BaseBD2Task import (
    CARTRIDGE_RECENT_ENTRY_POINT,
    BaseBD2Task,
    CartridgeSpecialPageResult,
)
from src.tasks.cartridge_collection import (
    HOME_COLLECTION_ENTRY,
    QUICK_SWITCH_TEMPLATE,
    CollectionRoute,
    CollectionRouteUnconfirmed,
    is_cartridge_collection,
)
from src.tasks.map_trade.navigator_constants import QUICK_SWITCH_TEMPLATE as NAVIGATOR_SWITCH
from src.tasks.MapTradeTask import MapTradeTask
from src.tasks.pvp_background import RecentCartridgeState
from src.tasks.PVPTask import QUICK_PACK_TEMPLATE, TEMPLATE_DIR
from src.utils import task_vision
from src.utils.cartridge_quick_switch import (
    KNOWN_TAB_ORDER,
    read_layout,
)

FIXTURES = Path(__file__).parent / "fixtures" / "quick_switch"


def square_task():
    task = object.__new__(BaseBD2Task)
    task.config = {}
    task.info_set = Mock()
    task.log_info = Mock()
    task.sleep = Mock()
    task.operate_click = Mock()
    task._click_client = Mock()
    return task


class CartridgeFixtureTest(unittest.TestCase):
    def test_collection_rechecks_home_only_for_unsent_entry_before_route_error_handling(self):
        home = np.zeros((72, 128, 3), np.uint8)
        fresh = home.copy()
        unknown = InputTargetChanged()
        unknown.input_not_dispatched = False
        for clicks, still_home, expected in (
            ([InputTargetChanged(), True, True], True, 2),
            ([InputTargetChanged()], False, 1),
            ([unknown], True, 1),
            ([True, InputTargetChanged()], True, 1),
        ):
            task = square_task()
            task._shared_vision = Mock()
            task._shared_vision.return_value.ocr_boxes.return_value = []
            task.capture_frame = Mock(side_effect=[home, fresh, fresh, fresh])
            task._frame_confirms_home = Mock(side_effect=[True, still_home])
            task._save_flow_diagnostic = Mock()
            task.operate_click.side_effect = clicks
            with (
                patch("src.tasks.cartridge_collection.on_shelf", return_value=True),
                patch("src.tasks.cartridge_collection.square_cover_point", return_value=(.4, .6)),
                patch.object(CollectionRoute, "_stable_square", return_value=True),
                patch.object(CollectionRoute, "exit_home", return_value=False),
            ):
                if expected == 2:
                    self.assertIs(task._try_collection_route(Mock(), True),
                                  CartridgeSpecialPageResult.SQUARE_REACHED)
                else:
                    with self.assertRaises(CollectionRouteUnconfirmed) as caught:
                        task._try_collection_route(Mock(), True)
                    if still_home:
                        self.assertIs(caught.exception.__cause__, clicks[-1])
            points = [c.args for c in task.operate_click.call_args_list]
            self.assertEqual(expected, points.count(HOME_COLLECTION_ENTRY))
            self.assertEqual(len(clicks), len(points))
            if expected == 2 or not still_home:
                self.assertIs(fresh, task._frame_confirms_home.call_args.args[0])

    def test_background_cartridge_route_selects_square_and_recovers_only_from_home(self):
        for case in ("square", "quick", "retry", "unexpected_stop", "fallback", "manual", "lost"):
            with self.subTest(case=case):
                task = square_task()
                task._sleep_after_recognition = Mock()
                task._click_recent_cartridge_entry = Mock()
                task._recent_entry_click_lost = Mock(return_value=False)
                task._save_flow_diagnostic = task.log_warning = Mock()
                pending = case not in ("manual", "unexpected_stop")
                pvp = Mock()
                pvp.background_pvp_pending.return_value = pending
                pvp.poll_background_pvp.return_value = "running"
                pvp.wait_background_pvp.return_value = True
                task._executor = SimpleNamespace(get_task_by_class=lambda _: pvp)
                task._recent_cartridge_state = Mock(return_value=RecentCartridgeState(
                    ocr_hit=case != "unexpected_stop", bg_running=True))
                special = (CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED
                           if case == "unexpected_stop" else CartridgeSpecialPageResult.ABSENT)
                task._handle_recent_cartridge_special_pages = Mock(return_value=special)
                confirm = Mock(side_effect=[False, True] if case == "retry" else [True])
                with patch("src.tasks.cartridge_collection.CollectionRoute") as factory:
                    route = factory.return_value
                    route.enter_square.return_value = case not in ("lost", "manual", "fallback")
                    route.exit_home.return_value = case != "lost"
                    if case == "lost":
                        with self.assertRaises(CollectionRouteUnconfirmed):
                            task.open_cartridge_quick_switcher(lambda: True, Mock(), confirm)
                    else:
                        value = task.open_cartridge_quick_switcher(
                            lambda: True, Mock(return_value=True), confirm,
                            accept_square=case == "square")
                        if case == "square":
                            self.assertIs(value, CartridgeSpecialPageResult.SQUARE_REACHED)
                        else:
                            self.assertEqual(case != "manual", value)
                    route.enter_square.assert_called_once()
                    switch_clicks = {"retry": 2, "quick": 1, "unexpected_stop": 1}
                    expected_clicks = switch_clicks.get(case, 0)
                    self.assertEqual(expected_clicks, route.click_switch.call_count)
                    self.assertEqual(case == "fallback", pvp.wait_background_pvp.called)
                    self.assertEqual(case in ("unexpected_stop", "fallback"),
                                     task._click_recent_cartridge_entry.called)

    def test_unknown_collection_landing_stops_all_remaining_map_inputs(self):
        task = object.__new__(MapTradeTask)
        task.config = {}
        task.log_info = task.info_set = task.log_warning = Mock()
        navigator = Mock()
        error = CollectionRouteUnconfirmed("落点未知")
        task.open_cartridge_quick_switcher = Mock(side_effect=error)
        from src.tasks.map_trade.navigator import Navigator

        later = Mock()
        phases = (("跑商", "启用", lambda: Navigator._open_cartridge_quick_switcher(navigator)),
                  ("领取", "启用", later))
        navigator.task = task
        with self.assertRaises(CollectionRouteUnconfirmed):
            task._run_phases(navigator, phases)
        later.assert_not_called()
        navigator.return_home.assert_not_called()

    def test_collection_requires_matching_title_row_and_clear_modal_state(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        def label(text, x=.16, y=.04):
            return text, x, y, ocr_box(text, int(x * 1280), int(y * 720), 80)
        shelf = [label("游戏卡珍藏集？"), label("生活玩法游戏卡带44", .2, .68)]
        self.assertTrue(is_cartridge_collection(frame, shelf, None))
        for labels, panel in ((shelf[:1], None), (shelf, object()),
                              ([*shelf, label("是否要停止自动战斗")], None),
                              ([*shelf, label("反复战斗结果"), label("已完成40次的战斗")], None)):
            self.assertFalse(is_cartridge_collection(frame, labels, panel))

    def test_only_selected_category_is_highlighted(self):
        names = [name for name in KNOWN_TAB_ORDER if name != "每周奖励"]
        boxes = [SimpleNamespace(name=name, x=x-40, y=864, width=80, height=24)
                 for name, x in zip(names, (117, 317, 518, 719, 920, 1121, 1322))]
        for name, selected in (("battle", names[4]), ("life", names[5])):
            with self.subTest(category=name):
                frame = cv2.imread(str(FIXTURES / f"{name}_gameplay_selected_fhd.png"))
                layout = read_layout(frame, boxes)
                self.assertEqual(selected, layout.selected)
                self.assertEqual([selected], [key for key in names if layout.confirms(key, 0.05)])

    def test_dark_square_button_and_home_strip_across_all_three_specs(self):
        for name, expected in (("in_square_dark_button", True), ("home_bottom_strip", False)):
            frame = cv2.imread(str(FIXTURES / f"{name}_1600x901.png"))
            self.assertIsNotNone(frame)
            for spec in (QUICK_SWITCH_TEMPLATE, QUICK_PACK_TEMPLATE, NAVIGATOR_SWITCH):
                with self.subTest(frame=name, spec=spec):
                    result = task_vision.match_template(
                        frame, spec, {}, TEMPLATE_DIR, cache={}, min_size=5
                    )
                    self.assertEqual(expected, task_vision.passes_match(result, spec, {}), result)


def ocr_box(text, x, y, width, height=30):
    return SimpleNamespace(name=text, confidence=0.99, x=x, y=y, width=width, height=height)


class RecentCartridgeEntryRetryTest(unittest.TestCase):
    """分身明确回报「点击没发出」时补点一次，其它异常照旧直接停下。"""

    def task(self):
        task = object.__new__(BaseBD2Task)
        task.info_set = Mock()
        task.sleep = Mock()
        return task

    def test_unsent_click_is_retried_once_at_the_same_entry_point(self):
        task = self.task()
        task.operate_click = Mock(side_effect=[InputTargetChanged("pointer_changed"), True])
        self.assertIs(True, task._click_recent_cartridge_entry())
        self.assertEqual(2, task.operate_click.call_count)
        for click in task.operate_click.call_args_list:
            self.assertEqual(CARTRIDGE_RECENT_ENTRY_POINT, click.args)

    def test_other_failures_still_stop_immediately(self):
        task = self.task()
        error = RuntimeError("boom")
        task.operate_click = Mock(side_effect=error)
        with self.assertRaises(RuntimeError):
            task._click_recent_cartridge_entry()
        task.operate_click.assert_called_once()
        task.sleep.assert_not_called()
