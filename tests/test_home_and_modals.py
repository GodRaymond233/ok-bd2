import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.BD2Interaction import (
    MAX_UNSENT_RETRIES,
    InputTargetChanged,
    UnsentInputRetry,
)
from src.tasks import run_history
from src.tasks.BaseBD2Task import (
    SCENE_HOME_MAX_CLICKS,
    TEMPLATE_DIR,
    TOP_LEFT_BACK_CHEVRON_RATIO,
    BaseBD2Task,
)
from src.tasks.trigger.AutoLoginTask import AutoLoginTask
from src.utils.home_confirmation import (
    HOME_ANNOUNCEMENT_CLEAR_RELATIVE_POINT,
    HOME_DIMMED_P95_THRESHOLD_DEFAULT,
    HOME_LEFT_COLUMN_OCR_RELATIVE_ROI,
    home_confirmation_passes,
    home_gacha_ocr_with_fallback,
    home_left_column_hits,
    home_left_column_p95_brightness,
    home_popup_kind,
    home_popup_target,
    home_temporary_announcement_detected,
    modal_backdrop_point,
    modal_close_glyph,
    modal_close_point,
    modal_panel_bbox,
    scene_fixed_home_point,
    scene_home_button_point,
)
from src.utils.vision_models import MatchResult
from tests.helpers import FakeClock
from tests.helpers.modal_glyph import draw_close_glyph


def home_task(kind=BaseBD2Task, boxes=()):
    task = object.__new__(kind)
    task.config = {}
    task.info = {}
    task.clicks = []
    task.info_set = task.info.__setitem__
    task.log_info = Mock()
    task.log_warning = Mock()
    task.sleep = Mock()
    task._save_flow_diagnostic = Mock()
    task.operate_click = lambda x, y, **_: task.clicks.append((x, y))
    task._sleep_after_recognition = Mock()
    task._shared_vision = lambda: SimpleNamespace(
        ocr_text=lambda *_, **kw: "", ocr_boxes=lambda *_, **kw: boxes
    )
    task.ocr = lambda **_: boxes
    return task


class HomeConfirmationTest(unittest.TestCase):
    def test_scene_exit_relocates_unsent_clicks_with_a_shared_budget(self):
        uncertain = InputTargetChanged()
        uncertain.input_not_dispatched = False
        for failures, error, succeeds in ((1, InputTargetChanged(), True),
                                          (6, InputTargetChanged(), False), (1, uncertain, False)):
            with self.subTest(failures=failures, succeeds=succeeds):
                task = home_task()
                task.capture_frame = Mock(side_effect=range(failures + 2))
                task._read_home_confirmation_signals = lambda frame, _: (frame == failures + 1,)
                task.dismiss_home_announcement = Mock(return_value=False)
                leave = Mock(side_effect=[error] * failures + [True])
                if succeeds:
                    self.assertTrue(task.prepare_home("场景", exit_scene=leave, recover=False))
                    self.assertEqual("1/1", task.info["场景点击次数"])
                else:
                    with self.assertRaises(InputTargetChanged):
                        task.prepare_home("场景", exit_scene=leave, recover=False)
                self.assertEqual(list(range(failures + int(succeeds))),
                                 [c.args[0] for c in leave.call_args_list])

    def test_home_and_temporary_announcement_require_their_own_three_signals(self):
        for text, votes, required, bright, gacha, home, announcement in (
            ("我的小屋 经营管理格鲁TALK 街机游戏", 3, 2, 253, "抽抽乐", True, False),
            ("经营管理格鲁TALK 街機遊戲", 1, 2, 253, "抽抽乐", False, False),
            ("我的小屋", 1, 1, 253, "抽抽乐", True, False),
            ("设置 公告", 0, 1, 253, "抽抽乐", False, False),
            ("我的小屋 格鲁TALK", 2, 2, 126, "抽抽乐", False, True),
            ("我的小屋 格鲁TALK", 2, 2, 185, "", False, False),
            ("我的小屋", 1, 2, 126, "抽抽乐", False, False),
            ("我的小屋 格鲁TALK", 2, 2, 126, "", False, False),
        ):
            with self.subTest(text=text, bright=bright, gacha=gacha):
                hits = home_left_column_hits(text)
                self.assertEqual(votes, hits)
                signals = dict(
                    left_hits=hits,
                    required_left_hits=required,
                    brightness=bright,
                    brightness_threshold=HOME_DIMMED_P95_THRESHOLD_DEFAULT,
                    gacha_ocr_text=gacha,
                )
                self.assertEqual(home, home_confirmation_passes(**signals))
                self.assertEqual(announcement, home_temporary_announcement_detected(**signals))

    def test_gacha_ocr_stops_at_first_match_or_exhausts_scales(self):
        for texts, selected, expected_text in (
            (("", "抽 抽 乐"), 2.0, "抽 抽 乐"),
            (("其他文字", "", ""), None, "其他文字"),
        ):
            with self.subTest(texts=texts):
                read = Mock(side_effect=texts)
                result = home_gacha_ocr_with_fallback(read)
                attempts = tuple(zip((1.0, 2.0, 3.0), texts))
                self.assertEqual(attempts, result.attempts)
                self.assertEqual([s for s, _ in attempts], [c.args[0] for c in read.call_args_list])
                self.assertEqual(
                    (selected is not None, selected, expected_text),
                    (result.matched, result.selected_scale, result.text),
                )


class SceneFixedHomePointTest(unittest.TestCase):
    def test_known_scene_title_returns_the_calibrated_point(self):
        for text in ("格鲁菲餐厅", "格鲁菲餐厅 Lv.18", "格鲁菲餐厅Lv.18"):
            with self.subTest(text=text):
                self.assertEqual((0.9365, 0.0555), scene_fixed_home_point(text))
        self.assertEqual((0.0895, 0.0463), scene_fixed_home_point("游戏卡珍藏集"))
        for text in ("我的小屋", "经营管理", "", None):
            with self.subTest(text=text):
                self.assertIsNone(scene_fixed_home_point(text))

    def test_home_scan_uses_the_fixed_point_for_a_known_scene(self):
        boxes = [SimpleNamespace(name="格鲁菲餐厅 Lv.18")]
        task = home_task(boxes=boxes)
        task._read_home_confirmation_signals = lambda *_: (False, 0, 210.0, "")
        task._match_house_button = lambda _: None
        home, hint = task._home_scan(np.zeros((100, 100, 3), np.uint8))
        self.assertEqual((False, True), (home, hint))
        self.assertEqual((0.9365, 0.0555), task._scene_home_point)

    def test_home_scan_keeps_the_geometric_path_for_unknown_scenes(self):
        task = home_task(boxes=[SimpleNamespace(name="我的小屋")])
        task._read_home_confirmation_signals = lambda *_: (False, 0, 210.0, "")
        task._match_house_button = lambda _: None
        home, hint = task._home_scan(np.zeros((100, 100, 3), np.uint8))
        self.assertEqual((False, False), (home, hint))
        self.assertIsNone(task._scene_home_point)


class ReturnHomeTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        store = run_history.RunHistoryStore(Path(temp_dir.name) / "runs")
        patcher = patch.object(run_history, "default_store", return_value=store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_activity_exit_rejects_a_different_list_and_waits_for_home_without_more_clicks(self):
        unknown = (False, False)
        for home in (False, True):
            task, clicks = self._task([unknown, unknown, (home, False)])
            task.config["自动返回主页最大步数"] = 4
            action = ("退出活动挑战战斗列表", (.087, .046))
            task._activity_return_control = Mock(
                side_effect=[action, action, ("退出活动普通战斗列表", (.087, .046))]
            )
            task._activity_exit_trace = {}
            self.assertIs(home, task.auto_return_main_home())
            self.assertEqual([action[1]], clicks)
            self.assertEqual("活动主页", task._activity_exit_trace["expected"])
            self.assertEqual(home, task._activity_exit_trace["home"])

    def test_activity_exit_relocates_unsent_clicks_and_respects_budget_and_guards(self):
        unknown = (False, False)
        home = (True, False)
        list_ctrl = ("退出活动普通战斗列表", (0.087, 0.046))
        home_ctrl = ("退出活动主页", (0.09, 0.046))

        # 1) 两步退出链：第1步多次未发送后成功并复位预算，第2步再遇多次未发送仍可重识成功回主页。
        task, _ = self._task([unknown] * 8 + [home])
        task.config["自动返回主页最大步数"] = 2
        task._activity_return_control = Mock(
            side_effect=[list_ctrl] * 8 + [home_ctrl] * 8,
        )
        task._activity_exit_trace = {}
        active_flags = []
        dispatched = []
        interrupts = {
            "自动返回主页-退出活动普通战斗列表": 3,
            "自动返回主页-退出活动主页": 3,
        }

        def operate_click(x, y, **kwargs):
            active_flags.append(UnsentInputRetry.active())
            name = kwargs.get("name")
            if interrupts.get(name, 0) > 0:
                interrupts[name] -= 1
                raise InputTargetChanged("输入已恢复，需重新识别点击目标，本次点击尚未发送")
            dispatched.append((name, (x, y)))

        task.operate_click = operate_click
        self.assertTrue(task.auto_return_main_home())
        self.assertEqual([True] * 8, active_flags)
        self.assertEqual(
            [("自动返回主页-退出活动普通战斗列表", list_ctrl[1]),
             ("自动返回主页-退出活动主页", home_ctrl[1])],
            dispatched,
        )
        self.assertEqual(
            {"退出活动普通战斗列表": 1, "退出活动主页": 1},
            task._activity_exit_trace["clicks"],
        )

        # 2) 中断期间已手动回到主页：下一轮顶部直接确认主页，不再补点。
        task, _ = self._task([unknown, home])
        task.config["自动返回主页最大步数"] = 2
        task._activity_return_control = Mock(side_effect=[home_ctrl, home_ctrl])
        task.operate_click = Mock(side_effect=InputTargetChanged("stale"))
        self.assertTrue(task.auto_return_main_home())
        self.assertEqual(1, task.operate_click.call_count)

        # 3) 中断期间跳到非预期活动列表：受 last_activity_action 守卫拦截且不继续点击。
        task, _ = self._task([unknown, unknown, unknown, unknown])
        task.config["自动返回主页最大步数"] = 4
        task._activity_return_control = Mock(
            side_effect=[
                list_ctrl, list_ctrl,
                home_ctrl, home_ctrl,
                ("退出活动挑战战斗列表", (0.087, 0.046)),
            ],
        )
        attempts = []

        def interrupt_on_second(x, y, **kwargs):
            attempts.append(kwargs.get("name"))
            if len(attempts) == 2:
                raise InputTargetChanged("stale")

        task.operate_click = interrupt_on_second
        self.assertFalse(task.auto_return_main_home())
        self.assertEqual(
            ["自动返回主页-退出活动普通战斗列表", "自动返回主页-退出活动主页"],
            attempts,
        )

        # 4) 连续耗尽 MAX_UNSENT_RETRIES 预算后中止并进入冷却。
        task, _ = self._task([unknown] * (MAX_UNSENT_RETRIES + 2))
        task.config["自动返回主页最大步数"] = 2
        task._activity_return_control = Mock(return_value=home_ctrl)
        task.operate_click = Mock(side_effect=InputTargetChanged("stale"))
        self.assertFalse(task.auto_return_main_home())
        self.assertEqual(MAX_UNSENT_RETRIES + 1, task.operate_click.call_count)
        self.assertGreater(task._auto_return_home_cooldown_until, 0.0)

        # 5) 投递状态不明（input_not_dispatched=False）或普通异常：绝不重试，立即中止。
        ambiguous = InputTargetChanged("ambiguous")
        ambiguous.input_not_dispatched = False
        for error in (ambiguous, RuntimeError("boom")):
            with self.subTest(error=type(error).__name__):
                task, _ = self._task([unknown, unknown])
                task.config["自动返回主页最大步数"] = 4
                task._activity_return_control = Mock(return_value=home_ctrl)
                task.operate_click = Mock(side_effect=error)
                self.assertFalse(task.auto_return_main_home())
                self.assertEqual(1, task.operate_click.call_count)

    def _task(self, home_results, *, house_match=None, scene_points=None):
        task = home_task()
        task.config.update(
            {
                "自动返回主页最大步数": 1,
                "自动返回主页失败冷却秒数": 30.0,
                "返回主页动作确认秒数": 0.0,
            }
        )
        task.capture_frame = Mock(return_value=np.zeros((100, 100, 3), np.uint8))
        results = iter(home_results)
        points = iter(scene_points or ())

        def signals(*_):
            task._test_state = next(results)
            task._scene_home_point = next(points, None)
            return task._test_state[0], 0, 255.0, ""

        def scan(frame, observation=None):
            if observation is None:
                signals(frame)
            return task._test_state

        task._read_home_confirmation_signals = signals
        task._home_scan = scan
        task._match_house_button = lambda _: house_match
        task._click_top_left_back = lambda *_, **kw: False
        task.dismiss_home_announcement = lambda *_: False
        task._auto_return_home_cooldown_until = 0.0
        return task, task.clicks

    def test_return_click_needs_stable_evidence_and_a_fresh_home_frame(self):
        hint, home, unknown = (False, True), (True, False), (False, False)
        house = MatchResult(0.95, (40, 20), (20, 20))
        point = (0.9363, 0.0535)
        for name, frames, match, points, steps, success, clicks in (
            ("already home", [hint, home], house, [], 1, True, []),
            ("lost house", [hint, unknown], house, [], 1, False, []),
            ("still away", [hint] * 3 + [unknown], house, [], 1, False, [(0.5, 0.3)]),
            ("restaurant", [hint] * 3 + [home], None, [point] * 4, 1, True, [point]),
            (
                "moving control",
                [hint] * 3,
                None,
                [point, (0.9, 0.0535), (0.9, 0.0535)],
                1,
                False,
                [],
            ),
            (
                "click cap",
                [hint] * 40,
                None,
                [point] * 40,
                12,
                False,
                [point] * SCENE_HOME_MAX_CLICKS,
            ),
            ("unrecognized scene", [unknown], None, [], 4, False, []),
        ):
            with self.subTest(name=name):
                task, actual = self._task(frames, house_match=match, scene_points=points)
                task.config["自动返回主页最大步数"] = steps
                task.send_key = Mock()
                self.assertEqual(success, task.auto_return_main_home())
                self.assertEqual(clicks, actual)
                task.send_key.assert_not_called()
                if not success:
                    captures = task.capture_frame.call_count
                    self.assertGreater(task._auto_return_home_cooldown_until, 0.0)
                    self.assertFalse(task.auto_return_main_home())
                    self.assertEqual(captures, task.capture_frame.call_count)
                    task.log_warning.assert_called_once()
                    self.assertTrue(task.log_warning.call_args.kwargs["notify"])

    def test_home_click_relocates_once_when_input_was_not_sent(self):
        hint, home = (False, True), (True, False)
        house = MatchResult(0.95, (40, 20), (20, 20))
        task, _ = self._task([hint] * 6 + [home], house_match=house)
        task.config["自动返回主页最大步数"] = 3
        attempts = []

        def operate_click(x, y, **_):
            attempts.append((x, y))
            if len(attempts) == 1:
                raise InputTargetChanged("子会话游戏未取得前台")

        task.operate_click = operate_click
        self.assertTrue(task.auto_return_main_home())
        self.assertEqual(2, len(attempts))
        self.assertEqual(attempts[0], attempts[1])

    def test_daily_recovery_waits_through_transition_with_one_click_budget(self):
        away, home = (False, False), (True, False)
        task, _ = self._task([away] * 4 + [home])
        task.config["自动返回主页最大步数"] = 6
        task._click_top_left_back = Mock(side_effect=[False, True])
        self.assertTrue(task.recover_daily_home())
        self.assertEqual(task._click_top_left_back.call_count, 2)

        task, _ = self._task([away] * 20)
        task.config["自动返回主页最大步数"] = 6
        task._click_top_left_back = Mock(return_value=True)
        self.assertFalse(task.recover_daily_home())
        self.assertFalse(task.recover_daily_home())
        task._click_top_left_back.assert_called_once()

    def test_daily_recovery_observes_home_in_cooldown_and_propagates_stop(self):
        task, clicks = self._task([(True, False)])
        task._auto_return_home_cooldown_until = float("inf")
        self.assertTrue(task.recover_daily_home())
        self.assertEqual([], clicks)
        for error in (TaskDisabledException, FinishedException):
            for boundary in ("capture_frame", "operate_click"):
                with self.subTest(error=error, boundary=boundary):
                    task, clicks = self._task(
                        [(False, True)] * 6, scene_points=[(0.9363, 0.0535)] * 6
                    )
                    setattr(task, boundary, Mock(side_effect=error))
                    with self.assertRaises(error):
                        task.recover_daily_home()
                    self.assertEqual([], clicks)
                    task.log_warning.assert_not_called()
                    self.assertEqual(0.0, task._auto_return_home_cooldown_until)

    def test_dimmed_home_cleanup_requires_fresh_bright_confirmation(self):
        for clears in (True, False):
            with self.subTest(clears=clears):
                task, clicks = self._task([])
                del task._home_scan
                del task.dismiss_home_announcement
                del task._read_home_confirmation_signals
                dark = np.full((1080, 1920, 3), 80, dtype=np.uint8)
                bright = np.full_like(dark, 255)
                task.capture_frame = Mock(side_effect=[dark, bright if clears else dark])

                def read_text(_frame, _name, *, relative_roi, **_kwargs):
                    if relative_roi == HOME_LEFT_COLUMN_OCR_RELATIVE_ROI:
                        return "我的小屋 格鲁TALK"
                    if _name == "返回主页公告":
                        return "更新 抢先看"
                    return "抽抽乐"

                task._shared_vision = lambda: SimpleNamespace(ocr_text=read_text)
                task._bd2_ocr_boxes = lambda *_args, **_kwargs: []
                task._sleep_after_recognition = lambda: None
                self.assertEqual(clears, task.auto_return_main_home())
                self.assertEqual([HOME_ANNOUNCEMENT_CLEAR_RELATIVE_POINT], clicks)
                self.assertEqual(2, task.capture_frame.call_count)


HOUSE_WIDTH, HOUSE_HEIGHT = 3840, 2160
TEMPLATE_NAME = "return_home_house_button_alpha.png"
# 实机 4K 帧上的图标 bbox（房子+齿轮），模板即由此 1:2 下采样得到。
ICON_BOX = (3334, 76, 3422, 160)
# 「我的小屋 → 分享设置」按钮（白色胶囊，含深色齿轮图标与文字）。
PILL_BOX = (3205, 60, 3570, 142)


def _background():
    return np.full((HOUSE_HEIGHT, HOUSE_WIDTH, 3), 32, dtype=np.uint8)


def _frame_with_icon():
    frame = _background()
    template = cv2.imread(str(TEMPLATE_DIR / TEMPLATE_NAME), cv2.IMREAD_UNCHANGED)
    assert template is not None
    left, top, right, bottom = ICON_BOX
    scaled = cv2.resize(template, (right - left, bottom - top), interpolation=cv2.INTER_CUBIC)
    alpha = scaled[:, :, 3:4].astype(np.float32) / 255.0
    target = frame[top:bottom, left:right].astype(np.float32)
    frame[top:bottom, left:right] = (
        scaled[:, :, :3].astype(np.float32) * alpha + target * (1.0 - alpha)
    ).astype(np.uint8)
    return frame


def _frame_with_share_pill():
    """模拟「我的小屋」右上角：白色圆角胶囊 + 深色文字/齿轮。"""
    frame = _background()
    left, top, right, bottom = PILL_BOX
    cv2.rectangle(frame, (left + 30, top), (right - 30, bottom), (232, 232, 226), -1)
    cv2.circle(frame, (left + 30, (top + bottom) // 2), (bottom - top) // 2, (232, 232, 226), -1)
    cv2.circle(frame, (right - 30, (top + bottom) // 2), (bottom - top) // 2, (232, 232, 226), -1)
    # 左侧深色圆形里的白色双齿轮（旧模板就是在这里/胶囊白底上误命中）。
    cv2.circle(frame, (left + 36, (top + bottom) // 2), 26, (46, 46, 46), -1)
    for offset in (-10, 10):
        cv2.circle(
            frame, (left + 36 + offset, (top + bottom) // 2 + offset // 2), 11, (240, 240, 240), -1
        )
    for word_x in (150, 230, 310):
        cv2.rectangle(
            frame,
            (left + word_x, top + 26),
            (left + word_x + 56, bottom - 26),
            (60, 60, 60),
            -1,
        )
    return frame


class ReturnControlImageTest(unittest.TestCase):
    def test_settlement_and_trade_controls_do_not_hide_the_top_left_return(self):
        root = Path(__file__).parent / "fixtures" / "scene_home_button"
        for name in ("daily_settlement_1080p.png", "trade_sell_1080p.png"):
            source = cv2.imread(str(root / name))
            for height in (720, 1080, 1200, 1440, 1600, 2160):
                with self.subTest(name=name, height=height):
                    frame = cv2.resize(source, (round(height * 16 / 9), height),
                                       interpolation=cv2.INTER_LINEAR)
                    self.assertIsNone(scene_home_button_point(frame))
                    task = home_task()
                    self.assertTrue(task._click_top_left_back(frame, 1))
                    self.assertAlmostEqual(.0896, task.clicks[0][0], delta=.006)
                    self.assertAlmostEqual(.0444, task.clicks[0][1], delta=.006)

    def test_bright_background_keeps_the_open_h_return_control(self):
        path = Path(__file__).parent / "fixtures/scene_home_button/restaurant_bright_1080p.png"
        frame = cv2.imread(str(path))
        plate = frame[85:103, 1789:1807].copy()
        frame[55:113, 1764:1832] = 250
        frame[85:103, 1789:1807] = plate
        for scale in (1., 4 / 3, 2.):
            with self.subTest(scale=scale):
                point = scene_home_button_point(cv2.resize(frame, None, fx=scale, fy=scale))
                self.assertIsNotNone(point)
                self.assertAlmostEqual(.9365, point[0], delta=.006)

    def test_house_and_scene_controls_reject_similar_hud_elements(self):
        task = home_task()
        result = task._match_house_button(_frame_with_icon())
        self.assertIsNotNone(result)
        for axis in (0, 1):
            center = result.position[axis] + result.size[axis] // 2
            self.assertAlmostEqual((ICON_BOX[axis] + ICON_BOX[axis + 2]) / 2, center, delta=6)
        self.assertIsNone(task._match_house_button(_frame_with_share_pill()))
        frame = _background()
        frame[36:126, 3270:3610] = (202, 211, 219)
        frame[58:96, 3405:3480] = 50
        with patch(
            "src.utils.task_vision.match_template",
            return_value=MatchResult(0.96, (3542, 6), (84, 106)),
        ):
            self.assertIsNone(task._match_house_button(frame))

        def detect(name, scale=1.0):
            frame = cv2.imread(str(Path(__file__).parent / "fixtures" / "scene_home_button" / name))
            self.assertIsNotNone(frame, name)
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            return scene_home_button_point(frame)

        bright = detect("restaurant_bright_1080p.png")
        self.assertIsNotNone(bright)
        self.assertAlmostEqual(0.9365, bright[0], delta=0.006)
        self.assertAlmostEqual(0.0555, bright[1], delta=0.006)
        for scale in (1.0, 1.5, 2.0):
            with self.subTest(share_settings_scale=scale):
                self.assertIsNone(detect("my_home_720p.png", scale))
        self.assertIsNone(detect("restaurant_720p.png"))
        smaller, larger = (detect("restaurant_720p.png", s) for s in (1.5, 2.0))
        self.assertIsNotNone(smaller)
        self.assertIsNotNone(larger)
        self.assertAlmostEqual(smaller[0], larger[0], delta=0.004)
        self.assertAlmostEqual(smaller[1], larger[1], delta=0.006)

    def test_back_bar_click_targets_the_chevron_at_each_resolution(self):
        template = cv2.imread(str(TEMPLATE_DIR / "back_return_bar_arrow.png"))
        self.assertIsNotNone(template)
        for width, height in ((2560, 1440), (1920, 1080), (1280, 720)):
            with self.subTest(width=width):
                frame = np.full((height, width, 3), (36, 34, 30), np.uint8)
                w, h = (max(8, round(v * width / 1920)) for v in template.shape[1::-1])
                frame[18 : 18 + h, 20 : 20 + w] = cv2.resize(
                    template, (w, h), interpolation=cv2.INTER_AREA
                )
                task = home_task()
                self.assertTrue(task._click_top_left_back(frame, 1))
                self.assertEqual(1, len(task.clicks))
                x, y = task.clicks[0]
                rx, ry = TOP_LEFT_BACK_CHEVRON_RATIO
                ex, ey = 20 + round(w * rx), 18 + round(h * ry)
                tolerance = max(3.0, ex * 0.08)
                self.assertAlmostEqual(x * width, ex, delta=tolerance)
                self.assertAlmostEqual(y * height, ey, delta=tolerance)


HEIGHT, WIDTH = 1080, 1920
# 实机「登录加成」帧在 1920x1080 下的面板 bbox（X 中心实测 1480,285）。
REAL_PANEL = (424, 178, 1081, 641)
# 实机「公告板」帧在 3840x2160 下的面板 bbox（X 中心换算 2656,531）。
BIG_HEIGHT, BIG_WIDTH = 2160, 3840
BOARD_PANEL = (1120, 460, 1600, 1220)
BOARD_CLOSE = (2656, 531)


def _dimmed_frame(value: int = 70, size=(HEIGHT, WIDTH)):
    return np.full((size[0], size[1], 3), value, dtype=np.uint8)


def _popup_frame(bbox=REAL_PANEL, close=(1480, 285), with_glyph=True):
    frame = _dimmed_frame()
    left, top, width, height = bbox
    frame[top : top + height, left : left + width] = 255
    if with_glyph:
        draw_close_glyph(frame, close)
    return frame


def _board_frame(with_glyph=True):
    frame = _dimmed_frame(size=(BIG_HEIGHT, BIG_WIDTH))
    left, top, width, height = BOARD_PANEL
    frame[top : top + height, left : left + width] = 245
    if with_glyph:
        draw_close_glyph(frame, BOARD_CLOSE, size=39)
    return frame


class HomeModalTest(unittest.TestCase):
    def test_sale_confirmation_owns_the_frame_and_excludes_payment_boxes(self):
        frame = _dimmed_frame(39)
        h, w = frame.shape[:2]

        def box(label, x, y):
            return SimpleNamespace(
                name=label, x=(x - 0.02) * w, y=(y - 0.01) * h, width=0.04 * w, height=0.02 * h
            )

        sale = [box("首次倒数", 0.3, 0.4), box("限购", 0.6, 0.2), box("购买 $4.29", 0.6, 0.73)]
        dialog = [
            box("关闭弹窗", 0.5, 0.42),
            box("可在礼包菜单购买该商品", 0.5, 0.48),
            box("取消", 0.45, 0.58),
            box("确认", 0.55, 0.58),
        ]
        task = home_task(boxes=sale + dialog)
        vision = SimpleNamespace(
            ocr_text=lambda *a, **kw: " ".join(b.name for b in sale + dialog),
            ocr_boxes=lambda *a, **kw: sale + dialog,
        )
        task._shared_vision = lambda: vision
        for labels, kind, expected in [
            (sale, "限时礼包", (0.01, 0.5)),
            (sale + dialog, "关闭弹窗", (0.55, 0.58)),
            (sale + dialog + [box("支付", 0.56, 0.58)], "关闭弹窗", None),
            (dialog[:-1] + [box("确认", 0.4, 0.58)], "关闭弹窗", None),
        ]:
            point, _, _ = home_popup_target(kind, frame, labels)
            if expected is None:
                self.assertIsNone(point)
            else:
                np.testing.assert_allclose(point, expected)
        self.assertIsNone(home_popup_target("限时礼包", _dimmed_frame(180), sale)[0])
        for text in ("登录活动 第1天 第2天 第3天 购买", "更新抢先看", "我的小屋抽抽乐"):
            self.assertIsNone(home_popup_kind(text))
        with (
            patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(10, 40, 2)),
            patch("src.tasks.BaseBD2Task.modal_cancel_point", side_effect=AssertionError),
        ):
            for _ in range(2):
                self.assertTrue(task.dismiss_home_announcement(frame, (False, 0, 40, ""), "测试"))
            with self.assertRaisesRegex(RuntimeError, "2 次"):
                task.dismiss_home_announcement(frame, (False, 0, 40, ""), "测试")
        np.testing.assert_allclose(task.clicks, [(0.55, 0.58)] * 2)

    def test_result_waits_for_glyph_and_fresh_confirmation_before_reporting_count(self):
        task = home_task()
        frame = _dimmed_frame()
        boxes = [
            SimpleNamespace(name=label, x=655, y=240, width=130, height=24)
            for label in ("反复战斗结果", "已完成40次的战斗", "31胜9负", "+积分246", "胜利分2712")
        ]
        task._executor = Mock()
        pvp = task._executor.get_task_by_class.return_value
        with patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(10, 80, 2)):
            for _ in range(3):
                task._dismiss_known_home_popup(frame, boxes, "测试", "反复战斗结果")
            with self.assertRaisesRegex(RuntimeError, "3 次"):
                task._dismiss_known_home_popup(frame, boxes, "测试", "反复战斗结果")
            self.assertEqual(task.clicks, [])
            task._reset_home_modal_attempts()
            with patch(
                "src.utils.home_confirmation._result_close_point", return_value=(0.62, 0.28)
            ):
                task._dismiss_known_home_popup(frame, boxes, "测试", "反复战斗结果")
        pvp.note_background_result.assert_not_called()

        def home_text(_frame, name, **kwargs):
            return "我的小屋 格鲁TALK" if "左列" in name else "抽抽乐"

        task._shared_vision = lambda: SimpleNamespace(ocr_text=home_text)
        for _ in range(2):
            self.assertTrue(task._frame_confirms_home(_dimmed_frame(250), "测试"))
        pvp.note_background_result.assert_called_once_with(40)
        with patch("src.utils.home_confirmation._result_close_point", return_value=(.62, .28)):
            task._dismiss_known_home_popup(
                frame, [*boxes, SimpleNamespace(name="黄金竞技场", x=655, y=240,
                                                width=130, height=24)],
                "测试", "反复战斗结果",
            )
        self.assertTrue(task._frame_confirms_home(_dimmed_frame(250), "测试"))
        pvp.note_background_result.assert_called_once_with(40)

    def test_calendar_edge_cannot_brighten_home_or_dispatch_a_second_click(self):
        task = home_task(AutoLoginTask)
        labels = ["登录活动 第3天 第4天 第5天 购买"]
        task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *a, **kw: labels[0])
        panel = _popup_frame(with_glyph=False)
        panel[:, :round(WIDTH * .03)] = 30
        panel[265:320, 430:540] = 255
        panel[165:320, 110:415] = 40
        panel[993:1047, 110:205] = 45
        self.assertLess(home_left_column_p95_brightness(panel), HOME_DIMMED_P95_THRESHOLD_DEFAULT)
        clock = FakeClock()
        clock.sleep(10)
        signals = (False, 2, 45, "抽抽乐")
        with patch("src.tasks.BaseBD2Task.monotonic", clock):
            self.assertTrue(task.dismiss_home_announcement(panel, signals, "自动登录"))
            self.assertEqual([(.01, .5)], task.clicks)
            labels[0] = ""
            clock.sleep(2)
            with self.assertRaisesRegex(RuntimeError, "请手动检查"):
                task.dismiss_home_announcement(panel, signals, "自动登录")
            self.assertEqual(1, len(task.clicks))

    def test_calendar_chain_and_unlocated_purchase_timeout(self):
        clock = FakeClock()
        clock.sleep(10)
        panel = _popup_frame(with_glyph=False)
        panel[:, :round(WIDTH * .03)] = 30
        panel[:, round(WIDTH * .16):REAL_PANEL[0]] = 195
        self.assertEqual((.01, .5), modal_backdrop_point(panel, REAL_PANEL))
        task = home_task()
        with patch("src.tasks.BaseBD2Task.monotonic", clock):
            self.assertTrue(task._dismiss_login_calendar(panel, "登录"))
            clock.sleep(2)
            panel = _popup_frame(with_glyph=True)
            self.assertFalse(task._dismiss_login_calendar(panel, "登录", False))
            self.assertTrue(task.dismiss_home_modal_popup(panel, context="公告"))
            self.assertEqual(2, len(task.clicks))
            task._reset_home_modal_attempts()
            panel = _popup_frame(with_glyph=False)
            panel[:, :round(WIDTH * .03)] = 30
            task.ocr = lambda **_: [SimpleNamespace(name="购买", x=0, y=HEIGHT//2,
                                                    width=100, height=30)]
            self.assertTrue(task._dismiss_login_calendar(panel, "登录"))
            clock.sleep(12)
            with self.assertRaisesRegex(RuntimeError, "12 秒"):
                task._dismiss_login_calendar(panel, "登录")
            task._save_flow_diagnostic.assert_called_once_with("home_modal_stuck")
            self.assertEqual(2, len(task.clicks))

    def test_dark_calendar_without_bright_panel_uses_left_backdrop_and_ignores_outer_motion(self):
        dark = _dimmed_frame(30)
        self.assertIsNone(modal_panel_bbox(dark))
        self.assertEqual((.01, .5), modal_backdrop_point(dark))
        signals = (False, 2, 45, "抽抽乐")

        # 非签到卡的暗画面在无亮块 bbox 时不得盲点左侧遮罩
        unknown = home_task(AutoLoginTask)
        unknown._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *a, **kw: "未知暗页面")
        unknown.dismiss_fullscreen_news_page = Mock(return_value=False)
        self.assertTrue(unknown.dismiss_home_announcement(dark, signals, "自动登录"))
        self.assertEqual([], unknown.clicks)

        # 暗底成长支援卡 / 通行证签到卡：无亮块 bbox 也能点左侧遮罩，外圈闪电不击穿 2s 等待
        task = home_task(AutoLoginTask)
        labels = ["签到成功 第25天 第26天 第27天 购买 NT$125.00"]
        task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *a, **kw: labels[0])
        task.ocr = lambda **_: [
            SimpleNamespace(name="购买 NT$125.00", x=450, y=730, width=220, height=40),
        ]
        flash = dark.copy()
        flash[:round(HEIGHT * .20), round(WIDTH * .20):] = 220
        flash[:, round(WIDTH * .80):] = 220
        clock = FakeClock()
        clock.sleep(10)
        with (patch("src.tasks.BaseBD2Task.monotonic", clock),
              patch("src.tasks.BaseBD2Task.time.monotonic_ns", return_value=123)):
            self.assertTrue(task.dismiss_home_announcement(dark, signals, "自动登录"))
            self.assertEqual([(.01, .5)], task.clicks)
            clock.sleep(1.0)
            self.assertTrue(task.dismiss_home_announcement(flash, signals, "自动登录"))
            self.assertEqual(1, len(task.clicks))
            clock.sleep(1.1)
            self.assertTrue(task.dismiss_home_announcement(flash, signals, "自动登录"))
            self.assertEqual([(.01, .5), (.01, .5)], task.clicks)

    def test_growth_calendar_recognizes_claimed_days_when_dates_run_out(self):
        frame = _dimmed_frame(30)
        title = "成长支援 30日 登录活动 "
        stamps = "签到成功 " * 3
        for text, expected in (
            (title + stamps + "第29天 第30天 购买 $4.29", True),
            (title + stamps + "第30天", True),
            (title + stamps, True),
            (title + "签到成功 第29天 第30天", False),
            ("登录活动 " + stamps + "第29天 第30天", False),
            ("成长支援30日 " + stamps, False),
        ):
            with self.subTest(text=text):
                task = home_task(AutoLoginTask)
                task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *a, **kw: text)
                task.dismiss_fullscreen_news_page = Mock(return_value=False)
                task.dismiss_home_announcement(frame, (False, 2, 57., "抽抽乐"), "自动登录")
                self.assertEqual([(.01, .5)] if expected else [], task.clicks)

    def test_dimmed_advertisement_only_clicks_verified_left_backdrop(self):
        labels = "7天内不再显示 前往查看"
        for primary, alternate, gacha, margin, recognized, clicks in (
            (labels, "", "", 30, True, [(.01, .5)]),
            ("7天", labels, "", 30, True, [(.01, .5)]),
            ("", labels, "抽抽乐", 30, True, [(.01, .5)]),
            (labels, "", "", 200, True, []),
            ("7天内不再显示", "前往查看", "", 30, False, []),
        ):
            with self.subTest(primary=primary, alternate=alternate, margin=margin):
                task = home_task()
                frame = _popup_frame()
                frame[:, :round(WIDTH * .03)] = margin
                read_text = Mock(side_effect=lambda _, name, **__: {
                    "返回主页公告": primary,
                    "主页广告右侧": alternate,
                }.get(name, ""))
                task._shared_vision = lambda: SimpleNamespace(ocr_text=read_text)
                result = task.dismiss_home_announcement(frame, (False, 0, 22.0, gacha), "测试")
                self.assertEqual(recognized, result)
                self.assertEqual(clicks, task.clicks)

    def test_right_ad_label_needs_dim_home_and_prefers_a_visible_close(self):
        task = home_task()
        task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *_a, **_kw: "7天内不再显示")
        panel = _popup_frame()
        panel[:, :round(WIDTH * .03)] = 75
        self.assertFalse(task.dismiss_home_announcement(panel, (False, 1, 72., "抽抽乐"), "登录"))
        self.assertTrue(task.dismiss_home_announcement(panel, (False, 2, 72., "抽抽乐"), "登录"))
        self.assertAlmostEqual(task.clicks[0][0], 1480 / WIDTH, delta=.004)

    def test_loading_ad_waits_after_one_dispatch_and_allows_loaded_close(self):
        frame = _dimmed_frame(30)
        frame[275:865, 420:1500] = 64
        task = home_task(AutoLoginTask)
        label = "7天内不再显示"
        task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *a, **kw: label)
        signals = (False, 2, 56., "抽抽乐")
        self.assertIsNone(task._late_home_announcement(frame, signals))
        cv2.circle(frame, (960, 570), 20, (255, 255, 255), 4)
        self.assertIsNone(home_task()._late_home_announcement(frame, signals))
        self.assertIsNone(task._late_home_announcement(_dimmed_frame(30), signals))
        self.assertIsNone(task._late_home_announcement(frame, (False, 1, 56., "抽抽乐")))
        task.ocr = lambda **_: [SimpleNamespace(name="支付", x=1, y=515, width=80, height=50)]
        self.assertIsNone(task._late_home_announcement(frame, signals))
        task.ocr = lambda **_: []
        self.assertIsNotNone(task._late_home_announcement(frame, signals))

        clock = FakeClock()
        clock.sleep(10)
        task._home_modal_clicks = 3
        with patch("src.tasks.BaseBD2Task.monotonic", clock):
            with patch.object(task, "operate_click", return_value=False) as unsent:
                task.dismiss_home_announcement(frame, signals, "自动登录")
                unsent.assert_called_once()
            for _ in range(6):
                task.dismiss_home_announcement(frame, signals, "自动登录")
                clock.sleep(3)
            self.assertEqual([(.01, .5)], task.clicks)
            task.dismiss_home_announcement(_popup_frame(with_glyph=False), signals, "自动登录")
            self.assertEqual([(.01, .5)] * 2, task.clicks)
            clock.sleep(3)
            task.dismiss_home_announcement(frame, signals, "自动登录")
            self.assertEqual(2, len(task.clicks))
            task.dismiss_home_announcement(_popup_frame(), signals, "自动登录")
            self.assertAlmostEqual(task.clicks[2][0], 1480 / WIDTH, delta=.004)

    def test_late_ad_preserves_calendar_budget_and_vetoes_unsafe_edges(self):
        panel = _popup_frame(with_glyph=False)
        panel[:, :round(WIDTH * .03)] = 75
        task = home_task()
        task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *_a, **_kw: "7天内不再显示")
        signals = (False, 2, 72., "抽抽乐")
        task.ocr = Mock(side_effect=RuntimeError("ocr"))
        self.assertIsNone(task._late_home_announcement(panel, signals))
        task.ocr = Mock(side_effect=TaskDisabledException)
        with self.assertRaises(TaskDisabledException):
            task._late_home_announcement(panel, signals)
        task.ocr = lambda **_: [SimpleNamespace(name="购买", x=1, y=515, width=80, height=50)]
        self.assertIsNone(task._late_home_announcement(panel, signals))
        task.ocr = lambda **_: []
        task.capture_frame = Mock(return_value=panel)
        task.config["返回主页动作确认秒数"] = 0
        task._read_home_confirmation_signals = lambda *_: signals
        clock = FakeClock()
        with patch("src.tasks.BaseBD2Task.monotonic", clock):
            for _ in range(5):
                clock.sleep(2)
                self.assertFalse(task._confirm_home_after_return_action())
            self.assertEqual(task.clicks, [(.01, .5)] * 5)
            clock.sleep(2)
            self.assertTrue(task._dismiss_login_calendar(_dimmed_frame(30), "登录"))
            self.assertEqual(len(task.clicks), 6)

    def test_return_deadline_reconciles_one_verified_announcement_close(self):
        panel = _popup_frame(with_glyph=False)
        panel[:, :round(WIDTH * .03)] = 30
        changed = panel.copy()
        changed[350:600, 600:1000] = 160
        moved = np.roll(panel, 60, axis=1)
        moved[:, :round(WIDTH * .03)] = 30
        unsafe = panel.copy()
        unsafe[:, :round(WIDTH * .03)] = 200
        home = _dimmed_frame(250)
        loading = _dimmed_frame(0)
        for name, frames, timeout, delivered, result, attempts in (
            ("late notice", [panel, panel, loading, home], 0, True, True, 1),
            ("unchanged after close", [panel] * 4, 0, True, False, 1),
            ("already dispatched", [panel, panel, home], .25, True, True, 1),
            ("clears on its own", [panel, home], 0, True, True, 0),
            ("changed artwork", [panel, changed], 0, True, False, 0),
            ("moved panel", [panel, moved], 0, True, False, 0),
            ("lost backdrop", [panel, unsafe], 0, True, False, 0),
            ("no panel", [_dimmed_frame()], 0, True, False, 0),
            ("loading", [loading], 0, True, False, 0),
            ("interval rejected", [panel, panel], 0, False, False, 1),
            ("stale input", [panel, panel], 0, InputTargetChanged("stale"), False, 1),
        ):
            with self.subTest(name=name):
                task = home_task()
                task.capture_frame = Mock(side_effect=frames)
                task.config["返回主页动作确认秒数"] = timeout
                task._shared_vision = lambda: SimpleNamespace(
                    ocr_text=lambda *a, **kw: "更新抢先看",
                )
                def signals(frame, _):
                    if frame is home:
                        return True, 3, 250., "抽抽乐"
                    if frame is loading:
                        return False, 0, 0., ""
                    return False, 2, 72., "抽抽乐"
                task._read_home_confirmation_signals = signals
                task.operate_click = Mock(return_value=delivered)
                if isinstance(delivered, Exception):
                    task.operate_click.side_effect = delivered
                clock = FakeClock()
                clock.sleep(10)
                task.sleep = clock.sleep
                with patch("src.tasks.BaseBD2Task.monotonic", clock):
                    self.assertEqual(result, task._confirm_home_after_return_action())
                self.assertEqual(len(frames), task.capture_frame.call_count)
                self.assertEqual(attempts, task.operate_click.call_count)
                if attempts:
                    task.operate_click.assert_called_once_with(
                        .01, .5, name="主页弹窗关闭", after_sleep=.6, require_fresh_target=True,
                    )

    def test_late_advertisement_uses_only_the_verified_backdrop(self):
        panel = _popup_frame(with_glyph=True)
        for text, margin, expected in (
            ("7天内不再显示 前往查看", 30, [(.01, .5)]),
            ("7天内不再显示 前往查看", 200, []),
            ("其他内容", 30, []),
        ):
            with self.subTest(text=text, margin=margin):
                panel[:, :round(WIDTH * .03)] = margin
                task = home_task()
                task.config["返回主页动作确认秒数"] = 0
                task.capture_frame = Mock(return_value=panel)
                task._read_home_confirmation_signals = lambda *_: (False, 2, 72., "抽抽乐")
                task._shared_vision = lambda: SimpleNamespace(ocr_text=lambda *a, **kw: text)
                self.assertFalse(task._confirm_home_after_return_action())
                self.assertEqual(expected, task.clicks)

    def test_small_late_notice_requires_two_left_labels_in_one_read(self):
        panel = _popup_frame(with_glyph=False)
        panel[:, :round(WIDTH * .03)] = 30
        panel = cv2.resize(panel, (1280, 720), interpolation=cv2.INTER_AREA)
        for enlarged, closes in (("格鲁TALK", False), ("我的小屋 格鲁TALK", True)):
            with self.subTest(enlarged=enlarged):
                task = home_task()
                def read(frame, name, **kwargs):
                    if name == "返回主页收尾 左列复读":
                        self.assertIs(frame, panel)
                        self.assertGreater(kwargs["ocr_scale"], 1)
                        return enlarged
                    return "更新抢先看"
                task._shared_vision = lambda: SimpleNamespace(ocr_text=read)
                observed = task._late_home_announcement(panel, (False, 1, 72., "抽抽乐"))
                self.assertEqual(closes, observed is not None)

    def test_unknown_home_panel_limits_clicks_on_verified_backdrop(self):
        for kind in (BaseBD2Task, AutoLoginTask):
            task = home_task(kind)
            panel = _popup_frame(with_glyph=False)
            panel[:, :round(WIDTH * .03)] = 30
            with patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(10, 80, 2)):
                for _ in range(2):
                    self.assertTrue(task.dismiss_home_announcement(
                        panel, (False, 2, 50.0, "抽抽乐"), "测试",
                    ))
                with self.assertRaisesRegex(RuntimeError, "2 次.*手动"):
                    task.dismiss_home_announcement(panel, (False, 2, 50.0, "抽抽乐"), "测试")
            self.assertEqual([(.01, .5)] * 2, task.clicks)
            task._save_flow_diagnostic.assert_called_once_with("home_modal_stuck")

    def test_home_modal_progress_resets_unchanged_clicks(self):
        task = home_task()
        panel = _popup_frame()
        with patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(10, 80, 2)):
            for i in range(6):
                changed = panel.copy()
                changed[400:600, 600:1000] = 30 if i % 2 else 200
                self.assertTrue(task.dismiss_home_modal_popup(changed))
            with self.assertRaisesRegex(RuntimeError, "6 次"):
                task.dismiss_home_modal_popup(panel)
        self.assertEqual(6, len(task.clicks))

    def test_unsent_home_click_does_not_count_as_stuck(self):
        for interrupted in (False, True):
            task = home_task()
            task.operate_click = Mock(side_effect=InputTargetChanged) if interrupted else Mock(
                return_value=False,
            )
            with patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(10, 80, 2)):
                for _ in range(5 if interrupted else 8):
                    self.assertEqual(interrupted, task.dismiss_home_modal_popup(_popup_frame()))
                if interrupted:
                    with self.assertRaises(InputTargetChanged):
                        task.dismiss_home_modal_popup(_popup_frame())
                    self.assertEqual(6, task.operate_click.call_count)
            task._save_flow_diagnostic.assert_not_called()

    def test_panel_less_return_prompt_is_supported_but_not_other_buttons(self):
        for label, expected in (("点击画面即可返回", True), ("返回", False),
                                ("7天内不再显示", False)):
            task = home_task(boxes=[SimpleNamespace(
                name=label, x=800, y=900, width=320, height=40, confidence=.99,
            )])
            with patch("src.tasks.BaseBD2Task.monotonic", return_value=10):
                self.assertEqual(expected, task.dismiss_home_modal_popup(
                    _dimmed_frame(), dimmed_home=True,
                ))
            self.assertEqual(int(expected), len(task.clicks))

    def test_missing_panel_preserves_fullscreen_news_recovery(self):
        task = home_task()
        task.dismiss_fullscreen_news_page = Mock(return_value=True)
        self.assertTrue(task.dismiss_home_announcement(
            _dimmed_frame(), (False, 2, 126., "抽抽乐"), "测试",
        ))
        task.dismiss_fullscreen_news_page.assert_called_once()

    def test_home_modal_text_close_uses_only_explicit_close_labels(self):
        for label, expected in (("关闭", True), ("点击画面即可返回", True),
                                ("7天内不再显示", False), ("前往查看", False),
                                ("购买", False), ("确认", False)):
            with self.subTest(label=label):
                box = SimpleNamespace(name=label, x=850, y=740, width=200,
                                      height=40, confidence=.99)
                task = home_task(boxes=[box])
                with patch("src.tasks.BaseBD2Task.monotonic", return_value=10):
                    self.assertEqual(expected, task.dismiss_home_modal_popup(
                        _popup_frame(with_glyph=False),
                    ))
                self.assertEqual([(950 / WIDTH, 760 / HEIGHT)] if expected else [], task.clicks)

    def test_edge_fallback_rejects_content_and_normal_home(self):
        frame = _popup_frame(with_glyph=False)
        self.assertIsNone(modal_backdrop_point(frame, REAL_PANEL))
        frame[:, :round(WIDTH * .03)] = 30
        task = home_task()
        task.dismiss_home_announcement(frame, (False, 2, 250., "抽抽乐"), "测试")
        self.assertEqual([], task.clicks)
        self.assertEqual((.01, .5), modal_backdrop_point(frame, REAL_PANEL))
        frame[520:550, :20] = 55
        self.assertEqual((.01, .5), modal_backdrop_point(frame, REAL_PANEL))
        frame[500:570, :40] = 200
        self.assertIsNone(modal_backdrop_point(frame, REAL_PANEL))
        task = home_task()
        self.assertFalse(task.dismiss_home_announcement(
            frame, (True, 2, 255., "抽抽乐"), "测试",
        ))
        self.assertEqual([], task.clicks)

    def test_close_glyph_geometry_in_board_and_dark_headers(self):
        point = modal_close_point(
            BOARD_PANEL,
            BIG_WIDTH,
            BIG_HEIGHT,
            frame=_board_frame(),
        )
        self.assertIsNotNone(point)
        self.assertAlmostEqual(BOARD_CLOSE[0] / BIG_WIDTH, point[0], delta=0.004)
        self.assertAlmostEqual(BOARD_CLOSE[1] / BIG_HEIGHT, point[1], delta=0.004)
        # 关键：关闭点必须落在面板顶部标题带里，而不是第一条公告上。
        _, top, _, height = BOARD_PANEL
        close_y = point[1] * BIG_HEIGHT
        self.assertLess(close_y, top + height * 0.10)

        frame = _popup_frame(with_glyph=False)
        left, top, width, _ = REAL_PANEL
        corner_x = left + width - 4
        corner_y = top + 3
        frame[corner_y : corner_y + 12, corner_x - 12 : corner_x] = 90
        self.assertIsNone(modal_close_glyph(frame, REAL_PANEL))

        body = (516, 316, 948, 512)
        frame = _popup_frame(bbox=body, with_glyph=False)
        # A pair of horizontal text strokes and two legs at the old click point.
        frame[326:329, 1398:1416] = 65
        frame[332:335, 1398:1416] = 65
        for step in range(11):
            frame[328 + step, 1405 - step // 2 : 1409 - step // 2] = 65
            frame[334 + step, 1405 + step : 1409 + step] = 65
        self.assertIsNone(modal_close_glyph(frame, body))
        draw_close_glyph(frame, (1480, 288), value=250)
        x, y = modal_close_glyph(frame, body)
        self.assertAlmostEqual(1480 / WIDTH, x, delta=0.002)
        self.assertAlmostEqual(288 / HEIGHT, y, delta=0.002)

    def test_panel_prefers_close_glyph_and_rejects_unsafe_missing_control(self):
        for present in (True, False):
            task = home_task()
            with patch("src.tasks.BaseBD2Task.monotonic", return_value=10):
                self.assertEqual(present, task.dismiss_home_modal_popup(
                    _popup_frame(with_glyph=present),
                ))
            self.assertEqual(int(present), len(task.clicks))
            if present:
                x, y = task.clicks[0]
                self.assertAlmostEqual(1480 / WIDTH, x, delta=.004)
                self.assertAlmostEqual(285 / HEIGHT, y, delta=.004)

    def test_dark_centered_panel_on_dimmed_backdrop_uses_fallback_and_hits_close_glyph(self):
        frame = _dimmed_frame(45)
        left, top, width, height = (424, 316, 1040, 512)
        # Dark-brown popup header surrounds the mid-tone card body; white X sits in the header.
        frame[250:830, 420:1505] = 60
        frame[top : top + height, left : left + width] = 135
        draw_close_glyph(frame, (1480, 288), value=250)
        bbox = modal_panel_bbox(frame)
        self.assertIsNotNone(bbox)
        close = modal_close_glyph(frame, bbox)
        self.assertIsNotNone(close)
        self.assertAlmostEqual(1480 / WIDTH, close[0], delta=0.004)
        self.assertAlmostEqual(288 / HEIGHT, close[1], delta=0.004)
        task = home_task()
        self.assertTrue(task.dismiss_home_modal_popup(frame))
        self.assertEqual(1, len(task.clicks))

        mid_backdrop = _dimmed_frame(95)
        mid_backdrop[top : top + height, left : left + width] = 135
        self.assertIsNone(modal_panel_bbox(mid_backdrop))
        self.assertIsNone(modal_panel_bbox(_dimmed_frame(70)))

    def test_dimmed_prereg_popup_full_frame_ocr_waits_without_a_close_control(self):
        task = home_task()
        frame = _dimmed_frame(52)

        def fake_ocr(_frame, name, **_kwargs):
            if name == "返回主页公告":
                return "7天 * ANNIVERSARY 5TH CHRISTMAS OPERATION: ICTT"
            if name == "返回主页公告全图":
                return "7天内不再显示 棕色尘埃2 事前预约启动！"
            return ""

        task._shared_vision = lambda: SimpleNamespace(ocr_text=fake_ocr)
        with patch("src.tasks.BaseBD2Task.monotonic", return_value=10.0):
            self.assertTrue(
                task.dismiss_home_announcement(frame, (False, 0, 52.0, ""), "自动登录")
            )
        self.assertEqual([], task.clicks)

    def test_announcement_waits_for_a_recognized_control(self):
        for kind, frame in (
            (BaseBD2Task, _popup_frame(with_glyph=False)),
            (AutoLoginTask, _popup_frame(with_glyph=False)),
            (AutoLoginTask, _dimmed_frame()),
        ):
            with self.subTest(task=kind.__name__, brightness=frame.max()):
                task = home_task(kind)
                task._last_clear_click_at = 0.0
                task._home_bright_since = 1.0
                self.assertTrue(
                    task.dismiss_home_announcement(
                        frame,
                        (False, 2, 126.0, "抽抽乐"),
                        kind.__name__,
                    )
                )
                self.assertEqual([], task.clicks)

    def test_dimmed_dialog_accepts_only_cancel_and_limits_retries(self):
        for brightness, labels, results in (
            (30, ("取消", "确认"), [True] * 4 + [False] * 2),
            (240, ("取消", "确认"), [False]),
            (30, ("确认",), [False]),
            (30, ("确定",), [False]),
            (30, ("取消分享",), [False]),
        ):
            with self.subTest(brightness=brightness, labels=labels):
                boxes = [
                    SimpleNamespace(
                        name=name,
                        x=1644 if name.startswith("取消") else 2078,
                        y=1362,
                        width=115,
                        height=71,
                        confidence=0.99,
                    )
                    for name in labels
                ]
                task = home_task(boxes=boxes)
                frame = _dimmed_frame(brightness, size=(2160, 3840))
                with patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(100, 140, 2)):
                    self.assertEqual(results, [task.dismiss_blocking_modal(frame) for _ in results])
                self.assertEqual(sum(results), len(task.clicks))
                for x, y in task.clicks:
                    self.assertAlmostEqual((1644 + 115 / 2) / 3840, x, delta=0.002)
                    self.assertAlmostEqual((1362 + 71 / 2) / 2160, y, delta=0.002)

    def test_fullscreen_news_limits_clicks_across_pages_and_cycles(self):
        news = "新闻／公告 全部 公告事项 更新 活动 开发者笔记 查看详情"
        home = "我的小屋 好友 公会 格鲁TALK 街机游戏 抽抽乐"
        frame = _dimmed_frame(250)
        for pages, expected, flag in (
            ([news] * 5, [True] * 3 + [False] * 2, "_news_page_back_exhausted"),
            ([news, home] * 3 + [news], [True, False] * 3 + [False], "_news_page_loop_detected"),
        ):
            with self.subTest(flag=flag):
                task = home_task()
                task.back = Mock()
                with patch("src.tasks.BaseBD2Task.monotonic", side_effect=range(10, 300, 5)):
                    results = [task.dismiss_fullscreen_news_page(frame, ocr_text=p) for p in pages]
                    self.assertEqual(expected, results)
                    self.assertTrue(getattr(task, flag))
                    self.assertFalse(task.dismiss_fullscreen_news_page(frame, ocr_text=home))
                    self.assertFalse(task._news_page_back_exhausted)
                self.assertEqual(3, len(task.clicks))
                task.back.assert_not_called()
