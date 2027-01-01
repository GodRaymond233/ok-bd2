import importlib
import json
import unittest
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.glutalk_vision import (
    AVAILABLE_TASK_DEFAULT_KEYWORDS,
    available_task_point,
    classify_talk_page,
    close_button_point,
    dialogue_decision,
    encounter_confirmation_point,
    home_talk_entry,
    remaining_encounters,
    reply_button_point,
    unread_badge_point,
    unread_count,
)
from src.tasks.GlutalkTask import GlutalkTask
from src.tasks.MailRewardTask import MAIL_ICON, MailRewardTask
from src.tasks.mission_rewards import (
    DISABLED_BUTTON_FILE,
    DISABLED_BUTTON_ROI,
    PASS_BADGE_TO_CARD_CENTER_Y,
    PASS_CARD_BADGE_ROI,
    PASS_CARD_CLICK_X,
    PASS_MISSION_TAB_POINT,
    PASS_REWARD_TAB_POINT,
    SECTIONS,
    RewardView,
    find_pass_red_badges,
    home_mission_entry,
    home_pass_entry,
    mission_reward_view,
    pass_badged_right_tabs,
    pass_claim_button_view,
    pass_list_cards,
    pass_overflow_slot_indices,
    pass_right_tab_state,
    pass_slot_point,
    season_pass_view,
)
from src.tasks.MissionRewardTask import (
    PASS_MODE_AUTO,
    PASS_MODE_KEY,
    PASS_MODE_SLOTS,
    PASS_SLOT_COUNT_KEY,
    MissionRewardTask,
)
from src.ui.hide_config_rows import mark_hidden_config_keys
from src.utils.task_vision import match_template
from tests.helpers import FakeClock

MODULE = importlib.import_module("src.tasks.MissionRewardTask")
FIXTURES = Path(__file__).parent / "fixtures/mission_rewards"


def fixture(name):
    frame = cv2.imread(str(FIXTURES / f"{name}.png"))
    records = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    boxes = []
    for item in records:
        xs, ys = zip(*item["polygon"])
        boxes.append(
            SimpleNamespace(
                name=item["text"],
                confidence=item["confidence"],
                x=min(xs),
                y=min(ys),
                width=max(xs) - min(xs),
                height=max(ys) - min(ys),
            )
        )
    return frame, boxes


PASS_WIDTH, PASS_HEIGHT = 1280, 720
GUIDE = "指南通行证Ⅱ"
SPECIAL = "孤注一掷特别赛季通行证"
REGULAR = "Blood Royale赛季通行证"
CHARACTER = "沙漠之花席比雅角色通行证"
PASS_LABELS = (
    ("爱通行证", 0.16, 0.048),
    (GUIDE, 0.20, 0.324),
    (SPECIAL, 0.219, 0.422),
    (REGULAR, 0.219, 0.521),
    (CHARACTER, 0.219, 0.620),
    ("LEVEL", 0.503, 0.294),
    ("基础", 0.593, 0.294),
    ("购买 ￥3,390", 0.728, 0.372),
    ("购买等级500", 0.38, 0.706),
    ("全部获得", 0.749, 0.707),
)


def boxes(labels):
    return [
        SimpleNamespace(
            name=text, x=x * PASS_WIDTH - 15, y=y * PASS_HEIGHT - 7, width=30, height=14
        )
        for text, x, y in labels
    ]


def pass_frame(selected_top, brightness=255):
    frame = np.zeros((PASS_HEIGHT, PASS_WIDTH, 3), dtype=np.uint8)
    frame[selected_top : selected_top + 2, 214:350] = (133, 205, 230)
    frame[selected_top : selected_top + 60, 214:216] = (133, 205, 230)
    frame[493:531, 884:1018] = brightness
    return frame


WIDTH, HEIGHT = 1920, 1080
REAL_W, REAL_H = 3840, 2160

# Real OCR text from probe_outputs/glutalk_probe_latest.txt, trimmed to the
# meaningful boxes. Note the global bottom navigation word 剧情 is included:
# an earlier build wrongly treated it as an in-progress story dialogue.
REAL_GLUTALK_TEXT = (
    "我的小屋 好友 公会 经营管理 格鲁TALK 亲密度 GLU TALK "
    "© 今日的剩余相遇0 X D-3 未读消息1 代号O 爱丽洁 "
    "澄心无邪兔女郎 提尔 MAX 1 …嘿嘿，我喜欢你，店长。 "
    "② 代号0爱丽洁 然后一次都不露面呢? 1 怎么能那么无耻地行骗， "
    "发送消息 对不起… 角色 背包 剧情 珍藏集 任务 成就 活动 付费商店 返回战场"
)
REAL_GLUTALK_BOXES = [
    SimpleNamespace(name="GLU TALK", x=976, y=512, width=304, height=68, confidence=0.98),
    SimpleNamespace(name="© 今日的剩余相遇0", x=2424, y=504, width=512, height=80, confidence=0.87),
    SimpleNamespace(name="未读消息1", x=1008, y=652, width=220, height=50, confidence=0.99),
    SimpleNamespace(name="1", x=900, y=854, width=52, height=52, confidence=0.69),
    SimpleNamespace(name="② 代号0爱丽洁", x=1186, y=1146, width=360, height=78, confidence=0.85),
    SimpleNamespace(name="1", x=1916, y=1192, width=68, height=66, confidence=0.91),
    SimpleNamespace(name="发送消息", x=2080, y=1504, width=212, height=56, confidence=0.99),
    SimpleNamespace(name="对不起…", x=2444, y=1600, width=180, height=56, confidence=0.98),
    SimpleNamespace(name="剧情", x=904, y=2018, width=84, height=46, confidence=1.0),
]


def box(name, x, y, w=120, h=32, confidence=0.9):
    return SimpleNamespace(name=name, x=x, y=y, width=w, height=h, confidence=confidence)


def make_probe_task(**overrides):
    task = object.__new__(GlutalkTask)
    task.config = {
        "启用": True,
        "仅探测模式": True,
        "保存探测截图": True,
        "格鲁TALK OCR 阈值": 0.35,
        "可对话关键词": "可对话",
    }
    task.config.update(overrides)
    task.info = {}
    task.info_set = lambda key, value: task.info.__setitem__(key, value)
    task.log_completion = lambda *_args, **_kwargs: None
    task.log_warning = lambda *_args, **_kwargs: None
    task.sleep = lambda *_args, **_kwargs: None
    task.operate_click = Mock(side_effect=AssertionError("探测模式不应点击游戏"))
    task.save_frame = lambda *_args, **_kwargs: Path("probe_outputs/fake.png")
    task.write_probe_text = lambda name, lines: (
        task.info.__setitem__("probe_lines", lines) or Path(name)
    )
    task._last_diagnostic = ""
    return task


def scaled_reward_fixture(name, size):
    frame, boxes = fixture(name)
    w, h = size
    sx, sy = w / frame.shape[1], h / frame.shape[0]
    scaled = [SimpleNamespace(name=b.name, x=b.x * sx, y=b.y * sy,
                              width=b.width * sx, height=b.height * sy) for b in boxes]
    return cv2.resize(frame, size), scaled


class MissionRewardVisionTest(unittest.TestCase):
    def setUp(self):
        self.template = cv2.imread(str(DISABLED_BUTTON_FILE))

    def test_captured_reward_pages_require_section_and_button_evidence(self):
        for name, section, expected, sizes in (
            ("daily", SECTIONS[0], "empty", [(1920, 1080)]),
            ("weekly", SECTIONS[1], "empty",
             [(1920, 1080), (1280, 720), (1366, 768), (2560, 1440), (3840, 2160)]),
            ("weekly_available", SECTIONS[1], "claim", [(1920, 1080)]),
        ):
            for size in sizes:
                with self.subTest(name=name, size=size):
                    frame, boxes = scaled_reward_fixture(name, size)
                    view = mission_reward_view(frame, boxes, self.template)
                    self.assertEqual((expected, section), (view.state, view.section))
                    self.assertEqual(set(SECTIONS), set(dict(view.tabs)))
                    self.assertTrue(.81 < view.point[0] < .94)
        frame, boxes = fixture("daily")
        for missing in ("全部获得", "区间奖励", "每周任务", "每日任务"):
            view = mission_reward_view(
                frame, [b for b in boxes if b.name != missing], self.template
            )
            self.assertEqual("unknown", view.state)
            if missing == "区间奖励":
                self.assertIn("数量异常", view.diagnostics)
        self.assertEqual("unknown", mission_reward_view(frame // 2, boxes, self.template).state)
        view = mission_reward_view(frame, boxes, None)
        self.assertEqual("unknown", view.state)
        self.assertIn("禁用态素材", view.diagnostics)
        tab = next(b for b in boxes if b.name == "每周任务")
        for noisy in ("日每周任务", "2 每周任务", "0每周任务", "每週任務", "@每周任务",
                      "每周任务0", "duplicate"):
            with self.subTest(noisy=noisy):
                tab.name = "每周任务" if noisy == "duplicate" else noisy
                duplicate = SimpleNamespace(**{**vars(tab), "y": tab.y + 3})
                view = mission_reward_view(
                    frame, boxes + ([duplicate] if noisy == "duplicate" else []), self.template
                )
                self.assertEqual(
                    ("empty", SECTIONS[0], ""), (view.state, view.section, view.diagnostics)
                )
                self.assertEqual(set(SECTIONS), set(dict(view.tabs)))
        tab.name = "每周任务完成数11"
        view = mission_reward_view(frame, boxes, self.template)
        self.assertEqual("unknown", view.state)
        self.assertIn("页签未识别", view.diagnostics)
        tab.name = "每周任务"
        expected = next(b for b in boxes if b.name == "全部获得")
        for brighten_label_only in (False, True):
            candidate = frame.copy()
            x, y, right, bottom = DISABLED_BUTTON_ROI
            if brighten_label_only:
                label = candidate[y + 9 : y + 34, x + 65 : x + 150]
                label[cv2.cvtColor(label, cv2.COLOR_BGR2GRAY) < 65] = 230
            else:
                candidate[y:bottom, x:right] = 230
            view = mission_reward_view(candidate, boxes, self.template)
            self.assertEqual("claim", view.state)
            self.assertEqual(
                (
                    (expected.x + expected.width / 2) / 1920,
                    (expected.y + expected.height / 2) / 1080,
                ),
                view.point,
            )


    def test_reward_popup_requires_current_evidence_and_rejects_purchase_controls(self):
        frame, boxes = fixture("reward_popup")
        for missing in (None, "REWARD", "获得1种", "点击画面即可返回。"):
            with self.subTest(missing=missing):
                view = mission_reward_view(
                    frame, [b for b in boxes if b.name != missing], self.template
                )
                self.assertEqual(missing is None, view.state == "popup")
                if missing is None:
                    self.assertTrue(0.85 < view.point[1] < 0.97)
        frame, _ = fixture("daily")
        title = box("获得奖励", 850, 350, 180, 40)
        for danger in ("", "请选择奖励", "消耗钻石", "购买"):
            labels = [title] + ([box(danger, 850, 500, 150, 30)] if danger else [])
            view = mission_reward_view(frame, labels, self.template)
            self.assertEqual("unknown" if danger else "popup", view.state)


class MissionRewardFlowTest(unittest.TestCase):
    def test_settlement_rows_route_missions_before_passes_and_mail(self):
        def screen(rows):
            frame = np.full((720, 1280, 3), 48, np.uint8)
            labels = []

            def label(text, x, y):
                labels.append(box(text, int(x * 1280) - 24, int(y * 720) - 6, 48, 12))

            label("每日结算", .17, .046)
            label("一键进行", .79, .95)
            for name, action, y, enabled in rows:
                label(name, .2, y)
                label(action, .918, y + .035)
                if enabled:
                    frame[round(y*720):round((y+.065)*720), 1140:1202] = 220
            return frame, labels

        home, labels = screen([])
        labels.append(box("每日结算", 110, 159, 62, 15))
        first = screen([("玩法奖励", "结算", .6, True), ("任务奖励", "领取", .72, True)])
        second = screen([("任务奖励", "领取", .30, False), ("玩法奖励", "结算", .70, True)])
        done = screen([("任务奖励", "领取", .30, False), ("玩法奖励", "完成", .70, False)])
        grey = screen([("任务奖励", "领取", .72, False)])
        active = screen([("任务奖励", "领取", .72, True)])
        unreadable = screen([("任务奖励", "?", .72, False)])
        extra = screen([("游戏内容奖励", "结算", .60, True)])
        bottom = screen([("助手工作情况", "结算", .6, True)])
        popup = screen([])
        popup[1].extend([box("REWARD", 590, 182, 100, 25),
                         box("点击画面即可返回。", 515, 654, 250, 28)])
        purchase = (popup[0], [*popup[1], box("获得1种", 590, 235, 100, 25),
                               box("购买", 570, 360, 80, 24)])
        for pages, reaches_home, success, fallback, actions in (
            ([first, second, second, done], True, True, False, ["任务奖励", "玩法奖励"]),
            ([grey], True, True, False, []),
            ([active, grey, popup, grey], True, True, False, ["任务奖励", "关闭扫尾奖励"]),
            ([active, purchase], True, False, False, ["任务奖励"]),
            ([grey, extra, bottom], True, True, False, ["玩法奖励"]),
            ([extra, grey, bottom], True, True, False, ["玩法奖励"]),
            ([bottom], True, True, True, []),
            ([active, bottom], True, False, False, ["任务奖励"]),
            ([unreadable, bottom], True, False, False, []),
            ([grey], False, False, False, []),
        ):
            with self.subTest(actions=actions, fallback=fallback, success=success):
                task, clock = Mock(), FakeClock()
                task.config = {}
                task.ocr.return_value = []
                task._fail.return_value = False
                task.sleep.side_effect = clock.sleep
                task.scroll_client.side_effect = lambda *a, **k: clock.sleep(.5)
                task._read_reward_frame.side_effect = chain(
                    [(home, labels)], pages, repeat(pages[-1]),
                )
                with (patch("src.tasks.settlement_sweep.monotonic", clock),
                      patch("src.tasks.settlement_sweep.return_from_challenge",
                            return_value=reaches_home)):
                    self.assertIs(MissionRewardTask.run(task), success)
                self.assertEqual(["每日结算扫尾", *actions],
                                 [c.kwargs["name"] for c in task.operate_click.call_args_list])
                self.assertEqual([call(list(SECTIONS))] if fallback else [],
                                 task._claim_missions.call_args_list)
                self.assertEqual(int(success), task._claim_season_passes.call_count)
                self.assertEqual(int(success), task._claim_mail.call_count)

    def test_single_mission_setting_claims_only_the_selected_tab(self):
        for index, key in enumerate(("领取每日奖励", "领取每周奖励")):
            with self.subTest(disabled=key):
                task = Mock()
                task.config = {key: False, "领取赛季通行证奖励": False, "领取邮件": False}
                self.assertTrue(MissionRewardTask.run(task))
                task._claim_missions.assert_called_once_with([SECTIONS[1 - index]])
                task._read_reward_frame.assert_not_called()
                task.config.update({"领取赛季通行证奖励": True, "领取邮件": True})
                self.assertTrue(MissionRewardTask.run(task, after_pvp=True))
                self.assertEqual([call([SECTIONS[1 - index]])] * 2,
                                 task._claim_missions.call_args_list)
                task._claim_season_passes.assert_called_once()
                task._claim_mail.assert_not_called()

    def make_task(self, views, **config):
        task = object.__new__(MissionRewardTask)
        task.config = {"领奖等待秒数": 4, "最多领取次数": 2, "领取赛季通行证奖励": False, **config}
        task.info = {}
        task.info_set = task.info.__setitem__
        task.operate_click = Mock()
        task._read_view = Mock(side_effect=[(view, [], None) for view in views])
        self.clock = FakeClock()
        task.sleep = self.clock.sleep
        return task

    def claim(self, task):
        with patch.object(MODULE, "monotonic", self.clock):
            return task._claim_section(SECTIONS[0])

    def test_leaves_the_confirmed_mission_page_via_its_own_back_arrow(self):
        frame, labels = fixture("weekly")
        template = cv2.imread(str(DISABLED_BUTTON_FILE))
        weekly = mission_reward_view(frame, labels, template)
        self.assertEqual(("empty", SECTIONS[1]), (weekly.state, weekly.section))
        task = self.make_task([], 领取赛季通行证奖励=True, 领取邮件=False)
        task.log_info = Mock()
        task.log_warning = Mock()
        task.log_completion = Mock()
        task._claim_missions = Mock(return_value=True)
        task._claim_season_passes = Mock(return_value=True)
        task._return_from_pass = Mock(return_value=True)
        task.auto_return_main_home = Mock(side_effect=AssertionError("不能点击任务页右上角"))
        task._read_view.side_effect = [(RewardView("popup"), [], None), (weekly, labels, frame),
                                       (RewardView(), [], None)]
        task._frame_confirms_home = Mock(return_value=True)

        with (patch.object(MODULE, "monotonic", self.clock),
              patch.object(MODULE, "sweep_reward_rows", return_value=None)):
            self.assertTrue(task.run())

        task.operate_click.assert_called_once()
        x, y = task.operate_click.call_args.args
        self.assertLess(x, .12)
        self.assertLess(y, .10)
        task._frame_confirms_home.assert_called_once()
        task._claim_season_passes.assert_called_once()


    def test_mail_only_claims_both_tabs_and_requires_home_before_completion(self):
        fixtures = FIXTURES.parent / "scene_home_button"
        templates = DISABLED_BUTTON_FILE.parent.parent
        home = cv2.imread(str(fixtures / "home_720p.png"))
        house = cv2.imread(str(fixtures / "my_home_720p.png"))
        found = match_template(home, MAIL_ICON, {}, templates)
        self.assertGreaterEqual(found.score, MAIL_ICON.threshold)
        self.assertEqual(found.center, (1071, 39))
        self.assertLess(match_template(house, MAIL_ICON, {}, templates).score, MAIL_ICON.threshold)
        for start, products, ignore_switch, reaches_home, interrupt, expected_claims in (
            (0, True, False, True, False, [0, 1]),
            (0, True, False, True, True, [0, 1]),
            (1, True, False, False, False, [0, 1]),
            (1, False, False, True, False, [0]),
            (1, False, True, True, False, []),
        ):
            with self.subTest(start=start, products=products, interrupt=interrupt):
                task = self.make_task([], 领取每日奖励=False, 领取每周奖励=False)
                if not products:
                    task = object.__new__(MailRewardTask)
                    task.config = {"领取商品邮箱": False}
                    task.info_set = Mock()
                    task.sleep = self.clock.sleep
                task.name = "邮件测试"
                task.auto_return_main_home = Mock(return_value=reaches_home)
                task.log_completion = Mock()
                selected = start
                claimed = []
                interrupted = False

                def capture():
                    frame = np.full((100, 200, 3), 100, np.uint8)
                    top = (13, 23)[selected]
                    frame[top : top + 6, 16:24] = 235
                    if selected not in claimed:
                        frame[91:96, 150:170] = 230
                    return frame

                def click(center_x, center_y, **_):
                    nonlocal selected, interrupted
                    if (center_x, center_y) == (0.8, 0.87):
                        if interrupt and selected == 1 and not interrupted:
                            interrupted = True
                            raise InputTargetChanged("等待期间游戏画面已变化，本次操作尚未发送")
                        claimed.append(selected)
                    elif not ignore_switch:
                        selected = [(0.10, 0.16), (0.10, 0.26)].index((center_x, center_y))

                def ocr(**_):
                    title = ("o普通邮箱", "商品邮箱")[selected] if products else "邮箱"
                    rows = (
                        (title, 12, 3, 8, 6),
                        ("普通邮箱", 16, 13, 8, 6),
                        ("商品邮箱", 16, 23, 8, 6),
                        ("全部领取", 150, 83, 20, 8),
                    )
                    return [
                        SimpleNamespace(name=name, x=left, y=top, width=width, height=height)
                        for name, left, top, width, height in rows
                    ]

                task.ocr = ocr
                task.capture_frame = capture
                task.operate_click = click
                with patch("src.tasks.MailRewardTask.monotonic", self.clock):
                    self.assertIs(task.run(), reaches_home and not ignore_switch)
                self.assertEqual(expected_claims, claimed)
                self.assertEqual(interrupt, interrupted)
                self.assertEqual(int(not ignore_switch), task.auto_return_main_home.call_count)
                self.assertEqual(
                    int(reaches_home and not ignore_switch), task.log_completion.call_count
                )

    def test_mail_icon_falls_back_to_its_fixed_home_point(self):
        # 主页立绘的亮部压住邮箱图标边角时模板匹配会低于阈值，此时按顶栏固定位置打开。
        from src.tasks.MailRewardTask import MAIL_ICON_POINT, _mail_icon_fallback_point

        height, width = 1080, 1920
        frame = np.full((height, width, 3), 235, np.uint8)
        left, top = round(MAIL_ICON_POINT[0] * width - 18), round(MAIL_ICON_POINT[1] * height - 13)
        frame[top : top + 26, left : left + 36] = 255
        self.assertEqual(MAIL_ICON_POINT, _mail_icon_fallback_point(frame))
        # 固定位置上没有亮色图标时不兜底，避免在别的页面乱点。
        self.assertIsNone(_mail_icon_fallback_point(np.full((height, width, 3), 90, np.uint8)))

        def task(frame, opens):
            task = object.__new__(MailRewardTask)
            task.name = "邮件测试"
            task.config = {}
            task.info_set = Mock()
            task.sleep = Mock()
            task._match = Mock(return_value=SimpleNamespace(score=-1.0, center=(0, 0)))
            task._passes = Mock(return_value=False)
            task._frame_confirms_home = Mock(return_value=True)
            task._wait_mailbox = Mock(return_value=opens)
            task.operate_click = Mock()
            task.capture_frame = Mock(return_value=frame)
            task.ocr = Mock(return_value=[])
            return task

        claimed = task(frame, (frame, []))
        self.assertIsNotNone(claimed._open_mailbox())
        claimed.operate_click.assert_called_once()
        self.assertEqual(MAIL_ICON_POINT, claimed.operate_click.call_args.args)
        # 点了固定位置却没打开邮箱：照旧报失败，不重复点击。
        unopened = task(frame, None)
        self.assertIsNone(unopened._open_mailbox())
        self.assertEqual(1, unopened.operate_click.call_count)
        # 不在主页时不做兜底。
        elsewhere = task(frame, (frame, []))
        elsewhere._frame_confirms_home = Mock(return_value=False)
        elsewhere.prepare_home = Mock(return_value=False)
        self.assertIsNone(elsewhere._open_mailbox())
        elsewhere.operate_click.assert_not_called()

    def test_mail_tab_retry_relocates_only_on_a_confirmed_mailbox(self):
        frame = np.full((100, 200, 3), 100, np.uint8)

        def mailbox(title, shifted_x):
            rows = (
                (title, 12, 3),
                ("普通邮箱", 16, 13),
                ("商品邮箱", shifted_x, 23),
            )
            labels = [(name, (x + 4) / 200, (y + 3) / 100, box(name, x, y, 8, 6))
                      for name, x, y in rows]
            return frame, labels

        for title, clicked in (("普通邮箱", True), ("任务", False)):
            with self.subTest(title=title):
                task = self.make_task([])
                task._read_mailbox = Mock(side_effect=[
                    mailbox("普通邮箱", 16), mailbox(title, 30),
                ])
                task.operate_click.side_effect = [
                    InputTargetChanged("第一次未发送"), None,
                ]
                result = task._click_mail_tab(1, frame.shape)
                expected = [(0.10, 0.26)] + ([(0.17, 0.26)] if clicked else [])
                self.assertEqual(expected, [c.args for c in task.operate_click.call_args_list])
                self.assertEqual(clicked, result is not None)

    def test_claim_section_requires_consecutive_empty_frames_and_limits_clicks(self):
        section = SECTIONS[0]
        claim = RewardView("claim", section, (0.88, 0.93))
        popup = RewardView("popup", point=(0.5, 0.9))
        empty = RewardView("empty", section)
        for views, ok, actions in (
            ([claim, popup, popup, popup, empty, empty], True, [claim.point, popup.point]),
            ([claim] * 20, False, [claim.point] * 2),
            ([empty, RewardView()] * 10, False, []),
            ([RewardView("claim", SECTIONS[1], claim.point)] * 20, False, []),
        ):
            with self.subTest(views=views):
                task = self.make_task(views, 领奖等待秒数=8)
                self.assertEqual(ok, self.claim(task))
                self.assertEqual(actions, [c.args for c in task.operate_click.call_args_list])

        # Repeated unreadable frames report a new diagnostic only when the evidence changes.
        frame, boxes = fixture("daily")
        task = self.make_task([])
        task.info_set = Mock()
        task.capture_frame = Mock(return_value=frame)
        task.ocr = Mock(return_value=boxes)
        task._disabled_button = None
        task._last_view_diagnostic = ""
        del task._read_view
        for _ in range(3):
            self.assertEqual("unknown", task._read_view()[0].state)
        task.ocr.return_value = []
        self.assertEqual("unknown", task._read_view()[0].state)
        reasons = [c.args[1] for c in task.info_set.call_args_list if c.args[0] == "页面判定诊断"]
        self.assertEqual(2, len(reasons))
        self.assertEqual("按钮区域为空或缺少禁用态素材", reasons[0])
        self.assertIn("页签未识别", reasons[1])



def stamp_pass_badge(frame, x_rel: float, y_rel: float, asset_name: str = "pass_reward_badge.png"):
    """Stamp a real 1080p red '!' badge template onto ``frame`` at relative center."""
    asset = (
        Path(__file__).resolve().parents[1]
        / "recognition-assets/template-assets"
        / asset_name
    )
    badge = cv2.imread(str(asset))
    height, width = frame.shape[:2]
    scale = width / 1920.0
    bw = max(4, round(badge.shape[1] * scale))
    bh = max(4, round(badge.shape[0] * scale))
    resized = cv2.resize(badge, (bw, bh), interpolation=cv2.INTER_AREA)
    cx, cy = round(x_rel * width), round(y_rel * height)
    x0, y0 = max(0, cx - bw // 2), max(0, cy - bh // 2)
    x1, y1 = min(width, x0 + bw), min(height, y0 + bh)
    frame[y0:y1, x0:x1] = resized[: y1 - y0, : x1 - x0]
    return frame


def paint_right_tab(frame, tab_point: tuple[float, float], state: str):
    """Paint the right-edge pass tab region as ``selected`` (crimson) or ``unselected`` (grey)."""
    height, width = frame.shape[:2]
    tx, ty = tab_point
    x0, x1 = round((tx - 0.016) * width), round((tx + 0.018) * width)
    y0, y1 = round((ty - 0.080) * height), round((ty + 0.080) * height)
    if state == "selected":
        frame[y0:y1, x0:x1] = (55, 48, 170)
    elif state == "unselected":
        frame[y0:y1, x0:x1] = (145, 145, 148)
    return frame


class SeasonPassViewTest(unittest.TestCase):
    def test_home_pass_only_rescans_missing_entry_and_rechecks_page_after_interruption(self):
        frame = pass_frame(254)
        entry = boxes([("通行证", .864, .28)])
        partial = boxes([("通行", .85, .28), ("证", .88, .28)])
        title = boxes([("通行证", .16, .05)])
        for full, local, ok, scans, clicks in (
            (partial, entry, True, 1, 1), (entry, [], True, 0, 1),
            (entry * 2, entry, False, 0, 0), ([], partial, False, 1, 0),
            ([], entry * 2, False, 1, 0), (title + entry, [], True, 0, 0),
        ):
            task = object.__new__(MissionRewardTask)
            task.sleep = task.info_set = Mock()
            task._read_pass_view = Mock(side_effect=[
                (RewardView(), full, frame), (RewardView("list"), [], frame),
            ])
            task._frame_confirms_home = Mock(return_value=True)
            task._shared_vision = Mock()
            scan = task._shared_vision.return_value.ocr_boxes
            scan.return_value = local
            task.operate_click = Mock(side_effect=InputTargetChanged())
            self.assertIs(ok, task._open_pass_page())
            self.assertEqual((scans, clicks), (scan.call_count, task.operate_click.call_count))
            if clicks:
                np.testing.assert_allclose(task.operate_click.call_args.args, (.864, .28))

    def test_home_entry_labels_handle_punctuation_and_bounded_merged_boxes(self):
        self.assertIsNotNone(
            home_mission_entry(boxes([("任务？", 0.35, 0.94)]), PASS_WIDTH, PASS_HEIGHT)
        )
        for bad in ("任务2", "任务￥10", "任务奖励"):
            self.assertIsNone(
                home_mission_entry(boxes([(bad, 0.35, 0.94)]), PASS_WIDTH, PASS_HEIGHT)
            )

        # Real 1080p merged pass boxes from medium.jsonl:
        # 1) When rescan isolates 通行证, exact rescan result wins.
        merged_right = [box("通行证快速狩猎", 1624, 290, 176, 28)]
        isolated = [box("通行证", 1626, 290, 68, 28)]
        rescan = Mock(return_value=isolated)
        pt = home_pass_entry(merged_right, 1920, 1080, rescan=rescan)
        rescan.assert_called_once()
        self.assertAlmostEqual(1660 / 1920, pt[0], delta=0.002)

        # 2) Without rescan (or if rescan stays merged), click shifts from neighbor to 通行证.
        pt_right = home_pass_entry(merged_right, 1920, 1080)
        self.assertIsNotNone(pt_right)
        self.assertAlmostEqual(1660 / 1920, pt_right[0], delta=0.003)
        merged_left = [box("战术教材通行证", 1518, 290, 176, 28)]
        pt_left = home_pass_entry(merged_left, 1920, 1080)
        self.assertIsNotNone(pt_left)
        self.assertAlmostEqual(1657 / 1920, pt_left[0], delta=0.003)

        # 3) Negative & ambiguity guards: prices, counts, unrelated titles, duplicates rejected.
        for bad in ("购买通行证", "通行证2", "通行证￥30", "通行证+1", "孤注一掷特别赛季通行证"):
            self.assertIsNone(home_pass_entry([box(bad, 1624, 290, 120, 28)], 1920, 1080))
        self.assertIsNone(home_pass_entry(merged_right * 2, 1920, 1080))
        self.assertIsNone(home_pass_entry(isolated * 2, 1920, 1080))
        # Trailing question mark matches directly without rescan.
        no_rescan = Mock(side_effect=AssertionError("should not rescan"))
        self.assertIsNotNone(
            home_pass_entry([box("通行证？", 1626, 290, 68, 28)], 1920, 1080, rescan=no_rescan)
        )

    def test_each_card_requires_its_own_selected_border(self):
        selections = ((254, SPECIAL), (325, "bloodroyale赛季通行证"), (396, CHARACTER))
        for selected_top, name in selections:
            with self.subTest(name=name):
                view = season_pass_view(pass_frame(selected_top), boxes(PASS_LABELS))
                self.assertEqual(("claim", name), (view.state, view.section))
                self.assertEqual((0.749, 0.707), view.point)
        labels = PASS_LABELS + (("购买等级", 0.50, 0.45), ("确认", 0.58, 0.72))
        view = season_pass_view(pass_frame(254), boxes(labels))
        self.assertEqual("unknown", view.state)
        self.assertIsNone(view.point)

    def test_five_pass_types_and_task_tab_are_recognized_without_level_headers(self):
        five_labels = (
            ("通行证", 0.16, 0.048),
            ("3.5周年特别赛季通行证", 0.219, 0.326),
            ("3.5周年精选20+100次抽奖通行证", 0.219, 0.425),
            ("3.5周年纪念赛季通行证", 0.219, 0.523),
            ("Honest Clause赛季通行证", 0.219, 0.622),
            ("草药猎人拉德尔角色通行证", 0.219, 0.721),
            ("DAY 7", 0.70, 0.32),
            ("结算格鲁菲餐厅营业额", 0.60, 0.42),
            ("全部获得", 0.71, 0.708),
        )
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[round(0.688 * 1080):round(0.732 * 1080), round(0.64 * 1920):round(0.78 * 1920)] = 250
        ocr_boxes = [
            SimpleNamespace(
                name=text, x=x * 1920 - 40, y=y * 1080 - 12, width=80, height=24
            )
            for text, x, y in five_labels
        ]
        cards = pass_list_cards(ocr_boxes, 1920, 1080)
        self.assertEqual(5, len(cards))
        self.assertIn("35周年精选20100次抽奖通行证", [name for name, _, _ in cards])
        self.assertIn("草药猎人拉德尔角色通行证", [name for name, _, _ in cards])
        view = season_pass_view(frame, ocr_boxes)
        self.assertEqual("claim", view.state)
        self.assertEqual(5, len(view.tabs))
        btn_view = pass_claim_button_view(frame, ocr_boxes)
        self.assertEqual("claim", btn_view.state)

        # Purchase / confirmation dialogs still block immediately.
        blocked = pass_claim_button_view(
            frame,
            ocr_boxes + [SimpleNamespace(name="确认", x=900, y=700, width=80, height=30)],
        )
        self.assertEqual("unknown", blocked.state)
        self.assertIsNone(blocked.point)

    def test_red_badge_detector_matches_real_templates_and_rejects_red_art_and_selected_tab(self):
        for width, height in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=(width, height)):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                stamp_pass_badge(frame, 0.270, 0.365, "pass_reward_badge.png")
                stamp_pass_badge(frame, 0.270, 0.660, "pass_reward_badge.png")
                # Solid red curtain strip (no '!') and elongated bar inside badge ROI: must reject.
                frame[
                    round(0.24 * height):round(0.29 * height),
                    round(0.262 * width):round(0.270 * width),
                ] = (20, 20, 210)
                frame[
                    round(0.46 * height):round(0.48 * height),
                    round(0.262 * width):round(0.275 * width),
                ] = (20, 20, 210)
                found = find_pass_red_badges(frame, PASS_CARD_BADGE_ROI)
                self.assertEqual(2, len(found))
                self.assertAlmostEqual(0.365, found[0], delta=0.012)
                self.assertAlmostEqual(0.660, found[1], delta=0.012)

                # Right-edge tabs: selected crimson tab background must not false-trigger;
                # unselected grey tab with red badge must be detected.
                paint_right_tab(frame, PASS_REWARD_TAB_POINT, "selected")
                paint_right_tab(frame, PASS_MISSION_TAB_POINT, "unselected")
                stamp_pass_badge(frame, 0.844, 0.610, "pass_task_badge.png")
                self.assertEqual("selected", pass_right_tab_state(frame, PASS_REWARD_TAB_POINT))
                self.assertEqual("unselected", pass_right_tab_state(frame, PASS_MISSION_TAB_POINT))
                right_badges = pass_badged_right_tabs(frame)
                self.assertEqual((("任务页", PASS_MISSION_TAB_POINT),), right_badges)

    def test_badge_mode_claims_draw_pass_and_character_pass_dual_tabs(self):
        task = object.__new__(MissionRewardTask)
        task.config = {
            "领取每日奖励": False,
            "领取每周奖励": False,
            "领取邮件": False,
            "领奖等待秒数": 10.0,
            PASS_MODE_KEY: PASS_MODE_AUTO,
        }
        clock = [0.0]
        five_cards = (
            ("3.5周年特别赛季通行证", 0.219, 0.326),
            ("3.5周年精选20+100次抽奖通行证", 0.219, 0.425),
            ("3.5周年纪念赛季通行证", 0.219, 0.523),
            ("Honest Clause赛季通行证", 0.219, 0.622),
            ("草药猎人拉德尔角色通行证", 0.219, 0.721),
        )
        state = {
            "selected": 0,
            "tab": "奖励页",
            "popup": False,
            "card_badges": {1: 0.365, 4: 0.660},  # draw pass & Lathel character pass
            "lit": {(1, "奖励页"), (4, "任务页")},
            "right_badge": {4: "任务页"},
            "returned": False,
        }

        def render_frame():
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ocr = [SimpleNamespace(name="通行证", x=290, y=40, width=80, height=30)]
            if state["returned"]:
                return frame, []
            if state["popup"]:
                ocr.extend([
                    SimpleNamespace(name="REWARD", x=900, y=280, width=120, height=40),
                    SimpleNamespace(name="获得3种", x=900, y=380, width=120, height=30),
                    SimpleNamespace(name="点击画面即可返回", x=860, y=970, width=200, height=30),
                ])
                return frame, ocr
            for text, rx, ry in five_cards:
                ocr.append(SimpleNamespace(
                    name=text, x=rx * 1920 - 50, y=ry * 1080 - 12, width=100, height=24
                ))
            for badge_y in state["card_badges"].values():
                stamp_pass_badge(frame, 0.270, badge_y)
            paint_right_tab(
                frame, PASS_REWARD_TAB_POINT,
                "selected" if state["tab"] == "奖励页" else "unselected",
            )
            paint_right_tab(
                frame, PASS_MISSION_TAB_POINT,
                "selected" if state["tab"] == "任务页" else "unselected",
            )
            rb = state["right_badge"].get(state["selected"])
            if rb == "任务页" and state["tab"] != "任务页":
                stamp_pass_badge(frame, 0.844, 0.610, "pass_task_badge.png")
            elif rb == "奖励页" and state["tab"] != "奖励页":
                stamp_pass_badge(frame, 0.844, 0.375, "pass_reward_badge.png")
            key = (state["selected"], state["tab"])
            bright = 250 if key in state["lit"] else 125
            frame[742:792, 1320:1520] = bright
            ocr.append(SimpleNamespace(name="全部获得", x=1380, y=755, width=80, height=24))
            return frame, ocr

        events = []

        def click(x, y, *, after_sleep=0, name="", **_kwargs):
            events.append((round(x, 3), round(y, 3), name))
            task.sleep(after_sleep)
            if state["popup"]:
                state["popup"] = False
                return
            if abs(x - PASS_CARD_CLICK_X) < 0.03:
                idx = min(range(5), key=lambda i: abs(pass_slot_point(i)[1] - y))
                state["selected"] = idx
                state["tab"] = "奖励页"
            elif (
                abs(x - PASS_MISSION_TAB_POINT[0]) < 0.03
                and abs(y - PASS_MISSION_TAB_POINT[1]) < 0.05
            ):
                state["tab"] = "任务页"
            elif (
                abs(x - PASS_REWARD_TAB_POINT[0]) < 0.03
                and abs(y - PASS_REWARD_TAB_POINT[1]) < 0.05
            ):
                state["tab"] = "奖励页"
            elif x > 0.58 and y > 0.64:
                key = (state["selected"], state["tab"])
                if key in state["lit"]:
                    state["lit"].remove(key)
                    state["popup"] = True
                    if key == (1, "奖励页"):
                        state["card_badges"].pop(1, None)
                    elif key == (4, "任务页"):
                        # Claiming character missions unlocks level rewards on reward tab!
                        state["lit"].add((4, "奖励页"))
                        state["right_badge"][4] = "奖励页"
                    elif key == (4, "奖励页"):
                        state["right_badge"].pop(4, None)
                        state["card_badges"].pop(4, None)

        task._read_reward_frame = render_frame
        task.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        task.operate_click = click
        task.scroll_client = Mock()
        task.info = {}
        task.info_set = lambda k, v: task.info.__setitem__(k, v)
        task.log_completion = lambda *_args: None
        task.auto_return_main_home = Mock()
        task._click_top_left_back = (
            lambda _f, _a: state.__setitem__("returned", True) or events.append(("back",)) or True
        )
        task._frame_confirms_home = Mock(return_value=True)

        with patch("src.tasks.MissionRewardTask.monotonic", side_effect=lambda: clock[0]):
            self.assertTrue(task.run())

        self.assertEqual({}, state["card_badges"])
        self.assertEqual(set(), state["lit"])
        # Scroll checked once and stopped early because list did not change.
        self.assertEqual(1, task.scroll_client.call_count)
        self.assertIn("35周年精选20100次抽奖通行证", task.info["通行证领奖"])
        self.assertIn("草药猎人拉德尔角色通行证", task.info["通行证领奖"])
        self.assertEqual(("back",), events[-1])
        task.auto_return_main_home.assert_not_called()

    def test_badge_mode_scrolls_rechecks_linked_pass_and_skips_persistent_badge(self):
        task = object.__new__(MissionRewardTask)
        task.config = {"领奖等待秒数": 10.0, PASS_MODE_KEY: PASS_MODE_AUTO}
        clock = [0.0]
        state = {
            "scrolled": False,
            "selected": 0,
            "popup": False,
            "pass1_unlocked": False,
            "pass1_claimed": False,
            "pass6_claimed": False,
            # Badge stays forever; must skip after 2 visits without failing.
            "persistent_guide": True,
        }

        def render_frame():
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ocr = [SimpleNamespace(name="通行证", x=290, y=40, width=80, height=30)]
            if state["popup"]:
                ocr.extend([
                    SimpleNamespace(name="REWARD", x=900, y=280, width=120, height=40),
                    SimpleNamespace(name="获得1种", x=900, y=380, width=120, height=30),
                    SimpleNamespace(name="点击画面即可返回", x=860, y=970, width=200, height=30),
                ])
                return frame, ocr
            if not state["scrolled"]:
                frame[300:700, 350:480] = 40
                ocr.append(SimpleNamespace(name="指南通行证Ⅱ", x=370, y=340, width=100, height=24))
                ocr.append(
                    SimpleNamespace(name="联动赛季通行证", x=370, y=446, width=100, height=24)
                )
                if state["persistent_guide"]:
                    stamp_pass_badge(frame, 0.270, 0.265)
                if not state["pass1_claimed"]:
                    stamp_pass_badge(frame, 0.270, 0.365)
            else:
                frame[300:700, 350:480] = 95
                # Card 6 has no OCR caption on purpose -> badge fallback key still works!
                if not state["pass6_claimed"]:
                    stamp_pass_badge(frame, 0.270, 0.660)
            bright = 125
            if state["selected"] == 1 and state["pass1_unlocked"] and not state["pass1_claimed"]:
                bright = 250
            elif state["selected"] == 6 and not state["pass6_claimed"]:
                bright = 250
            frame[742:792, 1320:1520] = bright
            ocr.append(SimpleNamespace(name="全部获得", x=1380, y=755, width=80, height=24))
            return frame, ocr

        def click(x, y, *, after_sleep=0, **_kwargs):
            task.sleep(after_sleep)
            if state["popup"]:
                state["popup"] = False
                return
            if abs(x - PASS_CARD_CLICK_X) < 0.03:
                if state["scrolled"]:
                    state["selected"] = 6
                elif y < 0.34:
                    state["selected"] = 0
                else:
                    state["selected"] = 1
            elif x > 0.58 and y > 0.64:
                if state["selected"] == 6 and not state["pass6_claimed"]:
                    state["pass6_claimed"] = True
                    state["pass1_unlocked"] = True
                    state["popup"] = True
                elif (
                    state["selected"] == 1
                    and state["pass1_unlocked"]
                    and not state["pass1_claimed"]
                ):
                    state["pass1_claimed"] = True
                    state["popup"] = True

        def scroll(_point, direction, **_kwargs):
            state["scrolled"] = direction < 0
            task.sleep(0.8)

        task._read_reward_frame = render_frame
        task.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        task.operate_click = click
        task.scroll_client = scroll
        task.info = {}
        task.info_set = lambda k, v: task.info.__setitem__(k, v)
        task._open_pass_page = Mock(return_value=True)
        task._wait_pass_page = Mock(return_value=RewardView("list"))

        with patch("src.tasks.MissionRewardTask.monotonic", side_effect=lambda: clock[0]):
            self.assertTrue(task._claim_season_passes())

        self.assertTrue(state["pass6_claimed"])
        self.assertTrue(state["pass1_claimed"])
        self.assertIn("有红点但未领完：指南通行证ⅱ", task.info["通行证领奖"])

    def test_slot_count_mode_computes_five_slots_overflow_six_and_avoids_backdrop(self):
        self.assertEqual(
            [0.296, 0.3946, 0.4932, 0.5918, 0.6904],
            [pass_slot_point(i)[1] for i in range(5)],
        )
        self.assertEqual((4,), pass_overflow_slot_indices(6))
        self.assertEqual((3, 4), pass_overflow_slot_indices(7))
        self.assertEqual((2, 3, 4), pass_overflow_slot_indices(8))

        task = object.__new__(MissionRewardTask)
        task.config = {
            "领奖等待秒数": 10.0,
            PASS_MODE_KEY: PASS_MODE_SLOTS,
            PASS_SLOT_COUNT_KEY: 6,
        }
        clock = [0.0]
        state = {
            "scrolled": False,
            "slot": -1,
            "tab": "奖励页",
            "popup": False,
            "claimed_slots": set(),
        }
        card_clicks = []
        tab_clicks = []
        scrolls = []

        def render_frame():
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            ocr = [SimpleNamespace(name="通行证", x=290, y=40, width=80, height=30)]
            if state["popup"]:
                ocr.extend([
                    SimpleNamespace(name="REWARD", x=900, y=280, width=120, height=40),
                    SimpleNamespace(name="获得2种", x=900, y=380, width=120, height=30),
                    SimpleNamespace(name="点击画面即可返回", x=860, y=970, width=200, height=30),
                ])
                return frame, ocr
            # Slot 4 (5th pass) has two right tabs; others have dark backdrop on lower tab.
            if state["slot"] == 4:
                paint_right_tab(
                    frame, PASS_REWARD_TAB_POINT,
                    "selected" if state["tab"] == "奖励页" else "unselected",
                )
                paint_right_tab(
                    frame, PASS_MISSION_TAB_POINT,
                    "selected" if state["tab"] == "任务页" else "unselected",
                )
            else:
                paint_right_tab(frame, PASS_REWARD_TAB_POINT, "selected")
            bright = 125
            slot4_ready = (
                state["slot"] == 4
                and state["tab"] == "任务页"
                and 4 not in state["claimed_slots"]
            )
            if slot4_ready or (state["slot"] == 5 and 5 not in state["claimed_slots"]):
                bright = 250
            frame[742:792, 1320:1520] = bright
            ocr.append(SimpleNamespace(name="全部获得", x=1380, y=755, width=80, height=24))
            return frame, ocr

        def click(x, y, *, after_sleep=0, name="", **_kwargs):
            task.sleep(after_sleep)
            if state["popup"]:
                state["popup"] = False
                return
            if abs(x - PASS_CARD_CLICK_X) < 0.03:
                card_clicks.append((round(x, 3), round(y, 4), name))
                idx = min(range(5), key=lambda i: abs(pass_slot_point(i)[1] - y))
                state["slot"] = 5 if state["scrolled"] and idx == 4 else idx
                state["tab"] = "奖励页"
            elif abs(x - PASS_MISSION_TAB_POINT[0]) < 0.03:
                tab_clicks.append((state["slot"], name))
                state["tab"] = "任务页" if y > 0.5 else "奖励页"
            elif x > 0.58 and y > 0.64:
                state["claimed_slots"].add(state["slot"])
                state["popup"] = True

        def scroll(_point, direction, count=1, **_kwargs):
            scrolls.append((direction, count))
            state["scrolled"] = direction < 0
            task.sleep(0.8)

        task._read_reward_frame = render_frame
        task.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        task.operate_click = click
        task.scroll_client = scroll
        task.info = {}
        task.info_set = lambda k, v: task.info.__setitem__(k, v)
        task._open_pass_page = Mock(return_value=True)
        task._wait_pass_page = Mock(return_value=RewardView("list"))

        with patch("src.tasks.MissionRewardTask.monotonic", side_effect=lambda: clock[0]):
            self.assertTrue(task._claim_season_passes())

        self.assertEqual(
            [0.296, 0.3946, 0.4932, 0.5918, 0.6904, 0.6904],
            [item[1] for item in card_clicks],
        )
        self.assertEqual([(-1, 6)], scrolls)
        self.assertEqual({4, 5}, state["claimed_slots"])
        # Lower tab was ONLY clicked on slot 4 where the tab was present (never on backdrop slots).
        self.assertTrue(all(slot == 4 for slot, _ in tab_clicks))
        self.assertEqual(
            ["第5张通行证-任务页", "第5张通行证-奖励页"],
            [name for _, name in tab_clicks],
        )

    def test_pass_clicks_relocate_only_when_unsent_and_config_stays_visible(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        stamp_pass_badge(frame, 0.270, 0.460)
        title_box = [SimpleNamespace(name="通行证", x=290, y=40, width=80, height=30)]

        # _click_badge_card relocates on InputTargetChanged, propagates unknown RuntimeError.
        task = object.__new__(MissionRewardTask)
        task.operate_click = Mock(side_effect=[InputTargetChanged(), None])
        task._read_pass_claim_view = Mock(return_value=(RewardView("list"), title_box, frame))
        task.info_set = Mock()
        task.sleep = Mock()
        self.assertTrue(task._click_badge_card(0.365, "测试通行证", {}))
        self.assertEqual(2, len(task.operate_click.call_args_list))
        first_call, second_call = [item.args for item in task.operate_click.call_args_list]
        expected_first = (PASS_CARD_CLICK_X, round(0.365 + PASS_BADGE_TO_CARD_CENTER_Y, 4))
        self.assertEqual(expected_first, first_call)
        self.assertEqual(PASS_CARD_CLICK_X, second_call[0])
        self.assertIsInstance(second_call[1], float)
        self.assertAlmostEqual(0.460 + PASS_BADGE_TO_CARD_CENTER_Y, second_call[1], delta=0.003)

        task_err = object.__new__(MissionRewardTask)
        task_err.operate_click = Mock(side_effect=RuntimeError("结果未知"))
        task_err._read_pass_claim_view = Mock()
        task_err.info_set = Mock()
        task_err.sleep = Mock()
        with self.assertRaises(RuntimeError):
            task_err._click_badge_card(0.365, "测试通行证", {})
        task_err._read_pass_claim_view.assert_not_called()

        # Verify MissionRewardTask config schema exposes pass mode and slot count cleanly.
        cfg_task = object.__new__(MissionRewardTask)
        cfg_task.default_config = {}
        cfg_task.config_description = {}
        cfg_task.config_type = {}
        cfg_task.config = {}
        with patch.object(MissionRewardTask.__mro__[1], "__init__", lambda _s, *_a, **_k: None):
            MissionRewardTask.__init__(cfg_task)
        cfg_task.config = dict(cfg_task.default_config)
        mark_hidden_config_keys(cfg_task)
        self.assertEqual(PASS_MODE_AUTO, cfg_task.default_config[PASS_MODE_KEY])
        self.assertEqual(5, cfg_task.default_config[PASS_SLOT_COUNT_KEY])
        self.assertFalse(cfg_task.config_type[PASS_MODE_KEY].get("hidden", False))
        self.assertFalse(cfg_task.config_type[PASS_SLOT_COUNT_KEY].get("hidden", False))
        self.assertEqual(
            [PASS_SLOT_COUNT_KEY],
            cfg_task.config_type[PASS_MODE_KEY]["sub_configs"][PASS_MODE_SLOTS],
        )


class GlutalkTest(unittest.TestCase):
    def test_observed_home_and_talk_list_only_target_the_unread_conversation(self):
        point = home_talk_entry([box("经营管理格鲁TALK", 248, 580, 379, 45)], 2560, 1440)
        self.assertIsNotNone(point)
        self.assertTrue(0.19 < point[0] < 0.22 and 0.36 < point[1] < 0.42)
        view = classify_talk_page(REAL_GLUTALK_TEXT)
        self.assertEqual("list", view.page)
        self.assertIn("glutalk", [word.lower() for word in view.evidence])
        self.assertEqual(0, remaining_encounters(REAL_GLUTALK_TEXT))
        self.assertEqual(1, unread_count(REAL_GLUTALK_TEXT))
        for unread in (None, 0, 1):
            with self.subTest(unread=unread):
                point, evidence = unread_badge_point(
                    REAL_GLUTALK_BOXES, REAL_W, REAL_H, unread=unread
                )
                if unread == 1:
                    np.testing.assert_allclose(
                        point, ((1916 + 34) / REAL_W, (1192 + 33) / REAL_H), atol=0.0005
                    )
                    self.assertIn("未读消息1", evidence)
                else:
                    self.assertIsNone(point)
        for enabled, y, expected in ((False, 900, None), (True, 200, None), (True, 900, "choice")):
            decision = dialogue_decision(
                "选择", [box("选择", 900, y)], WIDTH, HEIGHT, allow_choice=enabled
            )
            self.assertEqual(expected, decision.kind if decision else None)
        entries = [box("可对话 已完成", 600, 300), box("未解锁 会面", 600, 400)]
        self.assertIsNone(
            available_task_point(entries, WIDTH, HEIGHT, AVAILABLE_TASK_DEFAULT_KEYWORDS)[0]
        )

    def test_home_talk_entry_handles_daily_settlement_merge_and_rejects_ambiguity(self):
        # Real 1080p merged boxes from small.jsonl / medium.jsonl.
        for text, x, w in (
            ("每日结算 格鲁TALK", 122, 196),
            ("每日结算 格鲁TALK 亲密度", 122, 272),
            ("经营管理 格鲁TALK·亲密度", 118, 280),
            ("每日结算 格鲁TALK 亲密度 街机游戏", 122, 382),
        ):
            with self.subTest(text=text):
                point = home_talk_entry([box(text, x, 286, w, 28)], WIDTH, HEIGHT)
                self.assertIsNotNone(point)
                # Must aim at 格鲁TALK (~0.135..0.145), never at 每日结算 (~0.087) or 街机游戏.
                self.assertTrue(0.125 <= point[0] <= 0.155, point)
        # Ambiguous duplicates rejected; numeric/currency noise rejected; bare 'stalk' rejected.
        dup = [box("格鲁TALK", 210, 286, 104, 28), box("格鲁TALK", 210, 320, 104, 28)]
        self.assertIsNone(home_talk_entry(dup, WIDTH, HEIGHT))
        for bad in ("格鲁TALK2", "格鲁TALK￥100", "stalk", "每日结算格鲁TALK+1"):
            with self.subTest(bad=bad):
                self.assertIsNone(home_talk_entry([box(bad, 210, 286, 160, 28)], WIDTH, HEIGHT))

    def test_unread_badge_skips_malformed_digits_and_keeps_valid_candidate(self):
        boxes = [box("⑨1454289", 1950, 1030), box("１", 1950, 1190)]
        point, evidence = unread_badge_point(boxes, REAL_W, REAL_H, unread=1)
        self.assertIsNotNone(point)
        self.assertIn("角标 1", evidence)
        self.assertIsNone(unread_badge_point(boxes[:1], REAL_W, REAL_H, unread=1)[0])

    def test_reply_stops_after_five_stalled_attempts_or_finishes_a_long_dialogue(self):
        module = importlib.import_module("src.tasks.GlutalkTask")
        frame = np.zeros((1000, 1000, 3), np.uint8)
        for progressing, expected, clicks in ((False, "failed", 5), (True, "ended", 30)):
            with self.subTest(progressing=progressing):
                task = make_probe_task()
                task.log_warning = Mock()
                task.operate_click = Mock()
                missed_message = False
                seen_counts = []

                def read():
                    nonlocal missed_message
                    count = task.operate_click.call_count
                    seen_counts.append(count)
                    if count == 30:
                        return frame, [], "GLU TALK 未读消息0 EP2.对话结束"
                    message = f"新消息{count}" if progressing else "同一条消息"
                    boxes = [box("发送消息", 650, 690), box("好的", 660, 750)]
                    text = "GLU TALK 今日的剩余相遇0 未读消息1"
                    if count == 1 and not missed_message:
                        missed_message = True
                        return frame, boxes, text
                    boxes.append(box(message, 620, 540))
                    return frame, boxes, text

                task._read = read
                with patch.object(module, "monotonic", return_value=1.0):
                    self.assertEqual(expected, task._advance_stage(1))
                self.assertEqual(clicks, task.operate_click.call_count)
                self.assertEqual([0, 1, 1], seen_counts[:3])

    def test_scan_reopens_only_once_between_zero_click_stages(self):
        for stages, expected, reopens, completed in (
            ((("ended", 0), ("ended", 0)), False, 1, 0),
            ((("home", 0), ("home", 0)), False, 1, 0),
            ((("home", 0), ("idle", 0)), True, 1, 0),
            ((("ended", 0), ("ended", 1), ("home", 0), ("idle", 0)), True, 3, 1),
            ((("ended", 1),) * 4 + (("idle", 0), ("idle", 0)), True, 5, 4),
        ):
            with self.subTest(stages=stages):
                task = make_probe_task()
                remaining = iter(stages)

                def advance(_stage, _deadline):
                    result, clicks = next(remaining)
                    task._click_total += clicks
                    return result

                task._advance_stage = Mock(side_effect=advance)
                task._restart_from_home = Mock(return_value=True)
                task._wait_for_next_stage = Mock(return_value=True)
                self.assertEqual(expected, task._scan())
                self.assertEqual(reopens, task._restart_from_home.call_count)
                self.assertEqual(completed, task.info["完成对话数"])
                if not expected:
                    self.assertIn("重进后仍未推进", task.info["状态"])

    def test_scan_stays_incomplete_when_deadline_expires_after_a_completed_episode(self):
        task = make_probe_task(整轮最长秒数=10.0)
        clock = FakeClock()

        def advance(_stage, _deadline):
            task._click_total += 1
            return "ended"

        task._advance_stage = Mock(side_effect=advance)
        task._restart_from_home = Mock(return_value=True)
        task._wait_for_next_stage = Mock(side_effect=lambda _: clock.sleep(10.0))
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertFalse(task._scan())
        self.assertEqual(1, task.info["完成对话数"])
        self.assertIn("整轮对话等待超时", task.info["状态"])

    def test_four_progressing_episodes_share_idle_and_absolute_limits(self):
        frame = np.zeros((1000, 1000, 3), np.uint8)
        for hard, episodes, success in ((1800, 4, True), (35, 0, False), (0, 23, False)):
            with self.subTest(hard=hard):
                task = make_probe_task(整轮硬性上限秒数=hard, 回复点击间隔秒数=16)
                task.operate_click = Mock(return_value=True)
                clock = FakeClock()
                task.sleep = clock.sleep
                stage = 1
                stage_start = 0

                def reopen(**kwargs):
                    nonlocal stage, stage_start
                    stage += 1
                    stage_start = task.operate_click.call_count
                    return True

                def read():
                    count = task.operate_click.call_count - stage_start
                    if count == 5:
                        return frame, [], f"GLU TALK 未读消息0 EP{stage}.对话结束"
                    boxes = [box("发送消息", 600, 680), box("好的", 640, 750),
                             box(f"消息{count}", 570, 520)]
                    return frame, boxes, "GLU TALK 未读消息1"

                task._read = read
                task._restart_from_home = reopen
                task._wait_for_next_stage = lambda _: stage <= episodes
                with patch("src.tasks.GlutalkTask.monotonic", clock):
                    self.assertEqual(success, task._scan())
                if success:
                    self.assertEqual((4, 320), (task.info["完成对话数"], clock.now))
                else:
                    self.assertIn("硬性", task.info["状态"])
                    self.assertEqual(hard or 1800, clock.now)

    def test_unchanged_skip_stops_even_with_a_changing_timer(self):
        task = make_probe_task()
        clock = FakeClock()
        task.sleep = clock.sleep
        task._click_skip_template = Mock(return_value=True)
        frame = np.zeros((1000, 1000, 3), np.uint8)
        task._read = lambda: (frame, [], f"跳过 倒计时 {clock.now}")
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertEqual("failed", task._advance_stage(1))
        self.assertEqual(5, task._click_skip_template.call_count)

    def test_reply_button_accepts_ellipsis_ocr_and_sky_blue_pill_fallback(self):
        send_box = [box("发送消息", int(0.56 * WIDTH), int(0.70 * HEIGHT))]
        # Layer 1: pure punctuation reply ("...") recognized by OCR below 发送消息.
        ellipsis_boxes = [*send_box, box("...", int(0.66 * WIDTH), int(0.76 * HEIGHT))]
        point, evidence = reply_button_point(
            ellipsis_boxes, WIDTH, HEIGHT, require_send_control=True,
        )
        self.assertIsNotNone(point)
        self.assertIn("...", evidence)

        # Layer 2: OCR misses "..." completely, but sky-blue reply pill is visible below 发送消息.
        frame = np.full((HEIGHT, WIDTH, 3), (198, 184, 172), dtype=np.uint8)
        frame[int(HEIGHT * 0.74) : int(HEIGHT * 0.79), int(WIDTH * 0.54) : int(WIDTH * 0.78)] = (
            255, 231, 177,
        )
        pill_point, pill_evidence = reply_button_point(
            send_box, WIDTH, HEIGHT, require_send_control=True, frame=frame,
        )
        self.assertIsNotNone(pill_point)
        self.assertAlmostEqual(0.66, pill_point[0], delta=0.02)
        self.assertAlmostEqual(0.765, pill_point[1], delta=0.02)
        self.assertEqual("回复按钮：浅蓝回复条", pill_evidence)

        task = make_probe_task()
        ended = "GLU TALK 未读消息0 EP7.对话结束"
        blank = np.zeros_like(frame)
        for image, labels, available in (
            (blank, ellipsis_boxes, False), (frame, send_box, False),
            (frame, [*send_box, box("旧消息", int(.65 * WIDTH), int(.67 * HEIGHT))], False),
            (frame, ellipsis_boxes, True),
        ):
            with self.subTest(available=available, labels=len(labels)):
                self.assertEqual(available, task._has_new_stage(
                    ended, labels, WIDTH, HEIGHT, 0, frame=image,
                ))

        # Safety gate: without 发送消息, the same sky-blue pill must NOT be clicked.
        blocked_point, _ = reply_button_point(
            [], WIDTH, HEIGHT, require_send_control=True, frame=frame,
        )
        self.assertIsNone(blocked_point)

        # Unread badge visual fallback: cyan circle at right edge of row when OCR misses "1".
        list_frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        cv2.circle(
            list_frame,
            (int(WIDTH * 0.508), int(HEIGHT * 0.394)),
            int(HEIGHT * 0.012),
            (193, 158, 33),
            -1,
        )
        badge_pt, badge_ev = unread_badge_point([], WIDTH, HEIGHT, unread=1, frame=list_frame)
        self.assertIsNotNone(badge_pt)
        self.assertAlmostEqual(0.508, badge_pt[0], delta=0.01)
        self.assertAlmostEqual(0.394, badge_pt[1], delta=0.01)
        self.assertIn("会话蓝色未读角标", badge_ev)
        self.assertIsNone(unread_badge_point([], WIDTH, HEIGHT, unread=0, frame=list_frame)[0])

        # Close X visual fallback on blue GLU TALK header bar when OCR misses "X".
        header_frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        y1, y2 = int(HEIGHT * 0.22), int(HEIGHT * 0.29)
        x1, x2 = int(WIDTH * 0.20), int(WIDTH * 0.80)
        header_frame[y1:y2, x1:x2] = (180, 110, 40)
        cx, cy = int(WIDTH * 0.780), int(HEIGHT * 0.253)
        cv2.line(header_frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (255, 255, 255), 3)
        cv2.line(header_frame, (cx - 10, cy + 10), (cx + 10, cy - 10), (255, 255, 255), 3)
        close_pt = close_button_point([], WIDTH, HEIGHT, frame=header_frame)
        self.assertIsNotNone(close_pt)
        self.assertAlmostEqual(0.780, close_pt[0], delta=0.01)
        self.assertAlmostEqual(0.253, close_pt[1], delta=0.01)
        # Non-blue background must not produce a visual close click.
        self.assertIsNone(close_button_point([], WIDTH, HEIGHT, frame=list_frame))

    def test_report_counters_recovers_remaining_quota_with_crop_ocr(self):
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                task = make_probe_task(仅探测模式=False)
                task.config["格鲁TALK OCR 阈值"] = 0.42
                frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
                task.ocr = Mock(
                    return_value=[] if fallback else [box("今日的剩余相遇|0 +3", 10, 10)]
                )
                digit_ocr = Mock(return_value=[[("｜0＋3", 0.96)]])
                task._executor = SimpleNamespace(ocr_lib=lambda: SimpleNamespace(ocr=digit_ocr))
                remaining, unread = task._report_counters(
                    "GLU TALK 今日的剩余相遇 未读消息1", frame=frame
                )
                self.assertEqual((3, 1), (remaining, unread))
                self.assertEqual(0.42, task.ocr.call_args.kwargs["threshold"])
                self.assertEqual(int(fallback), digit_ocr.call_count)
                if fallback:
                    self.assertEqual({"det": False, "cls": False}, digit_ocr.call_args.kwargs)

    def test_report_counters_recovers_quota_from_header_line_when_digit_crop_clips(self):
        task = make_probe_task(仅探测模式=False)
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        task.ocr = Mock(return_value=[])
        batch_ocr = Mock(
            return_value=[[("？今日的剩余相遇 1 +3 ", 0.89), ("+3 + ×", 0.79)]],
        )
        task._executor = SimpleNamespace(ocr_lib=lambda: SimpleNamespace(ocr=batch_ocr))
        remaining, unread = task._report_counters(
            "GLU TALK 今日的剩余相遇 X 未读消息2", frame=frame,
        )
        self.assertEqual((4, 2), (remaining, unread))
        self.assertEqual(1, batch_ocr.call_count)
        self.assertEqual(2, len(batch_ocr.call_args.args[0]))

    def test_quota_and_confirmation_require_complete_counts(self):
        for raw, expected in (("０ ＋２", 2), ("3+3", 6), ("0 +", None),
                              ("0 + 36:18", None), ("0 36:18", 0)):
            with self.subTest(raw=raw):
                text = f"今日的剩余相遇{raw}"
                self.assertEqual(expected, remaining_encounters(text))
        controls = [box("是否要进行相遇事件", 450, 450), box("确认", 510, 600)]
        for raw, valid in (("6", True), ("0", False), ("100", False)):
            boxes = [*controls, box(f"可进行次数{raw}次", 450, 510)]
            self.assertEqual(valid, encounter_confirmation_point(boxes, 1000, 1000)[0] is not None)

    def test_close_unlock_modal_and_list_before_home_confirmation(self):
        task = make_probe_task()
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        frame = np.zeros((1000, 1000, 3), np.uint8)
        unlock = (frame, [], "获得好感度特效 主界面设置")
        popup = (frame, [box("取消", 400, 600)], "是否要进行相遇事件")
        chat = (frame, [box("X", 725, 236)], "GLU TALK 未读消息1")
        home = (frame, [], "主页")
        task._read = Mock(side_effect=[unlock, popup, popup, chat, chat, home])
        task._click_top_left_back = Mock(return_value=True)
        task.recover_daily_home = Mock(return_value=True)
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertTrue(task._safe_return_home())
        task._click_top_left_back.assert_called_once()
        self.assertEqual(["格鲁TALK弹窗取消", "格鲁TALK关闭"],
                         [c.kwargs["name"] for c in task.operate_click.call_args_list])
        task.recover_daily_home.assert_called_once()

    def test_covenant_unlock_page_is_classified_and_exited_with_back(self):
        text = "获得心契之约！ 主界面设置 可通过主界面心契之约按钮进行互动。"
        self.assertEqual("unlock", classify_talk_page(text).page)

        task = make_probe_task()
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        frame = np.zeros((1000, 1000, 3), np.uint8)
        task._read = Mock(side_effect=[(frame, [], text), (frame, [], "主页")])
        task._click_top_left_back = Mock(return_value=True)
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertTrue(task._close_talk_window(max_attempts=2))
        task._click_top_left_back.assert_called_once()
        task.operate_click.assert_not_called()

    def test_safe_return_home_closes_the_list_left_by_a_failed_back_step(self):
        task = make_probe_task()
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        frame = np.zeros((1000, 1000, 3), np.uint8)
        list_page = (frame, [box("X", 725, 236)], "GLU TALK 未读消息1")
        task._read = Mock(side_effect=[
            (frame, [], "全新的奖励插图页"),
            list_page,
            list_page,
            list_page,
            (frame, [], "主页"),
        ])
        task._frame_confirms_home = Mock(return_value=False)
        task.recover_daily_home = Mock(side_effect=[False, True])
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertTrue(task._safe_return_home())
        self.assertEqual(2, task.recover_daily_home.call_count)
        self.assertEqual(["格鲁TALK关闭"],
                         [c.kwargs["name"] for c in task.operate_click.call_args_list])

    def test_safe_return_home_keeps_stepping_back_on_unknown_pages(self):
        task = make_probe_task()
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        frame = np.zeros((1000, 1000, 3), np.uint8)
        task._read = Mock(side_effect=[
            (frame, [], "全新的奖励插图页"),
            (frame, [], "全新的奖励插图页"),
            (frame, [], "全新的奖励插图页"),
        ])
        task._frame_confirms_home = Mock(return_value=False)
        task._click_top_left_back = Mock(return_value=True)
        task.recover_daily_home = Mock(side_effect=[False, True])
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertTrue(task._safe_return_home())
        task._click_top_left_back.assert_called_once()
        self.assertEqual(2, task.recover_daily_home.call_count)
        task.operate_click.assert_not_called()

    def test_safe_return_home_resets_cooldown_after_closing_list_and_stepping_back(self):
        frame = np.zeros((1000, 1000, 3), np.uint8)
        list_page = (frame, [box("X", 725, 236)], "GLU TALK 未读消息1")
        for scenario in ("close_list", "top_left_back"):
            with self.subTest(scenario=scenario):
                task = make_probe_task()
                task.operate_click = Mock()
                clock = FakeClock()
                task.sleep = clock.sleep
                task._frame_confirms_home = Mock(return_value=False)
                task._auto_return_home_cooldown_until = 0.0
                cooldowns_seen = []

                def recover():
                    cooldowns_seen.append(task._auto_return_home_cooldown_until)
                    if len(cooldowns_seen) == 1:
                        task._auto_return_home_cooldown_until = clock() + 30.0
                        return False
                    return task._auto_return_home_cooldown_until == 0.0

                task.recover_daily_home = Mock(side_effect=recover)
                if scenario == "close_list":
                    task._read = Mock(side_effect=[
                        (frame, [], "全新的奖励插图页"),
                        list_page,
                        list_page,
                        list_page,
                        (frame, [], "主页"),
                    ])
                    task._click_top_left_back = Mock(return_value=False)
                else:
                    task._read = Mock(side_effect=[
                        (frame, [], "全新的奖励插图页"),
                        (frame, [], "全新的奖励插图页"),
                        (frame, [], "全新的奖励插图页"),
                    ])
                    task._click_top_left_back = Mock(return_value=True)
                with patch("src.tasks.GlutalkTask.monotonic", clock):
                    self.assertTrue(task._safe_return_home())
                self.assertEqual([0.0, 0.0], cooldowns_seen)
                self.assertEqual(2, task.recover_daily_home.call_count)

    def test_safe_return_home_stops_instead_of_spinning_on_dialogue_page(self):
        task = make_probe_task()
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        frame = np.zeros((1000, 1000, 3), np.uint8)
        task._read = Mock(return_value=(frame, [], "跳过 自动播放"))
        task._frame_confirms_home = Mock(return_value=False)
        task._click_top_left_back = Mock(return_value=False)
        task.recover_daily_home = Mock(return_value=False)
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertFalse(task._safe_return_home())
        self.assertEqual(1, task.recover_daily_home.call_count)
        task._click_top_left_back.assert_called_once()
        task.operate_click.assert_not_called()

    def test_restart_from_home_retries_close_and_reopen(self):
        task = make_probe_task(仅探测模式=False, 重进后等待秒数=0.0, 页面等待秒数=12.0)
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        task.prepare_home = Mock(return_value=True)
        task._frame_confirms_home = Mock(side_effect=[True, False, True])
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        list_text = "GLU TALK 未读消息0 今日的剩余相遇1"
        header_frame = frame.copy()
        header_frame[int(.22 * HEIGHT):int(.29 * HEIGHT), int(.20 * WIDTH):int(.80 * WIDTH)] = (
            180, 110, 40,
        )
        cx, cy = int(.78 * WIDTH), int(.253 * HEIGHT)
        cv2.line(header_frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (255, 255, 255), 3)
        cv2.line(header_frame, (cx - 10, cy + 10), (cx + 10, cy - 10), (255, 255, 255), 3)
        home_boxes = [box("格鲁TALK", int(0.205 * WIDTH) - 60, int(0.35 * HEIGHT) - 16)]
        reads = iter(
            [
                (frame, [], list_text),
                (header_frame, [], list_text),
                (frame, [], "主页"),
                (frame, home_boxes, "主页"),
                (frame, home_boxes, "GLU TALK"),
                (frame, home_boxes, "主页"),
            ]
        )
        task._read = Mock(side_effect=lambda: next(reads))
        task._wait_for_page = Mock(side_effect=[False, True])
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertTrue(task._restart_from_home())
        names = [c.kwargs["name"] for c in task.operate_click.call_args_list]
        self.assertEqual(["格鲁TALK关闭", "格鲁TALK入口", "格鲁TALK入口"], names)
        self.assertEqual([call("list", 12.0, float("inf"))] * 2, task._wait_for_page.call_args_list)

    def test_probe_and_completed_dialogue_never_dispatch_clicks(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        frame[int(HEIGHT * .74):int(HEIGHT * .79), int(WIDTH * .54):int(WIDTH * .78)] = (
            255, 231, 177,
        )
        boxes = [box("发送消息", int(.56 * WIDTH), int(.70 * HEIGHT))]
        for probe, text in (
            (True, "联系方式 好感度"),
            (False, "GLU TALK 未读消息0 今日的剩余相遇0 EP2.对话结束"),
        ):
            with (
                self.subTest(probe=probe),
                patch.object(BaseBD2Task, "capture_method_name", "unit-test"),
            ):
                task = make_probe_task(仅探测模式=probe)
                task._read = Mock(return_value=(frame, [] if probe else boxes, text))
                if probe:
                    self.assertTrue(task.run())
                    self.assertEqual("list", task.info["页面判断"])
                    for field in ("OCR TEXT", "remaining_encounters="):
                        self.assertTrue(any(field in line for line in task.info["probe_lines"]))
                    self.assertIn("仅探测模式", task.info["状态"])
                else:
                    self.assertEqual("ended", task._advance_stage(1))
                    self.assertEqual(2, task._last_episode)
                    self.assertFalse(task._has_new_stage(text, boxes, WIDTH, HEIGHT, 0))
                task.operate_click.assert_not_called()

    def test_click_skip_template_falls_back_to_story_skip_icon(self):
        from src.tasks.GlutalkTask import SKIP_TEMPLATE, STORY_SKIP_TEMPLATE

        task = make_probe_task()
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        called = []

        def fake_click(_frame, spec):
            called.append(spec)
            return spec == STORY_SKIP_TEMPLATE

        task._click_template = fake_click
        self.assertTrue(task._click_skip_template(frame))
        self.assertEqual([SKIP_TEMPLATE, STORY_SKIP_TEMPLATE], called)

    def test_date_reward_popup_is_classified_and_dismissed(self):
        text = "获得约会奖励 水上乐园女王威廉明娜 50 已获得水上乐园女王威廉明娜约会奖励。"
        boxes = [
            box("获得约会奖励", int(0.675 * WIDTH), int(0.36 * HEIGHT)),
            box("已获得水上乐园女王威廉明娜约会奖励。", int(0.675 * WIDTH), int(0.69 * HEIGHT)),
        ]
        self.assertEqual("popup", classify_talk_page(text).page)
        action = dialogue_decision(text, boxes, WIDTH, HEIGHT)
        self.assertIsNotNone(action)
        self.assertEqual("dismiss_reward", action.kind)
        self.assertEqual((.86, .78), action.point)

    def test_affection_reward_uses_lower_right_only_with_title_evidence(self):
        text = "获得好感度奖励 获得保健部泰瑞丝的好感度奖励。"
        title = box("获得好感度奖励", 1297, 387)
        action = dialogue_decision(text, [title], 1920, 1080)
        self.assertEqual((.86, .78), action.point)
        self.assertIsNone(dialogue_decision(text, [], 1920, 1080))

    def test_unlock_without_template_uses_top_left_back(self):
        task = make_probe_task()
        task._click_top_left_back = Mock(return_value=False)
        task.operate_click = Mock()
        clock = FakeClock()
        task.sleep = clock.sleep
        frame = np.zeros((1080, 1920, 3), np.uint8)
        task._read = Mock(side_effect=[
            (frame, [], "获得好感度特效！ 主界面设置"), (frame, [], "主页"),
        ])
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            self.assertTrue(task._close_talk_window(max_attempts=2))
        task.operate_click.assert_called_once()
        self.assertEqual((.09, .046), task.operate_click.call_args.args)

    def test_unlock_rechecks_the_illustration_close_button_after_back(self):
        task = make_probe_task()
        task._click_top_left_back = Mock(return_value=False)
        task.operate_click = Mock()
        frame = np.zeros((1000, 1000, 3), np.uint8)
        close = box("C", 914, 554, 20, 20)
        back = (.09, .046)
        for attempt, boxes, target in (
            (1, [close], back), (2, [close], (.924, .564)), (3, [close], back),
            (2, [box("X", 710, 210)], back), (2, [close, close], back),
        ):
            task._exit_unlock(frame, boxes, attempt)
            self.assertEqual(target, task.operate_click.call_args.args)

    def test_glutalk_scrolls_left_list_when_unread_badge_is_offscreen(self):
        from src.tasks.GlutalkTask import LIST_SCROLL_POINT

        task = make_probe_task()
        task.config["无动作判定轮数"] = 2
        task.operate_click = Mock(return_value=True)
        task.scroll_client = Mock()
        frame1 = np.full((1000, 1000, 3), 20, dtype=np.uint8)
        frame2 = np.full((1000, 1000, 3), 60, dtype=np.uint8)
        reads = iter([
            (frame1, [box("GLU TALK", 200, 250), box("未读消息 1", 260, 310),
                      box("开始对话吧", 680, 560)],
             "GLU TALK 未读消息 1 开始对话吧"),
            (frame2, [box("GLU TALK", 200, 250), box("未读消息 1", 260, 310),
                      box("1", 508, 567)],
             "GLU TALK 未读消息 1 1"),
            (frame2, [box("GLU TALK", 200, 250), box("EP1.对话结束", 660, 760)],
             "GLU TALK EP1.对话结束"),
        ])
        task._read = lambda: next(reads)
        clock = iter(range(1, 20)).__next__
        with patch("src.tasks.GlutalkTask.monotonic", clock):
            result = task._advance_stage(1, 100.0)
        self.assertEqual("ended", result)
        task.scroll_client.assert_called_once_with(
            LIST_SCROLL_POINT, -3, count=2, after_sleep=0.55,
        )
        self.assertTrue(
            any(c.kwargs.get("name") == "格鲁TALKconversation"
                for c in task.operate_click.call_args_list)
        )

    def test_encounter_counter_resets_after_progress_for_next_character(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        enc_boxes = [
            box("今日的剩余相遇 3", int(0.65 * WIDTH), int(0.25 * HEIGHT)),
            box("相遇事件 EP.02", int(0.66 * WIDTH), int(0.62 * HEIGHT)),
            box("进行相遇事件", int(0.66 * WIDTH), int(0.75 * HEIGHT)),
        ]
        reward_boxes = [
            box("获得好感度奖励", int(0.675 * WIDTH), int(0.36 * HEIGHT)),
            box("获得保健部 泰瑞丝的好感度奖励。", int(0.675 * WIDTH), int(0.69 * HEIGHT)),
        ]
        ended_boxes = [
            box("今日的剩余相遇 2", int(0.65 * WIDTH), int(0.25 * HEIGHT)),
            box("EP2. 对话结束", int(0.65 * WIDTH), int(0.75 * HEIGHT)),
        ]
        reads = iter(
            [
                (frame, enc_boxes, "GLU TALK 今日的剩余相遇 3 进行相遇事件"),
                (frame, enc_boxes, "GLU TALK 今日的剩余相遇 3 进行相遇事件"),
                (frame, reward_boxes, "获得好感度奖励 获得保健部 泰瑞丝的好感度奖励。"),
                (frame, enc_boxes, "GLU TALK 今日的剩余相遇 3 进行相遇事件"),
                (frame, ended_boxes, "GLU TALK 今日的剩余相遇 2 EP2. 对话结束"),
            ]
        )
        task = make_probe_task(仅探测模式=False)
        task._read = Mock(side_effect=lambda: next(reads))
        task.operate_click = Mock(return_value=True)
        task.sleep = Mock()
        self.assertEqual("ended", task._advance_stage(1))
        names = [entry.kwargs["name"] for entry in task.operate_click.call_args_list]
        self.assertEqual(
            [
                "格鲁TALKencounter",
                "格鲁TALKencounter",
                "格鲁TALKdismiss_reward",
                "格鲁TALKencounter",
            ],
            names,
        )

    def test_advance_stage_reobserves_on_unsent_input_target_changed(self):
        from src.interaction.BD2Interaction import InputTargetChanged

        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        enc_boxes = [
            box("今日的剩余相遇 3", int(0.65 * WIDTH), int(0.25 * HEIGHT)),
            box("相遇事件 EP.02", int(0.66 * WIDTH), int(0.62 * HEIGHT)),
            box("进行相遇事件", int(0.66 * WIDTH), int(0.75 * HEIGHT)),
        ]
        ended_boxes = [
            box("今日的剩余相遇 2", int(0.65 * WIDTH), int(0.25 * HEIGHT)),
            box("EP2. 对话结束", int(0.65 * WIDTH), int(0.75 * HEIGHT)),
        ]
        reads = iter(
            [
                (frame, enc_boxes, "GLU TALK 今日的剩余相遇 3 进行相遇事件"),
                (frame, enc_boxes, "GLU TALK 今日的剩余相遇 3 进行相遇事件"),
                (frame, ended_boxes, "GLU TALK 今日的剩余相遇 2 EP2. 对话结束"),
            ]
        )
        task = make_probe_task(仅探测模式=False)
        task._read = Mock(side_effect=lambda: next(reads))
        task.operate_click = Mock(
            side_effect=[InputTargetChanged("等待期间游戏画面已变化，本次操作尚未发送"), True],
        )
        task.sleep = Mock()
        self.assertEqual("ended", task._advance_stage(1))
        self.assertEqual(2, task.operate_click.call_count)
        self.assertIn("原地重新识别", task.info.get("输入恢复", ""))

    def test_close_talk_window_reobserves_on_unsent_input_target_changed(self):
        from src.interaction.BD2Interaction import InputTargetChanged

        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        close_boxes = [box("X", int(0.78 * WIDTH), int(0.25 * HEIGHT))]
        reads = iter(
            [
                (frame, close_boxes, "GLU TALK 今日的剩余相遇 0 未读消息 0"),
                (frame, close_boxes, "GLU TALK 今日的剩余相遇 0 未读消息 0"),
                (frame, [], "主界面"),
            ]
        )
        task = make_probe_task(仅探测模式=False)
        task._read = Mock(side_effect=lambda: next(reads))
        task.operate_click = Mock(
            side_effect=[InputTargetChanged("等待期间游戏画面已变化，本次操作尚未发送"), True],
        )
        task.sleep = Mock()
        self.assertTrue(task._close_talk_window(max_attempts=2))
        self.assertEqual(2, task.operate_click.call_count)
        self.assertIn("关闭格鲁TALK未发送", task.info.get("输入恢复", ""))

    def test_unreadable_quota_during_active_chat_does_not_abort(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        send_ctrl = box("发送消息", int(0.56 * WIDTH), int(0.70 * HEIGHT))
        reply1 = [send_ctrl, box("帮你挑衣服也挺有意思的", int(0.65 * WIDTH), int(0.75 * HEIGHT))]
        waiting = [box("保健部 泰瑞丝", int(0.60 * WIDTH), int(0.35 * HEIGHT))]
        reply2 = [send_ctrl, box("逛男装可能会有点无聊哦", int(0.65 * WIDTH), int(0.75 * HEIGHT))]
        ended = [box("EP2. 对话结束", int(0.65 * WIDTH), int(0.75 * HEIGHT))]
        reads = iter(
            [
                (frame, reply1, "GLU TALK 今日的剩余相遇 X 未读消息2 帮你挑衣服也挺有意思的"),
                (frame, waiting, "GLU TALK 今日的剩余相遇 X 未读消息2 保健部 泰瑞丝"),
                (frame, waiting, "GLU TALK 今日的剩余相遇 X 未读消息2 保健部 泰瑞丝"),
                (frame, reply2, "GLU TALK 今日的剩余相遇 X 未读消息2 逛男装可能会有点无聊哦"),
                (frame, waiting, "GLU TALK 今日的剩余相遇 X 未读消息2 保健部 泰瑞丝"),
                (frame, waiting, "GLU TALK 今日的剩余相遇 X 未读消息2 保健部 泰瑞丝"),
                (frame, ended, "GLU TALK 今日的剩余相遇 3 未读消息0 EP2. 对话结束"),
            ]
        )
        task = make_probe_task(仅探测模式=False)
        task._read = Mock(side_effect=lambda: next(reads))
        task._read_remaining_encounters_crop = Mock(return_value=None)
        task.operate_click = Mock(return_value=True)
        task.scroll_client = Mock(
            side_effect=AssertionError("should not scroll during active chat"),
        )
        task.sleep = Mock()
        self.assertEqual("ended", task._advance_stage(1))
        self.assertEqual(2, task.operate_click.call_count)
        task.scroll_client.assert_not_called()

    def test_unreadable_quota_when_idle_still_fails_after_three_frames(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        idle_boxes = [box("未读消息0", int(0.30 * WIDTH), int(0.28 * HEIGHT))]
        reads = iter(
            [
                (frame, idle_boxes, "GLU TALK 今日的剩余相遇 X 未读消息0"),
                (frame, idle_boxes, "GLU TALK 今日的剩余相遇 X 未读消息0"),
                (frame, idle_boxes, "GLU TALK 今日的剩余相遇 X 未读消息0"),
            ]
        )
        task = make_probe_task(仅探测模式=False)
        task._read = Mock(side_effect=lambda: next(reads))
        task._read_remaining_encounters_crop = Mock(return_value=None)
        task.operate_click = Mock(return_value=True)
        task.sleep = Mock()
        self.assertEqual("failed", task._advance_stage(1))
        self.assertEqual("相遇次数未读清，无法确认本轮完成。", task.info.get("状态"))

    def test_encounter_card_with_zero_remaining_ends_cleanly(self):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        enc_boxes = [
            box("今日的剩余相遇 0", int(0.65 * WIDTH), int(0.25 * HEIGHT)),
            box("相遇事件 EP.07", int(0.66 * WIDTH), int(0.62 * HEIGHT)),
            box("进行相遇事件", int(0.66 * WIDTH), int(0.75 * HEIGHT)),
        ]
        reads = iter([(frame, enc_boxes, "GLU TALK 今日的剩余相遇 0 未读消息2 进行相遇事件")])
        task = make_probe_task(仅探测模式=False)
        task._read = Mock(side_effect=lambda: next(reads))
        task.operate_click = Mock(return_value=True)
        task.sleep = Mock()
        self.assertTrue(task._scan())
        task.operate_click.assert_not_called()
        self.assertEqual("今日剩余相遇 0，保留相遇入口并结束本轮。", task.info.get("状态"))


if __name__ == "__main__":
    unittest.main()
