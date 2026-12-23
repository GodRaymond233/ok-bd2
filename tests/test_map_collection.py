import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np

from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import MapCollectionTask as map_collection_task_module
from src.tasks.BaseBD2Task import CartridgeSpecialPageResult
from src.tasks.BD2MapCollectionProbeTask import BD2MapCollectionProbeTask, TeleportMapScanResult
from src.tasks.map_trade import navigator_story
from src.tasks.map_trade.action_icons import (
    ABSORB_ICON,
    ACTION_SLOT_CENTERS_REFERENCE,
    SEARCH_ICON,
    ActionIconDetection,
    ActionIconDetector,
    ActionIconState,
)
from src.tasks.map_trade.audit import CollectionVisualAuditStore
from src.tasks.map_trade.card_status import (
    CardActionDetection,
    CardActionState,
    CollectionCardSelectionOutcome,
    CollectionCardSelectionResult,
    StoryCardCompletion,
)
from src.tasks.map_trade.collection_selection import (
    COLLECTION_CARD_CATALOG,
    resolve_collection_cards,
)
from src.tasks.map_trade.collector import Collector
from src.tasks.map_trade.collector_constants import (
    ABSORB_ACTION,
    BATTLE_ACTIONS,
    SEARCH_COUNTDOWN_RELATIVE_ROI,
    SKILL_GROUP_RELATIVE_POINTS,
    SKILL_OCR_FALLBACK_UPSCALE,
    SUMMON_ACTION,
    SUPPRESS_ACTION,
    CountWindowObservation,
    SearchCountdownSession,
    SkillExecutionResult,
    SkillFeedbackObservation,
)
from src.tasks.map_trade.models import (
    CARD_BY_ID,
    COLLECTABLE_CARDS,
    EVENT_CARDS,
    CollectionMapRole,
    CollectionResult,
    MapPageMode,
    MatchResult,
    NavigationResult,
    ScreenState,
)
from src.tasks.map_trade.navigator import (
    LocatedStoryCard,
    Navigator,
    ProbedStoryCard,
    StoryBadgeCandidate,
    StoryBadgeDetection,
)
from src.tasks.map_trade.progress import UTC_PLUS_8, ProgressStore
from src.tasks.map_trade.vision import Vision
from src.tasks.MapCollectionTask import MapCollectionTask
from tests.helpers.map_trade import _seed_action_records, _seed_battle_supplements
from tests.helpers.recognition_fixtures import load_bgr

NOW = datetime(2026, 10, 13, 12, tzinfo=UTC_PLUS_8)
ROOT = Path(__file__).resolve().parents[1]


def _complete_card(progress, card, required_actions=None):
    """Seed every target and the card verification for the given policy."""

    for target in card.targets:
        actions = None
        if required_actions is not None:
            actions = ("吸收",) if target is card.targets[0] else tuple(required_actions)
        _seed_action_records(progress, card.card_id, target.key, actions=actions)
        progress.mark_target(card.card_id, target.key, required_actions=required_actions)
    progress.mark_card_verified(card.card_id, required_actions=required_actions)


def _badge(number: int = 1, center: tuple[int, int] = (100, 920)) -> StoryBadgeDetection:
    best = MatchResult(
        0.99, (center[0] - 14, center[1] - 14), (29, 29), pixel_score=0.98, zncc_score=0.97
    )
    runner_up = MatchResult(0.80, best.position, best.size, pixel_score=0.80, zncc_score=0.70)
    return StoryBadgeDetection(
        StoryBadgeCandidate(number, best),
        StoryBadgeCandidate(20 if number != 20 else 19, runner_up),
        ocr_text=str(number),
        ocr_number=number,
    )


def _completion(
    absorb: CardActionState = CardActionState.COMPLETED,
    suppress: CardActionState = CardActionState.COMPLETED,
    *,
    complete_region: bool = True,
) -> StoryCardCompletion:
    return StoryCardCompletion(
        absorb=CardActionDetection(absorb, reason="test"),
        suppress=CardActionDetection(suppress, reason="test"),
        bounds=(90, 1000, 260, 1070),
        complete_region=complete_region,
    )


def collection_navigator():
    field = NavigationResult(True, ScreenState.SANDBOX)
    menu = NavigationResult(True, ScreenState.CARD_MENU)
    return SimpleNamespace(
        select_collection_card=Mock(
            return_value=CollectionCardSelectionResult(
                CollectionCardSelectionOutcome.ENTERED, field
            )
        ),
        current_collection_target=lambda card: card.targets[0].key,
        prepare_collection_main_area=Mock(return_value=field),
        advance_collection_map=Mock(return_value=field),
        open_cartridge_quick_switcher_from_sandbox=Mock(return_value=menu),
        inspect_collection_card_completion=Mock(
            return_value=CollectionCardSelectionResult(
                CollectionCardSelectionOutcome.VISUALLY_COMPLETE, menu
            )
        ),
        return_home=Mock(return_value=NavigationResult(True, ScreenState.HOME)),
    )


class CollectionRunTest(unittest.TestCase):
    def make_collector(self, progress, navigator=None):
        task = SimpleNamespace(
            config={"卡带单步重试次数": 1},
            info_set=Mock(),
            log_info=Mock(),
            log_warning=Mock(),
            log_error=Mock(),
        )
        navigator = navigator or SimpleNamespace(
            return_home=Mock(return_value=NavigationResult(True, ScreenState.HOME))
        )
        return Collector(task, object(), navigator, progress)

    def test_card_route_verifies_after_both_battles_and_resumes_only_missing_actions(self):
        card = CARD_BY_ID["Q_sp1"]
        for prior_policy in ("fresh", "without_suppression", "pending_final"):
            with self.subTest(policy=prior_policy), tempfile.TemporaryDirectory() as directory:
                progress = ProgressStore(Path(directory) / "progress.json", lambda: NOW)
                progress.load()
                if prior_policy == "without_suppression":
                    _complete_card(progress, card, required_actions=("吸收", "召集"))
                nav = collection_navigator()
                collector = self.make_collector(progress, nav)
                events = []
                collector._ensure_search = Mock(
                    return_value=SearchCountdownSession((0, 0, 1, 1), 80)
                )
                collector._absorb_used_up = Mock(return_value=None)
                collector._refresh_collection_quota = Mock(return_value=None)
                collector._check_collection_skill_layout = Mock(return_value=None)

                def advance(_, current, target):
                    events.append(("advance", current.key, target.key))
                    return NavigationResult(True, ScreenState.SANDBOX)

                def execute(actions, *, card_id, map_role):
                    self.assertEqual({}, collector._last_skill_observations)
                    collector._last_skill_observations["吸收"] = {"map": map_role.value}
                    pending = []
                    for action in actions:
                        if progress.weekly_action_complete(card_id, map_role, action.name):
                            continue
                        events.append((map_role.value, action.name))
                        if prior_policy == "pending_final":
                            progress.arm_action(card_id, map_role, action.name, baseline=(0, 21))
                            progress.mark_action_local_done(
                                card_id, map_role, action.name, pending=True
                            )
                            pending.append(action.name)
                        else:
                            _seed_action_records(progress, card_id, map_role.value, (action.name,))
                    return SkillExecutionResult(True, pending_actions=tuple(pending))

                nav.advance_collection_map.side_effect = advance

                def verify(*args, **kwargs):
                    events.append(("verify",))
                    return nav.inspect_collection_card_completion.return_value

                nav.inspect_collection_card_completion.side_effect = verify
                collector._use_actions = execute
                result = collector.run((card,))
                self.assertTrue(result.success, result.message)
                first, second = "battle_area_1", "battle_area_2"
                expected = [] if prior_policy == "without_suppression" else [("main_area", "吸收")]
                for previous, role in (("main_area", first), (first, second)):
                    expected.append(("advance", previous, role))
                    expected.extend(
                        (role, name)
                        for name in (
                            ("压制",)
                            if prior_policy == "without_suppression"
                            else ("吸收", "召集", "压制")
                        )
                    )
                self.assertEqual(expected + [("verify",)], events)
                progress.load()
                self.assertTrue(progress.state.card_verified(card.card_id))
                self.assertEqual(
                    7 if prior_policy == "pending_final" else 0, progress.pending_count()
                )
                nav.select_collection_card.reset_mock()
                self.assertTrue(collector.run((card,)).success)
                nav.select_collection_card.assert_not_called()

    def test_prepare_main_area_passes_current_target_only_on_initial_reset(self):
        card = CARD_BY_ID["Q_sp18"]
        sanctuary = card.targets[1]
        with tempfile.TemporaryDirectory() as directory:
            progress = ProgressStore(Path(directory) / "progress.json", lambda: NOW)
            progress.load()
            nav = collection_navigator()
            nav.current_collection_target = Mock(return_value=sanctuary.key)
            nav.advance_collection_map = Mock(
                side_effect=[
                    NavigationResult(False, ScreenState.SANDBOX, "初次移动失败"),
                    NavigationResult(True, ScreenState.SANDBOX),
                    NavigationResult(True, ScreenState.SANDBOX),
                ]
            )
            collector = self.make_collector(progress, nav)
            collector._ensure_search = Mock(
                return_value=SearchCountdownSession((0, 0, 1, 1), 80),
            )
            collector._absorb_used_up = Mock(return_value=None)
            collector._refresh_collection_quota = Mock(return_value=None)
            collector._check_collection_skill_layout = Mock(return_value=None)
            collector._use_actions = Mock(
                side_effect=lambda actions, *, card_id, map_role, **_kw: (
                    _seed_action_records(progress, card_id, map_role.value,
                                         tuple(a.name for a in actions))
                    or SkillExecutionResult(True)
                )
            )
            result = collector.run((card,))
            self.assertTrue(result.success, result.message)
            self.assertEqual(2, nav.prepare_collection_main_area.call_count)
            first_call, restart_call = nav.prepare_collection_main_area.call_args_list
            self.assertEqual(sanctuary, first_call.kwargs.get("current_target"))
            self.assertIsNone(restart_call.kwargs.get("current_target"))

    def test_navigation_escape_suppression_scope_clears_before_skill_phase(self):
        card = CARD_BY_ID["Q_sp18"]
        sanctuary = card.targets[1]
        with tempfile.TemporaryDirectory() as directory:
            progress = ProgressStore(Path(directory) / "progress.json", lambda: NOW)
            progress.load()
            nav = collection_navigator()
            nav._entered_card_id = card.card_id
            observed_handlers = []

            def inspect_current(_card):
                observed_handlers.append(
                    ("current", callable(getattr(nav, "_navigation_escape_handler", None)))
                )
                return sanctuary.key

            def prepare(*_args, **_kwargs):
                observed_handlers.append(
                    ("prepare", callable(getattr(nav, "_navigation_escape_handler", None)))
                )
                return NavigationResult(True, ScreenState.SANDBOX)

            def advance(*_args, **_kwargs):
                observed_handlers.append(
                    ("advance", callable(getattr(nav, "_navigation_escape_handler", None)))
                )
                return NavigationResult(True, ScreenState.SANDBOX)

            nav.current_collection_target = inspect_current
            nav.prepare_collection_main_area = Mock(side_effect=prepare)
            nav.advance_collection_map = Mock(side_effect=advance)
            collector = self.make_collector(progress, nav)
            collector._ensure_search = Mock(
                return_value=SearchCountdownSession((0, 0, 1, 1), 80),
            )
            collector._absorb_used_up = Mock(return_value=None)
            collector._refresh_collection_quota = Mock(return_value=None)
            collector._check_collection_skill_layout = Mock(return_value=None)

            def execute(actions, *, card_id, map_role, **_kw):
                observed_handlers.append(
                    ("skill", callable(getattr(nav, "_navigation_escape_handler", None)))
                )
                _seed_action_records(
                    progress, card_id, map_role.value, tuple(a.name for a in actions),
                )
                return SkillExecutionResult(True)

            collector._use_actions = execute
            result = collector.run((card,))
            self.assertTrue(result.success, result.message)
            self.assertIsNone(getattr(nav, "_navigation_escape_handler", None))
            for stage, active in observed_handlers:
                self.assertEqual(stage != "skill", active, stage)

    def test_insufficient_historical_quota_is_refreshed_after_entry_before_skipping(self):
        for limit in (40, 45, 75, 130):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as directory:
                progress = ProgressStore(Path(directory) / "progress.json")
                progress.load()
                progress.reconcile_pending("压制", (40, 40))
                entered = CollectionCardSelectionResult(
                    CollectionCardSelectionOutcome.ENTERED,
                    NavigationResult(True, ScreenState.SANDBOX),
                )
                collector = Collector(
                    SimpleNamespace(config={}, sleep=Mock(), info_set=Mock()),
                    SimpleNamespace(
                        capture=lambda: np.zeros((1080, 1920, 3), dtype=np.uint8),
                        ocr_text=lambda *a, **k: f"40/{limit}",
                    ),
                    SimpleNamespace(select_collection_card=Mock(return_value=entered)),
                    progress,
                )
                collector._open_skill_menu = Mock(return_value=True)
                collector._refresh_collection_quota = Collector._refresh_collection_quota.__get__(
                    collector
                )
                collector._collect_card_targets = Mock(
                    return_value=(CollectionResult(False, message="target boundary"), False)
                )
                collector._check_collection_skill_layout = Mock(return_value=None)
                result = collector.collect_card(
                    CARD_BY_ID["Q_sp1"], battle_actions=(SUPPRESS_ACTION,)
                )
                collector.navigator.select_collection_card.assert_called_once()
                self.assertEqual((40, limit), progress.trusted_action_baseline("压制"))
                self.assertEqual(int(limit > 40), collector._collect_card_targets.call_count)
                self.assertEqual(limit == 40, result.depleted)
                if limit > 40:
                    self.assertFalse(
                        collector._collect_card_targets.call_args.kwargs["recovery_only"]
                    )
                self.assertEqual({}, progress.state.action_records)

    def test_input_change_restarts_only_from_confirmed_home_and_keeps_ledger(self):
        for scenario in ("recover", "repeat", "unsafe_home", "held_at_home"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                progress = ProgressStore(Path(directory) / "progress.json")
                progress.load()
                progress.mark_action_preexisting_used("Q_sp1", "main_area", "吸收")
                collector = Collector(
                    SimpleNamespace(config={}, info_set=Mock(), log_warning=Mock(), sleep=Mock()),
                    SimpleNamespace(),
                    SimpleNamespace(
                        return_home=Mock(
                            return_value=NavigationResult(
                                scenario != "unsafe_home",
                                ScreenState.HOME
                                if scenario != "unsafe_home"
                                else ScreenState.UNKNOWN,
                            )
                        )
                    ),
                    progress,
                )
                collector._run_collection = Mock(side_effect=(
                    [InputTargetChanged("held mouse") for _ in range(6)] if scenario == "repeat"
                    else [InputTargetChanged("held mouse"), CollectionResult(True)]
                ))
                if scenario == "held_at_home":
                    collector.navigator.return_home.side_effect = InputTargetChanged("held")
                result = collector.run((CARD_BY_ID["Q_sp1"],))
                self.assertEqual(scenario == "recover", result.success)
                self.assertEqual(
                    {"unsafe_home": 1, "held_at_home": 1, "recover": 2, "repeat": 6}[scenario],
                    collector._run_collection.call_count,
                )
                self.assertEqual({"repeat": 5, "held_at_home": 6}.get(scenario, 1),
                                 collector.navigator.return_home.call_count)
                progress.load()
                self.assertTrue(progress.weekly_action_complete("Q_sp1", "main_area", "吸收"))


class MapCollectionTaskScopeTest(unittest.TestCase):
    def make_task(self):
        task = object.__new__(MapCollectionTask)
        task.default_config = {}
        task.config_description = {}
        task.config_type = {}
        with patch.object(
            map_collection_task_module.MapAutomationTaskBase, "__init__", return_value=None
        ):
            MapCollectionTask.__init__(task)
        task.config = dict(task.default_config)
        task.info = {}
        task.info_set = lambda key, value: task.info.__setitem__(key, value)
        task.log_info = Mock()
        task.log_warning = Mock()
        task.log_error = Mock()
        task.log_completion = Mock()
        task._save_diagnostic = Mock()
        return task

    def test_config_selects_only_eligible_cards_and_passes_the_action_policy(self):
        catalog = dict((card.card_id, name) for name, card in COLLECTION_CARD_CATALOG)
        self.assertEqual(
            COLLECTABLE_CARDS + EVENT_CARDS, tuple(card for _, card in COLLECTION_CARD_CATALOG)
        )
        self.assertNotIn("Q_sp6", catalog)
        for selected, blocked, expected in (
            (None, "", tuple(catalog)),
            (["Event_1_夏日骑士", "Story_02_苍蓝魔女"], "", ("Q_sp2", "Q_ep1")),
            (["Character_2_火晶片", "Event_3_海滨天使"], "Character_2", ("Q_ep3",)),
            ([], "", ()),
            (["Unknown_1"], "", ()),
            (["Character_8_妖魔讨伐团"], "", ()),
            (["Character_1_杰登之门"], "Character_1", ()),
        ):
            with self.subTest(selected=selected, blocked=blocked):
                task = self.make_task()
                task.config.update(
                    {
                        "自定义采集关卡": selected is not None,
                        "采集卡带屏蔽": blocked,
                        "启用压制技能": not blocked,
                        "单章模式": bool(blocked),
                    }
                )
                if selected is not None:
                    task.config["采集关卡"] = selected
                cards, error = resolve_collection_cards(task.config)
                self.assertEqual(expected, tuple(c.card_id for c in cards))
                self.assertEqual(not bool(expected), bool(error))
                runner = Mock()
                runner.run.return_value = CollectionResult(True)
                runner.scope_complete.return_value = True
                store = MagicMock()
                store.return_value.__enter__.return_value.state = SimpleNamespace(
                    weekly_key="2026-10-12", daily_key="2026-10-13"
                )
                with (
                    patch.object(map_collection_task_module, "Vision"),
                    patch.object(map_collection_task_module, "ProgressStore", store),
                    patch.object(
                        map_collection_task_module, "Navigator", return_value=collection_navigator()
                    ),
                    patch.object(map_collection_task_module, "Collector", return_value=runner),
                ):
                    self.assertEqual(bool(expected), task.run())
                self.assertEqual(int(bool(expected)), runner.run.call_count)
                if expected:
                    args, opts = runner.run.call_args
                    self.assertEqual(expected, tuple(c.card_id for c in args[0]))
                    self.assertEqual(not blocked, SUPPRESS_ACTION in opts["battle_actions"])
                    self.assertEqual(bool(blocked), opts["only_once"])
                    self.assertEqual(
                        ("本周", "2026-10-12"), (task.info["跑图完成范围"], task.info["跑图周期"])
                    )


def _event_bar_frame(*, held=True):
    """Current character row with all event covers, or without Q_ep1."""

    frame = load_bgr(ROOT / "tests/fixtures/quick_switch/character_events_all_20261204_fhd.png")
    if not held:
        frame[:, 660:840] = 0
    return frame


class PlayingEventCollectionTest(unittest.TestCase):
    def make_navigator(self, current):
        task = SimpleNamespace(
            config={}, info_set=Mock(), log_warning=Mock(), sleep=Mock(), operate_click=Mock(),
            capture_frame=lambda: current[0],
        )
        navigator = Navigator(task, Vision(task))
        navigator._badge_category = "event"
        navigator.classify = Mock(return_value=ScreenState.CARD_MENU)
        navigator._wait_for_quick_switch_page = Mock(return_value=True)
        navigator._wait_for_cartridge_category = Mock(return_value=True)
        navigator._cartridge_category_confirmed = Mock(return_value=True)
        navigator._observe_layout = Mock(return_value=SimpleNamespace(reward_switch=True))
        navigator._wait_for_story_sandbox = Mock(
            return_value=NavigationResult(True, ScreenState.SANDBOX),
        )
        navigator._collection_field_title = Mock(return_value="安全泳池派对场普通")

        def edge(*args, **kwargs):
            navigator._cartridge_bar_at_edge = True
            return not kwargs.get("require_movement", True)

        navigator._scroll_cartridge_bar = Mock(side_effect=edge)
        return navigator

    def test_event_entry_to_playing_completion_and_cold_start_title_guard(self):
        before = load_bgr(
            ROOT / "tests/fixtures/quick_switch/character_events_all_20261204_fhd.png",
        )
        playing = load_bgr(
            ROOT / "tests/fixtures/quick_switch/character_events_playing_20261205_fhd.png",
        )
        for cold in (False, True):
            with self.subTest(cold=cold):
                current = [playing if cold else before]
                nav = self.make_navigator(current)
                result = nav.select_collection_card("Q_ep1")
                self.assertEqual(CollectionCardSelectionOutcome.ENTERED, result.outcome)
                self.assertEqual(13, nav._event_badge_bindings[1])
                self.assertEqual("Q_ep1", nav._entered_card_id)
                self.assertEqual(int(cold), nav._collection_field_title.call_count)
                nav.task.operate_click.assert_called_once()
                current[0] = playing
                nav.task.operate_click.reset_mock()
                result = nav.inspect_collection_card_completion("Q_ep1")
                self.assertEqual(CollectionCardSelectionOutcome.VISUALLY_COMPLETE, result.outcome)
                self.assertEqual(CardActionState.COMPLETED, result.completion.absorb.state)
                self.assertEqual(CardActionState.COMPLETED, result.completion.suppress.state)
                nav.task.operate_click.assert_not_called()

        nav = self.make_navigator([playing])
        self.assertFalse(nav.inspect_collection_card_completion("Q_ep1").success)
        nav._event_badge_bindings[1] = 13
        self.assertFalse(nav.inspect_collection_card_completion("Q_ep1").success)
        nav.task.operate_click.assert_not_called()

        # Resume the actual post-failure ledger: targets recorded, card not yet verified.
        nav = self.make_navigator([playing])
        nav.open_cartridge_quick_switcher_from_sandbox = Mock(
            return_value=NavigationResult(True, ScreenState.CARD_MENU),
        )
        with tempfile.TemporaryDirectory() as directory:
            progress = ProgressStore(Path(directory) / "progress.json", lambda: NOW)
            progress.load()
            card = CARD_BY_ID["Q_ep1"]
            for target in card.targets:
                _seed_action_records(progress, card.card_id, target.key)
                progress.mark_target(card.card_id, target.key)
            collector = Collector(nav.task, nav.vision, nav, progress)
            collector._collect_card_targets = Mock(
                side_effect=AssertionError("actions already done"),
            )
            self.assertIsNone(collector.collect_card(card))
            self.assertTrue(progress.state.card_verified(card.card_id))
            collector._collect_card_targets.assert_not_called()
            nav.task.operate_click.assert_called_once()

        # Map identity is validated before any action or visual-completion ledger record.
        nav = self.make_navigator([playing])
        nav._collection_field_title.return_value = "其他卡带的地图"
        nav.select_collection_card = Mock(wraps=nav.select_collection_card)
        with tempfile.TemporaryDirectory() as directory:
            progress = ProgressStore(Path(directory) / "progress.json", lambda: NOW)
            progress.load()
            task = SimpleNamespace(config={}, info_set=Mock(), log_warning=Mock(), log_info=Mock())
            collector = Collector(task, nav.vision, nav, progress)
            ledger_before = progress.path.read_bytes() if progress.path.exists() else None
            result = collector.collect_card(CARD_BY_ID["Q_ep1"], card_retries=3)
            self.assertFalse(result.success)
            self.assertFalse(result.retryable)
            nav.select_collection_card.assert_called_once()
            nav.task.operate_click.assert_called_once()
            self.assertNotIn(1, nav._event_badge_bindings)
            self.assertIsNone(nav._entered_card_id)
            ledger_after = progress.path.read_bytes() if progress.path.exists() else None
            self.assertEqual(ledger_before, ledger_after)

    def test_playing_card_absence_distinguishes_unassigned_and_known_other_cards(self):
        playing = load_bgr(
            ROOT / "tests/fixtures/quick_switch/character_events_playing_20261205_fhd.png",
        )
        nav = self.make_navigator([playing])
        with patch.object(navigator_story.event_card_art, "visible_cards", return_value={}):
            result = nav._locate_story_card("Q_ep1")
            self.assertFalse(result.card_not_found)

        # Synthetic missing E3 with E2 playing: E2 has independently bound identity.
        missing = playing.copy()
        missing[:, 1020:1200] = 0
        missing[972:981, 700:810] = 0
        missing[973:979, 885:972] = (0, 210, 230)
        nav = self.make_navigator([missing])
        nav._event_badge_bindings[2] = 14
        result = nav._locate_story_card("Q_ep3")
        self.assertFalse(result.success)
        self.assertTrue(result.card_not_found)


class EventCardAbsenceTest(unittest.TestCase):
    """Only a complete character-row scan can establish an absent event cover."""

    def make_navigator(self, frames, *, page_after=True, tab_after=True):
        clock = [0.0]
        frames = list(frames)
        task = SimpleNamespace(
            info_set=Mock(),
            log_warning=Mock(),
            sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        )
        vision = SimpleNamespace(capture=lambda: frames.pop(0) if len(frames) > 1 else frames[0])
        navigator = Navigator(task, vision)
        from src.utils.cartridge_quick_switch import CartridgeRow

        navigator._panel_row = ((1080, 1920), CartridgeRow(833 / 1080))
        navigator.classify = Mock(return_value=ScreenState.CARD_MENU)
        navigator._wait_for_quick_switch_page = Mock(side_effect=[True, page_after])
        navigator._on_cartridge_shelf = Mock(return_value=False)
        navigator._wait_for_cartridge_category = Mock(side_effect=[True, tab_after])
        navigator.return_home = Mock(return_value=NavigationResult(True, ScreenState.HOME))

        def scroll(*args, require_movement=True, **kwargs):
            navigator._cartridge_bar_at_edge = require_movement
            return not require_movement

        navigator._scroll_cartridge_bar = Mock(side_effect=scroll)
        patcher = patch.object(navigator_story, "monotonic", lambda: clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)
        return navigator

    def test_collection_shelf_stops_story_navigation_before_wait_or_click(self):
        nav = self.make_navigator([None])
        nav._on_cartridge_shelf.return_value = True
        result = nav._locate_story_card("Q_sp1")
        self.assertFalse(result.success)
        self.assertFalse(result.retryable)
        nav._wait_for_quick_switch_page.assert_not_called()
        nav.return_home.assert_not_called()

    def test_absence_requires_valid_low_score_frames_and_a_reconfirmed_tab(self):
        absent, solid = _event_bar_frame(held=False), np.full((1080, 1920, 3), 40, np.uint8)
        # The page is rechecked only after every scanned frame read as absent.
        for name, frames, page_after, tab_after, expected, rechecked in (
            ("confirmed absence", [absent], True, True, True, True),
            ("invalid capture", [None], True, True, False, False),
            ("solid capture", [solid], True, True, False, False),
            ("invalid frame inside the window", [None, absent], True, True, False, False),
            ("page lost after the scan", [absent], False, True, False, True),
            ("character tab lost after the scan", [absent], True, False, False, True),
        ):
            with self.subTest(name):
                navigator = self.make_navigator(frames, page_after=page_after, tab_after=tab_after)
                located = navigator._locate_story_card("Q_ep1")
                self.assertIsInstance(located, NavigationResult)
                self.assertFalse(located.success)
                self.assertEqual(expected, located.card_not_found)
                self.assertEqual(
                    2 if rechecked else 1, navigator._wait_for_quick_switch_page.call_count
                )
                if expected:
                    navigator._wait_for_cartridge_category.assert_called_with(category="event")

        # A cover beyond the initial viewport must be found by scrolling.
        navigator = self.make_navigator([absent, _event_bar_frame()])
        located = navigator._locate_story_card("Q_ep1")
        self.assertNotIsInstance(located, NavigationResult)
        navigator._scroll_cartridge_bar.assert_called_once()
        self.assertFalse(navigator._scroll_cartridge_bar.call_args.kwargs["require_movement"])
        self.assertFalse(navigator._event_card_scan_absent)

        # An incomplete scan must not retire an owned card from the weekly scope.
        navigator = self.make_navigator([absent])
        navigator._scroll_cartridge_bar.side_effect = None
        navigator._scroll_cartridge_bar.return_value = False
        self.assertFalse(navigator._locate_story_card("Q_ep1").card_not_found)

        # A held event and a missing story card both stay in the weekly scope.
        navigator = self.make_navigator([_event_bar_frame()])
        self.assertNotIsInstance(navigator._locate_story_card("Q_ep1"), NavigationResult)

        navigator = self.make_navigator([_event_bar_frame()])
        navigator._event_card_scan_absent = True
        navigator._wait_for_story_badge_with_scroll = Mock(return_value=None)
        located = navigator._locate_story_card("Q_sp1")
        self.assertFalse(located.card_not_found)

    def test_confirmed_event_absence_is_the_only_weekly_skip(self):
        for held, success in ((None, False), (False, True)):
            with self.subTest(held=held), tempfile.TemporaryDirectory() as directory:
                progress = ProgressStore(Path(directory) / "progress.json", lambda: NOW)
                progress.load()
                story, event = CARD_BY_ID["Q_sp1"], CARD_BY_ID["Q_ep1"]
                _complete_card(progress, story)
                navigator = self.make_navigator(
                    [None if held is None else _event_bar_frame(held=False)]
                )
                states = iter([ScreenState.CARD_MENU])
                navigator.classify = lambda: next(states, ScreenState.UNKNOWN)
                task = SimpleNamespace(
                    config={"卡带单步重试次数": 1},
                    info_set=Mock(),
                    log_info=Mock(),
                    log_warning=Mock(),
                    log_error=Mock(),
                )
                collector = Collector(task, navigator.vision, navigator, progress)
                result = collector.run((story, event))
                self.assertEqual(success, result.success)
                self.assertEqual(not success, result.partial)
                self.assertEqual([event] if success else [], collector.missing_cards)
                self.assertEqual(success, collector.scope_complete())
                self.assertEqual(int(not success), navigator.return_home.call_count)


class CollectionSelectionTest(unittest.TestCase):
    def test_collection_decisions_bind_fresh_identity_structure_and_status(self):
        for scenario in (
            "complete",
            "pending",
            "became_complete",
            "lost_complete",
            "moved",
            "renumbered",
            "category",
            "resized",
        ):
            with self.subTest(scenario=scenario):
                first = np.zeros((1080, 1920, 3), dtype=np.uint8)
                fresh = np.ones(
                    (720, 1280, 3) if scenario == "resized" else first.shape, dtype=np.uint8
                )

                initial = _badge(12, (315, 936))
                updated = _badge(13 if scenario == "renumbered" else 12,
                                 (495 if scenario == "moved" else 317, 936))
                located = LocatedStoryCard(CARD_BY_ID["Q_sp12"], first, initial)
                readings = []

                def status(frame, center):
                    readings.append((frame, center))
                    self.assertEqual(
                        initial.best.result.center
                        if frame is first
                        else updated.best.result.center,
                        center,
                    )
                    complete = CardActionState.COMPLETED
                    pending = CardActionState.PENDING
                    first_state, fresh_state = {
                        "became_complete": (pending, complete),
                        "lost_complete": (complete, CardActionState.UNKNOWN),
                        "pending": (pending, pending),
                    }.get(scenario, (complete, complete))
                    state = first_state if frame is first else fresh_state
                    return _completion(state, state)
                navigator = Navigator(
                    SimpleNamespace(info_set=Mock(), log_warning=Mock(), sleep=Mock()),
                    SimpleNamespace(capture=lambda: fresh),
                )
                navigator._locate_story_card = lambda _: located
                navigator._observe_layout = Mock(return_value=None)
                navigator._find_story_badge = lambda *_: (updated, "")
                navigator._cartridge_category_confirmed = lambda *_: scenario != "category"
                navigator.card_status = SimpleNamespace(detect=status)
                navigator._click_located_story_card = Mock(
                    return_value=NavigationResult(True, ScreenState.SANDBOX)
                )
                result = navigator.select_collection_card("Q_sp12")
                expected = {
                    "complete": CollectionCardSelectionOutcome.VISUALLY_COMPLETE,
                    "became_complete": CollectionCardSelectionOutcome.VISUALLY_COMPLETE,
                    "pending": CollectionCardSelectionOutcome.ENTERED,
                }.get(scenario, CollectionCardSelectionOutcome.FAILED)
                self.assertEqual(expected, result.outcome)
                if scenario == "pending":
                    clicked = navigator._click_located_story_card.call_args.args[0]
                    self.assertIs(fresh, clicked.frame)
                    self.assertIs(updated, clicked.badge)
                else:
                    navigator._click_located_story_card.assert_not_called()
                if scenario == "became_complete":
                    self.assertEqual(3, len(readings))

    def test_story_entry_retries_after_late_fiend_reward(self):
        for reward_result, expected in (
            (CartridgeSpecialPageResult.HANDLED, True),
            (CartridgeSpecialPageResult.ABSENT, False),
            (CartridgeSpecialPageResult.BLOCKED, False),
            (CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED, False),
            (CartridgeSpecialPageResult.BLOCKED_BG_RUNNING, False),
            (CartridgeSpecialPageResult.REPEAT_RESULT_SEEN, False),
        ):
            with self.subTest(reward_result=reward_result):
                clock, recovered = [0.0], [False]

                def handle_reward(*, timeout, allow_pvp_pages):
                    self.assertFalse(allow_pvp_pages)
                    self.assertGreater(timeout, 0)
                    self.assertLessEqual(timeout, 2.0 - clock[0])
                    clock[0] += timeout
                    recovered[0] = reward_result is CartridgeSpecialPageResult.HANDLED
                    return reward_result

                task = SimpleNamespace(
                    _handle_recent_cartridge_special_pages=Mock(side_effect=handle_reward),
                    sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
                    info_set=lambda *args: None,
                )
                navigator = Navigator(task, SimpleNamespace(capture=lambda: None))
                navigator._wait_for_cartridge_home = Mock(return_value=True)
                navigator.classify = lambda frame: (
                    ScreenState.SANDBOX
                    if recovered[0]
                    else ScreenState.LOADING
                    if clock[0] < 0.5
                    else ScreenState.UNKNOWN
                )
                navigator._handle_story_card_intermediate = lambda frame: False
                with patch("src.tasks.map_trade.navigator_sandbox.monotonic", lambda: clock[0]):
                    result = navigator._wait_for_story_sandbox(1, timeout=2.0, interval=0.1)
                self.assertEqual(expected, result.success)
                self.assertTrue(task._handle_recent_cartridge_special_pages.called)
                self.assertEqual(reward_result is CartridgeSpecialPageResult.REPEAT_RESULT_SEEN,
                                 navigator._wait_for_cartridge_home.called)
                if reward_result is not CartridgeSpecialPageResult.ABSENT:
                    task._handle_recent_cartridge_special_pages.assert_called_once()
                self.assertLessEqual(clock[0], 2.1)


class CollectionSkillTest(unittest.TestCase):
    def test_background_interference_waits_then_skips_used_absorb_without_clicking(self):
        source = load_bgr(ROOT / "tests/fixtures/map_trade/absorb-background-npc.webp")
        for width in (1280, 1600, 1920, 2560, 3840):
            with self.subTest(width=width):
                frame = cv2.resize(source, (width, width * 9 // 16))
                collector, clicks, _, progress = self._skill_collector({}, {})
                collector.vision.capture = lambda: frame
                collector.vision.ocr_text = lambda *_args, **_kwargs: "14/21"
                collector.action_icons = ActionIconDetector(Vision(collector.task))
                result = collector._prepare_action(
                    ABSORB_ACTION, card_id="Q_ep7", map_role=CollectionMapRole.BATTLE_AREA_1,
                )
                self.assertTrue(result.completed, result.message)
                self.assertFalse(clicks)
                self.assertTrue(progress.weekly_action_complete(
                    "Q_ep7", CollectionMapRole.BATTLE_AREA_1, ABSORB_ACTION.name,
                ))

    def test_background_interference_requires_fraction_clear_layout_and_no_pending_intent(self):
        collector, clicks, _, _ = self._skill_collector({}, {})
        frame = collector.vision.capture()
        match = MatchResult(0.96, (100, 100), (40, 40), pixel_score=0.77,
                            zncc_score=0.53, gradient_zncc_score=0.53, edge_score=0.90)
        weak = ActionIconDetection(ActionIconState.ABSENT, match, relative_contrast=0.35,
                                   candidate_margin=0.05)
        used = replace(
            weak, state=ActionIconState.USED, match=replace(match, zncc_score=0.9),
            semantic_state="used",
        )
        for scenario in ("no_fraction", "capacity", "pending", "conflict", "moves_away"):
            with self.subTest(scenario=scenario):
                collector._read_count = Mock(return_value=None if scenario == "no_fraction"
                                             else (14, 22) if scenario == "capacity" else (14, 21))
                collector.progress.trusted_action_baseline = Mock(return_value=(13, 21))
                collector.action_icons = SimpleNamespace(
                    detect=Mock(side_effect=[weak, used, used] if scenario == "moves_away"
                                else None, return_value=weak),
                    layout_conflicts=Mock(
                        return_value=("异位技能",) if scenario == "conflict" else (),
                    ),
                )
                _, detection = collector._recover_background_interfered_action(
                    ABSORB_ACTION, frame, weak,
                    existing={"state": "armed"} if scenario == "pending" else None,
                )
                self.assertEqual(ActionIconState.USED if scenario == "moves_away"
                                 else ActionIconState.ABSENT, detection.state)
                self.assertEqual(scenario == "moves_away", detection.stable)
                self.assertFalse(clicks)

    def _skill_collector(self, states, counts):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        clicks = []
        statuses = []
        task = SimpleNamespace(
            config={},
            sleep=lambda *_args: None,
            log_warning=lambda *_args: None,
            info_set=lambda key, value: statuses.append((key, value)),
        )
        vision = SimpleNamespace(
            click_reference=lambda *_args, **_kwargs: None,
            wait_template=lambda *_args, **_kwargs: MatchResult(
                0.99, (100, 100), (40, 40), pixel_score=0.90, zncc_score=0.95
            ),
            capture=lambda: frame,
            match=lambda *_args: MatchResult(-1.0, (0, 0), (0, 0)),
            passes=lambda *_args: False,
            ocr_text=lambda _frame, name, **_kwargs: "87" if name == "探查倒计时" else "",
            click_client=lambda center, shape, after_sleep=0, *, down_time=None: clicks.append(
                (center, shape, down_time)
            ),
        )
        progress = ProgressStore(
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "progress.json",
            lambda: datetime(2026, 8, 11, 12, tzinfo=UTC_PLUS_8),
        )
        progress.load()
        collector = Collector(
            task, vision, SimpleNamespace(wait_for_collection_field=lambda frame: frame), progress
        )
        executed_icons = set()

        def detect(_frame, icon):
            if icon.name in executed_icons:
                state = ActionIconState.ABSENT if icon is SEARCH_ICON else ActionIconState.USED
            else:
                state = states.get(icon.name, ActionIconState.ABSENT)
            return ActionIconDetection(
                state,
                MatchResult(
                    0.98,
                    (100, 100),
                    (40, 40),
                    pixel_score=0.70 if state is ActionIconState.USED else 0.95,
                    zncc_score=0.90,
                ),
                0.65 if state is ActionIconState.USED else 1.0,
                stable=True,
                sample_count=2,
            )

        collector.action_icons = SimpleNamespace(detect=detect)
        count_iters = {name: iter(values) for name, values in counts.items()}

        def read_count_window(action, detection=None, **kwargs):
            with patch.object(
                collector, "_read_count", return_value=next(count_iters[action.name])
            ):
                return Collector._read_count_window(collector, action, detection, **kwargs)

        collector._read_count_window = read_count_window

        def feedback(action):
            executed_icons.add(action.icon.name)
            was_used = states[action.icon.name] is ActionIconState.USED
            return SkillFeedbackObservation(
                "失败反馈" if was_used else "成功反馈", "failure" if was_used else "success", 1.0
            )

        collector._read_action_feedback = feedback
        return collector, clicks, statuses, progress

    def _with_running_search(self, collector):
        """Counter/feedback fixtures have an active search in the separate first slot."""
        ocr = getattr(collector.vision, "ocr_text", None)
        detect = collector.action_icons.detect
        collector.vision.ocr_text = lambda frame, name, **kwargs: (
            "87" if name == "探查倒计时" else ocr(frame, name, **kwargs)
        )
        collector.action_icons.detect = lambda frame, icon: (
            ActionIconDetection(ActionIconState.ABSENT, MatchResult(-1.0, (0, 0), (0, 0)))
            if icon is SEARCH_ICON
            else detect(frame, icon)
        )

    def test_collection_layout_checks_all_slots_before_actions_and_requires_two_frames(self):
        source = cv2.imread(
            str(
                Path(__file__).resolve().parents[1]
                / "tests/fixtures/map_trade/video_fhd/story_sandbox_ready.png"
            )
        )
        swapped = source.copy()
        a, b = (ACTION_SLOT_CENTERS_REFERENCE[key] for key in ("summon", "subdue"))
        radius = 40
        first = source[a[1] - radius : a[1] + radius, a[0] - radius : a[0] + radius].copy()
        second = source[b[1] - radius : b[1] + radius, b[0] - radius : b[0] + radius].copy()
        swapped[a[1] - radius : a[1] + radius, a[0] - radius : a[0] + radius] = second
        swapped[b[1] - radius : b[1] + radius, b[0] - radius : b[0] + radius] = first
        for height in (720, 1080):
            for scenario in ("normal", "swapped", "transient", "unknown"):
                with self.subTest(height=height, scenario=scenario):
                    base = np.zeros_like(source) if scenario == "unknown" else source
                    frames = iter(
                        cv2.resize(f, (height * 16 // 9, height))
                        for f in (
                            swapped if scenario in {"swapped", "transient"} else base,
                            swapped if scenario == "swapped" else base,
                        )
                    )
                    task = SimpleNamespace(config={}, info_set=Mock(), sleep=Mock())
                    vision = Vision(task)
                    vision.capture = lambda: next(frames)
                    vision.click_client = Mock()
                    collector = Collector(
                        task,
                        vision,
                        SimpleNamespace(wait_for_collection_field=lambda frame: frame),
                        SimpleNamespace(),
                    )
                    if scenario == "swapped":
                        with self.assertRaisesRegex(RuntimeError, "第3号槽"):
                            collector._check_collection_skill_layout()
                    else:
                        collector._check_collection_skill_layout()
                    vision.click_client.assert_not_called()

    def test_cross_map_search_countdown_loss_recovers_only_with_recent_same_card_evidence(self):
        for scenario in ("readable", "expired", "timeout", "other_card", "stale"):
            with self.subTest(scenario=scenario):
                clock = [1000.0]
                frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

                def sleep(seconds):
                    clock[0] += seconds

                def countdown(*_args, **_kwargs):
                    if scenario == "readable" and clock[0] >= 1003.0:
                        return "8）"
                    return "1Q"

                def detect(_frame, _icon):
                    available = scenario == "expired" and clock[0] >= 1006.0
                    return ActionIconDetection(
                        ActionIconState.AVAILABLE if available else ActionIconState.ABSENT,
                        MatchResult(0.99, (100, 100), (40, 40)),
                    )

                collector = Collector(
                    SimpleNamespace(
                        config={}, sleep=sleep, info_set=Mock(), log_warning=Mock(),
                    ),
                    SimpleNamespace(capture=lambda: frame, ocr_text=countdown, click_client=Mock()),
                    SimpleNamespace(),
                    SimpleNamespace(),
                )
                collector._open_skill_menu = Mock(return_value=True)
                collector._capture_skill_field = Mock(return_value=(frame, False))
                collector.action_icons = SimpleNamespace(detect=detect)
                collector._search_expires_at[
                    (
                        "Q_sp1" if scenario == "other_card" else "Q_sp2",
                        CollectionMapRole.MAIN_AREA.value,
                    )
                ] = 999.0 if scenario == "stale" else 1006.0
                collector._start_search = Mock(
                    return_value=(
                        SearchCountdownSession(SEARCH_COUNTDOWN_RELATIVE_ROI, 89)
                        if scenario == "expired"
                        else SkillExecutionResult(False)
                    )
                )
                with patch(
                    "src.tasks.map_trade.collector_skills.monotonic", side_effect=lambda: clock[0]
                ):
                    result = collector._ensure_search(
                        card_id="Q_sp2", map_role=CollectionMapRole.BATTLE_AREA_2
                    )
                if scenario in ("readable", "expired"):
                    self.assertIsInstance(result, SearchCountdownSession)
                    self.assertEqual(8 if scenario == "readable" else 89, result.value)
                    if scenario == "readable":
                        collector._start_search.assert_not_called()
                    else:
                        collector._start_search.assert_called_once()
                        self.assertGreaterEqual(clock[0], 1006.0)
                else:
                    self.assertFalse(result.completed)
                    if scenario == "timeout":
                        self.assertIn("倒计时", result.message)
                        collector._start_search.assert_not_called()
                        self.assertLessEqual(clock[0], 1015.5)
                    else:
                        collector._capture_skill_field.assert_not_called()
                collector.vision.click_client.assert_not_called()

    def test_absorb_rereads_missing_timer_before_first_submission(self):
        card, role = "Q_sp1", CollectionMapRole.BATTLE_AREA_1
        for seconds, count, expected in ((5, (4, 21), 1), (1, (4, 21), 0), (5, (5, 21), 0)):
            with self.subTest(seconds=seconds, count=count):
                collector, clicks, _, progress = self._skill_collector(
                    {ABSORB_ICON.name: ActionIconState.AVAILABLE}, {},
                )
                progress.reconcile_pending("吸收", (4, 21))
                detection = collector.action_icons.detect(collector.vision.capture(), ABSORB_ICON)
                collector._read_search_countdown = Mock(side_effect=[None, None, seconds])
                collector._read_count = Mock(return_value=count)
                collector._renew_search_for_absorb = Mock(return_value=SkillExecutionResult(False))
                result = collector._click_prepared_action(
                    ABSORB_ACTION, (detection, (4, 21), collector._skill_field_generation),
                    card_id=card, map_role=role,
                )
                self.assertEqual(expected, len(clicks))
                self.assertEqual(result is None, bool(expected))
                self.assertEqual(
                    progress.get_action_record(card, role, "吸收") is not None, bool(expected),
                )

    def test_countdown_accepts_only_a_positive_timer_with_optional_closing_arc(self):
        collector, *_ = self._skill_collector({}, {})
        for text, expected in (
            ("201)", 201), ("200）", 200), (" 1 ", 1), ("999", 999), ("0)", None),
            ("1Q", None), ("1012", None), ("10/21", None), ("2011)", None),
            ("20)1", None), (")", None), ("201))", None),
        ):
            with self.subTest(text=text):
                collector.vision.ocr_text = Mock(return_value=text)
                self.assertEqual(expected, collector._read_search_countdown(None))

    def test_partial_menu_saves_the_observed_frame_and_its_rejection(self):
        collector, clicks, _, _ = self._skill_collector({}, {})
        frames = [np.full((16, 16, 3), i, np.uint8) for i in range(6)]
        collector.vision.capture = Mock(side_effect=frames)
        collector.task.save_frame = Mock()
        collector.task.operate_click = Mock()

        def detect(frame, icon):
            present = (frame is frames[1] or frame is frames[4]) and icon is ABSORB_ICON
            return ActionIconDetection(
                ActionIconState.AVAILABLE if present else ActionIconState.ABSENT,
                MatchResult(0.98 if present else 0.938, (2, 2), (4, 4)),
                reason="亮态" if present else "模板身份分过低：0.938<0.940",
            )

        collector.action_icons.detect = detect
        self.assertFalse(collector._open_skill_menu(
            (SEARCH_ICON, ABSORB_ICON), allow_group_one_recovery=True,
        ))
        self.assertIs(frames[4], collector.task.save_frame.call_args.args[1])
        self.assertIn("0.938<0.940", collector._last_skill_observations["探查"]["reason"])
        self.assertEqual("available", collector._last_skill_observations["吸收"]["state"])
        collector.task.operate_click.assert_not_called()
        self.assertEqual([], clicks)

    def capacity_hud(self, action, baseline):
        collector, clicks, _, progress = self._skill_collector(
            {action.icon.name: ActionIconState.AVAILABLE}, {})
        progress.reconcile_pending(action.name, baseline)
        del collector._read_count_window
        return collector, clicks, progress

    def test_first_absorb_capacity_requires_consistent_fractions_after_recropping(self):
        for readings, expected in (
            (("0/12",) * 3, (0, 12)),
            (("0/21",) * 3, None),
            (("0/12", "0712", "0712"), None),
        ):
            with self.subTest(readings=readings):
                collector, clicks, _, progress = self._skill_collector(
                    {ABSORB_ICON.name: ActionIconState.AVAILABLE}, {})
                del collector._read_count_window
                hud = collector.vision.capture()
                hud[886, 1526] = 255  # Top of the slash.
                hud[924, 1531] = 128  # Slot number below the counter.
                recovered = iter(readings)

                def read(frame, _name, *, relative_roi, **kwargs):
                    if relative_roi is not None:
                        self.assertEqual(ABSORB_ACTION.fixed_count_relative_roi, relative_roi)
                        return "0/12"
                    return next(recovered) if 255 in frame and 128 not in frame else "0712"

                collector.vision.ocr_text = read
                before, failure = collector._prepare_before_click(
                    ABSORB_ACTION, collector.action_icons.detect(None, ABSORB_ICON),
                    card_id="Q_sp1", map_role=CollectionMapRole.BATTLE_AREA_2,
                )
                self.assertEqual(expected, before)
                self.assertEqual(expected, progress.trusted_action_baseline("吸收"))
                self.assertEqual(expected is not None, failure is None)
                self.assertEqual([], clicks)

    def test_capacity_changes_require_consistent_full_readings_before_a_cast(self):
        role = CollectionMapRole.BATTLE_AREA_1
        for action in BATTLE_ACTIONS:
            for mode, limit in (
                ("valid", 30), ("valid", 45), ("valid", 75), ("valid", 130),
                ("bare", 75), ("disagree", 75), ("lower", 75), ("pending", 75),
            ):
                with self.subTest(action=action.name, mode=mode, limit=limit):
                    collector, clicks, progress = self.capacity_hud(action, (5, 40))
                    if mode == "pending":
                        progress.arm_action("Q_sp2", role, action.name, baseline=(5, 40))
                        progress.mark_action_clicked("Q_sp2", role, action.name)
                        progress.mark_action_local_done("Q_sp2", role, action.name, pending=True)

                    def read(_, name, **kwargs):
                        if mode == "bare":
                            return "575"
                        if mode == "disagree" and kwargs["ocr_scale"] == SKILL_OCR_FALLBACK_UPSCALE:
                            return "5/80"
                        return f"{4 if mode == 'lower' else 5 + len(clicks)}/{limit}"

                    collector.vision.ocr_text = read
                    self._with_running_search(collector)
                    result = collector._use_action(action, card_id="Q_sp1", map_role=role)
                    ok = mode == "valid"
                    self.assertEqual(ok, result.completed, result.message)
                    self.assertEqual(int(ok), len(clicks))
                    progress.load()
                    self.assertEqual(
                        (6, limit) if ok else (5, 40), progress.trusted_action_baseline(action.name)
                    )
                    self.assertEqual(int(mode == "pending"), progress.pending_count(action.name))
                    if ok:
                        self.assertTrue(
                            collector._use_action(action, card_id="Q_sp1", map_role=role).completed
                        )
                        self.assertEqual(1, len(clicks))
                    else:
                        self.assertIsNone(progress.get_action_record("Q_sp1", role, action.name))
                    if mode == "lower":
                        request = progress.state.count_reset_requests[action.name]
                        token = request["token"]
                        self.assertFalse(
                            progress.confirm_count_reset(action.name, (3, limit), token)
                        )
                        collector.task.config["次数重置确认码"] = token
                        collector.vision.ocr_text = lambda _, name, **kw: (
                            "87" if name == "探查倒计时" else f"{4 + len(clicks)}/{limit}"
                        )
                        retried = collector._use_action(action, card_id="Q_sp1", map_role=role)
                        self.assertTrue(retried.completed, retried.message)
                        progress.load()
                        self.assertEqual((5, limit), progress.trusted_action_baseline(action.name))
                        self.assertEqual(1, len(clicks))
                        self.assertFalse(
                            progress.confirm_count_reset(action.name, (4, limit), token)
                        )

        for bordered in ("7/21", "7/121", ""):
            with self.subTest(bordered=bordered):
                collector, clicks, progress = self.capacity_hud(ABSORB_ACTION, (7, 21))
                collector._count_actions_seen.add("吸收")
                raw = iter(("7/121",) * 4 + ("7/21", "7/121"))
                collector.vision.ocr_text = lambda _frame, _name, **kw: (
                    bordered if kw.get("relative_roi") is None else next(raw))
                before, failure = collector._prepare_before_click(
                    ABSORB_ACTION, collector.action_icons.detect(None, ABSORB_ICON),
                    card_id="Q_cp5", map_role=CollectionMapRole.MAIN_AREA)
                self.assertEqual((7, 21) if bordered == "7/21" else None, before)
                self.assertEqual(bordered == "7/21", failure is None)
                self.assertEqual((7, 21), progress.trusted_action_baseline("吸收"))
                self.assertIsNone(progress.get_action_record("Q_cp5", "main_area", "吸收"))
                self.assertEqual([], clicks)

    def test_input_failure_preserves_only_uncertain_skill_reservations(self):
        role = CollectionMapRole.BATTLE_AREA_2
        for case, state, expected in (
            ("changed", "settled", 1),
            ("unsent", "void", 0),
            ("uncertain", "armed", 0),
        ):
            with self.subTest(case=case):
                collector, clicks, _, progress = self._skill_collector(
                    {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE},
                    {"压制": ((0, 55), (0, 55), (1, 55))},
                )
                collector._open_skill_menu = Mock(return_value=True)
                send = collector.vision.click_client

                def dispatch(*args, **kwargs):
                    progress.load()
                    record = progress.get_action_record("Q_sp7", role, "压制")
                    self.assertEqual("armed", record["state"])
                    self.assertTrue(record["reservation"])
                    if collector.vision.click_client.call_count == 1:
                        if case == "changed":
                            raise InputTargetChanged("window changed")
                        error = RuntimeError("input failed")
                        error.input_not_dispatched = case == "unsent"
                        raise error
                    send(*args, **kwargs)

                collector.vision.click_client = Mock(side_effect=dispatch)
                if case == "changed":
                    self.assertTrue(
                        collector._use_actions(
                            (SUPPRESS_ACTION,), card_id="Q_sp7", map_role=role
                        ).completed
                    )
                else:
                    with self.assertRaisesRegex(RuntimeError, "input failed"):
                        collector._use_action(SUPPRESS_ACTION, card_id="Q_sp7", map_role=role)
                self.assertEqual(expected, len(clicks))
                progress.load()
                record = progress.get_action_record("Q_sp7", role, "压制")
                self.assertEqual(state, record["state"])
                self.assertEqual(case == "uncertain", record["reservation"])
                self.assertEqual(int(case != "unsent"), progress.effective_used("压制"))

    def test_confirmed_quota_combines_agreeing_fractions_from_distinct_scales(self):
        for last, expected in (("7/75", (7, 75)), ("8/75", None), ("7175", None)):
            collector, clicks, _ = self.capacity_hud(SUPPRESS_ACTION, (7, 75))
            raw = iter(("7175", "7175", "7/75", "7175", "7175", last, "", "", ""))
            collector.vision.ocr_text = lambda *a, **kw: next(raw)
            result = collector._read_count_window(SUPPRESS_ACTION, require_fraction=True)
            self.assertEqual(expected, result.count)
            self.assertEqual(bool(expected), result.is_stable)
            self.assertEqual([], clicks)

    def test_settlement_checks_feedback_before_accepting_a_used_icon(self):
        role = CollectionMapRole.BATTLE_AREA_2
        for action, text, outcome in (
            (ABSORB_ACTION, "周围没有可以吸收的拾取勿。", "failure"),
            (ABSORB_ACTION, "周围没有可以吸收拾取物。", "failure"),
            (SUPPRESS_ACTION, "没有可制伏的怪物。", "failure"),
            (SUPPRESS_ACTION, "已制伏地图内所有怪物。没有可制服的怪物。", "failure"),
            (SUMMON_ACTION, "无 可召集的战场怪物。", "failure"),
            (SUMMON_ACTION, "召集带奖励的战场怪物。升星天赋技能后，可获得经验值。", "success"),
            (SUPPRESS_ACTION, "召集带奖励的战场怪物。已制伏地图内所有怪物。", "success"),
            (SUPPRESS_ACTION, "已制伏地图内所有的怪物。", "success"),
        ):
            with self.subTest(action=action.name, text=text):
                collector, clicks, _, progress = self._skill_collector(
                    {action.icon.name: ActionIconState.USED}, {}
                )
                before = (4, 21)
                progress.arm_action("Q_sp2", role, action.name, baseline=before)
                progress.mark_action_clicked("Q_sp2", role, action.name)
                collector.vision.ocr_text = Mock(return_value=text)
                observed = Collector._read_action_feedback(collector, action)
                self.assertEqual(outcome, observed.outcome)
                used = collector.action_icons.detect(None, action.icon)
                count = (5, 21) if outcome == "success" else before
                collector._read_count_window = Mock(
                    return_value=CountWindowObservation(count, True)
                )
                result = collector._finish_after_click(
                    action,
                    card_id="Q_sp2",
                    map_role=role,
                    before=before,
                    detection=replace(used, state=ActionIconState.AVAILABLE),
                    post_detection=used,
                    feedback=observed,
                )
                self.assertEqual(outcome == "success", result.completed)
                progress.load()
                self.assertEqual(
                    "settled" if result.completed else "blocked",
                    progress.get_action_record("Q_sp2", role, action.name)["state"],
                )
                self.assertEqual([], clicks)

    def test_next_map_settles_an_older_reservation_only_from_a_trusted_bright_count(self):
        old, new = CollectionMapRole.BATTLE_AREA_1, CollectionMapRole.BATTLE_AREA_2
        for mode in ("settle", "reserved", "single", "used", "outlier"):
            with self.subTest(mode=mode):
                state = ActionIconState.USED if mode == "used" else ActionIconState.AVAILABLE
                collector, clicks, _, progress = self._skill_collector(
                    {ABSORB_ICON.name: state}, {}
                )
                progress.arm_action("Q_sp1", old, "吸收", baseline=(0, 21))
                progress.mark_action_local_done("Q_sp1", old, "吸收", pending=True)
                _seed_battle_supplements(progress, "Q_sp1", old)
                progress.mark_target("Q_sp1", old.value)
                self._with_running_search(collector)
                observations = {
                    "settle": [((1, 21), True), ((2, 21), True)],
                    "reserved": [((0, 21), True)],
                    "single": [(None, False)],
                    "used": [],
                    "outlier": [((1, 21), True), ((17, 21), False)],
                }[mode]
                windows = iter(observations)
                collector._read_count_window = Mock(
                    side_effect=lambda *_a, **_k: CountWindowObservation(*next(windows))
                )
                if mode == "reserved":
                    before, failure = collector._prepare_before_click(
                        ABSORB_ACTION,
                        collector.action_icons.detect(None, ABSORB_ICON),
                        card_id="Q_sp1",
                        map_role=new,
                    )
                    self.assertIsNone(failure)
                    self.assertEqual((0, 21), before)
                    self.assertTrue(progress.arm_action("Q_sp1", new, "吸收", baseline=before))
                else:
                    result = collector._use_action(ABSORB_ACTION, card_id="Q_sp1", map_role=new)
                    self.assertEqual(mode != "single", result.completed)
                progress.load()
                self.assertEqual(int(mode in {"settle", "outlier"}), len(clicks))
                if mode == "reserved":
                    self.assertEqual(2, progress.effective_used("吸收"))
                self.assertEqual(0 if mode == "settle" else 1, progress.pending_count("吸收"))
                record = progress.get_action_record("Q_sp1", new, "吸收")
                expected = {
                    "single": None,
                    "reserved": "armed",
                    "settle": "settled",
                    "used": "preexisting_used",
                    "outlier": "pending",
                }[mode]
                self.assertEqual(expected, record["state"] if record else None)
                if mode == "used":
                    collector._read_count_window.assert_not_called()
                self.assertNotIn((17, 21), progress.state.observed_counts.values())

    def test_absorb_pending_review_retry_and_late_increment(self):
        for scenario in (
            "default",
            "enabled",
            "late",
            "last",
            "unknown",
            "readonly",
            "wrong_map",
            "two_unknown",
        ):
            with self.subTest(scenario=scenario):
                baseline = 20 if scenario == "last" else 4
                collector, clicks, statuses, progress = self._skill_collector(
                    {ABSORB_ICON.name: ActionIconState.AVAILABLE}, {}
                )
                collector.task.config["未决吸收补点测试"] = scenario in {
                    "enabled",
                    "last",
                    "readonly",
                    "two_unknown",
                }
                progress.reconcile_pending("吸收", (baseline, 21))
                progress.arm_action("Q_sp1", "main_area", "吸收", baseline=(baseline, 21))
                progress.mark_action_blocked("Q_sp1", "main_area", "吸收")

                def ocr(_frame, name, **_kwargs):
                    if name == "探查倒计时":
                        return "87"
                    if scenario == "unknown":
                        return "?"
                    used = baseline + int(scenario == "late")
                    if scenario != "two_unknown":
                        used += len(clicks)
                    return f"{used}/21"

                collector.vision.ocr_text = ocr
                if scenario == "wrong_map":
                    card = CARD_BY_ID["Q_sp1"]
                    collector._collection_target = (card, card.targets[0])
                    collector.navigator.current_collection_target = lambda _: "battle_area_2"
                collector._read_count_window = Collector._read_count_window.__get__(collector)
                collector._read_action_feedback = lambda _: SkillFeedbackObservation("", None)
                result = collector._use_action(
                    ABSORB_ACTION,
                    card_id="Q_sp1",
                    map_role=CollectionMapRole.MAIN_AREA,
                    recovery_only=scenario == "readonly",
                )
                self.assertEqual(scenario in {"enabled", "late"}, result.completed, result.message)
                self.assertEqual(int(scenario in {"enabled", "two_unknown"}), len(clicks))
                if not result.completed:
                    self.assertTrue(result.review_required)
                    self.assertFalse(result.depleted)
                progress.load()
                if scenario in {"enabled", "two_unknown"}:
                    self.assertEqual(6, progress.effective_used("吸收"))
                    self.assertEqual(int(scenario == "enabled"), progress.pending_count("吸收"))
                    again = collector._use_action(
                        ABSORB_ACTION, card_id="Q_sp1", map_role=CollectionMapRole.MAIN_AREA
                    )
                    self.assertEqual(scenario == "enabled", again.completed)
                    self.assertEqual(1, len(clicks))
                if scenario != "wrong_map":
                    self.assertTrue(any(key == "吸收原始次数" for key, _ in statuses))

    def test_cross_day_resume_only_recognizes_and_clicks_unfinished_action(self):
        collector, clicks, _statuses, progress = self._skill_collector(
            {action.icon.name: ActionIconState.AVAILABLE for action in BATTLE_ACTIONS},
            {"压制": ((0, 60), (1, 60))},
        )
        role = CollectionMapRole.BATTLE_AREA_1
        for action in ("吸收", "召集"):
            progress.arm_action("Q_sp1", role, action, baseline=(0, 21))
            progress.mark_action_clicked("Q_sp1", role, action)
            progress.mark_action_local_done("Q_sp1", role, action)
        progress.now_provider = lambda: datetime(2026, 8, 12, 12, tzinfo=UTC_PLUS_8)
        progress.load()
        with patch.object(collector, "_open_skill_menu", return_value=True) as menu:
            result = collector._use_actions(BATTLE_ACTIONS, card_id="Q_sp1", map_role=role)
        menu.assert_called_once_with((SUPPRESS_ACTION.icon,), allow_group_one_recovery=True)
        self.assertTrue(result.completed)
        self.assertEqual(1, len(clicks))
        self.assertEqual({"吸收": 0, "召集": 0, "压制": 1}, progress.effective_daily_counts())
        self.assertTrue(progress.mark_target("Q_sp1", role.value))
        progress.arm_action("Q_sp2", role, "压制", baseline=(1, 60))
        progress.mark_action_clicked("Q_sp2", role, "压制")
        progress.now_provider = lambda: datetime(2026, 8, 17, 8, tzinfo=UTC_PLUS_8)
        progress.load()
        self.assertFalse(progress.weekly_action_complete("Q_sp1", role, "吸收"))
        self.assertIsNone(progress.get_action_record("Q_sp2", role, "压制"))
        self.assertEqual(0, progress.effective_used("压制"))
        archived = [
            r
            for r in progress.state.archived_action_records.values()
            if r["card_id"] == "Q_sp2" and r["action"] == "压制"
        ]
        self.assertEqual([("archived", [1, 60])], [(r["state"], r["baseline"]) for r in archived])
        self.assertFalse(archived[0]["reservation"])

    def test_summon_and_suppression_require_both_quotas_before_the_first_click(self):
        collector, _, _, _ = self._skill_collector({}, {})
        collector._open_skill_menu = Mock(return_value=True)
        collector._use_summon_and_suppress = Mock(return_value=SkillExecutionResult(
            False, press_again=True, review_required=True,
        ))
        result = collector._use_actions((SUMMON_ACTION, SUPPRESS_ACTION), card_id="Q_sp1",
                                        map_role=CollectionMapRole.BATTLE_AREA_1)
        self.assertTrue(result.review_required)
        self.assertEqual(2, collector._use_summon_and_suppress.call_count)

        role = CollectionMapRole.BATTLE_AREA_1
        for case, free, expected in (
            ("both", True, 2),
            ("late_banner", True, 2),
            ("banner_returns", False, 1),
            ("failure_after_map", False, 1),
            ("changed_count", False, 1),
            ("wrong_map", False, 1),
            ("exhausted", False, 0),
            ("unresolved", False, 0),
            ("failed_summon", False, 1),
            ("stuck_banner", False, 1),
            ("recovered", True, 1),
        ):
            with self.subTest(case=case):
                collector, clicks, _, progress = self._skill_collector(
                    {a.icon.name: ActionIconState.AVAILABLE for a in BATTLE_ACTIONS},
                    {
                        "召集": ((0, 21), (1, 21)),
                        "压制": ((21, 21),) if case == "exhausted" else ((0, 21), (0, 21), (1, 21)),
                    },
                )
                collector._open_skill_menu = Mock(return_value=True)
                card = CARD_BY_ID["Q_sp1"]
                collector._collection_target = (card, card.targets[1])
                now = 0.0
                click_times = []
                map_checks = []

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                def current_target(_):
                    if click_times:
                        map_checks.append(now - click_times[0])
                    if case in ("both", "failure_after_map"):
                        sleep(3)
                    if case == "wrong_map" or (case == "banner_returns" and len(map_checks) > 1):
                        return "other"
                    return role.value

                collector.navigator.current_collection_target = current_target
                collector.task.sleep = sleep
                if case == "unresolved":
                    progress.reconcile_pending("压制", (0, 21))
                    progress.arm_action("Q_sp1", role, "压制", baseline=(0, 21))
                count, feedback = collector._read_count_window, collector._read_action_feedback
                events = []

                def read(action, *args, **kwargs):
                    events.append(
                        ("post" if kwargs.get("allow_single") else "prepare", action.name)
                    )
                    if case == "changed_count" and action is SUPPRESS_ACTION and clicks:
                        return CountWindowObservation((1, 21), True)
                    return count(action, *args, **kwargs)

                def observe(action):
                    events.append(("feedback", action.name))
                    if case == "failed_summon" and action is SUMMON_ACTION:
                        return SkillFeedbackObservation("无可召集的战场怪物", "failure", 1.0)
                    return feedback(action)

                def banner(_frame, _name, **_kwargs):
                    elapsed = now - click_times[0]
                    if case == "failure_after_map" and map_checks:
                        return "无可召集的战场怪物"
                    if case == "banner_returns" and 6 <= elapsed < 9:
                        return "召集带奖励的战场怪物。"
                    if case == "stuck_banner" or elapsed < (10 if case == "late_banner" else 3):
                        return "召集带奖励的战场怪物。"
                    return ""

                capture = collector._capture_skill_field

                def field():
                    frame, _ = capture()
                    if (case == "recovered" and len(click_times) == 1
                        and not progress.weekly_action_complete("Q_sp1", role, "压制")
                    ):
                        collector._skill_field_generation += 1
                        _seed_action_records(progress, "Q_sp1", role.value, ("压制",))
                        return frame, True
                    return frame, False

                send = collector.vision.click_client

                def dispatch(*args, **kwargs):
                    for action in ("召集", "压制"):
                        self.assertIn(("prepare", action), events)
                    if clicks:
                        self.assertGreaterEqual(
                            now - click_times[0], 10 if case == "late_banner" else 8
                        )
                        self.assertIn(("feedback", "召集"), events)
                        self.assertIn(("post", "召集"), events)
                        self.assertEqual(
                            "settled", progress.get_action_record("Q_sp1", role, "召集")["state"]
                        )
                    click_times.append(now)
                    send(*args, **kwargs)

                collector._read_count_window = read
                collector._read_action_feedback = observe
                collector._capture_skill_field = field
                collector.vision.ocr_text = banner
                collector.vision.click_client = dispatch
                with patch("src.tasks.map_trade.collector_skills.monotonic", lambda: now):
                    result = collector._use_actions(
                        (SUMMON_ACTION, SUPPRESS_ACTION), card_id="Q_sp1", map_role=role
                    )
                self.assertEqual(free, result.completed)
                self.assertEqual(expected, len(clicks))
                progress.load()
                if case == "stuck_banner":
                    self.assertFalse(map_checks)
                    self.assertIsNone(progress.get_action_record("Q_sp1", role, "压制"))
                    self.assertTrue(result.review_required)
                if case == "late_banner":
                    self.assertGreaterEqual(map_checks[0], 10)
                if case == "banner_returns":
                    self.assertEqual(2, len(map_checks))
                    self.assertGreaterEqual(map_checks[-1], 9)
                if case == "both":
                    self.assertEqual(1, len(map_checks))
                    self.assertGreaterEqual(map_checks[0], 5)
                    self.assertLess(click_times[1] - click_times[0], 9)
                    self.assertEqual([0.08, 0.08], [click[2] for click in clicks])
                    self.assertLess(
                        events.index(("post", "召集")), events.index(("feedback", "压制"))
                    )
                    self.assertTrue(
                        collector._use_actions(
                            (SUMMON_ACTION, SUPPRESS_ACTION), card_id="Q_sp1", map_role=role
                        ).completed
                    )
                    self.assertEqual(2, len(clicks))
                    self.assertEqual(
                        [1, 1], [progress.effective_used(name) for name in ("召集", "压制")]
                    )


    def test_summon_gap_resumes_from_saved_click_after_restart_and_retreat(self):
        card, role = CARD_BY_ID["Q_sp1"], CollectionMapRole.BATTLE_AREA_1
        for age, retreat in ((2, False), (7, True), (60, False)):
            with self.subTest(age=age, retreat=retreat):
                collector, _, _, progress = self._skill_collector({}, {})
                progress.arm_action(card.card_id, role, "召集", baseline=(4, 21))
                progress.mark_action_clicked(card.card_id, role, "召集")
                progress.mark_action_local_done(
                    card.card_id, role, "召集", pending=False, observed=(5, 21)
                )
                saved_at = progress.now_provider()
                progress.load()
                now = [0.0]
                progress.now_provider = lambda: saved_at + timedelta(seconds=age + now[0])
                collector.task.sleep = lambda seconds: now.__setitem__(0, now[0] + seconds)
                collector._collection_target = (card, card.targets[1])
                collector.navigator.current_collection_target = Mock(return_value=role.value)
                collector.navigator._black_frame = collector.navigator._field_battle_visible = (
                    lambda _: False
                )
                collector._open_skill_menu = Mock(return_value=True)
                with patch("src.tasks.map_trade.collector_skills.monotonic", lambda: now[0]):
                    self.assertIsNone(
                        collector._wait_summon_settled(card.card_id, role, after_retreat=retreat)
                    )
                self.assertEqual(max(0, 8 - age), now[0])
                self.assertEqual(int(not retreat and age <= 8),
                                 collector.navigator.current_collection_target.call_count)

    def test_recovered_field_suppresses_without_map_checks_after_encounters(self):
        card, role = CARD_BY_ID["Q_sp14"], CollectionMapRole.BATTLE_AREA_2
        target = next(target for target in card.targets if target.role is role)
        for battle in (True, False):
            with self.subTest(battle=battle):
                collector, clicks, _, progress = self._skill_collector(
                    {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE}, {},
                )
                collector._collection_target = (card, target)
                collector._recovery_suppression_enabled = True
                collector.task.operate_click = Mock()
                nav = collector.navigator
                pending = [True]

                def recover(frame):
                    nav._last_field_battle_recovered = pending[0] and battle
                    if pending[0]:
                        pending[0] = False
                        return frame.copy()
                    return frame

                nav.wait_for_collection_field = recover
                nav.current_collection_target = Mock(return_value=target.key)
                nav._black_frame = nav._field_battle_visible = lambda _: False
                progress.reconcile_pending("压制", (10, 90))
                collector._read_count = Mock(return_value=(10, 90))
                collector._read_count_window = Collector._read_count_window.__get__(collector)
                progress.arm_action(card.card_id, role, "召集", baseline=(4, 21))
                progress.mark_action_clicked(card.card_id, role, "召集")
                progress.mark_action_local_done(card.card_id, role, "召集", pending=True)
                collector._wait_summon_settled = Mock(return_value=None)

                _, recovered = collector._capture_skill_field()

                self.assertTrue(recovered)
                self.assertEqual(int(not battle), nav.current_collection_target.call_count)
                self.assertEqual(int(not battle), collector._wait_summon_settled.call_count)
                collector.task.operate_click.assert_called_once_with(
                    *SKILL_GROUP_RELATIVE_POINTS[1], after_sleep=0.0,
                )
                self.assertEqual(1, len(clicks))

    def test_retreat_suppression_reconciles_interrupted_click_with_one_retry(self):
        card, role = CARD_BY_ID["Q_sp14"], CollectionMapRole.BATTLE_AREA_2
        target = next(target for target in card.targets if target.role is role)
        for outer_click in (False, True):
            for case, expected_clicks, expected_state in (
                ("retry_success", 2, "pending"), ("increment", 1, "settled"),
                ("retry_exhausted", 2, "blocked"), ("unreadable", 1, "blocked"),
                ("retry_interrupted", 2, "blocked"), ("used", 1, "pending"),
            ):
                with self.subTest(outer_click=outer_click, case=case):
                    collector, clicks, _, progress = self._skill_collector(
                        {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE}, {},
                    )
                    collector._collection_target = (card, target)
                    collector._recovery_suppression_enabled = True
                    collector.task.operate_click = Mock()
                    nav = collector.navigator
                    pending = [not outer_click]

                    def recover(frame):
                        nav._last_field_battle_recovered = pending[0]
                        if pending[0]:
                            pending[0] = False
                            return frame.copy()
                        return frame

                    nav.wait_for_collection_field = recover
                    nav.current_collection_target = Mock(return_value=target.key)
                    nav._black_frame = nav._field_battle_visible = lambda _: False
                    progress.reconcile_pending("压制", (10, 90))

                    def count(*_args, **_kwargs):
                        if clicks and case == "unreadable":
                            return None
                        return (11 if clicks and case == "increment" else 10, 90)

                    def feedback(_action):
                        if len(clicks) == 1 or case == "retry_interrupted":
                            pending[0] = True
                        if len(clicks) == 2 and case == "retry_success":
                            return SkillFeedbackObservation("已制伏地图内所有怪物", "success", 1.0)
                        return SkillFeedbackObservation("", None)

                    detect = collector.action_icons.detect
                    collector.action_icons.detect = lambda frame, icon: (
                        replace(detect(frame, icon), state=ActionIconState.USED)
                        if clicks and case == "used" else detect(frame, icon)
                    )
                    collector._read_count = count
                    collector._read_count_window = Collector._read_count_window.__get__(collector)
                    collector._read_action_feedback = feedback
                    with patch.object(collector, "_suppress_after_retreat",
                                      wraps=collector._suppress_after_retreat) as suppress:
                        result = collector._use_action(SUPPRESS_ACTION, card_id=card.card_id,
                                                       map_role=role)
                        suppress.assert_called_once()
                    record = progress.get_action_record(card.card_id, role, "压制")
                    self.assertEqual(expected_state in {"settled", "pending"}, result.completed)
                    if not result.completed:
                        self.assertTrue(result.review_required)
                    self.assertEqual(expected_clicks, len(clicks))
                    self.assertEqual(expected_state, record["state"])
                    self.assertEqual(expected_clicks == 2, bool(record.get("retry_used")))
                    self.assertFalse(collector._in_retreat_suppression)
                    nav.current_collection_target.assert_not_called()

    def test_prepared_suppression_closes_nested_retreat_results_before_repreparing(self):
        card, role = CARD_BY_ID["Q_sp14"], CollectionMapRole.BATTLE_AREA_2
        for boundary in ("prepared", "summon_wait", "capture", "final_capture"):
            for completed in (True, False):
                with self.subTest(boundary=boundary, completed=completed):
                    collector, clicks, _, progress = self._skill_collector(
                        {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE}, {},
                    )
                    frame = collector.vision.capture()
                    detection = collector.action_icons.detect(frame, SUPPRESS_ACTION.icon)
                    prepared = (detection, (10, 90), collector._skill_field_generation)

                    def retreat_result():
                        collector._skill_field_generation += 1
                        progress.arm_action(card.card_id, role, "压制", baseline=(10, 90))
                        progress.mark_action_clicked(card.card_id, role, "压制")
                        if completed:
                            progress.mark_action_local_done(card.card_id, role, "压制")
                        else:
                            progress.mark_action_blocked(card.card_id, role, "压制", "退战待核验")

                    if boundary == "prepared":
                        retreat_result()

                    def wait(*_):
                        if boundary == "summon_wait":
                            retreat_result()
                            return SkillExecutionResult(False, press_again=True)
                        return None

                    captures = []

                    def capture():
                        captures.append(True)
                        recovered = ((boundary == "capture" and len(captures) == 1)
                                     or (boundary == "final_capture" and len(captures) == 2))
                        if recovered:
                            retreat_result()
                        return frame, recovered

                    collector._recent_summon_press = Mock(return_value=0)
                    collector._wait_summon_settled = Mock(side_effect=wait)
                    collector._capture_skill_field = Mock(side_effect=capture)
                    collector._read_count_window = Mock(return_value=CountWindowObservation(
                        (10, 90), True, True,
                    ))
                    result = collector._click_prepared_action(
                        SUPPRESS_ACTION, prepared, card_id=card.card_id, map_role=role,
                    )
                    self.assertEqual(completed, result.completed)
                    self.assertEqual(not completed, result.review_required)
                    self.assertFalse(result.press_again)
                    self.assertFalse(clicks)
                    self.assertEqual(0 if boundary == "prepared" else 1,
                                     collector._wait_summon_settled.call_count)

    def test_suppression_rechecks_the_same_visit_before_one_durable_retry(self):
        card, role = CARD_BY_ID["Q_sp1"], CollectionMapRole.BATTLE_AREA_1
        for case, expected_clicks, expected_state in (
            ("swallowed", 2, "blocked"), ("retry_success", 2, "pending"),
            ("late_count", 1, "settled"), ("late_toast", 1, "pending"),
            ("no_monsters", 1, "void"), ("other_reservation", 1, "blocked"),
            ("last_charge", 1, "blocked"), ("changed_map", 1, "blocked"),
        ):
            with self.subTest(case=case):
                baseline = 79 if case == "last_charge" else 4
                collector, clicks, _, progress = self._skill_collector(
                    {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE}, {},
                )
                collector._collection_target = (card, card.targets[1])
                collector._open_skill_menu = Mock(return_value=True)
                collector.navigator.current_collection_target = lambda _: (
                    "other" if case == "changed_map" else role.value
                )
                progress.reconcile_pending("压制", (baseline, 80))
                if case == "other_reservation":
                    progress.arm_action("Q_sp2", role, "压制", baseline=(baseline, 80))
                feedback_reads = []

                def ocr(_frame, name, **_):
                    if name == "压制执行反馈":
                        return ""
                    increment = ((case == "late_count" and len(feedback_reads) >= 2)
                                 or (case == "retry_success" and len(clicks) == 2))
                    return f"{baseline + int(increment)}/80"

                def feedback(action):
                    feedback_reads.append(action.name)
                    if case == "no_monsters":
                        return SkillFeedbackObservation("没有可制伏的怪物", "failure", 1.0)
                    if case == "late_toast" and len(feedback_reads) >= 2:
                        return SkillFeedbackObservation("已制伏地图内所有怪物", "success", 1.0)
                    return SkillFeedbackObservation("", None)

                collector.vision.ocr_text = ocr
                collector._read_count_window = Collector._read_count_window.__get__(collector)
                collector._read_action_feedback = feedback
                result = collector._use_actions(
                    (SUPPRESS_ACTION,), card_id=card.card_id, map_role=role
                )
                self.assertEqual(expected_clicks, len(clicks), result.message)
                progress.load()
                record = progress.get_action_record(card.card_id, role, "压制")
                self.assertEqual(expected_state, record["state"])
                if expected_clicks == 2:
                    self.assertEqual(
                        (2, True, 1),
                        (record["attempts"], record["retry_used"], record["retry_reserve"]),
                    )
                    resumed, new_clicks, _, _ = self._skill_collector(
                        {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE},
                        {"压制": ((baseline, 80),)},
                    )
                    resumed.progress = progress
                    resumed._open_skill_menu = Mock(return_value=True)
                    resumed._use_actions((SUPPRESS_ACTION,), card_id=card.card_id, map_role=role)
                    self.assertEqual([], new_clicks)

    def test_navigation_escape_suppresses_without_map_check_and_respects_all_gates(self):
        card = CARD_BY_ID["Q_sp18"]
        sanctuary = card.targets[1]
        for case in (
            "success_on_group",
            "success_switches_group",
            "used_skips_ledger",
            "wrong_card",
            "recovery_disabled",
            "reentrant_blocked",
            "budget_exact_known",
            "budget_exact_first_hud_read",
            "unresolved_suppress",
            "pending_from_prior_card_reconciled",
            "two_slot_cap",
        ):
            with self.subTest(case=case):
                icon_state = (
                    ActionIconState.USED if case == "used_skips_ledger"
                    else ActionIconState.AVAILABLE
                )
                collector, clicks, _, progress = self._skill_collector(
                    {SUPPRESS_ACTION.icon.name: icon_state}, {},
                )
                collector._recovery_suppression_enabled = case != "recovery_disabled"
                collector._in_retreat_suppression = case == "reentrant_blocked"
                collector.task.operate_click = Mock()
                nav = collector.navigator
                nav._entered_card_id = "Q_sp1" if case == "wrong_card" else card.card_id
                nav.current_collection_target = Mock()
                nav._black_frame = nav._field_battle_visible = lambda _: False
                nav.wait_for_collection_field = lambda frame: frame

                if case == "budget_exact_known":
                    progress.reconcile_pending("压制", (18, 20))
                    count_value = (18, 20)
                elif case == "budget_exact_first_hud_read":
                    count_value = (18, 20)
                elif case == "unresolved_suppress":
                    progress.reconcile_pending("压制", (5, 20))
                    progress.arm_action("Q_sp1", CollectionMapRole.BATTLE_AREA_1, "压制",
                                        baseline=(5, 20))
                    count_value = (5, 20)
                elif case == "pending_from_prior_card_reconciled":
                    progress.reconcile_pending("压制", (10, 20))
                    progress.arm_action("Q_sp17", CollectionMapRole.BATTLE_AREA_2, "压制",
                                        baseline=(10, 20))
                    progress.mark_action_clicked("Q_sp17", CollectionMapRole.BATTLE_AREA_2, "压制")
                    progress.mark_action_local_done(
                        "Q_sp17", CollectionMapRole.BATTLE_AREA_2, "压制", pending=True,
                    )
                    count_value = (11, 20)
                else:
                    progress.reconcile_pending("压制", (10, 20))
                    count_value = (10, 20)

                if case == "two_slot_cap":
                    for index, role in enumerate(("escape_suppress_1", "escape_suppress_2")):
                        progress.arm_action(card.card_id, role, "压制",
                                            baseline=(10 + index, 20))
                        progress.mark_action_clicked(card.card_id, role, "压制")
                        progress.mark_action_local_done(
                            card.card_id, role, "压制", pending=False,
                            observed=(11 + index, 20),
                        )
                        progress.reconcile_pending("压制", (11 + index, 20))
                    count_value = (12, 20)

                base_detect = collector.action_icons.detect
                detect_calls = [0]

                def detect(frame, icon):
                    detect_calls[0] += 1
                    if case == "success_switches_group" and detect_calls[0] == 1:
                        return replace(base_detect(frame, icon), state=ActionIconState.ABSENT)
                    if clicks and icon == SUPPRESS_ACTION.icon:
                        return replace(base_detect(frame, icon), state=ActionIconState.USED)
                    return base_detect(frame, icon)

                collector.action_icons.detect = detect
                collector._read_count = Mock(
                    side_effect=lambda *_a, **_kw: (
                        (count_value[0] + 1, count_value[1]) if clicks else count_value
                    )
                )
                collector._read_count_window = Collector._read_count_window.__get__(collector)
                collector._read_action_feedback = Mock(
                    return_value=SkillFeedbackObservation("已制伏地图内所有怪物", "success", 1.0),
                )

                frame = collector.vision.capture()
                suppressed = collector._suppress_after_navigation_escape(
                    frame, card=card, completed=set(),
                    required_actions=frozenset({"吸收", "召集", "压制"}),
                )

                # 导航逃脱即时压制全程绝不打开区域地图查位置。
                nav.current_collection_target.assert_not_called()
                should_click = case in {
                    "success_on_group",
                    "success_switches_group",
                    "pending_from_prior_card_reconciled",
                }
                self.assertEqual(should_click, suppressed)
                self.assertEqual(int(should_click), len(clicks))
                if case == "success_on_group":
                    collector.task.operate_click.assert_not_called()
                if case == "success_switches_group":
                    collector.task.operate_click.assert_called_once_with(
                        *SKILL_GROUP_RELATIVE_POINTS[1], after_sleep=0.0,
                    )
                if should_click:
                    record = progress.get_action_record(card.card_id, "escape_suppress_1", "压制")
                    self.assertIsNotNone(record)
                    self.assertEqual("settled", record["state"])
                    self.assertFalse(progress.weekly_action_complete(
                        card.card_id, sanctuary.role, "压制",
                    ))
                    self.assertNotIn(
                        f"{card.card_id}|escape_suppress_1|压制", progress.state.weekly_actions,
                    )
                if case == "pending_from_prior_card_reconciled":
                    prior = progress.get_action_record(
                        "Q_sp17", CollectionMapRole.BATTLE_AREA_2, "压制",
                    )
                    self.assertEqual("settled", prior["state"])
                    self.assertEqual(0, progress.pending_count("压制"))
                if case in {
                    "budget_exact_known",
                    "budget_exact_first_hud_read",
                    "used_skips_ledger",
                }:
                    self.assertFalse(progress.state.depleted_today)
                    self.assertIsNone(
                        progress.get_action_record(card.card_id, "escape_suppress_1", "压制")
                    )
                    self.assertEqual({}, progress.state.weekly_actions)

    def test_sanctuary_summon_and_used_suppress_closes_loop_after_escape_suppress(self):
        card = CARD_BY_ID["Q_sp18"]
        role = CollectionMapRole.BATTLE_AREA_1
        collector, clicks, _, progress = self._skill_collector(
            {
                SUMMON_ACTION.icon.name: ActionIconState.AVAILABLE,
                SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE,
            },
            {},
        )
        collector._recovery_suppression_enabled = True
        collector._open_skill_menu = Mock(return_value=True)
        nav = collector.navigator
        nav._entered_card_id = card.card_id
        nav._black_frame = nav._field_battle_visible = lambda _: False
        nav.wait_for_collection_field = lambda frame: frame
        progress.reconcile_pending("压制", (10, 20))
        progress.reconcile_pending("召集", (10, 20))

        suppressed_done = [False]
        base_detect = collector.action_icons.detect

        def detect(frame, icon):
            if icon == SUPPRESS_ACTION.icon and suppressed_done[0]:
                return replace(base_detect(frame, icon), state=ActionIconState.USED)
            return base_detect(frame, icon)

        collector.action_icons.detect = detect

        def read_count(action, *_a, **_kw):
            if action is SUPPRESS_ACTION:
                return (11 if suppressed_done[0] else 10, 20)
            if action is SUMMON_ACTION:
                return (11 if len(clicks) >= 2 else 10, 20)
            return None

        collector._read_count = read_count
        collector._read_count_window = Collector._read_count_window.__get__(collector)

        def click_client(*args, **kwargs):
            clicks.append(args)
            if len(clicks) == 1:
                suppressed_done[0] = True

        collector.vision.click_client = click_client
        collector._read_action_feedback = Mock(
            side_effect=lambda action: SkillFeedbackObservation(
                "已制伏地图内所有怪物" if action is SUPPRESS_ACTION else "召集带奖励的战场怪物",
                "success",
                1.0,
            )
        )

        # 1. 导航期逃脱后先压制清怪（记在 escape_suppress_1，压制图标变 USED）。
        self.assertTrue(
            collector._suppress_after_navigation_escape(
                collector.vision.capture(), card=card, completed=set(),
                required_actions=frozenset({"吸收", "召集", "压制"}),
            )
        )
        self.assertEqual(1, len(clicks))
        self.assertEqual(1, progress.state.daily_suppressions)

        # 2. 随后正式回到圣域执行 (召集, 压制)：召集不会出新怪，压制始终 USED，
        # 仅点击召集 1 次、不重复压制、正确写入圣域周常压制且今日压制计数保持 1。
        result = collector._use_actions(
            (SUMMON_ACTION, SUPPRESS_ACTION), card_id=card.card_id, map_role=role,
        )
        self.assertTrue(result.completed, result.message)
        self.assertEqual(2, len(clicks))
        self.assertEqual(1, progress.state.daily_suppressions)
        self.assertTrue(progress.weekly_action_complete(card.card_id, role, "召集"))
        self.assertTrue(progress.weekly_action_complete(card.card_id, role, "压制"))
        self.assertEqual(
            "preexisting_used",
            progress.get_action_record(card.card_id, role, "压制")["state"],
        )

    def test_navigation_escape_suppression_single_retry_and_late_increment(self):
        card = CARD_BY_ID["Q_sp18"]
        for case, expected_clicks, expected_state in (
            ("late_increment", 1, "settled"),
            ("retry_success", 2, "pending"),
            ("retry_exhausted", 2, "blocked"),
        ):
            with self.subTest(case=case):
                collector, clicks, _, progress = self._skill_collector(
                    {SUPPRESS_ACTION.icon.name: ActionIconState.AVAILABLE}, {},
                )
                collector._recovery_suppression_enabled = True
                nav = collector.navigator
                nav._entered_card_id = card.card_id
                nav.current_collection_target = Mock()
                nav._black_frame = nav._field_battle_visible = lambda _: False
                progress.reconcile_pending("压制", (10, 20))
                interrupted = [False]

                def wait_field(frame):
                    if interrupted[0]:
                        interrupted[0] = False
                        nav._last_field_battle_recovered = True
                        return frame.copy()
                    return frame

                nav.wait_for_collection_field = wait_field

                def feedback(_action):
                    if len(clicks) == 1:
                        interrupted[0] = True
                        return SkillFeedbackObservation("", None)
                    if case == "retry_success":
                        return SkillFeedbackObservation("已制伏地图内所有怪物", "success", 1.0)
                    return SkillFeedbackObservation("", None)

                def read_count(*_a, **_kw):
                    if case == "late_increment" and len(clicks) >= 1 and not interrupted[0]:
                        return (11, 20)
                    if case == "retry_success" and len(clicks) >= 2:
                        return (11, 20)
                    return (10, 20)

                collector._read_count = read_count
                collector._read_count_window = Collector._read_count_window.__get__(collector)
                collector._read_action_feedback = feedback

                ok = collector._suppress_after_navigation_escape(
                    collector.vision.capture(), card=card, completed=set(),
                    required_actions=frozenset({"吸收", "召集", "压制"}),
                )
                nav.current_collection_target.assert_not_called()
                self.assertEqual(expected_state in {"settled", "pending"}, ok)
                self.assertEqual(expected_clicks, len(clicks))
                record = progress.get_action_record(card.card_id, "escape_suppress_1", "压制")
                self.assertEqual(expected_state, record["state"])
                self.assertEqual(expected_clicks == 2, bool(record.get("retry_used")))
                self.assertFalse(collector._in_retreat_suppression)


class CollectionProbeTest(unittest.TestCase):
    def test_scan_persists_each_visual_observation_in_its_own_weekly_file(self):
        for failed_card in (None, "Q_sp2"):
            with self.subTest(failed=failed_card), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                progress = root / "map_trade_progress.json"
                progress.write_bytes(b'{"sentinel":"collection progress"}')
                before = progress.read_bytes()
                task = BD2MapCollectionProbeTask(SimpleNamespace(scene=None), SimpleNamespace())
                task.config = {
                    **task.default_config,
                    "保存完成度截图": False,
                    "保存每张传送阵地图截图": False,
                }
                task.info_set = task.log_warning = task.log_info = task.sleep = Mock()
                task.save_frame = Mock()
                task.write_probe_text = Mock(side_effect=lambda name, *a, **kw: root / name)
                task._scan_teleport_map_pages = Mock(
                    return_value=TeleportMapScanResult(True, (), 0, 0, "done")
                )
                frame = np.zeros((1080, 1920, 3), np.uint8)
                menu = NavigationResult(True, ScreenState.CARD_MENU)
                field = NavigationResult(True, ScreenState.SANDBOX)
                nav = Mock()
                nav._open_cartridge_quick_switcher.return_value = menu
                nav.open_cartridge_quick_switcher_from_sandbox.return_value = menu
                nav.enter_probe_story_card.return_value = field
                nav._open_teleport_map_anywhere.return_value = NavigationResult(
                    True, ScreenState.AREA_MAP, map_page_mode=MapPageMode.DIRECT_TELEPORT
                )
                nav.return_teleport_map_to_sandbox.return_value = field
                audit = CollectionVisualAuditStore(root / "map_collection_visual_status.json")
                observed = []

                def locate(card_id, *, scan_steps):
                    self.assertEqual(30, scan_steps)
                    self.assertEqual(set(observed), set(audit.load()["cards"]))
                    if card_id == failed_card:
                        return None
                    observed.append(card_id)
                    card = CARD_BY_ID[card_id]
                    return ProbedStoryCard(
                        LocatedStoryCard(card, frame, _badge(card.number)), _completion()
                    )

                nav.locate_probe_story_card.side_effect = locate
                module = "src.tasks.BD2MapCollectionProbeTask"
                with (
                    patch(module + ".Vision"),
                    patch(module + ".Navigator", return_value=nav),
                    patch(
                        "src.tasks.map_trade.audit.ledger_path",
                        side_effect=lambda name: root / name,
                    ),
                ):
                    self.assertEqual(failed_card is None, task.run())
                cards = list(COLLECTABLE_CARDS) if failed_card is None else [CARD_BY_ID["Q_sp1"]]
                self.assertEqual([c.card_id for c in cards], observed)
                self.assertEqual(
                    [c.number for c in cards],
                    [c.args[0] for c in nav.return_teleport_map_to_sandbox.call_args_list],
                )
                self.assertEqual(len(cards), task._scan_teleport_map_pages.call_count)
                self.assertEqual(
                    len(cards) + int(failed_card is not None),
                    nav.locate_probe_story_card.call_count,
                )
                state = audit.load()
                self.assertEqual(set(observed), set(state["cards"]))
                self.assertEqual(failed_card is None, state["last_scan"]["completed"])
                self.assertEqual(before, progress.read_bytes())
                task.save_frame.assert_not_called()


if __name__ == "__main__":
    unittest.main()
