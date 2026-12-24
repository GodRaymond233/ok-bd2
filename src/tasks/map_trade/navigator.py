from __future__ import annotations

from time import monotonic

import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.BD2Interaction import retry_unsent_step
from src.tasks.map_trade.card_status import CardStatusDetector
from src.tasks.map_trade.models import (
    COLLECTION_TRANSIT_MAP_TITLES,
    REGISTERED_COLLECTION_CARDS,
    MapPageMode,
    NavigationResult,
    ScreenState,
    TeleportScope,
)
from src.tasks.map_trade.navigator_constants import (
    AREA_MAP_BACK_TEMPLATE,
    BARGAIN_CONFIRM_POINT,
    BARGAIN_POINT,
    CHAPTER_HOME_POINT,
    CHAPTER_HOME_TEMPLATES,
    CLASSIFY_CARD_MENU_TITLE_RELATIVE_ROI,
    CLASSIFY_COOKING_MATERIALS_RELATIVE_ROI,
    CLASSIFY_COOKING_TITLE_RELATIVE_ROI,
    CLASSIFY_LOADING_RELATIVE_ROI,
    CLASSIFY_SHOP_TABS_RELATIVE_ROI,
    CLASSIFY_SHOP_TITLE_RELATIVE_ROI,
    FIELD_EXTRA_KEYCAP_TEMPLATES,
    FIELD_KEYCAP_TEMPLATES,
    GAME_DISCONNECT_DIALOG_RELATIVE_ROI,
    GAME_DISCONNECT_KEYWORD_GROUPS,
    GAME_TITLE_BRAND_KEYWORDS,
    GAME_TITLE_SCREEN_RELATIVE_ROI,
    GAME_TITLE_STATUS_KEYWORDS,
    LOADING_TEMPLATE,
    MERCHANT_CLICK_LOCATION_TEMPLATE,
    PROBE_QUICK_SWITCH_SCROLL_STEPS,
    Q_SP6_BARGAIN_CLICK_DELAY,
    QUICK_SWITCH_BACK_TEMPLATE,
    RETURN_HOME_TIMEOUT,
    SANDBOX_LARGE_MAP_FOOTER_OCR_RELATIVE_ROI,
    SANDBOX_LARGE_MAP_LEFT_TEMPLATE,
    SANDBOX_LARGE_MAP_RIGHT_TEMPLATE,
    SANDBOX_NAVIGATION_PAGE_KEYWORDS,
    SANDBOX_SKILL_GROUP_PIXEL_SCORE,
    SANDBOX_SKILL_GROUP_TEMPLATE_SCORE,
    SANDBOX_SKILL_SLOT_1_CENTER_ROI,
    SANDBOX_SKILL_SLOT_1_SELECTED_TEMPLATE,
    SANDBOX_SKILL_SLOT_1_UNSELECTED_TEMPLATE,
    SANDBOX_SKILL_SLOT_2_CENTER_ROI,
    SANDBOX_SKILL_SLOT_2_SELECTED_TEMPLATE,
    SANDBOX_SKILL_SLOT_2_UNSELECTED_TEMPLATE,
    SANDBOX_SKILL_STATE_TEMPLATES,
    SANDBOX_TEMPLATES,
    SHOP_CLOSE_CLICK_INTERVAL,
    SHOP_CLOSE_CLICK_RETRIES,
    SHOP_PAGE_OCR_KEYWORDS,
    STORY_BADGE_ENCODED_MIN_MARGIN,
    STORY_BADGE_ENCODED_PIXEL_SCORE,
    STORY_BADGE_ENCODED_TEMPLATE_SCORE,
    STORY_BADGE_ENCODED_ZNCC_SCORE,
    STORY_BADGE_MIN_MARGIN,
    STORY_BADGE_TEMPLATE_SCORE,
    TELEPORT_MAP_BACKWARD_TEMPLATE,
    TELEPORT_MAP_DIRECT_HEADER_TEMPLATES,
    TELEPORT_MAP_FORWARD_TEMPLATE,
    TELEPORT_MAP_GENERATE_HEADER_TEMPLATE,
    TELEPORT_MAP_HEADER_OCR_RELATIVE_ROI,
    TELEPORT_MAP_RETURN_RELATIVE_POINT,
    TELEPORT_MAP_TITLE_OCR_RELATIVE_ROI,
    TRADE_MERCHANT_OPTIONS_REGION,
    TRADE_MERCHANT_TALENTS_REGION,
    LocatedStoryCard,
    MapPageDetection,
    ProbedStoryCard,
    StoryBadgeCandidate,
    StoryBadgeDetection,
)
from src.tasks.map_trade.navigator_sandbox import SandboxNavigationMixin
from src.tasks.map_trade.navigator_story import StoryCardNavigationMixin
from src.tasks.map_trade.navigator_trade import TradeNavigationMixin
from src.tasks.map_trade.vision import Vision, normalize_text
from src.utils.home_confirmation import HOME_DIMMED_P95_THRESHOLD_DEFAULT, read_home_signals
from src.utils.ocr_utils import ocr_box_pixel_center
from src.utils.user_action_hint import report_user_action

__all__ = [
    "BARGAIN_CONFIRM_POINT",
    "BARGAIN_POINT",
    "LocatedStoryCard",
    "MERCHANT_CLICK_LOCATION_TEMPLATE",
    "PROBE_QUICK_SWITCH_SCROLL_STEPS",
    "ProbedStoryCard",
    "Q_SP6_BARGAIN_CLICK_DELAY",
    "SANDBOX_SKILL_GROUP_PIXEL_SCORE",
    "SANDBOX_SKILL_GROUP_TEMPLATE_SCORE",
    "SANDBOX_SKILL_SLOT_1_CENTER_ROI",
    "SANDBOX_SKILL_SLOT_1_SELECTED_TEMPLATE",
    "SANDBOX_SKILL_SLOT_1_UNSELECTED_TEMPLATE",
    "SANDBOX_SKILL_SLOT_2_CENTER_ROI",
    "SANDBOX_SKILL_SLOT_2_SELECTED_TEMPLATE",
    "SANDBOX_SKILL_SLOT_2_UNSELECTED_TEMPLATE",
    "SANDBOX_SKILL_STATE_TEMPLATES",
    "STORY_BADGE_ENCODED_MIN_MARGIN",
    "STORY_BADGE_ENCODED_PIXEL_SCORE",
    "STORY_BADGE_ENCODED_TEMPLATE_SCORE",
    "STORY_BADGE_ENCODED_ZNCC_SCORE",
    "STORY_BADGE_MIN_MARGIN",
    "STORY_BADGE_TEMPLATE_SCORE",
    "StoryBadgeCandidate",
    "StoryBadgeDetection",
    "TELEPORT_MAP_BACKWARD_TEMPLATE",
    "TELEPORT_MAP_FORWARD_TEMPLATE",
    "TELEPORT_MAP_RETURN_RELATIVE_POINT",
    "TELEPORT_MAP_TITLE_OCR_RELATIVE_ROI",
]




class Navigator(StoryCardNavigationMixin, SandboxNavigationMixin, TradeNavigationMixin):
    def __init__(self, task, vision: Vision) -> None:
        self.task = task
        self.vision = vision
        self.card_status = CardStatusDetector(vision)
        self._navigation_failure = ""
        self._teleport_skill_origin = None
        self._navigation_menu_open = False
        self._event_badge_bindings = {}
        self._event_binding_conflicts = set()
        self._event_scan_calibration = {}
        self._event_calibration_conflict = False

    def _map_page_template_signal(
        self,
        frame: np.ndarray,
        spec,
    ) -> tuple[bool, str]:
        result = self.vision.match(frame, spec)
        passed = self.vision.passes(result, spec)
        return passed, (
            f"{spec.name}={'pass' if passed else 'miss'}"
            f"(m={result.score:.3f},p={result.pixel_score:.3f},z={result.zncc_score:.3f})"
        )

    @staticmethod
    def _known_story_map_title_in_text(normalized_text: str) -> bool:
        return any(
            normalize_text(title) in normalized_text
            for card in REGISTERED_COLLECTION_CARDS
            for target in card.targets
            for title in target.titles
        ) or any(title in normalized_text for title in COLLECTION_TRANSIT_MAP_TITLES) or (
            normalized_text.startswith("安全")
            and any(word in normalized_text for word in ("旅馆", "救护站"))
        )

    def _detect_map_page_mode(self, frame: np.ndarray) -> MapPageDetection:
        """Identify the three visually distinct map pages from one frame."""

        try:
            header_text = self.vision.simplify(
                self.vision.ocr_text(
                    frame,
                    "地图页面左上标题",
                    relative_roi=TELEPORT_MAP_HEADER_OCR_RELATIVE_ROI,
                )
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self._status("地图页面左上标题 OCR错误", str(exc))
            return MapPageDetection(MapPageMode.UNKNOWN)

        normalized_header = normalize_text(header_text)
        evidence: list[str] = []
        mode = MapPageMode.UNKNOWN
        footer_text = ""
        scope = TeleportScope.UNKNOWN
        if normalize_text("移动魔法阵") in normalized_header:
            direct_signals = [
                self._map_page_template_signal(frame, spec)
                for spec in TELEPORT_MAP_DIRECT_HEADER_TEMPLATES
            ]
            direct = any(passed for passed, _ in direct_signals)
            generated, generated_evidence = self._map_page_template_signal(
                frame,
                TELEPORT_MAP_GENERATE_HEADER_TEMPLATE,
            )
            left, left_evidence = self._map_page_template_signal(
                frame,
                TELEPORT_MAP_FORWARD_TEMPLATE,
            )
            right, right_evidence = self._map_page_template_signal(
                frame,
                TELEPORT_MAP_BACKWARD_TEMPLATE,
            )
            evidence.extend(
                (*(detail for _, detail in direct_signals),
                 generated_evidence, left_evidence, right_evidence)
            )
            has_legend = normalize_text("传说") in normalized_header
            local_grade = any(grade in normalized_header for grade in (
                "初级", "新手", "进阶", "高手", "达人",
            ))
            has_grade = has_legend or local_grade
            has_teleport_structure = left or right
            if (direct or generated) and not has_teleport_structure:
                footer_text = self.vision.simplify(
                    self.vision.ocr_text(
                        frame,
                        "传送阵页面底部标签",
                        relative_roi=TELEPORT_MAP_TITLE_OCR_RELATIVE_ROI,
                    )
                )
                label = normalize_text(footer_text)
                has_teleport_structure = (
                    ("战斗" in label or "安全" in label)
                    and self._known_story_map_title_in_text(label)
                )
                evidence.append(f"页面标签={footer_text or '-'}")
            if direct and not generated and not has_grade and has_teleport_structure:
                mode = MapPageMode.DIRECT_TELEPORT
                scope = TeleportScope.CURRENT_CARTRIDGE
            elif generated and not direct and has_teleport_structure:
                mode = MapPageMode.GENERATE_TELEPORT
                scope = (
                    TeleportScope.CURRENT_CARTRIDGE if has_legend and not local_grade
                    else TeleportScope.CURRENT_MAP if local_grade and not has_legend
                    else TeleportScope.UNKNOWN
                )
        else:
            known_header = (
                self._known_story_map_title_in_text(normalized_header)
                or normalized_header.startswith(("战斗", "安全"))
            )
            footer_text = self.vision.simplify(
                self.vision.ocr_text(
                    frame,
                    "箱庭大地图底部控件",
                    relative_roi=SANDBOX_LARGE_MAP_FOOTER_OCR_RELATIVE_ROI,
                )
            )
            normalized_footer = normalize_text(footer_text)
            keyword_hits = sum(
                normalize_text(keyword) in normalized_footer
                for keyword in SANDBOX_NAVIGATION_PAGE_KEYWORDS
            )
            evidence.append(f"箱庭大地图关键词={keyword_hits}/3")
            if keyword_hits >= 2 and (
                known_header
                or (normalized_header in {"", "普通", "困难", "极难"} and keyword_hits == 3)
            ):
                left, left_evidence = self._map_page_template_signal(
                    frame,
                    SANDBOX_LARGE_MAP_LEFT_TEMPLATE,
                )
                right, right_evidence = self._map_page_template_signal(
                    frame,
                    SANDBOX_LARGE_MAP_RIGHT_TEMPLATE,
                )
                evidence.extend((left_evidence, right_evidence))
                back = False
                if not known_header and not (left or right):
                    back, back_evidence = self._map_page_template_signal(
                        frame, AREA_MAP_BACK_TEMPLATE,
                    )
                    evidence.append(back_evidence)
                # 标题漏读时仍须完整底栏和地图控件，识别页面不代表确认了目标地图。
                if left or right or back or (known_header and keyword_hits == 3):
                    mode = MapPageMode.SANDBOX_LARGE_MAP

        self._status(
            "地图页面模式",
            (
                f"mode={mode.value}; scope={scope.value}; header={header_text or '-'}; "
                f"footer={footer_text or '-'}; {'; '.join(evidence) or 'no-evidence'}"
            ),
        )
        return MapPageDetection(
            mode,
            header_text=header_text,
            footer_text=footer_text,
            evidence=tuple(evidence),
            teleport_scope=scope,
        )

    def classify(self, frame=None) -> ScreenState:
        """Classify shared map states without trade- or PVP-specific templates.

        @param frame Optional image frame; captures a fresh frame when None.
        @returns Detected ScreenState for shared navigation contexts.
        """

        # 确认信号隔离边界：剧情卡带箱庭、跑商商人场景与 PVP 箱庭相互独立；
        # 商人模板严禁进入通用 classify，避免跑商交互菜单污染剧情箱庭或通用导航判断。
        started = monotonic()
        state = self._classify_frame(frame)
        self._status("界面分类耗时", f"{monotonic() - started:.3f}s")
        return state

    def _classify_frame(self, frame) -> ScreenState:
        frame = self.vision.capture() if frame is None else frame
        if self._home_confirmation_signals(frame)[0]:
            return ScreenState.HOME
        if self.vision.match(frame, LOADING_TEMPLATE).score >= self.vision.threshold_for(
            LOADING_TEMPLATE
        ):
            return ScreenState.LOADING
        sandbox_signals = []
        is_sandbox_confirmed = False
        for spec in SANDBOX_TEMPLATES:
            result = self.vision.match(frame, spec)
            passed = self.vision.passes(result, spec)
            is_sandbox_confirmed = is_sandbox_confirmed or passed
            sandbox_signals.append(
                f"{spec.name}={'pass' if passed else 'miss'}"
                f"(m={result.score:.3f},p={result.pixel_score:.3f},"
                f"z={result.zncc_score:.3f})"
            )
        if not is_sandbox_confirmed:
            is_sandbox_confirmed = all(
                self.vision.passes(self.vision.match(frame, spec), spec)
                for spec in FIELD_KEYCAP_TEMPLATES
            )
            sandbox_signals.append(f"按键CH={'pass' if is_sandbox_confirmed else 'miss'}")
        if not is_sandbox_confirmed:
            is_sandbox_confirmed = all(
                self.vision.passes(self.vision.match(frame, spec), spec)
                for spec in FIELD_EXTRA_KEYCAP_TEMPLATES
            )
            sandbox_signals.append(f"按键MQ={'pass' if is_sandbox_confirmed else 'miss'}")
        self._status("箱庭确认信号", "; ".join(sandbox_signals))
        if is_sandbox_confirmed:
            return ScreenState.SANDBOX

        loading_text = normalize_text(
            self.vision.simplify(
                self.vision.ocr_text(
                    frame,
                    "界面分类加载",
                    relative_roi=CLASSIFY_LOADING_RELATIVE_ROI,
                )
            )
        )
        if "browndust" in loading_text:
            return ScreenState.LOADING
        shop_text = normalize_text(
            self.vision.simplify(
                self.vision.ocr_text(
                    frame,
                    "界面分类商店页",
                    relative_roi=CLASSIFY_SHOP_TABS_RELATIVE_ROI,
                )
                + " "
                + self.vision.ocr_text(
                    frame,
                    "界面分类商店标题",
                    relative_roi=CLASSIFY_SHOP_TITLE_RELATIVE_ROI,
                )
            )
        )
        if self._shop_page_text(shop_text):
            return ScreenState.SHOP
        map_page = self._detect_map_page_mode(frame)
        if map_page.mode.is_teleport_map:
            return ScreenState.AREA_MAP
        if map_page.mode == MapPageMode.SANDBOX_LARGE_MAP:
            return ScreenState.SANDBOX_MAP
        if self._card_menu_visible(frame):
            return ScreenState.CARD_MENU
        cooking_text = normalize_text(
            self.vision.simplify(
                self.vision.ocr_text(
                    frame,
                    "界面分类料理标题",
                    relative_roi=CLASSIFY_COOKING_TITLE_RELATIVE_ROI,
                )
                + " "
                + self.vision.ocr_text(
                    frame,
                    "界面分类料理材料",
                    relative_roi=CLASSIFY_COOKING_MATERIALS_RELATIVE_ROI,
                )
            )
        )
        if "所需材料" in cooking_text and "料理" in cooking_text:
            return ScreenState.COOKING
        return ScreenState.UNKNOWN

    def classify_trade(self, frame=None) -> ScreenState:
        """Classify trade-only merchant context before falling back to shared states.

        @param frame Optional image frame; captures a fresh frame when None.
        @returns MERCHANT_DIALOG for trade merchant menus, otherwise the shared ScreenState.
        """

        # 跑商专用入口：只在此显式流程中识别商人交互菜单与技能卡，
        # 未命中后再回落到通用 classify，严禁反向把商人信号放进共享分类器。
        started = monotonic()
        state = self._classify_trade_frame(frame)
        self._status("跑商界面分类耗时", f"{monotonic() - started:.3f}s")
        return state

    def _classify_trade_frame(self, frame) -> ScreenState:
        frame = self.vision.capture() if frame is None else frame
        if self._home_confirmation_signals(frame)[0]:
            return ScreenState.HOME

        # 交互菜单也含仓库标题，直接落回共享分类会被商店分支命中；
        # 须先用同帧交互选项与技能卡确认商人身份。
        options_passed, _ = self._ocr_keywords_in_frame(
            frame,
            ("对话", "商店"),
            "跑商商人交互选项",
            relative_roi=TRADE_MERCHANT_OPTIONS_REGION,
        )
        if options_passed:
            talents_passed, _ = self._ocr_keywords_in_frame(
                frame,
                ("天赋技能", "选择"),
                "跑商商人天赋技能",
                relative_roi=TRADE_MERCHANT_TALENTS_REGION,
            )
            if talents_passed:
                return ScreenState.MERCHANT_DIALOG
        return self.classify(frame)

    def _card_menu_visible(self, frame: np.ndarray) -> bool:
        """Identify the cartridge selection menu without borrowing sandbox or merchant signals."""
        card_text = normalize_text(
            self.vision.simplify(
                self.vision.ocr_text(
                    frame,
                    "界面分类卡带标题",
                    relative_roi=CLASSIFY_CARD_MENU_TITLE_RELATIVE_ROI,
                )
            )
        )
        if "游戏卡珍藏" in card_text:
            return True
        layout = self._observe_layout(frame)
        return bool(layout and layout.selected)

    @staticmethod
    def _shop_page_text(text: str) -> bool:
        """Judge the discount shop page from one frame's normalized OCR text."""
        return all(keyword in text for keyword in SHOP_PAGE_OCR_KEYWORDS) or (
            "购买" in text and "出售" in text
        )

    def wait_state(self, wanted: set[ScreenState], timeout: float) -> ScreenState:
        """Poll ``classify`` until one of ``wanted`` screen states appears or timeout expires.

        @param wanted Acceptable ScreenState values.
        @param timeout Maximum wait duration in seconds.
        @returns First matched ScreenState, or the last observed state on timeout.
        """
        end_at = monotonic() + max(0.0, timeout)
        last = ScreenState.UNKNOWN
        while monotonic() <= end_at:
            last = self.classify()
            self._status("导航状态", last.value)
            if last in wanted:
                return last
            self.task.sleep(0.5)
        return last

    def _loading_timeout(self) -> float:
        return max(10.0, float(self.task.config.get("加载页面等待秒数", 45.0)))

    def _click_chapter_home_button(self, after_sleep: float = 0.0) -> bool:
        """Click the chapter home button, template-first with a calibrated fallback."""

        return retry_unsent_step(self.task, self._click_chapter_home_button_once, after_sleep)

    def _click_chapter_home_button_once(self, after_sleep: float = 0.0) -> bool:

        for attempt in range(1, SHOP_CLOSE_CLICK_RETRIES + 1):
            frame = self.vision.capture()
            for spec in CHAPTER_HOME_TEMPLATES:
                result = self.vision.match(frame, spec)
                passed = self.vision.passes(result, spec)
                self._status(
                    spec.name,
                    (
                        f"{'pass' if passed else 'miss'}; "
                        f"match={result.score:.3f}; pixel={result.pixel_score:.3f}; "
                        f"zncc={result.zncc_score:.3f}"
                    ),
                )
                if passed:
                    self._status(
                        "箱庭主页按钮",
                        f"center=({result.center[0]},{result.center[1]})",
                    )
                    self.vision.click_client(
                        result.center,
                        frame.shape,
                        after_sleep=after_sleep,
                    )
                    return True
            if attempt < SHOP_CLOSE_CLICK_RETRIES:
                self.task.sleep(SHOP_CLOSE_CLICK_INTERVAL)
        state = self.classify(frame)
        if state == ScreenState.HOME:
            return True
        if state != ScreenState.SANDBOX:
            self._status("箱庭主页按钮", "当前帧未确认箱庭，等待重新定位")
            return False
        self._status("箱庭主页按钮", "当前帧已确认箱庭，使用标定主页按钮")
        self.task.operate_click(*CHAPTER_HOME_POINT, after_sleep=after_sleep)
        return True

    def return_home(self) -> NavigationResult:
        """Navigate safely back to HOME from supported shared screens.

        @returns NavigationResult indicating whether HOME was confirmed.
        """
        battle_recovered = False
        state = self.classify()
        if state == ScreenState.HOME:
            return NavigationResult(True, state)
        if state == ScreenState.CARD_MENU:
            if not self._wait_for_quick_switch_page():
                return NavigationResult(False, state, "返回前未确认快速切换卡带页面")
            frame = self.vision.capture()
            back = self.vision.match(frame, QUICK_SWITCH_BACK_TEMPLATE)
            if not self.vision.passes(back, QUICK_SWITCH_BACK_TEMPLATE):
                return NavigationResult(False, state, "快速切换卡带页返回按钮未识别")
            self._status("快速切换页返回按钮", f"center={back.center}; match={back.score:.3f}")
            self.vision.click_client(back.center, frame.shape, after_sleep=0.5)
            state = self.wait_state({ScreenState.HOME, ScreenState.SANDBOX}, RETURN_HOME_TIMEOUT)
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
            if state != ScreenState.SANDBOX:
                return NavigationResult(False, state, "退出快速切换卡带页后未确认箱庭或主页")
        if state == ScreenState.SHOP:
            return self._return_home_from_discount_shop()
        if state in {ScreenState.AREA_MAP, ScreenState.SANDBOX_MAP}:
            expected_modes = (
                {
                    MapPageMode.DIRECT_TELEPORT,
                    MapPageMode.GENERATE_TELEPORT,
                }
                if state == ScreenState.AREA_MAP
                else {MapPageMode.SANDBOX_LARGE_MAP}
            )
            closed = self._close_confirmed_map_page(
                expected_modes,
                timeout=self._loading_timeout(),
            )
            if not closed.success:
                return NavigationResult(
                    False,
                    closed.state,
                    f"返回主页前关闭地图页面失败：{closed.message}",
                    map_page_mode=closed.map_page_mode,
                )
            state = ScreenState.SANDBOX
        if state == ScreenState.LOADING:
            state = self.wait_state(
                {ScreenState.HOME, ScreenState.SANDBOX},
                self._loading_timeout(),
            )
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
        if state == ScreenState.UNKNOWN and self._recover_return_home_battle():
            battle_recovered = True
            state = self.classify()
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
        if state != ScreenState.SANDBOX:
            if state == ScreenState.UNKNOWN:
                detector = getattr(self, "_detect_game_session_interruption", None)
                if callable(detector):
                    interrupted = detector(self.vision.capture())
                    if interrupted is not None:
                        _kind, reason = interrupted
                        report_user_action(self.task, reason)
                        return NavigationResult(False, state, reason, retryable=False)
            return NavigationResult(
                False,
                state,
                "当前页面没有已确认的安全返回路径；如在设置页，请退出设置并回到主页或剧情箱庭后重试",
            )

        if self._click_chapter_home_button() is False:
            return NavigationResult(False, state, "未确认箱庭主页按钮，未执行返回点击")
        if self._wait_for_cartridge_home(
            timeout=RETURN_HOME_TIMEOUT,
        ):
            return NavigationResult(True, ScreenState.HOME, "已从箱庭返回主页")
        if not battle_recovered and self._recover_return_home_battle():
            state = self.classify()
            if state == ScreenState.HOME:
                return NavigationResult(True, state)
            if state == ScreenState.SANDBOX and self._click_chapter_home_button() is not False:
                if self._wait_for_cartridge_home(timeout=RETURN_HOME_TIMEOUT):
                    return NavigationResult(True, ScreenState.HOME, "遭遇战恢复后已从箱庭返回主页")
        return NavigationResult(
            False,
            self.classify(),
            "点击箱庭主页按钮后未在10秒内确认主页",
        )

    def _recover_return_home_battle(self) -> bool:
        # A house click can race the encounter loading screen before TURN appears.
        for sample in range(5):
            frame = self.vision.capture()
            if self._field_battle_visible(frame):
                self.wait_for_collection_field(frame)
                return True
            if self._leave_walk_battle_result(frame):
                self.wait_for_collection_field()
                return True
            if sample < 4:
                self.task.sleep(0.5)
        return False

    def _wait_for_cartridge_home(self, timeout: float = 10.0, interval: float = 0.35) -> bool:
        return self.task.prepare_home(
            "跑商/跑图主页", interval=interval, timeout=timeout, recover=False,
        )

    def _home_confirmation_signals(self, frame):
        threshold = float(self.task.config.get("主页压暗阈值", HOME_DIMMED_P95_THRESHOLD_DEFAULT))
        return read_home_signals(frame, self.vision, threshold, "跑图跑商主页", self._status)

    def _wait_for_ocr_keywords(
        self,
        keywords: tuple[str, ...],
        timeout: float,
        name: str,
        interval: float = 0.5,
        relative_roi: tuple[float, float, float, float] | None = None,
    ) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while monotonic() <= end_at:
            frame = self.vision.capture()
            matched, text = self._ocr_keywords_in_frame(
                frame,
                keywords,
                name,
                relative_roi=relative_roi,
            )
            last_text = text or last_text
            if matched:
                return True
            self.task.sleep(interval)
        self.task.log_warning(f"跑商：{name} OCR确认超时，OCR={last_text or '-'}。")
        return False

    def _ocr_keywords_in_frame(
        self,
        frame: np.ndarray,
        keywords: tuple[str, ...],
        name: str,
        relative_roi: tuple[float, float, float, float] | None = None,
    ) -> tuple[bool, str]:
        required = tuple(normalize_text(self.vision.simplify(value)) for value in keywords)
        if relative_roi is None:
            text = self.vision.ocr_text(frame, name)
        else:
            text = self.vision.ocr_text(
                frame,
                name,
                relative_roi=relative_roi,
            )
        normalized = normalize_text(self.vision.simplify(text))
        matched = sum(value in normalized for value in required)
        self._status(f"{name} OCR命中", f"{matched}/{len(required)}")
        return matched == len(required), text

    @staticmethod
    def _ocr_box_center(box) -> tuple[int, int] | None:
        return ocr_box_pixel_center(box, require_positive_size=True)

    def _status(self, key: str, value) -> None:
        try:
            self.task.info_set(key, value)
        except AttributeError:
            pass

    @staticmethod
    def _is_disconnect_dialog_text(normalized_text: str) -> bool:
        if not normalized_text:
            return False
        return any(
            all(keyword in normalized_text for keyword in group)
            for group in GAME_DISCONNECT_KEYWORD_GROUPS
        )

    @staticmethod
    def _is_title_screen_text(normalized_text: str) -> bool:
        if not normalized_text:
            return False
        compact = normalized_text.lower().replace("0", "o")
        if "touchtostart" in compact:
            return True
        has_brand = any(keyword in compact for keyword in GAME_TITLE_BRAND_KEYWORDS)
        if not has_brand:
            return False
        if any(keyword in compact for keyword in GAME_TITLE_STATUS_KEYWORDS):
            return True
        return "touch" in compact and "start" in compact

    def _safe_region_ocr(
        self,
        frame: np.ndarray | None,
        name: str,
        relative_roi: tuple[float, float, float, float],
    ) -> tuple[str, str]:
        if frame is None:
            return "", ""
        ocr_text = getattr(self.vision, "ocr_text", None)
        if not callable(ocr_text):
            return "", ""
        try:
            raw = ocr_text(frame, name, relative_roi=relative_roi)
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return "", ""
        if not isinstance(raw, str) or not raw.strip():
            return "", ""
        simplify = getattr(self.vision, "simplify", None)
        simplified = simplify(raw) if callable(simplify) else raw
        if not isinstance(simplified, str):
            simplified = raw
        return raw.strip(), normalize_text(simplified)

    def _detect_game_disconnect_dialog(self, frame: np.ndarray | None) -> str | None:
        raw, normalized = self._safe_region_ocr(
            frame,
            "游戏断线弹窗",
            GAME_DISCONNECT_DIALOG_RELATIVE_ROI,
        )
        if not self._is_disconnect_dialog_text(normalized):
            return None
        self._status("游戏连接中断", raw)
        return "游戏与服务器断开连接，需重新登录回到主页后重试"

    def _detect_game_session_interruption(
        self,
        frame: np.ndarray | None,
    ) -> tuple[str, str] | None:
        disconnect_reason = self._detect_game_disconnect_dialog(frame)
        if disconnect_reason is not None:
            return "disconnect", disconnect_reason
        raw, normalized = self._safe_region_ocr(
            frame,
            "游戏启动标题页",
            GAME_TITLE_SCREEN_RELATIVE_ROI,
        )
        if self._is_title_screen_text(normalized):
            self._status("游戏连接中断", f"已退回标题页：{raw}")
            return (
                "title_screen",
                "游戏已退回启动/登录标题页，无法继续当前任务，"
                "请等待自动登录或手动回到主页后重试",
            )
        return None
