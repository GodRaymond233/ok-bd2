from __future__ import annotations

import re
from time import monotonic

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.BD2Interaction import InputTargetChanged, retry_unsent_step
from src.tasks.BaseBD2Task import (
    RECENT_CARTRIDGE_SPECIAL_PAGE_SECONDS,
    CartridgeSpecialPageResult,
)
from src.tasks.map_trade.action_icons import (
    ACTION_SLOT_RELATIVE_ROIS,
    SANDBOX_TELEPORT_ICON,
    ActionIconDetection,
    ActionIconDetector,
    ActionIconState,
)
from src.tasks.map_trade.models import (
    CARD_BY_ID,
    COLLECTION_CIRCLE_APPROACHES,
    COLLECTION_TRANSIT_MAP_TITLES,
    EVENT_WALK_EDGES,
    REGISTERED_COLLECTION_CARDS,
    RESTART_NAV_ENTRIES,
    RESUMING_WALK_CARD_IDS,
    RESUMING_WALK_TIMEOUT,
    TOWN_NAV_ENTRIES,
    WALK_LABEL_EDGES,
    WALKED_EVENT_CARD_IDS,
    CardSpec,
    CollectionMapRole,
    CollectionMapTarget,
    MapPageMode,
    MatchResult,
    NavigationResult,
    ScreenState,
    TeleportScope,
    TemplateSpec,
)
from src.tasks.map_trade.navigator_constants import (
    AREA_MAP_BACK_TEMPLATE,
    AREA_MAP_CHANGE_INTERVAL,
    AREA_MAP_CHANGE_TIMEOUT,
    AREA_MAP_CLICK_SETTLE_SECONDS,
    AREA_MAP_EXIT_ICON_OFFSETS,
    AREA_MAP_EXIT_LABEL_RELATIVE_ROI,
    AREA_MAP_TELEPORT_BRIGHT_MAXIMUM_SPREAD,
    AREA_MAP_TELEPORT_BRIGHT_MINIMUM_GRAY,
    AREA_MAP_TELEPORT_BRIGHT_NEUTRAL_RATIO,
    AREA_MAP_TELEPORT_BRIGHT_RADIUS_RATIO,
    AREA_MAP_TELEPORT_CLUSTER_RADIUS,
    AREA_MAP_TELEPORT_PURPLE_MIN_CHANNEL_GAP,
    AREA_MAP_TELEPORT_PURPLE_MIN_RATIO,
    AUTO_MOVE_CANCEL_ATTEMPTS,
    AUTO_MOVE_CANCEL_REFERENCE_POINT,
    AUTO_MOVE_IDLE_READS,
    FIELD_HUD_CONFIRMATION_GRACE_SECONDS,
    FIELD_MAP_CLOSE_TIMEOUT,
    GAME_SESSION_INTERRUPTED_STABLE_HITS,
    HAND_TEMPLATE,
    HUNTING_GROUND_NAV_ENTRY,
    MAP_PAGE_MODE_STABLE_HITS,
    MERCHANT_NAV_CONFIRM_OCR_ROI,
    MERCHANT_NAV_GUIDE_TEMPLATE,
    MERCHANT_NAV_GUIDE_TIMEOUT,
    MERCHANT_NAV_MENU_OCR_INTERVAL,
    MERCHANT_NAV_MENU_OCR_ROI,
    MERCHANT_NAV_MENU_OCR_TIMEOUT,
    MERCHANT_NAV_OUTCOME_TIMEOUT,
    MERCHANT_NAV_TOAST_OCR_ROI,
    MERCHANT_NAV_UNREACHABLE_KEYWORD,
    MERCHANT_TRAVEL_DIALOG_KEYWORDS,
    MERCHANT_TRAVEL_DIALOG_OCR_ROI,
    MINIMAP_CENTER_REFERENCE,
    MINIMAP_LARGE_TEMPLATE,
    MINIMAP_SHRINK_ATTEMPTS,
    MINIMAP_SMALL_TEMPLATE,
    OVERLAP_ARROW_TEMPLATE,
    SANDBOX_INTERACTION_PROBE_INTERVAL,
    SANDBOX_INTERACTION_PROBE_TIMEOUT,
    SANDBOX_LARGE_MAP_RETURN_REFERENCE_POINT,
    SANDBOX_LARGE_MAP_RETURN_RELATIVE_POINT,
    SANDBOX_MAP_SETTLE_SECONDS,
    SANDBOX_MAP_TELEPORT_INNER_MIN_ZNCC,
    SANDBOX_MAP_TELEPORT_TEMPLATE,
    SANDBOX_NAVIGATION_CONFIRM_TIMEOUT,
    SANDBOX_NAVIGATION_MAP_TIMEOUT,
    SANDBOX_NAVIGATION_OCR_INTERVAL,
    SANDBOX_NAVIGATION_OPEN_SETTLE_SECONDS,
    SANDBOX_NAVIGATION_OPEN_TEMPLATES,
    SANDBOX_NAVIGATION_OPEN_TIMEOUT,
    SANDBOX_NAVIGATION_TELEPORT_SETTLE_SECONDS,
    SANDBOX_NAVIGATION_WALK_TIMEOUT,
    SANDBOX_SKILL_SELECTED_YELLOW_MIN_RATIO,
    SANDBOX_SKILL_SLOT_1_SELECTED_TEMPLATE,
    SANDBOX_SKILL_SLOT_1_UNSELECTED_TEMPLATE,
    SANDBOX_SKILL_SLOT_2_SELECTED_TEMPLATE,
    SANDBOX_SKILL_SLOT_2_UNSELECTED_TEMPLATE,
    SANDBOX_SKILL_STATE_TEMPLATES,
    SANDBOX_SKILL_UNSELECTED_YELLOW_MAX_RATIO,
    SANDBOX_TELEPORT_SKILL_FAILURE_GROUPS,
    SANDBOX_TELEPORT_SKILL_POLL_INTERVAL,
    SANDBOX_TELEPORT_SKILL_TEMPLATE,
    SANDBOX_TELEPORT_SKILL_TIMEOUT,
    STORY_CARD_MAX_RETRIES,
    STORY_CARD_RETRY_CONSECUTIVE_FRAMES,
    STORY_CARD_RETRY_WAIT_SECONDS,
    TELEPORT_DESTINATION_ATTEMPTS,
    TELEPORT_DESTINATION_CANDIDATES,
    TELEPORT_GENERATION_OCR_INTERVAL,
    TELEPORT_GENERATION_OCR_TIMEOUT,
    TELEPORT_INTERACTION_CLICK_DELAY,
    TELEPORT_LOADING_DARK_P95,
    TELEPORT_MAP_BACKWARD_TEMPLATE,
    TELEPORT_MAP_FORWARD_TEMPLATE,
    TELEPORT_MAP_HEADER_OCR_RELATIVE_ROI,
    TELEPORT_MAP_OPEN_TIMEOUT,
    TELEPORT_MAP_RETURN_REFERENCE_POINT,
    TELEPORT_MAP_RETURN_RELATIVE_POINT,
    TELEPORT_MAP_SEEK_LIMIT,
    TELEPORT_MAP_SKILL_TEMPLATE,
    TELEPORT_MAP_TELEPORT_CIRCLE_TEMPLATES,
    TELEPORT_MAP_TITLE_OCR_RELATIVE_ROI,
    TELEPORT_MAP_TRAVEL_SETTLE_SECONDS,
    TOWN_NPC_NAV_ENTRY,
    TRADE_CARD_SANDBOX_HITS,
    WALK_CAUGHT_KEYWORDS,
    WALK_CLICK_SETTLE_SECONDS,
    WALK_EXIT_ATTEMPTS,
    WALK_LABEL_PREFIX_MAX_CENTER_SHIFT_RATIO,
    WALK_LABEL_PREFIX_MIN_LENGTH,
    WALK_LABEL_PREFIX_STABLE_HITS,
    WALK_LABEL_READ_INTERVAL,
    WALK_LABEL_READ_TIMEOUT,
    WALK_MAP_OPEN_TIMEOUT,
    WALK_PATROL_EXPULSION_LIMIT,
    AreaMapContext,
    MapPageDetection,
)
from src.tasks.map_trade.vision import normalize_text
from src.utils.calibration import FHD_1080
from src.utils.image_utils import masked_zncc
from src.utils.network_spinner import network_spinner_visible
from src.utils.user_action_hint import report_user_action

FIELD_NAV_MENU_REFERENCE_POINT = (288, 112)
# 战斗区编号可能读成希腊字母 Ι 或罗马数字，须在通用文本过滤前保留编号。
FIELD_MAP_NUMERALS = str.maketrans({"Ι": "I", "Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III"})
ACTIVITY_EXIT_PICKER_ATTEMPTS = 4
ACTIVITY_EXIT_PRESS_SECONDS = 0.3
ACTIVITY_UPPER_BATTLE_EXIT = ("Q_ep3", "main_area", "battle_area_1")
PORTAL_INTERACTION_ATTEMPTS = 3
NAV_MENU_OPEN_ATTEMPTS = 3
NAV_DESTINATION_ATTEMPTS = 3
NAV_MENU_ENTRY_ALIASES = {"狩猎场": ("狩猎", "猎场")}
# 恶梦之城2的回阵路线经过监视型康德D02的巡逻区。
TELEPORT_SKILL_FIRST_CARD_IDS = frozenset({"Q_ep2"})
WALK_PATROL_LIMIT_MESSAGE = "自动移动连续遭巡逻驱逐，已达次数上限"
AUTO_MOVE_TEXT_RELATIVE_ROI = (
    560 / FHD_1080.width,
    80 / FHD_1080.height,
    1360 / FHD_1080.width,
    980 / FHD_1080.height,
)
AUTO_MOVE_QUESTION_KEYWORDS = ("是否自动移动", "前往所选目的地")
CONSUMABLE_INVENTORY_FULL_KEYWORDS = ("无法移动", "消耗品背包需有空位")
FIELD_BATTLE_TURN_RELATIVE_ROI = (0.40, 0.05, 0.60, 0.16)
FIELD_BATTLE_TIMEOUT = 180.0
# Pause button in the user's 1920x1080 battle capture.
FIELD_BATTLE_PAUSE_POINT = (1792 / FHD_1080.width, 52 / FHD_1080.height)
FIELD_RETREAT_TIMEOUT = 30.0
FIELD_RETREAT_ATTEMPTS = 3
FIELD_RETREAT_PAUSE_ATTEMPTS = 8
FIELD_ESCAPE_NAVIGATION_LIMIT = 3

TELEPORT_PAGE_ARROW_REFERENCE = {"left": (380, 520), "right": (1540, 520)}


class SandboxNavigationMixin:
    @staticmethod
    def _format_sandbox_matches(
        matches: tuple[tuple[str, MatchResult, bool], ...],
    ) -> str:
        return "; ".join(
            (
                f"{name}={'pass' if passed else 'miss'}"
                f"(m={result.score:.3f},p={result.pixel_score:.3f},"
                f"z={result.zncc_score:.3f})"
            )
            for name, result, passed in matches
        )

    @staticmethod
    def _sandbox_evidence_rank(candidate) -> tuple[float, ...]:
        result = getattr(candidate, "result", candidate)
        values = (
            float(getattr(result, "score", -1.0)),
            float(getattr(result, "pixel_score", -1.0)),
            float(getattr(result, "zncc_score", -1.0)),
            float(getattr(result, "gradient_zncc_score", -1.0)),
            float(getattr(result, "edge_score", -1.0)),
        )
        finite = tuple(value for value in values if np.isfinite(value) and value > -1.0)
        composite = sum(finite) / len(finite) if finite else -1.0
        return (composite, *values)

    def _sandbox_has_evidence_matcher(self) -> bool:
        return callable(getattr(self.vision, "match_evidence_all", None)) and callable(
            getattr(self.vision, "match_slot_evidence", None)
        )

    def _sandbox_frame_geometry(self, frame: np.ndarray):
        assess = getattr(self.vision, "assess_frame", None)
        if not callable(assess):
            return None
        try:
            return assess(
                frame,
                required_relative_rois=tuple(ACTION_SLOT_RELATIVE_ROIS.values()),
                purpose="箱庭技能栏",
            )
        except (AttributeError, TypeError, ValueError) as exc:
            self._status("箱庭画面几何", f"检查异常：{exc}")
            return False

    def _sandbox_evidence_spec_match(
        self,
        frame: np.ndarray,
        spec: TemplateSpec,
        *,
        purpose: str,
        geometry=None,
    ) -> tuple[MatchResult, bool]:
        """Return the strongest retained candidate and apply the old spec gate."""

        matcher = getattr(self.vision, "match_evidence_all", None)
        candidates = ()
        if callable(matcher):
            try:
                candidates = tuple(
                    matcher(
                        frame,
                        spec,
                        minimum_score=0.30,
                        peak_radius=4,
                        max_results=6,
                        geometry=geometry,
                        purpose=purpose,
                    )
                )
            except (AttributeError, TypeError, ValueError):
                candidates = ()
        if candidates:
            selected = max(candidates, key=self._sandbox_evidence_rank)
            result = getattr(selected, "result", selected)
        else:
            try:
                result = self.vision.match(frame, spec)
            except (AttributeError, TypeError, ValueError):
                result = MatchResult(-1.0, (0, 0), (0, 0))
        try:
            passed = bool(self.vision.passes(result, spec))
        except (AttributeError, TypeError, ValueError):
            passed = False
        return result, passed

    def _sandbox_skill_group_evidence(self, frame: np.ndarray, geometry):
        skill_matches = tuple(
            (
                spec.name,
                *self._sandbox_evidence_spec_match(
                    frame,
                    spec,
                    purpose="箱庭技能组确认",
                    geometry=geometry,
                ),
            )
            for spec in SANDBOX_SKILL_STATE_TEMPLATES
        )
        skill_state_hits = sum(1 for _name, _result, passed in skill_matches if passed)
        slot_states = (
            self._sandbox_skill_slot_state(
                frame,
                SANDBOX_SKILL_SLOT_1_SELECTED_TEMPLATE,
                skill_matches[0][1],
                skill_matches[0][2],
                SANDBOX_SKILL_SLOT_1_UNSELECTED_TEMPLATE,
                skill_matches[3][1],
                skill_matches[3][2],
            ),
            self._sandbox_skill_slot_state(
                frame,
                SANDBOX_SKILL_SLOT_2_SELECTED_TEMPLATE,
                skill_matches[2][1],
                skill_matches[2][2],
                SANDBOX_SKILL_SLOT_2_UNSELECTED_TEMPLATE,
                skill_matches[1][1],
                skill_matches[1][2],
            ),
        )
        skill_group = None
        if slot_states == ("selected", "unselected"):
            skill_group = 1
        elif slot_states == ("unselected", "selected"):
            skill_group = 2
        self._status(
            "箱庭技能组状态",
            (
                f"命中={skill_state_hits}/4；颜色状态={slot_states}；"
                f"状态={'技能组' + str(skill_group) if skill_group else '未知/冲突'}；"
                f"{self._format_sandbox_matches(skill_matches)}"
            ),
        )
        return skill_matches, skill_state_hits, skill_group

    def _sandbox_skill_slot_state(
        self,
        frame: np.ndarray,
        selected_spec: TemplateSpec,
        selected_result: MatchResult,
        selected_passed: bool,
        unselected_spec: TemplateSpec,
        unselected_result: MatchResult,
        unselected_passed: bool,
    ) -> str:
        """Classify one skill slot from structure plus masked HSV semantics."""

        color_ratios = self.vision.template_hsv_color_ratios
        candidates = (
            (
                selected_spec,
                selected_result,
                selected_passed,
            ),
            (
                unselected_spec,
                unselected_result,
                unselected_passed,
            ),
        )
        colors = tuple(
            (
                spec,
                color_ratios(frame, spec, result),
            )
            for spec, result, passed in candidates
            if passed
        )

        selected_colors = next(
            (values for spec, values in colors if spec is selected_spec),
            None,
        )
        unselected_colors = next(
            (values for spec, values in colors if spec is unselected_spec),
            None,
        )
        def format_colors(values: tuple[float, float, float] | None) -> str:
            if values is None:
                return "missing"
            return f"y={values[0]:.3f},n={values[1]:.3f},b={values[2]:.3f}"
        self._status(
            "箱庭技能槽颜色",
            (
                f"{selected_spec.name}[{format_colors(selected_colors)}]；"
                f"{unselected_spec.name}[{format_colors(unselected_colors)}]"
            ),
        )
        selected_is_yellow = any(
            values[0] >= SANDBOX_SKILL_SELECTED_YELLOW_MIN_RATIO
            for _spec, values in colors
            if values is not None
        )
        unselected_is_gray = any(
            values[0] <= SANDBOX_SKILL_UNSELECTED_YELLOW_MAX_RATIO
            and values[1] >= 0.20
            for _spec, values in colors
            if values is not None
        )
        if selected_is_yellow and not unselected_is_gray:
            return "selected"
        if unselected_is_gray and not selected_is_yellow:
            return "unselected"
        return "unknown"

    def _wait_for_story_sandbox(
        self,
        target_number: int,
        timeout: float | None = None,
        interval: float = 0.5,
        *,
        retry_card_menu=None,
    ) -> NavigationResult:
        return self._wait_for_field_hud(
            timeout=self._loading_timeout() if timeout is None else float(timeout),
            interval=interval,
            success_message=f"Q_sp{target_number}",
            failure_message=f"剧情游戏卡{target_number}入场确认超时",
            handle_intermediate=True,
            retry_card_menu=retry_card_menu,
        )

    def _wait_for_current_sandbox(
        self,
        timeout: float = 3.0,
        interval: float = 0.5,
        *,
        retreat_field_battle: bool = False,
    ) -> NavigationResult:
        """Confirm the current story field on consecutive frames (any skill layout)."""

        return self._wait_for_field_hud(
            timeout=timeout,
            interval=interval,
            success_message="已稳定确认剧情卡带箱庭",
            failure_message="未稳定确认当前剧情卡带箱庭",
            retreat_field_battle=retreat_field_battle,
        )

    @staticmethod
    def _sandbox_teleport_skill_failure_matches(text: str) -> bool:
        normalized = normalize_text(text)
        return any(
            all(normalize_text(keyword) in normalized for keyword in group)
            for group in SANDBOX_TELEPORT_SKILL_FAILURE_GROUPS
        )

    def _sandbox_teleport_skill_failure_text(self, frame: np.ndarray) -> str:
        text = self.vision.simplify(
            self.vision.ocr_text(frame, "箱庭5号传送阵技能失败")
        )
        if not self._sandbox_teleport_skill_failure_matches(text):
            return ""
        self._status("箱庭5号传送阵技能失败 OCR", text)
        return text

    def _click_sandbox_teleport_interaction(
        self,
        timeout: float = SANDBOX_INTERACTION_PROBE_TIMEOUT,
        *, require_idle: bool = False,
    ) -> bool:
        """Click the portal interaction prompt when the character is already nearby."""

        end_at = monotonic() + max(0.0, timeout)
        last = MatchResult(-1.0, (0, 0), (0, 0))
        while monotonic() <= end_at:
            frame = self.vision.capture()
            last = self.vision.match(frame, HAND_TEMPLATE)
            passed = self.vision.passes(last, HAND_TEMPLATE)
            self._status(
                "传送阵交互按钮",
                (
                    f"{'pass' if passed else 'miss'}; center={last.center}, "
                    f"match={last.score:.3f}, pixel={last.pixel_score:.3f}, "
                    f"zncc={last.zncc_score:.3f}"
                ),
            )
            if passed:
                if require_idle and self._portal_walk_observation(frame)[0] != "idle":
                    return False
                self.vision.click_client(
                    last.center,
                    frame.shape,
                    after_sleep=TELEPORT_INTERACTION_CLICK_DELAY,
                )
                return True
            self.task.sleep(SANDBOX_INTERACTION_PROBE_INTERVAL)
        self._status(
            "传送阵交互按钮",
            (
                "探测超时；"
                f"last_match={last.score:.3f}, pixel={last.pixel_score:.3f}, "
                f"zncc={last.zncc_score:.3f}"
            ),
        )
        return False

    def _wait_for_sandbox_map_open(
        self,
        trigger_name: str,
        *,
        expected_mode: MapPageMode,
        timeout: float = TELEPORT_MAP_OPEN_TIMEOUT,
        detect_skill_failure: bool = False,
    ) -> NavigationResult:
        """Confirm a stable visual mode and reject entry/page semantic conflicts."""

        end_at = monotonic() + max(0.0, timeout)
        last_state = ScreenState.UNKNOWN
        stable_hits = 0
        while monotonic() <= end_at:
            frame = self.vision.capture()
            detection = self._detect_map_page_mode(frame)
            if detection.mode.is_teleport_map:
                last_state = ScreenState.AREA_MAP
            elif detection.mode == MapPageMode.SANDBOX_LARGE_MAP:
                last_state = ScreenState.SANDBOX_MAP
            else:
                last_state = ScreenState.UNKNOWN
            if detection.mode == expected_mode:
                stable_hits += 1
            else:
                stable_hits = 0
            self._status(
                "传送阵地图确认",
                (
                    f"trigger={trigger_name}; expected={expected_mode.value}; "
                    f"observed={detection.mode.value}; "
                    f"stable={stable_hits}/{MAP_PAGE_MODE_STABLE_HITS}"
                ),
            )
            # 同帧同时命中“移动魔法阵”标题和直传图标，可直接确认页面。
            sure_direct = (
                detection.mode == MapPageMode.DIRECT_TELEPORT
                and "移动魔法阵" in normalize_text(getattr(detection, "header_text", ""))
                and any(
                    "交互直传页图标=pass" in item for item in getattr(detection, "evidence", ())
                )
            )
            if stable_hits >= MAP_PAGE_MODE_STABLE_HITS or (stable_hits and sure_direct):
                return NavigationResult(
                    True,
                    ScreenState.AREA_MAP,
                    f"{trigger_name}后确认{expected_mode.value}",
                    map_page_mode=detection.mode,
                )
            if detection.mode != MapPageMode.UNKNOWN and detection.mode != expected_mode:
                return NavigationResult(
                    False,
                    last_state,
                    (
                        f"{trigger_name}入口与实际地图页面不一致："
                        f"expected={expected_mode.value}, observed={detection.mode.value}"
                    ),
                    map_page_mode=detection.mode,
                )
            if detect_skill_failure:
                failure_text = self._sandbox_teleport_skill_failure_text(frame)
                if failure_text:
                    return NavigationResult(
                        False,
                        ScreenState.SANDBOX,
                        f"{trigger_name}失败 OCR命中：{failure_text}",
                    )
            # 首次命中后缩短复核间隔，减少换图等待。
            self.task.sleep(0.15 if stable_hits else 0.5)
        return NavigationResult(
            False,
            last_state,
            f"{trigger_name}后未稳定确认{expected_mode.value}",
        )

    def _click_sandbox_navigation_map(
        self,
        timeout: float = SANDBOX_NAVIGATION_OPEN_TIMEOUT,
    ) -> bool:
        """Open the upper-left sandbox navigation map from a recognized icon."""

        end_at = monotonic() + max(0.0, timeout)
        while monotonic() <= end_at:
            frame = self.vision.capture()
            for spec in SANDBOX_NAVIGATION_OPEN_TEMPLATES:
                result = self.vision.match(frame, spec)
                passed = self.vision.passes(result, spec)
                self._status(
                    spec.name,
                    (
                        f"{'pass' if passed else 'miss'}; center={result.center}, "
                        f"match={result.score:.3f}, pixel={result.pixel_score:.3f}, "
                        f"zncc={result.zncc_score:.3f}"
                    ),
                )
                if passed:
                    self.vision.click_client(
                        result.center,
                        frame.shape,
                        after_sleep=SANDBOX_NAVIGATION_OPEN_SETTLE_SECONDS,
                    )
                    return True
            self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
        return False

    def _sandbox_navigation_page_has_keyword(self, frame: np.ndarray) -> bool:
        return self._detect_map_page_mode(frame).mode == MapPageMode.SANDBOX_LARGE_MAP

    def _sandbox_navigation_teleport(
        self,
        frame: np.ndarray,
    ) -> MatchResult | None:
        try:
            candidates = self.vision.match_all(
                frame,
                SANDBOX_MAP_TELEPORT_TEMPLATE,
                minimum_score=self.vision.threshold_for(SANDBOX_MAP_TELEPORT_TEMPLATE),
                peak_radius=12,
            )
        except (AttributeError, TypeError, ValueError):
            candidates = ()
        # 蒙版模板在平坦地图背景上也可能高分命中，须用像素相似度筛选真实传送阵。
        passed = sorted(
            (
                result
                for result in candidates
                if self.vision.passes(result, SANDBOX_MAP_TELEPORT_TEMPLATE)
            ),
            key=lambda result: result.pixel_score,
            reverse=True,
        )
        scored = [(result, self._sandbox_teleport_inner_score(frame, result)) for result in passed]
        self._status(
            "箱庭徒步导航传送阵",
            "; ".join(
                f"center={result.center}, pixel={result.pixel_score:.3f}, inner={score:.3f}"
                for result, score in scored
            ) or "未找到候选",
        )
        return next((
            result for result, score in scored if score >= SANDBOX_MAP_TELEPORT_INNER_MIN_ZNCC
        ), None)

    def _sandbox_teleport_inner_score(self, frame: np.ndarray, result: MatchResult) -> float:
        """Compare the central glyph, excluding the round frame shared by map icons."""
        template, mask = self.vision._load(SANDBOX_MAP_TELEPORT_TEMPLATE)
        width, height = result.size
        if min(width, height) < 4:
            return -1.0
        scaled = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
        inset_x, inset_y = width // 4, height // 4
        core = scaled[inset_y:height - inset_y, inset_x:width - inset_x]
        core_mask = None
        if mask is not None:
            scaled_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            core_mask = scaled_mask[inset_y:height - inset_y, inset_x:width - inset_x]
        gray = self.vision._gray(frame)
        left, top = result.position
        shift = max(1, round(min(width, height) / 40))
        scores = []
        for dx in (-shift, 0, shift):
            for dy in (-shift, 0, shift):
                x, y = left + inset_x + dx, top + inset_y + dy
                if x < 0 or y < 0:
                    continue
                patch = gray[y:y + core.shape[0], x:x + core.shape[1]]
                scores.append(masked_zncc(patch, core, core_mask))
        return max(scores, default=-1.0)

    def _click_sandbox_navigation_menu_teleport(self, frame: np.ndarray) -> bool:
        """Select a stacked navigation-map teleport submenu by OCR center."""

        boxes = self.vision.ocr_boxes(frame, "箱庭徒步导航传送阵菜单")
        candidates = []
        for box in boxes:
            label = normalize_text(
                self.vision.simplify(getattr(box, "name", "") or "")
            )
            # “自动移动中：魔法阵”是行走状态提示，不能作为菜单项再次点击。
            if "魔法阵" not in label or "自动移动" in label:
                continue
            center = self._ocr_box_center(box)
            if center is None:
                continue
            candidates.append(center)
        if len(candidates) != 1:
            return False
        self.vision.click_client(
            candidates[0], frame.shape, after_sleep=SANDBOX_NAVIGATION_OCR_INTERVAL,
        )
        self._status("箱庭徒步导航传送阵菜单", f"点击魔法阵中心={candidates[0]}")
        return True

    def _click_sandbox_navigation_destination_confirmation(
        self,
        frame: np.ndarray,
    ) -> bool:
        """Confirm the selected navigation destination when its OCR button appears."""

        boxes = self.vision.ocr_boxes(frame, "箱庭徒步导航传送阵确认")
        for box in boxes:
            label = normalize_text(
                self.vision.simplify(getattr(box, "name", "") or "")
            )
            if "生成魔法阵" in label:
                continue
            if not (
                label == "确认"
                or label.startswith("确认")
                or label == "生成"
                or label.startswith("生成")
            ):
                continue
            center = self._ocr_box_center(box)
            if center is None:
                continue
            self.vision.click_client(
                center,
                frame.shape,
                after_sleep=SANDBOX_NAVIGATION_OCR_INTERVAL,
            )
            self._status("箱庭徒步导航传送阵确认", f"点击{label}中心={center}")
            return True
        return False

    def _walk_to_sandbox_teleport_interaction(self) -> NavigationResult:
        """Use the sandbox navigation map to walk back to a portal interaction prompt."""

        walk_end_at = monotonic() + SANDBOX_NAVIGATION_WALK_TIMEOUT
        for _recovery in range(FIELD_RETREAT_ATTEMPTS):
            selected = self._select_sandbox_teleport_walk(walk_end_at)
            if isinstance(selected, NavigationResult):
                return selected
            if selected:
                break
        else:
            return NavigationResult(False, ScreenState.SANDBOX, "回阵连续遇敌，已达恢复次数上限")

        self._status(
            "导航状态",
            "已选择导航地图传送阵，等待自动移动后重新识别交互按钮",
        )
        for look in range(3):
            if not self._sandbox_navigation_page_has_keyword(self.vision.capture()):
                break
            if look < 2:
                self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL * 2)
        else:
            closed = self._close_confirmed_map_page(
                {MapPageMode.SANDBOX_LARGE_MAP}, timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT,
            )
            if not closed.success:
                return closed
        # 交互按钮可能在行走结束前出现；先等移动停止，避免传送后仍沿旧路线行走。
        walk_state = self._wait_auto_move_finished(
            max(0.0, walk_end_at - monotonic()), returning_to_portal=True,
        )
        if walk_state == "portal":
            return self._wait_for_sandbox_map_open(
                "回阵途中已打开传送页", expected_mode=MapPageMode.DIRECT_TELEPORT,
            )
        if walk_state == "timeout":
            return self._recover_portal_walk()
        if walk_state != "done":
            return NavigationResult(
                False, ScreenState.UNKNOWN,
                WALK_PATROL_LIMIT_MESSAGE if walk_state == "patrol_limit"
                else "走向传送阵的自动移动超时",
            )
        if not self._click_sandbox_teleport_interaction(timeout=self._loading_timeout()):
            # A walk still going (resumed after an unseen catch) would fight
            # the caller's next step (the ≡ menu).
            self._cancel_walk(settle_timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT)
            return NavigationResult(
                False,
                ScreenState.SANDBOX,
                "徒步回退后仍未识别到传送阵交互按钮",
            )
        return self._confirm_portal_interaction("徒步回退交互")

    def _portal_walk_observation(self, frame):
        if self._black_frame(frame) or self._field_battle_visible(frame):
            return "blocked", None
        mode = self._detect_map_page_mode(frame).mode
        if mode == MapPageMode.DIRECT_TELEPORT:
            return "portal", None
        if mode != MapPageMode.UNKNOWN:
            return "blocked", None
        text = self._walk_text(frame)
        if (text is None or self._walk_caught(text)
                or any(word in text for word in (*CONSUMABLE_INVENTORY_FULL_KEYWORDS,
                    *AUTO_MOVE_QUESTION_KEYWORDS, "确认", "取消", "逃跑", "胜利", "失败"))):
            return "blocked", None
        banner = normalize_text(self.vision.simplify(self.vision.ocr_text(
            frame, "回阵移动目标", relative_roi=(.39, .805, .61, .877),
            target_height=0, ocr_scale=2, raise_on_error=True,
        )))
        state = self.classify(frame)
        if state not in (ScreenState.SANDBOX, ScreenState.UNKNOWN):
            return "blocked", None
        if "移动中" not in text and not banner and state == ScreenState.SANDBOX:
            return "idle", None
        if (banner != "自动移动中魔法阵"
                or not self.vision.passes(self.vision.match(frame, HAND_TEMPLATE), HAND_TEMPLATE)):
            return "blocked", None
        boxes = self.vision.ocr_boxes(
            frame, "回阵停止按钮", relative_roi=(.43, .88, .57, .95),
            target_height=0, ocr_scale=2, raise_on_error=True,
        )
        if len(boxes) == 1 and str(boxes[0].name).lower() in ("x", "×"):
            center = self._ocr_box_center(boxes[0])
            if center is not None:
                return "at_portal", center
        return "blocked", None

    @staticmethod
    def _portal_scene_changed(previous, frame):
        if previous.shape != frame.shape:
            return True
        # 场景或小地图仍大幅变化时否决取消；静止本身不能证明已到阵上。
        h, w = frame.shape[:2]
        for left, top, right, bottom in ((.22, .25, .78, .70), (.018, .06, .15, .27)):
            roi = np.s_[int(top*h):int(bottom*h), int(left*w):int(right*w), :3]
            diff = cv2.absdiff(previous[roi], frame[roi])
            if np.mean(diff > 24) > .22:
                return True
        return False

    def _recover_portal_walk(self) -> NavigationResult:
        def fail(reason):
            return NavigationResult(False, ScreenState.UNKNOWN,
                                    f"回阵自动移动超时，{reason}", retryable=False)

        end_at = monotonic() + 8.0
        previous = None
        cancelled = False
        idle = 0
        while monotonic() < end_at:
            frame = self.vision.capture()
            state, center = self._portal_walk_observation(frame)
            if state == "portal":
                return self._wait_for_sandbox_map_open(
                    "回阵已打开传送页", expected_mode=MapPageMode.DIRECT_TELEPORT,
                )
            if state == "blocked":
                return fail("未确认魔法阵、交互手势和停止控件或有遮挡")
            if state == "idle":
                previous = None
                idle += 1
                if idle >= AUTO_MOVE_IDLE_READS:
                    if not self._click_sandbox_teleport_interaction(
                            timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT, require_idle=True):
                        return fail("停步后未重新确认传送阵交互")
                    opened = self._confirm_portal_interaction("回阵停步交互", retry=False)
                    return opened if opened.success else fail(opened.message)
            else:
                if idle:
                    return fail("停步后再次移动")
                if not cancelled and previous is not None:
                    if self._portal_scene_changed(previous, frame) or monotonic() >= end_at:
                        return fail("场景仍有位移或复核超时")
                    self._status("导航状态", "已到魔法阵，停止残留自动移动")
                    self.vision.click_client(center, frame.shape, after_sleep=.8)
                    cancelled = True
                    end_at = monotonic() + 6.0
                previous = frame.copy()
            self.task.sleep(.3)
        return fail("取消后未确认两帧空闲" if cancelled else "无法确认已到阵上")

    def _select_sandbox_teleport_walk(self, walk_end_at: float) -> bool | NavigationResult:
        """Select a fresh route; False requests replanning after a confirmed retreat."""
        if monotonic() >= walk_end_at:
            return NavigationResult(False, ScreenState.UNKNOWN, "走向传送阵的自动移动超时")
        self._status("导航状态", "确认当前位置，徒步前往传送阵")
        state = self.wait_state(
            {ScreenState.SANDBOX, ScreenState.SANDBOX_MAP},
            min(SANDBOX_NAVIGATION_CONFIRM_TIMEOUT, max(0.0, walk_end_at - monotonic())),
        )
        if state not in {ScreenState.SANDBOX, ScreenState.SANDBOX_MAP}:
            return NavigationResult(
                False, state, "徒步回退前未确认箱庭或箱庭大地图，未执行点击",
            )
        # 优先点击小地图打开区域地图，避免邻近导航菜单的图标造成误识别。
        # 已打开的大地图直接复用，不能再次点击被地图覆盖的小地图位置。
        if (
            state == ScreenState.SANDBOX
            and self._open_field_map() is None
            and not self._click_sandbox_navigation_map()
        ):
            return NavigationResult(
                False,
                ScreenState.SANDBOX,
                "未识别到左上导航地图入口，无法转入徒步回退",
            )

        end_at = min(walk_end_at, monotonic() + SANDBOX_NAVIGATION_MAP_TIMEOUT)
        teleport = None
        teleport_frame = None
        while monotonic() <= end_at:
            frame = self.vision.capture()
            page_confirmed = self._sandbox_navigation_page_has_keyword(frame)
            teleport = self._sandbox_navigation_teleport(frame) if page_confirmed else None
            if page_confirmed and teleport is not None:
                teleport_frame = frame
                break
            self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
        if teleport is None:
            self._close_confirmed_map_page(
                {MapPageMode.SANDBOX_LARGE_MAP},
                timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT,
            )
            return NavigationResult(
                False,
                ScreenState.SANDBOX_MAP,
                "未在已确认箱庭大地图同帧识别到唯一传送阵图标",
                map_page_mode=MapPageMode.SANDBOX_LARGE_MAP,
            )

        self.vision.click_client(
            teleport.center,
            teleport_frame.shape,
            after_sleep=SANDBOX_NAVIGATION_TELEPORT_SETTLE_SECONDS,
        )
        menu_end_at = min(walk_end_at, monotonic() + SANDBOX_NAVIGATION_CONFIRM_TIMEOUT)
        destination_confirmed = False
        while monotonic() <= menu_end_at:
            menu_frame = self.vision.capture()
            if self._black_frame(menu_frame):
                self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
                continue
            if self._field_battle_visible(menu_frame):
                self._retreat_from_field_battle(menu_frame, end_at=walk_end_at, stop_walk=True)
                return False
            walk_text = self._walk_text(menu_frame)
            if walk_text is None:
                self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
                continue
            if self._walk_caught(walk_text):
                # 驱逐说明已进入行走流程，等待游戏加载后沿原目标续走。
                destination_confirmed = True
                break
            if any(word in walk_text for word in AUTO_MOVE_QUESTION_KEYWORDS):
                if self._click_sandbox_navigation_destination_confirmation(menu_frame):
                    destination_confirmed = True
                    break
                self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
                continue
            if "移动中" in walk_text:
                # One click on the map icon already started the walk: no
                # menu and no confirm button follow.
                destination_confirmed = True
                break
            if self._click_sandbox_navigation_menu_teleport(menu_frame):
                self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
                continue
            if self._click_sandbox_navigation_destination_confirmation(menu_frame):
                destination_confirmed = True
                break
            self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
        if not destination_confirmed:
            frame = self.vision.capture()
            if self._sandbox_navigation_page_has_keyword(frame):
                self._close_confirmed_map_page(
                    {MapPageMode.SANDBOX_LARGE_MAP},
                    timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT,
                )
            return NavigationResult(
                False,
                ScreenState.UNKNOWN,
                "箱庭大地图选择传送阵后未确认目的地按钮，已停止等待交互",
            )

        return True

    @staticmethod
    def _sandbox_same_action_identity(
        previous: ActionIconDetection,
        current: ActionIconDetection,
    ) -> bool:
        if previous.state is not current.state:
            return False
        first = previous.match
        second = current.match
        if first.size[0] <= 0 or second.size[0] <= 0:
            return False
        scale = max(0.2, min(float(first.scale), float(second.scale)))
        tolerance = max(3, round(6.0 * scale))
        return (
            abs(first.center[0] - second.center[0]) <= tolerance
            and abs(first.center[1] - second.center[1]) <= tolerance
            and abs(first.size[0] - second.size[0]) <= max(3, tolerance)
            and abs(first.size[1] - second.size[1]) <= max(3, tolerance)
        )

    def _click_sandbox_teleport_skill_with_evidence(
        self,
        timeout: float = SANDBOX_TELEPORT_SKILL_TIMEOUT,
    ) -> bool:
        """Require two consistent local evidence observations before clicking."""

        end_at = monotonic() + max(0.0, timeout)
        detector = ActionIconDetector(self.vision)
        previous = None
        stable_hits = 0
        last = ActionIconDetection(
            ActionIconState.ABSENT,
            MatchResult(-1.0, (0, 0), (0, 0)),
            reason="未执行识别",
            semantic_state="absent",
        )
        while monotonic() <= end_at:
            frame = self.vision.capture()
            geometry = self._sandbox_frame_geometry(frame)
            if geometry is False or (geometry is not None and not geometry.accepted):
                reason = (
                    "画面几何检查异常"
                    if geometry is False
                    else "画面几何拒绝：" + "|".join(geometry.rejection_reasons)
                )
                self._status("箱庭5号传送阵技能", reason)
                return False
            _skill_matches, _skill_hits, skill_group = self._sandbox_skill_group_evidence(
                frame,
                geometry,
            )
            if skill_group != 1:
                current = ActionIconDetection(
                    ActionIconState.ABSENT,
                    MatchResult(-1.0, (0, 0), (0, 0)),
                    reason=(
                        "错误技能组：" + str(skill_group)
                        if skill_group is not None
                        else "技能组无法唯一确认"
                    ),
                    semantic_state="wrong_group",
                )
            else:
                current = detector.detect(
                    frame,
                    SANDBOX_TELEPORT_ICON,
                    geometry=geometry,
                )
            last = current
            if current.clickable and (
                previous is not None
                and self._sandbox_same_action_identity(previous, current)
            ):
                stable_hits += 1
            elif current.clickable:
                stable_hits = 1
            else:
                stable_hits = 0
            self._status(
                "箱庭5号传送阵技能",
                (
                    f"{current.state.value}/{current.semantic_state or '-'}; "
                    f"center={current.match.center}; "
                    f"m={current.match.score:.3f},p={current.match.pixel_score:.3f},"
                    f"z={current.match.zncc_score:.3f},"
                    f"g={current.match.gradient_zncc_score:.3f},"
                    f"e={current.match.edge_score:.3f}; "
                    f"scale={current.match.scale:.3f}; "
                    f"margin={current.candidate_margin:.3f}; "
                    f"stable={stable_hits}/2; reason={current.reason or '-'}"
                ),
            )
            if current.clickable and stable_hits >= 2:
                self.vision.click_client(
                    current.match.center,
                    frame.shape,
                    after_sleep=SANDBOX_MAP_SETTLE_SECONDS,
                )
                return True
            previous = current if current.clickable else None
            self.task.sleep(SANDBOX_TELEPORT_SKILL_POLL_INTERVAL)
        self._status(
            "箱庭5号传送阵技能",
            (
                "局部多证据/稳定确认超时；"
                f"last={last.state.value}/{last.semantic_state or '-'}; "
                f"m={last.match.score:.3f},p={last.match.pixel_score:.3f},"
                f"z={last.match.zncc_score:.3f},"
                f"g={last.match.gradient_zncc_score:.3f},"
                f"e={last.match.edge_score:.3f}; reason={last.reason or '-'}"
            ),
        )
        return False

    def _click_sandbox_teleport_skill(
        self,
        timeout: float = SANDBOX_TELEPORT_SKILL_TIMEOUT,
    ) -> bool:
        if self._sandbox_has_evidence_matcher():
            return self._click_sandbox_teleport_skill_with_evidence(timeout)
        return self._click_sandbox_teleport_skill_legacy(timeout)

    def _click_sandbox_teleport_skill_legacy(
        self,
        timeout: float = SANDBOX_TELEPORT_SKILL_TIMEOUT,
    ) -> bool:
        """Click the sandbox's fifth teleport skill from a strict match center."""

        end_at = monotonic() + max(0.0, timeout)
        last = MatchResult(-1.0, (0, 0), (0, 0))
        while monotonic() <= end_at:
            frame = self.vision.capture()
            last = self.vision.match(frame, SANDBOX_TELEPORT_SKILL_TEMPLATE)
            passed = self.vision.passes(last, SANDBOX_TELEPORT_SKILL_TEMPLATE)
            self._status(
                "箱庭5号传送阵技能",
                (
                    f"{'pass' if passed else 'miss'}; center={last.center}, "
                    f"match={last.score:.3f}, pixel={last.pixel_score:.3f}, "
                    f"zncc={last.zncc_score:.3f}"
                ),
            )
            if passed:
                self.vision.click_client(
                    last.center,
                    frame.shape,
                    after_sleep=SANDBOX_MAP_SETTLE_SECONDS,
                )
                return True
            self.task.sleep(SANDBOX_TELEPORT_SKILL_POLL_INTERVAL)
        self._status(
            "箱庭5号传送阵技能",
            (
                "超时未通过严格识别；"
                f"last_match={last.score:.3f}, pixel={last.pixel_score:.3f}, "
                f"zncc={last.zncc_score:.3f}"
            ),
        )
        # A timeout is an explicit recognition failure.  Never turn the
        # calibrated slot center into a blind action click; the caller will
        # continue with the existing safe interaction/navigation fallback.
        return False

    def open_teleport_map_from_sandbox(self) -> NavigationResult:
        """Reuse a confirmed page or interact with the ground circle."""
        detection = self._detect_map_page_mode(self.vision.capture())
        if detection.mode.is_teleport_map:
            return NavigationResult(True, ScreenState.AREA_MAP, "已确认当前传送地图",
                                    map_page_mode=detection.mode)
        ready = self._restore_navigation_field()
        if not ready.success:
            return ready
        if self._click_sandbox_teleport_interaction():
            self._teleport_skill_origin = None
            return self._confirm_portal_interaction("传送阵交互按钮")
        return NavigationResult(False, ScreenState.SANDBOX, "当前未识别到地面阵交互入口")


    def _open_teleport_skill(self, card: CardSpec) -> NavigationResult:
        origin = self._collection_field_title()
        if origin is None:
            return NavigationResult(False, ScreenState.UNKNOWN, "施放传送技能前无法核实实际地图")
        self._teleport_skill_origin = (card.card_id, origin)
        self._status("导航恢复", f"{card.card_id}；技能兜底；源地图={origin}")
        if not self._click_sandbox_teleport_skill():
            return NavigationResult(False, ScreenState.SANDBOX, "未可靠识别可施放的5号传送技能")
        return self._wait_for_sandbox_map_open(
            "箱庭5号传送阵技能", expected_mode=MapPageMode.GENERATE_TELEPORT,
            detect_skill_failure=True,
        )


    def _navigate_collection_target(
        self, card: CardSpec, target: CollectionMapTarget, *, current_target=None,
    ) -> NavigationResult:
        self._collection_page_moves = TELEPORT_MAP_SEEK_LIMIT * 3
        self._collection_navigation_escape_limit = (
            getattr(self, "_field_escape_count", 0) + FIELD_ESCAPE_NAVIGATION_LIMIT
        )

        def navigate():
            nonlocal current_target
            # Each unsent retry observes the current field; page moves retain their total budget.
            self._collection_navigation_entries = set()
            self._collection_walk_edges = set()
            hint, current_target = current_target, None
            return self._navigate_collection_target_once(card, target, current_target=hint)

        try:
            return retry_unsent_step(self.task, navigate)
        finally:
            self._collection_navigation_entries = None
            self._collection_walk_edges = None
            self._collection_page_moves = None
            self._collection_navigation_escape_limit = None

    def _navigate_collection_target_once(
        self, card, target, *, current_target=None,
    ) -> NavigationResult:
        entered = getattr(self, "_entered_card_id", None)
        if entered is not None and entered != card.card_id:
            return NavigationResult(
                False, ScreenState.UNKNOWN, "当前卡带与导航目标不符，禁止跨卡传送",
            )
        self._status("导航恢复", f"{card.card_id}；目标={target.title}")
        detection = self._detect_map_page_mode(self.vision.capture())
        if not detection.mode.is_teleport_map:
            ready = self._restore_navigation_field()
            if not ready.success:
                return ready
            returning_via_npc = target == card.targets[0] and card.card_id in TOWN_NAV_ENTRIES
            known_walk = current_target in card.targets and not returning_via_npc and (
                (card.card_id, current_target.key, target.key) in WALK_LABEL_EDGES
                or (card.card_id, current_target.key, target.key) in EVENT_WALK_EDGES
            )
            known_npc_return = returning_via_npc and current_target in card.targets
            # 徒步入口会在当前打开的地图上核对源标题；经 NPC 返城到达后也会核实目标标题，
            # 均可直接复用采集器已确认的起点，避免重复开关区域地图消耗逃脱无敌窗口。
            current = (
                current_target.key
                if (known_walk or known_npc_return)
                else self.current_collection_target(card)
            )
            if current == target.key:
                return NavigationResult(True, ScreenState.SANDBOX, f"已核实位于{target.title}")
            edge = (card.card_id, current, target.key)
            # 已在无阵目标的中转图时，直接走登记的出口，避免传回脚下的阵。
            approach = COLLECTION_CIRCLE_APPROACHES.get((card.card_id, target.key))
            if returning_via_npc and current == approach:
                origin = next((item for item in card.targets if item.key == current), None)
                if origin is not None:
                    return self._return_home_via_town_npc(card, target, origin)
            if (not returning_via_npc or current == approach) and (
                edge in WALK_LABEL_EDGES or edge in EVENT_WALK_EDGES
            ):
                origin = next((item for item in card.targets if item.key == current), None)
                if origin is not None:
                    walked = self._walk_to_collection_map(card, origin, target)
                    if walked.success:
                        return walked
        opened = self._open_teleport_map_anywhere(card, target=target)
        skill_failure = None
        while opened.success:
            if opened.state == ScreenState.SANDBOX:
                return self._confirm_collection_arrival(card, target)
            result = self._teleport_collection_target(card, target, opened)
            if result.success:
                return result
            if (
                skill_failure is not None
                or card.card_id not in TELEPORT_SKILL_FIRST_CARD_IDS
                or opened.map_page_mode != MapPageMode.GENERATE_TELEPORT
            ):
                break
            skill_failure = result.message
            opened = self._open_teleport_map_anywhere(card, target=target, resume_after_skill=True)
        else:
            result = opened
        failure = f"{skill_failure}；{result.message}" if skill_failure else result.message
        ready = self._restore_navigation_field()
        if not ready.success:
            return NavigationResult(False, ready.state, f"{failure}；{ready.message}")
        current, opened_header = self._open_collection_target_map(card)
        if current == target.key:
            if opened_header is not None and not self._close_field_map(opened_header):
                return NavigationResult(
                    False, ScreenState.UNKNOWN, f"{failure}；到达后关闭地图及箱庭稳定确认失败",
                )
            return NavigationResult(True, ScreenState.SANDBOX, f"已核实到达{target.title}")
        origin = next((item for item in card.targets if item.key == current), None)
        if origin is not None and (
            (card.card_id, current, target.key) in WALK_LABEL_EDGES
            or (card.card_id, current, target.key) in EVENT_WALK_EDGES
        ):
            walked = self._walk_to_collection_map(
                card, origin, target, opened_header=opened_header,
            )
        else:
            if opened_header is not None and not self._close_field_map(opened_header):
                return NavigationResult(
                    False, ScreenState.UNKNOWN, f"{failure}；关闭区域地图失败",
                )
            walked = self._walk_to_circle_neighbour(card)
            if walked is None:
                walked = self._walk_to_sandbox_teleport_interaction()
            if walked.success:
                walked = self._teleport_collection_target(card, target, walked)
        if walked.success:
            return walked
        return NavigationResult(
            False, walked.state, f"{failure}；徒步恢复：{walked.message}",
            retryable=walked.retryable,
        )


    def _return_home_via_town_npc(self, card, target, origin) -> NavigationResult:
        entry = TOWN_NAV_ENTRIES[card.card_id]
        self._status("导航恢复", f"{card.card_id}；优先快速移动={entry}返城")
        travelled = self._travel_via_nav_menu(entry, field_confirmed=True)
        actual = self._collection_field_title() if travelled == entry else None
        if actual is not None and self._target_keys_in_text(card, normalize_text(actual)) == (
            target.key,
        ):
            return NavigationResult(True, ScreenState.SANDBOX, f"经{entry}已核实到达{target.title}")
        ready = self._restore_navigation_field()
        failure = f"经{entry}返城未确认目标地图：{actual or '-'}"
        if travelled != entry and getattr(self, "_navigation_failure", ""):
            failure += f"；{self._navigation_failure}"
        if not ready.success:
            failure += f"；{ready.message}"
        else:
            current, opened_header = self._open_collection_target_map(card)
            if current == target.key:
                if opened_header is not None and not self._close_field_map(opened_header):
                    return NavigationResult(
                        False, ScreenState.UNKNOWN, f"{failure}；到达后关闭地图及箱庭稳定确认失败",
                    )
                return NavigationResult(True, ScreenState.SANDBOX, f"已核实到达{target.title}")
            if current == origin.key and (
                card.card_id, origin.key, target.key
            ) in WALK_LABEL_EDGES:
                walked = self._walk_to_collection_map(
                    card, origin, target, opened_header=opened_header,
                )
                if walked.success:
                    return walked
                failure += f"；徒步恢复：{walked.message}"
            elif opened_header is not None:
                self._close_field_map(opened_header)
        return NavigationResult(False, ready.state, failure)


    def _teleport_collection_target(self, card, target, opened) -> NavigationResult:
        context = self._wait_for_collection_teleport_map(card)
        if isinstance(context, NavigationResult):
            return context
        if context.map_page_mode != opened.map_page_mode:
            return NavigationResult(False, ScreenState.AREA_MAP, "打开入口与后续传送页模式不一致")
        if context.map_page_mode == MapPageMode.GENERATE_TELEPORT:
            if context.teleport_scope == TeleportScope.CURRENT_MAP:
                context = self._recall_current_circle(card, context)
                if isinstance(context, NavigationResult):
                    return context
            elif context.teleport_scope != TeleportScope.CURRENT_CARTRIDGE:
                return NavigationResult(
                    False, ScreenState.AREA_MAP, "传送技能等级未知，未授权跨地图",
                )
        approach_key = COLLECTION_CIRCLE_APPROACHES.get((card.card_id, target.key), target.key)
        approach = next(item for item in card.targets if item.key == approach_key)
        context = self._seek_collection_page(card, context, approach)
        if isinstance(context, NavigationResult):
            return context
        arrived = self._click_collection_destination(card, approach, context)
        if not arrived.success or approach == target:
            return arrived
        if target == card.targets[0] and card.card_id in TOWN_NAV_ENTRIES:
            return self._return_home_via_town_npc(card, target, approach)
        return self._walk_to_collection_map(card, approach, target)


    def _recall_current_circle(self, card, context) -> AreaMapContext | NavigationResult:
        origin = getattr(self, "_teleport_skill_origin", None)
        if (
            context.map_page_mode != MapPageMode.GENERATE_TELEPORT
            or context.teleport_scope != TeleportScope.CURRENT_MAP
            or origin is None or origin[0] != card.card_id
            or not self._same_collection_map(card, origin[1], context.normalized_text)
        ):
            return NavigationResult(
                False, ScreenState.AREA_MAP, "非传说技能页面与实际源地图不符，未生成",
            )
        teleport = self._select_map_teleport(context.teleports)
        if teleport is None or not self._click_teleport_map_destination(
            teleport, context.frame_shape, page_mode=MapPageMode.GENERATE_TELEPORT,
        ):
            return NavigationResult(False, ScreenState.AREA_MAP, "本地图没有可用阵或生成未确认")
        arrived = self._wait_for_current_sandbox()
        if not arrived.success:
            return arrived
        actual = self._collection_field_title()
        if actual is None or not self._same_collection_map(card, origin[1], actual):
            return NavigationResult(
                False, ScreenState.SANDBOX, f"本图回阵后地图不符：{actual or '-'}",
            )
        self._status("导航恢复", f"{card.card_id}；非传说本图回阵完成；实际地图={actual}")
        opened = self.open_teleport_map_from_sandbox()
        if not opened.success or opened.map_page_mode != MapPageMode.DIRECT_TELEPORT:
            return NavigationResult(False, opened.state, "本图回阵后未确认地面阵直传页")
        return self._wait_for_collection_teleport_map(card)


    @staticmethod
    def _same_collection_map(card, left: str, right: str) -> bool:
        left_keys = SandboxNavigationMixin._target_keys_in_text(card, normalize_text(left))
        right_keys = SandboxNavigationMixin._target_keys_in_text(card, normalize_text(right))
        if left_keys or right_keys:
            return len(left_keys) == 1 and left_keys == right_keys
        def title(text):
            return re.sub(r"^(?:安全|战斗)[IVⅠⅡⅢ123一二三]*", "", normalize_text(text))
        return bool(title(left)) and title(left) == title(right)


    def _collection_field_title(self) -> str | None:
        if not self.ensure_small_minimap():
            return None
        header = self._open_field_map()
        if header is None or not self._close_field_map(header):
            return None
        return header


    def _restore_navigation_field(self) -> NavigationResult:
        """恢复可确认的地图页面，未知页面不执行返回或技能动作。"""
        frame = self.vision.capture()
        if getattr(self, "_navigation_menu_open", False):
            entries = (HUNTING_GROUND_NAV_ENTRY, TOWN_NPC_NAV_ENTRY, "旅馆", "商店", "魔法阵")
            listed, _ = self._nav_menu_entries(frame, entries)
            if listed:
                guide = self.vision.match(frame, MERCHANT_NAV_GUIDE_TEMPLATE)
                if self.vision.passes(guide, MERCHANT_NAV_GUIDE_TEMPLATE):
                    point = guide.center
                elif len(listed) >= 2 and self.classify(frame) == ScreenState.SANDBOX:
                    # 展开状态会改变按钮外观；已确认菜单和箱庭时复用本地开关位置。
                    point = (
                        round(FIELD_NAV_MENU_REFERENCE_POINT[0] * frame.shape[1] / FHD_1080.width),
                        round(FIELD_NAV_MENU_REFERENCE_POINT[1] * frame.shape[0] / FHD_1080.height),
                    )
                else:
                    return NavigationResult(False, ScreenState.UNKNOWN, "导航菜单未确认关闭控件")
                self.vision.click_client(point, frame.shape, after_sleep=0.5)
            for _ in range(2):
                frame = self.vision.capture()
                remaining, _ = self._nav_menu_entries(frame, entries)
                state = self.classify(frame)
                if not remaining and not self._black_frame(frame) and state == ScreenState.UNKNOWN:
                    recovered = self._recover_navigation_battle(frame)
                    if recovered is not None:
                        self._navigation_menu_open = False
                        return recovered
                if remaining or state != ScreenState.SANDBOX:
                    return NavigationResult(False, ScreenState.UNKNOWN, "导航菜单关闭未确认")
                self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
            self._navigation_menu_open = False
        end_at = monotonic() + SANDBOX_NAVIGATION_CONFIRM_TIMEOUT
        while True:
            detection = self._detect_map_page_mode(frame)
            if detection.mode != MapPageMode.UNKNOWN:
                break
            if not self._black_frame(frame):
                state = self.classify(frame)
                if state == ScreenState.SANDBOX:
                    return self._wait_for_current_sandbox(
                        timeout=max(0.0, end_at - monotonic()), retreat_field_battle=True,
                    )
                if state == ScreenState.UNKNOWN:
                    recovered = self._recover_navigation_battle(frame)
                    if recovered is not None:
                        return recovered
                if state not in {ScreenState.LOADING, ScreenState.UNKNOWN}:
                    return NavigationResult(
                        False, state, "导航恢复前未确认箱庭或地图，未执行点击",
                    )
            if monotonic() >= end_at:
                return NavigationResult(
                    False, ScreenState.UNKNOWN, "导航恢复前未确认箱庭或地图，未执行点击",
                )
            self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)
            frame = self.vision.capture()
        if detection.mode == MapPageMode.GENERATE_TELEPORT:
            _, keywords, _ = self._teleport_generation_boxes(frame)
            if keywords:
                cancel = [box for box in self.vision.ocr_boxes(frame, "取消生成魔法阵")
                          if normalize_text(str(box.name)) == "取消"]
                if len(keywords) != 3 or len(cancel) != 1:
                    return NavigationResult(False, ScreenState.UNKNOWN, "生成弹窗取消入口不明确")
                point = self._ocr_box_center(cancel[0])
                if point is None:
                    return NavigationResult(False, ScreenState.UNKNOWN, "生成弹窗取消位置未知")
                self.vision.click_client(point, frame.shape, after_sleep=0.5)
                frame = self.vision.capture()
                detection = self._detect_map_page_mode(frame)
                if self._teleport_generation_boxes(frame)[1]:
                    return NavigationResult(False, ScreenState.UNKNOWN, "生成弹窗取消后仍未关闭")
        if detection.mode != MapPageMode.UNKNOWN:
            return self._close_confirmed_map_page(
                {detection.mode}, timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT,
            )
        state = ScreenState.LOADING if self._black_frame(frame) else self.classify(frame)
        if state in {ScreenState.SANDBOX, ScreenState.LOADING}:
            return self._wait_for_current_sandbox(
                timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT, retreat_field_battle=True,
            )
        return NavigationResult(False, state, "生成弹窗取消后未确认箱庭或地图")

    def _confirm_portal_interaction(self, trigger_name: str, *, retry=True) -> NavigationResult:
        """每次交互都确认直传页，只在恢复箱庭后重试当前手势。"""
        for attempt in range(PORTAL_INTERACTION_ATTEMPTS):
            opened = self._wait_for_sandbox_map_open(
                trigger_name, expected_mode=MapPageMode.DIRECT_TELEPORT,
                detect_skill_failure=False,
            )
            if opened.success or not retry:
                return opened
            ready = self._restore_navigation_field()
            if not ready.success:
                return NavigationResult(
                    False, ready.state, f"{opened.message}；{ready.message}",
                    map_page_mode=ready.map_page_mode,
                )
            if attempt + 1 == PORTAL_INTERACTION_ATTEMPTS:
                break
            self._status(
                "导航状态",
                f"传送页未确认，重新识别交互按钮（{attempt + 2}/{PORTAL_INTERACTION_ATTEMPTS}）",
            )
            if not self._click_sandbox_teleport_interaction():
                break
        return NavigationResult(
            False, ScreenState.SANDBOX, f"{opened.message}；交互重试结束，已恢复箱庭",
        )

    def _teleport_generation_boxes(
        self,
        frame: np.ndarray,
    ) -> tuple[tuple[int, int] | None, frozenset[str], str]:
        boxes = self.vision.ocr_boxes(frame, "传送阵生成确认")
        generate_centers: list[tuple[int, int]] = []
        matched: set[str] = set()
        labels = []
        for box in boxes:
            label = normalize_text(self.vision.simplify(str(getattr(box, "name", ""))))
            if not label:
                continue
            labels.append(label)
            center = self._ocr_box_center(box)
            if "生成魔法阵" in label:
                matched.add("生成魔法阵")
            if "取消" in label:
                matched.add("取消")
            if label == "生成" or (label.startswith("生成") and "魔法阵" not in label):
                matched.add("生成")
                if center is not None:
                    generate_centers.append(center)
        return (
            generate_centers[0] if len(matched) == 3 and len(generate_centers) == 1 else None,
            frozenset(matched),
            "|".join(labels),
        )

    def _click_teleport_generation(
        self,
        teleport: MatchResult,
        frame_shape: tuple[int, ...],
        timeout: float = TELEPORT_GENERATION_OCR_TIMEOUT,
    ) -> bool:
        """Select one white map teleport and confirm its three-keyword dialog."""

        self.vision.click_client(
            teleport.center,
            frame_shape,
            after_sleep=AREA_MAP_CLICK_SETTLE_SECONDS,
        )
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while monotonic() <= end_at:
            frame = self.vision.capture()
            try:
                generate_center, matched_keywords, last_text = self._teleport_generation_boxes(
                    frame
                )
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as exc:
                self._status("传送阵生成弹窗 OCR错误", str(exc))
                return False
            self._status(
                "传送阵生成弹窗",
                f"matched={len(matched_keywords)}/3, text={last_text or '-'}",
            )
            if generate_center is not None:
                self.vision.click_client(
                    generate_center,
                    frame.shape,
                    after_sleep=TELEPORT_MAP_TRAVEL_SETTLE_SECONDS,
                )
                return True
            self.task.sleep(TELEPORT_GENERATION_OCR_INTERVAL)
        self._status(
            "传送阵生成弹窗",
            f"超时未同时命中三关键词，OCR={last_text or '-'}",
        )
        return False

    def _click_teleport_map_destination(
        self,
        teleport: MatchResult,
        frame_shape: tuple[int, ...],
        *,
        page_mode: MapPageMode,
    ) -> bool:
        """Click a teleport-map destination using the correct entry semantics."""

        if page_mode == MapPageMode.GENERATE_TELEPORT:
            return self._click_teleport_generation(teleport, frame_shape)
        if page_mode != MapPageMode.DIRECT_TELEPORT:
            self._status("传送阵地图传送阵", f"拒绝未知页面模式={page_mode.value}")
            return False
        self.vision.click_client(teleport.center, frame_shape, after_sleep=0.0)
        self._status(
            "传送阵地图传送阵",
            f"交互入口直接点击中心={teleport.center}，等待传送完成",
        )
        return True

    @staticmethod
    def _screen_state_for_map_page_mode(mode: MapPageMode) -> ScreenState:
        if mode.is_teleport_map:
            return ScreenState.AREA_MAP
        if mode == MapPageMode.SANDBOX_LARGE_MAP:
            return ScreenState.SANDBOX_MAP
        return ScreenState.UNKNOWN

    def _field_map_identity(self, text: str) -> str:
        header = normalize_text(text.translate(FIELD_MAP_NUMERALS))
        # OCR 偶尔在怪物提示后多读一位数字。地名和战斗区编号中的数字仍须一致。
        match = re.fullmatch(r"(战斗.+出现.属性怪物)[0-9]", header)
        if match and self._known_story_map_title_in_text(match[1]):
            return match[1]
        return header

    def _close_confirmed_map_page(
        self,
        expected_modes: set[MapPageMode],
        *,
        card_number: int | None = None,
        timeout: float | None = FIELD_MAP_CLOSE_TIMEOUT,
        field_header: str | None = None,
    ) -> NavigationResult:
        """Close one strictly identified map page, then re-confirm the sandbox."""

        budget = self._loading_timeout() if timeout is None else max(0.0, float(timeout))
        end_at = monotonic() + budget
        if field_header is not None:
            field_header = self._field_map_identity(field_header)
        for attempt in range(2):
            frame = self.vision.capture()
            detection = self._detect_map_page_mode(frame)
            remaining = end_at - monotonic()
            if remaining <= 0:
                return NavigationResult(
                    False, self._screen_state_for_map_page_mode(detection.mode),
                    "关闭地图页面复核超时，未追加返回点击", map_page_mode=detection.mode,
                )
            if detection.mode in expected_modes:
                if detection.mode == MapPageMode.SANDBOX_LARGE_MAP:
                    header = self._field_map_identity(detection.header_text)
                    if (field_header is not None and header != field_header) or (
                        attempt and not self._known_story_map_title_in_text(header)
                    ):
                        return NavigationResult(
                            False, ScreenState.SANDBOX_MAP, "返回前未确认原大地图地名",
                        )
                    field_header = header
                observed = self._click_map_return(frame, detection)
                if observed is not None and observed != ScreenState.SANDBOX:
                    return NavigationResult(False, observed, "输入等待后未确认原地图返回按钮")
            else:
                observed = (self.classify(frame) if detection.mode == MapPageMode.UNKNOWN
                            else self._screen_state_for_map_page_mode(detection.mode))
                if observed != ScreenState.SANDBOX and not (
                    attempt and observed in {ScreenState.LOADING, ScreenState.UNKNOWN}
                ):
                    return NavigationResult(False, observed, "关闭前地图页面身份不符",
                                            map_page_mode=detection.mode)
            remaining = max(0.0, end_at - monotonic())
            wait = min(2.0, remaining) if attempt == 0 and observed is None else remaining
            if card_number is None:
                confirmed = self._wait_for_current_sandbox(timeout=wait, retreat_field_battle=True)
            else:
                confirmed = self._wait_for_story_sandbox(int(card_number), timeout=wait)
            if confirmed.success:
                return NavigationResult(True, ScreenState.SANDBOX, "地图页面已关闭并稳定确认箱庭")
            if observed == ScreenState.SANDBOX or monotonic() >= end_at:
                break
        return NavigationResult(
            False, confirmed.state,
            f"关闭地图页面后未确认箱庭：{confirmed.message}",
            map_page_mode=detection.mode,
        )

    def _click_map_return(
        self, frame: np.ndarray, detection: MapPageDetection,
    ) -> ScreenState | None:
        """等待中若返回目标消失，交回实际页面状态供调用方确认。"""
        mode = detection.mode
        back = self.vision.match(frame, AREA_MAP_BACK_TEMPLATE)
        matched = self.vision.passes(back, AREA_MAP_BACK_TEMPLATE)
        if matched:
            self._status(
                "地图页面返回按钮",
                (
                    f"mode={mode.value}; center={back.center}; "
                    f"match={back.score:.3f}, pixel={back.pixel_score:.3f}, "
                    f"zncc={back.zncc_score:.3f}"
                ),
            )
            relative = back.center[0] / frame.shape[1], back.center[1] / frame.shape[0]
        else:
            if mode == MapPageMode.SANDBOX_LARGE_MAP:
                reference = SANDBOX_LARGE_MAP_RETURN_REFERENCE_POINT
                relative = SANDBOX_LARGE_MAP_RETURN_RELATIVE_POINT
            else:
                reference = TELEPORT_MAP_RETURN_REFERENCE_POINT
                relative = TELEPORT_MAP_RETURN_RELATIVE_POINT
            self._status(
                "地图页面返回按钮",
                (
                    f"mode={mode.value}; 模板未通过，仅在严格身份确认后使用"
                    f"标定点({reference[0]},{reference[1]})"
                ),
            )
        large_map = mode == MapPageMode.SANDBOX_LARGE_MAP
        header = self._field_map_identity(detection.header_text)
        rejected = None

        def reread_back():
            nonlocal rejected
            fresh = self.vision.capture()
            page = self._detect_map_page_mode(fresh)
            # 传送阵页标题固定为“移动魔法阵”，只核同一模式；大地图另核同一已知地名。
            if page.mode == mode and (not large_map or (
                    self._known_story_map_title_in_text(header)
                    and self._field_map_identity(page.header_text) == header)):
                target = self.vision.match(fresh, AREA_MAP_BACK_TEMPLATE)
                if self.vision.passes(target, AREA_MAP_BACK_TEMPLATE):
                    return target.center[0] / fresh.shape[1], target.center[1] / fresh.shape[0]
            rejected = (self.classify(fresh) if page.mode == MapPageMode.UNKNOWN
                        else self._screen_state_for_map_page_mode(page.mode))
            return None

        try:
            self.task.operate_click(*relative, after_sleep=SANDBOX_MAP_SETTLE_SECONDS,
                                    require_fresh_target=True, retry_target=reread_back)
        except InputTargetChanged:
            if rejected is None:
                raise
        return rejected

    def return_teleport_map_to_sandbox(self, card_number: int) -> NavigationResult:
        """Close a confirmed teleport page and re-confirm the requested story sandbox."""

        self._status("导航状态", "从传送阵地图返回卡带箱庭")
        return self._close_confirmed_map_page(
            {
                MapPageMode.DIRECT_TELEPORT,
                MapPageMode.GENERATE_TELEPORT,
            },
            card_number=int(card_number),
            timeout=None,
        )

    def _optional_match(self, frame: np.ndarray, spec: TemplateSpec) -> MatchResult | None:
        result = self.vision.match(frame, spec)
        return result if self.vision.passes(result, spec) else None

    @staticmethod
    def _area_map_teleport_color_ratios(
        frame: np.ndarray,
        result: MatchResult,
    ) -> tuple[float, float]:
        left, top = result.position
        width, height = result.size
        right = left + width
        bottom = top + height
        if (
            width <= 0
            or height <= 0
            or left < 0
            or top < 0
            or right > frame.shape[1]
            or bottom > frame.shape[0]
        ):
            return 0.0, 0.0
        crop = frame[top:bottom, left:right]
        if crop.ndim == 2:
            color = np.repeat(crop[:, :, None], 3, axis=2)
        else:
            color = crop[:, :, :3]
        pixels = color.astype(np.int16)
        channel_min = np.min(pixels, axis=2)
        channel_spread = np.max(pixels, axis=2) - channel_min
        center_x = (width - 1) / 2
        center_y = (height - 1) / 2
        radius = min(width, height) * AREA_MAP_TELEPORT_BRIGHT_RADIUS_RATIO
        y, x = np.ogrid[:height, :width]
        circle = (x - center_x) ** 2 + (y - center_y) ** 2 < radius**2
        if not np.any(circle):
            return 0.0, 0.0
        bright_neutral = (channel_min >= AREA_MAP_TELEPORT_BRIGHT_MINIMUM_GRAY) & (
            channel_spread <= AREA_MAP_TELEPORT_BRIGHT_MAXIMUM_SPREAD
        )
        purple = (
            np.minimum(pixels[..., 0], pixels[..., 2]) - pixels[..., 1]
            >= AREA_MAP_TELEPORT_PURPLE_MIN_CHANNEL_GAP
        )
        return float(np.mean(bright_neutral[circle])), float(np.mean(purple[circle]))

    def _map_teleports(
        self,
        frame: np.ndarray,
        templates: tuple[TemplateSpec, ...],
        *,
        status_name: str,
        skill_circle: bool = False,
    ) -> tuple[MatchResult, ...]:
        height, width = frame.shape[:2]
        cluster_radius = max(
            6,
            round(
                AREA_MAP_TELEPORT_CLUSTER_RADIUS
                * min(width / FHD_1080.width, height / FHD_1080.height)
            ),
        )
        candidates: list[MatchResult] = []
        for spec in templates:
            for result in self.vision.match_all(
                frame,
                spec,
                minimum_score=self.vision.threshold_for(spec),
                peak_radius=cluster_radius,
            ):
                bright_ratio, purple_ratio = self._area_map_teleport_color_ratios(
                    frame,
                    result,
                )
                accepted = (
                    self.vision.passes(result, spec)
                    and (
                        purple_ratio >= AREA_MAP_TELEPORT_PURPLE_MIN_RATIO
                        if skill_circle else (
                            bright_ratio >= AREA_MAP_TELEPORT_BRIGHT_NEUTRAL_RATIO
                            and purple_ratio < AREA_MAP_TELEPORT_PURPLE_MIN_RATIO
                        )
                    )
                )
                self._status(
                    status_name,
                    (
                        f"center={result.center}, match={result.score:.3f}, "
                        f"pixel={result.pixel_score:.3f}, "
                        f"zncc={result.zncc_score:.3f}, "
                        f"bright={bright_ratio:.3f}, purple={purple_ratio:.3f}, "
                        f"accepted={accepted}"
                    ),
                )
                if accepted:
                    candidates.append(result)
        independent: list[MatchResult] = []
        for candidate in sorted(candidates, key=lambda value: value.score, reverse=True):
            if any(
                (candidate.center[0] - kept.center[0]) ** 2
                + (candidate.center[1] - kept.center[1]) ** 2
                <= cluster_radius**2
                for kept in independent
            ):
                continue
            independent.append(candidate)
        return tuple(sorted(independent, key=lambda value: value.center))

    def _teleport_map_teleports(self, frame: np.ndarray) -> tuple[MatchResult, ...]:
        return self._map_teleports(
            frame,
            TELEPORT_MAP_TELEPORT_CIRCLE_TEMPLATES,
            status_name="传送阵地图传送阵候选",
        )

    @staticmethod
    def _select_map_teleport(teleports: tuple[MatchResult, ...]) -> MatchResult | None:
        """Choose the strongest already-validated teleport when several are visible."""
        if not teleports:
            return None
        return max(
            teleports,
            key=lambda value: (value.score, value.pixel_score, value.zncc_score),
        )

    @staticmethod
    def _target_keys_in_text(card: CardSpec, normalized_text: str) -> tuple[str, ...]:
        matches: list[tuple[int, str]] = []
        for target in card.targets:
            if any(
                (excluded := normalize_text(title)) and excluded in normalized_text
                for title in target.excludes
            ):
                continue
            title_lengths = [
                len(normalized_title)
                for title in target.titles
                if (normalized_title := normalize_text(title))
                and normalized_title in normalized_text
            ]
            if title_lengths:
                matches.append((max(title_lengths), target.key))
        if not matches:
            return ()
        longest = max(length for length, _key in matches)
        return tuple(sorted({key for length, key in matches if length == longest}))

    def _area_map_context(self, frame: np.ndarray, card: CardSpec) -> AreaMapContext:
        detection = self._detect_map_page_mode(frame)
        if not detection.mode.is_teleport_map:
            context = AreaMapContext(
                frame_shape=frame.shape,
                raw_text="",
                normalized_text="",
                map_page_mode=detection.mode,
                candidate_target_keys=(),
                resolved_target_key=None,
                left_arrow=None,
                right_arrow=None,
                teleports=(),
                overlap_arrow=None,
                back_button=None,
                confirmation_text=detection.header_text,
            )
            self._status(
                "区域地图",
                f"拒绝非传送页面模式={detection.mode.value}",
            )
            return context
        raw_text = self.vision.simplify(
            self.vision.ocr_text(
                frame,
                "传送阵地图名",
                relative_roi=TELEPORT_MAP_TITLE_OCR_RELATIVE_ROI,
            )
        )
        normalized_text = normalize_text(raw_text)
        target_keys = self._target_keys_in_text(card, normalized_text)
        context = AreaMapContext(
            frame_shape=frame.shape,
            raw_text=raw_text,
            normalized_text=normalized_text,
            map_page_mode=detection.mode,
            candidate_target_keys=target_keys,
            resolved_target_key=target_keys[0] if len(target_keys) == 1 else None,
            left_arrow=self._optional_match(frame, TELEPORT_MAP_FORWARD_TEMPLATE),
            right_arrow=self._optional_match(frame, TELEPORT_MAP_BACKWARD_TEMPLATE),
            teleports=self._teleport_map_teleports(frame),
            overlap_arrow=self._optional_match(frame, OVERLAP_ARROW_TEMPLATE),
            back_button=self._optional_match(frame, AREA_MAP_BACK_TEMPLATE),
            confirmation_text=detection.header_text,
            teleport_scope=detection.teleport_scope,
            skill_teleports=(
                self._map_teleports(
                    frame, (TELEPORT_MAP_SKILL_TEMPLATE,),
                    status_name="传送阵地图技能阵候选", skill_circle=True,
                ) if detection.mode == MapPageMode.DIRECT_TELEPORT else ()
            ),
        )
        self._status(
            "区域地图",
            (
                f"target={context.resolved_target_key or '-'}, "
                f"candidates={','.join(context.candidate_target_keys) or '-'}, "
                f"left={context.left_arrow is not None}, "
                f"right={context.right_arrow is not None}, "
                f"teleports={len(context.teleports)}, "
                f"mode={context.map_page_mode.value}, "
                f"scope={context.teleport_scope.value}, "
                f"title_ocr={context.raw_text or '-'}, "
                f"confirmation_ocr={context.confirmation_text or '-'}"
            ),
        )
        return context

    def _capture_area_map_context(self, card: CardSpec) -> AreaMapContext:
        return self._area_map_context(self.vision.capture(), card)

    def _wait_for_collection_teleport_map(
        self,
        card: CardSpec,
        timeout: float = TELEPORT_MAP_OPEN_TIMEOUT,
    ) -> AreaMapContext | NavigationResult:
        """Confirm a route target or a stable transit page before seeking a target."""
        end_at = monotonic() + max(0.0, timeout)
        last = None
        previous = None
        while monotonic() <= end_at:
            last = self._capture_area_map_context(card)
            if last.is_area_map:
                if len(last.candidate_target_keys) > 1:
                    return NavigationResult(
                        False,
                        ScreenState.AREA_MAP,
                        "传送阵地图标题同时命中多个目标",
                    )
                if last.resolved_target_key is not None:
                    return last
                if (
                    last.normalized_text
                    and previous is not None
                    and last.normalized_text == previous.normalized_text
                    and last.map_page_mode == previous.map_page_mode
                ):
                    return last
                previous = last
            else:
                previous = None
            self.task.sleep(AREA_MAP_CHANGE_INTERVAL)
        return NavigationResult(
            False,
            ScreenState.UNKNOWN,
            (
                "未在限定时间内通过移动魔法阵与地图名 OCR 确认传送阵地图："
                f"last_title={last.raw_text if last is not None else '-'}"
            ),
        )

    def _same_map_teleport_context(
        self, latest: AreaMapContext, context: AreaMapContext, target: CollectionMapTarget,
    ) -> bool:
        return (
            latest.map_page_mode == context.map_page_mode
            and latest.resolved_target_key == target.key
            and latest.teleport_scope == context.teleport_scope
        )

    def _wait_for_map_teleport(
        self,
        card: CardSpec,
        target: CollectionMapTarget,
        context: AreaMapContext,
    ) -> tuple[AreaMapContext, MatchResult | None, NavigationResult | None]:
        teleport = self._select_map_teleport(context.teleports or context.skill_teleports)
        if teleport is None:
            end_at = monotonic() + 2.0
            while monotonic() <= end_at:
                self.task.sleep(AREA_MAP_CHANGE_INTERVAL)
                latest = self._capture_area_map_context(card)
                if not self._same_map_teleport_context(latest, context, target):
                    return latest, None, NavigationResult(
                        False, ScreenState.UNKNOWN, "等待传送阵时地图身份或技能范围变化",
                    )
                context = latest
                teleport = self._select_map_teleport(context.teleports or context.skill_teleports)
                if teleport is not None:
                    break
        if teleport is None and context.overlap_arrow is not None:
            self.vision.click_client(
                context.overlap_arrow.center,
                context.frame_shape,
                after_sleep=AREA_MAP_CLICK_SETTLE_SECONDS,
            )
            latest = self._capture_area_map_context(card)
            if not self._same_map_teleport_context(latest, context, target):
                return latest, None, NavigationResult(
                    False, ScreenState.UNKNOWN, "展开传送阵后地图身份不符",
                )
            context = latest
            teleport = self._select_map_teleport(context.teleports or context.skill_teleports)
        if teleport is None:
            return context, None, NavigationResult(
                False,
                ScreenState.AREA_MAP,
                f"{target.title}未识别到传送阵地图传送阵，无法安全传送",
            )
        return context, teleport, None

    @staticmethod
    def _eligible_map_teleports(
        context: AreaMapContext, tried: list,
    ) -> list[tuple[MatchResult, list]]:
        for is_skill, kind in enumerate((context.teleports, context.skill_teleports)):
            eligible = []
            for candidate in sorted(kind, key=lambda value: value.score, reverse=True):
                point = (
                    candidate.center[0] / context.frame_shape[1],
                    candidate.center[1] / context.frame_shape[0],
                )
                previous = next((
                    entry for entry in tried
                    if abs(point[0] - entry[0][0])
                    < AREA_MAP_TELEPORT_CLUSTER_RADIUS / FHD_1080.width
                    and abs(point[1] - entry[0][1])
                    < AREA_MAP_TELEPORT_CLUSTER_RADIUS / FHD_1080.height
                ), None)
                if previous is None:
                    over_limit = len(tried) >= TELEPORT_DESTINATION_CANDIDATES or (
                        not is_skill
                        and sum(not entry[2] for entry in tried)
                        >= TELEPORT_DESTINATION_CANDIDATES - 1
                    )
                    if over_limit:
                        continue
                    previous = [point, 0, is_skill]
                if previous[1] < TELEPORT_DESTINATION_ATTEMPTS:
                    eligible.append((candidate, previous))
            if eligible:
                return eligible
        return []

    def _observe_map_teleport_outcome(
        self,
        card: CardSpec,
        target: CollectionMapTarget,
        context: AreaMapContext,
        *,
        sent: bool,
    ) -> tuple[NavigationResult | None, AreaMapContext, int]:
        observe_end_at = monotonic() + TELEPORT_MAP_TRAVEL_SETTLE_SECONDS
        retry_hits = 0
        while True:
            latest = self._capture_area_map_context(card)
            if not latest.is_area_map:
                if not sent:
                    return NavigationResult(
                        False, ScreenState.UNKNOWN, "传送确认未完成，页面已变化",
                    ), latest, retry_hits
                arrived = self._wait_for_story_sandbox(card.number)
                if not arrived.success:
                    return NavigationResult(
                        False, arrived.state,
                        f"传送到{target.title}后未确认剧情箱庭：{arrived.message}",
                    ), latest, retry_hits
                return self._confirm_collection_arrival(card, target), latest, retry_hits
            if not self._same_map_teleport_context(latest, context, target):
                return NavigationResult(
                    False, ScreenState.AREA_MAP, "传送重试前地图身份或技能范围变化",
                ), latest, retry_hits
            # A disappearing circle can precede the page transition. Only
            # retry a click after observing the target page remain usable.
            retry_hits = retry_hits + 1 if latest.teleports or latest.skill_teleports else 0
            if monotonic() >= observe_end_at:
                return None, latest, retry_hits
            self.task.sleep(max(
                0.0, min(AREA_MAP_CHANGE_INTERVAL, observe_end_at - monotonic()),
            ))

    def _click_collection_destination(
        self,
        card: CardSpec,
        target: CollectionMapTarget,
        context: AreaMapContext,
    ) -> NavigationResult:
        if (
            context.map_page_mode == MapPageMode.GENERATE_TELEPORT
            and context.teleport_scope != TeleportScope.CURRENT_CARTRIDGE
        ):
            return NavigationResult(False, ScreenState.AREA_MAP, "技能范围不允许跨地图选阵")
        if not context.map_page_mode.is_teleport_map:
            return NavigationResult(
                False,
                self._screen_state_for_map_page_mode(context.map_page_mode),
                f"页面模式{context.map_page_mode.value}不允许传送点击",
                map_page_mode=context.map_page_mode,
            )
        if context.resolved_target_key != target.key:
            return NavigationResult(
                False,
                ScreenState.AREA_MAP,
                f"传送前地图名不符：expected={target.title}, actual={context.raw_text or '-'}",
            )
        context, _teleport, error = self._wait_for_map_teleport(card, target, context)
        if error is not None:
            return error
        tried: list = []
        for _click in range(TELEPORT_DESTINATION_ATTEMPTS * TELEPORT_DESTINATION_CANDIDATES):
            eligible = self._eligible_map_teleports(context, tried)
            if not eligible:
                break
            teleport, entry = eligible[0]
            if entry not in tried:
                tried.append(entry)
            entry[1] += 1
            self._status(
                "传送阵地图传送阵点击中心",
                f"{target.title}：候选{tried.index(entry) + 1}，"
                f"第{entry[1]}次点击 {teleport.center}",
            )
            sent = self._click_teleport_map_destination(
                teleport, context.frame_shape, page_mode=context.map_page_mode,
            )
            result, latest, retry_hits = self._observe_map_teleport_outcome(
                card, target, context, sent=sent,
            )
            if result is not None:
                return result
            if retry_hits < MAP_PAGE_MODE_STABLE_HITS:
                return NavigationResult(
                    False, ScreenState.UNKNOWN,
                    f"传送到{target.title}后未确认切页或稳定可重试的传送阵",
                )
            context = latest
        return NavigationResult(
            False, ScreenState.AREA_MAP, f"{target.title}可用传送阵均未响应，已达有限重试上限",
        )

    def prepare_collection_main_area(
        self, card_id: str, *, via_hunting_ground: bool = False,
        current_target: CollectionMapTarget | None = None,
    ) -> NavigationResult:
        """Recover the registered starting map and verify the actual arrival."""
        card = CARD_BY_ID.get(card_id)
        if card is None or not card.collectable:
            return NavigationResult(False, ScreenState.UNKNOWN, f"非跑图卡带：{card_id}")
        return self._navigate_collection_target(
            card, card.targets[0], current_target=current_target,
        )


    def advance_collection_map(
        self, card_id: str, current_target: CollectionMapTarget,
        next_target: CollectionMapTarget,
    ) -> NavigationResult:
        card = CARD_BY_ID.get(card_id)
        if card is None or not card.collectable or next_target not in card.targets:
            return NavigationResult(False, ScreenState.UNKNOWN, f"非跑图卡带或地图：{card_id}")
        return self._navigate_collection_target(card, next_target, current_target=current_target)


    def _wait_for_area_map_change(
        self,
        card: CardSpec,
        previous: AreaMapContext,
    ) -> AreaMapContext | None:
        end_at = monotonic() + AREA_MAP_CHANGE_TIMEOUT
        while monotonic() <= end_at:
            current = self._capture_area_map_context(card)
            if (
                current.is_area_map
                and bool(current.normalized_text)
                and (
                    current.normalized_text != previous.normalized_text
                    or current.candidate_target_keys != previous.candidate_target_keys
                )
                and current.map_page_mode == previous.map_page_mode
            ):
                return current
            self.task.sleep(AREA_MAP_CHANGE_INTERVAL)
        return None

    def _move_area_map(
        self,
        card: CardSpec,
        context: AreaMapContext,
        direction: str,
        *,
        force: bool = False,
    ) -> AreaMapContext | None:
        if not context.map_page_mode.is_teleport_map or (
            context.map_page_mode == MapPageMode.GENERATE_TELEPORT
            and context.teleport_scope != TeleportScope.CURRENT_CARTRIDGE
        ):
            return None
        if not force and self._area_map_page_end(context, direction):
            state, fresh = self._area_map_page_state(card, context)
            if state == "moved":
                return fresh
            if state == "unknown" or self._area_map_page_end(fresh, direction):
                return None
            context = fresh
        for _attempt in range(2):
            remaining = getattr(self, "_collection_page_moves", None)
            if remaining is not None:
                if remaining <= 0:
                    self._status("导航恢复", "本次恢复的地图翻页预算已用尽")
                    return None
                self._collection_page_moves = remaining - 1
            arrow = context.right_arrow if direction == "right" else context.left_arrow
            if arrow is not None:
                center = arrow.center
            else:
                # 已确认传送页，白色箭头漏识别时使用本地标定位置，并核验实际翻页。
                x, y = TELEPORT_PAGE_ARROW_REFERENCE[direction]
                height, width = context.frame_shape[:2]
                center = (round(x * width / 1920), round(y * height / 1080))
            self.vision.click_client(
                center, context.frame_shape, after_sleep=AREA_MAP_CLICK_SETTLE_SECONDS,
            )
            changed = self._wait_for_area_map_change(card, context)
            if changed is not None:
                return changed
            state, fresh = self._area_map_page_state(card, context)
            if state == "moved":
                return fresh
            if state == "unknown" or (
                not force and self._area_map_page_end(fresh, direction)
            ):
                return None
            context = fresh
        return None

    def _area_map_page_state(self, card, previous) -> tuple[str, AreaMapContext]:
        current = self._capture_area_map_context(card)
        if (
            not current.is_area_map or not current.normalized_text
            or current.map_page_mode != previous.map_page_mode
        ):
            return "unknown", current
        if (
            current.normalized_text != previous.normalized_text
            or current.candidate_target_keys != previous.candidate_target_keys
        ):
            return "moved", current
        return "same", current

    @staticmethod
    def _area_map_page_end(context: AreaMapContext, direction: str) -> bool:
        if direction == "right":
            return context.right_arrow is None and context.left_arrow is not None
        return context.left_arrow is None and context.right_arrow is not None

    def _confirm_collection_arrival(self, card, target) -> NavigationResult:
        header = self._collection_field_title()
        if header is not None and self._target_keys_in_text(card, header) == (target.key,):
            return NavigationResult(True, ScreenState.SANDBOX,
                                    f"{card.card_id}/{target.key}/{target.title}")
        return NavigationResult(
            False, ScreenState.UNKNOWN if header is None else ScreenState.SANDBOX,
            f"实际落点未确认：目标={target.title}，实际={header or '-'}",
        )


    def wait_for_collection_field(self, frame=None) -> np.ndarray:
        """Recover encounters before accepting a stationary collection field."""
        self._last_field_battle_recovered = False
        frame = self.vision.capture() if frame is None else frame
        end_at = monotonic() + self._loading_timeout()
        battle_seen = False
        waiting = False
        idle = 0
        while monotonic() <= end_at:
            if self._black_frame(frame):
                idle = 0
            else:
                if self._field_battle_visible(frame):
                    if not battle_seen:
                        end_at = monotonic() + FIELD_BATTLE_TIMEOUT
                        battle_seen = True
                    idle = 0
                    frame = self._retreat_from_field_battle(frame, end_at=end_at, stop_walk=True)
                    self._last_field_battle_recovered = True
                    return frame
                elif self.classify(frame) == ScreenState.SANDBOX:
                    if self._walk_state(frame, field_confirmed=True) == "idle":
                        idle += 1
                        if not waiting or idle >= AUTO_MOVE_IDLE_READS:
                            self._last_field_battle_recovered = battle_seen
                            return frame
                    else:
                        idle = 0
                else:
                    idle = 0
                    # The first observed frame may already be the victory screen.
                    if self._leave_walk_battle_result(frame):
                        if not battle_seen:
                            end_at = monotonic() + FIELD_BATTLE_TIMEOUT
                            battle_seen = True
            waiting = True
            self.task.sleep(0.5)
            frame = self.vision.capture()
        message = "遭遇战恢复超时" if battle_seen else "采集前箱庭确认超时"
        raise RuntimeError(f"{message}，未确认返回静止箱庭，停止采集技能操作")

    def _field_battle_visible(self, frame: np.ndarray) -> bool:
        text = self.vision.ocr_text(
            frame, "采集遭遇战回合", relative_roi=FIELD_BATTLE_TURN_RELATIVE_ROI,
        )
        return re.search(r"\bTURN[\s.]*\d+\b", text, re.IGNORECASE) is not None

    def _field_retreat_action(self, boxes):
        """Resolve escape controls by their dialog/menu row, excluding headings."""
        text = normalize_text(" ".join(str(box.name) for box in boxes))
        controls = []
        for box in boxes:
            center = self._ocr_box_center(box)
            height = float(getattr(box, "height", 0) or 0)
            if center is not None and height > 0:
                controls.append((normalize_text(str(box.name)), center, height))
        escapes = [control for control in controls if control[0] == "逃跑"]
        cancels = [control for control in controls if control[0] == "取消"]

        def same_row(left, right):
            return (
                right[1][0] > left[1][0]
                and abs(right[1][1] - left[1][1]) <= max(left[2], right[2]) * 0.6
            )

        question = "放弃战斗逃跑" in text
        if question or cancels:
            candidates = [
                escape[1] for cancel in cancels for escape in escapes
                if question and same_row(cancel, escape)
            ]
            stage = "confirm"
        else:
            companions = [control for control in controls if control[0] in {"重新挑战", "点击继续"}]
            candidates = [
                escape[1] for escape in escapes
                if len(escapes) == 1 and any(control[0] == "暂停" for control in controls)
                and any(same_row(escape, companion) for companion in companions)
            ]
            stage = "escape"
        return (stage, candidates[0]) if len(candidates) == 1 else (None, None)

    def _invoke_navigation_escape_handler(self, frame: np.ndarray) -> np.ndarray:
        handler = getattr(self, "_navigation_escape_handler", None)
        if not callable(handler):
            return frame
        try:
            handler(frame)
        except (TaskDisabledException, FinishedException, InputTargetChanged):
            raise
        except RuntimeError as exc:
            self._status("导航逃脱压制", f"已跳过：{exc}")
            log_warning = getattr(self.task, "log_warning", None)
            if callable(log_warning):
                log_warning(f"跑图：导航逃脱后即时压制未完成，继续导航：{exc}")
        return self.vision.capture()

    def _select_retreat_stage(
        self, frame: np.ndarray, *, confirmed: bool,
    ) -> tuple[str | None, tuple[int, int] | None, list[tuple[int, int]]]:
        boxes = self.vision.ocr_boxes(frame, "采集战斗逃跑")
        exits = [
            point for box in boxes
            if normalize_text(str(box.name)) == "逃跑"
            and (point := self._ocr_box_center(box)) is not None
        ]
        stage, point = self._field_retreat_action(boxes)
        if stage == "escape" and confirmed:
            stage, point = None, None
        if stage is None and not exits and not confirmed and self._field_battle_visible(frame):
            stage = "pause"
            point = (
                round(frame.shape[1] * FIELD_BATTLE_PAUSE_POINT[0]),
                round(frame.shape[0] * FIELD_BATTLE_PAUSE_POINT[1]),
            )
        return stage, point, exits

    def _execute_retreat_stage(
        self,
        frame: np.ndarray,
        stage: str,
        point: tuple[int, int],
        attempts: dict[str, int],
    ) -> bool:
        max_attempts = (
            FIELD_RETREAT_PAUSE_ATTEMPTS if stage == "pause" else FIELD_RETREAT_ATTEMPTS
        )
        if attempts[stage] >= max_attempts:
            raise RuntimeError(f"遭遇战退出失败：{stage}点击后未确认切页，停止采集")
        attempts[stage] += 1
        self._status("导航状态", {
            "pause": "遭遇战：打开暂停菜单",
            "escape": "遭遇战：点击逃跑",
            "confirm": "遭遇战：确认逃跑",
        }[stage])
        self.vision.click_client(point, frame.shape, after_sleep=1.0)
        return stage == "confirm"

    def _retreat_from_field_battle(
        self, frame: np.ndarray, *, end_at: float | None = None, stop_walk: bool = False,
    ) -> np.ndarray:
        """Follow pause, escape and its confirmation using fresh observations."""
        deadline = monotonic() + FIELD_RETREAT_TIMEOUT
        end_at = deadline if end_at is None else min(end_at, deadline)
        attempts = {"pause": 0, "escape": 0, "confirm": 0}
        confirmed = False
        field_hits = 0
        while monotonic() <= end_at:
            if self._black_frame(frame):
                field_hits = 0
                self.task.sleep(0.5)
                frame = self.vision.capture()
                continue
            if confirmed and self.classify(frame) == ScreenState.SANDBOX:
                walk = self._walk_state(frame, field_confirmed=True) if stop_walk else "idle"
                field_hits = field_hits + 1 if walk == "idle" else 0
                if field_hits >= AUTO_MOVE_IDLE_READS:
                    self._field_escape_count = getattr(self, "_field_escape_count", 0) + 1
                    return self._invoke_navigation_escape_handler(frame)
                if walk == "moving":
                    self._cancel_walk()
                self.task.sleep(0.15)
                frame = self.vision.capture()
                continue
            stage, point, exits = self._select_retreat_stage(frame, confirmed=confirmed)
            if stage is not None:
                field_hits = 0
                if self._execute_retreat_stage(frame, stage, point, attempts):
                    confirmed = True
            elif not exits and self.classify(frame) == ScreenState.SANDBOX:
                walk = self._walk_state(frame, field_confirmed=True) if stop_walk else "idle"
                field_hits = field_hits + 1 if walk == "idle" else 0
                if field_hits >= AUTO_MOVE_IDLE_READS:
                    return frame
                if walk == "moving":
                    self._cancel_walk()
            else:
                field_hits = 0
                self._leave_walk_battle_result(frame)
            self.task.sleep(0.5)
            frame = self.vision.capture()
        raise RuntimeError("遭遇战退出超时，未确认返回箱庭，停止采集")

    def _recover_navigation_battle(self, frame) -> NavigationResult | None:
        if not self._field_battle_visible(frame):
            if not self._leave_walk_battle_result(frame):
                return None
            frame = self.vision.capture()
        try:
            self._retreat_from_field_battle(frame, stop_walk=True)
        except (TaskDisabledException, FinishedException, InputTargetChanged):
            raise
        except RuntimeError as exc:
            return NavigationResult(False, ScreenState.UNKNOWN, f"导航恢复退出遭遇战失败：{exc}")
        return NavigationResult(True, ScreenState.SANDBOX, "遭遇战结束并稳定确认剧情卡带箱庭")

    def _check_field_hud_interruption(
        self,
        frame: np.ndarray,
        *,
        failure_message: str,
        interrupted_hits: int,
        last_interrupted_kind: str,
    ) -> tuple[int, str, NavigationResult | None, bool]:
        detector = getattr(self, "_detect_game_session_interruption", None)
        interrupted = detector(frame) if callable(detector) else None
        if interrupted is None:
            return 0, "", None, False
        kind, reason = interrupted
        interrupted_hits = interrupted_hits + 1 if kind == last_interrupted_kind else 1
        if interrupted_hits >= GAME_SESSION_INTERRUPTED_STABLE_HITS:
            report_user_action(self.task, reason)
            return interrupted_hits, kind, NavigationResult(
                False,
                ScreenState.UNKNOWN,
                f"{failure_message}；{reason}",
                retryable=False,
            ), False
        return interrupted_hits, kind, None, True

    def _retry_card_menu_in_hud_wait(
        self,
        frame: np.ndarray | None,
        *,
        failure_message: str,
        retry_card_menu,
        saw_loading: bool,
        card_menu_hits: int,
        card_menu_retries: int,
        last_card_click_at: float,
    ) -> tuple[int, int, float, NavigationResult | None, bool]:
        if frame is not None and network_spinner_visible(frame):
            return 0, card_menu_retries, max(last_card_click_at, monotonic()), None, False
        if saw_loading or frame is None:
            return card_menu_hits, card_menu_retries, last_card_click_at, None, False
        card_menu_hits += 1
        can_retry = (
            card_menu_retries < STORY_CARD_MAX_RETRIES
            and card_menu_hits >= STORY_CARD_RETRY_CONSECUTIVE_FRAMES
            and monotonic() - last_card_click_at >= STORY_CARD_RETRY_WAIT_SECONDS
        )
        if not can_retry:
            return card_menu_hits, card_menu_retries, last_card_click_at, None, False
        retried = retry_card_menu(frame)
        if retried is None:
            return card_menu_hits, card_menu_retries, last_card_click_at, NavigationResult(
                False,
                ScreenState.CARD_MENU,
                f"{failure_message}；卡带补点前角标未确认，停止补点",
            ), False
        if retried:
            return 0, card_menu_retries + 1, monotonic(), None, True
        return card_menu_hits, card_menu_retries, last_card_click_at, None, False

    def _handle_field_hud_special_pages(
        self, *, last_state: ScreenState, remaining: float,
    ) -> tuple[NavigationResult | None, bool]:
        if remaining <= 0:
            return None, False
        reward = self.task._handle_recent_cartridge_special_pages(
            timeout=min(RECENT_CARTRIDGE_SPECIAL_PAGE_SECONDS, remaining / 4),
            allow_pvp_pages=False,
        )
        if reward is CartridgeSpecialPageResult.BLOCKED:
            return NavigationResult(False, last_state, "卡带奖励弹窗关闭未确认"), False
        if reward in (
            CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED,
            CartridgeSpecialPageResult.BLOCKED_BG_RUNNING,
        ):
            return NavigationResult(False, last_state, "后台 PVP 仍在进行，停止本次卡带入场"), False
        if reward is CartridgeSpecialPageResult.REPEAT_RESULT_SEEN:
            self._wait_for_cartridge_home()
            return NavigationResult(False, last_state, "已转交主页收取战报，请重试卡带入场"), False
        return None, reward is CartridgeSpecialPageResult.HANDLED

    def _wait_for_field_hud(
        self,
        *,
        timeout: float,
        interval: float,
        success_message: str,
        failure_message: str,
        handle_intermediate: bool = False,
        retreat_field_battle: bool = False,
        retry_card_menu=None,
    ) -> NavigationResult:
        """通过连续箱庭 HUD 画面确认入场，不依赖玩家的技能分组。

        技能栏由采集步骤单独识别；入场遭遇战恢复后仍须确认箱庭。
        """
        stall = max(0.0, timeout)
        started_at = monotonic()
        end_at = started_at + stall
        # 自动移动期间延长场景等待，但不得超过行走总上限。
        walk_cap = end_at + SANDBOX_NAVIGATION_WALK_TIMEOUT
        hits = 0
        last_state = ScreenState.UNKNOWN
        confirmation_extended = False
        saw_loading = False
        card_menu_hits = 0
        card_menu_retries = 0
        last_card_click_at = started_at
        interrupted_hits = 0
        last_interrupted_kind = ""
        while True:
            if monotonic() > end_at:
                if not hits or confirmation_extended:
                    break
                # 截图恢复或慢识别可能耗尽预算；已有箱庭证据时只补一次双帧复核窗口。
                confirmation_extended = True
                end_at = monotonic() + FIELD_HUD_CONFIRMATION_GRACE_SECONDS
                self._status("箱庭确认等待", "已识别箱庭，继续限时复核下一帧")
            frame = self.vision.capture()
            loading = frame is not None and self._black_frame(frame)
            if (
                handle_intermediate and frame is not None and not loading
                and self._field_battle_visible(frame)
            ):
                try:
                    self._retreat_from_field_battle(
                        frame, end_at=monotonic() + FIELD_RETREAT_TIMEOUT, stop_walk=True,
                    )
                except (TaskDisabledException, FinishedException, InputTargetChanged):
                    raise
                except RuntimeError as exc:
                    return NavigationResult(False, ScreenState.UNKNOWN, f"{failure_message}；{exc}")
                return NavigationResult(True, ScreenState.SANDBOX, success_message)
            # 黑屏加载帧直接分类，省去主页和箱庭识别开销。
            last_state = ScreenState.LOADING if loading else self.classify(frame)
            if loading or last_state == ScreenState.LOADING:
                saw_loading = True
                card_menu_hits = 0
            elif last_state != ScreenState.CARD_MENU:
                card_menu_hits = 0
            self._status("导航状态", last_state.value)
            if retreat_field_battle and last_state == ScreenState.UNKNOWN and frame is not None:
                recovered = self._recover_navigation_battle(frame)
                if recovered is not None:
                    return recovered
            if last_state == ScreenState.SANDBOX:
                interrupted_hits = 0
                last_interrupted_kind = ""
                hits += 1
                if hits >= TRADE_CARD_SANDBOX_HITS:
                    return NavigationResult(True, last_state, success_message)
                if interval > 0:
                    self.task.sleep(interval)
                continue
            hits = 0
            if last_state == ScreenState.UNKNOWN and not loading and frame is not None:
                interrupted_hits, last_interrupted_kind, result, should_sleep = (
                    self._check_field_hud_interruption(
                        frame,
                        failure_message=failure_message,
                        interrupted_hits=interrupted_hits,
                        last_interrupted_kind=last_interrupted_kind,
                    )
                )
                if result is not None:
                    return result
                if should_sleep:
                    if interval > 0:
                        self.task.sleep(interval)
                    continue
            else:
                interrupted_hits = 0
                last_interrupted_kind = ""
            if (
                last_state != ScreenState.LOADING
                and frame is not None
                and self._auto_moving(frame)
            ):
                end_at = min(max(end_at, monotonic() + stall), walk_cap)
            if handle_intermediate and last_state != ScreenState.LOADING:
                if retry_card_menu is not None and last_state == ScreenState.CARD_MENU:
                    (
                        card_menu_hits,
                        card_menu_retries,
                        last_card_click_at,
                        result,
                        should_continue,
                    ) = self._retry_card_menu_in_hud_wait(
                        frame,
                        failure_message=failure_message,
                        retry_card_menu=retry_card_menu,
                        saw_loading=saw_loading,
                        card_menu_hits=card_menu_hits,
                        card_menu_retries=card_menu_retries,
                        last_card_click_at=last_card_click_at,
                    )
                    if result is not None:
                        return result
                    if should_continue:
                        continue
                if self._handle_story_card_intermediate(frame):
                    continue
                result, handled = self._handle_field_hud_special_pages(
                    last_state=last_state, remaining=max(0.0, end_at - monotonic()),
                )
                if result is not None:
                    return result
                if handled:
                    continue
            if interval > 0:
                self.task.sleep(interval)
        return NavigationResult(
            False, last_state,
            f"{failure_message}；最后界面={last_state.value}；"
            f"连续箱庭={hits}/{TRADE_CARD_SANDBOX_HITS}；耗时={monotonic() - started_at:.1f}s",
        )

    def _walk_text(self, frame: np.ndarray) -> str | None:
        """Read the walk banner; None denotes an OCR failure rather than an empty banner."""
        try:
            text = self.vision.ocr_text(
                frame, "箱庭自动移动", relative_roi=AUTO_MOVE_TEXT_RELATIVE_ROI,
                raise_on_error=True,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return None
        return normalize_text(self.vision.simplify(str(text)))

    def _walk_caught(self, text: str) -> bool:
        caught = any(word in text for word in WALK_CAUGHT_KEYWORDS)
        if caught:
            self._status("导航状态", "自动移动被巡逻发现，角色被驱逐回入口")
        return caught

    def _walk_flags(self, frame: np.ndarray) -> tuple[bool, bool]:
        """(walking, caught): "自动移动中" shows / a field patrol's words
        (WALK_CAUGHT_KEYWORDS) show.  Both at once right after an expulsion:
        the toast is still up while the game walks on."""
        text = self._walk_text(frame)
        if text is None:
            return False, False
        return "移动中" in text, self._walk_caught(text)

    def _walk_state(self, frame: np.ndarray, *, field_confirmed: bool = False) -> str:
        """Classify walk blockers before banners; unreadable observations stay unknown."""
        text = self._walk_text(frame)
        if text is None:
            return "unknown"
        if all(word in text for word in CONSUMABLE_INVENTORY_FULL_KEYWORDS):
            return "inventory_full"
        if self._walk_caught(text):
            return "caught"
        if "移动中" in text:
            return "moving"
        if field_confirmed or self.classify(frame) == ScreenState.SANDBOX:
            return "idle"
        return "unknown"

    def _auto_moving(self, frame: np.ndarray) -> bool:
        """"自动移动中" shows: the game is walking the character somewhere."""
        return self._walk_flags(frame)[0]

    def _wait_auto_move_finished(self, timeout: float, *, returning_to_portal=False) -> str:
        """等待可自动续走的路线结束，背包满时关闭提示并停止任务。

        被驱逐后游戏会重新加载并继续移动；横幅、加载和巡逻提示均消失后再确认停止。
        """

        end_at = monotonic() + max(0.0, timeout)
        idle = 0
        expulsions = 0
        # 加载、漏读和未确认续走的帧可能夹在同一次驱逐提示之间。
        caught = False
        result = "timeout"
        while monotonic() <= end_at:
            frame = self.vision.capture()
            if self._black_frame(frame):
                idle = 0
                self._status("导航状态", "加载中，等待自动移动继续")
            else:
                walk_state = self._walk_state(frame)
                if walk_state == "inventory_full":
                    self._click_auto_move_dialog_button(frame, "确认")
                    message = "消耗品背包已满，无法进入战斗区域；请清理背包后重新运行"
                    report_user_action(
                        self.task,
                        "消耗品背包已满，无法进入战斗区域",
                        "请清理消耗品背包后重新运行",
                    )
                    self._status("导航状态", message)
                    self.task.log_warning(message)
                    raise RuntimeError(message)
                if walk_state in {"moving", "caught"}:
                    idle = 0
                    if walk_state == "caught" and not caught:
                        expulsions += 1
                        if expulsions >= WALK_PATROL_EXPULSION_LIMIT:
                            self._status("导航状态", WALK_PATROL_LIMIT_MESSAGE)
                            result = "patrol_limit"
                            break
                        self._status("导航状态", "被巡逻发现，等游戏自己继续走")
                    caught = walk_state == "caught"
                elif walk_state == "idle":
                    idle += 1
                    if idle >= AUTO_MOVE_IDLE_READS:
                        return "done"
                else:
                    # A loading screen with art (not black), a dialog...
                    idle = 0
                    if self._field_battle_visible(frame):
                        self._retreat_from_field_battle(frame, end_at=end_at)
                    elif (
                        returning_to_portal
                        and self._detect_map_page_mode(frame).mode == MapPageMode.DIRECT_TELEPORT
                    ):
                        return "portal"
                    else:
                        self._leave_walk_battle_result(frame)
            self.task.sleep(0.5)
        if result == "timeout":
            self._status("导航状态", f"自动移动{timeout:.0f}秒仍未结束，停止本次徒步")
            if returning_to_portal:
                return result
        self._cancel_walk(settle_timeout=SANDBOX_NAVIGATION_CONFIRM_TIMEOUT)
        return result

    def _leave_walk_battle_result(self, frame: np.ndarray) -> bool:
        text = normalize_text(self.vision.ocr_text(frame, "徒步战斗结果"))
        if not any(word in text for word in ("victory", "胜利", "战斗胜利")):
            return False
        boxes = self.vision.ocr_boxes(
            frame, "徒步战斗离开", relative_roi=(0.25, 0.55, 1.0, 1.0),
        )
        exits = [box for box in boxes if normalize_text(str(box.name)) == "离开"]
        if len(exits) != 1 or (point := self._ocr_box_center(exits[0])) is None:
            return False
        self.vision.click_client(point, frame.shape, after_sleep=1.0)
        return True

    def _cancel_walk(self, *, settle_timeout: float = 0.0) -> bool:
        """Cancel on a confirmed field, allowing time for a patrol reload to finish."""
        end_at = monotonic() + settle_timeout
        stopped = False
        attempts = idle = 0
        while attempts < AUTO_MOVE_CANCEL_ATTEMPTS:
            frame = self.vision.capture()
            state = "unknown"
            if not self._black_frame(frame) and self.classify(frame) == ScreenState.SANDBOX:
                state = self._walk_state(frame, field_confirmed=True)
            if state == "moving":
                self._status("导航状态", "取消自动移动")
                height, width = frame.shape[:2]
                x, y = AUTO_MOVE_CANCEL_REFERENCE_POINT
                self.vision.click_client(
                    (round(x * width / FHD_1080.width), round(y * height / FHD_1080.height)),
                    frame.shape,
                    after_sleep=0.8,
                )
                attempts += 1
                idle = 0
                stopped = True
                continue
            idle = idle + 1 if state == "idle" else 0
            if idle >= AUTO_MOVE_IDLE_READS or monotonic() >= end_at:
                break
            self.task.sleep(0.5)
        return stopped

    @staticmethod
    def _black_frame(frame) -> bool:
        try:
            return float(np.percentile(frame[..., :3], 95)) < TELEPORT_LOADING_DARK_P95
        except (AttributeError, TypeError, IndexError, ValueError):
            return False

    def _seek_collection_page(
        self,
        card: CardSpec,
        context: AreaMapContext,
        target: CollectionMapTarget,
    ) -> AreaMapContext | NavigationResult:
        """根据地图标题查找目标页，在限定次数内向两侧扫描。

        起始页可能是狩猎场或路线外地图；已知当前位置时按目标顺序决定优先方向。
        """

        if (
            context.map_page_mode == MapPageMode.GENERATE_TELEPORT
            and context.teleport_scope != TeleportScope.CURRENT_CARTRIDGE
        ):
            return NavigationResult(False, ScreenState.AREA_MAP, "当前技能范围不允许翻页")
        if context.resolved_target_key == target.key:
            return context
        keys = [item.key for item in card.targets]
        if context.resolved_target_key in keys:
            ahead = keys.index(target.key) > keys.index(context.resolved_target_key)
            directions = ("right", "left") if ahead else ("left", "right")
        elif target.key == keys[0]:
            # 位置未知而目标是路线起点时，先向左查找，未命中再反向扫描。
            directions = ("left", "right")
        else:
            directions = ("right", "left")
        start = context
        for direction in directions:
            current = start
            seen = {current.normalized_text}
            for _ in range(TELEPORT_MAP_SEEK_LIMIT):
                changed = self._move_area_map(card, current, direction)
                if changed is None:
                    break  # no arrow or no change: this end of the list
                if changed.normalized_text in seen:
                    break
                seen.add(changed.normalized_text)
                current = changed
                if current.resolved_target_key == target.key:
                    return current
            start = current
        # 单侧箭头漏识别可能被当作尽头；最后沿优先方向按标定点限次复核。
        seen = {start.normalized_text}
        for _ in range(TELEPORT_MAP_SEEK_LIMIT):
            changed = self._move_area_map(card, start, directions[0], force=True)
            if changed is None or changed.normalized_text in seen:
                break
            seen.add(changed.normalized_text)
            start = changed
            if start.resolved_target_key == target.key:
                return start
        return NavigationResult(
            False,
            ScreenState.AREA_MAP,
            f"传送阵地图左右翻页都未找到{target.title}：last={start.raw_text or '-'}",
        )

    def _open_collection_target_map(
        self, card: CardSpec,
    ) -> tuple[str | None, str | None]:
        """Open the area map once and resolve its target key while keeping the map open."""
        if "current_collection_target" in self.__dict__:
            return self.current_collection_target(card), None
        if not self.ensure_small_minimap():
            return None, None
        header = self._open_field_map()
        keys = self._target_keys_in_text(card, header) if header is not None else ()
        key = keys[0] if len(keys) == 1 else None
        self._status("区域地图", f"当前位置 {header or '-'} -> {key or '-'}")
        return key, header

    def current_collection_target(self, card: CardSpec) -> str | None:
        header = self._collection_field_title()
        keys = self._target_keys_in_text(card, header) if header is not None else ()
        self._status(
            "区域地图", f"当前位置 {header or '-'} -> {keys[0] if len(keys) == 1 else '-'}",
        )
        return keys[0] if len(keys) == 1 else None


    def _open_teleport_map_anywhere(
        self, card: CardSpec | None = None, *, target: CollectionMapTarget | None = None,
        resume_after_skill: bool = False,
    ) -> NavigationResult:
        """Choose a confirmed teleport entry for the current cartridge."""
        entered = getattr(self, "_entered_card_id", None)
        if card is not None and entered is not None and entered != card.card_id:
            return NavigationResult(False, ScreenState.UNKNOWN, "实际入场卡带与传送请求不符")
        skill_first = card is not None and target is not None and (
            card.card_id in TELEPORT_SKILL_FIRST_CARD_IDS
        )
        if resume_after_skill:
            opened = NavigationResult(False, ScreenState.UNKNOWN)
            failures = []
        else:
            opened = self.open_teleport_map_from_sandbox()
            if opened.success:
                return opened
            failures = [opened.message]
        if skill_first and not resume_after_skill:
            ready = self._restore_navigation_field()
            if not ready.success:
                return NavigationResult(False, ready.state, "；".join([*failures, ready.message]))
            opened = self._open_teleport_skill(card)
            if opened.success:
                return opened
            failures.append(opened.message)
        # 返城有明确的NPC落点；去其他目标时先保留当前地图，避免绕回无阵安全区。
        if not skill_first and (card is None or target != card.targets[0]):
            ready = self._restore_navigation_field()
            if not ready.success:
                return NavigationResult(False, ready.state, "；".join([*failures, ready.message]))
            self._status("导航恢复", f"{card.card_id if card else '-'}；优先返回本图传送阵")
            opened = self._walk_to_circle_neighbour(card)
            if opened is None:
                opened = self._walk_to_sandbox_teleport_interaction()
            if opened.success or not opened.retryable:
                return opened
            failures.append(f"本图回阵：{opened.message}")
        town_first = card is not None and (
            target == card.targets[0] or card.card_id in RESTART_NAV_ENTRIES
        )
        entries = ((TOWN_NPC_NAV_ENTRY, HUNTING_GROUND_NAV_ENTRY) if town_first
                   else (HUNTING_GROUND_NAV_ENTRY, TOWN_NPC_NAV_ENTRY))
        for entry in entries:
            ready = self._restore_navigation_field()
            if not ready.success:
                return NavigationResult(False, ready.state, "；".join([*failures, ready.message]))
            self._status("导航恢复", f"{card.card_id if card else '-'}；快速移动={entry}")
            if self._travel_via_nav_menu(entry) is None:
                failures.append(f"{entry}：{self._navigation_failure or '未到达'}")
                continue
            actual = self._collection_field_title()
            if actual is None:
                failures.append(f"{entry}后实际地图未知")
                continue
            if target is not None and self._target_keys_in_text(card, actual) == (target.key,):
                return NavigationResult(
                    True, ScreenState.SANDBOX, f"经{entry}核实到达{target.title}",
                )
            if entry == HUNTING_GROUND_NAV_ENTRY and not self._hunting_ground_field():
                failures.append(f"{entry}落点未通过狩猎场控件核验：{actual}")
                continue
            opened = self._walk_to_circle_neighbour(card)
            if opened is None:
                opened = self._open_hunting_ground_portal()
            if opened.success or not opened.retryable:
                return opened
            failures.append(f"{entry}：{opened.message}")
        ready = self._restore_navigation_field()
        if not ready.success:
            return NavigationResult(False, ready.state, "；".join([*failures, ready.message]))
        if card is not None and not skill_first:
            opened = self._open_teleport_skill(card)
            if opened.success:
                return opened
            failures.append(opened.message)
        return NavigationResult(False, opened.state, "；".join(failures),
                                map_page_mode=opened.map_page_mode)


    def _walk_to_circle_neighbour(self, card: CardSpec | None) -> NavigationResult | None:
        if card is None:
            return None
        current = self.current_collection_target(card)
        neighbour = COLLECTION_CIRCLE_APPROACHES.get((card.card_id, current))
        if neighbour is None:
            return None
        origin = next(item for item in card.targets if item.key == current)
        destination = next(item for item in card.targets if item.key == neighbour)
        moved = self._walk_to_collection_map(card, origin, destination)
        return self._open_hunting_ground_portal() if moved.success else moved


    def _open_hunting_ground_portal(self) -> NavigationResult:
        opened = self.open_teleport_map_from_sandbox()
        if opened.success or opened.state != ScreenState.SANDBOX:
            return opened
        ready = self._restore_navigation_field()
        if not ready.success:
            return ready
        walked = self._walk_to_sandbox_teleport_interaction()
        if walked.success:
            return walked
        return NavigationResult(
            False, walked.state, f"{opened.message}；{walked.message}",
            map_page_mode=walked.map_page_mode, retryable=walked.retryable,
        )


    def _hunting_ground_field(self) -> bool:
        frame = self.vision.capture()
        if self.classify(frame) != ScreenState.SANDBOX:
            return False
        text = normalize_text(self.vision.simplify(
            self.vision.ocr_text(frame, "狩猎场控制栏"),
        ))
        return "离开" in text and any(word in text for word in ("自动狩猎", "更改"))

    def _open_nav_menu_for_entries(
        self, entries: tuple[str, ...],
    ) -> tuple[str, tuple[int, int], tuple[int, ...]] | None:
        for attempt in range(NAV_MENU_OPEN_ATTEMPTS):
            if not self.vision.click_template(
                MERCHANT_NAV_GUIDE_TEMPLATE, timeout=MERCHANT_NAV_GUIDE_TIMEOUT, after_sleep=0.8
            ):
                frame = self.vision.capture()
                state = self.classify(frame)
                if state != ScreenState.SANDBOX:
                    recovered = (
                        self._recover_navigation_battle(frame)
                        if state == ScreenState.UNKNOWN and not self._black_frame(frame)
                        else None
                    )
                    if recovered is not None and recovered.success:
                        self._navigation_menu_open = False
                        continue
                    self._navigation_failure = (
                        recovered.message if recovered is not None
                        else "未确认箱庭导航入口，未执行点击"
                    )
                    return None
                self.task.operate_click(
                    FIELD_NAV_MENU_REFERENCE_POINT[0] / FHD_1080.width,
                    FIELD_NAV_MENU_REFERENCE_POINT[1] / FHD_1080.height,
                    after_sleep=0.8,
                )
            self._navigation_menu_open = True
            choice = self._nav_menu_choice(entries)
            if choice is not None:
                return choice
            # 菜单按钮是开关；列表文字仍在时不能再次点击入口。
            frame = self.vision.capture()
            _, menu_text = self._nav_menu_entries(frame, entries, ocr_scale=2.0)
            if menu_text:
                return None
            guide = self.vision.match(frame, MERCHANT_NAV_GUIDE_TEMPLATE)
            if not self.vision.passes(guide, MERCHANT_NAV_GUIDE_TEMPLATE):
                return None
            self._status(
                "导航状态", f"导航列表未打开（{attempt + 1}/{NAV_MENU_OPEN_ATTEMPTS}）",
            )
        return None

    def _click_nav_menu_destination(
        self, entry: str, point: tuple[int, int], shape: tuple[int, ...],
    ) -> str:
        outcome = "menu"
        for attempt in range(NAV_DESTINATION_ATTEMPTS):
            self.vision.click_client(point, shape, after_sleep=0.8)
            outcome = self._confirm_travel(entry)
            if outcome != "menu" or attempt + 1 == NAV_DESTINATION_ATTEMPTS:
                break
            choice = self._nav_menu_choice((entry,))
            if choice is None:
                break
            _, point, shape = choice
        return outcome

    def _can_retry_nav_escape(self, travel_attempt: int) -> bool:
        if travel_attempt > 0:
            return False
        limit = getattr(self, "_collection_navigation_escape_limit", None)
        return limit is None or getattr(self, "_field_escape_count", 0) < limit

    def _recover_nav_battle_outcome(self, entry: str, *, travel_attempt: int) -> bool:
        self._navigation_menu_open = False
        frame = self.vision.capture()
        recovered = self._recover_navigation_battle(frame)
        if recovered is None:
            recovered = self._restore_navigation_field()
        if not recovered.success:
            self._navigation_failure = recovered.message
            return False
        if self._can_retry_nav_escape(travel_attempt):
            self._status(
                "导航状态", f"前往{entry}时遭遇战斗已逃脱，重新尝试前往{entry}",
            )
            return True
        self._navigation_failure = f"前往{entry}途中遭遇战斗并已逃脱"
        return False

    def _travel_via_nav_menu(self, *entries: str, field_confirmed: bool = False) -> str | None:
        """The minimap's ≡ menu -> the first of ``entries`` it lists (狩猎场,
        or a town NPC such as 艾琳) -> 确认, then the field once the trip (and
        any walk after it) ends.  The entry travelled to, or None."""

        attempted = getattr(self, "_collection_navigation_entries", None)
        if attempted is not None:
            entries = tuple(entry for entry in entries if entry not in attempted)
            if not entries:
                self._navigation_failure = "本轮快速移动入口已尝试完毕"
                return None
            attempted.update(entries)
        wanted = "、".join(entries)
        self._navigation_failure = ""
        for travel_attempt in range(2):
            skip_restore = (
                field_confirmed
                and travel_attempt == 0
                and not getattr(self, "_navigation_menu_open", False)
                and self.classify(self.vision.capture()) == ScreenState.SANDBOX
            )
            if not skip_restore:
                ready = self._restore_navigation_field()
                if not ready.success:
                    self._navigation_failure = ready.message
                    return None
            if HUNTING_GROUND_NAV_ENTRY in entries and self._hunting_ground_field():
                self._status("导航状态", "已确认狩猎场，直接寻找当前场地的传送阵")
                return HUNTING_GROUND_NAV_ENTRY
            choice = self._open_nav_menu_for_entries(entries)
            if choice is None:
                self._navigation_failure = self._navigation_failure or f"导航菜单未稳定读到{wanted}"
                self.task.log_warning(f"跑图：{self._navigation_failure}。")
                return None
            entry, point, shape = choice
            escapes_before = getattr(self, "_field_escape_count", 0)
            outcome = self._click_nav_menu_destination(entry, point, shape)
            if outcome == "battle":
                if self._recover_nav_battle_outcome(entry, travel_attempt=travel_attempt):
                    continue
                return None
            if outcome != "moving":
                self._navigation_failure = f"前往{entry}确认失败：{outcome}"
                return None
            self._navigation_menu_open = False
            arrived = self._wait_for_field_hud(
                timeout=self._loading_timeout(),
                interval=0.5,
                success_message=entry,
                failure_message=f"前往{entry}后未确认箱庭",
                retreat_field_battle=True,
            ).success
            if not arrived:
                self._navigation_failure = f"前往{entry}后未确认箱庭"
                return None
            # 点选目的地瞬间黑屏入战会被 _confirm_travel 判为 moving，随后被
            # _wait_for_field_hud 逃脱回原图；须按遭遇战重试而非误判已到达。
            if getattr(self, "_field_escape_count", 0) > escapes_before:
                if self._can_retry_nav_escape(travel_attempt):
                    self._status(
                        "导航状态", f"前往{entry}过图时遭遇战斗已逃脱，重新尝试前往{entry}",
                    )
                    continue
                self._navigation_failure = f"前往{entry}过图时遭遇战斗并已逃脱"
                return None
            # An NPC entry walks on to the NPC after the loading screen.
            walk_state = self._wait_auto_move_finished(SANDBOX_NAVIGATION_WALK_TIMEOUT)
            if walk_state != "done":
                self._navigation_failure = (
                    f"前往{entry}：{WALK_PATROL_LIMIT_MESSAGE}" if walk_state == "patrol_limit"
                    else f"前往{entry}的自动移动超时"
                )
                return None
            if getattr(self, "_field_escape_count", 0) > escapes_before:
                if self._can_retry_nav_escape(travel_attempt):
                    self._status(
                        "导航状态", f"前往{entry}自动移动时遭遇战斗已逃脱，重新尝试前往{entry}",
                    )
                    continue
                self._navigation_failure = f"前往{entry}自动移动时遭遇战斗并已逃脱"
                return None
            return entry
        return None

    def _nav_menu_choice(
        self, entries: tuple[str, ...]
    ) -> tuple[str, tuple[int, int], tuple[int, ...]] | None:
        """The first of ``entries`` (in their order) the open ≡ menu lists,
        with its click point and the frame's shape.  Read again once an
        entry shows, so a menu still sliding in cannot hide 狩猎场."""

        end_at = monotonic() + MERCHANT_NAV_MENU_OCR_TIMEOUT
        previous = {}
        while True:
            frame = self.vision.capture()
            listed, texts = self._nav_menu_entries(frame, entries)
            self._status("导航菜单", " ".join(texts) or "-")
            timed_out = monotonic() >= end_at
            if timed_out and not listed:
                listed, texts = self._nav_menu_entries(frame, entries, ocr_scale=2.0)
            for entry in entries:
                if entry in listed and entry in previous:
                    delta = max(abs(a - b) for a, b in zip(listed[entry], previous[entry]))
                    if delta <= frame.shape[1] * 0.01:
                        return entry, listed[entry], frame.shape
            if timed_out:
                # 放大后仍需独立新帧确认，不能凭最后一次单帧文字点击。
                if listed:
                    next_frame = self.vision.capture()
                    confirmed, _ = self._nav_menu_entries(next_frame, entries, ocr_scale=2.0)
                    for entry in entries:
                        if entry in listed and entry in confirmed and max(
                            abs(a - b) for a, b in zip(listed[entry], confirmed[entry])
                        ) <= next_frame.shape[1] * 0.01:
                            return entry, confirmed[entry], next_frame.shape
                seen_text = " ".join(texts) or "无文字"
                self._navigation_failure = f"导航菜单未读到唯一稳定目的地：{seen_text}"
                return None
            previous = listed
            self.task.sleep(MERCHANT_NAV_MENU_OCR_INTERVAL)

    def _nav_menu_entries(self, frame, entries: tuple[str, ...], *, ocr_scale: float = 1.0):
        candidates = {entry: [] for entry in entries}
        texts = []
        for box in self.vision.ocr_boxes(
            frame, "导航菜单", MERCHANT_NAV_MENU_OCR_ROI, ocr_scale=ocr_scale,
        ):
            text = normalize_text(self.vision.simplify(str(getattr(box, "name", ""))))
            center = self._ocr_box_center(box)
            if not text or center is None:
                continue
            texts.append(text)
            for entry in entries:
                if text == entry or (
                    len(text) <= len(entry)
                    and any(alias in text for alias in NAV_MENU_ENTRY_ALIASES.get(entry, ()))
                ):
                    candidates[entry].append(center)
        return {entry: points[0] for entry, points in candidates.items() if len(points) == 1}, texts

    def _field_map_header(self, frame=None) -> str:
        return self._field_map_identity(
            self.vision.simplify(
                self.vision.ocr_text(
                    self.vision.capture() if frame is None else frame,
                    "区域地图标题",
                    relative_roi=TELEPORT_MAP_HEADER_OCR_RELATIVE_ROI,
                )
            )
        )

    def _open_field_map(self) -> str | None:
        """Open the field's area map; supplement one unanswered click."""
        header = self._request_field_map()
        if header is None and self._field_map_unopened():
            self._status("区域地图", "首次点击后仍在原场景，补点小地图一次")
            header = self._request_field_map()
        return header

    def _field_map_unopened(self) -> bool:
        """Require positive field evidence, so loading, battle or any map page blocks a retry."""
        frame = self.vision.capture()
        return (
            not self._black_frame(frame)
            and self._optional_match(frame, MINIMAP_SMALL_TEMPLATE) is not None
            and self._detect_map_page_mode(frame).mode == MapPageMode.UNKNOWN
            and not self._field_battle_visible(frame)
        )

    def _request_field_map(self) -> str | None:
        self.task.operate_click(
            MINIMAP_CENTER_REFERENCE[0] / 1920,
            MINIMAP_CENTER_REFERENCE[1] / 1080,
            after_sleep=1.0,
        )
        end_at = monotonic() + WALK_MAP_OPEN_TIMEOUT
        while True:
            header = self._field_map_header()
            if "战斗" in header or "安全" in header:
                return header
            if monotonic() >= end_at:
                detection = self._detect_map_page_mode(self.vision.capture())
                return (
                    self._field_map_identity(detection.header_text)
                    if detection.mode == MapPageMode.SANDBOX_LARGE_MAP else None
                )
            self.task.sleep(0.4)

    def _close_field_map(self, header: str | None = None) -> bool:
        result = self._close_confirmed_map_page(
            {MapPageMode.SANDBOX_LARGE_MAP}, field_header=header, timeout=FIELD_MAP_CLOSE_TIMEOUT,
        )
        self._status("地图关闭复核", result.message)
        return result.success

    def _walk_to_collection_map(
        self,
        card: CardSpec,
        current: CollectionMapTarget,
        target: CollectionMapTarget,
        *,
        opened_header: str | None = None,
    ) -> NavigationResult:
        """Walk through an area-map exit and confirm the destination by its title."""
        edge = (card.card_id, current.key, target.key)
        attempted = getattr(self, "_collection_walk_edges", None)
        if attempted is not None and edge in attempted:
            if opened_header is not None:
                self._close_field_map(opened_header)
            return NavigationResult(False, ScreenState.SANDBOX, "本次恢复已尝试该徒步出口")
        if opened_header is None:
            if not self.ensure_small_minimap():
                return NavigationResult(False, ScreenState.SANDBOX, "小地图放大状态未能切回")
            header = self._open_field_map()
        else:
            header = opened_header
        current_title = normalize_text(current.title)
        for attempt in range(WALK_EXIT_ATTEMPTS):
            if header is None:
                return NavigationResult(False, ScreenState.UNKNOWN, "未能打开区域地图")
            current_confirmed = (
                tuple(self._target_keys_in_text(card, header)) == (current.key,)
                if card.category == "event" else current_title in header
            )
            if not current_confirmed:
                self._close_field_map()
                return NavigationResult(
                    False, ScreenState.SANDBOX, f"区域地图不是{current.title}：{header}"
                )
            if card.category == "event":
                current_title = header
            if attempted is not None:
                attempted.add(edge)
            if not self._click_walk_exit(edge, target, current_title):
                self._close_field_map()
                npc = RESTART_NAV_ENTRIES.get(card.card_id)
                if (
                    card.card_id not in WALKED_EVENT_CARD_IDS
                    or current != card.targets[0] or not npc
                    or not self._travel_via_nav_menu(npc)
                    or self.current_collection_target(card) != current.key
                ):
                    return NavigationResult(
                        False, ScreenState.SANDBOX, f"区域地图上点{target.title}出口没有反应",
                    )
                header = self._open_field_map()
                if (
                    header is None
                    or tuple(self._target_keys_in_text(card, header)) != (current.key,)
                    or not self._click_walk_exit(edge, target, current_title)
                ):
                    if header is not None:
                        self._close_field_map()
                    return NavigationResult(
                        False, ScreenState.SANDBOX, "活动出口复位后仍未确认移动",
                    )
            walk_timeout = (
                RESUMING_WALK_TIMEOUT
                if card.card_id in RESUMING_WALK_CARD_IDS
                else SANDBOX_NAVIGATION_WALK_TIMEOUT
            )
            walk_state = self._wait_auto_move_finished(walk_timeout)
            if walk_state != "done":
                return NavigationResult(
                    False, self.classify(),
                    f"前往{target.title}：{WALK_PATROL_LIMIT_MESSAGE}"
                    if walk_state == "patrol_limit"
                    else f"前往{target.title}徒步等待超时",
                )
            arrived = self._wait_for_field_hud(
                timeout=self._loading_timeout(),
                interval=0.5,
                success_message=target.title,
                failure_message=f"前往{target.title}后未确认箱庭",
                retreat_field_battle=True,
            )
            if not arrived.success:
                return arrived
            header = self._open_field_map()
            if (
                header is not None
                and tuple(self._target_keys_in_text(card, header)) == (target.key,)
            ):
                if not self._close_field_map(header):
                    return NavigationResult(
                        False, ScreenState.UNKNOWN, "到达后关闭地图及箱庭稳定确认失败",
                    )
                return NavigationResult(True, ScreenState.SANDBOX, f"已走到{target.title}")
            if header is None or current_title not in header or attempt + 1 >= WALK_EXIT_ATTEMPTS:
                break
            # 确认仍在原地图时允许重试出口，应对巡逻驱逐或移动提前停止。
            self._status(
                "导航状态", f"仍在{current.title}（可能被巡逻驱逐），再点一次{target.title}出口"
            )
        if header is not None:
            self._close_field_map()
        return NavigationResult(
            False, ScreenState.SANDBOX, f"走到后地图不符：{header or '-'}（目标{target.title}）"
        )

    def _read_stable_walk_exit_points(
        self, edge, target: CollectionMapTarget,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        frame = self.vision.capture()
        end_at = monotonic() + WALK_LABEL_READ_TIMEOUT
        prefix_center = None
        stable_hits = 0
        while True:
            if edge in WALK_LABEL_EDGES and edge not in EVENT_WALK_EDGES:
                points, center = self._read_exit_label(frame, target, allow_prefix=True)
            else:
                points, center = self._exit_label_points(frame, target), None
            if center is None:
                prefix_center, stable_hits = None, 0
            else:
                normalized_center = tuple(value / frame.shape[1] for value in center)
                stable = prefix_center is not None and max(
                    abs(a - b) for a, b in zip(normalized_center, prefix_center, strict=True)
                ) <= WALK_LABEL_PREFIX_MAX_CENTER_SHIFT_RATIO
                stable_hits = stable_hits + 1 if stable else 1
                prefix_center = normalized_center
                if stable_hits < WALK_LABEL_PREFIX_STABLE_HITS:
                    points = []
            if points or monotonic() >= end_at:
                return frame, points
            self.task.sleep(WALK_LABEL_READ_INTERVAL)
            frame = self.vision.capture()

    def _append_fallback_walk_exit_points(
        self, frame: np.ndarray, edge, target: CollectionMapTarget, points: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        known = WALK_LABEL_EDGES.get(edge)
        if not points and known is not None:
            # 角色站在出口处可能遮挡标签，此时使用路线配置中的标定位置。
            scale = frame.shape[0] / FHD_1080.height
            x = round(known[0] * frame.shape[1] / FHD_1080.width)
            y = round(known[1] * scale)
            points = [(x, y + round(dy * scale)) for dy in AREA_MAP_EXIT_ICON_OFFSETS]
            self._status("区域地图出口", f"{target.title}: 标签被遮住，用记录位置 {points}")
        for x, y in EVENT_WALK_EDGES.get(edge, ()):
            point = (
                round(x * frame.shape[1] / FHD_1080.width),
                round(y * frame.shape[0] / FHD_1080.height),
            )
            if point not in points:
                points.append(point)
        return points

    def _retry_activity_exit_picker(
        self,
        frame: np.ndarray,
        point: tuple[int, int],
        edge,
        target: CollectionMapTarget,
        current_title: str,
    ) -> bool:
        for attempt in range(ACTIVITY_EXIT_PICKER_ATTEMPTS):
            started = self._exit_walk_started(current_title, require_movement=True)
            if started is not None:
                return started
            if attempt + 1 >= ACTIVITY_EXIT_PICKER_ATTEMPTS:
                break
            self._status(
                "导航状态",
                f"活动出口未响应，重新打开地图并识别入口（{attempt + 1}/3）",
            )
            if not self._close_field_map():
                return False
            header = self._open_field_map()
            if header is None or current_title not in header:
                return False
            fresh = self.vision.capture()
            refreshed_point = (
                round(point[0] * fresh.shape[1] / frame.shape[1]),
                round(point[1] * fresh.shape[0] / frame.shape[0]),
            )
            self.vision.click_client(
                refreshed_point, fresh.shape, after_sleep=WALK_CLICK_SETTLE_SECONDS,
            )
            started = self._exit_walk_started(current_title, require_movement=True)
            if started is not None:
                return started
            if not self._click_activity_exit_picker(target, edge=edge):
                return False
        self._status("导航状态", "活动出口补点3次后仍未确认自动移动")
        return False

    def _click_walk_exit(self, edge, target: CollectionMapTarget, current_title: str) -> bool:
        """Click the area-map exit and confirm departure before waiting for arrival."""

        frame, points = self._read_stable_walk_exit_points(edge, target)
        points = self._append_fallback_walk_exit_points(frame, edge, target, points)
        for point in points:
            self._status("导航状态", f"区域地图点击{target.title}出口 {point}")
            self.vision.click_client(point, frame.shape, after_sleep=WALK_CLICK_SETTLE_SECONDS)
            started = self._exit_walk_started(
                current_title, require_movement=edge in EVENT_WALK_EDGES,
            )
            if started is not None:
                return started
            if edge in EVENT_WALK_EDGES and self._click_activity_exit_picker(target, edge=edge):
                return self._retry_activity_exit_picker(frame, point, edge, target, current_title)
        return False

    def _exit_walk_started(
        self, current_title: str, *, require_movement: bool = False,
    ) -> bool | None:
        """Return None only while the original map remains without a walk dialog."""
        frame = self.vision.capture()
        text = self._walk_text(frame)
        if text is None:
            return False
        if not any(word in text for word in AUTO_MOVE_QUESTION_KEYWORDS):
            if current_title in self._field_map_header(frame):
                return None
            return self._exit_walk_departed(frame, text, require_movement=require_movement)

        # An exit may ask for confirmation while its map title remains visible.
        # Once the question appears, no later exit coordinate may hit the dialog.
        if not self._click_auto_move_dialog_button(frame, "确认"):
            self._click_auto_move_dialog_button(self.vision.capture(), "取消")
            return False
        end_at = monotonic() + SANDBOX_NAVIGATION_CONFIRM_TIMEOUT
        while True:
            frame = self.vision.capture()
            text = self._walk_text(frame)
            if text is not None and not any(
                word in text for word in AUTO_MOVE_QUESTION_KEYWORDS
            ):
                if current_title in self._field_map_header(frame):
                    if not self._close_field_map():
                        return False
                    if not require_movement:
                        return True
                elif self._exit_walk_departed(frame, text, require_movement=require_movement):
                    return True
            if monotonic() >= end_at:
                self._click_auto_move_dialog_button(self.vision.capture(), "取消")
                return False
            self.task.sleep(SANDBOX_NAVIGATION_OCR_INTERVAL)

    def _exit_walk_departed(
        self, frame: np.ndarray, text: str, *, require_movement: bool = False,
    ) -> bool:
        """The map gave way to the walk: its banner, a patrol toast, a black
        transition, or a confirmed field/loading page.  Anything else stays unproven."""
        return (
            "移动中" in text
            or any(word in text for word in WALK_CAUGHT_KEYWORDS)
            or self._black_frame(frame)
            or self.classify(frame) in (
                {ScreenState.LOADING} if require_movement
                else {ScreenState.SANDBOX, ScreenState.LOADING}
            )
        )

    def _click_auto_move_dialog_button(self, frame: np.ndarray, label: str) -> bool:
        """Click a unique button paired with a known movement dialog on the same frame."""
        boxes = self.vision.ocr_boxes(
            frame, "出口自动移动确认窗", relative_roi=AUTO_MOVE_TEXT_RELATIVE_ROI,
        )
        normalized = [
            normalize_text(self.vision.simplify(getattr(box, "name", "") or ""))
            for box in boxes
        ]
        text = "".join(normalized)
        if not (
            any(word in text for word in AUTO_MOVE_QUESTION_KEYWORDS)
            or (label == "确认" and all(
                word in text for word in CONSUMABLE_INVENTORY_FULL_KEYWORDS
            ))
        ):
            return False
        matches = [
            box for box, text in zip(boxes, normalized, strict=True) if text == label
        ]
        if len(matches) != 1 or (center := self._ocr_box_center(matches[0])) is None:
            return False
        self._status("导航状态", f"出口自动移动确认窗：点击{label}")
        self.vision.click_client(center, frame.shape, after_sleep=0.8)
        return True

    def _click_activity_exit_picker(self, target: CollectionMapTarget, *, edge=None) -> bool:
        frame = self.vision.capture()
        wanted = "安全区" if target.role is CollectionMapRole.MAIN_AREA else "战斗区"
        boxes = self.vision.ocr_boxes(
            frame, "活动出口列表", relative_roi=AREA_MAP_EXIT_LABEL_RELATIVE_ROI,
        )
        rows = [box for box in boxes if wanted in normalize_text(str(box.name))]
        upper_exit = edge == ACTIVITY_UPPER_BATTLE_EXIT
        if upper_exit:
            # 海岸沙滩到海岸椰林已核验为上方入口，须先确认两个同名菜单行。
            enlarged = self.vision.ocr_boxes(
                frame, "活动出口列表复核", relative_roi=AREA_MAP_EXIT_LABEL_RELATIVE_ROI,
                ocr_scale=2.0, target_height=0,
            )
            distinct = []
            for box in [*rows, *enlarged]:
                if wanted not in normalize_text(str(box.name)) or self._ocr_box_center(box) is None:
                    continue
                if not any(
                    max(box.x, old.x) < min(box.x + box.width, old.x + old.width)
                    and max(box.y, old.y) < min(box.y + box.height, old.y + old.height)
                    for old in distinct
                ):
                    distinct.append(box)
            distinct.sort(key=lambda box: box.y)
            if (
                len(distinct) != 2
                or distinct[0].y + distinct[0].height > distinct[1].y
                or max(distinct[0].x, distinct[1].x) >= min(
                    distinct[0].x + distinct[0].width, distinct[1].x + distinct[1].width,
                )
            ):
                self._status("活动出口点击", "海岸椰林双入口未完整确认，停止点击")
                return False
            rows = distinct[:1]
        if len(rows) != 1 or (point := self._ocr_box_center(rows[0])) is None:
            return False
        self._status(
            "活动出口点击",
            f"{wanted}; center={point}; 按住{ACTIVITY_EXIT_PRESS_SECONDS:.3f}秒"
            + ("；海岸椰林上方入口" if upper_exit else ""),
        )
        self.vision.click_client(
            point, frame.shape, after_sleep=WALK_CLICK_SETTLE_SECONDS,
            down_time=ACTIVITY_EXIT_PRESS_SECONDS,
        )
        return True

    def _exit_label_points(self, frame, target: CollectionMapTarget) -> list[tuple[int, int]]:
        """由目标名称的 OCR 中心生成出口点击候选，包含标签及其下方出口图标。"""
        return self._read_exit_label(frame, target, allow_prefix=False)[0]

    @staticmethod
    def _other_collection_titles(wanted: tuple[str, ...]) -> set[str]:
        other_titles = {
            normalize_text(title)
            for card in REGISTERED_COLLECTION_CARDS
            for item in card.targets
            for title in item.titles
        } | {normalize_text(title) for title in COLLECTION_TRANSIT_MAP_TITLES}
        other_titles.difference_update(wanted)
        return other_titles

    def _match_exit_label_box(
        self,
        box,
        frame: np.ndarray,
        *,
        ocr_scale: float,
        wanted: tuple[str, ...],
        full_title: str,
        other_titles: set[str],
        allow_prefix: bool,
        scale: float,
    ) -> tuple[list[tuple[int, int]], tuple | None]:
        raw = str(getattr(box, "name", ""))
        simplified = re.sub(r"\s+", "", self.vision.simplify(raw))
        text = normalize_text(simplified)
        if not text:
            return [], None
        center = self._ocr_box_center(box)
        if center is None:
            return [], None
        if any(title in text for title in wanted):
            return [
                (center[0], center[1] + round(dy * scale)) for dy in AREA_MAP_EXIT_ICON_OFFSETS
            ], None
        is_prefix = (
            allow_prefix
            and simplified == text
            and len(text) >= WALK_LABEL_PREFIX_MIN_LENGTH
            and len(text) * 2 >= len(full_title)
            and full_title.startswith(text)
            and not any(title.startswith(text) for title in other_titles)
            and box.width > 0
            and box.height > 0
        )
        if not is_prefix:
            return [], None
        projected = (
            round(box.x + box.width / len(text) * len(full_title) / 2),
            round(box.y + box.height / 2),
        )
        if not (0 <= projected[0] < frame.shape[1] and 0 <= projected[1] < frame.shape[0]):
            return [], None
        self._status(
            "区域地图出口前缀",
            f"{raw!r}; scale={ocr_scale}; "
            f"box={(box.x, box.y, box.width, box.height)}; center={projected}",
        )
        return [], (box, text, projected)

    @staticmethod
    def _resolve_exit_label_prefix(
        prefixes: list[tuple], frame_width: int, scale: float,
    ) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
        # 两档 OCR 只可复核同一个物理标签，多个出口候选不能互相投票。
        box, _, center = max(prefixes, key=lambda item: len(item[1]))
        consistent = all(
            max(box.x, other.x) < min(box.x + box.width, other.x + other.width)
            and max(box.y, other.y) < min(box.y + box.height, other.y + other.height)
            and max(abs(a - b) for a, b in zip(center, candidate, strict=True))
            <= frame_width * WALK_LABEL_PREFIX_MAX_CENTER_SHIFT_RATIO
            for other, _, candidate in prefixes
        )
        if not consistent:
            return [], None
        points = [
            (center[0], center[1] + round(dy * scale)) for dy in AREA_MAP_EXIT_ICON_OFFSETS
        ]
        return points, center

    def _read_exit_label(self, frame, target, *, allow_prefix):
        wanted = tuple(normalize_text(title) for title in target.titles)
        scale = frame.shape[0] / FHD_1080.height
        points: list[tuple[int, int]] = []
        prefixes: list[tuple] = []
        other_titles = self._other_collection_titles(wanted)
        full_title = normalize_text(target.title)
        for ocr_scale in (1.0, 2.0):
            boxes = self.vision.ocr_boxes(
                frame, "区域地图出口", relative_roi=AREA_MAP_EXIT_LABEL_RELATIVE_ROI,
                ocr_scale=ocr_scale, target_height=0,
            )
            for box in boxes:
                box_points, prefix = self._match_exit_label_box(
                    box,
                    frame,
                    ocr_scale=ocr_scale,
                    wanted=wanted,
                    full_title=full_title,
                    other_titles=other_titles,
                    allow_prefix=allow_prefix,
                    scale=scale,
                )
                points.extend(box_points)
                if prefix is not None:
                    prefixes.append(prefix)
            if points:
                break
        prefix_center = None
        if not points and prefixes:
            points, prefix_center = self._resolve_exit_label_prefix(
                prefixes, frame.shape[1], scale,
            )
        self._status(
            "区域地图出口",
            f"{target.title}: " + (", ".join(str(p) for p in points) or "未找到标签"),
        )
        return points, prefix_center

    def ensure_small_minimap(self) -> bool:
        """Switch an enlarged field minimap (⊖) back to small (⊕).

        True when the small minimap is confirmed or neither button shows
        (not in a field; nothing to do).  Only a matched ⊖ is clicked.
        """

        for _attempt in range(MINIMAP_SHRINK_ATTEMPTS):
            frame = self.vision.capture()
            large = self._optional_match(frame, MINIMAP_LARGE_TEMPLATE)
            if large is None:
                return True
            self._status("导航状态", "小地图为放大状态，切回小地图")
            self.vision.click_client(large.center, frame.shape, after_sleep=1.0)
            if self._optional_match(self.vision.capture(), MINIMAP_SMALL_TEMPLATE) is not None:
                return True
        self.task.log_warning("跑图：小地图放大状态未能切回。")
        return False

    def _confirm_travel(self, entry: str) -> str:
        """区分仍在列表、确认弹窗、无法移动和已开始前往。"""

        end_at = monotonic() + MERCHANT_NAV_OUTCOME_TIMEOUT
        dialog_up = False
        confirms = 0
        field_hits = 0
        while monotonic() <= end_at:
            frame = self.vision.capture()
            toast = self.vision.ocr_text(frame, "导航提示", roi=MERCHANT_NAV_TOAST_OCR_ROI)
            if MERCHANT_NAV_UNREACHABLE_KEYWORD in normalize_text(toast):
                return "unreachable"
            title = normalize_text(
                self.vision.ocr_text(frame, "前往确认", roi=MERCHANT_TRAVEL_DIALOG_OCR_ROI)
            )
            dialog_up = any(keyword in title for keyword in MERCHANT_TRAVEL_DIALOG_KEYWORDS)
            if dialog_up:
                field_hits = 0
                buttons = [
                    box for box in self.vision.ocr_boxes(
                        frame, "前往确认按钮", roi=MERCHANT_NAV_CONFIRM_OCR_ROI,
                    ) if normalize_text(self.vision.simplify(str(box.name))) == "确认"
                ]
                if confirms < NAV_DESTINATION_ATTEMPTS and len(buttons) == 1:
                    point = self._ocr_box_center(buttons[0])
                    if point is not None:
                        confirms += 1
                        self.vision.click_client(point, frame.shape, after_sleep=0.8)
            else:
                listed, menu_text = self._nav_menu_entries(frame, (entry,))
                if entry in listed:
                    return "menu"
                state = self.classify(frame)
                if state == ScreenState.LOADING or self._black_frame(frame):
                    return "moving"
                if state == ScreenState.UNKNOWN and self._field_battle_visible(frame):
                    return "battle"
                guide = self.vision.match(frame, MERCHANT_NAV_GUIDE_TEMPLATE)
                clear_field = (
                    not menu_text and state == ScreenState.SANDBOX
                    and self.vision.passes(guide, MERCHANT_NAV_GUIDE_TEMPLATE)
                )
                field_hits = field_hits + 1 if clear_field else 0
                if field_hits >= AUTO_MOVE_IDLE_READS:
                    return "moving"
            self.task.sleep(MERCHANT_NAV_MENU_OCR_INTERVAL)
        if dialog_up:
            self.vision.click_ocr(
                [r"^取消$"], roi=MERCHANT_NAV_CONFIRM_OCR_ROI, after_sleep=0.8, name="前往取消按钮"
            )
            self.task.log_warning("跑图：前往确认弹窗未关闭，已尝试取消。")
        return "stuck"
