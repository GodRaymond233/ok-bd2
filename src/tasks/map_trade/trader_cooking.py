from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from time import monotonic

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.interaction.BD2Interaction import InputTargetChanged, UnsentInputRetry, retry_unsent_step
from src.tasks.map_trade.action_icons import (
    COOKING_ICON,
    SKILL_GROUP_CENTERS_REFERENCE,
    in_action_slot,
)
from src.tasks.map_trade.models import (
    COOKING_GROUPS,
    COOKING_RECIPE_TEMPLATES,
    MERCHANT_CARD_ID,
    MatchResult,
    ScreenState,
    TemplateSpec,
)
from src.tasks.map_trade.navigator_constants import QUICK_SWITCH_BACK_TEMPLATE
from src.tasks.map_trade.trader_constants import COOK_SUBMENU_TEMPLATE, split_items
from src.tasks.map_trade.vision import normalize_text
from src.utils.calibration import FHD_1080
from src.utils.image_utils import to_gray
from src.utils.ocr_utils import ocr_box_pixel_center

# The supplied 1920x1080 PC recording shows the complete recipe grid on one
# page.  Every fixed control below is stored as a ratio; recipe and action
# targets themselves are still clicked at their detected centers.
COOKING_SKILL_GROUP_POINT = (
    SKILL_GROUP_CENTERS_REFERENCE[2][0] / FHD_1080.width,
    SKILL_GROUP_CENTERS_REFERENCE[2][1] / FHD_1080.height,
)
COOKING_LIST_GRID_ROI = (
    700 / FHD_1080.width,
    85 / FHD_1080.height,
    1795 / FHD_1080.width,
    1015 / FHD_1080.height,
)
COOKING_HEADER_ROI = (
    210 / FHD_1080.width,
    15 / FHD_1080.height,
    470 / FHD_1080.width,
    95 / FHD_1080.height,
)
COOKING_DETAIL_NAME_ROI = (
    210 / FHD_1080.width,
    80 / FHD_1080.height,
    680 / FHD_1080.width,
    175 / FHD_1080.height,
)
COOKING_QUANTITY_CHOICES_ROI = (
    205 / FHD_1080.width,
    825 / FHD_1080.height,
    820 / FHD_1080.width,
    930 / FHD_1080.height,
)
COOKING_START_SEARCH_ROI = (
    1000 / FHD_1080.width,
    890 / FHD_1080.height,
    1600 / FHD_1080.width,
    1.0,
)
COOKING_START_BRIGHT_ROI = (
    1090 / FHD_1080.width,
    970 / FHD_1080.height,
    1540 / FHD_1080.width,
    1035 / FHD_1080.height,
)
COOKING_RESULT_ROI = (
    20 / FHD_1080.width,
    420 / FHD_1080.height,
    660 / FHD_1080.width,
    575 / FHD_1080.height,
)
COOKING_BACK_ROI = (
    120 / FHD_1080.width,
    10 / FHD_1080.height,
    215 / FHD_1080.width,
    95 / FHD_1080.height,
)

COOKING_RECIPE_TEMPLATE_SCORE = 0.90
COOKING_RECIPE_PIXEL_SCORE = 0.65
COOKING_START_ENABLED_PIXEL_SCORE = 0.90
COOKING_START_ENABLED_BRIGHT_RATIO = 0.30
COOKING_CARD_DISABLED_MAX_GRAY = 85
COOKING_CARD_ENABLED_MIN_GRAY = 115
COOKING_TEXT_CHARACTER_COVERAGE = 0.75
COOKING_PAGE_TIMEOUT = 10.0
COOKING_START_TIMEOUT = 6.0
# 批量制作 10,000 份时，结果可能在 40 秒后才出现。
COOKING_COMPLETION_TIMEOUT = 60.0
# 切换技能组2后等待 UI 稳定、点击制作料理技能的识别窗口、
# 以及点击数量选项后的停顿。
COOKING_SKILL_GROUP_SWITCH_SETTLE_SECONDS = 0.5
COOKING_ICON_CLICK_TIMEOUT = 6.0
COOKING_QUANTITY_CLICK_SETTLE_SECONDS = 0.25
COOKING_EXIT_TIMEOUT = 12.0
COOKING_POLL_INTERVAL = 0.25
COOKING_MAX_CHOICE = "MAX"
COOKING_QUANTITY_ATTEMPTS = 3
COOKING_QUANTITY_VERIFY_SECONDS = 3.0

# The PC quantity slider fills white and places its handle at this endpoint
# after MAX takes effect. The template includes the handle and the track cap.
COOKING_MAX_QUANTITY_TEMPLATE = TemplateSpec(
    "料理数量最大值",
    "cooking-quantity-max.png",
    0.95,
    relative_roi=(660 / FHD_1080.width, 968 / FHD_1080.height,
                  730 / FHD_1080.width, 1035 / FHD_1080.height),
    minimum_safe_threshold=0.95,
    min_pixel_score=0.95,
    min_zncc_score=0.95,
)

COOKING_RECIPE_SPECS = {
    recipe: TemplateSpec(
        f"料理-{recipe}",
        COOKING_RECIPE_TEMPLATES[recipe],
        COOKING_RECIPE_TEMPLATE_SCORE,
        relative_roi=COOKING_LIST_GRID_ROI,
        scale_ratios=(0.95, 1.0, 1.05),
        min_pixel_score=COOKING_RECIPE_PIXEL_SCORE,
        minimum_safe_threshold=COOKING_RECIPE_TEMPLATE_SCORE,
    )
    for recipe in COOKING_RECIPE_TEMPLATES
}
# Identity must survive the disabled card's dark overlay.  Brightness is
# evaluated separately so a recognized disabled recipe can be skipped.
COOKING_IDENTITY_SPECS = {
    recipe: replace(spec, min_pixel_score=None, min_zncc_score=0.85)
    for recipe, spec in COOKING_RECIPE_SPECS.items()
}
COOKING_TEMPLATE_DIR = (
    Path(__file__).resolve().parents[3] / "recognition-assets" / "template-assets"
)
COOKING_DETAIL_TEMPLATE = TemplateSpec(
    "料理详情开始控件",
    COOK_SUBMENU_TEMPLATE.file_name,
    COOKING_RECIPE_TEMPLATE_SCORE,
    relative_roi=COOKING_START_SEARCH_ROI,
    scale_ratios=(0.95, 1.0, 1.05),
    min_pixel_score=COOKING_RECIPE_PIXEL_SCORE,
    minimum_safe_threshold=COOKING_RECIPE_TEMPLATE_SCORE,
)
COOKING_BACK_TEMPLATE = TemplateSpec(
    "料理返回按钮",
    "image/green/BackButGe.png",
    0.90,
    relative_roi=COOKING_BACK_ROI,
    minimum_safe_threshold=0.90,
    min_zncc_score=0.80,
)


class CookingRecipeOutcome(str, Enum):
    COOKED = "cooked"
    UNAVAILABLE = "unavailable"
    # 列表中未识别到该配方：保持原门禁不放宽，直接跳过制作下一个，
    # 结束时以警报汇总说明（BUG-20260913-04 维护者口径）。
    ABSENT = "absent"
    FAILED = "failed"


@dataclass(frozen=True)
class CookingListSnapshot:
    frame: object
    recipe_match: MatchResult


@dataclass(frozen=True)
class CookingDetailSnapshot:
    frame: object
    start_match: MatchResult
    enabled: bool
    bright_ratio: float


def _character_coverage(expected: str, observed: str) -> float:
    expected_text = normalize_text(expected)
    observed_text = normalize_text(observed)
    if not expected_text:
        return 0.0
    available = Counter(observed_text)
    matched = 0
    for character in expected_text:
        if available[character] <= 0:
            continue
        available[character] -= 1
        matched += 1
    return matched / len(expected_text)


def _has_positive_quantity(text: str) -> bool:
    return any(int(value) > 0 for value in re.findall(r"\d+", normalize_text(text)))


class CookingFlowMixin:
    """Mouse-only Q_sp6 cooking flow proven one state transition at a time."""

    def run_cooking(self) -> bool:
        """Open the Q_sp6 cooking list and batch-cook all selected available recipes.

        @returns True when selected recipes completed/skipped cleanly and exit succeeded.
        """
        selected = self._selected_cooking_recipes()
        if not selected:
            self.task.log_info("料理：未选择食谱，本次跳过。")
            return True

        unsupported = tuple(
            recipe for recipe in selected if recipe not in COOKING_RECIPE_SPECS
        )
        if unsupported:
            self.task.log_warning(f"料理：配置包含不支持的料理：{'、'.join(unsupported)}。")
            return False

        missing_templates = tuple(
            recipe
            for recipe in selected
            if not (
                COOKING_TEMPLATE_DIR / COOKING_RECIPE_SPECS[recipe].file_name
            ).is_file()
        )
        if missing_templates:
            self.task.log_warning(
                "料理：缺少配方模板，暂不执行本轮："
                f"{'、'.join(missing_templates)}。"
            )
            return False

        self._cooking_opened = False
        self._cooking_exit_blocked = False
        flow_success = False
        unavailable: list[str] = []
        absent: list[str] = []
        cooked: list[str] = []
        try:
            if self._enter_cooking_list():
                flow_success = True
                for recipe in selected:
                    outcome = self._cook_recipe_batches(recipe)
                    if outcome is CookingRecipeOutcome.COOKED:
                        cooked.append(recipe)
                        self._status("料理进度", f"已完成：{'、'.join(cooked)}")
                        continue
                    if outcome is CookingRecipeOutcome.UNAVAILABLE:
                        unavailable.append(recipe)
                        continue
                    if outcome is CookingRecipeOutcome.ABSENT:
                        absent.append(recipe)
                        continue
                    self.task.log_warning(f"料理：{recipe} 未完成，停止后续料理。")
                    flow_success = False
                    break
        except (TaskDisabledException, FinishedException, InputTargetChanged):
            self._cooking_exit_blocked = True
            raise
        finally:
            if not self._cooking_exit_blocked and (
                self._cooking_opened or self.navigator.classify_trade() == ScreenState.COOKING
            ):
                if not self._leave_cooking_to_q_sp6():
                    flow_success = False
            if unavailable:
                self.task.log_info(
                    "料理：材料不足或按钮不可用，保留为下次重试："
                    f"{'、'.join(unavailable)}。"
                )
            if absent:
                self.task.log_warning(
                    f"当前未识别到食谱：{'、'.join(absent)}",
                    notify=True,
                )
            if cooked:
                self.task.log_info(f"料理：本次已完成 {'、'.join(cooked)}。")
            if not flow_success:
                self._status("料理状态", "失败")
        return flow_success

    def _cook_recipe_batches(self, recipe: str) -> CookingRecipeOutcome:
        limit = self.task.config.get("单道料理批次上限", 20)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            self.task.log_warning("料理：单道料理批次上限必须是1至100的整数，未开始制作。")
            return CookingRecipeOutcome.FAILED
        for batch in range(1, limit + 1):
            outcome = self._cook_one_recipe(recipe)
            if outcome is CookingRecipeOutcome.UNAVAILABLE and batch > 1:
                return CookingRecipeOutcome.COOKED
            if outcome is not CookingRecipeOutcome.COOKED:
                # A missing recipe after a successful batch does not establish exhaustion.
                if batch > 1 and outcome is CookingRecipeOutcome.ABSENT:
                    return CookingRecipeOutcome.FAILED
                return outcome
            self._status("料理批次", f"{recipe}：{batch}/{limit}")
        if self._select_recipe_card(recipe, inspect_only=True) is CookingRecipeOutcome.UNAVAILABLE:
            return CookingRecipeOutcome.COOKED
        self.task.log_warning(
            f"料理：{recipe} 已完成{limit}批，达到本次上限，未确认材料耗尽。"
        )
        return CookingRecipeOutcome.FAILED

    def _selected_cooking_recipes(self) -> tuple[str, ...]:
        ordered = []
        for group, recipes in COOKING_GROUPS.items():
            selected = split_items(self.task.config.get(group, recipes))
            ordered.extend(recipe for recipe in recipes if recipe in selected)
        return tuple(ordered)

    def _enter_cooking_list(self) -> bool:
        bought_in_current_shop = self._buy_completed_in_current_shop
        self._buy_completed_in_current_shop = False
        if not bought_in_current_shop:
            frame = self.vision.capture()
            if self.navigator.classify_trade(frame) == ScreenState.COOKING:
                self._cooking_opened = True
                return self._cooking_list_snapshot(frame) is not None
        entered = (
            self.navigator.leave_discount_shop()
            if bought_in_current_shop
            else self.navigator.select_trade_card(MERCHANT_CARD_ID)
        )
        if not entered.success:
            self.task.log_warning(f"料理：{entered.message}")
            return False
        if not self.navigator.wait_for_q_sp6_sandbox(COOKING_EXIT_TIMEOUT):
            self.task.log_warning("料理：进入第六章后未严格确认商人前的 Q_sp6 箱庭。")
            return False

        self._status("料理状态", "切换技能组2")
        self.task.operate_click(*COOKING_SKILL_GROUP_POINT, after_sleep=0.0)
        self.task.sleep(COOKING_SKILL_GROUP_SWITCH_SETTLE_SECONDS)
        end_at = monotonic() + COOKING_ICON_CLICK_TIMEOUT

        def open_list():
            frame = self.vision.capture()
            state = self.navigator.classify_trade(frame)
            if state == ScreenState.COOKING:
                return self._cooking_list_snapshot(frame) is not None
            if state != ScreenState.SANDBOX or monotonic() >= end_at:
                return False
            return self.vision.click_stable_template(
                COOKING_ICON.template, timeout=end_at - monotonic(),
                after_sleep=0.0, valid_center=in_action_slot,
            )

        if not retry_unsent_step(self.task, open_list) and self._cooking_list_snapshot() is None:
            self.task.log_warning("料理：技能组2中未稳定识别到制作料理技能。")
            return False
        self._cooking_opened = True
        if self._wait_for_cooking_list(COOKING_PAGE_TIMEOUT) is None:
            self.task.log_warning("料理：点击制作料理技能后未确认一页式料理列表。")
            return False
        self._status("料理状态", "料理列表已确认")
        return True

    def _cook_one_recipe(
        self,
        recipe: str,
    ) -> CookingRecipeOutcome:
        detail = self._open_recipe_detail(recipe)
        if isinstance(detail, CookingRecipeOutcome):
            return detail
        if not detail.enabled:
            self.task.log_info(f"料理：{recipe} 当前材料不足或制作按钮不可用。")
            if not self._return_from_detail_to_list(recipe):
                return CookingRecipeOutcome.FAILED
            return CookingRecipeOutcome.UNAVAILABLE
        retry = UnsentInputRetry()
        while True:
            try:
                ready = self._select_max_cooking_quantity(recipe)
                if ready is None:
                    self.task.log_warning(f"料理：{recipe} 未确认 MAX 数量，停止制作。")
                    self._recover_cooking_list()
                    return CookingRecipeOutcome.FAILED
                self._status(
                    f"料理-{recipe}开始点击中心",
                    (
                        f"center={ready.start_match.center}, "
                        f"match={ready.start_match.score:.3f}, "
                        f"pixel={ready.start_match.pixel_score:.3f}"
                    ),
                )
                retry.call(
                    self.vision.click_client,
                    ready.start_match.center, ready.frame.shape, after_sleep=0.0,
                )
                break
            except InputTargetChanged as error:
                if not retry.allow(error):
                    raise
                self.task.log_info(f"料理：{recipe} 输入等待后重新核验详情和数量，尚未制作。")
                self.task.sleep(.3)
        if not self._wait_for_cooking_started(recipe, COOKING_START_TIMEOUT):
            self.task.log_warning(f"料理：{recipe} 点击后未确认制作按钮变灰。")
            self._recover_cooking_list()
            return CookingRecipeOutcome.FAILED
        if self._wait_for_cooking_result(recipe, COOKING_COMPLETION_TIMEOUT) is None:
            self.task.log_warning(f"料理：{recipe} 制作超时，未确认结果条。")
            self._recover_cooking_list()
            return CookingRecipeOutcome.FAILED
        if not self._return_from_detail_to_list(recipe):
            self.task.log_warning(f"料理：{recipe} 结果已确认，但未恢复料理列表。")
            return CookingRecipeOutcome.FAILED
        return CookingRecipeOutcome.COOKED

    def _open_recipe_detail(self, recipe: str):
        end_at = monotonic() + COOKING_PAGE_TIMEOUT * 3
        for attempt in range(2):
            retry = UnsentInputRetry()
            while True:
                if monotonic() >= end_at:
                    return CookingRecipeOutcome.FAILED
                try:
                    selected = retry.call(self._select_recipe_card, recipe)
                    break
                except InputTargetChanged as error:
                    if not retry.allow(error):
                        raise
                    self.task.log_info(f"料理：{recipe} 输入环境变化，重新识别列表。")
                    self.task.sleep(.3)
            if isinstance(selected, CookingRecipeOutcome):
                return selected
            detail = self._wait_for_cooking_detail(
                recipe, min(COOKING_PAGE_TIMEOUT, max(0.0, end_at - monotonic())),
            )
            if detail is not None:
                return detail
            list_snapshot, recipe_match = selected
            self._record_recipe_list_evidence(
                list_snapshot.frame, recipe, COOKING_IDENTITY_SPECS[recipe], recipe_match,
            )
            frame = self.vision.capture()
            detail = self._cooking_detail_snapshot(recipe, frame)
            if detail is not None:
                return detail
            self.task.save_frame(f"cooking_{recipe}_detail_failed", frame)
            self.task.log_warning(f"料理：点击 {recipe} 后未确认对应详情页，重选={attempt}/1。")
            if attempt or not self._recover_cooking_list(timeout=max(0.0, end_at - monotonic())):
                return CookingRecipeOutcome.FAILED
        return CookingRecipeOutcome.FAILED

    def _select_recipe_card(self, recipe: str, *, inspect_only: bool = False):
        list_snapshot = self._wait_for_cooking_list(2.0)
        if list_snapshot is None:
            self.task.log_warning(f"料理：选择 {recipe} 前料理列表未确认。")
            return CookingRecipeOutcome.FAILED

        spec = COOKING_IDENTITY_SPECS[recipe]
        recipe_match = self.vision.match(list_snapshot.frame, spec)
        if not self.vision.passes(recipe_match, spec):
            # 维护者口径：保持原门禁不放宽，未识别到即跳过并制作下一个，
            # 不降低阈值、不做复扫，结束时的警报统一说明（BUG-20260913-04）。
            self.task.log_info(
                f"料理：一页料理列表中未识别到 {recipe}，跳过并继续后续料理。"
            )
            return CookingRecipeOutcome.ABSENT
        enabled = self._cooking_card_enabled(list_snapshot.frame, recipe_match)
        if enabled is None:
            # 亮度状态不明确仍是识别失败：退出前保存实际识别原帧供报告取证。
            self._record_recipe_list_evidence(
                list_snapshot.frame,
                recipe,
                spec,
                recipe_match,
            )
            self.task.log_warning(f"料理：{recipe} 图标亮度状态不明确。")
            return CookingRecipeOutcome.FAILED
        if not enabled:
            self.task.log_info(f"料理：{recipe} 列表图标变灰，跳过。")
            return CookingRecipeOutcome.UNAVAILABLE
        if inspect_only:
            return list_snapshot, recipe_match
        self._status(
            f"料理-{recipe}点击中心",
            (
                f"center={recipe_match.center}, match={recipe_match.score:.3f}, "
                f"pixel={recipe_match.pixel_score:.3f}"
            ),
        )
        self.vision.click_client(recipe_match.center, list_snapshot.frame.shape, after_sleep=0.0)
        return list_snapshot, recipe_match

    def _wait_for_cooking_list(self, timeout: float) -> CookingListSnapshot | None:
        end_at = monotonic() + max(0.0, timeout)
        while True:
            snapshot = self._cooking_list_snapshot()
            if snapshot is not None:
                return snapshot
            if monotonic() >= end_at:
                return None
            self.task.sleep(COOKING_POLL_INTERVAL)

    def _cooking_list_snapshot(self, frame=None) -> CookingListSnapshot | None:
        frame = self.vision.capture() if frame is None else frame
        candidates: list[MatchResult] = []
        for spec in COOKING_IDENTITY_SPECS.values():
            if not (COOKING_TEMPLATE_DIR / spec.file_name).is_file():
                continue
            result = self.vision.match(frame, spec)
            if self.vision.passes(result, spec):
                candidates.append(result)
        if not candidates:
            return None
        header = self.vision.ocr_text(
            frame,
            "料理列表标题",
            relative_roi=COOKING_HEADER_ROI,
            target_height=900,
        )
        if "料理" not in normalize_text(self.vision.simplify(header)):
            return None
        return CookingListSnapshot(frame, max(candidates, key=lambda result: result.score))

    def _record_recipe_list_evidence(
        self,
        frame,
        recipe: str,
        spec: TemplateSpec,
        recipe_match: MatchResult,
    ) -> None:
        """退出料理页之前保存身份识别失败原帧，报告按 *_failed 收录。"""
        try:
            evidence = self.task.save_frame(f"cooking_{recipe}_failed", frame)
        except Exception as exc:
            self.task.log_warning(f"料理：{recipe} 识别证据帧保存失败：{exc}")
            return
        self.task.log_warning(
            f"料理：{recipe} 识别证据已保存 {evidence.name}；"
            f"模板={spec.file_name}，"
            f"阈值={spec.threshold:.2f}，"
            f"match={recipe_match.score:.4f}，"
            f"pixel={recipe_match.pixel_score:.4f}，"
            f"zncc={recipe_match.zncc_score:.4f}。"
        )

    @staticmethod
    def _cooking_card_enabled(frame, match: MatchResult) -> bool | None:
        x, y = match.position
        width, height = match.size
        gray = to_gray(frame)
        if width <= 0 or height <= 0 or x < 0 or y < 0:
            return None
        card = gray[y:y + height, x:x + width]
        if card.shape != (height, width):
            return None
        # The beige card background is shared across dishes, including dark
        # food icons.  Sample its left strip, outside the food and star art.
        strip = card[height // 4:3 * height // 4, :max(1, width // 12)]
        brightness = float(strip.mean())
        if brightness <= COOKING_CARD_DISABLED_MAX_GRAY:
            return False
        if brightness >= COOKING_CARD_ENABLED_MIN_GRAY:
            return True
        return None

    def _wait_for_detail_matching(
        self,
        recipe: str,
        timeout: float,
        predicate=None,
    ) -> CookingDetailSnapshot | None:
        end_at = monotonic() + max(0.0, timeout)
        while True:
            snapshot = self._cooking_detail_snapshot(recipe)
            if snapshot is not None and (predicate is None or predicate(snapshot)):
                return snapshot
            if monotonic() >= end_at:
                return None
            self.task.sleep(COOKING_POLL_INTERVAL)

    def _wait_for_cooking_detail(
        self,
        recipe: str,
        timeout: float,
    ) -> CookingDetailSnapshot | None:
        return self._wait_for_detail_matching(recipe, timeout)

    def _select_max_cooking_quantity(self, recipe: str) -> CookingDetailSnapshot | None:
        for attempt in range(1, COOKING_QUANTITY_ATTEMPTS + 1):
            if self._click_quantity_choice(recipe, COOKING_MAX_CHOICE):
                ready = self._wait_for_max_detail(recipe, COOKING_QUANTITY_VERIFY_SECONDS)
                if ready is not None:
                    return ready
            self.task.log_info(
                f"料理：{recipe} 第 {attempt}/{COOKING_QUANTITY_ATTEMPTS} 次"
                "未确认数量滑块到达 MAX。"
            )
        return None

    def _wait_for_max_detail(
        self,
        recipe: str,
        timeout: float,
    ) -> CookingDetailSnapshot | None:
        def is_max(snapshot: CookingDetailSnapshot) -> bool:
            if not snapshot.enabled:
                return False
            quantity = self.vision.match(snapshot.frame, COOKING_MAX_QUANTITY_TEMPLATE)
            return self.vision.passes(quantity, COOKING_MAX_QUANTITY_TEMPLATE)

        return self._wait_for_detail_matching(recipe, timeout, is_max)

    def _cooking_detail_snapshot(
        self,
        recipe: str,
        frame=None,
    ) -> CookingDetailSnapshot | None:
        snapshot = self._cooking_controls_snapshot(frame)
        if snapshot is None:
            return None
        name = self.vision.ocr_text(
            snapshot.frame,
            f"料理详情-{recipe}",
            relative_roi=COOKING_DETAIL_NAME_ROI,
            target_height=900,
        )
        if (
            _character_coverage(recipe, self.vision.simplify(name))
            < COOKING_TEXT_CHARACTER_COVERAGE
        ):
            return None
        start = snapshot.start_match
        self._status(
            f"料理-{recipe}制作按钮",
            (
                f"{'可用' if snapshot.enabled else '不可用'}; match={start.score:.3f}; "
                f"pixel={start.pixel_score:.3f}; bright={snapshot.bright_ratio:.3f}"
            ),
        )
        return snapshot

    def _cooking_controls_snapshot(self, frame=None) -> CookingDetailSnapshot | None:
        """Observe one frame's detail controls; a recipe name is still required before crafting."""
        frame = self.vision.capture() if frame is None else frame
        start = self.vision.match(frame, COOKING_DETAIL_TEMPLATE)
        if not self.vision.passes(start, COOKING_DETAIL_TEMPLATE):
            return None
        header = self.vision.ocr_text(
            frame,
            "料理详情标题",
            relative_roi=COOKING_HEADER_ROI,
            target_height=900,
        )
        if "料理" not in normalize_text(self.vision.simplify(header)):
            return None
        bright_ratio = self.vision.bright_neutral_ratio(frame, COOKING_START_BRIGHT_ROI)
        return CookingDetailSnapshot(
            frame,
            start,
            (
                start.pixel_score >= COOKING_START_ENABLED_PIXEL_SCORE
                and bright_ratio >= COOKING_START_ENABLED_BRIGHT_RATIO
            ),
            bright_ratio,
        )

    def _click_quantity_choice(self, recipe: str, choice: str) -> bool:
        detail = self._cooking_detail_snapshot(recipe)
        if detail is None or not detail.enabled:
            return False
        wanted = normalize_text(choice)
        boxes = self.vision.ocr_boxes(
            detail.frame,
            f"料理-{recipe}数量选项",
            relative_roi=COOKING_QUANTITY_CHOICES_ROI,
            target_height=900,
        )
        for box in boxes:
            text = normalize_text(self.vision.simplify(str(getattr(box, "name", ""))))
            if text != wanted:
                continue
            center = ocr_box_pixel_center(box)
            if center is None:
                continue
            self._status(f"料理-{recipe}数量点击中心", f"{choice}: center={center}")
            self.vision.click_client(center, detail.frame.shape, after_sleep=0.0)
            self.task.sleep(COOKING_QUANTITY_CLICK_SETTLE_SECONDS)
            return True
        return False

    def _wait_for_cooking_started(self, recipe: str, timeout: float) -> bool:
        detail = self._wait_for_detail_matching(
            recipe,
            timeout,
            lambda snapshot: snapshot.bright_ratio < COOKING_START_ENABLED_BRIGHT_RATIO,
        )
        if detail is not None:
            self._status("料理状态", f"{recipe} 制作按钮已变灰")
            return True
        return False

    def _wait_for_cooking_result(self, recipe: str, timeout: float):
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while True:
            frame = self.vision.capture()
            text = self.vision.ocr_text(
                frame,
                f"料理-{recipe}结果",
                relative_roi=COOKING_RESULT_ROI,
                target_height=900,
            )
            last_text = text or last_text
            simplified = self.vision.simplify(text)
            result_confirmed = (
                _has_positive_quantity(simplified)
                and _character_coverage(recipe, simplified)
                >= COOKING_TEXT_CHARACTER_COVERAGE
            )
            if result_confirmed and self._cooking_detail_snapshot(recipe, frame) is not None:
                self._status("料理状态", f"{recipe} 结果已确认：{text}")
                return frame
            if monotonic() >= end_at:
                self.task.log_warning(
                    f"料理：{recipe} 未识别到含料理名和数量的结果条，OCR={last_text or '-'}。"
                )
                return None
            self.task.sleep(COOKING_POLL_INTERVAL)

    def _return_from_detail_to_list(self, recipe: str) -> bool:
        detail = self._wait_for_cooking_detail(recipe, 2.0)
        if detail is None:
            return False
        return self._back_from_cooking_layer(detail, monotonic() + COOKING_PAGE_TIMEOUT,
                                             detail=True)

    def _recover_cooking_list(self, timeout: float = COOKING_PAGE_TIMEOUT) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        if self._wait_for_cooking_list(min(1.0, max(0.0, timeout))) is not None:
            return True
        detail = self._cooking_controls_snapshot()
        return detail is not None and self._back_from_cooking_layer(detail, end_at, detail=True)

    def _back_from_cooking_layer(self, current, end_at, *, detail: bool) -> bool:
        context = "料理详情" if detail else "料理列表"
        observe = self._cooking_controls_snapshot if detail else self._cooking_list_snapshot

        def arrived(timeout):
            if detail:
                return self._wait_for_cooking_list(timeout) is not None
            return self.navigator.wait_for_q_sp6_sandbox(timeout, log_timeout=False)

        retry = UnsentInputRetry()
        sent = 0
        while current is not None and monotonic() < end_at:
            try:
                if retry.call(self._click_cooking_back, current.frame, context=context) is False:
                    break
            except InputTargetChanged as error:
                if not retry.allow(error):
                    raise
                self.task.sleep(.3)
                if arrived(0):
                    return True
                current = observe()
                continue
            sent += 1
            remaining = max(0.0, end_at - monotonic())
            if arrived(min(1.5, remaining) if sent == 1 else remaining):
                return True
            if sent == 2 or monotonic() >= end_at:
                break
            # 一旦离开本层，只等目的页，不再补按。
            current = observe()
            if current is not None:
                self.task.sleep(COOKING_POLL_INTERVAL)
                current = observe()
            if current is None and arrived(max(0.0, end_at - monotonic())):
                return True
        self._cooking_exit_blocked = True
        self.task.log_warning(f"料理：{context}返回未确认，已按 {sent} 次。")
        return False

    def _click_cooking_back(self, frame, *, context: str) -> bool:
        for spec in (COOKING_BACK_TEMPLATE, QUICK_SWITCH_BACK_TEMPLATE):
            back = self.vision.match(frame, spec)
            if self.vision.passes(back, spec):
                self._status("料理返回按钮", f"{context}: center={back.center}")
                self.vision.click_client(back.center, frame.shape, after_sleep=0.0)
                return True
        return False

    def _leave_cooking_to_q_sp6(self) -> bool:
        if self.navigator.wait_for_q_sp6_sandbox(0.0, log_timeout=False):
            self._cooking_opened = False
            return True
        if not self._recover_cooking_list():
            self.task.log_warning("料理：未确认详情页或列表页，未执行盲目返回点击。")
            return False
        list_snapshot = self._wait_for_cooking_list(1.0)
        if list_snapshot is None:
            return False
        if not self._back_from_cooking_layer(list_snapshot, monotonic() + COOKING_EXIT_TIMEOUT,
                                             detail=False):
            self.task.log_warning("料理：退出后未严格确认商人前的 Q_sp6 箱庭。")
            return False
        self._cooking_opened = False
        self._status("料理状态", "已退出到 Q_sp6 商人前")
        return True
