"""Complete one dismantle and one refinement in the current game day."""

from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from src.diagnostics.runtime import capture_failure_frame
from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.BaseBD2Task import TEMPLATE_DIR, BaseBD2Task
from src.tasks.equipment_daily import (
    BACKPACK_BACK_POINT,
    DEFAULT_ENHANCE_BUDGET,
    DISMANTLE_GRADE_FILES,
    DISMANTLE_MODE,
    DISMANTLE_SKIPPED,
    DISMANTLE_STEP,
    DISMANTLE_TARGET_GRADES,
    ENHANCE_BUDGET,
    ENHANCE_MODE,
    EQUIPMENT_DAILY_NAME,
    EQUIPMENT_DAILY_OWNER,
    EQUIPMENT_MODE_KEY,
    FILTER_BUTTON_POINT,
    GRID_CELL_SIZE,
    GRID_COLUMNS,
    MAX_BADGE_SCORE,
    MAX_REFINABLE_SCORE,
    REFINE_MODE_KEY,
    REFINE_MODE_OPTIONS,
    REFINE_MODE_RANDOM,
    REFINE_MODE_UNDER_17,
    REFINE_SKIPPED,
    REFINE_STEP,
    REFINEMENT_BACK_POINT,
    SELECTION_BACK_POINT,
    EquipmentScreen,
    badge_score_numbers,
    dismantle_check_point,
    dismantle_grade_points,
    equipment_daily_cycle,
    grid_blank_rows,
    parse_badge_rec_score,
    unprotected_gear,
)
from src.utils import task_vision
from src.utils.calibration import FHD_1080
from src.utils.image_utils import read_template_image
from src.utils.vision_models import TemplateSpec

# 分解弹窗的品质与选择不符时的重选次数与额外等待：列表回弹需要时间，
# 每次失败后多等一会儿再点，越往后越久。
DISMANTLE_SETTLE_WAITS = (0.5, 2.0, 4.0)
ENHANCE_ENTRY_FAILED = object()


class EquipmentDailyTask(BaseBD2Task):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = EQUIPMENT_DAILY_NAME
        self.description = "从背包底部找一件可分解的 N 或 R 级装备，有则分解，再精炼一次。"
        self.icon = TaskIcon.TILES
        self.group_name = "日常/周常"
        self.group_icon = TaskIcon.CALENDAR
        self.visible = True
        self.default_config.update(
            {
                "启用": True,
                REFINE_MODE_KEY: REFINE_MODE_RANDOM,
                EQUIPMENT_MODE_KEY: DISMANTLE_MODE,
                ENHANCE_BUDGET: DEFAULT_ENHANCE_BUDGET,
            }
        )
        self.config_type[EQUIPMENT_MODE_KEY] = {
            "type": "drop_down",
            "options": [DISMANTLE_MODE, ENHANCE_MODE],
        }
        self.config_description[ENHANCE_BUDGET] = (
            "仅强化并自动分解一件未锁定、未装备的 N/R 装备。金币上限填 0 时使用默认 20000。"
        )
        self.config_description.update(
            {
                REFINE_MODE_KEY: (
                    "随机精炼（24分以下）：筛选 +9▲ 后选取 24 分以下装备；"
                    "仅精炼17分以下：筛选 +9▲ 与 17▼，无匹配装备时跳过。"
                )
            }
        )
        self.config_type[REFINE_MODE_KEY] = {
            "type": "drop_down",
            "options": list(REFINE_MODE_OPTIONS),
        }
        self._equipment_templates = {}
        self._grade_templates = {
            grade: read_template_image(path) for grade, path in DISMANTLE_GRADE_FILES.items()
        }

    def _read_equipment(self):
        frame = self.capture_frame()
        boxes = self.ocr(frame=frame, threshold=0.55, target_height=1080, log=False)
        self.info_set("装备页面 OCR", " ".join(box.name for box in boxes))
        screen = EquipmentScreen(frame, boxes)
        if screen.enhance_total is not None:
            digits = []
            for label in ("单个目标强化值", "已选择装备"):
                row = screen.enhance_row(label)
                if not row or screen.row_amount(label) is not None:
                    continue
                # 单独的 1 容易漏检。只复读本帧标签下方，避开右侧滑块和下方的报价。
                values = self._shared_vision().ocr_boxes(
                    frame, label, relative_roi=(0.305, row[1] + 0.012, 0.38, row[1] + 0.041),
                    target_height=0, ocr_scale=4, minimum_threshold=0.55, raise_on_error=True,
                )
                if len(values) == 1 and values[0].name.isascii() and values[0].name.isdecimal():
                    digits.extend(values)
            if digits:
                screen = EquipmentScreen(frame, [*boxes, *digits])
            return screen
        if screen.inventory is None and (
            screen.selection_page is not None or screen.selected_items is not None
        ):
            header = self.ocr(
                x=0.10, y=0.01, to_x=0.31, to_y=0.10,
                frame=frame, threshold=0.55, name="装备数量标题复核",
            )
            boxes = [*boxes, *header]
            screen = EquipmentScreen(frame, boxes)
        if (screen.inventory is not None and screen.selected_items is not None
                and not screen.selection_page):
            prompt = self.ocr(
                x=0.34, y=0.89, to_x=0.55, to_y=0.945,
                frame=frame, threshold=0.55, name="装备选择页提示复核",
            )
            screen = EquipmentScreen(frame, [*boxes, *prompt])
        return screen

    def _grade_points(self, frame, grades=None):
        return dismantle_grade_points(frame, self._grade_templates, grades)

    def _wait_equipment(self, predicate, timeout=8.0):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            screen = self._read_equipment()
            if predicate(screen):
                return screen
            self.sleep(0.4)
        return None

    def _gear_tab(self, screen):
        bag, _ = screen.find(r"(?:道具|消耗品|背包)(?:\d+/\d+)?", (0.11, 0.01, 0.30, 0.095))
        if not bag:
            return None
        spec = TemplateSpec(
            name="equipment_daily_tab",
            file_name="image/UI_Backpack_Equip.png",
            relative_roi=(0.068, 0.19, 0.118, 0.27),
            default_threshold=0.74,
            scale_ratios=(0.85, 0.95, 1.0, 1.08, 1.2),
        )
        match = task_vision.match_template(
            screen.frame,
            spec,
            self.config,
            TEMPLATE_DIR,
            cache=self._equipment_templates,
        )
        if match.score < 0.74:
            return None
        height, width = screen.frame.shape[:2]
        return match.center[0] / width, match.center[1] / height

    def _open_inventory(self):
        screen = self._read_equipment()
        if (
            isinstance(screen, EquipmentScreen)
            and screen.find("强化结果", (0.40, 0.15, 0.60, 0.40))[0]
        ):
            record = run_history.default_store().stage(EQUIPMENT_DAILY_OWNER, DISMANTLE_STEP)
            evidence = record.get("evidence", {})
            point = screen.enhance_result(evidence.get("count"))
            if record.get("state") != "done" or "spent" not in evidence or not point:
                return None
            self.operate_click(
                *point, name="关闭已核账强化结果", after_sleep=0.6, require_fresh_target=True
            )
            screen = self._wait_equipment(
                lambda view: (
                    view.dismantle_entry is not None and not view.enhance_result(evidence["count"])
                )
            )
            if screen is None:
                return None
        if screen.filter_overlay:
            screen = self._close_equipment_filter(screen)
            if screen is None:
                return None
        if screen.dismantle_result_visible:
            screen = self._close_dismantle_result()
            return self._open_all_equipment(screen) if screen is not None else None
        if screen.selection_page is not None and screen.selection_count is not None:
            if screen.active_category is not None:
                return self._open_all_equipment(screen)
            self.info_set(DISMANTLE_STEP, "继续上次遗留的分解选择页")
            return screen
        if screen.selection_page is not None:
            # 强化/制作等别的选择页布局相同，但分解流程用不了，先退出去。
            self.info_set(DISMANTLE_STEP, "退出上次遗留的其他选择页")
            screen = self._leave_selection_page(screen)
            if screen is None:
                return None
        if screen.refinement_page:
            screen = self._leave_refinement(screen)
            if screen is None:
                return None
        if screen.detail_close:
            screen = self._close_equipment_detail(screen)
            if screen is None:
                return None
        if screen.bag_open:
            return self._open_all_equipment(screen)
        if not self._frame_confirms_home(screen.frame, "装备日常主页确认"):
            # 可能是背包以外的子页面：先按返回键逐级退出，比直接判失败安全。
            if not self.recover_daily_home():
                return None
            screen = self._read_equipment()
            if not self._frame_confirms_home(screen.frame, "装备日常主页复核"):
                return None
        for attempt in range(2):
            _, bag = screen.find(r"背包", (0.15, 0.86, 0.23, 0.98))
            if bag is None:
                return None
            self.operate_click(*bag, name="打开背包", after_sleep=0.7)
            screen = self._wait_equipment(
                lambda view: view.bag_open or view.special_offer_shop,
                timeout=6.0,
            )
            if screen is None:
                return None
            if screen.bag_open:
                return self._open_all_equipment(screen)
            if attempt == 1:
                break
            if not self.recover_daily_home():
                return None
            screen = self._read_equipment()
            if not self._frame_confirms_home(screen.frame, "装备日常主页复核"):
                return None
        return None

    def _open_all_equipment(self, screen):
        """Open the equipment section and clear an active category filter."""
        if screen.inventory is None:
            point = self._gear_tab(screen)
            if point is None:
                return None
            self.operate_click(*point, name="打开装备背包", after_sleep=0.6)
            screen = self._wait_equipment(lambda view: view.dismantle_entry is not None)
            if screen is None:
                return None
        category = screen.active_category
        if category is None:
            return screen if screen.dismantle_entry is not None else None
        self.operate_click(*category, name="取消装备分类筛选", after_sleep=0.6)
        return self._wait_equipment(
            lambda view: view.dismantle_entry is not None and view.active_category is None,
        )

    @staticmethod
    def _grid_sample(frame):
        height, width = frame.shape[:2]
        grid = frame[
            round(0.16 * height) : round(0.88 * height), round(0.38 * width) : round(0.89 * width)
        ]
        return cv2.resize(grid, (160, 120), interpolation=cv2.INTER_AREA).astype(np.int16)

    def _scroll_to_bottom(self, screen, is_expected_page, *, max_scrolls=24):
        stable_frames = 0
        scrolled = False
        previous = self._grid_sample(screen.frame)
        for _ in range(max_scrolls):
            rows = grid_blank_rows(screen.frame)
            if rows and rows[-1]:
                # 可见的最后一行已经是空格子：装备列表到底了（整页空也一样）。
                if not scrolled:
                    return screen
                # ScrollRect 触底可能先过冲再回弹，等网格画面稳定后再返回。
                for _ in range(4):
                    self.sleep(0.35)
                    settled = self._read_equipment()
                    if not is_expected_page(settled):
                        return None
                    current = self._grid_sample(settled.frame)
                    settled_now = float(np.abs(current - previous).mean()) < 0.7
                    screen = settled
                    previous = current
                    if settled_now:
                        return screen
                return None
            self.scroll_client((0.70, 0.62), -4, count=4, after_sleep=0.5)
            scrolled = True
            screen = self._read_equipment()
            if not is_expected_page(screen):
                self.sleep(0.35)
                screen = self._read_equipment()
                if not is_expected_page(screen):
                    return None
            current = self._grid_sample(screen.frame)
            if float(np.abs(current - previous).mean()) < 0.7:
                stable_frames += 1
                if stable_frames >= 2:
                    return screen
            else:
                stable_frames = 0
            previous = current
        return None

    def _scan_selection_tab(self, screen, inventory, settle=0.0):
        """Select an eligible card, or skip after confirming the top of the list.

        ``settle`` 是滚到底之后再等列表回弹结束的秒数；重选时逐次加长。
        选中的品质由分解弹窗里的奖励文字复核。
        """

        def unselected_page(view):
            return view.selection_count == 0 and view.inventory == inventory

        if not unselected_page(screen):
            return None
        # On the first pass the visible page may already have a suitable card.
        # Retries start from the bottom so a mismatched card is not picked again immediately.
        if settle == DISMANTLE_SETTLE_WAITS[0] or settle == 0:
            picked = self._pick_visible_dismantle(screen, inventory)
            if picked is not False:
                return picked
        screen = self._scroll_to_bottom(screen, unselected_page)
        if screen is None:
            return None
        if settle > 0:
            self.sleep(settle)
            screen = self._read_equipment()
            if not unselected_page(screen):
                return None
        return self._scan_up(
            screen, inventory, unselected_page, self._pick_visible_dismantle, settle
        )

    def _scan_up(self, screen, inventory, unselected_page, pick, settle=0.0):
        rows = (inventory[1] + GRID_COLUMNS - 1) // GRID_COLUMNS
        max_scrolls = rows * 4
        stable_scrolls = 0
        saw_equipment = False
        for scrolls in range(max_scrolls + 1):
            candidate_frame = screen.frame
            grid = self._grid_sample(candidate_frame)
            saw_equipment = saw_equipment or not all(grid_blank_rows(candidate_frame))
            picked = pick(screen, inventory)
            if picked is not False:
                return picked
            if saw_equipment and stable_scrolls >= 2:
                return DISMANTLE_SKIPPED
            if scrolls == max_scrolls:
                break
            self.scroll_client((0.70, 0.62), 1, after_sleep=0.5 + settle)
            screen = self._read_equipment()
            if not unselected_page(screen):
                return None
            stable = float(np.abs(self._grid_sample(screen.frame) - grid).mean()) < 0.7
            stable_scrolls = stable_scrolls + 1 if stable else 0
        return None

    def _pick_visible_dismantle(self, screen, inventory):
        """Return the selection, False for no match, or None if the page became uncertain."""
        grid = self._grid_sample(screen.frame)
        for grade in DISMANTLE_TARGET_GRADES:
            for target in self._grade_points(screen.frame, (grade,)):
                fresh = self._read_equipment()
                if (fresh.selection_count != 0 or fresh.inventory != inventory
                        or float(np.abs(self._grid_sample(fresh.frame) - grid).mean()) >= 0.7
                        or target not in self._grade_points(fresh.frame, (grade,))):
                    return None
                self.operate_click(*target, name=f"选择一件 {grade} 级装备", after_sleep=0.45)
                selected = self._wait_equipment(
                    lambda view: view.inventory == inventory and view.selection_count == 1,
                    timeout=2.5,
                )
                if selected is not None:
                    return selected, grade
                after = self._read_equipment()
                if (after.selection_count != 0 or after.inventory != inventory
                        or float(np.abs(self._grid_sample(after.frame) - grid).mean()) >= 0.7):
                    self._record_selection_failure(fresh, after, target)
                    return None
        return False

    def _record_selection_failure(self, before, after, target):
        grades = [
            grade for grade, source in self._grade_templates.items()
            if target in dismantle_grade_points(before.frame, {grade: source})
        ]
        evidence = {
            "目标品质": "/".join(grades), "目标位置": target, "已选件数": after.selection_count,
        }
        self.info_set(DISMANTLE_STEP, f"选中装备复核失败，{evidence}")
        capture_failure_frame(
            self, "dismantle_before_selection", before.frame, recognition=evidence,
        )
        capture_failure_frame(self, "dismantle_after_selection", after.frame, recognition=evidence)

    def _record_step(self, step, cycle, state, evidence=None, *, attempt=None):
        if attempt is not None:
            evidence = {**(evidence or {}), "attempt": attempt}
        run_history.default_store().save_stage(
            EQUIPMENT_DAILY_OWNER,
            step,
            state,
            cycle,
            evidence=evidence,
        )

    def _reconcile_submission(self, step, evidence):
        if step == REFINE_STEP:
            # 精炼点击后不核对结果；兼容旧版带点击前余额或预期剩余余额的记录，同样视为已点击。
            return (
                evidence.get("clicked") is True
                or evidence.get("before") is not None
                or evidence.get("remaining") is not None
            )
        if evidence.get("mode") == ENHANCE_MODE:
            return self._confirm_enhancement(evidence)
        before = evidence.get("inventory")
        if (
            not isinstance(before, list)
            or len(before) != 2
            or any(type(count) is not int for count in before)
            or not 0 < before[0] <= before[1]
        ):
            return False
        expected = (before[0] - 1, before[1])
        inventory = self._open_inventory()

        def matches(view):
            return view.dismantle_entry is not None and view.inventory == expected

        return (
            inventory is not None
            and matches(inventory)
            and self._wait_equipment(matches) is not None
        )

    def _leave_selection_page(self, screen, attempts=3):
        """退出「请选择需要…的装备」选择页，直到背包的「一键分解」重新出现。

        这个页面的返回图标和通用返回条模板不是同一张图，实测模板分数 -1.0，
        所以第一次走模板，后面改点页面固定的左上角返回按钮。
        """
        for attempt in range(attempts):
            if attempt == 0:
                if not self._click_top_left_back(screen.frame, 1):
                    continue
            else:
                self.operate_click(*SELECTION_BACK_POINT, name="退出选择页", after_sleep=0.8)
            found = self._wait_equipment(
                lambda view: view.dismantle_entry is not None,
                timeout=4.0,
            )
            if found is not None:
                return found
            screen = self._read_equipment()
            if screen.selection_page is None:
                return screen
        return None

    def _dismantle_once(self, inventory, cycle, attempt=None):
        before = inventory.inventory
        if before[0] == 0:
            return DISMANTLE_SKIPPED
        if any(self._grade_templates.get(grade) is None for grade in DISMANTLE_TARGET_GRADES):
            self.info_set(DISMANTLE_STEP, "缺少装备品质识别素材")
            return False
        screen = inventory
        for settle in DISMANTLE_SETTLE_WAITS:
            selecting = self._enter_dismantle_selection(screen)
            if selecting is None or selecting.inventory != before:
                return False
            selection = self._scan_selection_tab(selecting, before, settle)
            if selection is DISMANTLE_SKIPPED:
                return DISMANTLE_SKIPPED
            if selection is None:
                return False
            selected, grade = selection
            if selected.inventory != before:
                return False
            dialog = self._open_dismantle_dialog(selected, before)
            if dialog is None:
                return False
            count, confirm, cancel, reward_grade = dialog.dismantle_reward
            if count != 1 or equipment_daily_cycle() != cycle:
                return False
            if reward_grade == grade:
                break
            self.info_set(DISMANTLE_STEP, f"弹窗奖励无法确认 {grade} 级装备，取消后重选")
            capture_failure_frame(self, "dismantle_after_selection", selected.frame)
            capture_failure_frame(self, "dismantle_reward_mismatch", dialog.frame)
            self.operate_click(*cancel, name="取消品质未确认的分解", after_sleep=0.8)
            screen = self._read_equipment()
            if screen.selection_page is not None:
                screen = self._leave_selection_page(screen)
                if screen is None:
                    return False
        else:
            self.info_set(DISMANTLE_STEP, "分解弹窗未能核对装备品质，已停止")
            return False
        self._record_step(
            DISMANTLE_STEP, cycle, "pending", {"inventory": list(before)}, attempt=attempt
        )
        self._submit_equipment_click(DISMANTLE_STEP, cycle, dialog, confirm, "分解一件装备")
        expected = (before[0] - 1, before[1])
        return self._close_dismantle_result(expected_inventory=expected) is not None

    def _enter_enhancement(self, inventory, cycle):
        deadline = monotonic() + 8.0
        first = inventory
        last = None
        stable = 0
        changed = False
        grid = self._grid_sample(inventory.frame)

        def available():
            store = run_history.default_store()
            return equipment_daily_cycle() == cycle and all(
                store.stage(EQUIPMENT_DAILY_OWNER, key).get("state") != "pending"
                for key in (DISMANTLE_STEP, REFINE_STEP)
            )

        def same_bag(view):
            if (not view.enhance_entry or view.inventory != inventory.inventory
                    or view.active_category != inventory.active_category
                    or np.abs(self._grid_sample(view.frame) - grid).mean() >= .7):
                return False
            h, w = view.frame.shape[:2]
            region = np.s_[round(.89*h):round(.98*h), round(.33*w):round(.95*w)]
            if view.frame.shape != inventory.frame.shape:
                return False
            return np.mean(cv2.absdiff(view.frame[region], inventory.frame[region]) > 32) < .05

        def ready(view):
            nonlocal last, stable, changed
            last = view
            if view.enhance_selection_count == 0:
                return True
            if not same_bag(view):
                changed = True
            elif not changed:
                stable += 1
            return False

        def enter():
            nonlocal first, last
            view = first if first is not None else self._read_equipment()
            first = None
            if not available() or monotonic() >= deadline:
                return False
            if last is not None:
                last = view
                if view.enhance_selection_count == 0:
                    return view
            if not same_bag(view):
                return False
            return self.operate_click(
                *view.enhance_entry, name="进入一键强化",
                after_sleep=0.5, require_fresh_target=True,
            )

        for attempt in range(2):
            result = self.click_relocating_unsent(enter)
            if result is False:
                break
            if isinstance(result, EquipmentScreen):
                return result
            remaining = deadline - monotonic()
            screen = self._wait_equipment(ready, min(3.0, remaining) if not attempt else remaining)
            if screen is not None:
                return screen if available() else None
            if changed or stable < 2:
                # 慢切页仍可继续观察，任何歧义都会永久撤销本次补点资格。
                if not attempt and last is not None:
                    screen = self._wait_equipment(ready, deadline - monotonic())
                    if screen is not None:
                        return screen if available() else None
                break
        if last is None:
            return None
        self._fail("一键强化入口未打开", frame=last.frame)
        if not changed and stable >= 2 and same_bag(last) and available():
            left = self._leave_equipment(guard=lambda view: available() and same_bag(view))
            self.info_set("强化失败后退出背包", "成功" if left else "未确认")
        return ENHANCE_ENTRY_FAILED

    def _select_enhancement(self, inventory, cycle=None):
        screen = self._enter_enhancement(inventory, cycle or equipment_daily_cycle())
        if screen is ENHANCE_ENTRY_FAILED or screen is None:
            return screen
        before = inventory.inventory

        def unselected(view):
            return view.enhance_selection_count == 0 and view.inventory in (None, before)

        if not unselected(screen):
            return None
        picked = self._pick_visible_enhancement(screen, before)
        if picked is not False:
            return picked
        rows = (before[1] + GRID_COLUMNS - 1) // GRID_COLUMNS
        screen = self._scroll_to_bottom(screen, unselected, max_scrolls=max(24, rows // 6 + 8))
        if screen is None:
            return None
        return self._scan_up(screen, before, unselected, self._pick_visible_enhancement)

    def _pick_visible_enhancement(self, screen, inventory):
        points = self._eligible_enhancement_items(screen)
        if not points:
            return False
        grade, point = points[0]
        grid = self._grid_sample(screen.frame)
        fresh = self._read_equipment()
        if (
            fresh.enhance_selection_count != 0
            or fresh.inventory not in (None, inventory)
            or np.abs(self._grid_sample(fresh.frame) - grid).mean() >= 0.7
            or (grade, point) not in self._eligible_enhancement_items(fresh)
        ):
            return None
        self.operate_click(
            *point, name=f"选择未锁定未装备的 {grade} 级装备",
            after_sleep=0.5, require_fresh_target=True,
        )
        screen = self._wait_equipment(
            lambda s: s.enhance_selection_count == 1 and s.inventory in (None, inventory)
            and s.enhance_mark(point)
        )
        if screen is None:
            return None
        check = dismantle_check_point(screen.frame)
        if check is None:
            return None
        self.operate_click(*check, name="核对强化选择", after_sleep=0.5, require_fresh_target=True)
        return [grade]

    def _eligible_enhancement_items(self, screen):
        frame = screen.frame
        if frame.shape[0] <= FHD_1080.height:
            frame = cv2.resize(
                frame, (FHD_1080.width, FHD_1080.height), interpolation=cv2.INTER_CUBIC
            )
            frame = cv2.addWeighted(frame, 1.6, cv2.GaussianBlur(frame, (0, 0), 1), -0.6, 0)
        return [
            (grade, point)
            for grade in DISMANTLE_TARGET_GRADES
            for point in self._grade_points(frame, (grade,))
            if unprotected_gear(screen.frame, point) and not screen.enhance_mark(point)
        ]

    def _set_enhancement_limits(self, cap):
        screen = self._wait_equipment(
            lambda s: s.enhance_total == 1 and s.enhance_switch()[0] is not None
        )
        if screen is None:
            return None
        enabled, switch = screen.enhance_switch()
        if not enabled:
            self.operate_click(
                *switch, name="启用强化后自动分解", after_sleep=0.5, require_fresh_target=True
            )
        screen = self._wait_equipment(lambda s: s.enhance_total == 1 and s.fixed_enhancement)
        if screen is None:
            return None
        label = "单个目标强化值"
        if screen.row_amount(label) != 1:
            _, point = screen.row_control(label, "min", 0.41, 0.49, 0.025, 0.079)
            if not point:
                return None
            self.operate_click(
                *point, name=f"{label} MIN", after_sleep=0.35, require_fresh_target=True
            )
        return self._wait_equipment(lambda s: s.enhance_quote(1, cap) is not None)

    def _cancel_enhancement(self):
        screen = self._read_equipment()
        if screen.enhance_total != 1:
            return
        _, cancel = screen.find("取消", (0.38, 0.60, 0.49, 0.90))
        if cancel:
            self.operate_click(*cancel, name="取消强化", after_sleep=0.5, require_fresh_target=True)
            selection = self._wait_equipment(
                lambda s: s.enhance_total is None and s.enhance_selection_count is not None
                and not s.enhance_row("强化设置")
            )
            if selection is not None:
                self._leave_selection_page(selection)

    def _enhance_once(self, inventory, cycle, attempt):
        cap = self.config.get(ENHANCE_BUDGET, DEFAULT_ENHANCE_BUDGET)
        if type(cap) is not int or cap < 0:
            self.info_set(ENHANCE_MODE, "强化金币上限须为非负整数")
            return False
        cap = cap or DEFAULT_ENHANCE_BUDGET
        if any(self._grade_templates.get(grade) is None for grade in DISMANTLE_TARGET_GRADES):
            return False
        if inventory.inventory[0] == 0:
            return DISMANTLE_SKIPPED
        grades = self._select_enhancement(inventory, cycle)
        if grades is DISMANTLE_SKIPPED or grades is ENHANCE_ENTRY_FAILED:
            return grades
        if not grades or len(grades) != 1:
            return False
        count = 1
        dialog = self._set_enhancement_limits(cap)
        if dialog is None:
            self.info_set(ENHANCE_MODE, "强化设置或报价未确认，未提交")
            self._cancel_enhancement()
            return False
        expected = dialog.enhance_quote(count, cap)
        for reread in range(3):
            if reread:
                self.sleep(0.4)
            screen = self._read_equipment()
            quote = screen.enhance_quote(count, cap)
            if quote:
                break
        # 弹窗上的粒子特效会让按钮识别框抖动约 1 像素；余额和报价仍须完全一致。
        if (
            not quote
            or quote[:2] != expected[:2]
            or max(abs(a - b) for a, b in zip(quote[2], expected[2])) > 0.01
            or equipment_daily_cycle() != cycle
        ):
            self.info_set(
                ENHANCE_MODE,
                f"提交前复核未通过，未提交；首次（余额, 报价, 按钮）={expected}，复核={quote}",
            )
            self._cancel_enhancement()
            return False
        gold, cost, point = quote
        evidence = {
            "mode": ENHANCE_MODE,
            "inventory": list(inventory.inventory),
            "grades": grades,
            "count": count,
            "cap": cap,
            "quote": cost,
            "gold_before": gold,
            "attempt": attempt,
        }
        self._record_step(DISMANTLE_STEP, cycle, "pending", evidence)
        self._submit_equipment_click(DISMANTLE_STEP, cycle, screen, point, "强化并自动分解")
        if not self._confirm_enhancement(evidence):
            return False
        self._record_step(DISMANTLE_STEP, cycle, "pending", evidence)
        return True

    def _confirm_enhancement(self, evidence):
        count, cap, quote, before = (
            evidence.get(key) for key in ("count", "cap", "quote", "gold_before")
        )
        if not all(type(v) is int and v > 0 for v in (count, cap, quote, before)) or quote > min(
            before, cap
        ):
            return False
        stable = 0

        def matches(view):
            nonlocal stable
            after = view.enhance_gold
            valid = view.enhance_result(count) and after == before - quote
            stable = stable + 1 if valid else 0
            return stable >= 2

        result = self._wait_equipment(matches, timeout=20.0)
        if result is None:
            return False
        evidence.update(gold_after=result.enhance_gold, spent=before - result.enhance_gold)
        self.info_set("强化金币核对", f"实际消耗 {evidence['spent']}，上限 {cap}")
        return True

    def _open_dismantle_dialog(self, selected, before):
        screen = selected
        for _ in range(2):
            check = dismantle_check_point(screen.frame)
            if check is None:
                break

            def recheck_selection():
                fresh = self._read_equipment()
                if (fresh.inventory == before and fresh.selection_count == 1
                        and np.array_equal(self._grid_sample(fresh.frame),
                                           self._grid_sample(screen.frame))):
                    return dismantle_check_point(fresh.frame)
                return None

            self.operate_click(
                *check, name="核对分解选择", after_sleep=0.5, retry_target=recheck_selection,
            )
            dialog = self._wait_equipment(lambda view: view.dismantle_dialog is not None)
            if dialog is not None:
                return dialog
            screen = self._read_equipment()
            if screen.dismantle_dialog is not None:
                return screen
            if screen.inventory != before or screen.selection_count != 1:
                break
        evidence = {"已选件数": screen.selection_count, "库存": screen.inventory}
        self.info_set(DISMANTLE_STEP, f"分解核对弹窗未确认，{evidence}")
        capture_failure_frame(self, "dismantle_selected", selected.frame, recognition=evidence)
        capture_failure_frame(
            self, "dismantle_dialog_unconfirmed", screen.frame, recognition=evidence,
        )
        return None

    def _enter_dismantle_selection(self, inventory):
        if inventory.selection_page is not None:
            return inventory
        before = inventory.inventory
        screen = inventory

        def recheck_entry():
            fresh = self._read_equipment()
            if fresh.inventory == before and fresh.selection_page is None:
                return fresh.dismantle_entry
            return None

        for attempt in range(2):
            entry = screen.dismantle_entry
            if entry is None or screen.inventory != before:
                return None
            self.operate_click(
                *entry, name="进入装备分解选择", after_sleep=0.6, retry_target=recheck_entry,
            )
            selecting = self._wait_equipment(lambda view: view.selection_count == 0)
            if selecting is not None:
                return selecting
            if attempt == 0:
                screen = self._read_equipment()
        return None

    def _close_dismantle_result(self, *, expected_inventory=None):
        max_clicks = 3
        previous_inventory = None
        result_frames = 0

        def ready(view):
            nonlocal previous_inventory, result_frames
            inventory = view.inventory if view.dismantle_entry is not None else None
            backpack_confirmed = (
                inventory is not None
                and inventory == previous_inventory
                and (expected_inventory is None or inventory == expected_inventory)
            )
            previous_inventory = inventory
            result_frames = result_frames + 1 if view.dismantle_result is not None else 0
            return backpack_confirmed or (attempt < max_clicks and result_frames >= 2)

        for attempt in range(max_clicks + 1):
            screen = self._wait_equipment(ready, timeout=8.0 if attempt == 0 else 5.0)
            if screen is None:
                break
            if screen.dismantle_entry is not None:
                return screen
            self.info_set(DISMANTLE_STEP, f"关闭分解结果（{attempt + 1}/{max_clicks}）")
            self.operate_click(*screen.dismantle_result, name="关闭分解结果", after_sleep=1.2)
            result_frames = 0
        self.info_set(DISMANTLE_STEP, "分解结果退出或背包数量仍待确认")
        return None

    @staticmethod
    def _same_gear_cell(point, tried):
        return any(abs(point[0] - x) < GRID_CELL_SIZE[0] / 2
                   and abs(point[1] - y) < GRID_CELL_SIZE[1] / 2 for x, y in tried)

    def _scan_scored_gear(self, screen, max_score, tried):
        started = monotonic()
        cells, occupied = screen.occupied_badge_cells()
        pending = [(point, crop) for point, crop in cells if not self._same_gear_cell(point, tried)]
        if not pending:
            return []
        crops = [crop for _, crop in pending]
        result = self.executor.ocr_lib().ocr(crops, det=False, cls=False)
        reads = result[0] if result and len(result) == 1 else None
        if reads is None or len(reads) != len(pending):
            self.info_set("装备徽章复扫", f"待识{len(pending)}格，识别结果数量不符")
            return None
        found = []
        rejected = 0
        for (point, _), (text, confidence) in zip(pending, reads, strict=True):
            score = parse_badge_rec_score(text, confidence)
            if score is None:
                rejected += 1
            elif score <= max_score:
                found.append((score, point))
        found.sort()
        self.info_set("装备徽章复扫", f"占用{occupied}格，待识{len(pending)}格，"
                      f"合格{len(found)}格，拒绝{rejected}格，"
                      f"耗时{(monotonic() - started) * 1000:.0f}ms，候选{found[:1]}")
        return found

    def _confirm_scanned_gear(self, filtered, point, original):
        fresh = self._read_equipment()
        confirmed = (fresh.equipment_grid_visible and fresh.dismantle_entry
                     and fresh.inventory == filtered.inventory
                     and np.abs(self._grid_sample(fresh.frame)
                                - self._grid_sample(filtered.frame)).mean() < 0.7
                     and fresh.same_gear_art(point, original))
        return bool(confirmed), fresh

    def _refine_once(self, inventory, cycle, attempt=None):
        under_17_only = self.config.get(REFINE_MODE_KEY) == REFINE_MODE_UNDER_17
        max_score = 17 if under_17_only else MAX_REFINABLE_SCORE
        filtered = self._prepare_refine_inventory(inventory, under_17_only)
        if filtered is REFINE_SKIPPED:
            return REFINE_SKIPPED
        if filtered is None:
            return False
        refine = self._find_open_refine_page(filtered, cycle, under_17_only, max_score)
        if refine is None:
            return False
        if equipment_daily_cycle() != cycle:
            return False
        return self._submit_refine_click(refine, cycle, attempt)

    def _prepare_refine_inventory(self, inventory, under_17_only: bool):
        if getattr(inventory, "selection_page", None) is not None:
            inventory = self._leave_selection_page(inventory)
            if inventory is None:
                return None
            if not inventory.equipment_grid_visible:
                inventory = self._open_inventory()
                if inventory is None:
                    self.info_set(REFINE_STEP, "退出选择页后未能重新打开装备背包")
                    return None
        if not self._apply_refinement_filter(inventory, under_17_only):
            return None
        empty_frames = 0

        def filtered_grid(screen):
            nonlocal empty_frames
            if not screen.equipment_grid_visible:
                empty_frames = 0
                return False
            if not all(grid_blank_rows(screen.frame)):
                empty_frames = 0
                return True
            empty_frames += 1
            return empty_frames >= 2

        filtered = self._wait_equipment(filtered_grid, timeout=5.0)
        if filtered is None:
            self.info_set(REFINE_STEP, "未确认筛选后的装备列表")
            self._close_equipment_filter(self._read_equipment())
            return None
        if empty_frames >= 2:
            return REFINE_SKIPPED
        return filtered

    def _pick_refine_candidate(
        self, filtered, under_17_only: bool, max_score: int, tried: list, rescan_available: bool,
    ):
        while True:
            if not filtered.equipment_grid_visible:
                return None, None, None, filtered, rescan_available, False
            # A truncated full-frame score (18 → 8) must never override a badge read.
            scanned = self._scan_scored_gear(filtered, MAX_BADGE_SCORE, tried)
            if scanned is None:
                self.info_set(REFINE_STEP, "装备徽章批量识别未对齐，中止本次选件")
                return None, None, None, filtered, rescan_available, True
            if scanned and scanned[0][0] <= max_score:
                score, gear_point = scanned[0]
            elif (under_17_only and not scanned and not filtered.scored_gear()
                  and filtered.first_equipment_cell
                  and not filtered.gear_badge_reading(filtered.first_equipment_cell)[0]
                  and not self._same_gear_cell(filtered.first_equipment_cell, tried)):
                score, gear_point = None, filtered.first_equipment_cell
                self.info_set(REFINE_STEP, "徽章未读出分数，按已确认的 17▼ 筛选使用首格")
            else:
                self.info_set(REFINE_STEP, f"筛选列表未识别到 6～{max_score} 分的可用装备")
                return None, None, None, filtered, rescan_available, True
            from_local_scan = score is not None
            original = filtered.gear_retry_images(gear_point)
            confirmed, fresh = self._confirm_scanned_gear(filtered, gear_point, original)
            if confirmed:
                return score, gear_point, original, fresh, rescan_available, from_local_scan
            if not (rescan_available and fresh.equipment_grid_visible
                    and fresh.inventory == filtered.inventory):
                self.info_set(REFINE_STEP, "复扫后背包或网格仍在变化，未点击装备")
                return None, None, None, fresh, rescan_available, from_local_scan
            rescan_available = False
            filtered = fresh

    def _open_refine_gear_detail(
        self, filtered, cycle, gear_point, score, original, from_local_scan, retry_available,
    ):
        try:
            self.operate_click(*gear_point, name="查看筛选后的装备", after_sleep=0.5,
                               require_fresh_target=True)
            detail = self._wait_gear_detail()
            if detail is None and retry_available:
                view = self._check_gear_retry(filtered.inventory, gear_point, score, original,
                                              require_local_badge=from_local_scan)
                if view is None:
                    return None, retry_available
                if view.detail_refine:
                    detail = view
                elif view.detail_close:
                    detail = self._wait_gear_detail()
                elif equipment_daily_cycle() == cycle:
                    retry_available = False
                    self.operate_click(*gear_point, name="重新查看原格装备", after_sleep=0.5,
                                       require_fresh_target=True)
                    detail = self._wait_gear_detail()
                else:
                    self.info_set(REFINE_STEP, "日常周期已变更，未补点")
                    return None, retry_available
        except InputTargetChanged:
            self.info_set(REFINE_STEP, "查看装备前输入环境变化，本次点击未发送")
            return None, retry_available
        if detail is None:
            self.info_set(REFINE_STEP, "未打开装备详情，已停止查看装备")
        return detail, retry_available

    def _find_open_refine_page(self, filtered, cycle, under_17_only: bool, max_score: int):
        tried = []
        retry_available = True
        rescan_available = True
        for _ in range(3):
            score, gear_point, original, filtered, rescan_available, from_local_scan = (
                self._pick_refine_candidate(
                    filtered, under_17_only, max_score, tried, rescan_available,
                )
            )
            if gear_point is None:
                return None
            tried.append(gear_point)
            detail, retry_available = self._open_refine_gear_detail(
                filtered, cycle, gear_point, score, original, from_local_scan, retry_available,
            )
            if detail is None:
                return None
            if not detail.detail_refine:
                filtered = self._close_equipment_detail(detail)
                if filtered is None or not filtered.equipment_grid_visible:
                    return None
                continue
            self.operate_click(*detail.detail_refine, name="打开精炼装备分数", after_sleep=0.6)
            refine = self._wait_equipment(
                lambda screen: screen.refine_maxed or screen.refine_ready is not None
            )
            if refine is None:
                self.info_set(REFINE_STEP, "未确认精炼页面状态")
                return None
            if not refine.refine_maxed:
                return refine
            self.info_set(REFINE_STEP, "精炼页显示已达到最大强化级别，换下一件")
            filtered = self._leave_refinement(refine)
            if filtered is not None and filtered.detail_close:
                filtered = self._close_equipment_detail(filtered)
            if filtered is None or not filtered.equipment_grid_visible:
                return None
        return None

    def _submit_refine_click(self, refine, cycle, attempt):
        # 不核对所需材料、金币消耗，点击后也不对比余额：读数稍有出入或重复都会误判而放弃。
        # 精炼页和亮着的按钮确认后只点一次精炼，随后退出精炼页。
        point = refine.refine_ready
        self._record_step(REFINE_STEP, cycle, "pending", {"clicked": True}, attempt=attempt)
        self._submit_equipment_click(REFINE_STEP, cycle, refine, point, "精炼一次")
        self.sleep(1.5)
        return True

    def _wait_gear_detail(self):
        detail = self._wait_equipment(lambda view: view.detail_refine is not None)
        if detail is None:
            detail = self._wait_equipment(lambda view: view.detail_refine or view.detail_close,
                                          timeout=1.0)
        return detail

    def _check_gear_retry(self, inventory, point, score, original, *, require_local_badge=False):
        for observation in range(2):
            if observation:
                self.sleep(0.4)
            view = self._read_equipment()
            if view.detail_refine or view.detail_close:
                return view
            if not (view.equipment_grid_visible and view.dismantle_entry
                    and view.inventory == inventory and view.same_gear_art(point, original)):
                self.info_set(REFINE_STEP, "背包或原格画面已变化，未补点")
                return None
            if score is None:
                if view.first_equipment_cell != point:
                    self.info_set(REFINE_STEP, "筛选后的首格未确认，未补点")
                    return None
            else:
                scores, badge = view.gear_badge_reading(point)
                local_scores = None
                if require_local_badge or not scores:
                    boxes = self.ocr(frame=badge, threshold=0.55,
                                     name="复核原格装备分数", log=False)
                    local_scores = badge_score_numbers(EquipmentScreen(badge, boxes))
                if ((scores and scores != {score})
                        or (local_scores is not None and local_scores != {score})):
                    self.info_set(REFINE_STEP, "原格装备分数未确认，未补点")
                    return None
        return view

    def _submit_equipment_click(self, step, cycle, screen, point, name):
        store = run_history.default_store()
        pending = store.stage(EQUIPMENT_DAILY_OWNER, step)
        attempted = False

        def recheck_submission():
            if (equipment_daily_cycle() == cycle
                    and store.stage(EQUIPMENT_DAILY_OWNER, step) == pending
                    and np.array_equal(self.capture_frame(), screen.frame)):
                return point
            return None

        def submit():
            nonlocal attempted
            if attempted and recheck_submission() is None:
                return False
            attempted = True
            self.operate_click(*point, name=name, after_sleep=0.8, retry_target=recheck_submission)
            return True

        try:
            if not self.click_relocating_unsent(submit):
                raise InputTargetChanged("装备确认画面或待提交记录变化，本次点击尚未发送")
        except InputTargetChanged as error:
            if (error.input_not_dispatched and pending.get("state") == "pending"
                    and pending.get("scope") == cycle):
                store.retire_stages(
                    EQUIPMENT_DAILY_OWNER, {step: pending}, "输入保护确认未发送装备提交",
                )
            raise

    def _apply_refinement_filter(self, inventory, under_17_only):
        if not inventory.equipment_grid_visible:
            self.info_set(REFINE_STEP, "未确认装备背包筛选入口")
            return False
        self.operate_click(*FILTER_BUTTON_POINT, name="打开装备筛选", after_sleep=0.5)
        dialog = self._wait_equipment(lambda screen: screen.filter_dialog, timeout=5.0)
        for score, wanted, action in (
            (False, True, "筛选+9以上装备"),
            (True, under_17_only, "筛选17分以下装备" if under_17_only else "取消17分筛选"),
        ):
            if dialog is None:
                break
            point, selected = dialog.filter_choice(score=score)
            if selected is None:
                dialog = None
                break
            if selected is not wanted:
                self.operate_click(*point, name=action, after_sleep=0.35)
                dialog = self._wait_equipment(
                    lambda screen: screen.filter_choice(score=score)[1] is wanted, timeout=4.0
                )
        if (
            dialog is None or dialog.filter_choice(score=False)[1] is not True
            or dialog.filter_choice(score=True)[1] is not under_17_only
            or dialog.filter_confirm is None
        ):
            self.info_set(REFINE_STEP, "未确认装备筛选条件或确认按钮")
            self._close_equipment_filter(self._read_equipment())
            return False
        # 「确认」本次筛选，保留游戏的已保存偏好。
        self.operate_click(*dialog.filter_confirm, name="确认装备筛选", after_sleep=0.6)
        return True

    def _close_equipment_filter(self, screen):
        if not screen.filter_overlay:
            return None
        if screen.filter_cancel:
            self.operate_click(*screen.filter_cancel, name="关闭装备筛选", after_sleep=0.6)
        elif not self.dismiss_blocking_modal(screen.frame, context="装备筛选"):
            return None
        return self._wait_equipment(lambda view: view.equipment_grid_visible)

    def _leave_refinement(self, screen):
        def left_forge(view):
            return not view.refinement_page and (view.detail_close or view.dismantle_entry)

        if self._click_top_left_back(screen.frame, 1):
            returned = self._wait_equipment(left_forge, timeout=3.0)
            if returned is not None:
                return returned
        screen = self._read_equipment()
        if left_forge(screen):
            return screen
        if not screen.refinement_page:
            return None
        self.operate_click(*REFINEMENT_BACK_POINT, name="退出精炼页", after_sleep=0.7)
        returned = self._wait_equipment(left_forge, timeout=4.0)
        if returned is not None:
            return returned
        return self._wait_equipment(left_forge, timeout=2.0)

    def _close_equipment_detail(self, screen):
        self.operate_click(*screen.detail_close, name="关闭装备详情", after_sleep=0.6)
        return self._wait_equipment(lambda view: view.equipment_grid_visible)

    def _leave_equipment(self, *, guard=None):
        screen = self._read_equipment()
        if guard is not None and not guard(screen):
            return False
        if screen.refinement_page:
            screen = self._leave_refinement(screen)
            if screen is None:
                return False
        if screen.detail_close:
            screen = self._close_equipment_detail(screen)
            if screen is None:
                return False
        if screen.dismantle_entry or (screen.bag_open and screen.inventory is None):
            self.operate_click(*BACKPACK_BACK_POINT, name="退出装备背包", after_sleep=0.8)
        return self.recover_daily_home()

    def _needs_reconciliation(self) -> bool:
        try:
            store = run_history.default_store()
            if store.pending_stages("GearCraftFarmTask", ""):
                return True
            record = store.stage(EQUIPMENT_DAILY_OWNER, DISMANTLE_STEP)
            return (
                record.get("state") == "pending" and record["evidence"].get("mode") == ENHANCE_MODE
            ) or store.stage(EQUIPMENT_DAILY_OWNER, REFINE_STEP).get("state") == "pending"
        except RuntimeError:
            return True

    @property
    def waits_for_login(self):
        return not self._needs_reconciliation()

    def recover_daily_home(self) -> bool:
        return not self._needs_reconciliation() and super().recover_daily_home()

    def _fail(self, stage, *, frame=None):
        # 失败时留一张现场图，方便下次按图校准（实机识别问题很难只靠日志定位）。
        try:
            path = self.save_frame(
                "equipment_daily_failed", self.capture_frame() if frame is None else frame,
            )
            self.log_warning(f"装备日常失败截图：{path}")
        except Exception as exc:
            self.log_warning(f"装备日常失败截图保存失败：{exc}")
        self.info_set("状态", f"{self.name}未完成：{stage}。")
        return False

    def run(self):
        """Run daily equipment enhancement/dismantle and refine steps.

        @returns True when finished or already reconciled, False on failure.
        """
        if not bool(self.config.get("启用", True)):
            return self._fail("任务未启用")
        cycle = equipment_daily_cycle()
        self.info_set("日常周期", float(cycle))
        enhance = self.config.get(EQUIPMENT_MODE_KEY) == ENHANCE_MODE
        steps = ((DISMANTLE_STEP, self._enhance_once if enhance else self._dismantle_once),
                 (REFINE_STEP, self._refine_once))
        store = run_history.default_store()
        if store.pending_stages("GearCraftFarmTask", ""):
            return self._fail("请先在制作N装刷精炼粉末中核对上次提交")
        records = {step: store.stage(EQUIPMENT_DAILY_OWNER, step) for step, _ in steps}
        pending = [step for step, record in records.items() if record.get("state") == "pending"]
        if len(pending) > 1:
            return self._fail("多笔装备操作仍待确认")
        recovered = False
        if pending:
            step = pending[0]
            record = records[step]
            dismantle = records[DISMANTLE_STEP]
            if step == REFINE_STEP and (
                dismantle.get("state") not in {"done", "deferred"}
                or dismantle.get("scope") != record["scope"]
                or dismantle["evidence"].get("attempt") != record["evidence"].get("attempt")
            ):
                return self._fail("上次提交的分解和精炼记录不一致")
            action = ENHANCE_MODE if record["evidence"].get("mode") == ENHANCE_MODE else step
            self.info_set("状态", f"核对上次提交：{action}")
            if not self._reconcile_submission(step, record["evidence"]):
                return self._fail(f"上次提交的{action}仍待确认")
            self._record_step(step, record["scope"], "done", record["evidence"])
            records[step] = {**record, "state": "done"}
            recovered = record["scope"] == cycle

        completed = {
            step: record["evidence"].get("attempt")
            for step, record in records.items()
            if record.get("state") == "done" and record.get("scope") == cycle
        }
        both_done = (
            len(completed) == len(steps) and completed[DISMANTLE_STEP] == completed[REFINE_STEP]
        )
        only_incomplete = enhance or bool(self.config.get("_仅执行未完成步骤", False))
        # Keep a partially completed attempt together. A full run requested again
        # after completion must start a distinct attempt, even in the same cycle.
        dismantle = records[DISMANTLE_STEP]
        if dismantle.get("scope") == cycle and dismantle.get("state") == "deferred":
            attempt = dismantle["evidence"]["attempt"]
        elif DISMANTLE_STEP in completed and (not both_done or only_incomplete or recovered):
            attempt = completed[DISMANTLE_STEP]
        else:
            attempt = uuid4().hex

        deferred = False
        no_gear = "没有符合条件的 N 或 R 级装备，已跳过"
        for step, perform in steps:
            action = ENHANCE_MODE if step == DISMANTLE_STEP and enhance else step
            if step in completed and completed[step] == attempt:
                evidence = records[step]["evidence"]
                skipped = evidence.get("skipped") == "no_eligible_equipment"
                if not skipped:
                    action = ENHANCE_MODE if evidence.get("mode") == ENHANCE_MODE else step
                status = "已确认完成" if recovered or not both_done else "本日已完成"
                self.info_set(action, no_gear if skipped else status)
                continue
            self.info_set("状态", f"装备日常：{action}")
            inventory = self._open_inventory()
            outcome = perform(inventory, cycle, attempt) if inventory is not None else False
            if outcome is ENHANCE_ENTRY_FAILED:
                return False
            if not outcome:
                if (step == DISMANTLE_STEP and not enhance and inventory is not None
                        and store.stage(EQUIPMENT_DAILY_OWNER, step).get("state") != "pending"):
                    fresh = self._read_equipment()
                    if fresh.selection_count == 0 and fresh.inventory == inventory.inventory:
                        self._record_step(step, cycle, "deferred", attempt=attempt)
                        self.info_set(step, "已确认未选中装备，分解待重试")
                        deferred = True
                        continue
                return self._fail(("分解待重试，" if deferred else "") + f"未能确认{action}")
            if outcome is DISMANTLE_SKIPPED:
                self._record_step(
                    step, cycle, "done", {"skipped": "no_eligible_equipment"}, attempt=attempt
                )
                self.info_set(action, no_gear)
                continue
            if outcome is REFINE_SKIPPED:
                self._record_step(
                    step, cycle, "done", {"skipped": "no_refinable_equipment"}, attempt=attempt
                )
                self.info_set(step, "当前筛选条件下没有装备，已跳过")
                continue
            submission = store.stage(EQUIPMENT_DAILY_OWNER, step)
            evidence = submission.get("evidence") if submission.get("state") == "pending" else None
            self._record_step(step, cycle, "done", evidence, attempt=attempt)
            self.info_set(action, "已确认完成")
        self._leave_equipment()
        if deferred:
            self.info_set("状态", "装备日常：精炼已处理，分解待重试")
            return False
        self.info_set("状态", f"{self.name}完成。")
        self.log_completion("装备日常：分解和精炼流程已结束。")
        return True
