"""Craft a batch of equipment in the workshop, then dismantle only N gear for powder."""

from __future__ import annotations

import re
from time import monotonic
from typing import NamedTuple
from uuid import uuid4

import cv2
import numpy as np

from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.equipment_daily import (
    BULK_ADJUST_ORDER,
    BULK_CONTROL_NAMES,
    BULK_TARGET_STATE,
    bulk_control_enabled,
    bulk_control_point,
    dismantle_bulk_button_point,
    dismantle_bulk_n_only_ready,
    dismantle_cancel_button_point,
    dismantle_check_point,
)
from src.tasks.EquipmentDailyTask import EquipmentDailyTask
from src.tasks.gear_craft_vision import read_craft_screen

OWNER = "GearCraftFarmTask"
CRAFT_STEP = "制作N装备"
DISMANTLE_STEP = "分解全部N装备"
TASK_NAME = "制作N装刷精炼粉末"
SCROLL_POINT = (0.70, 0.62)
VIEW_STABLE_MEAN = 0.7
CRAFT_ENTRY_ATTEMPTS = 2
CRAFT_NO_REACTION_TIMEOUT = 10.0
CRAFT_NO_REACTION_POLLS = 8
BULK_PANEL_OPEN_ATTEMPTS = 2
BULK_PANEL_OPEN_TIMEOUT = 4.0
BULK_ADJUST_WAIT_TIMEOUT = 2.5
BULK_MAX_ADJUST_CLICKS = 16
BULK_CONFIRM_TIMEOUT = 5.0
BULK_CONFIRM_POLL_INTERVAL = 0.25
BULK_CANCEL_LEAVE_ATTEMPTS = 2
BULK_OUTCOME_DIALOG = "dialog"
BULK_OUTCOME_EMPTY = "empty"


class BulkConfirmResult(NamedTuple):
    outcome: str
    screen: object


def powder_from_labels(labels):
    """Read the powder number from the confirmation dialog OCR labels."""
    text = "".join(str(label[0]) for label in labels)
    text = re.sub(r"\s+", "", text)
    match = re.search(r"(?:通过分解)?(?:可以)?获得([1-9]\d*)个精炼粉末", text)
    return int(match.group(1)) if match else None


def craft_screen_summary(screen):
    if screen is None:
        return "未读取到页面"
    craft = getattr(screen, "craft", None)
    return (
        f"类型={getattr(screen, 'kind', None)}，"
        f"数量={getattr(screen, 'quantity', None)}，"
        f"拥有={getattr(screen, 'owned_count', None)}，"
        f"材料={getattr(screen, 'materials', ())}，"
        f"费用={getattr(craft, 'cost', None)}，"
        f"按钮状态={getattr(craft, 'enabled', None)}"
    )


class GearCraftFarmTask(EquipmentDailyTask):
    """One button workflow: craft up to MAX, then dismantle every selectable N card.

    The task deliberately reuses EquipmentDailyTask OCR, grade masks, selection and
    result dialogs. It never calls the old one-item dismantle submission. Before each
    irreversible click its own task stage is persisted; an unresolved submission is
    reconciled before another craft or dismantle can start.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = TASK_NAME
        self.description = (
            "装备背包开造前先分解已有N装备，每轮制作装备（数量拉到MAX）后，"
            "返回背包分解全部可分解的N装备，获得精炼粉末。"
        )
        self.icon = TaskIcon.TILES
        self.group_name = "日常/周常"
        self.group_icon = TaskIcon.CALENDAR
        self.visible = True
        # EquipmentDailyTask installs its own one-item/refine controls. Keep the
        # generic BaseBD2Task options but do not expose unrelated inherited knobs.
        for key in ("装备模式", "精炼筛选模式", "强化金币上限"):
            self.default_config.pop(key, None)
            self.config_type.pop(key, None)
            self.config_description.pop(key, None)
        self.default_config.update({"启用": True, "制作轮数": 1})
        self.config_type["制作轮数"] = {"min": 1, "max": 20, "step": 1}
        self.config_description["制作轮数"] = (
            "每次运行执行几轮：每轮制作一次MAX数量，再分解全部可分解的N装备。"
        )

    def _record_step(self, step, cycle, state, evidence=None, *, attempt=None):
        if attempt is not None:
            evidence = {**(evidence or {}), "attempt": attempt}
        run_history.default_store().save_stage(OWNER, step, state, cycle, evidence=evidence)

    def _pending_steps(self):
        store = run_history.default_store()
        return [step for step in (CRAFT_STEP, DISMANTLE_STEP)
                if store.stage(OWNER, step).get("state") == "pending"]

    def _needs_reconciliation(self):
        try:
            return bool(self._pending_steps())
        except RuntimeError:
            return True

    def _read_craft(self):
        frame = self.capture_frame()
        boxes = self.ocr(frame=frame, threshold=0.55, target_height=1080, log=False)
        screen = read_craft_screen(frame, boxes)
        self.info_set("制作页 OCR", " ".join(getattr(box, "name", "") for box in boxes)[:220])
        return screen

    def _wait_craft(self, predicate, timeout=8.0):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            screen = self._read_craft()
            if predicate(screen):
                return screen
            self.sleep(0.4)
        return None

    @staticmethod
    def _in_equipment_bag(screen):
        return (
            screen is not None
            and getattr(screen, "inventory", None) is not None
            and getattr(screen, "dismantle_entry", None) is not None
        )

    @staticmethod
    def _bag_main_ready(screen):
        return (
            GearCraftFarmTask._in_equipment_bag(screen)
            and getattr(screen, "craft_entry", None) is not None
        )

    def _enter_craft_from_bag(self, timeout=6.0, attempts=CRAFT_ENTRY_ATTEMPTS):
        """Click the equipment-bag bottom 装备制作 button and confirm craft OCR."""
        for attempt in range(attempts):
            screen = self._read_equipment()
            if not self._bag_main_ready(screen):
                screen = self._open_inventory()
                if screen is not None and not self._bag_main_ready(screen):
                    screen = self._wait_equipment(self._bag_main_ready, timeout=4.0)
            if not self._bag_main_ready(screen):
                self.info_set("制作", "未确认装备背包主界面及装备制作入口")
                return None
            try:
                self.operate_click(
                    *screen.craft_entry,
                    name="进入装备制作列表",
                    after_sleep=0.7,
                    require_fresh_target=True,
                )
            except InputTargetChanged:
                self.info_set("制作", "打开装备制作前输入目标变化，未发送或需重新确认")
                return None
            craft = self._wait_craft(
                lambda view: getattr(view, "kind", None) in ("list", "detail"),
                timeout=timeout,
            )
            if craft is not None:
                return craft
            after = self._read_equipment()
            if not self._bag_main_ready(after):
                self.info_set("制作", "点击装备制作后未确认进入制作页，停止")
                return None
            if attempt + 1 >= attempts:
                break
            self.info_set(
                "制作",
                f"点击装备制作后仍停留在装备背包，有限重试（{attempt + 2}/{attempts}）",
            )
        self.info_set("制作", "多次点击装备制作后仍未确认进入制作列表")
        return None

    def _craft_list_sample(self, screen):
        """Return a stable-comparison sample for the recipe panel, or None."""
        if getattr(screen, "kind", None) != "list":
            return None
        frame = getattr(screen, "frame", None)
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[0] < 20 or frame.shape[1] < 20):
            return None
        height, width = frame.shape[:2]
        grid = frame[
            round(0.16 * height):round(0.95 * height),
            round(0.38 * width):round(0.89 * width),
        ]
        return cv2.resize(
            grid, (160, 120), interpolation=cv2.INTER_AREA,
        ).astype(np.int16)

    def _craft_list_settled(self, timeout=6.0):
        """Wait for scroll inertia/rebound to stop and return a fresh list screen."""
        deadline = monotonic() + timeout
        previous, stable = None, 0
        while monotonic() < deadline:
            screen = self._read_craft()
            sample = self._craft_list_sample(screen)
            if sample is None:
                return None
            if previous is not None and float(np.abs(sample - previous).mean()) < VIEW_STABLE_MEAN:
                stable += 1
                if stable >= 2:
                    return screen
            else:
                stable = 0
            previous = sample
            self.sleep(0.35)
        return None

    def _scroll_craft_list_to_bottom(self, screen, *, max_scrolls=24):
        """Scroll the recipe panel down until two settled wheel bursts do not move it."""
        reference = self._craft_list_sample(screen)
        if reference is None:
            return None
        unchanged = 0
        for _ in range(max_scrolls):
            self.scroll_client(SCROLL_POINT, -4, count=2, after_sleep=0.55)
            screen = self._craft_list_settled()
            sample = self._craft_list_sample(screen)
            if sample is None:
                return None
            if float(np.abs(sample - reference).mean()) < VIEW_STABLE_MEAN:
                unchanged += 1
                if unchanged >= 2:
                    return screen
            else:
                unchanged = 0
            reference = sample
        return None

    def _open_craft_detail(self):
        """Enter the N recipe from a fresh list screenshot; no guessed success."""
        screen = self._read_craft()
        if screen.kind == "detail" and getattr(screen, "target_verified", False) is True:
            return screen
        if screen.kind != "list":
            return None
        # The recipe panel opens above its lower N rows.  The recorded N sword
        # position is only valid once the list has reached and settled at bottom.
        screen = self._scroll_craft_list_to_bottom(screen)
        if screen is None:
            self.info_set("制作", "制作列表未稳定滚动到底部，禁止选择配方")
            return None
        self.info_set("制作", "已确认制作列表滚动到底部稳定，选择N级佣兵剑配方")
        # This only chooses a recipe; it spends nothing if OCR/pixels are not the
        # expected detail screen after the click.
        point = getattr(screen, "first_n_recipe_point", None) or (0.4072, 0.7363)
        try:
            self.operate_click(*point, name="选择N级佣兵剑配方", after_sleep=0.7,
                               require_fresh_target=True)
        except InputTargetChanged:
            self.info_set("制作", "打开配方前输入目标变化，未发送或需重新确认")
            return None
        return self._wait_craft(
            lambda view: view.kind == "detail"
            and getattr(view, "target_verified", False) is True,
            timeout=6.0,
        )

    def _wait_max_applied(self, before, timeout=4.0):
        """Require a changed, stable full quantity reading after clicking MAX."""
        before_quantity = getattr(before, "quantity", None)
        previous = None
        last_view = None
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            view = self._read_craft()
            last_view = view
            signature = None
            craft = getattr(view, "craft", None)
            if (getattr(view, "kind", None) == "detail"
                    and getattr(view, "target_verified", False) is True
                    and isinstance(view.quantity, int) and not isinstance(view.quantity, bool)
                    and view.quantity > 0 and view.quantity != before_quantity
                    and view.owned_count is not None
                    and getattr(craft, "point", None) is not None):
                signature = (view.quantity, view.owned_count,
                             getattr(craft, "cost", None))
            if signature is not None and signature == previous:
                return view
            previous = signature
            self.sleep(0.4)
        self.info_set(
            "制作核对",
            "点击MAX后未得到稳定且数量确实改变的完整读数；"
            f"最后读数：{craft_screen_summary(last_view)}",
        )
        return None

    def _retire_unsent(self, step, cycle, reason):
        """Archive pending only when the input layer confirms nothing was sent."""
        try:
            store = run_history.default_store()
            pending = store.stage(OWNER, step)
        except (OSError, RuntimeError, ValueError) as exc:
            self.info_set("待核对", f"无法读取未发送记录，未改归档状态：{exc}")
            return False
        if pending.get("state") != "pending" or pending.get("scope") != cycle:
            return False
        try:
            store.retire_stages(OWNER, {step: pending}, reason)
        except RuntimeError as exc:
            self.info_set("待核对", f"未发送记录归档失败，仍保留原记录：{exc}")
            return False
        self.info_set("待核对", reason)
        return True

    def _wait_craft_finished(self, before_owned, expected_quantity, timeout=180.0,
                             *, no_reaction_timeout=CRAFT_NO_REACTION_TIMEOUT):
        started = False
        saw_owned_change = False
        last_screen = None
        no_reaction_polls = 0
        started_at = monotonic()
        deadline = started_at + timeout
        no_reaction_deadline = min(
            deadline, started_at + max(0.0, float(no_reaction_timeout))
        )
        while monotonic() < deadline:
            screen = self._read_craft()
            last_screen = screen
            kind = getattr(screen, "kind", None)
            if kind == "progress":
                started = True
                self.info_set(
                    "制作进度",
                    f"{getattr(screen, 'progress_done', None)}/"
                    f"{getattr(screen, 'progress_total', None)}",
                )
            elif kind in ("detail", "result"):
                owned = getattr(screen, "owned_count", None)
                # Inventory can briefly show intermediate values while the
                # workshop finishes. Only the exact requested increment proves
                # how many items this submission produced.
                if (owned is not None and before_owned is not None
                        and isinstance(expected_quantity, int)
                        and not isinstance(expected_quantity, bool)
                        and owned - before_owned == expected_quantity):
                    return screen
                if owned is not None and before_owned is not None and owned != before_owned:
                    saw_owned_change = True
            if not started and not saw_owned_change:
                no_reaction_polls += 1
                if (no_reaction_polls >= CRAFT_NO_REACTION_POLLS
                        or monotonic() >= no_reaction_deadline):
                    self.info_set(
                        "制作",
                        "点击制作后无反应（未观察到进度条且拥有数未增加）；"
                        f"最后读数：{craft_screen_summary(last_screen)}；"
                        "保留pending等待核对，不重复点击",
                    )
                    return None
            self.sleep(0.5)
        self.info_set(
            "制作",
            f"等待制作完成超时；最后读数：{craft_screen_summary(last_screen)}；"
            "保留pending等待核对，不重复点击",
        )
        return None

    def _craft_once(self, cycle):
        screen = self._open_craft_detail()
        if screen is None or getattr(screen, "target_verified", False) is not True:
            self.info_set("制作", "未确认目标为N级佣兵剑，禁止制作")
            return None
        # A detail opened first time has an explicit MAX preset in the game.
        if screen.max_point is None:
            self.info_set("制作", "未找到数量MAX按钮")
            return None
        try:
            self.operate_click(*screen.max_point, name="制作数量设为MAX", after_sleep=0.5,
                               require_fresh_target=True)
        except InputTargetChanged:
            self.info_set("制作", "MAX点击前输入目标变化")
            return None
        # Quantity itself must change and two full readings must agree.  A
        # material/cost-only OCR change cannot justify submission.
        screen = self._wait_max_applied(screen, timeout=4.0)
        if screen is None:
            return None
        quantity, owned = screen.quantity, screen.owned_count
        action = screen.craft
        if (getattr(screen, "kind", None) != "detail"
                or getattr(screen, "target_verified", False) is not True
                or not isinstance(quantity, int) or isinstance(quantity, bool)
                or quantity <= 0 or owned is None
                or action is None or getattr(action, "point", None) is None):
            self.info_set(
                "制作核对",
                f"数量={quantity}，拥有={owned}，"
                f"材料={getattr(screen, 'materials', ())}，按钮={action}",
            )
            return None
        attempt = uuid4().hex
        materials = [list(pair) for pair in (getattr(screen, "materials", None) or ())]
        evidence = {"quantity": quantity, "owned_before": owned,
                    "materials": materials,
                    "cost": getattr(action, "cost", None),
                    "craft_enabled": getattr(action, "enabled", None),
                    "grade": "N", "target": "N 佣兵剑",
                    "target_verified": True}
        self._record_step(CRAFT_STEP, cycle, "pending", evidence, attempt=attempt)
        try:
            self.operate_click(*action.point, name=f"制作{quantity}个装备", after_sleep=0.4,
                               require_fresh_target=True)
        except InputTargetChanged as error:
            if getattr(error, "input_not_dispatched", False) is True:
                self._retire_unsent(CRAFT_STEP, cycle, "制作提交确定未发送，归档pending")
            else:
                self.info_set("制作", "提交前输入目标变化；保留pending等待核对，不补点")
            return None
        finished = self._wait_craft_finished(owned, quantity)
        if finished is None:
            self.info_set("制作核对", "已提交但完成状态待核对；保留pending，不再次提交")
            return None
        evidence["owned_after"] = finished.owned_count
        self._record_step(CRAFT_STEP, cycle, "done", evidence, attempt=attempt)
        self.info_set("制作", f"已确认制作{quantity}个，拥有数 {owned} → {finished.owned_count}")
        return evidence

    def _back_to_equipment_bag(self, timeout=15.0, max_backs=4):
        """Leave craft detail/list via top-left back_point and confirm the equipment bag."""
        deadline = monotonic() + timeout
        backs = 0
        unknown_waits = 0
        while monotonic() < deadline:
            craft = self._read_craft()
            kind = getattr(craft, "kind", None)
            back_point = getattr(craft, "back_point", None)
            if kind in ("detail", "list", "result") and back_point is not None:
                if backs >= max_backs:
                    break
                try:
                    self.operate_click(
                        *back_point,
                        name="返回装备背包",
                        after_sleep=0.8,
                        require_fresh_target=True,
                    )
                except InputTargetChanged:
                    self.info_set("制作", "返回装备背包前输入目标变化，停止")
                    return None
                backs += 1
                continue
            if kind == "progress":
                self.sleep(0.5)
                continue
            bag = self._read_equipment()
            if self._in_equipment_bag(bag):
                return bag
            if kind == "unknown":
                unknown_waits += 1
                if unknown_waits <= 2:
                    self.sleep(0.5)
                    continue
            break
        self.info_set("制作", "未直接确认装备背包主界面，安全回退打开装备背包")
        bag = self._open_inventory()
        if bag is None:
            self.info_set("制作", "未能返回装备背包")
            return None
        if not self._in_equipment_bag(bag):
            bag = self._wait_equipment(self._in_equipment_bag, timeout=4.0)
        if bag is None or not self._in_equipment_bag(bag):
            self.info_set("制作", "回退后仍未确认装备背包主界面")
            return None
        return bag

    @staticmethod
    def _bulk_button_point(screen):
        point = getattr(screen, "dismantle_bulk_button", None)
        if point is not None:
            return point
        frame = getattr(screen, "frame", None)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return None
        return dismantle_bulk_button_point(frame)

    @staticmethod
    def _cancel_button_point(screen):
        point = getattr(screen, "dismantle_cancel_button", None)
        if point is not None:
            return point
        frame = getattr(screen, "frame", None)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            return None
        return dismantle_cancel_button_point(frame)

    @staticmethod
    def _bulk_state(screen):
        reader = getattr(screen, "dismantle_bulk_state", None)
        if not callable(reader):
            return None
        state = reader()
        return state if isinstance(state, dict) else None

    @classmethod
    def _bulk_values(cls, screen):
        state = cls._bulk_state(screen)
        if state is None:
            return None, None
        return state, {
            key: bulk_control_enabled(state.get(key)) for key in BULK_TARGET_STATE
        }

    @classmethod
    def _bulk_state_changed(cls, screen, previous):
        state, current = cls._bulk_values(screen)
        if state is None or any(current[key] is None for key in BULK_TARGET_STATE):
            return False
        return any(current[key] is not previous[key] for key in BULK_TARGET_STATE)

    @staticmethod
    def _bulk_state_text(values):
        return "，".join(
            f"{BULK_CONTROL_NAMES[key]}={values.get(key)}" for key in BULK_ADJUST_ORDER
        )

    def _open_bulk_panel(self, screen):
        for _ in range(BULK_PANEL_OPEN_ATTEMPTS):
            if (
                getattr(screen, "dismantle_bulk_panel", False)
                and getattr(screen, "dismantle_reward", None) is None
            ):
                return screen
            if getattr(screen, "dismantle_reward", None) is not None:
                self.info_set("批量筛选", "当前已有分解确认弹窗，未打开批量筛选面板")
                return None
            point = self._bulk_button_point(screen)
            if point is None:
                self.info_set("批量筛选", "未确认选择页右下角[•••]按钮")
                return None
            try:
                self.operate_click(
                    *point,
                    name="打开批量筛选面板",
                    after_sleep=0.5,
                    require_fresh_target=True,
                )
            except InputTargetChanged:
                self.info_set("批量筛选", "打开批量筛选面板前输入目标变化")
                return None
            opened = self._wait_equipment(
                lambda view: (
                    getattr(view, "dismantle_bulk_panel", False)
                    and getattr(view, "dismantle_reward", None) is None
                ),
                timeout=BULK_PANEL_OPEN_TIMEOUT,
            )
            if opened is not None:
                return opened
            screen = self._read_equipment()
            if (
                getattr(screen, "dismantle_bulk_panel", False)
                and getattr(screen, "dismantle_reward", None) is None
            ):
                return screen
        self.info_set(
            "批量筛选",
            f"点击[•••]后仍未确认批量筛选面板（重试{BULK_PANEL_OPEN_ATTEMPTS}次）",
        )
        return None

    def _wait_bulk_confirmation(self, timeout=None):
        if timeout is None:
            timeout = BULK_CONFIRM_TIMEOUT
        deadline = monotonic() + timeout
        while True:
            screen = self._read_equipment()
            if getattr(screen, "dismantle_reward", None) is not None:
                return BulkConfirmResult(BULK_OUTCOME_DIALOG, screen)
            if bool(getattr(screen, "dismantle_empty_toast", False)):
                if getattr(screen, "dismantle_reward", None) is None:
                    return BulkConfirmResult(BULK_OUTCOME_EMPTY, screen)
            if monotonic() >= deadline:
                self.info_set("批量筛选", "点击[✓]后超时未见分解确认框或空装备提示")
                return None
            self.sleep(BULK_CONFIRM_POLL_INTERVAL)

    def _configure_bulk_select_n(self, selecting, before):
        """Open [•••], enforce the exact 13-control N-only state, then click [✓]."""
        screen = self._open_bulk_panel(selecting)
        if screen is None:
            return None
        clicks = 0
        while True:
            state, values = self._bulk_values(screen)
            if state is None:
                self.info_set("批量筛选", "未读取到批量筛选面板控件状态，未提交分解")
                return None
            unknown = [key for key in BULK_ADJUST_ORDER if values[key] is None]
            if unknown:
                names = "、".join(BULK_CONTROL_NAMES[key] for key in unknown)
                self.info_set(
                    "批量筛选",
                    f"无法确认批量筛选控件状态：{names}，未提交分解",
                )
                return None
            if dismantle_bulk_n_only_ready(state):
                break
            if clicks >= BULK_MAX_ADJUST_CLICKS:
                self.info_set(
                    "批量筛选",
                    f"调整批量筛选控件已达上限{clicks}次仍未达标，未提交分解"
                    f"（当前：{self._bulk_state_text(values)}）",
                )
                return None
            key = next(
                key
                for key in BULK_ADJUST_ORDER
                if values[key] is not BULK_TARGET_STATE[key]
            )
            point = bulk_control_point(state.get(key))
            if point is None:
                self.info_set(
                    "批量筛选",
                    f"未确认控件{BULK_CONTROL_NAMES[key]}点击位置，未提交分解",
                )
                return None
            try:
                self.operate_click(
                    *point,
                    name=f"批量筛选调整：{BULK_CONTROL_NAMES[key]}",
                    after_sleep=0.4,
                    require_fresh_target=True,
                )
            except InputTargetChanged:
                self.info_set("批量筛选", "调整批量筛选控件前输入目标变化，未提交分解")
                return None
            clicks += 1
            previous = values
            updated = self._wait_equipment(
                lambda view: (
                    getattr(view, "dismantle_bulk_panel", False)
                    and getattr(view, "dismantle_reward", None) is None
                    and self._bulk_state_changed(view, previous)
                ),
                timeout=BULK_ADJUST_WAIT_TIMEOUT,
            )
            if updated is not None:
                screen = updated
                continue
            current = self._read_equipment()
            if getattr(current, "dismantle_reward", None) is not None:
                self.info_set("批量筛选", "调整批量筛选时弹出分解确认框，未提交分解")
                return None
            if not getattr(current, "dismantle_bulk_panel", False):
                self.info_set("批量筛选", "调整批量筛选时面板消失，未提交分解")
                return None
            _, current_values = self._bulk_values(current)
            if (
                current_values is not None
                and current_values != previous
                and all(value is not None for value in current_values.values())
            ):
                screen = current
                continue
            self.info_set(
                "批量筛选",
                f"控件{BULK_CONTROL_NAMES[key]}点击后状态未变化，未提交分解",
            )
            return None
        if getattr(screen, "inventory", before) != before:
            self.info_set("批量筛选", "批量筛选期间库存与背包不一致，未提交分解")
            return None
        frame = getattr(screen, "frame", None)
        check = (
            dismantle_check_point(frame)
            if isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] >= 3
            else None
        )
        if check is None:
            self.info_set("批量筛选", "未识别到选择页绿色[✓]确认按钮，未提交分解")
            return None
        try:
            self.operate_click(
                *check,
                name="核对批量筛选选择",
                after_sleep=0.4,
                require_fresh_target=True,
            )
        except InputTargetChanged:
            self.info_set("批量筛选", "点击绿色[✓]前输入目标变化，未提交分解")
            return None
        return self._wait_bulk_confirmation()

    def _leave_bulk_selection_to_bag(self, screen):
        current = screen
        for _ in range(BULK_CANCEL_LEAVE_ATTEMPTS):
            point = self._cancel_button_point(current)
            if point is None:
                break
            try:
                self.operate_click(
                    *point,
                    name="点红色[×]退出批量选择",
                    after_sleep=0.6,
                    require_fresh_target=True,
                )
            except InputTargetChanged:
                current = self._read_equipment()
                break
            current = self._read_equipment()
            if self._bag_main_ready(current):
                return current
            if getattr(current, "selection_page", None) is None:
                break
        if self._bag_main_ready(current):
            return current
        returned = None
        if getattr(current, "selection_page", None) is not None:
            returned = self._leave_selection_page(current)
            if returned is not None and self._bag_main_ready(returned):
                return returned
            current = returned if returned is not None else self._read_equipment()
            if getattr(current, "dismantle_bulk_panel", False):
                point = self._bulk_button_point(current)
                if point is not None:
                    try:
                        self.operate_click(
                            *point,
                            name="收起批量筛选面板",
                            after_sleep=0.5,
                            require_fresh_target=True,
                        )
                    except InputTargetChanged:
                        pass
                    current = self._read_equipment()
            if getattr(current, "selection_page", None) is not None:
                returned = self._leave_selection_page(current)
        if returned is None or not self._bag_main_ready(returned):
            returned = self._wait_equipment(self._bag_main_ready, timeout=4.0)
        if returned is not None and self._bag_main_ready(returned):
            return returned
        current = self._read_equipment()
        if (getattr(current, "selection_page", None) is None
                and not self._bag_main_ready(current)):
            self.info_set("分解N装备", "退出选择页后已离开装备背包，安全回退重新打开装备背包")
            returned = self._open_inventory()
            if returned is not None and not self._bag_main_ready(returned):
                returned = self._wait_equipment(self._bag_main_ready, timeout=4.0)
            if returned is not None and self._bag_main_ready(returned):
                return returned
        return None

    def _expected_inventory(self, inventory, count):
        if inventory is None or inventory[0] < count:
            return None
        return inventory[0] - count, inventory[1]

    def _wait_dismantle_done(self, expected_inventory, timeout=30.0):
        """Observe the irreversible submission without clicking confirm a second time."""
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            screen = self._read_equipment()
            if screen.dismantle_result_visible:
                return "result", screen
            if (screen.inventory == expected_inventory and screen.dismantle_entry is not None
                    and screen.selection_count is None):
                return "inventory", screen
            self.sleep(0.45)
        return None, None

    def _after_dismantle(self, evidence):
        expected = tuple(evidence["inventory_after"])
        outcome, observed = self._wait_dismantle_done(expected)
        if outcome is None:
            self.info_set("分解N装备", "已提交但结果未确认；保留pending，不重复点击确认")
            return None
        if outcome == "result":
            screen = self._close_dismantle_result(expected_inventory=expected)
        else:
            screen = observed
        if screen is None or screen.inventory != expected or screen.dismantle_entry is None:
            self.info_set("分解N装备", "分解动画已离开但库存未与扣除件数对账，保留pending")
            return None
        return screen

    def _dismantle_batch(self, cycle, allow_empty=False, already_in_bag=False,
                         leave_after=False):
        if already_in_bag:
            current = self._read_equipment()
            if (self._in_equipment_bag(current)
                    or getattr(current, "selection_page", None) is not None):
                inventory = current
            else:
                inventory = self._open_inventory()
        else:
            inventory = self._open_inventory()
        if inventory is None:
            self.info_set("分解N装备", "未能打开装备背包")
            return None
        before = inventory.inventory
        selecting = self._enter_dismantle_selection(inventory)
        if selecting is None:
            self.info_set("分解N装备", "未能进入一键分解选择页")
            return None
        if selecting.inventory != before:
            self.info_set("分解N装备", "分解选择页库存与背包不一致，未选择")
            return None
        outcome = self._configure_bulk_select_n(selecting, before)
        if outcome is None:
            self.info_set("分解N装备", "批量筛选配置、绿色[✓]确认或确认框未完成，未提交分解")
            return None
        if outcome.outcome == BULK_OUTCOME_EMPTY:
            if getattr(outcome.screen, "dismantle_reward", None) is not None:
                self.info_set("分解N装备", "空装备提示与确认框同时出现，未提交分解")
                return None
            returned = self._leave_bulk_selection_to_bag(outcome.screen)
            if returned is None:
                self.info_set("分解N装备", "无待分解N装提示后未能回到装备背包主界面")
                return None
            self.info_set("分解N装备", "批量筛选提示无待分解N装，视为分解阶段完成（0件）")
            if leave_after and not self._leave_equipment():
                self.info_set("分解N装备", "无待分解N装后未能离开装备界面")
                return None
            return {"count": 0, "grade": "N", "inventory_before": list(before),
                    "inventory_after": list(before), "expected_powder": None,
                    "skipped": "no_n_equipment"}
        if outcome.outcome != BULK_OUTCOME_DIALOG:
            self.info_set("分解N装备", f"批量筛选确认结果未知：{outcome.outcome}")
            return None
        dialog = outcome.screen
        reward = getattr(dialog, "dismantle_reward", None)
        if not isinstance(reward, (tuple, list)) or len(reward) < 4:
            self.info_set("分解N装备", f"未确认纯N级分解确认弹窗：奖励={reward}")
            return None
        count = reward[0]
        if type(count) is not int or count <= 0 or reward[3] != "N":
            self.info_set(
                "分解N装备",
                f"弹窗与仅N级精炼粉末的预期不符：奖励={reward}",
            )
            return None
        selected_count = getattr(dialog, "selection_count", None)
        if (
            type(selected_count) is int
            and selected_count > 0
            and selected_count != count
        ):
            self.info_set(
                "分解N装备",
                f"弹窗分解数量{count}与已选{selected_count}件不一致，未提交",
            )
            return None
        confirm = reward[1]
        if not isinstance(confirm, (tuple, list)) or len(confirm) != 2:
            self.info_set("分解N装备", "未确认分解确认按钮位置，未提交")
            return None
        expected_inventory = self._expected_inventory(before, count)
        if expected_inventory is None:
            self.info_set("分解N装备", "分解数量超过背包库存，未提交")
            return None
        powder = powder_from_labels(getattr(dialog, "labels", ()) or ())
        attempt = uuid4().hex
        evidence = {"count": count, "grade": "N", "inventory_before": list(before),
                    "inventory_after": list(expected_inventory), "expected_powder": powder}
        self._record_step(DISMANTLE_STEP, cycle, "pending", evidence, attempt=attempt)
        try:
            self.operate_click(*confirm, name=f"确认分解{count}件N装备", after_sleep=0.8,
                               require_fresh_target=True)
        except InputTargetChanged as error:
            if getattr(error, "input_not_dispatched", False) is True:
                self._retire_unsent(DISMANTLE_STEP, cycle, "分解提交确定未发送，归档pending")
            else:
                self.info_set("分解N装备", "提交前输入目标变化；保留pending等待核对，不补点")
            return None
        result = self._after_dismantle(evidence)
        if result is None:
            return None
        evidence["inventory_confirmed"] = list(result.inventory)
        self._record_step(DISMANTLE_STEP, cycle, "done", evidence, attempt=attempt)
        powder_text = str(powder) if powder is not None else "待识别"
        self.info_set("精炼粉末", f"本次分解{count}件N装备，弹窗显示获得{powder_text}个精炼粉末")
        if leave_after and not self._leave_equipment():
            self.info_set("分解N装备", "分解完成但未能离开装备界面")
            return None
        return evidence

    def _reconcile_craft(self, record):
        evidence = record.get("evidence", {})
        before = evidence.get("owned_before")
        screen = self._read_craft()
        finished = None
        if screen.kind == "progress":
            finished = self._wait_craft_finished(before, evidence.get("quantity", 1), timeout=180.0)
        elif screen.kind in ("detail", "result") and screen.owned_count is not None:
            quantity = evidence.get("quantity")
            if (before is not None and isinstance(quantity, int)
                    and screen.owned_count - before == quantity):
                finished = screen
        if finished is None:
            self.info_set("待核对", "上次制作提交的完成证据不足，未重新制作")
            return False
        evidence["owned_after"] = finished.owned_count
        self._record_step(CRAFT_STEP, record["scope"], "done", evidence,
                          attempt=evidence.get("attempt"))
        self.info_set("恢复", "上次制作已确认完成")
        return True

    def _reconcile_dismantle(self, record):
        evidence = record.get("evidence", {})
        expected = tuple(evidence.get("inventory_after", ()))
        if len(expected) != 2:
            return False
        # Give an in-flight confirm animation one short observation window only.
        outcome, _ = self._wait_dismantle_done(expected, timeout=4.0)
        if outcome is None:
            self.info_set("待核对", "上次分解提交仍无法核对，未重复确认")
            return False
        result = self._after_dismantle(evidence)
        if result is None:
            return False
        evidence["inventory_confirmed"] = list(result.inventory)
        self._record_step(DISMANTLE_STEP, record["scope"], "done", evidence,
                          attempt=evidence.get("attempt"))
        self.info_set("恢复", "上次分解库存已对账完成")
        return True

    def _reconcile_pending(self):
        pending = self._pending_steps()
        if not pending:
            return True
        if len(pending) > 1:
            self.info_set("待核对", "同时存在制作与分解pending，拒绝继续")
            return False
        store = run_history.default_store()
        step = pending[0]
        record = store.stage(OWNER, step)
        ok = (
            self._reconcile_craft(record)
            if step == CRAFT_STEP
            else self._reconcile_dismantle(record)
        )
        return ok

    def run(self):
        if not bool(self.config.get("启用", True)):
            return self._fail("任务未启用")
        try:
            rounds = int(self.config.get("制作轮数", 1))
        except (TypeError, ValueError):
            return self._fail("制作轮数不是整数")
        if not 1 <= rounds <= 20:
            return self._fail("制作轮数需在 1～20 之间")
        try:
            reconciled = self._reconcile_pending()
        except RuntimeError as exc:
            self.info_set("待核对", f"阶段记录不可用，未执行任何操作：{exc}")
            return self._fail("上次提交记录不可用")
        if not reconciled:
            return self._fail("上次提交仍待核对")
        self.info_set("进度", "制作刷粉：开造前分解已有N装备")
        pre_bag = self._open_inventory()
        if pre_bag is None:
            return self._fail("未能打开装备背包")
        pre_dismantled = self._dismantle_batch(
            uuid4().hex, allow_empty=True, already_in_bag=True,
        )
        if pre_dismantled is None:
            return self._fail("开造前批量分解阶段未完成")
        completed = []
        for round_index in range(1, rounds + 1):
            cycle = uuid4().hex
            self.info_set("进度", f"制作刷粉 {round_index}/{rounds}：进入装备制作")
            if self._enter_craft_from_bag() is None:
                return self._fail("未能确认进入装备制作页")
            self.info_set("进度", f"制作刷粉 {round_index}/{rounds}：制作N装备")
            crafted = self._craft_once(cycle)
            if crafted is None:
                return self._fail("制作阶段未完成")
            self.info_set("进度", f"制作刷粉 {round_index}/{rounds}：返回装备背包")
            if self._back_to_equipment_bag() is None:
                return self._fail("制作完成但未能返回装备背包")
            self.info_set("进度", f"制作刷粉 {round_index}/{rounds}：分解全部N装备")
            dismantled = self._dismantle_batch(cycle, already_in_bag=True)
            if dismantled is None:
                return self._fail("批量分解阶段未完成")
            completed.append({"crafted": crafted["quantity"],
                              "dismantled": dismantled["count"],
                              "powder": dismantled.get("expected_powder")})
        self._leave_equipment()
        self.info_set("结果", str(completed))
        self.info_set("状态", f"{self.name}完成：{rounds}轮")
        self.log_completion(f"制作刷精炼粉末：完成{rounds}轮，{completed}")
        return True
