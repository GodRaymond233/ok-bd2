"""每日结算：米饭按双倍优先用完，火把补最缺的圣石，再一键结算。

这个任务是 2026-12-03 版本「经营管理」被「每日结算」替换后的收菜入口。
次数调整通过读回纠偏；提交前核对实际次数与当前免费余额，付费提示只点取消。
"""

from __future__ import annotations

import re
from time import monotonic

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.compat.child_session import ChildSessionClickBlocked
from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import quick_hunt_plan as plans
from src.tasks import run_history
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.daily_settlement_vision import (
    BACK_POINT,
    DOUBLE_ROWS,
    HIGHEST,
    HUNT_ROWS,
    KEEP_DIFFICULTY,
    KEEP_STAGE,
    MAX_X,
    MIN_X,
    PLUS_TEN_X,
    PLUS_X,
    RICE_ROWS,
    ROW_GOBLIN,
    ROW_HUNT,
    ROW_SLIME,
    ROW_STONE,
    SETTLEMENT_ENTRY_REFERENCE_POINT,
    STONE_CAVES,
    STONE_DIFFICULTIES,
    STONE_LEAST,
    STONE_OFF,
    STONE_ORDER,
    STONE_STOCK_ROI,
    TITLE_ROI,
    TOP_BAR_ROI,
    SettlementScreen,
    clean_sublabel,
    double_badge_present,
    mask_dim_stone_stock_backdrop,
    parse_stone_stock,
    pick_rice_row,
    stone_target,
)
from src.tasks.settlement_costs import footer_costs
from src.tasks.task_vision_mixin import TaskVisionMixin
from src.utils.calibration import FHD_1080

SETTLEMENT_NAME = "每日结算"
FOOTER_CHECK_ROI = (0.70, 0.90, 0.96, 0.99)
FOOTER_OCR_ROI = (0.72, 0.90, 0.96, 0.99)
PAGE_POLL_INTERVAL = 0.4
DIFFICULTY_RETRIES = 5
RICE_STRATEGY_DOUBLE = "双倍图优先"
RICE_STRATEGIES = (
    RICE_STRATEGY_DOUBLE,
    "狩猎场 MAX",
    "哥布林遗迹 MAX",
    "史莱姆王国 MAX",
    "不动米饭",
    "自定义刷取方案",
)
STONE_STRATEGIES = (STONE_LEAST, *STONE_ORDER, STONE_OFF)
SETTLEMENT_SUBMISSION = "每日结算资源提交"
NO_REWARD_SETTLE_CONFIRM_SECONDS = 5.0
POST_REWARD_SETTLE_CONFIRM_SECONDS = 1.0
REWARD_POPUP_SETTLE_SECONDS = 0.4
MAX_REWARD_POPUPS = 8
PAID_CANCEL_ROI = (0.15, 0.2, 0.85, 0.90)
PAID_MANUAL_HINT = "；未能点击取消，请手动关闭付费提示"
ALREADY_DONE = object()


def cave_identity(label):
    text = "".join(char for char in (label or "") if char.isalnum())
    caves = [name for name in STONE_CAVES.values() if name in text]
    levels = [level for level in STONE_DIFFICULTIES if level in text]
    if len(caves) == len(levels) == 1:
        return caves[0], levels[0]
    return None


class DailySettlementTask(TaskVisionMixin, BaseBD2Task):
    waits_for_login = True
    """Consume rice/torches through the unified 每日结算 page, then claim rewards."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_vision_state()
        self.name = SETTLEMENT_NAME
        self.description = (
            "每日结算默认刷当前狩猎场一次，剩余米饭刷金币，火把补数量最少的圣石。"
            "一键日常会接着使用免费鸡尾酒进行镜中之战。"
        )
        self.icon = TaskIcon.COMPLETED
        self.group_name = "日常/周常"
        self.group_icon = TaskIcon.CALENDAR
        self.visible = True

        self.default_config.update(
            {
                "启用": True,
                "每日结算米饭策略": "自定义刷取方案",
                "每日结算双倍优先": "哥布林遗迹",
                "每日结算圣石目标": STONE_LEAST,
                "每日结算火把分配": "用完可用火把",
                plans.PLAN_KEY: "",
                "编辑刷取方案": "",
                "每日结算狩猎场关卡": KEEP_STAGE,
                **{f"每日结算{row}难度": HIGHEST for row in HUNT_ROWS},
                "每日结算界面等待秒数": 12.0,
                "每日结算执行等待秒数": 60.0,
                "每日结算 OCR 阈值": 0.5,
            }
        )
        self.config_description.update(
            {
                "启用": "是否执行每日结算。",
                "每日结算米饭策略": "双倍图优先会先看哥布林遗迹/史莱姆王国的 UP 角标，"
                "没有角标时刷狩猎场；也可以固定某一行或不动米饭。",
                "每日结算双倍优先": "两张图同时有 UP 角标时优先刷哪一张。",
                "每日结算圣石目标": "火把给数量最少的属性，或指定属性；不打圣石洞穴会保留火把。",
                "每日结算界面等待秒数": "点击入口后等待每日结算页面出现的最长时间。",
                "每日结算执行等待秒数": "点击一键进行后等待奖励弹窗和结算完成的最长时间。",
                "每日结算 OCR 阈值": "每日结算界面文字识别的最低置信度。",
            }
        )
        self.config_type.update(
            {
                "每日结算米饭策略": {
                    "type": "drop_down",
                    "options": list(RICE_STRATEGIES),
                },
                "每日结算双倍优先": {
                    "type": "drop_down",
                    "options": list(DOUBLE_ROWS),
                },
                "每日结算圣石目标": {
                    "type": "drop_down",
                    "options": list(STONE_STRATEGIES),
                },
                plans.PLAN_KEY: {"hidden": True},
                "每日结算火把分配": {"type": "drop_down", "options": ["只刷一次", "用完可用火把"]},
                **{
                    f"每日结算{row}难度": {
                        "type": "drop_down",
                        "options": [KEEP_DIFFICULTY, *reversed(STONE_DIFFICULTIES), HIGHEST],
                    }
                    for row in HUNT_ROWS
                },
                "每日结算界面等待秒数": {"min": 4.0, "max": 40.0, "step": 1.0},
                "每日结算执行等待秒数": {"min": 8.0, "max": 90.0, "step": 1.0},
                "每日结算 OCR 阈值": {"min": 0.1, "max": 0.95, "step": 0.01},
            }
        )
        visible_keys = [
            "每日结算米饭策略",
            "每日结算双倍优先",
            "编辑刷取方案",
            *(f"每日结算{row}难度" for row in HUNT_ROWS),
            "每日结算狩猎场关卡",
            "每日结算圣石目标",
            "每日结算火把分配",
            "每日结算界面等待秒数",
            "每日结算执行等待秒数",
            "每日结算 OCR 阈值",
        ]
        self.config_type["启用"] = {"sub_configs": {True: visible_keys}}
        ordered_keys = ("启用", *visible_keys)
        self.default_config = {
            **{key: self.default_config[key] for key in ordered_keys if key in self.default_config},
            **{key: value for key, value in self.default_config.items() if key not in ordered_keys},
        }

    # ------------------------------------------------------------------ run

    def run(self):
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "每日结算已禁用。")
            return False
        self.info_set("状态", "每日结算启动。")
        try:
            success = self._run_settlement()
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as error:
            if getattr(error, "input_not_dispatched", False) is not True:
                raise
            self._save_flow_diagnostic("settlement_input_unsent")
            return self._stop(f"操作多次重试仍未发送，已在原地停止：{error}")
        if success:
            self.info_set("状态", "每日结算完成。")
            self.log_completion("每日结算：已完成并返回主页。")
        return success

    def _run_settlement(self) -> bool:
        record = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
        self._rice_labels = {}
        self._scope = str(run_history.day_start_ts())
        phase = record.get("evidence", {}).get("phase", record.get("state"))
        if record.get("scope") == self._scope and phase in ("submitted", "rewarded"):
            current = self._read()
            if current.reward_dismiss or current.settlement_page:
                outcome = self._reconcile_settlement(
                    record, current, recovering=True, in_place=True,
                )
                if outcome != "reenter":
                    return outcome is True and self._return_home()
        view = self._enter_settlement()
        if view is None:
            return self._stop("点击每日结算入口后未确认页面")
        if record and phase not in ("verified", "verified_soft", "done", "not_executed"):
            outcome = self._reconcile_settlement(record, view, recovering=True)
            if outcome != "retry":
                return bool(outcome) and self._return_home()
            view = self._read()
        if record.get("scope") == self._scope and phase in ("verified", "verified_soft", "done"):
            return self._return_home()
        view = self._top(view)
        if not view.settlement_page:
            return self._stop("未确认每日结算列表")
        if view.button_enabled is False and all(view.row_state(row) == "done" for row in HUNT_ROWS):
            return self._return_home()
        ready = self._stable_balances(view)
        if ready is None:
            return self._stop("未确认免费米饭和火把，稍后可重试")
        view, balances = ready
        missing_on_clear = []
        for row in HUNT_ROWS:
            if not self._set_count(row, 0):
                current = self._read()
                if current.settlement_page and current.row_state(row) == "missing":
                    missing_on_clear.append(row)
                    continue
                return self._stop(f"{row} 未确认归零")
        cleared = self._read()
        cleared, clear_cost = self._read_costs(cleared)
        if missing_on_clear:
            has_visible = any(cleared.row_state(row) != "missing" for row in HUNT_ROWS)
            zero_resources = (
                cleared.button_enabled is False
                or (
                    clear_cost is not None
                    and clear_cost.get("rice", 0) == 0
                    and clear_cost.get("torch", 0) == 0
                )
            )
            if not (cleared.settlement_page and has_visible and zero_resources):
                return self._stop(f"{missing_on_clear[0]} 未确认归零")
        baseline = {k: v for k, v in (clear_cost or {}).items() if k == "base"}
        self.info_set("每日结算米饭", str(balances[0]))
        self.info_set("每日结算火把", str(balances[1]))
        rice = self._spend_rice(balances[0])
        if rice is None:
            return False
        torch = self._spend_torches(balances[1])
        if torch is None:
            return False
        if not any(rice.values()) and not torch[1] and not baseline:
            view = self._read()
            if view.settlement_page and view.button_enabled is False:
                return self._return_home()
        self._top(self._read())
        if not self._one_click(balances, rice, torch, baseline):
            return False
        return self._return_home()

    # -------------------------------------------------------------- reading

    def _ocr_threshold(self) -> float:
        return float(self.config.get("每日结算 OCR 阈值", 0.5))

    def _read(self) -> SettlementScreen:
        frame = self.capture_frame()
        boxes = self.ocr(
            frame=frame,
            threshold=self._ocr_threshold(),
            target_height=FHD_1080.height,
            log=False,
            name="每日结算",
        )
        view = SettlementScreen(frame, boxes)
        if (
            view.contains(SETTLEMENT_NAME, TITLE_ROI)
            and not view.button
            and not any(
                text in ("一键进行", "键进行")
                for text, _, _ in view.labels_in(FOOTER_CHECK_ROI)
            )
            and not view.modal_page
        ):
            footer_left, footer_top, footer_right, footer_bottom = FOOTER_OCR_ROI
            footer = self.ocr(
                frame=frame,
                x=footer_left,
                y=footer_top,
                to_x=footer_right,
                to_y=footer_bottom,
                threshold=self._ocr_threshold(),
                name="结算页脚",
            )
            view = SettlementScreen(frame, [*boxes, *footer])
        if view.settlement_page:
            top_left, top_top, top_right, top_bottom = TOP_BAR_ROI
            top = self.ocr(
                frame=frame, x=top_left, y=top_top, to_x=top_right, to_y=top_bottom,
                target_height=FHD_1080.height, threshold=self._ocr_threshold(),
                name="结算持有物资", log=False,
            )
            boxes = [box for box in view.boxes if not (
                top_left < (box.x + box.width / 2) / view.width < top_right
                and top_top < (box.y + box.height / 2) / view.height < top_bottom
            )]
            view = SettlementScreen(frame, [*boxes, *top])
        return view

    def _wait_page(self, predicate, timeout: float):
        deadline = monotonic() + max(0.0, timeout)
        view = None
        while monotonic() < deadline:
            view = self._read()
            if predicate(view):
                return view
            self.sleep(PAGE_POLL_INTERVAL)
        return None

    def _click(self, point, after_sleep: float = 0.6, name=None, *, fresh=False):
        return self.operate_click(
            *point, after_sleep=after_sleep, name=name, require_fresh_target=fresh,
        )

    def _guarded(self, step, name):
        try:
            return self.click_relocating_unsent(step) is not False
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as error:
            if getattr(error, "input_not_dispatched", False) is not True:
                raise
            self.info_set("输入恢复", f"{name}多次重试仍未发送，已停止该操作")
            return False

    def _click_located(self, view, locate, *, name, fresh=False, after_sleep=0.6):
        first_try = True

        def step():
            nonlocal view, first_try
            if not first_try:
                view = self._read()
            first_try = False
            point = locate(view)
            if point is ALREADY_DONE:
                return True
            if not point:
                return False
            try:
                return self._click(point, after_sleep, name, fresh=fresh)
            except ChildSessionClickBlocked as error:
                raise InputTargetChanged(str(error)) from error

        return self._guarded(step, name)

    def _scroll_checked(self, check, point, amount, *, name, after_sleep):
        def step():
            if not check(self._read()):
                return False
            return self.scroll_client(point, amount, count=1, after_sleep=after_sleep)

        return self._guarded(step, name)

    def _cancel_paid_prompt(self, view):
        def locate(current):
            if current.paid:
                return current.find("取消", PAID_CANCEL_ROI)[1]
            return None

        sent = self._click_located(view, locate, name="取消付费结算", fresh=True)
        return sent and not self._read().paid

    def _stop_on_paid_prompt(self, view, message):
        cancelled = self._cancel_paid_prompt(view)
        return self._stop(message + ("" if cancelled else PAID_MANUAL_HINT))

    def _enter_settlement(self):
        if not self.prepare_home("每日结算入口前主页确认"):
            self.info_set("每日结算页面", "未确认主页")
            return None

        def enter():
            view = self._read()
            if view.settlement_page:
                return True
            if not self._frame_confirms_home(view.frame, "每日结算入口复核"):
                return False
            _, point = view.find(".{0,2}每日结算", (0.04, 0.12, 0.30, 0.37))
            if point:
                return self.operate_click(*point, name="每日结算入口")
            return self._click_reference(*SETTLEMENT_ENTRY_REFERENCE_POINT, after_sleep=0.0)

        if self.click_relocating_unsent(enter) is False:
            return None
        view = self._wait_page(
            lambda page: page.settlement_page,
            float(self.config.get("每日结算界面等待秒数", 12.0)),
        )
        self.info_set("每日结算页面", "是" if view else "否")
        return view

    # ----------------------------------------------------------------- rice

    def _top(self, view):
        if view.settlement_page and not (view.row(ROW_HUNT) and view.row(ROW_HUNT)[1] < 0.19):
            self._scroll_checked(
                lambda current: current.settlement_page and not current.paid,
                (0.60, 0.52), 12, name="每日结算列表回顶", after_sleep=0.5,
            )
            return self._read()
        return view

    def _stable_balances(self, view, timeout=3):
        deadline = monotonic() + timeout
        reward_frames = 0
        while True:
            reward_frames = reward_frames + 1 if view.reward_dismiss else 0
            if reward_frames >= 2:
                return None
            current = view.balances() if view.settlement_page and not view.paid else None
            if current is not None:
                return view, current
            if view.paid:
                self._cancel_paid_prompt(view)
                return None
            if monotonic() >= deadline:
                return None
            self.sleep(0.5)
            view = self._read()

    def _costs(self, view):
        return footer_costs(
            view, lambda crops: self.executor.ocr_lib().ocr(crops, det=False, cls=False)[0]
        )

    def _read_costs(self, view):
        for attempt in range(3):
            costs = self._costs(view)
            if costs is not None or view.paid or not view.settlement_page:
                return view, costs
            if attempt < 2:
                self.sleep(.4)
                view = self._read()
        return view, None

    def _set_count(self, row, wanted, *, use_max=False):
        def read_count(view):
            for attempt in range(3):
                if view.paid:
                    self._cancel_paid_prompt(view)
                    return view, None
                if view.settlement_page:
                    state = view.row_state(row)
                    if state in ("locked", "done"):
                        return view, 0
                    count = view.row_count(row) if state == "active" else None
                    if count is not None:
                        return view, count
                if attempt < 2:
                    self.sleep(.35)
                    view = self._read()
            return view, None

        view, count = read_count(self._read())
        unchanged = 0
        # Include MIN, decimal steps, and retries for clicks the game drops.
        for _ in range(3 * (wanted // 10 + wanted % 10 + 3)):
            if count is None:
                return False
            if count == wanted:
                return True
            if view.row_state(row) != "active":
                return False
            if use_max:
                x = MAX_X
                use_max = False
            elif count > wanted:
                x = MIN_X
            elif wanted - count >= 10:
                x = PLUS_TEN_X
            else:
                x = PLUS_X
            first_try = True

            def click_step():
                nonlocal view, first_try
                if not first_try:
                    view, current = read_count(self._read())
                    if current is None:
                        return False
                    if current != count:
                        return True
                first_try = False
                point = view.row_action_point(row, x)
                if not point:
                    return False
                return self._click(point, name=f"每日结算 {row} 次数") is not False

            if not self.click_relocating_unsent(click_step):
                return False
            view, updated = read_count(self._read())
            unchanged = unchanged + 1 if updated == count else 0
            if unchanged >= 3:
                return False
            count = updated
        return count == wanted

    def _read_rice_badges(self, view):
        badges = {}
        for attempt in range(3):
            if not view.settlement_page:
                return self._plan_error("未确认米饭行")
            states = {}
            for row in DOUBLE_ROWS:
                states[row] = (
                    double_badge_present(view.frame, view.row(row)[1])
                    if view.row_state(row) == "active"
                    else False
                )
            if attempt and states == badges and None not in states.values():
                break
            badges = states
            if None in states.values():
                if not self._scroll_checked(
                    lambda current: current.settlement_page and not current.paid,
                    (0.60, 0.52), 8, name="每日结算双倍角标", after_sleep=0.5,
                ):
                    return self._plan_error("无法连续确认双倍角标")
            self.sleep(0.35)
            view = self._read()
        else:
            return self._plan_error("无法连续确认双倍角标")
        double = [row for row, enabled in badges.items() if enabled]
        capsules = [
            row
            for row in DOUBLE_ROWS
            if (p := view.row(row)) and view.contains("100%", (0.89, p[1] - 0.035, 0.95, p[1]))
        ]
        self.info_set(
            "每日结算双倍角标",
            f"UP：{'、'.join(double) or '无'}；加成：{'、'.join(capsules) or '无'}",
        )
        if not double:
            self.log_warning("每日结算：两个资源行均无 UP 角标，按当前方案分配")
            self.screenshot("每日结算_无双倍角标", frame=view.frame)
        return view, badges

    def _spend_rice(self, rice_before):
        view = self._read()
        strategy = self.config.get("每日结算米饭策略", "自定义刷取方案")
        counts = dict.fromkeys(RICE_ROWS, 0)
        if strategy == "不动米饭" or rice_before < plans.RICE_PER_HUNT:
            return counts
        if not view.settlement_page:
            return self._plan_error("未确认米饭行")
        plan = None
        if strategy == "自定义刷取方案":
            try:
                book = plans.load_book(self.config, settlement=True)
                plan = book["plans"][book["active"]]
            except ValueError as error:
                return self._plan_error(str(error))
        badges = {}
        if strategy == RICE_STRATEGY_DOUBLE or (
            plan and any(rule["condition"] != "always" for rule in plan["rules"])
        ):
            observed = self._read_rice_badges(view)
            if observed is None:
                return None
            view, badges = observed
        targets = {"hunt": ROW_HUNT, "gold": ROW_GOBLIN, "exp": ROW_SLIME}
        reserve = 0
        if plan is not None:
            try:
                rule, steps = plans.select_steps(
                    plan, {"金币": badges.get(ROW_GOBLIN), "经验": badges.get(ROW_SLIME)}
                )
                reserve = plan.get("reserve", 0)
            except ValueError as error:
                return self._plan_error(str(error))
        elif strategy in RICE_STRATEGIES:
            double = [row for row, enabled in badges.items() if enabled]
            row = pick_rice_row(strategy, double, self.config.get("每日结算双倍优先", ROW_GOBLIN))
            steps = [plans.step(next(key for key, value in targets.items() if value == row))]
            rule = strategy
        else:
            return self._plan_error("未识别米饭策略")
        self.info_set("每日结算米饭策略", rule)
        remaining = rice_before
        max_row = None
        for item in steps:
            n = plans.step_count(item, remaining, reserve)
            if not n:
                continue
            row = targets[item["target"]]
            state = view.row_state(row)
            if state in ("locked", "done"):
                row = ROW_HUNT
                state = view.row_state(row)
            if state == "missing":
                return self._plan_error(f"未确认{row}行，已停止分配米饭")
            if state != "active":
                continue
            remaining -= n * plans.RICE_PER_HUNT
            counts[row] += n
            if item["mode"] == "all" and reserve == 0:
                max_row = row
        for row in sorted(RICE_ROWS, key=lambda name: name == max_row):
            if counts[row]:
                if not self._configure_rice_row(row):
                    return None
                if not self._set_count(row, counts[row], use_max=(row == max_row)):
                    return self._plan_error(f"{row} 次数与方案不一致")
        self.info_set("每日结算米饭次数", str(counts))
        return counts

    def _plan_error(self, message):
        self._stop(message)
        return None

    def _spend_torches(self, torch_before):
        strategy = self.config.get("每日结算圣石目标", STONE_LEAST)
        view = self._read()
        if strategy == STONE_OFF or torch_before <= 0 or view.row_state(ROW_STONE) != "active":
            return None, 0, 0
        modal = self._open_settings(ROW_STONE)
        if not modal:
            return self._plan_error("未确认圣石设置")
        stock = None
        if strategy == STONE_LEAST:
            stock, modal = self._read_stone_stock(modal)
            if stock is None:
                return self._plan_error("未确认五种圣石库存")
            self.info_set("每日结算圣石库存", str(stock))
        cave = STONE_CAVES.get(stone_target(strategy, stock))
        if not cave:
            return self._plan_error("无法确定目标圣石")
        # 读取库存需要打开弹窗。原属性和难度已匹配时取消退出，避免重复选关。
        level = self.config.get(f"每日结算{ROW_STONE}难度", HIGHEST)
        expected = (cave, "极难")
        if level in (HIGHEST, "极难") and cave_identity(view.row_sublabel(ROW_STONE)) == expected:
            if modal.modal_name != ROW_STONE or modal.paid:
                return self._plan_error("未确认圣石设置，停止分配火把")
            closed = self._close_settings(modal, False)
            if not closed or not self._read_difficulty(
                ROW_STONE,
                lambda v: v.settlement_page
                and cave_identity(v.row_sublabel(ROW_STONE)) == expected,
                closed,
            ):
                return self._plan_error("未确认原圣石属性与极难，停止分配火把")
            identity = expected
        else:
            identity = self._configure_modal(ROW_STONE, modal, cave)
        if not identity:
            return None
        _, level = identity
        self.info_set("每日结算目标圣石", cave)
        self.info_set("每日结算圣石难度", level)
        # The row card shows only this cave's cost, even with rice rows selected.
        if not self._set_count(ROW_STONE, 1):
            return self._plan_error("未确认一次圣石狩猎")
        view = self._read()
        unit = None
        if view.settlement_page and not view.paid and view.row_count(ROW_STONE) == 1:
            unit = view.row_card_cost(ROW_STONE)
        if unit is None:
            view, costs = self._read_costs(view)
            unit = costs.get("torch") if costs else None
        if not unit or unit > torch_before:
            return self._plan_error("未能从成本栏确认免费火把单价")
        once = self.config.get("每日结算火把分配", "用完可用火把") == "只刷一次"
        count = 1 if once else torch_before // unit
        if not self._set_count(ROW_STONE, count, use_max=not once):
            return self._plan_error("圣石次数超过免费火把预算或读回不一致")
        self.info_set("每日结算火把次数", str(count))
        return (cave, level), count, unit * count

    def _read_stone_stock(self, view):
        left, top, right, bottom = STONE_STOCK_ROI
        previous = None
        for attempt in range(4):
            if not view.modal_page:
                # 首次未确认在弹窗内，或已退回结算页/出现付费提示，立即停止，绝不读背景数字。
                if (
                    attempt == 0
                    or attempt >= 3
                    or getattr(view, "settlement_page", False)
                    or getattr(view, "paid", False)
                ):
                    return None, view
                self.sleep(0.35)
                view = self._read()
                continue
            boxes = self.ocr(
                frame=view.frame,
                x=left,
                y=top,
                to_x=right,
                to_y=bottom,
                threshold=self._ocr_threshold(),
                target_height=(1440 if attempt < 2 else 1800),
                frame_processor=mask_dim_stone_stock_backdrop,
                name="圣石洞穴库存",
            )
            stock = parse_stone_stock(boxes, view.width, view.height)
            if stock is not None and stock == previous:
                return stock, view
            previous = stock
            if attempt < 3:
                self.sleep(0.35)
                view = self._read()
        return None, view

    def _read_difficulty(self, row, ready, view=None):
        # 只重新取帧，不重放点击。
        if view is None:
            view = self._read()
        for retry in range(DIFFICULTY_RETRIES + 1):
            if view.paid or (view.modal_name and view.modal_name != row):
                return None
            if ready(view):
                return view
            if retry < DIFFICULTY_RETRIES:
                self.info_set("每日结算难度识别", f"{row} 重试 {retry + 1}/{DIFFICULTY_RETRIES}")
                self.sleep(0.35)
                view = self._read()
        return None

    def _open_settings(self, row, view=None):
        view = self._read_difficulty(row, lambda v: v.settlement_page and v.menu(row), view)
        if not view:
            return None
        if not self._click_located(
            view,
            lambda current: (current.menu(row)
                             if current.settlement_page and not current.paid else None),
            name=f"每日结算 {row}设置",
        ):
            return None
        modal = self._wait_page(lambda v: v.modal_name == row and v.modal_buttons(), 5)
        return modal

    def _close_settings(self, view, confirm, *, level=None, selected=None):
        buttons = view.modal_buttons()
        if view.paid or not buttons or (confirm and not view.confirm_enabled()):
            return None
        row = view.modal_name

        def locate(current):
            if current.paid:
                return None
            if not confirm and current.settlement_page and not current.modal_name:
                return ALREADY_DONE
            buttons = current.modal_buttons()
            if current.modal_name != row or not buttons:
                return None
            if confirm:
                if not current.confirm_enabled() or (level and current.selected_tab() != level):
                    return None
                if selected:
                    point = {clean_sublabel(name): point for name, point in current.choices()}.get(
                        clean_sublabel(selected)
                    )
                    if (not point or current.lock_at(point[1])
                            or not current.radio_selected(point[1])):
                        return None
            return buttons[int(confirm)]

        if not self._click_located(
            view, locate, name="每日结算 确认" if confirm else "每日结算 取消", fresh=confirm,
        ):
            return None
        return self._wait_page(lambda v: v.settlement_page, 5)

    def _configure_rice_row(self, row):
        level = self.config.get(f"每日结算{row}难度", HIGHEST)
        stage = self.config.get("每日结算狩猎场关卡", KEEP_STAGE) if row == ROW_HUNT else None
        if level == KEEP_DIFFICULTY and stage in (None, KEEP_STAGE):
            return True
        view = None
        if level in (HIGHEST, "极难") and stage in (None, KEEP_STAGE):
            def readable(v):
                return (
                    v.settlement_page
                    and v.row_state(row) == "active"
                    and len(re.findall(r"极难|困难|中游", v.row_sublabel(row))) == 1
                )

            view = self._read_difficulty(row, readable)
            if view is None:
                return self._stop(f"未能识别 {row} 当前难度，停止分配米饭")
            if "极难" in view.row_sublabel(row):
                self._rice_labels[row] = (None, "极难")
                self.info_set("每日结算难度", f"{row} 已是极难，跳过设置")
                return True
        modal = self._open_settings(row, view)
        if not modal:
            return self._stop(f"未确认 {row} 设置，无法核对所选关卡与难度")
        identity = self._configure_modal(row, modal, stage)
        if identity:
            self._rice_labels[row] = identity
        return bool(identity)

    def _choice(self, row, view, target, level):
        # Scan both ends. A selected stage may be off-screen; prefer it over
        # the highest numbered unlocked stage when keeping the current choice.
        best = None
        last_page = None
        def checked_scroll(amount):
            return self._scroll_checked(
                lambda current: current.modal_name == row and not current.paid
                and current.selected_tab() == level,
                (0.46, 0.56), amount, name=f"每日结算 {row}关卡列表", after_sleep=0.35,
            )

        if not checked_scroll(12):
            return None
        for _ in range(12):
            view = self._read()
            if view.modal_name != row or view.paid or view.selected_tab() != level:
                return None
            choices = view.choices()
            signature = tuple(name for name, _ in choices)
            if not signature or signature == last_page:
                break
            last_page = signature
            for name, point in choices:
                if view.lock_at(point[1]):
                    continue
                if target != KEEP_STAGE and clean_sublabel(target or "") == clean_sublabel(name):
                    return view, name, point
                if target == KEEP_STAGE:
                    if view.radio_selected(point[1]):
                        return view, name, point
                    number = int(re.match(r"\d+", name)[0])
                    if best is None or number > best[0]:
                        best = number, name
            if not checked_scroll(-3):
                return None
        if best:
            return self._choice(row, view, best[1], level)
        return None

    def _configure_modal(self, row, view, target):
        configured = self.config.get(f"每日结算{row}难度", HIGHEST)
        levels = (
            STONE_DIFFICULTIES
            if configured == HIGHEST
            else (view.selected_tab() if configured == KEEP_DIFFICULTY else configured,)
        )
        for level in levels:
            view = self._read_difficulty(
                row, lambda v: v.modal_name == row and v.modal_buttons() and v.selected_tab()
            )
            if level not in STONE_DIFFICULTIES or not view:
                break
            if view.selected_tab() != level:
                def locate_tab(current):
                    if current.modal_name != row or current.paid:
                        return None
                    if current.selected_tab() == level:
                        return ALREADY_DONE
                    return current.modal_tab(level)[1]

                if not self._click_located(view, locate_tab, name=f"每日结算 {row} {level}"):
                    continue
                view = self._read_difficulty(
                    row, lambda v: v.modal_name == row and v.selected_tab()
                )
                if not view:
                    break
                if view.selected_tab() != level:
                    continue
            selected = None
            if target:
                choice = self._choice(row, view, target, level)
                if not choice:
                    continue
                view, selected, point = choice
                if not view.radio_selected(point[1]):
                    def locate_choice(current):
                        if (current.modal_name != row or current.paid
                                or current.selected_tab() != level):
                            return None
                        point = next((point for name, point in current.choices()
                                      if clean_sublabel(name) == clean_sublabel(selected)), None)
                        if not point or current.lock_at(point[1]):
                            return None
                        return ALREADY_DONE if current.radio_selected(point[1]) else point

                    if not self._click_located(view, locate_choice, name=f"每日结算 {selected}"):
                        continue
                    view = self._read()
                    point = {clean_sublabel(name): point for name, point in view.choices()}.get(
                        clean_sublabel(selected)
                    )
                    if (
                        view.modal_name != row
                        or view.selected_tab() != level
                        or not point
                        or view.lock_at(point[1])
                        or not view.radio_selected(point[1])
                    ):
                        continue
            if not view.confirm_enabled():
                continue
            closed = self._close_settings(view, True, level=level, selected=selected)
            if closed:
                for attempt in range(DIFFICULTY_RETRIES + 1):
                    text = clean_sublabel(closed.row_sublabel(row))
                    if level in text and (not selected or clean_sublabel(selected) in text):
                        return selected, level
                    if attempt < DIFFICULTY_RETRIES:
                        self.sleep(.35)
                        closed = self._read()
                        if not closed.settlement_page or closed.paid:
                            break
            return self._plan_error(f"未能回读 {row} 的关卡与难度")
        self._close_settings(self._read(), False)
        return self._plan_error(f"未能确认 {row} 已解锁的目标与难度")

    # ------------------------------------------------------------- one click

    def _counts(self, view):
        return {
            row: (0 if view.row_state(row) in ("done", "locked") else view.row_count(row))
            for row in HUNT_ROWS
        }

    @staticmethod
    def _rows_equal_allowing_zero_missing(view, observed, expected):
        if observed == expected:
            return True
        if not any(view.row_state(row) != "missing" for row in expected):
            return False
        # 新版本重绘列表时可能将 0 次且无剩余免费资源的行移出首屏（missing）；
        # 仅在允许缺失行兜底时将计划为 0 的缺失行视为 0。
        return all(
            observed.get(row) == want
            or (want == 0 and observed.get(row) is None and view.row_state(row) == "missing")
            for row, want in expected.items()
        )

    def _counts_match(self, view, expected, costs):
        observed = self._counts(view)
        if observed == expected:
            return True
        if costs is None:
            return False
        return self._rows_equal_allowing_zero_missing(view, observed, expected)

    def _finished(self, view):
        states = {row: view.row_state(row) for row in HUNT_ROWS}
        return (
            view.settlement_page
            and view.button_enabled is False
            and any(state != "missing" for state in states.values())
            and all(
                state in ("done", "locked", "missing")
                or (state == "active" and view.row_count(row) == 0)
                for row, state in states.items()
            )
        )

    def _record(self, phase, evidence):
        data = dict(evidence, phase=phase)
        status = "done" if phase in ("verified", "verified_soft", "not_executed") else "pending"
        run_history.save_stage(
            self, SETTLEMENT_SUBMISSION, status, scope=self._scope, evidence=data
        )
        record = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
        if record.get("evidence") != data or record.get("scope") != self._scope:
            raise RuntimeError("每日结算记录写入未核实")
        self.info_set("每日结算消耗核对", phase)
        return record

    def _one_click(self, balances, rice, torch, baseline):
        cave, torch_count, torch_cost = torch
        counts = {**rice, ROW_STONE: torch_count}
        rice_cost = sum(rice.values()) * plans.RICE_PER_HUNT
        expected = dict(baseline)
        if rice_cost:
            expected["rice"] = rice_cost
        if torch_cost:
            expected["torch"] = torch_cost
        evidence = dict(
            before=list(balances),
            rows=counts,
            costs=[rice_cost, torch_cost],
            footer=expected,
            cave=list(cave) if cave else None,
        )
        armed = None

        def submit():
            nonlocal armed
            view = self._verify_one_click_ready(evidence, counts, rice_cost, torch_cost, cave)
            if view is None:
                return False
            if armed is None:
                current = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
                if current.get("state") == "pending":
                    return False
            elif run_history.read_stage(self, SETTLEMENT_SUBMISSION) != armed:
                return False
            armed = self._record("armed", evidence)
            return (
                self.operate_click(
                    *view.button, require_fresh_target=True, name="每日结算 一键进行"
                )
                is not False
            )

        try:
            sent = self.click_relocating_unsent(submit)
        except (TaskDisabledException, FinishedException) as error:
            if armed and getattr(error, "input_not_dispatched", False) is True:
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self), {SETTLEMENT_SUBMISSION: armed},
                    "任务停止，结算点击未发送",
                )
            raise
        except Exception as error:
            if getattr(error, "input_not_dispatched", False) is not True:
                raise
            sent = False
        if not sent:
            if armed:
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self), {SETTLEMENT_SUBMISSION: armed}, "结算点击未发送"
                )
            return self._stop("提交前成本、免费余额或行身份未通过复核")
        record = self._record("submitted", evidence)
        self.info_set("每日结算一键进行", "已点击")
        settled = self._wait_one_click_settlement(record, evidence)
        if settled is None:
            return False
        record, view = settled
        return self._reconcile_settlement(
            record, view if view is not None and view.settlement_page else self._read()
        )

    def _verify_one_click_ready(self, evidence, counts, rice_cost, torch_cost, cave):
        for attempt in range(3):
            read = self._stable_balances(self._read())
            if not read:
                return None
            view, _ = read
            view, costs = self._read_costs(view)
            if view.paid:
                self._cancel_paid_prompt(view)
                return None
            if self._one_click_precheck_ok(view, costs, counts, rice_cost, torch_cost, cave):
                evidence["before"] = list(view.balances())
                evidence["footer"] = costs
                return view
            if attempt < 2:
                self.sleep(.4)
        return None

    def _one_click_precheck_ok(self, view, costs, counts, rice_cost, torch_cost, cave) -> bool:
        before = view.balances()
        return bool(
            view.settlement_page
            and before is not None
            and rice_cost <= before[0] and torch_cost <= before[1]
            and self._counts_match(view, counts, costs)
            and view.button_enabled is True
            and all(
                not part or clean_sublabel(part) in clean_sublabel(view.row_sublabel(row))
                for row, parts in self._rice_labels.items() for part in parts
            )
            and (costs is None or all(
                costs.get(key, 0) == value
                for key, value in (("rice", rice_cost), ("torch", torch_cost))
            ))
            and (not cave or cave_identity(view.row_sublabel(ROW_STONE)) == cave)
            and str(run_history.day_start_ts()) == self._scope
        )

    def _wait_one_click_settlement(self, record, evidence):
        wait = float(self.config.get("每日结算执行等待秒数", 60))
        deadline = monotonic() + wait
        hard_deadline = deadline + wait
        self._settlement_popups = 0
        settled_since = None
        settled_frames = 0
        view = None
        while monotonic() < deadline:
            view = self._read()
            if view.paid:
                self._stop_on_paid_prompt(view, "出现付费提示，已停止结算")
                return None
            if view.reward_dismiss:
                settled_since, settled_frames = None, 0
                result = self._dismiss_reward_popup(view, evidence, self._settlement_popups)
                if result is None:
                    return None
                view, rewarded, self._settlement_popups = result
                record = rewarded or record
                deadline = min(hard_deadline, monotonic() + wait)
                continue
            if view.contains("正在进行每日结算") or view.contains("进行中"):
                settled_since, settled_frames = None, 0
                deadline = min(hard_deadline, monotonic() + wait)
            elif view.settlement_page and (self._settlement_popups or self._finished(view)):
                now = monotonic()
                settled_since = now if settled_since is None else settled_since
                settled_frames += 1
                confirm_wait = (
                    min(POST_REWARD_SETTLE_CONFIRM_SECONDS, wait * 0.25)
                    if self._settlement_popups
                    else min(NO_REWARD_SETTLE_CONFIRM_SECONDS, wait * 0.5)
                )
                if settled_frames >= 2 and now - settled_since >= confirm_wait:
                    break
            else:
                settled_since, settled_frames = None, 0
            self.sleep(0.5)
        return record, view

    def _dismiss_reward_popup(self, view, evidence, popups):
        if popups >= MAX_REWARD_POPUPS:
            self._stop("奖励页面持续出现，稍后复核")
            return None
        # The reward entrance flashes white before accepting dismissal clicks.
        self.sleep(REWARD_POPUP_SETTLE_SECONDS)
        view = self._read()
        if view.paid:
            self._stop_on_paid_prompt(view, "奖励期间出现付费提示")
            return None
        if not view.reward_dismiss:
            return view, None, popups

        # 避开底部任务栏预览浮窗，点击物品条下方空白。
        if not self._click_located(
            view, lambda v: (0.5, 0.67) if v.reward_dismiss and not v.paid else None,
            name="每日结算 关闭奖励", fresh=True,
        ):
            after = self._read()
            if after.paid:
                self._stop_on_paid_prompt(after, "奖励期间出现付费提示")
                return None
            if after.reward_dismiss:
                self._stop("奖励关闭点击未发送")
                return None
            return after, None, popups
        return view, self._record("rewarded", evidence), popups + 1

    def _reconcile_settlement(self, record, view, recovering=False, *, in_place=False):
        data = record.get("evidence", {})
        phase = data.get("phase", record.get("state"))
        if record.get("scope") != self._scope:
            if record.get("state") == "pending":
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self),
                    {SETTLEMENT_SUBMISSION: record},
                    "跨日退役",
                )
            self.log_warning("每日结算：旧记录已归档")
            return "retry"
        for _ in range(MAX_REWARD_POPUPS + 1):
            if view.paid:
                return self._stop_on_paid_prompt(view, "出现付费提示，已停止结算")
            if not view.reward_dismiss:
                break
            result = self._dismiss_reward_popup(view, data, getattr(self, "_settlement_popups", 0))
            if result is None:
                return False
            _, rewarded, self._settlement_popups = result
            if rewarded:
                data = rewarded["evidence"]
                phase = data["phase"]
            view = self._read()
        ready = self._stable_balances(view)
        view = self._top(ready[0] if ready else view)
        if not view.settlement_page or view.paid:
            return self._stop("等待回到每日结算页面核对，稍后可重试")
        after = view.balances()
        if phase in ("rewarded", "verified_soft", "over_consumed"):
            self._record("verified" if after is not None else "verified_soft",
                         dict(data, after=list(after) if after is not None else None))
            return True
        before = data.get("before", [])
        costs = data.get("costs", [])
        if not costs and len(data.get("counts", [])) == 2:
            # Older pending records did not store a torch unit price.
            rice, torches = data["counts"]
            costs = [rice * plans.RICE_PER_HUNT, None if torches else 0]
        targets = [row for row, count in data.get("rows", {}).items() if count]
        base_only = (costs == [0, 0] and set(data.get("rows", {})) == set(HUNT_ROWS)
                     and all(count == 0 for count in data["rows"].values())
                     and phase in ("armed", "submitted"))
        completed = bool(targets) and all(view.row_state(row) == "done" for row in targets)
        spent = (after is not None and len(before) == len(costs) == 2
                 and any(isinstance(cost, int) and cost > 0 and a < b
                         for a, b, cost in zip(after, before, costs)))
        if completed or spent or ((not recovering or base_only) and self._finished(view)):
            self._record("verified" if after is not None else "verified_soft",
                         dict(data, after=list(after) if after is not None else None))
            return True
        if (recovering and phase in ("armed", "submitted")
                and after is not None and len(before) == 2):
            unchanged = all(a >= b for a, b in zip(after, before))
            rows = data.get("rows", {})
            counts = self._counts(view)
            same_rows = bool(rows) and self._rows_equal_allowing_zero_missing(view, counts, rows)
            active = ((bool(targets) and all(view.row_state(row) == "active" for row in targets))
                      or (base_only and view.button_enabled is True and same_rows))
            if unchanged and active and (same_rows or all(
                counts.get(row) == 0 for row in targets
            )):
                # 原页面可能还停在提交前的最后一帧。只有重新入页后才能认定未执行。
                if in_place:
                    return "reenter"
                self._record("not_executed", data)
                return "retry"
        return self._stop("尚未确认提交结果，稍后会自动复核")

    # ----------------------------------------------------------------- exit

    def _return_home(self) -> bool:
        def leave():
            view = self._read()
            if not view.settlement_page or view.paid:
                return False
            return (
                self.operate_click(
                    *BACK_POINT,
                    require_fresh_target=True,
                    after_sleep=1.0,
                    name="每日结算 返回主页",
                )
                is not False
            )

        if not self.click_relocating_unsent(leave):
            return self._stop("返回前未确认每日结算页面")
        ok = self.prepare_home("每日结算返回主页")
        self.info_set("每日结算返回主页", "是" if ok else "否")
        if not ok:
            return self._stop("执行后未确认回到游戏主页")
        return True

    def _stop(self, reason: str) -> bool:
        self.info_set("状态", f"每日结算停止：{reason}")
        self.info_set("每日结算错误", reason)
        self.log_error(f"每日结算停止：{reason}", notify=True)
        return False
