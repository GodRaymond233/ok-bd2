"""每日结算：米饭按双倍优先用完，火把补最缺的圣石，再一键结算。

这个任务是 2026-12-03 版本「经营管理」被「每日结算」替换后的收菜入口。
和旧的一键收菜不同，它会真的消耗白米饭和火把，所以每一步都先读、再点、
点完再读：次数、资源余量、圣石属性任何一项读不到或对不上，就停在原地
报告，不会重复点击。
"""

from __future__ import annotations

import re
from time import monotonic

from ok.task.exceptions import FinishedException, TaskDisabledException

from src.icons import TaskIcon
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
    SettlementScreen,
    double_badge_present,
    mask_dim_stone_stock_backdrop,
    parse_amount,
    parse_stone_stock,
    pick_rice_row,
    stone_target,
)
from src.tasks.settlement_costs import footer_costs
from src.tasks.settlement_rewards import capture_reward_pages
from src.tasks.task_vision_mixin import TaskVisionMixin

SETTLEMENT_NAME = "每日结算"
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
ACKNOWLEDGED_SETTLEMENT = "已人工核对的结算记录号"
NO_REWARD_SETTLE_CONFIRM_SECONDS = 5.0
POST_REWARD_SETTLE_CONFIRM_SECONDS = 1.0
REWARD_CAPTURE_SETTLE_SECONDS = 0.4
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

    status_keys = [
        "启用",
        "状态",
        "每日结算页面",
        "每日结算米饭",
        "每日结算火把",
        "每日结算双倍角标",
        "每日结算米饭策略",
        "每日结算米饭次数",
        "每日结算圣石库存",
        "每日结算目标圣石",
        "每日结算圣石难度",
        "每日结算火把次数",
        "每日结算一键进行",
        "每日结算消耗核对",
        "每日结算返回主页",
        "每日结算 OCR 阈值",
        "每日结算错误",
        "Log",
        "Warning",
        "Error",
    ]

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
                **{
                    f"每日结算{row}难度": KEEP_DIFFICULTY if row == ROW_HUNT else HIGHEST
                    for row in HUNT_ROWS
                },
                "每日结算界面等待秒数": 12.0,
                "每日结算执行等待秒数": 60.0,
                "每日结算 OCR 阈值": 0.5,
                ACKNOWLEDGED_SETTLEMENT: "",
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
                ACKNOWLEDGED_SETTLEMENT: (
                    "在游戏内核对消耗后，填写错误提示中的记录号以归档该笔结算。"
                ),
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
            ACKNOWLEDGED_SETTLEMENT,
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
        view = self._enter_settlement()
        if view is None:
            return self._stop("点击每日结算入口后未确认页面")
        record = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
        self._reserves = {}
        self._rice_labels = {}
        self._scope = str(run_history.day_start_ts())
        phase = record.get("evidence", {}).get("phase", record.get("state"))
        if record and phase not in ("verified", "done", "not_executed"):
            outcome = self._reconcile_settlement(record, view, recovering=True)
            if outcome != "retry":
                return bool(outcome) and self._return_home()
            view = self._read()
        if record.get("scope") == self._scope and phase in ("verified", "done"):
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
        if view.button_enabled is False:
            initial = {}
        else:
            view, initial = self._read_costs(view)
        if initial is None or initial.get("base", 30) != 30:
            return self._stop("未确认入页成本栏")
        baseline = {k: v for k, v in initial.items() if k == "base"}
        for row in HUNT_ROWS:
            if not self._set_count(row, 0):
                return self._stop(f"{row} 未确认归零")
        cleared = self._read()
        if cleared.button_enabled is False and not baseline:
            clear_cost = {}
        else:
            cleared, clear_cost = self._read_costs(cleared)
        if clear_cost != baseline:
            return self._stop("归零后仍有未确认的结算成本")
        self.info_set("每日结算米饭", str(balances[0]))
        self.info_set("每日结算火把", str(balances[1]))
        rice = self._spend_rice(balances[0])
        if rice is None:
            return False
        if any(rice.values()) and "rice" not in self._reserves:
            view, resource = self._probe_resource(self._read(), RICE_ROWS)
            if not view.settlement_page:
                return self._stop("读取储备米饭后未回到结算页")
            if resource:
                self._reserves["rice"] = resource[1]
        torch = self._spend_torches(balances[1])
        if torch is None:
            return False
        if not any(rice.values()) and not torch[1] and not baseline:
            view = self._read()
            if view.settlement_page and view.button_enabled is False:
                return self._return_home()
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
            target_height=1080,
            log=False,
            name="每日结算",
        )
        view = SettlementScreen(frame, boxes)
        if (
            view.contains(SETTLEMENT_NAME, (0.07, 0.005, 0.26, 0.065))
            and not view.button
            and not any(
                text in ("一键进行", "键进行")
                for text, _, _ in view.labels_in((0.70, 0.90, 0.96, 0.99))
            )
            and not view.modal_page
        ):
            footer = self.ocr(
                frame=frame,
                x=0.72,
                y=0.90,
                to_x=0.96,
                to_y=0.99,
                threshold=self._ocr_threshold(),
                name="结算页脚",
            )
            view = SettlementScreen(frame, [*boxes, *footer])
        if view.settlement_page:
            top = self.ocr(
                frame=frame, x=.45, y=.018, to_x=.90, to_y=.072,
                target_height=1080, threshold=self._ocr_threshold(),
                name="结算持有物资", log=False,
            )
            boxes = [box for box in view.boxes if not (
                .45 < (box.x + box.width / 2) / view.width < .90
                and .018 < (box.y + box.height / 2) / view.height < .072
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
            self.sleep(0.4)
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
            return self._click(point, after_sleep, name, fresh=fresh)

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

    def _stable_balances(self, view, timeout=45):
        deadline = monotonic() + timeout
        previous = None
        reward_frames = 0
        while True:
            reward_frames = reward_frames + 1 if view.reward_dismiss else 0
            if reward_frames >= 2:
                return None
            current = view.balances() if view.settlement_page and not view.paid else None
            if current is not None and current == previous:
                return view, current
            if monotonic() >= deadline or view.paid:
                return None
            previous = current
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
        view = self._read()
        if not view.settlement_page or view.paid:
            return False
        if view.row_state(row) != "active":
            return wanted == 0
        count = view.row_count(row)
        if count is None:
            return False
        sublabel = view.row_sublabel(row) if use_max and row == ROW_STONE else None
        max_retries = 0
        while count != wanted:
            if use_max:
                x, expected = MAX_X, wanted
            elif count > wanted:
                x, expected = MIN_X, 0
            elif wanted - count >= 10:
                x, expected = PLUS_TEN_X, count + 10
            else:
                x, expected = PLUS_X, count + 1
            first_try = True

            def click_step():
                nonlocal view, first_try
                if not first_try:
                    view = self._read()
                    if (
                        not view.settlement_page
                        or view.paid
                        or view.row_state(row) != "active"
                        or (sublabel is not None and view.row_sublabel(row) != sublabel)
                        or view.row_count(row) != count
                    ):
                        return False
                first_try = False
                point = view.row_action_point(row, x)
                if not point:
                    return False
                self._click(point, name=f"每日结算 {row} 次数")
                return True

            if not self.click_relocating_unsent(click_step):
                return False
            view = self._read()
            if (
                not view.settlement_page
                or view.paid
                or view.row_state(row) != "active"
                or (sublabel is not None and view.row_sublabel(row) != sublabel)
            ):
                return False
            updated = view.row_count(row)
            if updated == expected:
                count = expected
                continue
            if use_max and updated == count and max_retries < 2:
                max_retries += 1
                continue
            return False
        return True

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
        first = modal.modal_resource()
        modal = self._read()
        if first and modal.modal_name == ROW_STONE and modal.modal_resource() == first:
            self._reserves["torch"] = first[1]
        identity = self._configure_modal(ROW_STONE, modal, cave)
        if not identity:
            return None
        _, level = identity
        self.info_set("每日结算目标圣石", cave)
        self.info_set("每日结算圣石难度", level)
        # Read the price for one first; the MAX frame must retain that unit price.
        if not self._set_count(ROW_STONE, 1):
            return self._plan_error("未确认一次圣石狩猎")
        view, costs = self._read_costs(self._read())
        unit = costs.get("torch") if costs else None
        if (costs is None and view.settlement_page and view.button_enabled is True and not view.paid
                and view.row_state(ROW_STONE) == "active" and view.row_count(ROW_STONE) == 1
                and all(view.row_count(row) == 0 for row in RICE_ROWS)):
            y = view.row(ROW_STONE)[1]
            prices = {amount for text, _, _ in view.labels_in((.905, y - .015, .94, y + .03))
                      if (amount := parse_amount(text)) is not None and 0 < amount <= torch_before}
            if len(prices) == 1:
                unit = prices.pop()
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
                return None, view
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

    def _open_settings(self, row):
        view = self._read()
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
                    point = dict(current.choices()).get(selected)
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
        level = self.config.get(
            f"每日结算{row}难度", KEEP_DIFFICULTY if row == ROW_HUNT else HIGHEST
        )
        stage = self.config.get("每日结算狩猎场关卡", KEEP_STAGE) if row == ROW_HUNT else None
        if level == KEEP_DIFFICULTY and stage in (None, KEEP_STAGE):
            return True
        modal = self._open_settings(row)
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
                if target == name or (
                    row == ROW_HUNT and target == re.sub(r"^\d+[.、．]", "", name)
                ):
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
        configured = self.config.get(
            f"每日结算{row}难度", KEEP_DIFFICULTY if row == ROW_HUNT else HIGHEST
        )
        levels = (
            STONE_DIFFICULTIES
            if configured == HIGHEST
            else (view.selected_tab() if configured == KEEP_DIFFICULTY else configured,)
        )
        for level in levels:
            view = self._read()
            if level not in STONE_DIFFICULTIES or view.modal_name != row or view.paid:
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
                view = self._read()
                if view.modal_name != row or view.selected_tab() != level:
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
                        point = dict(current.choices()).get(selected)
                        if not point or current.lock_at(point[1]):
                            return None
                        return ALREADY_DONE if current.radio_selected(point[1]) else point

                    if not self._click_located(view, locate_choice, name=f"每日结算 {selected}"):
                        continue
                    view = self._read()
                    point = dict(view.choices()).get(selected)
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
                text = closed.row_sublabel(row)
                if level in text and (not selected or selected in text):
                    return selected, level
            return self._plan_error(f"未能回读 {row} 的关卡与难度")
        self._close_settings(self._read(), False)
        return self._plan_error(f"未能确认 {row} 已解锁的目标与难度")

    # ------------------------------------------------------------- one click

    def _counts(self, view):
        return {
            row: view.row_count(row) if view.row_state(row) == "active" else 0 for row in HUNT_ROWS
        }

    def _finished(self, view):
        return (
            view.settlement_page
            and view.button_enabled is False
            and all(
                view.row_state(row) in ("done", "locked")
                or (view.row_state(row) == "active" and view.row_count(row) == 0)
                for row in HUNT_ROWS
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
            reserves=dict(self._reserves),
        )
        armed = None

        def submit():
            nonlocal armed
            read = self._stable_balances(self._read())
            if not read:
                return False
            view, before = read
            balance_view = view
            view, costs = self._read_costs(view)
            if (
                before != balances
                or rice_cost > before[0]
                or torch_cost > before[1]
                or self._counts(view) != counts
                or any(
                    part and part not in view.row_sublabel(row)
                    for row, parts in self._rice_labels.items()
                    for part in parts
                )
                or costs != expected
                or (view is not balance_view and view.balances() != before)
                or (cave and cave_identity(view.row_sublabel(ROW_STONE)) != cave)
                or view.paid
                or str(run_history.day_start_ts()) != self._scope
            ):
                return False
            if armed is None:
                current = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
                if current.get("state") == "pending":
                    return False
                armed = self._record("armed", evidence)
            elif run_history.read_stage(self, SETTLEMENT_SUBMISSION) != armed:
                return False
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
                cancelled = self._cancel_paid_prompt(view)
                return self._stop(
                    "出现付费提示，已停止结算" + ("" if cancelled else PAID_MANUAL_HINT),
                )
            if view.reward_dismiss:
                settled_since, settled_frames = None, 0
                result = self._dismiss_reward_popup(view, evidence, self._settlement_popups)
                if result is None:
                    return False
                view, rewarded, self._settlement_popups = result
                record = rewarded or record
                deadline = min(hard_deadline, monotonic() + wait)
                continue
            if view.contains("正在进行每日结算") or view.contains("进行中"):
                settled_since, settled_frames = None, 0
                deadline = min(hard_deadline, monotonic() + wait)
            elif view.settlement_page and (self._settlement_popups or self._finished(view)):
                now = monotonic()
                if settled_since is None:
                    settled_since = now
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
        return self._reconcile_settlement(
            record, view if view is not None and view.settlement_page else self._read()
        )

    def _dismiss_reward_popup(self, view, evidence, popups):
        if popups >= MAX_REWARD_POPUPS:
            self._stop("奖励页面持续出现，稍后复核")
            return None
        # The reward entrance flashes white before its item strip settles.
        self.sleep(REWARD_CAPTURE_SETTLE_SECONDS)
        view = self._read()
        if not view.paid and view.reward_dismiss:
            view = capture_reward_pages(self, view, self._read)
        if view.paid:
            cancelled = self._cancel_paid_prompt(view)
            self._stop("奖励期间出现付费提示" + ("" if cancelled else PAID_MANUAL_HINT))
            return None
        if not view.reward_dismiss:
            return view, None, popups
        if not self._click_located(
            view, lambda current: current.reward_dismiss if not current.paid else None,
            name="每日结算 关闭奖励",
        ):
            after = self._read()
            if after.paid:
                cancelled = self._cancel_paid_prompt(after)
                self._stop("奖励期间出现付费提示" + ("" if cancelled else PAID_MANUAL_HINT))
                return None
            if after.reward_dismiss:
                self._stop("奖励关闭点击未发送")
                return None
            return after, None, popups
        return view, self._record("rewarded", evidence), popups + 1

    def _probe_resource(self, view, rows):
        # Completed rows have no active menu. Only open an observed icon and
        # leave the modal via Cancel; never change its selection during audit.
        row = next((row for row in rows if view.menu(row)), None)
        if not row:
            return view, None
        modal = self._open_settings(row)
        if not modal:
            return self._read(), None
        first = modal.modal_resource()
        self.sleep(0.35)
        modal = self._read()
        value = first if modal.modal_name == row and first == modal.modal_resource() else None
        if modal.modal_name != row:
            return modal, None
        closed = self._close_settings(modal, False)
        return (closed, value) if closed else (self._read(), None)

    def _reconcile_settlement(self, record, view, recovering=False):
        data = record.get("evidence", {})
        phase = data.get("phase", record.get("state"))
        if phase == "over_consumed":
            if str(self.config.get(ACKNOWLEDGED_SETTLEMENT, "")).strip() != str(record["time"]):
                return self._stop(f"资源超额消耗，核对后填写记录号 {record['time']}")
        if phase == "over_consumed" or record.get("scope") != self._scope:
            if record.get("state") == "pending":
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self),
                    {SETTLEMENT_SUBMISSION: record},
                    "人工核对超额消耗" if phase == "over_consumed" else "跨日退役",
                )
            self.log_warning("每日结算：旧记录已归档")
            return "retry"

        ready = self._stable_balances(view)
        if not recovering and ready is None and phase in ("submitted", "rewarded"):
            view = self._read()
            if not view.paid and view.reward_dismiss:
                result = self._dismiss_reward_popup(
                    view, data, getattr(self, "_settlement_popups", 0)
                )
                if result is None:
                    return False
                view, rewarded, self._settlement_popups = result
                if rewarded:
                    record = rewarded
                    data = record["evidence"]
                    phase = data["phase"]
                ready = self._stable_balances(self._read())
        view = self._top(ready[0] if ready else self._read())
        after = ready[1] if ready else None
        reserves = data.get("reserves", {})
        observed = {}
        for key, rows in (("rice", RICE_ROWS), ("torch", (ROW_STONE,))):
            if key in reserves or (key == "rice" and after is None):
                torch_free = view.torch_balance() if view.settlement_page else None
                view, value = self._probe_resource(view, rows)
                if value:
                    observed[key] = value[1]
                    if (
                        key == "rice"
                        and after is None
                        and torch_free is not None
                        and view.settlement_page
                        and view.torch_balance() == torch_free
                    ):
                        after = value[0], torch_free
        if not view.settlement_page:
            return self._stop("等待回到每日结算页面核对，稍后可重试")
        before = data.get("before", [])
        costs = data.get("costs", [])
        if not costs and len(data.get("counts", [])) == 2:
            # Older pending records did not store a torch unit price.
            rice, torches = data["counts"]
            costs = [rice * plans.RICE_PER_HUNT, None if torches else 0]
        if len(before) != 2 or len(costs) != 2:
            return self._stop("待核对记录缺少资源明细，跨日自动归档")
        expected = [b - c if isinstance(c, int) else None for b, c in zip(before, costs)]
        if any(observed[key] < reserves[key] for key in observed if key in reserves) or (
            after and any(e is not None and a < e for a, e in zip(after, expected))
        ):
            hard = self._record("over_consumed", dict(data, after=after, reserves_after=observed))
            return self._stop(f"资源超额消耗，请核对后填写记录号 {hard['time']}")
        if (
            recovering
            and phase in ("armed", "submitted")
            and after == tuple(before)
            and any(costs)
        ):
            unchanged = (
                view.button_enabled is True
                and self._counts(view) == data.get("rows")
                and self._costs(view) == data.get("footer")
            )
            targets = [row for row, count in data.get("rows", {}).items() if count]
            # Re-entering the game clears row counts. Free balances alone cannot
            # exclude a submission paid from reserves, so require both inventories.
            reset = (
                ready is not None
                and not view.paid
                and bool(targets)
                and all(isinstance(cost, int) for cost in costs)
                and all(view.row_state(row) == "active" and view.row_count(row) == 0
                        for row in targets)
                and all(key in reserves for key, cost in zip(("rice", "torch"), costs) if cost)
                and all(observed.get(key) == value for key, value in reserves.items())
            )
            if unchanged or reset:
                self._record("not_executed", data)
                return "retry"
        if after and all(e is not None and e <= a <= e + 1 for a, e in zip(after, expected)):
            if (
                any(costs)
                and after != tuple(before)
                or phase in ("rewarded", "verified_soft")
                or self._finished(view)
            ):
                self._record("verified", dict(data, after=list(after)))
                return True
        if after is None and phase in ("rewarded", "verified_soft") and self._finished(view):
            self._record("verified_soft", data)
            self.log_warning("奖励已关闭、行已完成，待下次读取余额")
            return True
        if phase == "verified_soft":
            self.log_warning("每日结算：本日已完成，余额仍待读取")
            return True
        return self._stop("资源消耗尚未确认，稍后复核，跨日自动归档")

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
