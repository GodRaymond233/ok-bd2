"""每日结算：米饭按双倍优先用完，火把补最缺的圣石，再一键结算。

这个任务是 2026-12-03 版本「经营管理」被「每日结算」替换后的收菜入口。
和旧的一键收菜不同，它会真的消耗白米饭和火把，所以每一步都先读、再点、
点完再读：次数、资源余量、圣石属性任何一项读不到或对不上，就停在原地
报告，不会重复点击。
"""

from __future__ import annotations

from time import monotonic

import numpy as np

from src.icons import TaskIcon
from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks import run_history
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.daily_settlement_vision import (
    BACK_POINT,
    DOUBLE_ROWS,
    MAX_X,
    MIN_X,
    MODAL_CANCEL_POINT,
    MODAL_CONFIRM_FILL_ROI,
    MODAL_CONFIRM_POINT,
    ONE_CLICK_POINT,
    REWARD_DISMISS_POINT,
    RICE_ROWS,
    ROW_STONE,
    SETTINGS_X,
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
    parse_stone_stock,
    pick_rice_row,
    stone_cave_identity,
    stone_target,
)
from src.tasks.task_vision_mixin import TaskVisionMixin

SETTLEMENT_NAME = "每日结算"
RICE_STRATEGY_DOUBLE = "双倍图优先"
RICE_STRATEGIES = (
    RICE_STRATEGY_DOUBLE,
    "狩猎场 MAX",
    "哥布林遗迹 MAX",
    "史莱姆王国 MAX",
    "不动米饭",
)
STONE_STRATEGIES = (STONE_LEAST, *STONE_ORDER, STONE_OFF)
SETTLEMENT_SUBMISSION = "每日结算资源提交"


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
            "从主页进入每日结算，米饭优先刷带双倍角标的副本，火把补数量最少的圣石，"
            "再点一键进行并核对消耗。"
        )
        self.icon = TaskIcon.COMPLETED
        self.group_name = "日常/周常"
        self.group_icon = TaskIcon.CALENDAR
        self.visible = True

        self.default_config.update(
            {
                "启用": True,
                "每日结算米饭策略": RICE_STRATEGY_DOUBLE,
                "每日结算双倍优先": "哥布林遗迹",
                "每日结算圣石目标": STONE_LEAST,
                "每日结算界面等待秒数": 12.0,
                "每日结算执行等待秒数": 25.0,
                "每日结算 OCR 阈值": 0.5,
            }
        )
        self.config_description.update(
            {
                "启用": "是否执行每日结算。",
                "每日结算米饭策略": "双倍图优先会先看哥布林遗迹/史莱姆王国的 UP 角标，"
                "没有角标时刷狩猎场；也可以固定某一行或不动米饭。",
                "每日结算双倍优先": "两张图同时有 UP 角标时优先刷哪一张。",
                "每日结算圣石目标": "火把给数量最少的属性，或指定属性；"
                "不打圣石洞穴会保留火把。",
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
                "每日结算界面等待秒数": {"min": 4.0, "max": 40.0, "step": 1.0},
                "每日结算执行等待秒数": {"min": 8.0, "max": 90.0, "step": 1.0},
                "每日结算 OCR 阈值": {"min": 0.1, "max": 0.95, "step": 0.01},
            }
        )
        visible_keys = [
            "每日结算米饭策略",
            "每日结算双倍优先",
            "每日结算圣石目标",
            "每日结算界面等待秒数",
            "每日结算执行等待秒数",
            "每日结算 OCR 阈值",
        ]
        self.config_type["启用"] = {"sub_configs": {True: visible_keys}}
        ordered_keys = ("启用", *visible_keys)
        self.default_config = {
            **{
                key: self.default_config[key]
                for key in ordered_keys
                if key in self.default_config
            },
            **{
                key: value
                for key, value in self.default_config.items()
                if key not in ordered_keys
            },
        }

    # ------------------------------------------------------------------ run

    def run(self):
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "每日结算已禁用。")
            return False
        self.info_set("状态", "每日结算启动。")
        success = self._run_settlement()
        if success:
            self.info_set("状态", "每日结算完成。")
            self.log_completion("每日结算：已完成并返回主页。")
        return success

    def _run_settlement(self) -> bool:
        view = self._enter_settlement()
        if view is None:
            return self._stop("点击每日结算入口后未确认页面")
        balances = view.balances()
        if balances is None:
            return self._stop("顶部米饭/火把余量读不到，未执行任何消耗")

        pending = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
        if pending.get("state") == "pending":
            if pending.get("scope") == str(run_history.day_start_ts()):
                current = self._wait_page(
                    lambda page: page.settlement_page and not page.modal_page
                    and not page.contains("REWARD") and not page.contains("点击画面即可返回")
                    and page.balances() == balances,
                    4.0,
                )
                if current is None:
                    return self._stop("游戏结算页面或资源余量尚未稳定，稍后可重新执行")
            run_history.default_store().retire_stages(
                run_history.stage_owner(self), {SETTLEMENT_SUBMISSION: pending},
                "依据本轮游戏页面与当前余额重新生成结算计划",
            )
        rice_before, torch_before = balances
        self.info_set("每日结算米饭", f"{rice_before}/180")
        self.info_set("每日结算火把", f"{torch_before}/60")

        torch_plan = self._spend_torches(torch_before)
        if torch_plan is None:
            return False
        rice_plan = self._spend_rice(rice_before)
        if rice_plan is None:
            return False

        if not self._one_click((rice_before, torch_before), rice_plan, torch_plan):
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
        return SettlementScreen(frame, boxes)

    def _wait_page(self, predicate, timeout: float):
        deadline = monotonic() + max(0.0, timeout)
        view = None
        while monotonic() < deadline:
            view = self._read()
            if predicate(view):
                return view
            self.sleep(0.4)
        return None

    def _click(self, point, after_sleep: float = 0.6, name=None) -> None:
        self.operate_click(point[0], point[1], after_sleep=after_sleep, name=name)

    def _enter_settlement(self):
        if not self.prepare_home("每日结算入口前主页确认"):
            self.info_set("每日结算页面", "未确认主页")
            return None
        self.click_relocating_unsent(
            lambda: self._click_reference(
                *SETTLEMENT_ENTRY_REFERENCE_POINT,
                after_sleep=0.0,
            )
        )
        view = self._wait_page(
            lambda page: page.settlement_page,
            float(self.config.get("每日结算界面等待秒数", 12.0)),
        )
        self.info_set("每日结算页面", "是" if view else "否")
        return view

    # ----------------------------------------------------------------- rice

    def _spend_rice(self, rice_before: int):
        strategy = str(self.config.get("每日结算米饭策略", RICE_STRATEGY_DOUBLE))
        if strategy == "不动米饭" or rice_before <= 0:
            self.info_set("每日结算米饭策略", strategy)
            self.info_set("每日结算米饭次数", "未调整")
            return None, 0

        view = self._read()
        counts = self._rice_counts(view)
        if counts is None:
            self._stop("米饭次数读不到，未执行一键进行")
            return None

        double_rows = {
            row
            for row in DOUBLE_ROWS
            if (point := view.row(row)) is not None
            and double_badge_present(view.frame, point[1])
        }
        self.info_set("每日结算双倍角标", "、".join(sorted(double_rows)) or "无")
        target = pick_rice_row(
            strategy,
            double_rows,
            str(self.config.get("每日结算双倍优先", "哥布林遗迹")),
        )
        self.info_set("每日结算米饭策略", f"{strategy} → {target}")
        if target is None:
            return None, 0

        final = self._normalize_rice_counts(target)
        if final is None:
            return None
        view, counts = final
        self.info_set("每日结算米饭次数", str(counts))
        if counts.get(target, 0) <= 0:
            self._stop(f"{target} 点 MAX 后次数仍为 0")
            return None
        if any(count > 0 for row, count in counts.items() if row != target):
            self._stop(f"米饭次数未能归零：{counts}")
            return None
        return target, counts[target]

    def _rice_counts(self, view):
        counts = {row: view.row_count(row) for row in RICE_ROWS}
        if any(count is None for count in counts.values()):
            return None
        return counts

    def _normalize_rice_counts(self, target: str):
        """MAX the target row and MIN every other rice row, re-reading each time."""
        first_pass = True
        for _ in range(3):
            view = self._read()
            counts = self._rice_counts(view)
            if counts is None:
                self._stop("米饭次数读不到，停止调整")
                return None
            changed = False
            for row in RICE_ROWS:
                if row == target:
                    # 首次总是点 MAX：把上次留下的次数也顶到上限，而不是沿用旧值。
                    if first_pass or counts[row] <= 0:
                        point = view.row_action_point(row, MAX_X)
                        if point is not None:
                            self._click(point, name=f"每日结算 {row} MAX")
                            changed = True
                elif counts[row] > 0:
                    point = view.row_action_point(row, MIN_X)
                    if point is not None:
                        self._click(point, name=f"每日结算 {row} MIN")
                        changed = True
            first_pass = False
            if not changed:
                return view, counts
            self.sleep(0.6)
        view = self._read()
        counts = self._rice_counts(view)
        return None if counts is None else (view, counts)

    # -------------------------------------------------------------- torches

    def _spend_torches(self, torch_before: int):
        strategy = str(self.config.get("每日结算圣石目标", STONE_LEAST))
        if strategy == STONE_OFF or torch_before <= 0:
            self.info_set("每日结算目标圣石", strategy)
            return None, 0

        modal = self._open_stone_settings()
        if modal is None:
            return None
        stock = None
        if strategy == STONE_LEAST:
            stock, modal = self._read_stone_stock(modal)
            if stock is None:
                self.info_set("每日结算圣石库存", "读不到")
                self._stop("未能确认五种圣石库存，未提交每日结算")
                return None
            self.info_set(
                "每日结算圣石库存",
                " ".join(f"{element}{stock[element]}" for element in STONE_ORDER),
            )
        element = stone_target(strategy, stock)
        if element is None:
            self._stop("无法确定目标圣石，未提交每日结算")
            return None
        cave = STONE_CAVES[element]
        self.info_set("每日结算目标圣石", f"{element} · {cave}")

        difficulty = self._select_cave(cave, modal)
        if difficulty is None:
            return None
        target = (element, difficulty)

        view = None
        count = None
        for _ in range(3):
            def select_max():
                fresh = self._read()
                point = fresh.row_action_point(ROW_STONE, MAX_X)
                if not fresh.settlement_page or fresh.modal_page or point is None:
                    return False
                if stone_cave_identity(fresh.row_sublabel(ROW_STONE)) != target:
                    return False
                self._click(point, name="每日结算 圣石洞穴 MAX")
                return True

            if not self.click_relocating_unsent(select_max):
                self._stop("未确认圣石洞穴行与目标一致")
                return None
            self.sleep(0.8)
            view = self._read()
            count = view.row_count(ROW_STONE)
            if count is not None and count > 0:
                break
        self.info_set("每日结算火把次数", str(count))
        if count is None or count <= 0:
            self._stop("圣石洞穴点 MAX 后次数仍为 0")
            return None
        sublabel = view.row_sublabel(ROW_STONE)
        if stone_cave_identity(sublabel) != target:
            self._stop(f"圣石洞穴行显示「{sublabel}」，与所选 {element} · {difficulty} 不一致")
            return None
        return target, count

    def _read_stone_stock(self, view):
        left, top, right, bottom = STONE_STOCK_ROI
        previous = None
        expanded = False
        for attempt in range(5):
            if not view.modal_page:
                return None, view
            boxes = self.ocr(
                frame=view.frame, x=left, y=top, to_x=right, to_y=bottom,
                threshold=self._ocr_threshold(), target_height=(1440 if attempt < 2 else 1800),
                frame_processor=mask_dim_stone_stock_backdrop,
                name="圣石洞穴库存",
            )
            stock = parse_stone_stock(boxes, view.width, view.height)
            if stock is not None and stock == previous:
                return stock, view
            previous = stock
            if stock is None and not expanded and view.stone_stock_expand_point():
                def expand():
                    fresh = self._read()
                    point = fresh.stone_stock_expand_point() if fresh.modal_page else None
                    if point is None:
                        return False
                    self._click(point, after_sleep=0.5, name="每日结算 展开圣石库存")
                    return True

                expanded = self.click_relocating_unsent(expand)
            if attempt < 4:
                self.sleep(0.35)
                view = self._read()
        return None, view

    def _open_stone_settings(self):
        def locate_and_click():
            view = self._read()
            if view.modal_page:
                return True
            point = view.row_action_point(ROW_STONE, SETTINGS_X)
            if not view.settlement_page or point is None:
                return False
            self._click(point, after_sleep=0.8, name="每日结算 圣石洞穴设置")
            return True

        if self.click_relocating_unsent(locate_and_click):
            view = self._wait_page(lambda page: page.modal_page, 6.0)
            if view is not None:
                return view
        self._stop("未确认圣石洞穴设置弹窗，未提交每日结算")
        return None

    def _select_cave(self, cave: str, view) -> str | None:
        """Return the confirmed difficulty, or None if selection cannot be verified."""
        for difficulty in STONE_DIFFICULTIES:
            _, tab = view.modal_tab(difficulty)
            if tab is None:
                self.log_info(f"每日结算：找不到「{difficulty}」难度页签。")
                continue
            self._click(tab, after_sleep=0.7, name=f"每日结算 难度 {difficulty}")
            view = self._read()
            found = self._find_cave(view, cave)
            if found is None:
                self.log_info(f"每日结算：{difficulty} 列表里找不到 {cave}。")
                continue
            view, row = found
            if view.lock_at(row[1]):
                self.info_set("每日结算圣石难度", f"{difficulty} · 未解锁")
                continue
            for _ in range(2):
                if view.cave_selected(cave):
                    break

                def select_current_row():
                    fresh = self._read()
                    if not fresh.modal_page:
                        return False
                    point = fresh.cave_radio_point(cave)
                    if point is None or fresh.lock_at(point[1]):
                        return False
                    if not fresh.cave_selected(cave):
                        self._click(point, after_sleep=0.5, name=f"每日结算 选择 {cave}")
                    return True

                if not self.click_relocating_unsent(select_current_row):
                    break
                view = self._read()
            if not view.modal_page or not view.cave_selected(cave):
                self._stop(f"未能确认已选中 {cave}，未提交每日结算")
                return None

            def confirm_selected():
                fresh = self._read()
                if (not fresh.modal_page or not fresh.cave_selected(cave)
                        or not self._confirm_enabled(fresh.frame)):
                    return False
                self._click(MODAL_CONFIRM_POINT, after_sleep=1.0, name="每日结算 确认")
                return True

            if not self.click_relocating_unsent(confirm_selected):
                self._stop(f"确认前未能复核 {cave} 与确认按钮，未提交每日结算")
                return None
            target = stone_cave_identity(cave + difficulty)
            closed = self._wait_page(
                lambda page: not page.modal_page and page.settlement_page
                and stone_cave_identity(page.row_sublabel(ROW_STONE)) == target,
                5.0,
            )
            if closed is None:
                self._stop(f"返回后未确认 {cave} · {difficulty}，未提交每日结算")
                return None
            self.info_set("每日结算圣石难度", difficulty)
            return difficulty

        self._click(MODAL_CANCEL_POINT, after_sleep=0.8, name="每日结算 取消")
        closed = self._wait_page(lambda page: not page.modal_page, 4.0)
        if closed is None:
            self._stop("全部难度不可用时，取消没有关闭圣石洞穴弹窗")
            return None
        self._stop(f"未能选中 {cave}，未提交每日结算")
        return None

    def _find_cave(self, view, cave: str):
        """Return ``(view, point)`` from the frame the row was found in."""
        for amount in (0, 2, 2, -2, -2, -2):
            if not view.modal_page:
                return None
            if amount:
                self.scroll_client((0.5, 0.55), amount, count=1, after_sleep=0.5)
                view = self._read()
                if not view.modal_page:
                    return None
            _, point = view.cave_row(cave)
            if point is not None:
                return view, point
        return None

    @staticmethod
    def _confirm_enabled(frame) -> bool:
        """The enabled 确认 button is a light pill; the locked one stays dark."""
        height, width = frame.shape[:2]
        left, top, right, bottom = MODAL_CONFIRM_FILL_ROI
        fill = frame[
            round(top * height) : round(bottom * height),
            round(left * width) : round(right * width),
        ]
        if fill.size == 0:
            return False
        return float(np.median(fill)) > 140

    # ------------------------------------------------------------- one click

    def _one_click(self, balances, rice_plan, torch_plan) -> bool:
        rice_target, rice_count = rice_plan
        planned_stone, torch_count = torch_plan
        scope = str(run_history.day_start_ts())
        expected_rice = {row: rice_count if row == rice_target else 0 for row in RICE_ROWS}
        pending = None

        def submit():
            nonlocal pending
            ready = self._read()
            stone = stone_cave_identity(ready.row_sublabel(ROW_STONE)) if torch_count else None
            if (not ready.settlement_page or ready.modal_page
                    or ready.balances() != balances or self._rice_counts(ready) != expected_rice
                    or ready.row_count(ROW_STONE) != torch_count
                    or (torch_count and (stone is None or stone != planned_stone))
                    or str(run_history.day_start_ts()) != scope):
                return False
            if rice_count or torch_count:
                evidence = {
                    "before": list(balances),
                    "counts": [rice_count, torch_count],
                    "rice_target": rice_target,
                    "cave": "·".join(stone) if stone else "",
                }
                record = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
                if pending is None and record.get("state") != "pending":
                    run_history.save_stage(
                        self, SETTLEMENT_SUBMISSION, "pending", scope=scope, evidence=evidence,
                    )
                    record = run_history.read_stage(self, SETTLEMENT_SUBMISSION)
                    pending = record
                if (pending is None or pending != record or record.get("state") != "pending"
                        or record.get("scope") != scope or record.get("evidence") != evidence):
                    return False
            self._click(ONE_CLICK_POINT, after_sleep=1.0, name="每日结算 一键进行")
            return True

        try:
            sent = self.click_relocating_unsent(submit)
        except InputTargetChanged as error:
            if not error.input_not_dispatched:
                raise
            sent = False
        if not sent:
            if pending is not None and pending.get("state") == "pending":
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self), {SETTLEMENT_SUBMISSION: pending},
                    "提交前未能确认目标或输入，结算点击未发送",
                )
            return self._stop("提交前的目标或资源复核未通过，结算点击未发送")
        self.info_set("每日结算一键进行", "已点击")

        popups = 0
        seen_popup = False
        clicked_at = monotonic()
        deadline = clicked_at + float(
            self.config.get("每日结算执行等待秒数", 25.0)
        )
        while monotonic() < deadline:
            view = self._read()
            if view.contains("REWARD") or view.contains("点击画面即可返回"):
                seen_popup = True
                popups += 1
                if popups > 8:
                    self._stop("奖励弹窗连续出现超过 8 次，未关闭")
                    return False
                self._click(
                    REWARD_DISMISS_POINT,
                    after_sleep=1.2,
                    name=f"每日结算 关闭奖励弹窗 {popups}",
                )
                continue
            if seen_popup and view.settlement_page:
                break
            if not seen_popup and not view.settlement_page:
                self.sleep(0.4)
                continue
            if (
                not seen_popup
                and rice_count == 0
                and torch_count == 0
                and monotonic() - clicked_at >= 6.0
            ):
                # 没设次数也没有奖励弹窗：按钮多半是置灰的，不用等满超时。
                break
            self.sleep(0.5)

        if popups:
            self.info_set("每日结算一键进行", f"完成（{popups} 个弹窗）")
        else:
            self.info_set("每日结算一键进行", "无弹窗")

        if rice_count or torch_count:
            return self._finish_settlement(
                pending, balances, rice_plan, torch_plan, saw_reward=seen_popup,
            )
        self.info_set("每日结算消耗核对", "无资源消耗")
        return True

    def _finish_settlement(self, record, before, rice_plan, torch_plan, *, saw_reward):
        rice_row, rice_count = rice_plan
        _, torch_count = torch_plan
        rows = (rice_row, ROW_STONE)
        counts = (rice_count, torch_count)

        def settled(page):
            if (not page.settlement_page or page.modal_page or page.contains("REWARD")
                    or page.contains("点击画面即可返回")):
                return False
            after = page.balances(allow_partial=True)
            for row, count, previous, current in zip(rows, counts, before, after):
                if current is not None:
                    if count and not 0 <= current <= previous - count:
                        return False
                    if not count and current < previous:
                        return False
                elif count and not (saw_reward and page.row_completed(row)
                                    and page.row_count(row) == 0):
                    return False
            return True

        result = self._wait_page(settled, 5.0)
        if result is None:
            return self._stop("已提交结算，但未确认游戏里的结算结果")
        for key, previous, current, count in zip(
            ("每日结算米饭", "每日结算火把"), before, result.balances(allow_partial=True), counts,
        ):
            if current is not None:
                self.info_set(key, f"{previous}→{current}")
            elif count:
                self.info_set(key, "对应项目显示完成，余额暂未读取")
        run_history.save_stage(
            self, SETTLEMENT_SUBMISSION, "done", scope=record["scope"], evidence=record["evidence"],
        )
        self.info_set("每日结算消耗核对", "已核对")
        return True

    # ----------------------------------------------------------------- exit

    def _return_home(self) -> bool:
        self._click(BACK_POINT, after_sleep=1.0, name="每日结算 返回主页")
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
