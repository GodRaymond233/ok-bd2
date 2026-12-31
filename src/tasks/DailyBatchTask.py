from __future__ import annotations

import os
import subprocess
import time
from collections import ChainMap
from dataclasses import dataclass, field

from ok import BaseTask
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.compat.daily_migration import CURRENT_VERSION, VERSION_KEY
from src.diagnostics.runtime import observe_run, task_error
from src.icons import TaskIcon as FluentIcon
from src.tasks.ActivityDailyTask import ActivityDailyTask
from src.tasks.BaseBD2Task import task_info_snapshot
from src.tasks.CloseGameTask import AFTER_DAILY_KEY, CloseGameTask
from src.tasks.DailySettlementTask import DailySettlementTask
from src.tasks.DailyTask import DailyTask
from src.tasks.equipment_daily import EQUIPMENT_DAILY_NAME
from src.tasks.EquipmentDailyTask import EquipmentDailyTask
from src.tasks.MapCollectionTask import MapCollectionTask
from src.tasks.MapTradeTask import MapTradeTask
from src.tasks.MissionRewardTask import MissionRewardTask
from src.tasks.paid_shop_vision import (
    PAID_SHOP_FREE_PACK_DESCRIPTION,
    PAID_SHOP_FREE_PACK_NAME,
    PAID_SHOP_SKIP_KEY,
)
from src.tasks.PaidShopFreePackTask import PaidShopFreePackTask
from src.tasks.PVPTask import BACKGROUND_PENDING_REASON, CHALLENGE_ROUTE, PVPTask
from src.tasks.task_notifications import (
    log_task_completion,
    suppress_task_completion_notifications,
)
from src.ui.text import tr
from src.utils.activity_screen import ACTIVITY_DAILY_NAME, ACTIVITY_DESCRIPTION
from src.utils.user_action_hint import USER_ACTION_KEY, read_user_action

RUN_MODE_ALL = "all"
RUN_MODE_INCOMPLETE = "incomplete"
_VALID_RUN_MODES = frozenset({RUN_MODE_ALL, RUN_MODE_INCOMPLETE})
# 启动自动执行注入的 run_mode 有效期：覆盖冷启动拉起游戏到设备就绪的
# 常规耗时；超时未消费即作废，防止启动失败后的残留模式被手动点击继承。
REQUESTED_RUN_MODE_VALIDITY_SECONDS = 600.0
# 「完成日常后自动关机」的关机倒计时秒数：留出执行 shutdown /a 取消的窗口。
SHUTDOWN_COUNTDOWN_SECONDS = 60


def _schedule_system_shutdown(seconds: int) -> bool:
    """Schedule a Windows shutdown via System32 shutdown.exe.

    shutdown.exe 注册计划后立即退出，返回值即计划是否被系统接受；不等待
    倒计时。使用绝对路径防止安装目录内同名可执行文件顶替，并以
    CREATE_NO_WINDOW 避免在 GUI 进程里闪出控制台窗口。
    """
    command = [
        os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"),
            "System32",
            "shutdown.exe",
        ),
        "/s",
        "/t",
        str(int(seconds)),
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        timeout=10,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result.returncode == 0


@dataclass(frozen=True)
class DailyBatchChild:
    config_key: str
    task_class: type[BaseTask]
    default_enabled: bool = True
    follow_up: DailyBatchChild | None = None

    @property
    def steps(self):
        return (self, self.follow_up) if self.follow_up else (self,)


DAILY_BATCH_CHILDREN = (
    DailyBatchChild("公会与小屋签到", DailyTask),
    DailyBatchChild("每日结算", DailySettlementTask,
                    follow_up=DailyBatchChild("镜中之战", PVPTask)),
    DailyBatchChild(ACTIVITY_DAILY_NAME, ActivityDailyTask, default_enabled=False),
    DailyBatchChild(EQUIPMENT_DAILY_NAME, EquipmentDailyTask, default_enabled=False),
    DailyBatchChild("跑图", MapCollectionTask),
    DailyBatchChild("跑商", MapTradeTask),
    DailyBatchChild(PAID_SHOP_FREE_PACK_NAME, PaidShopFreePackTask, default_enabled=False),
    DailyBatchChild("领取每日及每周奖励", MissionRewardTask),
)


@dataclass
class _BatchRunState:
    """一键完成日常主循环的汇总与运行状态。"""

    pvp: object
    completed: list[str] = field(default_factory=list)
    # 运行前就已完成而跳过的子任务：关机判定不能依赖运行结束后的
    # is_completed_today 重算，否则运行跨过北京时间 04:00 日界后
    # 这些记录不再算「今日」，会漏关机。
    settled_for_run: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    user_actions: list[str] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    stop_remaining: bool = False
    checked_at_home: bool = False
    rewards_ran: bool = False
    wait_failed: bool = False


class DailyBatchTask(BaseTask):
    waits_for_login = True
    """Run the selected home-to-home daily tasks in a fixed safe order."""

    child_tasks = DAILY_BATCH_CHILDREN

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "一键完成日常"
        self.description = (
            "先签到，再每日结算并进行镜中之战。按勾选执行活动、装备、跑图和跑商，最后领奖。"
        )
        self.icon = FluentIcon.COMPLETED
        self.group_name = "日常/周常"
        self.group_icon = FluentIcon.CALENDAR
        self.visible = True
        self._requested_run_mode = RUN_MODE_ALL
        self._start_after_login = False
        self._skip_reasons: dict[str, dict] = {}

        child_keys = [child.config_key for child in self.child_tasks]
        self.default_config.update(
            {
                "启用": True,
                "启动自动执行日常": False,
                "完成日常后自动关机": False,
                VERSION_KEY: CURRENT_VERSION,
                **{child.config_key: child.default_enabled for child in self.child_tasks},
            }
        )
        self.config_description.update(
            {
                "启用": "是否允许一键完成日常按顺序执行已开启的子任务。",
                "启动自动执行日常": (
                    "应用启动后，当存在今日未完成且调度到期的日常子任务时，"
                    "自动以「仅执行今日未完成」模式运行一键完成日常；"
                    "已完成的子任务仍会被跳过。"
                ),
                "完成日常后自动关机": (
                    "一键完成日常运行成功且全部已启用子任务今日均已完成"
                    "（含运行前就已完成的项目）后，60 秒倒计时自动关机；"
                    "期间在系统命令行执行 shutdown /a 可取消。"
                ),
                **{
                    key: f"是否在一键完成日常中执行{key}。"
                    for key in child_keys
                },
                "跑图": (
                    "沿用每周跑图卡片的配置；执行剩余时，今日额度已用尽或本周已完成则跳过。"
                    "技能次数每日08:00、资源周一08:00刷新（北京时间）。"
                ),
                ACTIVITY_DAILY_NAME: ACTIVITY_DESCRIPTION,
                PAID_SHOP_FREE_PACK_NAME: PAID_SHOP_FREE_PACK_DESCRIPTION,
                "领取每日及每周奖励": "在日常流程最后领取奖励；同日再次执行也会复查新增奖励。",
            }
        )
        self.config_type.update(
            {
                "启用": {
                    "sub_configs": {
                        True: child_keys,
                    }
                }
            }
        )

    def skip_reasons(self) -> dict[str, dict]:
        """Why each child of the current or last run was skipped, by config key.

        The UI distinguishes unverified background battles from depleted cocktails,
        seasonal settlement and ordinary scheduling skips until the next run.

        @returns Copy of the mapping from child config key to skip reason details.
        """
        # dict() copies in one step, so the executor thread adding a reason mid-copy
        # cannot break the API thread's iteration.
        reasons = dict(getattr(self, "_skip_reasons", {}))
        return {key: dict(value) for key, value in reasons.items()}

    def request_run_mode(self, run_mode: str) -> None:
        """Select the next executor-driven run without persisting UI config.

        请求带有效期（覆盖启动器拉起游戏到设备就绪的常规耗时）：启动失败
        （do_start 异步失败、设备无法就绪）时 run() 不会执行、请求无法被
        消费，过期后自动作废，避免残留的「仅执行今日未完成」被之后的
        手动点击静默继承。

        @param run_mode One of ``RUN_MODE_ALL`` or ``RUN_MODE_INCOMPLETE``.
        @raises ValueError When ``run_mode`` is unsupported.
        """
        self._requested_run_mode = self._validate_run_mode(run_mode)
        self._requested_run_mode_deadline = (
            time.monotonic() + REQUESTED_RUN_MODE_VALIDITY_SECONDS
        )

    @staticmethod
    def _validate_run_mode(run_mode: str) -> str:
        if run_mode not in _VALID_RUN_MODES:
            raise ValueError(f"unsupported daily batch run mode: {run_mode}")
        return run_mode

    def _take_run_mode(self, explicit_run_mode: str | None) -> str:
        requested = getattr(self, "_requested_run_mode", RUN_MODE_ALL)
        self._requested_run_mode = RUN_MODE_ALL
        if (
            requested != RUN_MODE_ALL
            and time.monotonic()
            > getattr(self, "_requested_run_mode_deadline", 0.0)
        ):
            requested = RUN_MODE_ALL
        return self._validate_run_mode(explicit_run_mode or requested)

    def _delay_child_schedule(self, schedule_store, child_name: str, ok: bool) -> None:
        """子任务结束后按完成周期或失败退避时间更新 next_run。

        两种运行模式都记录；无调度策略的子任务由账本自行忽略。
        """
        if schedule_store is None:
            return
        try:
            from src.tasks.run_history import default_store

            schedule_store.delay_after_record(child_name, ok=ok, history=default_store())
        except Exception as exc:  # 调度账本失败不影响子任务结果
            self.log_error(f"一键完成日常：记录 {child_name} 的调度时间失败。", exc)

    def park_run_mode(self):
        self._requested_run_mode = self._take_run_mode(None)
        self._requested_run_mode_deadline = float("inf")

    def log_error(self, *args, **kwargs):
        task_error()
        return super().log_error(*args, **kwargs)

    def _execution_steps(self):
        for group in self.child_tasks:
            for step in group.steps:
                yield group, step

    @observe_run
    def run(self, run_mode: str | None = None):
        """Execute enabled daily batch children in fixed safe order.

        @param run_mode Optional override (``"all"`` or ``"incomplete"``).
        @returns True when the batch finishes without fatal child failure.
        """
        run_mode = self._take_run_mode(run_mode)
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "一键完成日常已禁用。")
            return True

        only_incomplete = run_mode == RUN_MODE_INCOMPLETE
        self._skip_reasons = {}
        from src.tasks import scheduler as task_scheduler
        from src.tasks.run_history import default_store

        history = default_store()
        schedule_store = task_scheduler.default_store()
        ctx = _BatchRunState(pvp=self.executor.get_task_by_class(PVPTask))

        self.info_set("状态", "一键完成日常启动。")
        self.info_set("后台等待", "")
        self.info_set(USER_ACTION_KEY, "-")
        self.info_set("失败原因", "-")
        self.info_set(
            "运行模式",
            "仅执行今日未完成" if only_incomplete else "全部已启用子任务",
        )

        for group, child in self._execution_steps():
            resolved = self._batch_check_child_skip(
                ctx, group, child, only_incomplete, history, schedule_store,
            )
            if resolved is None:
                continue
            task, is_rewards = resolved
            self._batch_run_single_child(
                ctx, group, child, task, is_rewards, only_incomplete, history, schedule_store,
            )

        return self._batch_finalize_run(ctx)

    def _batch_record_child_failure(
        self,
        ctx: _BatchRunState,
        child_label: str,
        child_info: dict,
    ) -> None:
        prefix = f"{child_label}："
        action = read_user_action(child_info)
        if action:
            tagged = action if action.startswith(prefix) else f"{prefix}{action}"
            if tagged not in ctx.user_actions:
                ctx.user_actions.append(tagged)
        reason = str(child_info.get("失败原因") or "").strip()
        if reason and reason != "-":
            tagged = reason if reason.startswith(prefix) else f"{prefix}{reason}"
            if tagged not in ctx.failure_reasons:
                ctx.failure_reasons.append(tagged)

    def _batch_publish_outcome(self, ctx: _BatchRunState) -> None:
        # Live per-child progress feeds the run panel's segments and
        # cells during the run; the same keys are written once more with
        # the final values after the loop.
        self.info_set("完成", "、".join(ctx.completed) or "-")
        self.info_set("失败", "、".join(ctx.failed) or "-")
        self.info_set(USER_ACTION_KEY, "；".join(ctx.user_actions) or "-")
        self.info_set("失败原因", "；".join(ctx.failure_reasons) or "-")
        self.info_set("跳过", "、".join(ctx.skipped) or "-")

    def _batch_check_child_skip(
        self,
        ctx: _BatchRunState,
        group,
        child,
        only_incomplete: bool,
        history,
        schedule_store,
    ):
        from src.tasks.run_history import configuration_scope

        taking_part = bool(self.config.get(group.config_key, group.default_enabled))
        if (child is not group and group.config_key not in ctx.completed
                and group.config_key not in ctx.settled_for_run):
            return None
        if not taking_part or ctx.stop_remaining:
            ctx.skipped.append(child.config_key)
            self._skip_reasons[group.config_key] = {
                "reason": "off" if not taking_part else "stopped", "minutes": None,
            }
            self._batch_publish_outcome(ctx)
            return None

        self._skip_reasons.pop(group.config_key, None)
        task = self.executor.get_task_by_class(child.task_class)
        if task is None:
            ctx.failed.append(child.config_key)
            self._batch_publish_outcome(ctx)
            ctx.stop_remaining = True
            self.log_error(f"一键完成日常：未找到子任务 {child.config_key}。")
            return None

        if child.task_class is PVPTask and task._skip_weekly_settlement():
            ctx.skipped.append(child.config_key)
            self._skip_reasons[group.config_key] = {"reason": "settlement", "minutes": None}
            self._batch_publish_outcome(ctx)
            self.log_info(f"一键完成日常：{child.config_key} 赛季结算，本次跳过。")
            return None

        recheck = bool(getattr(task, "recheck_in_batch", False))
        if only_incomplete and not recheck and history.is_completed(
            str(task.name), scope=configuration_scope(task),
        ):
            ctx.skipped.append(child.config_key)
            ctx.settled_for_run.append(child.config_key)
            self._skip_reasons[group.config_key] = {"reason": "done", "minutes": None}
            self._batch_publish_outcome(ctx)
            self.log_info(f"一键完成日常：{child.config_key} 今日已完成，跳过。")
            return None

        last_run_ok = bool((history.last_run(str(task.name)) or {}).get("ok"))
        if only_incomplete and not (recheck and last_run_ok) and not schedule_store.is_due(
            str(task.name), scope=configuration_scope(task),
        ):
            remaining = schedule_store.backoff_remaining_minutes(str(task.name))
            ctx.skipped.append(child.config_key)
            self._skip_reasons[group.config_key] = {
                "reason": "not_due", "minutes": round(remaining),
            }
            self._batch_publish_outcome(ctx)
            self.log_info(
                f"一键完成日常：{child.config_key} 调度未到期"
                f"（约 {remaining:.0f} 分钟后可执行），跳过。"
            )
            return None

        return task, child.task_class is MissionRewardTask

    def _batch_run_single_child(
        self,
        ctx: _BatchRunState,
        group,
        child,
        task,
        is_rewards: bool,
        only_incomplete: bool,
        history,
        schedule_store,
    ) -> None:
        if is_rewards and ctx.pvp is not None and ctx.pvp.background_pvp_pending():
            if self._power_requested():
                ctx.wait_failed = not self._check_battle(ctx.pvp, wait=True)
                if ctx.wait_failed:
                    self.log_warning("后台 PVP 尚未确认完成，仅领取当前奖励。", notify=True)
            elif not ctx.checked_at_home:
                self._check_battle(ctx.pvp)
        ctx.checked_at_home = False
        self.info_set("当前子任务", child.config_key)
        self.log_info(f"一键完成日常：开始 {child.config_key}。")
        original_config = task.config
        child_started = time.time()
        child_result = None
        child_finished = None
        skip_reason = None
        info = {}
        try:
            # The switches on this card are authoritative for this run. Keep
            # the child task's persisted configuration unchanged while making
            # its own top-level 启用 gate transparent to the batch runner.
            overrides = {"启用": True, "_仅执行未完成步骤": only_incomplete}
            if child is not group and child.task_class is PVPTask:
                overrides.update({"PVP 入口": CHALLENGE_ROUTE, "允许使用非免费鸡尾酒": False})
            task.config = ChainMap(overrides, original_config or {})
            task.info_clear()
            if child.task_class is PVPTask:
                task._daily_batch_active = True
            with suppress_task_completion_notifications(task):
                if is_rewards:
                    ctx.rewards_ran = True
                    child_result, rechecked = self._run_rewards(task, ctx.pvp, child.config_key)
                    if rechecked:
                        ctx.wait_failed = False
                else:
                    child_result = bool(task.run())
                child_finished = time.time()
                info = task_info_snapshot(task)
                child_result, skip_reason = self._batch_record_child_outcome(
                    ctx, group, child, child_result, info,
                )
            ctx.stop_remaining = child_result is False
            if not ctx.stop_remaining and not is_rewards:
                at_home = self._finish_child_at_home(task)
                if at_home and ctx.pvp is not None and ctx.pvp.background_pvp_pending():
                    ctx.checked_at_home = self._check_battle(ctx.pvp, quick=True)
                if at_home and child_result is None and info.get("PVP 鸡尾酒耗尽"):
                    ctx.settled_for_run.append(child.config_key)
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            child_result = False
            child_finished = time.time()
            ctx.failed.append(child.config_key)
            self._batch_record_child_failure(ctx, child.config_key, task_info_snapshot(task))
            self._batch_publish_outcome(ctx)
            ctx.stop_remaining = True
            self.log_error(
                f"一键完成日常：{child.config_key} 异常。",
                exc,
            )
        finally:
            if child.task_class is PVPTask:
                task._daily_batch_active = False
            task.config = original_config
            if child_result is not None or skip_reason:
                try:
                    history.record_task_done(
                        task,
                        finished=child_finished,
                        started=child_started,
                        ok=child_result,
                        skipped=bool(skip_reason),
                    )
                except Exception as exc:
                    self.log_error(
                        f"一键完成日常：记录 {child.config_key} 的运行结果失败。", exc
                    )
                if (child_result is not None or skip_reason == BACKGROUND_PENDING_REASON
                        or skip_reason and (
                            info.get("活动跳过原因") or info.get(PAID_SHOP_SKIP_KEY)
                        )):
                    self._delay_child_schedule(
                        schedule_store, str(task.name), bool(child_result))
            self.executor.reset_scene(check_enabled=False)

    def _batch_record_child_outcome(
        self,
        ctx: _BatchRunState,
        group,
        child,
        child_result: bool,
        info: dict,
    ) -> tuple[bool | None, str | None]:
        cocktail_skip = info.get("PVP 跳过原因")
        activity_skip = info.get("活动跳过原因")
        shop_skip = info.get(PAID_SHOP_SKIP_KEY) if not child_result else None
        cartridge_skip = info.get("卡带跳过原因") if not child_result else None
        if (
            info.get("PVP 结算休战")
            or cocktail_skip
            or activity_skip
            or shop_skip
            or cartridge_skip
        ):
            skip_reason = (
                cartridge_skip or activity_skip or shop_skip or cocktail_skip or "赛季结算"
            )
            ctx.skipped.append(child.config_key)
            battle_pending = cocktail_skip == BACKGROUND_PENDING_REASON
            self._skip_reasons[group.config_key] = {
                "reason": ("cartridge" if cartridge_skip else
                           "activity" if activity_skip else
                           "shop" if shop_skip else
                           "background" if battle_pending else
                           "cocktail" if cocktail_skip else "settlement"),
                "minutes": None,
            }
            self._batch_publish_outcome(ctx)
            self.log_info(
                f"一键完成日常：{child.config_key} {skip_reason}，本次跳过。"
            )
            return None, skip_reason
        if child_result:
            ctx.completed.append(child.config_key)
            self._batch_publish_outcome(ctx)
            self.log_info(f"一键完成日常：{child.config_key} 完成。")
            return child_result, None
        ctx.failed.append(child.config_key)
        self._batch_record_child_failure(ctx, child.config_key, info)
        self._batch_publish_outcome(ctx)
        self.log_warning(f"一键完成日常：{child.config_key} 失败。")
        return child_result, None

    def _batch_finalize_run(self, ctx: _BatchRunState) -> bool:
        self.info_set("当前子任务", "-")
        # Rewards already include the final home check. Never restart a timed-out wait.
        if (not ctx.failed and not ctx.rewards_ran and ctx.pvp is not None
                and ctx.pvp.background_pvp_pending()):
            if self._power_requested():
                ctx.wait_failed = not self._check_battle(ctx.pvp, wait=True)
            elif not ctx.checked_at_home:
                self._check_battle(ctx.pvp)
        self._batch_publish_outcome(ctx)
        if ctx.failed:
            self.info_set("状态", "一键完成日常中止。")
            return False

        if ctx.pvp is not None and ctx.pvp.background_pvp_pending():
            self.info_set("状态", "后台 PVP 仍待核验，下次日常复查战报和新增奖励。")
        elif ctx.wait_failed:
            self.info_set("状态", "后台 PVP 等待未成功，本轮保留游戏运行。")
        elif any(s.get("reason") == "background" for s in self._skip_reasons.values()):
            self.info_set("状态", "本轮跳过镜中之战，下次日常复查。")
        elif any(s.get("reason") == "activity" for s in self._skip_reasons.values()):
            self.info_set("状态", "其他日常已完成，每日活动未完成，等待复查。")
        elif any(s.get("reason") == "shop" for s in self._skip_reasons.values()):
            self.info_set("状态", "其他日常已完成，付费商店免费礼包未完成，等待复查。")
        else:
            self.info_set("状态", "一键完成日常完成。")
        executed_groups = sum(
            any(step.config_key in ctx.completed for step in group.steps)
            for group in self.child_tasks
        )
        disabled = sum(skip["reason"] == "off" for skip in self._skip_reasons.values())
        summary = f"已执行 {executed_groups} 组（{len(ctx.completed)} 个子任务）"
        if len(ctx.skipped) > disabled:
            summary += f"，跳过 {len(ctx.skipped) - disabled} 个子任务"
        if disabled:
            summary += f"，未启用 {disabled} 组"
        log_task_completion(self, f"{self.info['状态']} {summary}。")
        if not ctx.wait_failed:
            self._maybe_shutdown_after_daily(ctx.completed, ctx.settled_for_run)
            self._maybe_close_game_after_daily(ctx.completed, ctx.settled_for_run)
        return True

    def _power_requested(self):
        close = self.executor.get_task_by_class(CloseGameTask)
        return self.config.get("完成日常后自动关机", False) or (
            close is not None and close.config.get(AFTER_DAILY_KEY, False)
            and not getattr(self.executor, "onetime_task_queue", ())
        )

    def _check_battle(self, pvp, *, wait=False, quick=False):
        self.info_set("当前子任务", "-")
        self.info_set("后台等待", tr("等待后台 PVP") if wait else tr("检查后台 PVP 战报"))
        try:
            if not wait:
                state = pvp.poll_background_pvp(allow_claim=True, reconcile=not quick)
                return state in ("done", "running")
            return pvp.wait_background_pvp(
                on_progress=lambda text: self.info_set("后台等待", text), adaptive=True,
            )
        finally:
            self.info_set("后台等待", "")

    def _run_rewards(self, task, pvp, key) -> tuple[bool, bool]:
        """Return reward success and whether a late report and its rewards were verified."""
        pending = pvp is not None and pvp.background_pvp_pending()
        if not task.run():
            return False, False
        at_home = self._finish_child_at_home(task)
        if not at_home and (pending or self._power_requested()):
            task.info_set("状态", "领奖后未确认返回主页。")
            return False, False
        if not pending:
            return True, False
        # Home recovery itself may have closed and verified the report.
        if pvp.background_pvp_pending():
            self._check_battle(pvp)
        if pvp.background_pvp_pending() or not pvp.background_pvp_verified():
            return True, False
        self.info_set("当前子任务", key)
        self.log_info("后台 PVP 已完成，复查任务和通行证奖励。")
        if not task.run(after_pvp=True):
            return False, False
        if not self._finish_child_at_home(task):
            task.info_set("状态", "补领奖励后未确认返回主页。")
            return False, False
        return True, True

    @staticmethod
    def _finish_child_at_home(task) -> bool:
        recover = getattr(task, "finish_gameplay_at_home", None)
        if recover is None:
            recover = getattr(task, "recover_daily_home", None)
        try:
            return bool(recover and recover())
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return False

    def _daily_completion_block(
        self,
        completed: list[str],
        pre_completed: list[str] | tuple[str, ...] = (),
    ) -> str | None:
        """Keep completed work from the same run if it crossed the daily reset."""
        pvp = self.executor.get_task_by_class(PVPTask)
        if pvp is not None and pvp.background_pvp_pending():
            return "后台 PVP 尚未确认完成"
        enabled_children = [
            step for group, step in self._execution_steps()
            if bool(self.config.get(group.config_key, group.default_enabled))
        ]
        if not enabled_children:
            return "没有已启用子任务"
        from src.tasks.run_history import configuration_scope, default_store

        history = default_store()
        for child in enabled_children:
            if child.config_key in completed or child.config_key in pre_completed:
                continue
            task = self.executor.get_task_by_class(child.task_class)
            name = str(getattr(task, "name", None) or child.config_key)
            if not history.is_completed(name, scope=configuration_scope(task)):
                return f"{child.config_key} 今日未完成"
        return None

    def _maybe_shutdown_after_daily(
        self,
        completed: list[str],
        pre_completed: list[str] | tuple[str, ...] = (),
    ) -> None:
        if not bool(self.config.get("完成日常后自动关机", False)):
            return
        if reason := self._daily_completion_block(completed, pre_completed):
            self.log_info(f"一键完成日常：{reason}，不执行自动关机。")
            return
        try:
            scheduled = _schedule_system_shutdown(SHUTDOWN_COUNTDOWN_SECONDS)
        except (OSError, subprocess.SubprocessError) as exc:
            self.log_error("一键完成日常：自动关机调用失败。", exc)
            return
        if not scheduled:
            self.log_error("一键完成日常：系统拒绝了自动关机计划，本次关机未执行。")
            return
        self.info_set(
            "状态", f"今日日常已全部完成，{SHUTDOWN_COUNTDOWN_SECONDS} 秒后自动关机。"
        )
        self.log_info(
            f"一键完成日常：今日日常已全部完成，{SHUTDOWN_COUNTDOWN_SECONDS} 秒后"
            "自动关机；取消请在命令行执行 shutdown /a。",
            notify=True,
        )

    def _maybe_close_game_after_daily(self, completed, pre_completed):
        task = self.executor.get_task_by_class(CloseGameTask)
        if (task is None or not task.config.get(AFTER_DAILY_KEY, False)
                or self.config.get("完成日常后自动关机", False)):
            return
        if getattr(self.executor, "onetime_task_queue", ()):
            self.log_info("一键完成日常：有任务排队，游戏继续运行。")
            return
        if reason := self._daily_completion_block(completed, pre_completed):
            self.log_info(f"一键完成日常：{reason}，游戏继续运行。")
            return
        if getattr(self.executor, "current_task", None) is self:
            self.executor.check_enabled(check_pause=False)
        try:
            task.run()
        except (ValueError, OSError) as error:
            self.log_warning(f"一键完成日常：{error}")
            return
        self.info_set("状态", "一键完成日常完成，游戏已关闭。")
