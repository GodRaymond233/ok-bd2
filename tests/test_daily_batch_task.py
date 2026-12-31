import json
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ok.task.exceptions import TaskDisabledException

from src.tasks import run_history, scheduler
from src.tasks.DailyBatchTask import (
    RUN_MODE_ALL,
    RUN_MODE_INCOMPLETE,
    SHUTDOWN_COUNTDOWN_SECONDS,
    DailyBatchChild,
    DailyBatchTask,
)
from src.tasks.login_gate import defer_until_login, release_after_login
from src.tasks.MapCollectionTask import MapCollectionTask
from src.tasks.MapTradeTask import MapTradeTask
from src.tasks.PVPTask import PVPTask
from src.tasks.run_history import BEIJING_TZ, RunHistoryStore, set_default_store


class _ChildTask:
    def __init__(self, name, calls, result=True):
        self.name = name
        self.calls = calls
        self.result = result
        self.config = {"启用": False, "保留配置": 1}
        self.background_pvp_pending = lambda: False

    def info_clear(self):
        pass

    def run(self):
        self.calls.append((self.name, self.config.get("启用")))
        return self.result


class DailyBatchTaskTest(unittest.TestCase):
    def test_cartridge_children_route_independently_and_safe_skip_continues(self):
        for cls in (MapCollectionTask, MapTradeTask):
            for finished in (True, False):
                with self.subTest(cls=cls.__name__, finished=finished):
                    calls = []
                    pvp = mock.Mock()
                    pvp.background_pvp_pending.return_value = True
                    work = _ChildTask(cls.__name__, calls, result=finished)
                    work.info = {} if finished else {"卡带跳过原因": "后台 PVP 尚未确认完成"}
                    later = _ChildTask("后续领取", calls)
                    task, _ = self.make_task(
                        {PVPTask: pvp, cls: work, str: later},
                        (DailyBatchChild("卡带任务", cls), DailyBatchChild("后续领取", str)), {},
                    )
                    self.assertTrue(task.run())
                    self.assertEqual([(cls.__name__, True), ("后续领取", True)], calls)
                    pvp.wait_background_pvp.assert_not_called()
                    if not finished:
                        self.assertEqual("cartridge", task.skip_reasons()["卡带任务"]["reason"])

    def test_unknown_cartridge_landing_stops_batch_before_pvp_cleanup(self):
        from src.tasks.cartridge_collection import CollectionRouteUnconfirmed

        pvp = mock.Mock()
        pvp.background_pvp_pending.return_value = True
        calls = []
        child = _ChildTask("跑商", calls)
        child.run = mock.Mock(side_effect=CollectionRouteUnconfirmed("落点未知"))
        later = _ChildTask("后续任务", calls)
        task, _ = self.make_task(
            {PVPTask: pvp, MapTradeTask: child, str: later},
            (DailyBatchChild("跑商", MapTradeTask), DailyBatchChild("后续任务", str)), {})
        self.assertFalse(task.run())
        self.assertEqual([], calls)
        pvp.poll_background_pvp.assert_not_called()
        pvp.wait_background_pvp.assert_not_called()

    def test_deferred_activity_continues_other_children_without_completion_or_shutdown(self):
        calls = []
        activity = _ChildTask("每日活动", calls, result=False)
        activity.info = {"活动跳过原因": "普通边界未确认", "状态": "活动未完成"}
        activity.recover_daily_home = mock.Mock(return_value=True)
        later = _ChildTask("快速狩猎", calls)
        task, _ = self.make_task(
            {str: activity, int: later},
            (DailyBatchChild("activity", str), DailyBatchChild("later", int)),
            {"启用": True, "完成日常后自动关机": True},
        )
        with mock.patch("src.tasks.DailyBatchTask._schedule_system_shutdown") as shutdown:
            self.assertTrue(task.run())
        self.assertEqual([("每日活动", True), ("快速狩猎", True)], calls)
        self.assertFalse(run_history.default_store().is_completed_today(activity.name))
        self.assertEqual("activity", task.skip_reasons()["activity"]["reason"])
        self.assertGreater(scheduler.default_store().next_run(activity.name), time.time())
        shutdown.assert_not_called()

    def test_old_participation_and_resource_limits_migrate_once(self):
        from src.compat.daily_migration import CURRENT_VERSION, VERSION_KEY, migrate_daily_config
        from src.tasks.quick_hunt_plan import PLAN_KEY, load_book

        cases = ((False, False, False), (False, False, True), (False, True, False),
                 (True, False, False), (True, True, True))
        for hunt, gacha, previous in cases:
            with (self.subTest(hunt=hunt, gacha=gacha, previous=previous),
                  tempfile.TemporaryDirectory() as tmp):
                folder = Path(tmp)
                batch = folder / "DailyBatchTask.json"
                batch.write_text(json.dumps({
                    "快速狩猎": hunt, "免费抽抽乐": gacha, "每日结算": previous,
                    "广场女神像": True, "自动PVP": True,
                }), encoding="utf8")
                old = {"快速狩猎圣石洞穴": False, "快速狩猎火把分配": "只刷一次"}
                (folder / "QuickHuntTask.json").write_text(json.dumps(old), encoding="utf8")
                migrate_daily_config(folder)
                updated = json.loads(batch.read_text(encoding="utf8"))
                self.assertEqual(
                    {"每日结算": hunt or gacha or previous, VERSION_KEY: CURRENT_VERSION}, updated,
                )
                if hunt or gacha:
                    dest = folder / "DailySettlementTask.json"
                    settings = json.loads(dest.read_text(encoding="utf8"))
                    self.assertEqual("不打圣石洞穴", settings["每日结算圣石目标"])
                    if hunt:
                        self.assertEqual("只刷一次", settings["每日结算火把分配"])
                        self.assertEqual(load_book(old, settlement=True),
                                         json.loads(settings[PLAN_KEY]))
                    else:
                        self.assertEqual("不动米饭", settings["每日结算米饭策略"])
                    dest.write_text("{}", encoding="utf8")
                    migrate_daily_config(folder)
                    self.assertEqual("{}", dest.read_text(encoding="utf8"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            batch = folder / "DailyBatchTask.json"
            batch.write_text(
                json.dumps({"公会、小屋、酒馆": False, VERSION_KEY: 2}), encoding="utf8",
            )
            migrate_daily_config(folder)
            self.assertEqual(
                {"公会与小屋签到": False, VERSION_KEY: CURRENT_VERSION},
                json.loads(batch.read_text(encoding="utf8")),
            )

        pvp_cases = (
            ("v3_old_defaults", {"竞技场战斗倍数": 40, "PVP 后台模式": False}, 1, True),
            ("v2_old_default", {"竞技场战斗倍数": 40}, 1, True),
            ("missing_batch", {"竞技场战斗倍数": 40}, 1, True),
            ("empty_batch", {"竞技场战斗倍数": 40}, 1, True),
            ("custom_multiplier", {"竞技场战斗倍数": 10, "PVP 后台模式": False}, 10, False),
            ("explicit_foreground_1x", {"竞技场战斗倍数": 1, "PVP 后台模式": False}, 1, False),
            ("explicit_bg_40x", {"竞技场战斗倍数": 40, "PVP 后台模式": True}, 40, True),
        )
        for name, initial, expected_mult, expected_bg in pvp_cases:
            with self.subTest(pvp_migration=name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "DailyBatchTask.json").write_text(
                    json.dumps({} if name == "empty_batch" else
                               {"每日结算": True, VERSION_KEY: 2}), encoding="utf8",
                )
                if name == "missing_batch":
                    (folder / "DailyBatchTask.json").unlink()
                pvp_file = folder / "PVPTask.json"
                pvp_file.write_text(json.dumps(initial), encoding="utf8")
                migrate_daily_config(folder)
                migrated = json.loads(pvp_file.read_text(encoding="utf8"))
                self.assertEqual(expected_mult, migrated["竞技场战斗倍数"])
                self.assertEqual(expected_bg, migrated.get("PVP 后台模式"))
                self.assertEqual(
                    CURRENT_VERSION,
                    json.loads((folder / "DailyBatchTask.json").read_text(encoding="utf8"))[
                        VERSION_KEY
                    ],
                )
                # Once upgraded to v3, switching back to 40x foreground stays preserved.
                pvp_file.write_text(
                    json.dumps({"竞技场战斗倍数": 40, "PVP 后台模式": False}), encoding="utf8",
                )
                migrate_daily_config(folder)
                after = json.loads(pvp_file.read_text(encoding="utf8"))
                self.assertEqual({"竞技场战斗倍数": 40, "PVP 后台模式": False}, after)

    def test_background_wait_once_before_power_and_keep_game_on_timeout(self):
        from src.tasks.CloseGameTask import AFTER_DAILY_KEY, CloseGameTask
        from src.tasks.MissionRewardTask import MissionRewardTask

        for finished in (True, False):
            with self.subTest(finished=finished):
                calls = []
                pvp = mock.Mock()
                pending = True

                def wait(*, on_progress, adaptive):
                    nonlocal pending
                    self.assertTrue(adaptive)
                    on_progress("等待后台 PVP · 30/40")
                    self.assertEqual("-", task.info["当前子任务"])
                    self.assertIn("30/40", task.info["后台等待"])
                    calls.append("wait")
                    pending = not finished
                    return finished

                pvp.background_pvp_pending.side_effect = lambda: pending
                pvp.wait_background_pvp.side_effect = wait
                rewards = _ChildTask("rewards", calls)
                rewards.finish_gameplay_at_home = mock.Mock(return_value=True)
                close = SimpleNamespace(config={AFTER_DAILY_KEY: True}, run=mock.Mock())
                task, _ = self.make_task(
                    {PVPTask: pvp, MissionRewardTask: rewards, CloseGameTask: close},
                    (DailyBatchChild("领取每日及每周奖励", MissionRewardTask),), {},
                )
                self.assertTrue(task.run())
                self.assertEqual(["wait", ("rewards", True)], calls)
                self.assertFalse(task.info["后台等待"])
                self.assertEqual(finished, close.run.called)
                task.config["完成日常后自动关机"] = True
                with mock.patch("src.tasks.DailyBatchTask._schedule_system_shutdown") as shutdown:
                    task._maybe_shutdown_after_daily(["领取每日及每周奖励"])
                self.assertEqual(finished, shutdown.called)

    def test_late_power_action_requires_verified_report_and_successful_reward_return(self):
        from src.tasks.CloseGameTask import AFTER_DAILY_KEY, CloseGameTask
        from src.tasks.MissionRewardTask import MissionRewardTask

        for case in ("close", "shutdown", "retired", "claim_failed", "home_failed",
                     "first_home_failed", "queued"):
            with self.subTest(case=case):
                pvp = mock.Mock()
                pvp.background_pvp_pending.return_value = True
                pvp.wait_background_pvp.return_value = False
                pvp.background_pvp_verified.return_value = case != "retired"
                rewards = _ChildTask("奖励", [])
                rewards.info = {}
                rewards.info_set = rewards.info.__setitem__
                rewards.run = mock.Mock(side_effect=[True, case != "claim_failed"])
                close = SimpleNamespace(config={AFTER_DAILY_KEY: True}, run=mock.Mock())
                task, _ = self.make_task(
                    {PVPTask: pvp, MissionRewardTask: rewards, CloseGameTask: close},
                    (DailyBatchChild("领奖", MissionRewardTask),),
                    {"完成日常后自动关机": case == "shutdown"},
                )

                def return_home():
                    pvp.background_pvp_pending.return_value = False
                    if case == "queued":
                        task.executor.onetime_task_queue = [object()]
                    return case != ("first_home_failed" if rewards.run.call_count == 1
                                    else "home_failed")

                rewards.finish_gameplay_at_home = return_home
                with mock.patch("src.tasks.DailyBatchTask._schedule_system_shutdown") as shutdown:
                    self.assertEqual(case not in ("claim_failed", "home_failed",
                                                  "first_home_failed"), task.run())
                pvp.wait_background_pvp.assert_called_once()
                if case.endswith("home_failed"):
                    self.assertIn("未确认返回主页", rewards.info["状态"])
                rechecked = case not in ("retired", "first_home_failed")
                self.assertEqual(1 + int(rechecked), rewards.run.call_count)
                self.assertEqual(case == "close", close.run.called)
                self.assertEqual(case == "shutdown", shutdown.called)

    def test_incomplete_run_recovers_home_even_if_rewards_are_skipped(self):
        from src.tasks.MissionRewardTask import MissionRewardTask
        from src.tasks.pvp_background import BACKGROUND_STAGE

        for case in ("enabled", "off", "backoff", "unavailable"):
            with self.subTest(case=case):
                pvp = object.__new__(PVPTask)
                pvp._poll_background_frame = mock.Mock(side_effect=["unavailable", "missing"])
                run_history.save_stage(pvp, BACKGROUND_STAGE, "pending",
                                       scope=str(run_history.day_start_ts()),
                                       evidence={"phase": "running", "count": 40})

                def recover(_):
                    if case == "unavailable":
                        return False
                    pvp.note_background_result(40)
                    return True

                pvp.prepare_home = mock.Mock(side_effect=recover)
                rewards = _ChildTask("每日及每周奖励", [])
                rewards.run = mock.Mock(return_value=True)
                rewards.recheck_in_batch = True
                if case == "backoff":
                    run_history.default_store().record_task_done(rewards, ok=False)
                    scheduler.default_store().delay_after_run(rewards.name, ok=False)
                task, _ = self.make_task(
                    {PVPTask: pvp, MissionRewardTask: rewards},
                    (DailyBatchChild("领奖", MissionRewardTask),),
                    {"领奖": case in ("enabled", "backoff")},
                )
                self.assertTrue(task.run(RUN_MODE_INCOMPLETE))
                pvp.prepare_home.assert_called_once()
                self.assertEqual(case == "unavailable", pvp.background_pvp_pending())
                self.assertEqual(int(case == "enabled"), rewards.run.call_count)

    def test_rewards_continue_during_pvp_and_recheck_once_only_after_verification(self):
        from src.tasks.MissionRewardTask import MissionRewardTask

        for case in ("running", "off", "before", "during", "failed", "stop"):
            with self.subTest(case=case):
                calls = []
                pvp = mock.Mock()
                pvp.background_pvp_pending.return_value = True
                trade = _ChildTask("跑商", calls)
                rewards = _ChildTask(f"奖励-{case}", calls)
                rewards.run = mock.Mock(side_effect=[True, case != "failed"])

                def poll(**_):
                    self.assertEqual("-", task.info["当前子任务"])
                    if case == "stop":
                        raise TaskDisabledException()
                    if case == "before" or (case in ("during", "failed") and rewards.run.called):
                        pvp.background_pvp_pending.return_value = False
                        return "done"
                    return "running"

                pvp.poll_background_pvp.side_effect = poll
                task, _ = self.make_task(
                    {PVPTask: pvp, MissionRewardTask: rewards, MapTradeTask: trade},
                    (DailyBatchChild("跑商", MapTradeTask),
                     DailyBatchChild("领奖", MissionRewardTask)),
                    {"领奖": case != "off"},
                )
                task._finish_child_at_home = mock.Mock(return_value=True)
                if case == "stop":
                    with self.assertRaises(TaskDisabledException):
                        task.run()
                    self.assertFalse(task.info["后台等待"])
                    rewards.run.assert_not_called()
                    continue
                self.assertEqual(case != "failed", task.run())
                pvp.wait_background_pvp.assert_not_called()
                self.assertEqual(2 if case in ("running", "during", "failed") else 1,
                                 pvp.poll_background_pvp.call_count)
                expected = [] if case == "off" else [mock.call()]
                if case in ("during", "failed"):
                    expected.append(mock.call(after_pvp=True))
                self.assertEqual(expected, rewards.run.call_args_list)
                self.assertEqual("领奖" if case == "failed" else "-", task.info["失败"])
                self.assertEqual([("跑商", True)], calls)
                if case != "off":
                    self.assertEqual(case != "failed",
                                     run_history.default_store().last_run(rewards.name)["ok"])

    def test_background_pvp_continues_selected_children_and_claims_at_home_or_power_tail(self):
        from src.tasks.CloseGameTask import AFTER_DAILY_KEY, CloseGameTask

        class Work:
            pass

        for power, completed_at_home in ((False, False), (False, True), (True, False)):
            with self.subTest(power=power, completed_at_home=completed_at_home):
                calls = []
                pending = True
                pvp = mock.Mock()
                pvp.background_pvp_pending.side_effect = lambda: pending

                def poll(**_):
                    nonlocal pending
                    calls.append("poll")
                    if completed_at_home:
                        pending = False
                    return "done" if not pending else "running"

                def wait(**_):
                    nonlocal pending
                    calls.append("wait")
                    pending = False
                    return True

                pvp.poll_background_pvp.side_effect = poll
                pvp.wait_background_pvp.side_effect = wait
                work = _ChildTask("work", calls)
                close = SimpleNamespace(config={AFTER_DAILY_KEY: power}, run=mock.Mock())
                task, _ = self.make_task(
                    {PVPTask: pvp, Work: work, CloseGameTask: close},
                    (DailyBatchChild("work", Work),), {},
                )
                task._finish_child_at_home = mock.Mock(return_value=True)
                self.assertTrue(task.run())
                self.assertEqual(("work", True), calls[0])
                self.assertEqual(1, calls.count("poll"))
                self.assertEqual(power, "wait" in calls)
                self.assertEqual(power, close.run.called)

    def test_settlement_drives_mirror_wars_and_resumes_after_battle_failure(self):
        from src.tasks.auto_scheduler import _any_batch_child_due
        from src.tasks.DailyBatchTask import DAILY_BATCH_CHILDREN
        from src.tasks.today import batch_items

        # This scenario models an open PVP season in both task and scheduler decisions.
        self.enterContext(mock.patch(
            "src.tasks.scheduler.pvp_settlement_end_ts", return_value=None,
        ))

        self.assertEqual(
            ["公会与小屋签到", "每日结算", "每日活动", "装备分解与精炼", "跑图", "跑商",
             "付费商店免费礼包", "领取每日及每周奖励"],
            [child.config_key for child in DAILY_BATCH_CHILDREN],
        )
        settlement = DAILY_BATCH_CHILDREN[1]
        calls = []
        settle = _ChildTask("每日结算", calls, False)
        pvp = _ChildTask("镜中之战", calls, False)
        pvp._skip_weekly_settlement = lambda: False
        pvp.config.update({"PVP 入口": "快速切换卡带", "允许使用非免费鸡尾酒": True})
        task, _ = self.make_task({settlement.task_class: settle, PVPTask: pvp}, (settlement,),
                                 {"每日结算": False, "自动PVP": True})
        task.log_info = mock.Mock()
        task.name = "一键完成日常"
        task.executor.onetime_tasks = [task]
        self.assertTrue(task.run())
        self.assertEqual([], calls)
        self.assertIn("未启用 1 组", task.log_info.call_args.args[0])
        self.assertNotIn("跳过", task.log_info.call_args.args[0])

        task.config.update({"每日结算": True, "自动PVP": False})
        scheduler.default_store().delay_after_run(settle.name, ok=False)
        self.assertTrue(task.run(RUN_MODE_INCOMPLETE))
        self.assertEqual("not_due", task.skip_reasons()["每日结算"]["reason"])
        self.assertEqual("-", task.info["失败"])
        self.assertEqual([], calls)
        self.assertFalse(task.run())
        self.assertEqual([("每日结算", True)], calls)
        settle.result = True
        self.assertFalse(task.run())
        self.assertEqual([("每日结算", True), ("镜中之战", True)], calls[1:])
        row, = batch_items(task.executor)
        self.assertFalse(row["done"])
        self.assertFalse(row["last"]["ok"])

        def battle():
            self.assertEqual("镜中之战", task.info["当前子任务"])
            self.assertEqual("挑战玩法直达", pvp.config["PVP 入口"])
            self.assertFalse(pvp.config["允许使用非免费鸡尾酒"])
            calls.append(("镜中之战", True))
            return True

        pvp.run = battle
        scheduler.default_store().mark_due_now(pvp.name, now=time.time() - 1)
        self.assertTrue(_any_batch_child_due(task, task.executor, run_history.default_store(),
                                             scheduler.default_store()))
        self.assertTrue(task.run(RUN_MODE_INCOMPLETE))
        self.assertEqual([("镜中之战", True)], calls[3:])
        self.assertIn("已执行 1 组（1 个子任务），跳过 1 个子任务", task.log_info.call_args.args[0])
        row, = batch_items(task.executor)
        self.assertTrue(row["done"])
        self.assertTrue(pvp.config["允许使用非免费鸡尾酒"])
        self.assertTrue(task.run(RUN_MODE_ALL))
        self.assertIn("已执行 1 组（2 个子任务）", task.log_info.call_args.args[0])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        set_default_store(RunHistoryStore(f"{directory.name}/history.json"))
        self.addCleanup(set_default_store, None)
        scheduler.set_default_store(scheduler.TaskScheduleStore(f"{directory.name}/schedule.json"))
        self.addCleanup(scheduler.set_default_store, None)

    def make_task(self, children, child_specs, task_config):
        task = object.__new__(DailyBatchTask)
        task.lock = threading.Lock()
        task.child_tasks = child_specs
        task.config = task_config
        task.info = {}
        task.info_set = lambda key, value: task.info.__setitem__(key, value)
        task.log_info = lambda *_args, **_kwargs: None
        task.log_warning = lambda *_args, **_kwargs: None
        task.log_error = lambda *_args, **_kwargs: None
        resets = []
        task._executor = SimpleNamespace(
            get_task_by_class=lambda cls: children.get(cls),
            reset_scene=lambda **kwargs: resets.append(kwargs),
        )
        return task, resets

    def test_opt_in_close_runs_only_after_completed_dailies_with_idle_queue(self):
        from src.tasks.CloseGameTask import AFTER_DAILY_KEY, CloseGameTask

        class Child:
            pass

        for case in ("complete", "off", "failed", "queued", "shutdown", "close_error"):
            with self.subTest(case=case):
                child = _ChildTask(f"daily-{case}", [], result=case != "failed")
                close = SimpleNamespace(
                    config={AFTER_DAILY_KEY: case != "off"},
                    run=mock.Mock(side_effect=ValueError("退出待确认") if case == "close_error"
                                  else None),
                )
                task, _ = self.make_task(
                    {Child: child, CloseGameTask: close}, (DailyBatchChild("日常测试项", Child),),
                    {"启用": True, "完成日常后自动关机": case == "shutdown"},
                )
                task.executor.onetime_task_queue = [object()] if case == "queued" else []
                task.log_warning = mock.Mock()
                with mock.patch(
                    "src.tasks.DailyBatchTask._schedule_system_shutdown", return_value=True,
                ) as shutdown:
                    self.assertEqual(case != "failed", DailyBatchTask.run(task, RUN_MODE_ALL))
                self.assertEqual(case in {"complete", "close_error"}, close.run.called)
                self.assertEqual(case == "shutdown", shutdown.called)
                if case == "complete":
                    self.assertIn("游戏已关闭", task.info["状态"])
                if case == "close_error":
                    self.assertEqual("一键完成日常完成。", task.info["状态"])
                    task.log_warning.assert_called_once()

    def test_rewards_recheck_after_success_but_observe_failure_backoff(self):
        from src.tasks.DailyBatchTask import DAILY_BATCH_CHILDREN
        from src.tasks.MissionRewardTask import MissionRewardTask
        from src.tasks.run_history import default_store

        spec = DAILY_BATCH_CHILDREN[-1]
        self.assertIs(spec.task_class, MissionRewardTask)
        for ok in (True, False):
            with self.subTest(ok=ok):
                calls = []
                rewards = _ChildTask("每日及每周奖励", calls)
                rewards.recheck_in_batch = True
                default_store().record_task_done(rewards, ok=ok)
                task, _ = self.make_task({MissionRewardTask: rewards}, (spec,), {"启用": True})
                with mock.patch.object(scheduler, "default_store") as schedule:
                    schedule.return_value.is_due.return_value = False
                    schedule.return_value.backoff_remaining_minutes.return_value = 3
                    self.assertTrue(task.run(RUN_MODE_INCOMPLETE))
                self.assertEqual([(rewards.name, True)] if ok else [], calls)

    def test_child_order_and_config_restoration_after_failure(self):
        for result, recovered in ((True, True), (False, True), (False, False)):
            with self.subTest(result=result, recovered=recovered):
                calls = []
                first = _ChildTask("first", calls, result)
                later = _ChildTask("later", calls)
                first.recover_daily_home = mock.Mock(return_value=recovered)
                configs = first.config, later.config
                task, _ = self.make_task(
                    {str: first, MapCollectionTask: later},
                    (DailyBatchChild("first", str), DailyBatchChild("later", MapCollectionTask)),
                    {"启用": True},
                )
                self.assertEqual(result, task.run())
                self.assertEqual(
                    [("first", True)] + ([("later", True)] if result else []), calls
                )
                self.assertEqual(int(result), first.recover_daily_home.call_count)
                if not result:
                    self.assertEqual("stopped", task.skip_reasons()["later"]["reason"])
                self.assertIs(configs[0], first.config)
                self.assertIs(configs[1], later.config)
                self.assertFalse(first.config["启用"])
                self.assertFalse(later.config["启用"])

    def test_exception_stops_the_batch_without_attempting_home_recovery(self):
        calls = []
        first = _ChildTask("first", calls)
        later = _ChildTask("later", calls)
        first.run = mock.Mock(side_effect=RuntimeError("failure"))
        first.recover_daily_home = mock.Mock(return_value=True)
        task, _ = self.make_task(
            {str: first, MapCollectionTask: later},
            (DailyBatchChild("first", str), DailyBatchChild("later", MapCollectionTask)),
            {"启用": True},
        )
        self.assertFalse(task.run())
        first.recover_daily_home.assert_not_called()
        self.assertEqual([], calls)
        self.assertEqual("first", task.info["失败"])
        self.assertEqual("stopped", task.skip_reasons()["later"]["reason"])

    def test_pvp_settlement_skips_in_both_modes_without_home_or_completion(self):
        for mode in (RUN_MODE_ALL, RUN_MODE_INCOMPLETE):
            for crosses_during_run in (False, True):
                with self.subTest(mode=mode, crosses=crosses_during_run):
                    pvp = object.__new__(PVPTask)
                    pvp.name = "镜中之战"
                    pvp.config = {}
                    pvp.info = {}
                    pvp.info_set = lambda key, value: pvp.info.__setitem__(key, value)
                    pvp.info_clear = pvp.info.clear
                    pvp.log_info = mock.Mock()
                    pvp.auto_return_main_home = mock.Mock(return_value=True)
                    opens = datetime(2026, 11, 2, 8, tzinfo=BEIJING_TZ).timestamp()

                    def run():
                        pvp.info.update({"状态": "PVP未执行", "PVP 结算休战": True})
                        return True

                    pvp.run = mock.Mock(side_effect=run)
                    later = _ChildTask(f"later-{mode}-{crosses_during_run}", [])
                    specs = (
                        DailyBatchChild("自动PVP", PVPTask),
                        DailyBatchChild("later", _ChildTask),
                    )
                    task, _ = self.make_task(
                        {PVPTask: pvp, _ChildTask: later}, specs, {"启用": True}
                    )
                    from src.tasks.run_history import default_store

                    previous = default_store().last_run(pvp.name)
                    with (
                        mock.patch(
                            "src.tasks.PVPTask.pvp_settlement_end_ts",
                            return_value=None if crosses_during_run else opens,
                        ),
                        mock.patch.object(scheduler, "default_store") as schedule,
                    ):
                        schedule.return_value.is_due.return_value = True
                        self.assertTrue(task.run(run_mode=mode))
                    if crosses_during_run:
                        pvp.run.assert_called_once()
                    else:
                        pvp.auto_return_main_home.assert_not_called()
                        pvp.run.assert_not_called()
                    self.assertEqual("自动PVP", task.info["跳过"])
                    self.assertEqual("later", task.info["完成"])
                    self.assertEqual("-", task.info["失败"])
                    self.assertEqual(
                        {"reason": "settlement", "minutes": None}, task.skip_reasons()["自动PVP"]
                    )
                    record = default_store().last_run(pvp.name)
                    if not crosses_during_run:
                        self.assertEqual(previous, record)
                    else:
                        # 休战跳过会留一条「已跳过」记录，但不算今日完成。
                        self.assertEqual(
                            (True, False, "赛季结算"),
                            (record["skipped"], record["ok"], record["status"]),
                        )
                        self.assertFalse(default_store().is_completed(pvp.name))

    def test_progress_is_published_after_each_child(self):
        class First:
            pass

        class Second:
            pass

        first = _ChildTask("first", [])
        second = _ChildTask("second", [])
        specs = (DailyBatchChild("第一项", First), DailyBatchChild("第二项", Second))
        task, _resets = self.make_task(
            {First: first, Second: second}, specs, {"启用": True, "第一项": True, "第二项": True}
        )
        observed = []
        original_run = second.run
        boundary = datetime(2026, 10, 7, 4, tzinfo=BEIJING_TZ).timestamp()

        def second_run():
            observed.append(task.info.get("完成"))
            self.assertEqual(boundary - 60, history.last_run("first")["finished"])
            self.assertEqual(60, history.last_run("first")["duration"])
            return original_run()

        second.run = second_run

        with tempfile.TemporaryDirectory() as directory:
            history = RunHistoryStore(f"{directory}/history.json")
            with (
                mock.patch("src.tasks.run_history.default_store", return_value=history),
                mock.patch.object(scheduler, "default_store"),
                mock.patch(
                    "src.tasks.DailyBatchTask.time.time",
                    side_effect=[boundary - 120, boundary - 60, boundary - 30, boundary + 60],
                ),
            ):
                self.assertTrue(DailyBatchTask.run(task))
            task.name = "一键完成日常"
            history.record_task_done(task, finished=boundary + 90)
            reloaded = RunHistoryStore(history.path)
            self.assertFalse(reloaded.is_completed_today("first", now=boundary + 90))
            self.assertTrue(reloaded.is_completed_today("second", now=boundary + 90))
        self.assertEqual(["第一项"], observed)
        self.assertEqual("第一项、第二项", task.info.get("完成"))

    def test_cancellation_preserves_finished_children_and_stops_the_batch(self):
        for boundary in ("finish_gameplay_at_home", "run"):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as directory:
                classes = [type(name, (), {}) for name in ("First", "Cancelled", "Later")]
                calls = []
                children = [_ChildTask(name, calls) for name in ("first", "cancelled", "later")]
                cancelled = children[1]
                original_config = cancelled.config
                setattr(cancelled, boundary, mock.Mock(side_effect=TaskDisabledException))
                specs = tuple(
                    DailyBatchChild(child.name, cls) for cls, child in zip(classes, children)
                )
                task, resets = self.make_task(dict(zip(classes, children)), specs, {"启用": True})
                task._maybe_shutdown_after_daily = mock.Mock()
                history = RunHistoryStore(f"{directory}/history.json")
                with (
                    mock.patch("src.tasks.run_history.default_store", return_value=history),
                    mock.patch.object(scheduler, "default_store"),
                ):
                    with self.assertRaises(TaskDisabledException):
                        DailyBatchTask.run(task)
                expected = [("first", True)]
                if boundary == "finish_gameplay_at_home":
                    expected.append(("cancelled", True))
                self.assertEqual(expected, calls)
                self.assertIs(original_config, cancelled.config)
                self.assertEqual(2, len(resets))
                self.assertTrue(RunHistoryStore(history.path).last_run("first")["ok"])
                if boundary == "finish_gameplay_at_home":
                    self.assertTrue(history.last_run("cancelled")["ok"])
                else:
                    self.assertIsNone(history.last_run("cancelled"))
                self.assertIsNone(history.last_run("later"))
                task._maybe_shutdown_after_daily.assert_not_called()

    def test_collection_batch_respects_refresh_cycles_and_schedules_its_result(self):
        from src.tasks.auto_scheduler import _any_batch_child_due
        from src.tasks.run_history import day_start_ts, week_start_ts

        for period, day, hour, should_run, result_period, next_day in (
            ("今日", 17, 7, False, "今日", 17),
            ("今日", 17, 8, True, "今日", 18),
            ("今日", 17, 8, True, "本周", 19),
            ("本周", 17, 8, False, "本周", 19),
            ("本周", 19, 8, True, "今日", 20),
        ):
            with (
                self.subTest(period=period, day=day, hour=hour, result=result_period),
                tempfile.TemporaryDirectory() as directory,
            ):
                now = datetime(2026, 10, day, hour, tzinfo=BEIJING_TZ).timestamp()
                previous = datetime(2026, 10, 16, 23, tzinfo=BEIJING_TZ).timestamp()
                history = RunHistoryStore(f"{directory}/history.json")
                schedule = scheduler.TaskScheduleStore(f"{directory}/schedule.json")
                calls = []
                child = _ChildTask("每周跑图", calls)

                def completion_info(period, stamp):
                    anchor = week_start_ts if period == "本周" else day_start_ts
                    cycle = datetime.fromtimestamp(anchor(stamp, refresh_hour=8), BEIJING_TZ)
                    return {
                        "状态": "跑图完成。",
                        "跑图完成范围": period,
                        "跑图周期": cycle.date().isoformat(),
                    }

                child.info = completion_info(period, previous)
                history.record_task_done(child, finished=previous, ok=True)
                child.info = completion_info(result_period, now)
                task, _ = self.make_task(
                    {MapCollectionTask: child},
                    (DailyBatchChild("跑图", MapCollectionTask),),
                    {"启用": True, "跑图": True, "完成日常后自动关机": True},
                )
                with (
                    mock.patch("time.time", return_value=now),
                    mock.patch("src.tasks.run_history.default_store", return_value=history),
                    mock.patch.object(scheduler, "default_store", return_value=schedule),
                    mock.patch("src.tasks.DailyBatchTask._schedule_system_shutdown") as shutdown,
                ):
                    self.assertEqual(
                        should_run,
                        _any_batch_child_due(task, task.executor, history, schedule, now=now),
                    )
                    self.assertTrue(task.run(RUN_MODE_INCOMPLETE))
                    self.assertEqual(should_run, bool(calls))
                    self.assertEqual("跑图", task.info["完成" if should_run else "跳过"])
                    shutdown.assert_called_once_with(SHUTDOWN_COUNTDOWN_SECONDS)
                    if should_run:
                        expected = datetime(2026, 10, next_day, 8, tzinfo=BEIJING_TZ).timestamp()
                        self.assertEqual(expected, schedule.next_run(child.name))

    def test_skip_reasons_say_why_each_child_was_skipped(self):
        calls = []
        children = {}
        specs = []
        for key, name in (
            ("不参与", "off"), ("已完成", "done"), ("退避中", "快速狩猎"),
            ("失败", "failing"), ("之后", "later"),
        ):
            kind = type(name, (), {})
            children[kind] = _ChildTask(name, calls, result=name != "failing")
            specs.append(DailyBatchChild(key, kind))
        task, _ = self.make_task(children, tuple(specs), {"启用": True, "不参与": False})
        self.assertEqual({}, task.skip_reasons())
        history = run_history.default_store()
        schedule_store = scheduler.default_store()
        done = children[specs[1].task_class]
        history.record_task_done(done, ok=True)
        schedule_store.delay_after_run("快速狩猎", ok=False)
        self.assertFalse(DailyBatchTask.run(task, RUN_MODE_INCOMPLETE))
        reasons = task.skip_reasons()
        self.assertEqual(
            {"不参与": "off", "已完成": "done", "退避中": "not_due", "之后": "stopped"},
            {key: value["reason"] for key, value in reasons.items()},
        )
        self.assertGreater(reasons["退避中"]["minutes"], 0)
        self.assertIsNone(reasons["已完成"]["minutes"])
        self.assertEqual([("failing", True)], calls)

        # The next run starts from a clean slate, and callers get copies.
        reasons["之后"]["reason"] = "changed"
        task.config["不参与"] = True
        task.config["失败"] = False
        schedule_store.mark_due_now("快速狩猎", now=time.time() - 3600)
        self.assertTrue(DailyBatchTask.run(task, RUN_MODE_ALL))
        self.assertEqual(
            {"失败": "off"},
            {key: value["reason"] for key, value in task.skip_reasons().items()},
        )

    def test_cocktail_skip_remains_incomplete_and_can_run_again_today(self):
        self.enterContext(mock.patch.object(scheduler, "pvp_settlement_end_ts", return_value=None))
        calls = []
        child = _ChildTask("镜中之战", calls)
        child._skip_weekly_settlement = lambda: False
        child.background_pvp_pending = lambda: False
        child.recover_daily_home = lambda: True
        child.info = {"PVP 跳过原因": "免费鲜血鸡尾酒已耗尽", "PVP 鸡尾酒耗尽": True}
        task, _ = self.make_task({PVPTask: child}, (DailyBatchChild(child.name, PVPTask),),
                                 {"启用": True, child.name: True, "完成日常后自动关机": True})
        with mock.patch("src.tasks.DailyBatchTask._schedule_system_shutdown") as shutdown:
            for _ in range(2):
                self.assertTrue(task.run(RUN_MODE_INCOMPLETE))
                self.assertEqual("cocktail", task.skip_reasons()[child.name]["reason"])
                self.assertFalse(run_history.default_store().is_completed(child.name))
            self.assertEqual(2, shutdown.call_count)
        self.assertEqual(2, len(calls))

        # 跳过留在运行记录里（界面显示已跳过），但仍不算今日完成。
        record = run_history.default_store().last_run(child.name)
        self.assertEqual(
            (True, False, "免费鲜血鸡尾酒已耗尽"),
            (record["skipped"], record["ok"], record["status"]),
        )
        self.assertFalse(run_history.default_store().is_completed(child.name))

        run_history.record_finished_task(child, True)
        self.assertIsNone(scheduler.default_store().next_run(child.name))

    def test_login_defers_and_reenqueues_the_batch_once(self):
        from src.tasks.trigger.AutoLoginTask import AutoLoginTask

        login = SimpleNamespace(login_pending=True)
        task, _ = self.make_task({AutoLoginTask: login}, (), {"启用": True})
        task._enabled = True
        self.assertTrue(defer_until_login(task))
        self.assertTrue(task._start_after_login)
        self.assertIn("等待自动登录", task.info["状态"])
        task._enabled = False
        task._executor.onetime_tasks = [task]
        task._executor.enqueue_onetime_task = mock.Mock(return_value=True)
        self.assertTrue(release_after_login(task.executor))
        self.assertTrue(task._enabled)
        self.assertFalse(task._start_after_login)
        task._enabled = False
        self.assertFalse(release_after_login(task.executor))
        task.executor.enqueue_onetime_task.assert_called_once_with(task)

    def test_shutdown_requires_every_enabled_child_to_complete(self):
        for case, ok, attempts, announced in (
            ("complete", True, 1, True),
            ("boundary", True, 1, True),
            ("backoff", True, 0, False),
            ("disabled", True, 0, False),
            ("failure", False, 0, False),
            ("rejected", True, 1, False),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                calls = []
                child = _ChildTask("快速狩猎", calls, result=case != "failure")
                task, _ = self.make_task(
                    {str: child},
                    (DailyBatchChild("hunt", str), DailyBatchChild("off", int)),
                    {"启用": True, "off": False, "完成日常后自动关机": case != "disabled"},
                )
                task.log_error = mock.Mock()
                history = RunHistoryStore(f"{directory}/history")
                schedule = scheduler.TaskScheduleStore(f"{directory}/schedule")
                if case == "boundary":
                    history.is_completed = mock.Mock(side_effect=[True, False])
                if case == "backoff":
                    schedule.delay_after_run(child.name, ok=False)
                with (
                    mock.patch("src.tasks.run_history.default_store", return_value=history),
                    mock.patch.object(scheduler, "default_store", return_value=schedule),
                    mock.patch(
                        "src.tasks.DailyBatchTask._schedule_system_shutdown",
                        return_value=case != "rejected",
                    ) as shutdown,
                ):
                    self.assertEqual(ok, task.run(RUN_MODE_INCOMPLETE))
                self.assertEqual(
                    [mock.call(SHUTDOWN_COUNTDOWN_SECONDS)] * attempts, shutdown.call_args_list
                )
                self.assertEqual(announced, "自动关机" in task.info["状态"])
                self.assertEqual(case == "rejected", task.log_error.called if ok else False)
                self.assertEqual(
                    [] if case in {"boundary", "backoff"} else [(child.name, True)], calls
                )

    def test_schedule_system_shutdown_uses_system32_and_reports_exit_code(self):
        from src.tasks.DailyBatchTask import _schedule_system_shutdown

        for returncode, expected in ((0, True), (5, False)):
            with self.subTest(returncode=returncode):
                completed = SimpleNamespace(returncode=returncode)
                with (
                    mock.patch(
                        "src.tasks.DailyBatchTask.subprocess.run", return_value=completed
                    ) as run,
                    mock.patch.dict("os.environ", {"SystemRoot": r"C:\Windows"}),
                ):
                    self.assertEqual(
                        expected, _schedule_system_shutdown(SHUTDOWN_COUNTDOWN_SECONDS)
                    )
                command = run.call_args.args[0]
                # 绝对路径调用 System32 的 shutdown.exe，防止安装目录同名顶替。
                self.assertEqual(r"C:\Windows\System32\shutdown.exe", command[0])
                self.assertEqual(["/s", "/t", "60"], command[1:])
                self.assertTrue(run.call_args.kwargs["capture_output"])


if __name__ == "__main__":
    unittest.main()
