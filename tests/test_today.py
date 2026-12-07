import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.tasks.DailyBatchTask import (
    DailyBatchChild,
)
from src.tasks.run_history import (
    BEIJING_TZ,
    RECENT_LIMIT,
    RunHistoryStore,
    activity_record_cycle,
    task_day_start_ts,
)
from src.tasks.today import batch_items, refresh_times

NOW = datetime(2026, 10, 22, 10, 0, tzinfo=BEIJING_TZ).timestamp()


class _Daily:
    pass


class _Hunt:
    pass


class _Collection:
    pass


def _child(name):
    return SimpleNamespace(name=name, config={"启用": True, "选项": 1}, start_time=0, info={})


def _record(store, task, finished, status="完成。", **info):
    task.info = {"状态": status, **info}
    store.record_task_done(task, finished=finished, started=finished - 60)


def _batch_executor(config=None):
    children = {
        _Daily: _child("公会、小屋、酒馆"),
        _Hunt: _child("快速狩猎"),
        _Collection: _child("每周跑图"),
    }
    batch = SimpleNamespace(
        name="一键完成日常",
        config={"启用": True, "日常": True, "狩猎": True, "跑图": True, **(config or {})},
        child_tasks=(
            DailyBatchChild("日常", _Daily),
            DailyBatchChild("狩猎", _Hunt),
            DailyBatchChild("跑图", _Collection),
        ),
        skip_reasons=lambda: {"狩猎": {"reason": "not_due", "minutes": 25}},
    )
    executor = SimpleNamespace(
        onetime_tasks=[batch, *children.values()],
        get_task_by_class=children.get,
    )
    return executor, children


class TodaySummaryTest(unittest.TestCase):
    def test_running_daily_task_takes_precedence_over_previous_failure(self):
        from src.ui.segment_bar import daily_states

        current = _child("每日活动")
        item = dict(key="每日活动", name="每日活动", enabled=True, done=False,
                    last=dict(finished=NOW, ok=False, status="上次读取失败"))
        summary = dict(items=[item], skipped={})
        batch = SimpleNamespace(start_time=0, info={"当前子任务": "每日活动"})
        with patch("src.ui.segment_bar.task_day_start_ts", return_value=NOW-60):
            self.assertEqual(("执行中", "accent", ""),
                             daily_states(summary, current, batch)["每日活动"])
            self.assertEqual(("执行中", "accent", ""),
                             daily_states(summary, batch, batch)["每日活动"])
            self.assertEqual(("失败", "danger", "上次读取失败"),
                             daily_states(summary, None, batch)["每日活动"])
        with patch("src.ui.segment_bar.task_day_start_ts", return_value=NOW+60):
            self.assertEqual(("待执行", "neutral", ""),
                             daily_states(summary, None, batch)["每日活动"])

    def test_activity_completion_and_legacy_evidence_use_the_eight_am_cycle(self):
        task = _child("每日活动")
        before = datetime(2026, 12, 6, 7, 59, tzinfo=BEIJING_TZ).timestamp()
        after = before + 120
        cycle = task_day_start_ts(task.name, before)
        _record(self.store, task, before, 活动周期=cycle, 日常周期=cycle)
        self.assertTrue(self.store.is_completed_today(task.name, now=before))
        self.assertFalse(self.store.is_completed_today(task.name, now=after))
        legacy_anchor = datetime(2026, 12, 6, 4, tzinfo=BEIJING_TZ).timestamp()
        legacy = dict(scope=str(legacy_anchor), time=before, state="done",
                      evidence=dict(mode="挑战战斗", before=5, amount=5))
        self.assertEqual(cycle, activity_record_cycle(legacy))
        legacy["time"] = after
        self.assertEqual(task_day_start_ts(task.name, after), activity_record_cycle(legacy))
        self.store.save_stage("ActivityDailyTask", "活动普通推关", "pending", str(cycle), {})
        self.assertFalse(self.store.is_completed_today(task.name, now=before))

        # A legacy verified quick battle omitted after; partial advancement must not pass.
        with tempfile.TemporaryDirectory() as directory:
            store = RunHistoryStore(f"{directory}/legacy.json")
            _record(store, task, before, 日常周期=legacy_anchor)
            store.save_stage("ActivityDailyTask", "活动快速战斗", "done", str(cycle),
                             dict(mode="挑战战斗", before=5, amount=5))
            self.assertTrue(store.is_completed_today(task.name, now=before))
            store.save_stage("ActivityDailyTask", "活动快速战斗", "done", str(cycle),
                             dict(mode="普通战斗", before=5, amount=5, after=4,
                                  partial=True, advance=True))
            self.assertFalse(store.is_completed_today(task.name, now=before))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = RunHistoryStore(f"{directory.name}/history.json")

    def test_children_in_run_order_with_participation_and_last_run(self):
        executor, children = _batch_executor({"狩猎": False})
        _record(self.store, children[_Daily], NOW - 600)
        _record(self.store, children[_Hunt], NOW - 86400, status="快速狩猎中止。")

        items = batch_items(executor, self.store, NOW)

        self.assertEqual(["公会、小屋、酒馆", "快速狩猎", "每周跑图"], [i["name"] for i in items])
        self.assertEqual(["日常", "狩猎", "跑图"], [i["key"] for i in items])
        self.assertEqual([True, False, True], [i["enabled"] for i in items])
        self.assertEqual([True, False, False], [i["done"] for i in items])
        self.assertEqual(["today", None, None], [i["completion"] for i in items])
        self.assertEqual([False, False, True], [i["weekly"] for i in items])
        self.assertEqual(
            {"finished": NOW - 600, "duration": 60, "ok": True, "status": "完成。"},
            items[0]["last"],
        )
        self.assertFalse(items[1]["last"]["ok"])
        self.assertNotIn("skipped", items[1]["last"])
        self.assertIsNone(items[2]["last"])

        def beijing(ts):
            return datetime.fromtimestamp(ts, tz=BEIJING_TZ).strftime("%m-%d %H:%M %a")

        self.assertEqual(
            {
                "daily": "10-23 04:00 Fri",
                "collection_quota": "10-23 08:00 Fri",
                "collection_week": "10-26 08:00 Mon",
            },
            {key: beijing(value) for key, value in refresh_times(NOW).items()},
        )

    def test_skipped_run_keeps_previous_completion_and_exposes_reason(self):
        executor, children = _batch_executor()
        task = children[_Daily]
        task.name = "镜中之战"
        _record(self.store, task, NOW - 600)
        _record(self.store, task, NOW - 300, **{"PVP 跳过原因": "免费鲜血鸡尾酒已用尽"})

        item = batch_items(executor, self.store, NOW)[0]

        self.assertTrue(item["done"])
        self.assertEqual("today", item["completion"])
        self.assertEqual(
            {
                "finished": NOW - 300,
                "duration": 60,
                "ok": False,
                "status": "免费鲜血鸡尾酒已用尽",
                "skipped": True,
            },
            item["last"],
        )

    def test_settlement_and_followup_expose_per_substep_status_and_evidence(self):
        class DailySettlementTask:
            pass

        class PVPTask:
            pass

        settle = _child("每日结算")
        settle.config = {
            "启用": True,
            "每日结算米饭策略": "双倍图优先",
            "每日结算圣石目标": "数量最少的属性",
        }
        pvp = _child("镜中之战")
        _record(self.store, settle, NOW - 600, status="每日结算完成。")
        self.store.save_stage(
            "DailySettlementTask",
            "每日结算资源提交",
            "done",
            scope=str(datetime(2026, 10, 22, 4, 0, tzinfo=BEIJING_TZ).timestamp()),
            evidence={
                "before": [180, 60],
                "after": [0, 0],
                "rows": {"狩猎场": 1, "哥布林遗迹": 29, "史莱姆王国": 0, "圣石洞穴": 10},
                "cave": ["光明洞穴", "极难"],
                "phase": "verified",
            },
        )
        _record(self.store, pvp, NOW - 300, status="镜中之战失败：40倍开战按钮未确认。")

        batch = SimpleNamespace(
            name="一键完成日常",
            config={"启用": True, "每日结算": True},
            child_tasks=(
                DailyBatchChild(
                    "每日结算",
                    DailySettlementTask,
                    follow_up=DailyBatchChild("镜中之战", PVPTask),
                ),
            ),
            skip_reasons=lambda: {},
        )
        tasks = {DailySettlementTask: settle, PVPTask: pvp}
        executor = SimpleNamespace(
            onetime_tasks=[batch, settle, pvp],
            get_task_by_class=tasks.get,
        )

        item, = batch_items(executor, self.store, NOW)
        self.assertFalse(item["done"])
        steps = {step["id"]: step for step in item["substeps"]}
        self.assertEqual(
            ["rice", "torch", "one_click", "follow_up"],
            [s["id"] for s in item["substeps"]],
        )
        self.assertEqual("done", steps["rice"]["state"])
        self.assertIn("哥布林遗迹 29次", steps["rice"]["detail"])
        self.assertIn("180→0", steps["rice"]["detail"])
        self.assertFalse(steps["rice"]["will_run"])
        self.assertEqual("done", steps["torch"]["state"])
        self.assertIn("光明洞穴·极难 10次", steps["torch"]["detail"])
        self.assertIn("60→0", steps["torch"]["detail"])
        self.assertEqual("done", steps["one_click"]["state"])
        self.assertEqual("已核账", steps["one_click"]["detail"])
        self.assertEqual("failed", steps["follow_up"]["state"])
        self.assertTrue(steps["follow_up"]["will_run"])
        self.assertEqual("镜中之战", steps["follow_up"]["task_name"])
        self.assertIn("40倍开战按钮未确认", steps["follow_up"]["detail"])

        with tempfile.TemporaryDirectory() as directory:
            fresh = RunHistoryStore(str(Path(directory) / "history.json"))
            fresh.save_stage("DailySettlementTask", "每日结算资源提交", "done",
                             scope=str(task_day_start_ts("每日结算", NOW)),
                             evidence={"phase": "not_executed"})
            item, = batch_items(executor, fresh, NOW)
            for step in item["substeps"][:3]:
                self.assertEqual("pending", step["state"])
                self.assertTrue(step["will_run"])


class RecentRunsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "history.json")

    def test_newest_first_per_task_and_bounded(self):
        store = RunHistoryStore(str(self.path))
        hunt, gacha = _child("快速狩猎"), _child("白嫖抽抽乐")
        _record(store, hunt, NOW - 300)
        _record(store, gacha, NOW - 200)
        _record(store, hunt, NOW - 100, status="快速狩猎中止。", Error="未找到目标", 失败="狩猎")

        runs = store.recent_runs("快速狩猎")
        self.assertEqual([NOW - 100, NOW - 300], [run["finished"] for run in runs])
        self.assertEqual([False, True], [run["ok"] for run in runs])
        self.assertEqual("快速狩猎中止。", runs[0]["status"])
        self.assertEqual(NOW - 160, runs[0]["started"])
        self.assertEqual(60, runs[0]["duration"])
        self.assertEqual({"Error": "未找到目标", "失败": "狩猎"}, runs[0]["details"])
        self.assertEqual(
            runs[0]["details"], RunHistoryStore(str(self.path)).recent_runs()[0]["details"]
        )
        newest = store.recent_runs(limit=2)
        self.assertEqual(["快速狩猎", "白嫖抽抽乐"], [run["task"] for run in newest])
        runs[0]["status"] = "changed"
        self.assertEqual("快速狩猎中止。", store.recent_runs("快速狩猎")[0]["status"])

        for index in range(RECENT_LIMIT + 5):
            _record(store, gacha, NOW + index)
        reloaded = RunHistoryStore(str(self.path))
        self.assertEqual(RECENT_LIMIT, len(reloaded.recent_runs(limit=RECENT_LIMIT * 2)))
        self.assertEqual([], reloaded.recent_runs("快速狩猎"))
        self.assertEqual(NOW + RECENT_LIMIT + 4, reloaded.recent_runs()[0]["finished"])
