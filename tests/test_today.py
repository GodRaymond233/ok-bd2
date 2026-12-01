import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from src.tasks.DailyBatchTask import (
    DailyBatchChild,
)
from src.tasks.run_history import (
    BEIJING_TZ,
    RECENT_LIMIT,
    RunHistoryStore,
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
