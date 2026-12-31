"""Persisted per-task run records backing the quest-style UI metadata.

The task cards and the daily board banner need "上次完成 · 今天 09:12" style
information, which the framework does not track.  This module records the most
recent finished run of every one-time task into a small JSON file and derives
"completed today / this week" from the game's Beijing-time refresh anchors
(daily tasks 04:00; collection quotas daily 08:00 and resources Monday 08:00).

Batch tasks (一键完成日常) record their children immediately after each run,
using each child's actual timestamps.  Finishing the batch only records the
batch itself, so a run crossing the daily refresh cannot move earlier child
completions into the new game day.

The same file also keeps the most recent runs of all tasks (``recent``) for the
desktop client's run lists.  The key is optional and outside the versioned
``tasks``/``stages`` data: versions that predate it load the file unchanged and
drop the list the next time they save.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import time
from datetime import timedelta

from ok import Logger
from ok.util.file import get_relative_path, read_json_file, write_json_file

from src.tasks.BaseBD2Task import task_info_snapshot
from src.tasks.paid_shop_vision import (
    PAID_SHOP_FREE_PACK_NAME,
    PAID_SHOP_FREE_PACK_OWNER,
    PAID_SHOP_SKIP_KEY,
)
from src.utils.activity_screen import ACTIVITY_DAILY_NAME
from src.utils.beijing_time import (
    ACTIVITY_REFRESH_HOUR,
    COLLECTION_REFRESH_HOUR,
    DAILY_REFRESH_HOUR,
    PAID_SHOP_REFRESH_HOUR,
    day_start_ts,
    to_beijing_datetime,
    week_start_ts,
)
from src.utils.beijing_time import (
    BEIJING_TZ as BEIJING_TZ,
)

logger = Logger.get_logger(__name__)

STORE_VERSION = 1
RETIRED_STAGE_LIMIT = 64
DEFAULT_FILE = ("configs", "task_run_history.json")
RECENT_LIMIT = 300
SECONDS_PER_DAY = 86400
RECENT_DETAIL_CHAR_LIMIT = 4000

# Status texts containing any of these markers never count as a completion.
# Match explicit failure/safety wording instead of the bare ``停止`` token:
# some successful bounded tasks mention that they stopped after reaching their
# configured round limit.
_FAILURE_MARKERS = (
    "中止",
    "失败",
    "已停止",
    "安全停止",
    "停止点击",
    "停止后续",
    "未执行",
    "未完成",
    "无法判断",
)

# The 失败 field uses list strings, joined stage names, or empty placeholders.
_NO_FAILURE_VALUES = frozenset({"", "-", "0", "无", "[]", "none", "false"})


def _to_beijing(ts: float):
    return to_beijing_datetime(ts)


def pvp_settlement_end_ts(now: float | None = None) -> float | None:
    """Weekly PVP closure: Sunday 23:00 inclusive to Monday 08:00 exclusive, UTC+8."""
    moment = _to_beijing(time.time() if now is None else now)
    if moment.weekday() == 6 and moment.hour >= 23:
        moment += timedelta(days=1)
    elif moment.weekday() != 0 or moment.hour >= 8:
        return None
    return moment.replace(hour=8, minute=0, second=0, microsecond=0).timestamp()


_TASK_REFRESH_HOURS = {
    ACTIVITY_DAILY_NAME: ACTIVITY_REFRESH_HOUR,
    PAID_SHOP_FREE_PACK_NAME: PAID_SHOP_REFRESH_HOUR,
}


def task_day_start_ts(task_name: str, now: float | None = None) -> float:
    return day_start_ts(now, refresh_hour=_TASK_REFRESH_HOURS.get(task_name, DAILY_REFRESH_HOUR))


def activity_record_cycle(record: dict) -> float | None:
    """Interpret legacy 04:00 records using their submission time, not their anchor."""
    try:
        scope = float(record["scope"])
        if scope == day_start_ts(scope, refresh_hour=ACTIVITY_REFRESH_HOUR):
            return scope
        if scope != day_start_ts(scope):
            return None
        submitted = record.get("evidence", {}).get("submitted_at", record.get("time"))
        if submitted is None or not scope <= float(submitted) < scope + SECONDS_PER_DAY:
            return None
        return task_day_start_ts(ACTIVITY_DAILY_NAME, float(submitted))
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None


def _is_successful_run(info: dict) -> bool:
    # An empty snapshot is a concurrent-copy failure/unknown state, not proof
    # that a task completed.  Treating it as success suppresses retries for the
    # whole refresh window.
    if not info or info.get("Error"):
        return False
    status = str(info.get("状态", ""))
    if any(marker in status for marker in _FAILURE_MARKERS):
        return False
    # Several tasks return False with a status text that carries no failure
    # marker (e.g. DailyTask's "公会、小屋、酒馆结束。"), so the structured
    # 失败/结果 keys must be consulted too, or failed runs get recorded as
    # completions and the scheduler skips them for the whole day.
    failure = str(info.get("失败", "")).strip()
    if failure and failure.casefold() not in _NO_FAILURE_VALUES:
        return False
    result = str(info.get("结果", ""))
    return not any(marker in result for marker in _FAILURE_MARKERS)


def is_successful_run(info: dict) -> bool:
    """Public wrapper so the scheduler can reuse the same success rule."""
    return _is_successful_run(info)


def run_state(task, info=None) -> str:
    """The result state of a task's current or last run: run, pause, done, warn, abort or fail.

    Shared by the Qt run panel and the desktop client. Pass the caller's info snapshot
    when it already has one.
    """
    if info is None:
        info = task_info_snapshot(task)
    if getattr(task, "enabled", False):
        return "pause" if getattr(task, "paused", False) else "run"
    current_run = (id(task), getattr(task, "start_time", 0))
    if getattr(task, "_bd2_stopped_run", None) == current_run:
        return "abort"
    status = str(info.get("状态", ""))
    if "中止" in status:
        return "abort"
    if "存在问题" in status and not info.get("Error"):
        return "warn"
    if not info:
        return "done"
    if not is_successful_run(info):
        return "fail"
    return "done"


class RunHistoryStore:
    """JSON-backed ``task name -> last finished run`` records."""

    def __init__(self, path: str | None = None):
        self.path = path or get_relative_path(*DEFAULT_FILE)
        self._lock = threading.RLock()
        self._records: dict[str, dict] = {}
        self._stages: dict[str, dict] = {}
        self._recent: list[dict] = []
        self._retired_stages: list[dict] = []
        self._stage_error = False
        self._load()

    def _load(self) -> None:
        data = read_json_file(self.path)
        if not isinstance(data, dict):
            self._stage_error = os.path.exists(self.path)
            if data is not None:
                logger.warning(f"run history file is not a dict, reset: {self.path}")
            self._records = {}
            return
        records = data.get("tasks")
        if data.get("version") != STORE_VERSION or not isinstance(records, dict):
            self._stage_error = True
            self._records = {}
            return
        self._records = {
            str(name): record
            for name, record in records.items()
            if isinstance(record, dict) and isinstance(record.get("finished"), (int, float))
        }
        stages = data.get("stages", {})
        self._stage_error = not isinstance(stages, dict)
        self._stages = stages if isinstance(stages, dict) else {}
        recent = data.get("recent")
        self._recent = [
            run
            for run in (recent if isinstance(recent, list) else [])
            if isinstance(run, dict)
            and isinstance(run.get("task"), str)
            and isinstance(run.get("finished"), (int, float))
        ][-RECENT_LIMIT:]
        retired = data.get("retired_stages", [])
        if not isinstance(retired, list):
            self._stage_error = True
        else:
            self._retired_stages = retired[-RETIRED_STAGE_LIMIT:]

    def _save(self) -> bool:
        if self._stage_error:
            logger.error("任务记录损坏，保留原文件供核对")
            return False
        temporary = None
        try:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
            os.close(descriptor)
            if write_json_file(
                temporary,
                {
                    "version": STORE_VERSION,
                    "tasks": self._records,
                    "stages": self._stages,
                    "recent": self._recent,
                    "retired_stages": self._retired_stages,
                },
            ) is False:
                raise OSError("运行记录写入失败")
            with open(temporary, "rb+") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            return True
        except Exception as exc:  # never let UI metadata break task execution
            logger.error(f"save run history failed: {exc}")
            return False
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def stage(self, owner: str, step: str) -> dict:
        """Read durable work evidence; unknown storage must never authorize spending.

        @param owner Task owner identifier (typically the task class name).
        @param step Stage step key within the owner namespace.
        @returns Deep copy of the stage record dict, or empty dict when absent.
        @raises RuntimeError If the stage store or target record is corrupt/invalid.
        """
        with self._lock:
            if self._stage_error:
                raise RuntimeError("任务阶段记录损坏，停止消费，请先核对运行记录")
            group = self._stages.get(owner, {})
            if not isinstance(group, dict):
                raise RuntimeError("任务阶段分组损坏，停止消费")
            value = group.get(step, {})
            if not isinstance(value, dict) or (
                value and (value.get("state") not in {"done", "pending", "deferred"}
                           or not isinstance(value.get("scope"), str)
                           or not isinstance(value.get("evidence"), dict))
            ):
                raise RuntimeError("任务阶段状态无效，停止消费")
            return copy.deepcopy(value)

    def save_stage(self, owner: str, step: str, state: str, scope: str, evidence=None) -> None:
        """Atomically persist a durable stage state record.

        @param owner Task owner identifier.
        @param step Stage step key.
        @param state One of ``done``, ``pending``, or ``deferred``.
        @param scope Cycle/config scope string governing completion validity.
        @param evidence Optional JSON-serializable evidence payload.
        @returns None.
        @raises ValueError If ``state`` is not an allowed stage state.
        @raises RuntimeError If reading the current store or saving fails.
        """
        if state not in {"done", "pending", "deferred"}:
            raise ValueError(state)
        with self._lock:
            self.stage(owner, step)
            previous = copy.deepcopy(self._stages)
            self._stages.setdefault(owner, {})[step] = {
                "state": state, "scope": scope, "time": time.time(),
                "evidence": evidence or {},
            }
            if not self._save():
                self._stages = previous
                raise RuntimeError("任务阶段记录保存失败，停止消费")

    def pending_stages(self, owner: str, prefix: str) -> dict[str, dict]:
        with self._lock:
            self.stage(owner, "")
            return {key: self.stage(owner, key) for key in self._stages.get(owner, {})
                    if key.startswith(prefix) and self.stage(owner, key).get("state") == "pending"}

    def retire_stages(self, owner: str, expected: dict[str, dict], reason: str) -> None:
        """Atomically retain unresolved evidence and remove only unchanged pending records.

        @param owner Task owner identifier.
        @param expected Snapshot mapping of step keys to pending records to retire.
        @param reason Human-readable archival reason recorded alongside retired items.
        @returns None.
        @raises RuntimeError If any target record changed or saving fails.
        """
        if not expected:
            return
        with self._lock:
            for step, record in expected.items():
                if record.get("state") != "pending" or self.stage(owner, step) != record:
                    raise RuntimeError("待归档的任务记录已变化，停止消费")
            previous = copy.deepcopy(self._stages)
            retired = self._retired_stages
            self._retired_stages = (retired + [
                {"owner": owner, "step": step, "record": copy.deepcopy(record),
                 "reason": reason, "retired_at": time.time()}
                for step, record in expected.items()
            ])[-RETIRED_STAGE_LIMIT:]
            for step in expected:
                del self._stages[owner][step]
            if not self._save():
                self._stages, self._retired_stages = previous, retired
                raise RuntimeError("任务记录归档失败，停止消费")

    def last_run(self, task_name: str) -> dict | None:
        with self._lock:
            return self._records.get(task_name)

    def recent_runs(self, task_name: str | None = None, limit: int = 20) -> list[dict]:
        """Finished runs, newest first, of one task or of all tasks."""
        with self._lock:
            runs = [
                copy.deepcopy(run)
                for run in reversed(self._recent)
                if task_name is None or run["task"] == task_name
            ]
        return runs[: max(0, limit)]

    def is_completed_today(self, task_name: str, now: float | None = None,
                           *, scope: str | None = None) -> bool:
        """Check whether a task finished within its current daily refresh cycle.

        @param task_name Task display name.
        @param now Optional epoch timestamp override.
        @param scope Optional configuration scope required to match completion.
        @returns True if the task counts as completed for today's cycle.
        """
        record = self.last_run(task_name)
        if not record or (scope is not None and record.get("completion_scope", scope) != scope):
            return False
        completed = record.get("completed", record["finished"] if record.get("ok") else 0)
        if task_name == "每周跑图":
            anchor = day_start_ts(now, refresh_hour=COLLECTION_REFRESH_HOUR)
            return bool(
                record.get("collection_period") == "daily" and completed
                and record.get("collection_cycle") == _to_beijing(anchor).date().isoformat()
            )
        cycle = record.get("daily_cycle")
        if task_name == ACTIVITY_DAILY_NAME:
            anchor = task_day_start_ts(task_name, now)
            if self.pending_stages("ActivityDailyTask", ""):
                return False
            stages = [self.stage("ActivityDailyTask", key)
                      for key in ("活动快速战斗", "活动普通推关")]
            if any(s.get("time", 0) >= completed and activity_record_cycle(s) == anchor and (
                s.get("state") == "deferred" or s.get("evidence", {}).get("partial")
            ) for s in stages):
                return False
            activity_cycle = record.get("activity_cycle")
            if activity_cycle is not None:
                return bool(completed and activity_cycle == anchor)
            stage = self.stage("ActivityDailyTask", "活动快速战斗")
            evidence = stage.get("evidence", {})
            return bool(
                completed and stage.get("state") == "done"
                and activity_record_cycle(stage) == anchor and not evidence.get("partial")
                and not evidence.get("advance")
                and evidence.get("before") == evidence.get("amount")
                and type(evidence.get("amount")) is int and evidence["amount"] > 0
            )
        if task_name == PAID_SHOP_FREE_PACK_NAME and self.pending_stages(
            PAID_SHOP_FREE_PACK_OWNER, ""
        ):
            return False
        anchor = task_day_start_ts(task_name, now)
        return bool(completed and (
            cycle == anchor if cycle is not None else completed >= anchor
        ))

    def is_completed_this_week(
        self,
        task_name: str,
        now: float | None = None,
        *,
        scope: str | None = None,
    ) -> bool:
        """Check whether a task finished within its current weekly refresh cycle.

        @param task_name Task display name.
        @param now Optional epoch timestamp override.
        @param scope Optional configuration scope required to match completion.
        @returns True if the task counts as completed for this week's cycle.
        """
        record = self.last_run(task_name)
        if not record or (scope is not None and record.get("completion_scope", scope) != scope):
            return False
        completed = record.get("completed", record["finished"] if record.get("ok") else 0)
        if task_name == "每周跑图":
            anchor = week_start_ts(now, refresh_hour=COLLECTION_REFRESH_HOUR)
            return bool(
                record.get("collection_period") == "weekly" and completed
                and record.get("collection_cycle") == _to_beijing(anchor).date().isoformat()
            )
        return bool(completed and completed >= week_start_ts(now))

    def is_completed(self, task_name: str, now: float | None = None,
                     *, scope: str | None = None) -> bool:
        """Check whether a task is complete for its current daily or weekly cycle.

        @param task_name Task display name.
        @param now Optional epoch timestamp override.
        @param scope Optional configuration scope required to match completion.
        @returns True when the task satisfies its active completion window.
        """
        return self.is_completed_today(task_name, now=now, scope=scope) or (
            task_name == "每周跑图"
            and self.is_completed_this_week(task_name, now=now, scope=scope)
        )

    def record_task_done(
        self,
        task,
        finished: float | None = None,
        *,
        started: float | None = None,
        ok: bool | None = None,
        status: str | None = None,
        skipped: bool = False,
    ) -> None:
        """Record a finished run, accepting explicit timing/results for batch children.

        ``skipped`` keeps a run that did nothing in the history so the UI can say
        「已跳过」, without advancing ``completed``: 免费鲜血鸡尾酒耗尽、赛季结算
        都不算今日完成。

        @param task Task instance with ``name`` and optional info/start_time.
        @param finished Optional completion epoch timestamp; defaults to now.
        @param started Optional start epoch timestamp for duration calculation.
        @param ok Explicit success override; inferred from task info when None.
        @param status Explicit status message override.
        @param skipped When True, record the run without advancing ``completed``.
        @returns None.
        """
        if task is None or not getattr(task, "name", None):
            return
        info = task_info_snapshot(task)
        # 调用方明确给了结果（例如异常中止的「失败」「已中止」）时不再按跳过记账。
        skipped = bool(skipped or (status is None and (
            info.get("PVP 结算休战") or info.get("PVP 跳过原因")
            or info.get("活动跳过原因") or info.get(PAID_SHOP_SKIP_KEY)
        )))
        finished = time.time() if finished is None else finished
        if started is None:
            raw_started = getattr(task, "start_time", None)
            started = float(raw_started) if raw_started is not None else None
        has_valid_start = started is not None and (
            started > 0 or getattr(task, "start_time", None) == 0.0
        )
        duration = max(0.0, finished - started) if has_valid_start else None
        if status is None:
            if skipped:
                status = str(
                    info.get("活动跳过原因")
                    or info.get(PAID_SHOP_SKIP_KEY)
                    or info.get("PVP 跳过原因")
                    or "赛季结算"
                )
            else:
                status = str(info.get("状态", ""))
        with self._lock:
            previous = self._records.get(str(task.name), {})
            successful = False if skipped else (
                _is_successful_run(info) if ok is None else bool(ok))
            completed = previous.get(
                "completed", previous.get("finished", 0) if previous.get("ok") else 0)
            record = {
                "finished": finished,
                "duration": duration,
                "status": status,
                "ok": successful,
                "completed": max(completed, finished) if successful else completed,
                "completion_scope": (configuration_scope(task) if successful
                                     else previous.get("completion_scope")),
                "daily_cycle": (info.get("日常周期") if successful
                                else previous.get("daily_cycle")),
            }
            if skipped:
                record["skipped"] = True
            if task.name == ACTIVITY_DAILY_NAME:
                record["activity_cycle"] = (
                    info.get("活动周期") if successful else previous.get("activity_cycle")
                )
            self._records[str(task.name)] = record
            recent = {
                "task": str(task.name),
                "started": started or None,
                "finished": finished,
                "duration": duration,
                "ok": successful,
                "status": status,
                "details": {key: str(info[key])[:RECENT_DETAIL_CHAR_LIMIT]
                            for key in ("Error", "结果", "失败", "当前阶段")
                            if info.get(key) not in (None, "", "-")},
            }
            if skipped:
                recent["skipped"] = True
            self._recent.append(recent)
            del self._recent[:-RECENT_LIMIT]
            if task.name == "每周跑图":
                self._records[str(task.name)]["collection_period"] = (
                    {"今日": "daily", "本周": "weekly"}.get(info.get("跑图完成范围"))
                    if successful else previous.get("collection_period")
                )
                self._records[str(task.name)]["collection_cycle"] = (
                    info.get("跑图周期") if successful else previous.get("collection_cycle")
                )
            self._save()


_default_store: RunHistoryStore | None = None
_default_store_lock = threading.RLock()


def stage_owner(task) -> str:
    return type(task).__name__


def configuration_scope(task) -> str:
    config = {key: value for key, value in dict(getattr(task, "config", {}) or {}).items()
              if key != "启用" and not key.startswith("_") and not key.endswith("测试")}
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False,
                                    default=str).encode()).hexdigest()[:16]


def stage_scope(task) -> str:
    # Configuration changes invalidate completed work, but never release pending spending.
    return f"{day_start_ts()}:{configuration_scope(task)}"


def read_stage(task, step: str) -> dict:
    return default_store().stage(stage_owner(task), step)


def save_stage(task, step: str, state: str, *, scope=None, evidence=None) -> None:
    default_store().save_stage(stage_owner(task), step, state,
                               stage_scope(task) if scope is None else scope, evidence)


def default_store() -> RunHistoryStore:
    global _default_store
    with _default_store_lock:
        if _default_store is None:
            _default_store = RunHistoryStore()
        return _default_store


def set_default_store(store: RunHistoryStore | None) -> None:
    """Override the process-wide store (tests); None restores lazy creation."""
    global _default_store
    with _default_store_lock:
        _default_store = store


def record_finished_task(task, result):
    """Persist the business outcome and its schedule before optional navigation."""
    if not getattr(task, "name", None) or getattr(task, "_start_after_login", False):
        return
    from src.tasks import scheduler

    info = task_info_snapshot(task)
    skipped = bool(info.get("PVP 结算休战") or info.get("PVP 跳过原因"))
    name = str(task.name)
    try:
        history = default_store()
        history.record_task_done(task, ok=False if result is False else None, skipped=skipped)
        record = history.last_run(name)
    except Exception as exc:
        logger.error(f"record run history failed: {exc}")
        record = None
    if skipped:
        # 跳过不参与调度：免费鸡尾酒耗尽或赛季休战期间重跑没有意义，保留原 next_run。
        return
    try:
        ok = (bool(record["ok"]) if record is not None
              else result is not False and is_successful_run(task_info_snapshot(task)))
        scheduler.default_store().delay_after_record(name, ok=ok, history=default_store())
    except Exception as exc:
        logger.error(f"record schedule failed: {exc}")
