"""Project-owned task evidence; no changes to framework execution semantics."""

from __future__ import annotations

import base64
import contextvars
import functools
import hashlib
import json
import logging
import queue
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

from src.diagnostics.gc_guard import flush_worker_gc_restore, worker_gc_guard
from src.diagnostics.log_collection import collect, encode_json, redact_tree, sources_for
from src.diagnostics.redaction import DiagnosticRedactor

STORE_LIMIT = 8 * 1024 * 1024
FAILURE_LOG_LIMIT = 512 * 1024
FAILURE_FRAME_LIMIT = 350 * 1024
FAILURE_FRAME_COUNT = 2
FAILURE_FRAME_SUFFIXES = ("_failed", "_error", "_not_found", "_unconfirmed")
RETENTION_SECONDS = 7 * 24 * 3600
_recorder = None
_run = contextvars.ContextVar("diagnostic_run", default=None)


def _clone_evidence_tree(value):
    if isinstance(value, dict):
        return {key: _clone_evidence_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clone_evidence_tree(item) for item in value]
    return value


def _normalize_info_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _normalize_info_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_info_value(item) for item in value]
    return str(value)


def safe_info(task, redactor):
    """Snapshot and redact ``task.info`` within a 32 KiB JSON budget.

    @param task Task instance exposing ``info_snapshot()`` or an ``info`` mapping.
    @param redactor Redactor used to sanitize keys and values.
    @returns Redacted JSON-safe dictionary describing task info (or omission marker).
    """
    try:
        snapshot = getattr(task, "info_snapshot", None)
        info = snapshot() if callable(snapshot) else dict(getattr(task, "info", {}) or {})
    except Exception as exc:
        return {"diagnostic_info_omission": type(exc).__name__}
    result = {}
    for raw_key, raw_value in info.items():
        redacted_pair = redact_tree({str(raw_key): _normalize_info_value(raw_value)}, redactor)
        added_key = next(iter(redacted_pair))
        result.update(redacted_pair)
        if len(encode_json(result)) > 32 * 1024:
            result.pop(added_key, None)
            result["diagnostic_info_omission"] = "32KiB limit"
            break
    return result


def observe_run(method):
    @functools.wraps(method)
    def observed(task, *args, **kwargs):
        recorder = _recorder
        parent = _run.get()
        if recorder is None or (parent and parent["object"] is task):
            return method(task, *args, **kwargs)
        executor = getattr(task, "_executor", None)
        trigger = any(item is task for item in getattr(executor, "trigger_tasks", ()))
        run = {
            "id": uuid.uuid4().hex,
            "parent": parent["id"] if parent else None,
            "parent_task": parent["task"] if parent else None,
            "task": type(task).__name__,
            "object": task,
            "trigger": trigger,
            "started": time.time(),
            "initial_error": safe_info(task, recorder.redactor).get("Error"),
        }
        token = _run.set(run)
        if not trigger:
            recorder.event(run, "started")
        try:
            result = method(task, *args, **kwargs)
        except Exception as exc:
            from ok.task.exceptions import FinishedException, TaskDisabledException

            outcome = (
                "stopped"
                if isinstance(exc, (TaskDisabledException, FinishedException))
                else "exception"
            )
            recorder.event(run, outcome, detail="".join(traceback.format_exception(exc)))
            if outcome == "exception" and parent is not None:
                parent["child_failed"] = True
            if outcome == "stopped" and parent is not None:
                parent["stopped"] = True
            raise
        else:
            info = safe_info(task, recorder.redactor)
            failed = not trigger and (
                result is False
                or bool(info.get("Error"))
                or any(word in str(info.get("状态", "")) for word in ("失败", "中止"))
            )
            new_error = run.get("explicit_error") or (
                info.get("Error") and info.get("Error") != run["initial_error"]
            )
            if not trigger or new_error:
                outcome = "failed" if failed or new_error else "finished"
                recorder.event(run, "stopped" if run.get("stopped") else outcome)
                if run.get("stopped") and parent is not None:
                    parent["stopped"] = True
                if outcome == "failed" and not run.get("stopped") and parent is not None:
                    parent["child_failed"] = True
            return result
        finally:
            _run.reset(token)

    return observed


def phase_changed(key, value):
    run = _run.get()
    if (
        _recorder is not None
        and run is not None
        and key in ("状态", "阶段", "当前阶段", "当前子任务")
    ):
        _recorder.event(run, "phase", detail=f"{key}={value}")


def task_error():
    run = _run.get()
    if run is not None:
        run["explicit_error"] = True
        capture_failure_frame(run["object"], "task_error")


def task_stopped():
    run = _run.get()
    if run is not None:
        run["stopped"] = True


def capture_failure_frame(
    task, reason, frame=None, *, lossless=False, recognition=None, terminal=False,
):
    """Freeze evidence before recovery, without requesting another game frame."""
    run = _run.get()
    if _recorder is None or run is None or run["object"] is not task:
        return False
    if terminal:
        # 任务已经结束，只取本次运行最后一次取帧，不能借用其他任务更新的执行器画面。
        run["terminal_frame"] = True
    _recorder.capture_frame(run, reason, frame, lossless=lossless, recognition=recognition)
    return True


def observe_frame(task, frame):
    run = _run.get()
    if run is not None and run["object"] is task:
        # ok-script clears its frame on sleep; retain only this run's latest frame.
        run["last_frame"] = (frame, time.time())


class RuntimeEvidence(logging.Filter):
    def __init__(self, root: Path, *, executor_getter=lambda: None):
        super().__init__()
        self.root = root
        self.path = root / "logs" / "diagnostic-evidence.json"
        self.redactor = DiagnosticRedactor(known_roots=[root])
        self.executor_getter = executor_getter
        self.session = uuid.uuid4().hex
        self.events, self.failures, self.omissions = [], [], []
        self.dropped = 0
        self.observed_exceptions = {}
        self.failure_notifier = None
        self.success_notifier = None
        self._notified_runs = deque(maxlen=32)
        self.guard = threading.RLock()
        self.pending = queue.Queue(maxsize=128)
        self._load()
        self.worker = threading.Thread(target=self._work, name="BD2DiagnosticEvidence", daemon=True)
        self.worker.start()

    def _load(self):
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(STORE_LIMIT + 1)
            if len(raw) > STORE_LIMIT:
                raise ValueError("size")
            data = json.loads(raw)
            if data.get("version") != 1 or not isinstance(data.get("failures"), list):
                raise ValueError("schema")
            for failure in data["failures"]:
                frames = failure.get("frames", [])
                if not isinstance(frames, list):
                    frames = [{"omission": "invalid_frame_record"}]
                failure["frames"] = []
                for frame in frames[:FAILURE_FRAME_COUNT]:
                    if not isinstance(frame, dict):
                        frame = {"omission": "invalid_frame_record"}
                    payload = frame.get("data", "")
                    if (
                        not isinstance(payload, str)
                        or len(payload) > (FAILURE_FRAME_LIMIT + 2) // 3 * 4
                    ):
                        frame.pop("data", None)
                        frame["omission"] = "invalid_frame_payload"
                    failure["frames"].append(frame)
                files = failure["logs"]["files"]
                if (
                    not set(files).issubset({"incidents.log", "recent.log", "recent-digest.json"})
                    or sum(len(text.encode("utf-8")) for text in files.values()) > FAILURE_LOG_LIMIT
                ):
                    raise ValueError("failure log bounds")
                if "recent-digest.json" in files and not isinstance(
                    json.loads(files["recent-digest.json"]), dict
                ):
                    raise ValueError("failure digest schema")
            self.events = [
                event
                for event in data.get("events", [])
                if event["time"] >= time.time() - RETENTION_SECONDS
            ][-200:]
            self.failures = [
                f for f in data["failures"] if f["time"] >= time.time() - RETENTION_SECONDS
            ][-5:]
            self.omissions = data.get("omissions", [])[-20:]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            self.events, self.failures = [], []
            self.omissions.append("persisted_evidence_unreadable")

    def event(self, run, outcome, detail=""):
        if outcome == "exception":
            self.observed_exceptions[id(run["object"])] = time.monotonic()
            if len(self.observed_exceptions) > 32:
                self.observed_exceptions.pop(next(iter(self.observed_exceptions)))
        now = time.time()
        item = {
            "session_id": self.session,
            "run": run["id"],
            "parent": run.get("parent"),
            "parent_task": run.get("parent_task"),
            "task": run["task"],
            "task_name": self.redactor.redact(getattr(run["object"], "name", run["task"])),
            "started": run["started"],
            "time": now,
            "occurred_at": datetime.fromtimestamp(now)
            .astimezone()
            .isoformat(timespec="milliseconds"),
            "event": outcome,
            "info": safe_info(run["object"], self.redactor),
            "detail": self.redactor.redact(detail),
        }
        if len(item["detail"].encode("utf-8")) > 64 * 1024:
            item["detail"] = (
                item["detail"].encode("utf-8")[: 64 * 1024].decode("utf-8", errors="ignore")
            )
            item["detail_omitted"] = "exception/detail exceeded 64KiB"
        if outcome in ("failed", "exception"):
            # A task can already have filled both slots with the actual failure frames.
            frames = run.get("frames", ())
            if not run.get("child_failed") and not run.get("terminal_frame") and not (
                len(frames) >= FAILURE_FRAME_COUNT and
                all(f.get("source") == "provided_frame" and f.get("data") for f in frames)
            ):
                self.capture_frame(run, f"task_{outcome}")
            item["frames"] = list(run.get("frames", ()))
            if run.get("frames_omitted"):
                item["frames_omitted"] = run["frames_omitted"]
        self._enqueue(item)

    def capture_frame(self, run, reason, frame=None, *, lossless=False, recognition=None):
        frames = run.setdefault("frames", [])
        now = time.time()
        evidence = {
            "reason": self.redactor.redact(str(reason))[:200],
            "captured_at": datetime.fromtimestamp(now).astimezone().isoformat(
                timespec="milliseconds"
            ),
            "info": safe_info(run["object"], self.redactor),
        }
        if recognition:
            evidence["recognition"] = {
                self.redactor.redact(str(key))[:100]: self.redactor.redact(str(value))[:1000]
                for key, value in list(recognition.items())[:16]
            }
        try:
            if frame is None and run.get("terminal_frame"):
                frame, frame_time = run.get("last_frame", (None, 0))
                evidence["source"] = "task_last_frame"
                evidence["frame_age_seconds"] = max(0, now - frame_time) if frame_time else None
                if frame is None:
                    evidence["omission"] = "task_frame_unavailable"
            elif frame is None:
                evidence["source"] = "executor_frame"
                executor = getattr(run["object"], "_executor", None)
                frame = executor.nullable_frame() if executor is not None else None
                frame_time = float(getattr(executor, "_last_frame_time", 0) or 0)
                retained, retained_at = run.get("last_frame", (None, 0))
                if retained is not None and (frame is None or retained_at >= frame_time):
                    frame, frame_time = retained, retained_at
                    evidence["source"] = "task_last_frame"
                evidence["frame_age_seconds"] = (
                    max(0.0, now - frame_time) if frame_time > 0 else None
                )
                if frame_time and frame_time < run["started"]:
                    evidence["omission"] = "frame_predates_run"
                    frame = None
            else:
                evidence["source"] = "provided_frame"
            if frame is None:
                evidence.setdefault("omission", "game_frame_unavailable")
            else:
                from src.diagnostics.bundle import _encode_frame

                encoded, metadata = _encode_frame(
                    frame, max_bytes=FAILURE_FRAME_LIMIT, lossless=lossless,
                )
                evidence.update(metadata)
                if encoded is None:
                    evidence["omission"] = "frame_exceeded_limit"
                else:
                    evidence["sha256"] = hashlib.sha256(encoded).hexdigest()
                    evidence["data"] = base64.b64encode(encoded).decode("ascii")
        except Exception as exc:
            evidence["omission"] = f"frame_capture_failed:{type(exc).__name__}"
        if lossless:
            previous = next((i for i, f in enumerate(frames)
                             if f.get("reason") == evidence["reason"]), None)
            if previous is not None:
                frames[previous] = evidence
                return
        if evidence.get("sha256"):
            for index, previous in enumerate(frames):
                if previous.get("sha256") == evidence["sha256"]:
                    if run.get("terminal_frame"):
                        frames[index] = evidence
                    return
        if len(frames) >= FAILURE_FRAME_COUNT:
            # Preserve the first recovery checkpoint and the latest failure state.
            frames[-1] = evidence
            run["frames_omitted"] = run.get("frames_omitted", 0) + 1
        else:
            frames.append(evidence)

    def _enqueue(self, item):
        try:
            self.pending.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def emit(self, record):
        # Only framework exception-stop messages are runtime evidence. OCR text
        # and ordinary WARNING records remain severity-only log candidates.
        if (
            not record.getMessage().startswith("TaskExecutor:")
            or " exception stopped" not in record.getMessage()
        ):
            return
        if _run.get() is not None:
            return
        try:
            task = getattr(self.executor_getter(), "current_task", None)
            if task is None:
                return
            if time.monotonic() - self.observed_exceptions.get(id(task), -100) < 2:
                return
            self.event(
                {
                    "id": f"executor-{getattr(task, 'start_time', record.created)}",
                    "task": type(task).__name__,
                    "object": task,
                    "started": getattr(task, "start_time", record.created),
                },
                "exception",
                record.getMessage(),
            )
        except Exception:
            self.dropped += 1

    def filter(self, record):
        # Framework reconfiguration replaces handlers but retains logger filters.
        # Observe exception stops while allowing every original record through.
        if record.levelno >= logging.ERROR:
            self.emit(record)
        return True

    def _work(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    return
                if isinstance(item, threading.Event):
                    item.set()
                    continue
                with worker_gc_guard():
                    self._accept(item)
            except Exception as exc:
                with self.guard:
                    self.omissions.append(f"evidence_write_failed:{type(exc).__name__}")
                    self.omissions = self.omissions[-20:]
            finally:
                if isinstance(item, dict):
                    self._notify_failure(item)
                self.pending.task_done()

    def _accept(self, item):
        frames = item.pop("frames", [])
        failure = item["event"] in ("failed", "exception")
        with self.guard:
            self.events.append(item)
            self.events = self.events[-200:]
            previous = next(
                (
                    f
                    for f in reversed(self.failures)
                    if (
                        f["run"] == item["run"]
                        or f.get("parent") == item["run"]
                        or item.get("parent") == f["run"]
                    )
                ),
                None,
            )
            if failure and previous:
                if frames:
                    retained = previous.setdefault("frames", [])
                    frames = [
                        frame for frame in frames
                        if not frame.get("sha256")
                        or all(f.get("sha256") != frame["sha256"] for f in retained)
                    ]
                    available = max(0, FAILURE_FRAME_COUNT - len(retained))
                    retained.extend(frames[:available])
                    if len(frames) > available:
                        previous["frames_omitted"] = (
                            previous.get("frames_omitted", 0) + len(frames) - available
                        )
                previous["count"] += 1
                previous["last_time"] = item["time"]
                previous.setdefault("related_events", []).append(item)
                previous["related_events"] = previous["related_events"][-10:]
                while len(encode_json(previous["related_events"])) > 64 * 1024:
                    previous["related_events"].pop(0)
                    previous["related_events_omitted"] = "64KiB limit"
                failure = False
        if failure:
            saved = {
                **item,
                "count": 1,
                "last_time": item["time"],
                "frames": frames,
                "logs": {"files": {}, "sources": [], "omissions": ["failure_logs_pending"]},
            }
            with self.guard:
                self.failures.append(saved)
            self._persist()
            # This is a dedicated worker, never the logger's emit callback.
            from src.diagnostics.bundle import flush_ok_logging

            flushed = flush_ok_logging()
            try:
                logs = collect(
                    sources_for(self.root),
                    item["time"],
                    self.redactor,
                    budget=FAILURE_LOG_LIMIT,
                    anchors=[item],
                )
            except Exception as exc:
                logs = {
                    "files": {},
                    "sources": [],
                    "omissions": [f"failure_logs_unavailable:{type(exc).__name__}"],
                }
            if not flushed:
                logs["omissions"].append("failure_log_flush_incomplete")
            with self.guard:
                saved["logs"] = logs
        self._persist()

    def failure_summary(self, run_id=None):
        with self.guard:
            failures = [
                f for f in self.failures if run_id is None or run_id in (f["run"], f.get("parent"))
                or any(e["run"] == run_id for e in f.get("related_events", ()))
            ]
            if run_id is None:
                failures = failures[-1:]
            return {
                "screenshots": sum(bool(frame.get("data")) for f in failures
                                   for frame in f.get("frames", ())),
                "has_incidents_log": any("incidents.log" in f["logs"]["files"] for f in failures),
            }

    def _notify_failure(self, item):
        if item["event"] == "finished" and self.success_notifier is not None:
            try:
                self.success_notifier(item["task"], item["time"])
            except Exception as exc:
                with self.guard:
                    self.omissions.append(f"success_notification_failed:{type(exc).__name__}")
        if (
            item["event"] in ("failed", "exception")
            and item.get("parent") is None
            and item["run"] not in self._notified_runs
            and self.failure_notifier is not None
        ):
            self._notified_runs.append(item["run"])
            try:
                self.failure_notifier({
                    "run": item["run"],
                    "task_name": item["task_name"],
                    "task": item["task"],
                    "time": item["time"],
                    **self.failure_summary(item["run"]),
                    "info": dict(item["info"]),
                })
            except Exception as exc:
                with self.guard:
                    self.omissions.append(f"failure_notification_failed:{type(exc).__name__}")

    def report_action(self, action: str, run: str | None = None):
        self.event(
            {"id": run or uuid.uuid4().hex, "task": "FeedbackReport",
             "object": None, "started": time.time()},
            f"report_{action}",
        )

    def _persist(self):
        with self.guard:
            self.failures = [
                f for f in self.failures if f["time"] >= time.time() - RETENTION_SECONDS
            ]
            if len(self.events) == 200:
                self.omissions = list(dict.fromkeys(self.omissions + ["trace_event_limit"]))
            if len(self.failures) > 5:
                self.omissions.append(f"failure_count_limit:{len(self.failures) - 5}")
                for old in self.failures[:-5]:
                    when = old.get("occurred_at") or old["time"]
                    self.omissions.append(
                        f"failure_evicted:{old['task']}:{when}:{old['run']}"
                    )
                self.failures = self.failures[-5:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "events": self.events,
                "failures": self.failures,
                "omissions": self.omissions[-20:]
                + ([f"queue_events_dropped:{self.dropped}"] if self.dropped else []),
            }
            while len(encode_json(payload)) > STORE_LIMIT and payload["events"]:
                payload["events"].pop(0)
                payload["omissions"] = list(
                    dict.fromkeys(payload["omissions"] + ["event_store_byte_limit"])
                )
            while len(encode_json(payload)) > STORE_LIMIT and payload["failures"]:
                payload["failures"].pop(0)
                payload["omissions"] = list(
                    dict.fromkeys(payload["omissions"] + ["failure_store_byte_limit"])
                )
            temporary = self.path.with_suffix(".tmp")
            temporary.write_bytes(encode_json(payload))
            temporary.replace(self.path)

    def snapshot(self, timeout=3.0):
        barrier = threading.Event()
        try:
            self.pending.put(barrier, timeout=timeout)
            ready = barrier.wait(timeout)
        except queue.Full:
            ready = False
        with self.guard:
            result = _clone_evidence_tree({
                "events": self.events,
                "failures": self.failures,
                "omissions": self.omissions[-20:],
            })
        if not ready:
            result["omissions"].append("evidence_worker_pending")
        if self.dropped:
            result["omissions"].append(f"queue_events_dropped:{self.dropped}")
        flush_worker_gc_restore()
        return result

    def stop(self):
        global _recorder
        if _recorder is self:
            _recorder = None
        logging.getLogger("ok").removeFilter(self)
        try:
            self.pending.put(None, timeout=1)
        except queue.Full:
            flush_worker_gc_restore()
            return
        self.worker.join(timeout=5)
        flush_worker_gc_restore()


def install(root):
    global _recorder
    if _recorder is None:
        from ok import og

        _recorder = RuntimeEvidence(root, executor_getter=lambda: getattr(og, "executor", None))
    logger = logging.getLogger("ok")
    if _recorder not in logger.filters:
        logger.addFilter(_recorder)
    return _recorder


def evidence_for(root):
    if _recorder is not None and _recorder.root.resolve() == root.resolve():
        return _recorder.snapshot()
    # Report tooling can read persisted evidence without installing task hooks.
    reader = RuntimeEvidence(root)
    try:
        return reader.snapshot()
    finally:
        reader.stop()
