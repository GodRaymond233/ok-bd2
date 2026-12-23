from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.compat import startup
from src.diagnostics.bundle import ReportBundleBuilder
from src.diagnostics.models import DiagnosticSnapshot, ReportResult

_TASK_INFO_KEYS = (
    "状态",
    "当前阶段",
    "当前子任务",
    "完成",
    "失败",
    "需要你处理",
    "失败原因",
    "跳过",
    "鼠标点击",
    "截图方式",
    "游戏分辨率",
    "匹配错误",
)
_REPORT_PROBE_CAPTURE_SECONDS = 1.0
_LAST_FRAME_FALLBACK_MAX_AGE_SECONDS = 30.0
logger = logging.getLogger("ok")


@contextmanager
def report_preparation(directory):
    marker = directory / f".pending-{uuid4().hex}"
    crash = startup.active_crash_log
    try:
        directory.mkdir(parents=True, exist_ok=True)
        marker.write_text(Path(crash.name).name if crash else "", encoding="utf-8")
    except OSError:
        logger.warning("无法保存报告准备标记", exc_info=True)
    try:
        current = threading.current_thread()
        threads = ", ".join(f"{t.name}={t.native_id:#x}" for t in threading.enumerate()
                            if t.native_id is not None)
        line = f"报告准备 {marker.name} worker={current.native_id:#x} threads: {threads}"
        logger.info(line)
        if crash is not None:
            try:
                print(line, file=crash, flush=True)
            except (OSError, ValueError):
                logger.warning("无法写入报告线程映射", exc_info=True)
        yield
    finally:
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            logger.warning("无法清除报告准备标记", exc_info=True)


class DiagnosticsManager:
    def __init__(
        self,
        *,
        project_root: Path,
        output_dir: Path,
        app_version: str,
    ):
        self.builder = ReportBundleBuilder(
            project_root=project_root,
            output_dir=output_dir,
            app_version=app_version,
        )

    def prepare(
        self,
        *,
        executor=None,
        device_manager=None,
        preferred_frame=None,
        preferred_frame_age_seconds: float | None = None,
    ) -> DiagnosticSnapshot:
        with report_preparation(self.builder.output_dir):
            return self._prepare(
                executor, device_manager, preferred_frame, preferred_frame_age_seconds
            )

    def _prepare(self, executor, device_manager, preferred_frame, preferred_frame_age_seconds):
        warnings: list[str] = []
        task_started_at = _task_started_at(executor)
        method = _capture_method(executor, device_manager)
        method_name = _capture_method_name(method)
        frame, frame_age = _capture_frame(
            executor,
            warnings,
            preferred_frame=preferred_frame,
            preferred_frame_age_seconds=preferred_frame_age_seconds,
            capture_method=method,
        )

        executor_was_running = bool(executor is not None and not executor.paused)
        try:
            if executor_was_running:
                executor.pause()

            safe_point_reached = _wait_for_interaction_idle(executor, device_manager)
            if not safe_point_reached:
                warnings.append("未能在时限内确认鼠标操作已经结束")

            task = _task_snapshot(executor, warnings)
            captured_at = datetime.now().astimezone().isoformat(timespec="microseconds")
            logs, events, failures = self.builder.capture_logs(captured_at)

            return DiagnosticSnapshot(
                captured_at=captured_at,
                frame=frame,
                frame_age_seconds=frame_age,
                capture_method=method_name,
                task=task,
                executor_was_running=executor_was_running,
                safe_point_reached=safe_point_reached,
                warnings=tuple(warnings),
                task_started_at=task_started_at,
                logs=logs,
                runtime_events=tuple(events),
                failures=tuple(failures),
            )
        except Exception as exc:
            # 快照尚未交给调用方时，由这里恢复本次准备操作造成的暂停。
            if executor_was_running and executor.paused:
                try:
                    executor.start()
                except Exception as resume_error:
                    raise RuntimeError(
                        f"准备诊断现场失败：{exc}；恢复运行失败：{resume_error}，请手动继续任务。"
                    ) from exc
            raise

    def build_report(
        self,
        snapshot: DiagnosticSnapshot,
        description: str,
        *,
        include_screenshot: bool,
    ) -> ReportResult:
        return self.builder.build(
            snapshot,
            description,
            include_screenshot=include_screenshot,
        )

    @staticmethod
    def resume(snapshot: DiagnosticSnapshot, executor=None) -> bool:
        if not snapshot.executor_was_running or executor is None or not executor.paused:
            return False
        executor.start()
        return True


def _task_started_at(executor) -> float | None:
    if executor is None:
        return None
    try:
        task = executor.current_task
        started_at = float(getattr(task, "start_time", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return None
    return started_at if started_at > 0 else None


def _can_probe_idle_frame(executor) -> bool:
    if executor is None:
        return True
    if getattr(executor, "current_task", None) is not None and not getattr(
        executor, "paused", False
    ):
        return False
    can_capture = getattr(executor, "can_capture", None)
    if callable(can_capture):
        try:
            return bool(can_capture())
        except Exception:
            return False
    return True


def _capture_frame(
    executor,
    warnings: list[str],
    *,
    preferred_frame=None,
    preferred_frame_age_seconds: float | None = None,
    capture_method=None,
):
    frame = None
    frame_age = None
    if preferred_frame is not None:
        try:
            frame = preferred_frame.copy()
            frame_age = preferred_frame_age_seconds
        except Exception as exc:
            warnings.append(f"复制实时预览画面失败：{type(exc).__name__}")
            frame = None

    if frame is None and executor is not None:
        try:
            candidate = executor.nullable_frame()
            if candidate is not None:
                frame = candidate.copy()
                last_frame_time = float(getattr(executor, "_last_frame_time", 0.0))
                if last_frame_time > 0:
                    frame_age = max(0.0, time.time() - last_frame_time)
        except Exception as exc:
            warnings.append(f"读取最近游戏画面失败：{type(exc).__name__}")
            frame = None

    if frame is None and capture_method is not None and _can_probe_idle_frame(executor):
        probe = getattr(type(capture_method), "get_frame_for_probe", None)
        if callable(probe):
            try:
                candidate = probe(capture_method, _REPORT_PROBE_CAPTURE_SECONDS)
                if candidate is not None and callable(getattr(candidate, "copy", None)):
                    frame = candidate.copy()
                    frame_age = 0.0
            except Exception as exc:
                if type(exc).__name__ != "CaptureBusyException":
                    warnings.append(f"探测当前游戏画面失败：{type(exc).__name__}")

    if frame is None and executor is not None:
        try:
            candidate = getattr(executor, "_last_frame", None)
            last_frame_time = float(getattr(executor, "_last_frame_time", 0.0) or 0.0)
            if (
                candidate is not None
                and callable(getattr(candidate, "copy", None))
                and last_frame_time > 0
            ):
                age = max(0.0, time.time() - last_frame_time)
                if age <= _LAST_FRAME_FALLBACK_MAX_AGE_SECONDS:
                    frame = candidate.copy()
                    frame_age = age
        except Exception as exc:
            warnings.append(f"读取缓存游戏画面失败：{type(exc).__name__}")
            frame = None

    if frame is not None and frame_age is not None and frame_age > 1.0:
        warnings.append("最近游戏画面已超过 1 秒，报告中会标记帧龄")
    elif frame is None and (executor is not None or capture_method is not None):
        warnings.append("未能获取当前游戏画面，报告将仅包含日志和已留存的故障截图")
    return frame, frame_age


def _capture_method(executor, device_manager):
    method = getattr(device_manager, "capture_method", None)
    if method is not None or executor is None:
        return method
    try:
        return executor.method
    except Exception:
        return None


def _capture_method_name(method) -> str | None:
    if method is None:
        return None
    try:
        if hasattr(method, "get_name"):
            return str(method.get_name())
    except Exception:
        pass
    return type(method).__name__


def _wait_for_interaction_idle(executor, device_manager, timeout: float = 2.0) -> bool:
    interaction = None
    if executor is not None:
        try:
            interaction = executor.interaction
        except Exception:
            interaction = None
    if interaction is None:
        interaction = getattr(device_manager, "interaction", None)
    if interaction is None:
        return True
    wait_until_idle = getattr(interaction, "wait_until_idle", None)
    if not callable(wait_until_idle):
        return False
    try:
        return bool(wait_until_idle(timeout=timeout))
    except Exception:
        return False


def _task_snapshot(executor, warnings: list[str] | None = None) -> dict[str, Any]:
    task = getattr(executor, "current_task", None) if executor is not None else None
    if task is None:
        return {"class": "未运行任务"}

    result: dict[str, Any] = {
        "class": type(task).__name__,
        "paused": bool(getattr(task, "paused", False)),
    }
    # Strict capture: unlike the swallowing ``task_info_snapshot`` fallback
    # (kept resilient for UI timers), a failed copy here must be reported in
    # the report warnings instead of silently dropping the task state.
    try:
        snapshot = getattr(task, "info_snapshot", None)
        if callable(snapshot):
            current_info = snapshot()
        else:
            current_info = dict(getattr(task, "info", None) or {})
        if not isinstance(current_info, dict):
            raise TypeError(f"info_snapshot returned {type(current_info).__name__}")
    except Exception as exc:
        current_info = {}
        if warnings is not None:
            reason = str(exc) or type(exc).__name__
            warnings.append(f"任务 {type(task).__name__} 状态快照失败：{reason}")
    for key in _TASK_INFO_KEYS:
        if key in current_info:
            result[key] = current_info[key]
    return result
