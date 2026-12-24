from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import re
import secrets
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.diagnostics.log_collection import (
    MAX_DIGEST_BYTES,
    collect,
    encode_json,
    redact_tree,
    sources_for,
    timestamp,
)
from src.diagnostics.models import DiagnosticSnapshot, ReportResult
from src.diagnostics.redaction import DiagnosticRedactor
from src.diagnostics.runtime import FAILURE_FRAME_COUNT, FAILURE_FRAME_SUFFIXES, evidence_for
from src.utils.user_action_hint import read_user_action

SCHEMA_VERSION = 1
MAX_DESCRIPTION_CHARS = 2000
MAX_LOG_BYTES = 4 * 1024 * 1024

# 截图压包尝试表（最大宽度, JPEG 质量）：从高到低直到满足体积上限。
SCREENSHOT_ENCODE_ATTEMPTS = ((2560, 82), (1920, 70), (1600, 58))
MAX_SCREENSHOT_BYTES = 6 * 1024 * 1024
MAX_ARCHIVE_BYTES = 15 * 1024 * 1024
MAX_DIAGNOSTIC_FRAME_COUNT = 10
MAX_DIAGNOSTIC_FRAME_BYTES = 4 * 1024 * 1024
MAX_SINGLE_DIAGNOSTIC_FRAME_BYTES = 700 * 1024
MAX_DIAGNOSTIC_FRAME_LOOKBACK_SECONDS = 15 * 60
DIAGNOSTIC_FRAME_CLOCK_SKEW_SECONDS = 5


class ReportBundleBuilder:
    def __init__(
        self,
        *,
        project_root: Path,
        output_dir: Path,
        app_version: str,
        redactor: DiagnosticRedactor | None = None,
    ):
        self.project_root = project_root.resolve()
        self.output_dir = output_dir
        self.app_version = str(app_version)
        self.redactor = redactor or DiagnosticRedactor(known_roots=[self.project_root])

    def recover_logs(self, marker: Path) -> ReportResult:
        """Build a log-only recovery report after a previous report preparation exited early.

        @param marker Path to the recovery marker file containing the previous crash log name.
        @returns ``ReportResult`` for the generated recovery ZIP bundle.
        """
        captured_at = datetime.now().astimezone()
        # Only disk logs survive the interrupted process. Skip live runtime evidence.
        flush_ok_logging()
        crash_name = marker.read_text(encoding="utf-8")
        crash_text = ""
        if re.fullmatch(r"crash-\d{8}-\d{6}\.log", crash_name):
            try:
                tail = _read_tail(self.project_root / "logs" / crash_name, 128 * 1024)
                crash_text = self.redactor.redact(tail)
            except OSError:
                pass
        logs = collect(sources_for(self.project_root), captured_at.timestamp(), self.redactor,
                       budget=MAX_LOG_BYTES - len(crash_text.encode("utf-8")))
        if crash_text:
            logs["files"]["previous-crash.log"] = crash_text
            logs["sources"].append(crash_name)
        else:
            logs["omissions"].append("previous_crash_log_unavailable")
        snapshot = DiagnosticSnapshot(captured_at.isoformat(), logs=logs, safe_point_reached=False,
                                      report_context={"source": "interrupted_prepare"})
        return self.build(snapshot, "上次报告准备时进程退出", include_screenshot=False)

    def _build_summary_and_context(
        self,
        report_id: str,
        snapshot: DiagnosticSnapshot,
        description: str,
        failures: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None, str]:
        report_context = self._redact_mapping(snapshot.report_context)
        focus_run = report_context.get("failure_run")
        related = [
            f
            for f in failures
            if focus_run
            and (
                f["run"] == focus_run
                or f.get("parent") == focus_run
                or any(event.get("run") == focus_run for event in f.get("related_events", ()))
            )
        ]
        if focus_run:
            report_context["failure_evidence_available"] = bool(related)
        candidates = related if focus_run else failures
        latest = candidates[-1] if candidates else None
        user_action = read_user_action(snapshot.task) or (
            read_user_action(latest.get("info")) if latest else ""
        )
        summary = self._summary_text(
            report_id, snapshot, description, user_action=user_action,
        )
        source = report_context.get("source")
        source_label = {
            "failure_prompt": "任务失败后询问",
            "manual": "手动生成",
            "interrupted_prepare": "报告准备中断后补报",
        }.get(source, "未记录")
        summary += f"\n报告入口：{source_label}\n"
        if focus_run and not related:
            summary += "\n选定故障的现场证据已不可用。其余故障记录仅供历史参考。\n"
        if latest:
            summary += (
                f"\n最近故障：{latest['task']}，发生时间：{latest['occurred_at']}\n"
                "阅读入口：logs/recent-digest.json；故障任务详情：state/failures.json\n"
            )
        return report_context, related, latest, summary

    def _stage_state_and_logs(
        self,
        stage: Path,
        snapshot: DiagnosticSnapshot,
        report_context: dict[str, Any],
        events: list[dict[str, Any]],
        failures: list[dict[str, Any]],
        logs: dict[str, Any],
        files: list[dict[str, Any]],
        omissions: list[str],
    ) -> list[str]:
        task_payload = {
            "captured_at": snapshot.captured_at,
            "safe_point_reached": snapshot.safe_point_reached,
            "task": self._redact_mapping(snapshot.task),
            "report_context": report_context,
        }
        _write_json(stage / "state" / "task-summary.json", task_payload)
        files.append(_file_record(stage, "state/task-summary.json"))
        _write_json(stage / "state" / "failures.json", list(failures))
        files.append(_file_record(stage, "state/failures.json"))

        trace_payload = {
            "timestamp": snapshot.captured_at,
            "event": "report_snapshot",
            "safe_point_reached": snapshot.safe_point_reached,
            "task": self._redact_mapping(snapshot.task),
        }
        _write_text(
            stage / "state" / "trace.jsonl",
            "\n".join(
                json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                for event in [*events, trace_payload]
            )
            + "\n",
        )
        files.append(_file_record(stage, "state/trace.jsonl"))

        omissions.extend(logs["omissions"])
        log_sources = logs["sources"]
        for name, text in logs["files"].items():
            _write_text(stage / "logs" / name, text)
            files.append(_file_record(stage, "logs/" + name))
        if not log_sources:
            omissions.append("recent_log_unavailable")
        return log_sources

    def _stage_visual_evidence(
        self,
        stage: Path,
        snapshot: DiagnosticSnapshot,
        logs: dict[str, Any],
        *,
        include_screenshot: bool,
        related: list[dict[str, Any]],
        latest: dict[str, Any] | None,
        files: list[dict[str, Any]],
        omissions: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        screenshot_meta: dict[str, Any] = {"included": False}
        if snapshot.frame is None:
            omissions.append("screenshot_unavailable")
        elif not include_screenshot:
            omissions.append("screenshot_declined")
        else:
            encoded, screenshot_meta = _encode_frame(snapshot.frame)
            if encoded is not None:
                screenshot_path = stage / "screenshots" / "current.webp"
                screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                screenshot_path.write_bytes(encoded)
                files.append(_file_record(stage, "screenshots/current.webp"))
            else:
                omissions.append("screenshot_exceeded_limit")

        diagnostic_frames, diagnostic_omissions = self._diagnostic_frames(
            stage,
            snapshot,
            logs.get("failure_frames", ()),
        )
        files.extend(diagnostic_frames["files"])
        omissions.extend(diagnostic_omissions)
        primary_runs = {failure["run"] for failure in related}
        if not primary_runs and latest:
            primary_runs.add(latest["run"])
        primary = [
            entry for entry in diagnostic_frames["metadata"] if entry.get("run") in primary_runs
        ]
        other = [entry for entry in diagnostic_frames["metadata"] if entry not in primary]
        visual_summary = f"\n故障截图：本次 {len(primary)} 张，历史/补充 {len(other)} 张\n"
        for label, entries in (("本次", primary), ("历史/补充", other)):
            for entry in entries:
                visual_summary += (
                    f"- {label} | {entry['captured_at']} | "
                    f"{entry.get('task', 'unknown')} | "
                    f"{entry.get('reason', entry.get('source', ''))}"
                    f" | {entry['path']}\n"
                )
        return screenshot_meta, diagnostic_frames, visual_summary

    def _write_checksums_and_archive(
        self, stage: Path, archive_name: str, archive_path: Path
    ) -> None:
        checksum_lines = []
        for relative_path in sorted(
            path.relative_to(stage).as_posix()
            for path in stage.rglob("*")
            if path.is_file()
        ):
            digest = _sha256(stage / relative_path)
            checksum_lines.append(f"{digest}  {relative_path}")
        _write_text(stage / "checksums.sha256", "\n".join(checksum_lines) + "\n")

        temporary_archive = self.output_dir / f".{archive_name}.tmp"
        try:
            with zipfile.ZipFile(
                temporary_archive,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(stage).as_posix())
            if temporary_archive.stat().st_size > MAX_ARCHIVE_BYTES:
                raise RuntimeError("诊断包超过 15 MiB 安全上限")
            os.replace(temporary_archive, archive_path)
        finally:
            temporary_archive.unlink(missing_ok=True)

    def build(
        self,
        snapshot: DiagnosticSnapshot,
        description: str,
        *,
        include_screenshot: bool,
    ) -> ReportResult:
        """Assemble, redact, checksum, and archive a complete diagnostic report ZIP.

        @param snapshot Captured runtime snapshot (logs optional; collected if omitted).
        @param description User-supplied issue description (trimmed and redacted).
        @param include_screenshot Whether to include the live window screenshot if available.
        @returns ``ReportResult`` containing report ID, archive path, message, and manifest.
        @raises ValueError If ``description`` is empty after normalization.
        @raises RuntimeError If the resulting ZIP exceeds ``MAX_ARCHIVE_BYTES``.
        """
        description = self._normalize_description(description)
        report_id = _new_report_id()
        archive_name = f"{report_id}.zip"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self.output_dir / archive_name

        with tempfile.TemporaryDirectory(
            prefix=f".{report_id}-",
        ) as temp_dir_name:
            stage = Path(temp_dir_name)
            files: list[dict[str, Any]] = []
            omissions: list[str] = []

            logs = snapshot.logs
            events, failures = snapshot.runtime_events, snapshot.failures
            if logs is None:
                logs, events, failures = self.capture_logs(snapshot.captured_at)
            report_context, related, latest, summary = self._build_summary_and_context(
                report_id, snapshot, description, failures
            )
            log_sources = self._stage_state_and_logs(
                stage, snapshot, report_context, events, failures, logs, files, omissions
            )
            screenshot_meta, diagnostic_frames, visual_summary = self._stage_visual_evidence(
                stage,
                snapshot,
                logs,
                include_screenshot=include_screenshot,
                related=related,
                latest=latest,
                files=files,
                omissions=omissions,
            )
            _write_text(stage / "summary.txt", summary + visual_summary)
            files.append(_file_record(stage, "summary.txt"))

            manifest = {
                "schema_version": SCHEMA_VERSION,
                "report_id": report_id,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "application": {"name": "ok-bd2", "version": self.app_version},
                "report_context": report_context,
                "system": {
                    "name": platform.system() or "unknown",
                    "release": platform.release() or "unknown",
                    "architecture": platform.machine() or "unknown",
                },
                "capture": {
                    **screenshot_meta,
                    "method": self.redactor.redact(snapshot.capture_method or "unknown"),
                    "frame_age_seconds": snapshot.frame_age_seconds,
                    "diagnostic_frames": diagnostic_frames["metadata"],
                },
                "task": self._redact_mapping(snapshot.task),
                "safe_point_reached": snapshot.safe_point_reached,
                "warnings": [self.redactor.redact(item) for item in snapshot.warnings],
                "privacy": {
                    "redacted": True,
                    "raw_config_included": False,
                    "environment_included": False,
                    "process_list_included": False,
                    "machine_or_user_name_included": False,
                },
                "limits": {
                    "log_bytes": MAX_LOG_BYTES,
                    "screenshot_bytes": MAX_SCREENSHOT_BYTES,
                    "archive_bytes": MAX_ARCHIVE_BYTES,
                },
                "log_sources": [self.redactor.redact(name) for name in log_sources],
                "omissions": omissions,
                "files": files,
            }
            _write_json(stage / "manifest.json", manifest)
            self._write_checksums_and_archive(stage, archive_name, archive_path)

        group_message = (
            "【ok-bd2 问题反馈】\n"
            f"报告编号：{report_id}\n"
            f"程序版本：{self.app_version}\n"
            f"问题现象：{description}\n"
            f"附件：{archive_name}"
        )
        return ReportResult(
            report_id=report_id,
            archive_path=archive_path,
            group_message=group_message,
            manifest=manifest,
        )

    def _diagnostic_frames(
        self,
        stage: Path,
        snapshot: DiagnosticSnapshot,
        failure_frames=(),
    ) -> tuple[dict[str, Any], list[str]]:
        """Prefer frozen run evidence, then supplement with recent legacy probes."""

        files, metadata, omissions = [], [], []
        if snapshot.report_context.get("source") == "interrupted_prepare":
            return {"files": files, "metadata": metadata}, omissions
        total_bytes = 0
        for index, evidence in enumerate(failure_frames):
            entry = {key: value for key, value in evidence.items() if key != "data"}
            if "omission" in entry:
                omissions.append(f"failure_frame_unavailable:{entry['run']}:{entry['omission']}")
                continue
            if len(files) >= MAX_DIAGNOSTIC_FRAME_COUNT:
                omissions.append("diagnostic_frames_count_limit")
                break
            try:
                encoded_frame = evidence.get("data", "")
                if len(encoded_frame) > (MAX_SINGLE_DIAGNOSTIC_FRAME_BYTES + 2) // 3 * 4:
                    raise ValueError("oversized frame")
                encoded = base64.b64decode(encoded_frame, validate=True)
                if not encoded or hashlib.sha256(encoded).hexdigest() != entry.get("sha256"):
                    raise ValueError("invalid frame checksum")
            except (ValueError, TypeError):
                omissions.append(f"failure_frame_invalid:{entry['run']}")
                continue
            if total_bytes + len(encoded) > MAX_DIAGNOSTIC_FRAME_BYTES:
                omissions.append("diagnostic_frames_exceeded_limit")
                break
            extension = "png" if entry.get("format") == "png" else "webp"
            if extension == "png" and not encoded.startswith(b"\x89PNG\r\n\x1a\n"):
                omissions.append(f"failure_frame_invalid:{entry['run']}")
                continue
            relative_path = f"screenshots/diagnostic/failure-{index + 1}.{extension}"
            target = stage / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(encoded)
            files.append(_file_record(stage, relative_path))
            metadata.append({**entry, "path": relative_path})
            total_bytes += len(encoded)

        source_dir = self.project_root / "probe_outputs"
        try:
            captured_at = datetime.fromisoformat(snapshot.captured_at).timestamp()
        except (TypeError, ValueError, OverflowError):
            omissions.append("diagnostic_frame_window_invalid")
            return {"files": files, "metadata": metadata}, omissions

        lower_bound = captured_at - MAX_DIAGNOSTIC_FRAME_LOOKBACK_SECONDS
        if snapshot.task_started_at is not None:
            try:
                task_started_at = float(snapshot.task_started_at)
            except (TypeError, ValueError):
                task_started_at = None
            if task_started_at is not None and task_started_at > 0:
                lower_bound = max(lower_bound, task_started_at)
        upper_bound = captured_at + DIAGNOSTIC_FRAME_CLOCK_SKEW_SECONDS

        matching_files: list[Path] = []
        candidates: list[tuple[Path, float]] = []
        try:
            for path in source_dir.glob("*.png"):
                if not path.is_file() or not path.stem.endswith(FAILURE_FRAME_SUFFIXES):
                    continue
                try:
                    modified_at = path.stat().st_mtime
                except OSError:
                    continue
                matching_files.append(path)
                if lower_bound <= modified_at <= upper_bound:
                    candidates.append((path, modified_at))
        except OSError:
            omissions.append("diagnostic_probe_directory_unavailable")
            return {"files": files, "metadata": metadata}, omissions

        candidates.sort(key=lambda item: item[1], reverse=True)
        if len(candidates) > MAX_DIAGNOSTIC_FRAME_COUNT - len(files):
            omissions.append("diagnostic_frames_count_limit")
        candidates = candidates[:max(0, MAX_DIAGNOSTIC_FRAME_COUNT - len(files))]

        for source, modified_at in candidates:
            try:
                # cv2.imread does not reliably handle non-ASCII Windows paths.
                frame = cv2.imdecode(
                    np.fromfile(source, dtype=np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )
                if frame is None:
                    raise ValueError("无法读取图片")
                encoded, image_meta = _encode_frame(
                    frame,
                    max_bytes=MAX_SINGLE_DIAGNOSTIC_FRAME_BYTES,
                )
                if encoded is None:
                    omissions.append(f"diagnostic_frame_exceeded_limit:{source.name}")
                    continue
                if total_bytes + len(encoded) > MAX_DIAGNOSTIC_FRAME_BYTES:
                    omissions.append("diagnostic_frames_exceeded_limit")
                    break

                relative_path = f"screenshots/diagnostic/{source.stem}.webp"
                output_path = stage / relative_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(encoded)
                files.append(_file_record(stage, relative_path))
                metadata.append(
                    {
                        "path": relative_path,
                        "source": source.name,
                        "captured_at": datetime.fromtimestamp(
                            modified_at
                        ).astimezone().isoformat(timespec="seconds"),
                        "original_resolution": image_meta.get("original_resolution"),
                        "exported_resolution": image_meta.get("exported_resolution"),
                        "format": image_meta.get("format", "webp"),
                    }
                )
                total_bytes += len(encoded)
            except (OSError, ValueError, cv2.error):
                omissions.append(f"diagnostic_frame_unavailable:{source.name}")
                continue

        if not candidates and not metadata:
            omissions.append(
                "diagnostic_frames_outside_window"
                if matching_files
                else "diagnostic_frames_unavailable"
            )
        return {"files": files, "metadata": metadata}, omissions

    def _normalize_description(self, description: str) -> str:
        normalized = " ".join(str(description).split())[:MAX_DESCRIPTION_CHARS]
        if not normalized:
            raise ValueError("请先填写问题现象")
        return self.redactor.redact(normalized)

    def _summary_text(
        self,
        report_id: str,
        snapshot: DiagnosticSnapshot,
        description: str,
        *,
        user_action: str = "",
    ) -> str:
        task_name = self.redactor.redact(snapshot.task.get("class", "未运行任务"))
        task_state = self.redactor.redact(snapshot.task.get("状态", "-"))
        phase = self.redactor.redact(snapshot.task.get("当前阶段", "-"))
        action_text = self.redactor.redact(user_action) if user_action else ""
        prefix = f"需要你处理：{action_text}\n" if action_text else ""
        return (
            f"{prefix}"
            "ok-bd2 标准问题报告\n"
            f"报告编号：{report_id}\n"
            f"生成时间：{snapshot.captured_at}\n"
            f"程序版本：{self.app_version}\n"
            f"问题现象：{description}\n"
            f"当前任务：{task_name}\n"
            f"任务状态：{task_state}\n"
            f"当前阶段：{phase}\n"
            f"安全暂停点：{'已确认' if snapshot.safe_point_reached else '未确认'}\n\n"
            "隐私说明：本报告仅包含受限运行信息、脱敏后的最近日志、自动附带的故障现场截图，"
            "以及用户选择附带的当前游戏窗口截图；"
            "不包含原始配置、环境变量、进程列表、用户名或机器名。\n"
        )

    def _redact_mapping(self, values: dict[str, Any]) -> dict[str, Any]:
        return {
            self.redactor.redact(key): (
                value
                if value is None or isinstance(value, bool | int | float)
                else self.redactor.redact(value)
            )
            for key, value in values.items()
        }

    def capture_logs(self, captured_at):
        # Snapshot timestamps serialize microseconds; event clocks may retain finer fractions.
        cutoff = timestamp(captured_at) + 1e-6
        evidence = evidence_for(self.project_root)
        frozen_frames = {}
        for failure in evidence["failures"]:
            frames = failure.pop("frames", [])
            frozen_frames[failure["run"]] = [frame.get("data") for frame in frames]
            failure["frames"] = [
                {key: value for key, value in frame.items() if key != "data"}
                for frame in frames
            ]
            saved_files = failure["logs"]["files"]
            if "recent-digest.json" in saved_files:
                saved_files["recent-digest.json"] = json.loads(saved_files["recent-digest.json"])
        evidence = redact_tree(evidence, self.redactor)
        events = [event for event in evidence["events"] if event["time"] <= cutoff]
        while len(encode_json(events)) > 128 * 1024:
            events.pop(0)
            if "report_trace_byte_limit" not in evidence["omissions"]:
                evidence["omissions"].append("report_trace_byte_limit")
        saved = [failure for failure in evidence["failures"] if failure["time"] <= cutoff]
        failures, frozen_files, frozen_sources = [], {}, []
        for index, failure in enumerate(saved[-5:]):
            prefix = f"failure-{index + 1}"
            stored = failure["logs"]
            locations = {}
            for name, text in stored["files"].items():
                target = f"{prefix}-{name}"
                if name == "recent-digest.json":
                    saved_digest = text
                    for incident in saved_digest.get("incidents", []):
                        for field in ("first_event", "last_event", "context_first", "context_last"):
                            if incident.get(field):
                                reference = incident[field]
                                reference["file"] = f"{prefix}-{reference['file']}"
                    text = json.dumps(saved_digest, ensure_ascii=False, separators=(",", ":"))
                frozen_files[target] = text
                locations[name] = "logs/" + target
            frozen_sources.extend(stored["sources"])
            failures.append(
                {
                    **{key: value for key, value in failure.items() if key != "logs"},
                    "files": locations,
                    "omissions": stored["omissions"],
                }
            )
        remaining = MAX_LOG_BYTES - sum(len(text.encode("utf-8")) for text in frozen_files.values())
        flushed = flush_ok_logging()
        try:
            logs = collect(
                sources_for(self.project_root),
                cutoff,
                self.redactor,
                budget=remaining,
                anchors=failures,
            )
        except Exception as exc:
            # Export a bounded tail even if digest generation fails.
            logs = {
                "files": {},
                "sources": [],
                "omissions": [f"digest_failed:{type(exc).__name__}"],
            }
            for path in _active_log_candidates(self.project_root)[:1]:
                text = self.redactor.redact(_read_tail(path, min(remaining, 256 * 1024)))
                logs["files"]["recent.log"] = text
                logs["sources"].append(path.name)
                logs["omissions"].append("fallback_tail_time_unverified")
        logs["files"].update(frozen_files)
        logs["sources"] = list(dict.fromkeys(logs["sources"] + frozen_sources))
        logs["omissions"].extend(evidence["omissions"])
        # Keep image payloads out of text redaction, logs and state JSON exports.
        # Round-robin gives each retained failure a primary frame before extras.
        logs["failure_frames"] = [
            {**failure["frames"][index], "run": failure["run"], "task": failure["task"],
             "data": frozen_frames[failure["run"]][index]}
            for index in range(FAILURE_FRAME_COUNT)
            for failure in reversed(saved[-5:])
            if index < len(failure.get("frames", ()))
        ]
        if not flushed:
            logs["omissions"].append("log_flush_incomplete")
        if "recent-digest.json" in logs["files"]:
            digest = json.loads(logs["files"]["recent-digest.json"])
            digest["runtime_failures"] = [
                {
                    "time": f["time"],
                    "occurred_at": f["occurred_at"],
                    "task": f["task"],
                    "run": f["run"],
                    "parent_task": f.get("parent_task"),
                    "event": f["event"],
                    "stage_preview": str(f["info"].get("当前阶段", f["info"].get("阶段", "")))[
                        :200
                    ],
                    "count": f["count"],
                    "files": f["files"],
                }
                for f in failures
            ]
            digest["failure_details"] = "state/failures.json"
            digest["frozen_overlap"] = (
                "Frozen failure files may repeat current sources; correlate source byte ranges "
                "within each source size/time coverage. "
                "Frozen copies preserve pre-rotation evidence."
            )
            for field in ("minutes", "repeats"):
                while len(encode_json(digest)) > MAX_DIGEST_BYTES and digest[field]:
                    digest[field].pop(0)
                    digest[field + "_truncated"] = True
            logs["files"]["recent-digest.json"] = json.dumps(
                digest, ensure_ascii=False, separators=(",", ":")
            )
        return logs, events, failures


def flush_ok_logging(timeout: float = 1.0) -> bool:
    """Best-effort bounded flush without stopping ok-script's log listener."""

    try:
        import ok.util.logger as logger_module

        queue_handler = getattr(logger_module, "_queue_handler", None)
        log_queue = getattr(queue_handler, "queue", None)
        deadline = time.monotonic() + max(0.0, timeout)
        while log_queue is not None and getattr(log_queue, "unfinished_tasks", 0):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        file_handler = getattr(logger_module, "_file_handler", None)
        if file_handler is not None:
            file_handler.flush()
        return True
    except Exception:
        return False


def _active_log_candidates(project_root: Path) -> list[Path]:
    candidates: list[Path] = []
    try:
        import ok.util.logger as logger_module

        file_handler = getattr(logger_module, "_file_handler", None)
        active_path = getattr(file_handler, "baseFilename", None)
        if active_path:
            candidates.append(Path(active_path))
    except Exception:
        pass

    log_dir = project_root / "logs"
    candidates.extend(
        [
            log_dir / "ok-script.log",
            log_dir / "ok-bd2.log",
            log_dir / "ok-bd2_error.log",
        ]
    )
    result: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key in seen or not resolved.is_file():
            continue
        seen.add(key)
        result.append(resolved)
    return result


def _read_tail(path: Path, limit: int) -> str:
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        start = max(0, size - limit)
        stream.seek(start)
        raw = stream.read(limit)
    text = raw.decode("utf-8", errors="replace")
    if start > 0 and "\n" in text:
        text = text.split("\n", 1)[1]
    return text


def _encode_frame(
    frame,
    *,
    max_bytes: int = MAX_SCREENSHOT_BYTES,
    lossless: bool = False,
) -> tuple[bytes | None, dict[str, Any]]:
    image = frame.copy()
    height, width = image.shape[:2]
    original_resolution = f"{width}x{height}"
    if lossless:
        success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        included = bool(success and len(encoded) <= max_bytes)
        return (encoded.tobytes() if included else None), {
            "included": included,
            "original_resolution": original_resolution,
            "exported_resolution": original_resolution,
            "format": "png",
            "lossless": True,
        }
    attempts = SCREENSHOT_ENCODE_ATTEMPTS
    for max_width, quality in attempts:
        candidate = image
        if width > max_width:
            ratio = max_width / width
            candidate = cv2.resize(
                image,
                (max_width, max(1, round(height * ratio))),
                interpolation=cv2.INTER_AREA,
            )
        success, encoded = cv2.imencode(
            ".webp",
            candidate,
            [cv2.IMWRITE_WEBP_QUALITY, quality],
        )
        if success and len(encoded) <= max_bytes:
            exported_height, exported_width = candidate.shape[:2]
            return encoded.tobytes(), {
                "included": True,
                "original_resolution": original_resolution,
                "exported_resolution": f"{exported_width}x{exported_height}",
                "format": "webp",
                "quality": quality,
            }
    return None, {
        "included": False,
        "original_resolution": original_resolution,
    }


def _new_report_id() -> str:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return f"RPT-{timestamp}-{secrets.token_hex(4).upper()}"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _file_record(stage: Path, relative_path: str) -> dict[str, Any]:
    path = stage / relative_path
    return {
        "path": relative_path,
        "size": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
