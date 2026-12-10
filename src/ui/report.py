import base64
import threading
from datetime import datetime
from functools import partial
from pathlib import Path

from ok import og
from ok.ui.qt.kit import Button, Card, Dialog, Label, Pill, ProgressRing, Switch
from ok.ui.qt.widget.CustomTab import CustomTab
from ok.util.explorer import reveal_in_explorer
from PySide6.QtCore import QObject, QSize, Qt, Signal, Slot
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPlainTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.compat.startup import scheduled_start_failures
from src.diagnostics.bundle import MAX_DESCRIPTION_CHARS, ReportBundleBuilder
from src.diagnostics.gc_guard import worker_gc_guard
from src.diagnostics.report_session import ReportSession
from src.diagnostics.service import DiagnosticsManager
from src.executor_guard import legacy_guard
from src.ui.task_icons import icon_path
from src.ui.text import tr

REPORTS = Path("logs/reports")


class ReportFlow(QObject):
    """Own the pause and the background job across main-window recreation."""

    changed = Signal()
    session_active = Signal(bool)
    completed = Signal(str, object, str)

    def __init__(self, state):
        super().__init__(state)
        self.state = state
        self.session = None
        self.result = None
        self.busy = False
        self.message = ""
        self.description = ""
        self.include = False
        self.interrupted = sorted(REPORTS.glob(".pending-*"))
        self.completed.connect(self.on_completed)

    def run_job(self, action, work):
        self.busy = True
        self.changed.emit()

        def run():
            with worker_gc_guard():
                try:
                    result = work()
                except Exception as error:
                    self.completed.emit(action, None, str(error) or type(error).__name__)
                else:
                    self.completed.emit(action, result, "")

        threading.Thread(target=run, name=f"BD2Report-{action}", daemon=True).start()

    def prepare(self, executor, failure):
        if self.busy or self.session or og.app.start_controller.starting:
            return
        self.session = ReportSession(
            DiagnosticsManager(project_root=Path.cwd(), output_dir=REPORTS,
                               app_version=str(og.config["version"])),
            executor, og.device_manager, self.state.evidence,
            lambda: legacy_guard().blocking_message(force=True),
        )
        self.result = None
        self.description = ""
        self.message = tr("正在记录现场…")
        og.app.diagnostic_pause = True
        self.session_active.emit(True)
        self.run_job("prepare", partial(self.session.prepare, failure))

    def build(self):
        if self.session and not self.busy and not self.result:
            self.message = tr("正在整理诊断日志…")
            self.run_job("build", partial(self.session.build, self.description, self.include))

    def recover(self):
        if self.busy or self.session or not self.interrupted:
            return
        builder = ReportBundleBuilder(project_root=Path.cwd(), output_dir=REPORTS,
                                      app_version=str(og.config["version"]))
        self.message = tr("正在整理诊断日志…")
        self.result = None
        self.run_job("recover", partial(builder.recover_logs, self.interrupted[-1]))

    @Slot(str, object, str)
    def on_completed(self, action, result, error):
        self.busy = False
        self.message = error
        if action == "prepare":
            if error:
                self.finish(False)
                return
            else:
                self.include = result.frame is not None
                self.message = "；".join(result.warnings)
        elif not error:
            self.result = result
            copied = self.copy_message()
            revealed = self.reveal_report(result.archive_path)
            self.message = tr("报告已生成。")
            self.message += tr("反馈文案已复制。") if copied else tr("请手动复制反馈文案。")
            if not revealed:
                self.message += tr("请手动打开报告目录。")
            if action == "recover":
                try:
                    self.interrupted[-1].unlink(missing_ok=True)
                except OSError:
                    self.message += tr("补报标记清理失败。")
                else:
                    self.interrupted.pop()
            context = result.manifest["report_context"]
            if context.get("failure_evidence_available"):
                self.state.mark_reported(context["failure_run"])
            elif context.get("failure_run"):
                self.message += tr("选定故障的证据已过期，保留待处理提醒。")
        self.changed.emit()

    def finish(self, resume):
        if not self.session or self.busy:
            return
        try:
            self.session.finish(resume)
        except ValueError as error:
            self.message = str(error)
        else:
            self.session = None
            og.app.diagnostic_pause = False
            self.session_active.emit(False)
        self.changed.emit()

    def copy_message(self):
        try:
            QApplication.clipboard().setText(self.result.group_message)
            return QApplication.clipboard().text() == self.result.group_message
        except Exception:
            return False

    @staticmethod
    def reveal_report(path):
        try:
            return path.is_file() and reveal_in_explorer(path.resolve())
        except Exception:
            return False


def frame_pixmap(frame):
    import cv2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888))


class ReportTab(CustomTab):
    name = "问题报告"
    icon = icon_path("page-report")

    def __init__(self):
        super().__init__()
        self.flow = None
        self.failure = None
        self.shown_snapshot = None
        self.vBoxLayout.setSpacing(12)
        self.add_widget(Label(tr(self.name), "title"))
        capture_card = Card()
        layout = QVBoxLayout(capture_card)
        self.pending = Label(tr("记录游戏现场并暂停执行器"), "strong", word_wrap=True)
        self.pending.setTextFormat(Qt.PlainText)
        layout.addWidget(self.pending)
        row = QHBoxLayout()
        self.capture = Button(tr("记录现场"), "camera", "primary")
        self.capture.clicked.connect(self.open_report)
        self.recover = Button(tr("生成纯日志补报"), "bug")
        self.recover.clicked.connect(lambda: self.flow.recover())
        self.ignore = Button(tr("忽略"), size="small")
        self.ignore.clicked.connect(self.ignore_failure)
        self.spinner = ProgressRing()
        for widget in (self.capture, self.recover, self.ignore, self.spinner):
            row.addWidget(widget)
        row.addStretch()
        layout.addLayout(row)
        self.add_widget(capture_card)
        self.status = Label(role="secondary", word_wrap=True)
        self.status.setTextFormat(Qt.PlainText)
        self.add_widget(self.status)

        self.form = Card()
        form = QVBoxLayout(self.form)
        form.addWidget(Label(tr("现场证据"), "strong"))
        self.evidence_row = QHBoxLayout()
        self.thumbs = QHBoxLayout()
        form.addLayout(self.evidence_row)
        form.addLayout(self.thumbs)
        self.live = QWidget()
        live = QVBoxLayout(self.live)
        live.setContentsMargins(0, 0, 0, 0)
        self.preview = Label()
        live.addWidget(self.preview)
        option = QHBoxLayout()
        option.addWidget(Label(tr("附带此刻画面")))
        self.include = Switch()
        self.include.toggled.connect(self.update_draft)
        option.addWidget(self.include)
        option.addStretch()
        live.addLayout(option)
        form.addWidget(self.live)
        form.addWidget(Label(tr("问题描述"), "strong"))
        self.description = QPlainTextEdit()
        self.description.setPlaceholderText(tr("当时在做什么？画面停在哪里？"))
        self.description.setFixedHeight(88)
        self.description.textChanged.connect(self.update_draft)
        form.addWidget(self.description)
        actions = QHBoxLayout()
        self.count = Label(role="caption")
        actions.addWidget(self.count, 1)
        self.save = Button(tr("生成诊断 ZIP"), "bug", "primary")
        self.save.clicked.connect(lambda: self.flow.build())
        actions.addWidget(self.save)
        form.addLayout(actions)
        self.add_widget(self.form)

        self.result_card = Card()
        result = QVBoxLayout(self.result_card)
        self.result_path = Label(role="strong", word_wrap=True)
        result.addWidget(self.result_path)
        buttons = QHBoxLayout()
        for title, icon, callback in ((tr("在文件夹中显示 ZIP"), "folder", self.reveal),
                                      (tr("再次复制文案"), "chat", self.copy)):
            button = Button(title, icon)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        buttons.addStretch()
        result.addLayout(buttons)
        self.add_widget(self.result_card)
        controls = QHBoxLayout()
        self.keep = Button(tr("保持暂停"))
        self.resume = Button(tr("继续原任务"), "play")
        self.keep.clicked.connect(lambda: self.flow.finish(False))
        self.resume.clicked.connect(lambda: self.flow.finish(True))
        controls.addWidget(self.keep)
        controls.addWidget(self.resume)
        controls.addStretch()
        self.addLayout(controls)
        self.add_widget(Label(tr("最近报告"), "subtitle"))
        self.recent = QVBoxLayout()
        self.addLayout(self.recent)
        self.update_recent()
        self.schedule_heading = Label(tr(tr("计划任务启动失败")), "subtitle")
        self.add_widget(self.schedule_heading)
        self.schedule_failures = QVBoxLayout()
        self.addLayout(self.schedule_failures)
        self.refresh_schedule_failures()
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_schedule_failures()

    def refresh_schedule_failures(self):
        self.clear_row(self.schedule_failures)
        records = scheduled_start_failures()
        self.schedule_heading.setVisible(bool(records))
        for record in records:
            details = record.get("details") or {}
            code = details.get("退出码", "—") if isinstance(details, dict) else "—"
            time_label = datetime.fromtimestamp(record["finished"]).strftime("%Y-%m-%d %H:%M")
            text = tr(tr("{time} · {task} · 退出码 {code}\n{reason}")).format(
                time=time_label, task=record["task"], code=code, reason=record.get("status", ""),
            )
            label = Label(text, "secondary", word_wrap=True)
            label.setTextFormat(Qt.PlainText)
            self.schedule_failures.addWidget(label)

    def bind_state(self, state):
        first_window = not hasattr(state, "report_flow")
        if first_window:
            state.report_flow = ReportFlow(state)
        self.flow = state.report_flow
        self.flow.changed.connect(self.refresh)
        state.changed.connect(self.refresh)
        self.refresh()
        if first_window and self.flow.interrupted:
            dialog = Dialog(self.window(), tr("上次报告准备时进程退出"),
                            tr("可以使用上次的崩溃日志和运行日志生成补报。"),
                            tr("生成纯日志补报"), tr("稍后"))
            dialog.accepted.connect(self.flow.recover)
            dialog.accepted.connect(dialog.deleteLater)
            dialog.rejected.connect(dialog.deleteLater)
            dialog.open()

    @property
    def session(self):
        return self.flow.session if self.flow else None

    def open_report(self, checked=False, failure=None):
        if self.flow:
            self.flow.prepare(self.executor, failure or self.failure)

    def ignore_failure(self):
        if self.failure:
            self.flow.state.acknowledge(self.failure["run"])

    def copy(self):
        copied = self.flow.copy_message()
        self.status.setText(tr("反馈文案已复制。") if copied else tr("复制失败，请重试。"))
        self.status.show()

    def reveal(self):
        path = self.flow.result.archive_path
        if not self.flow.reveal_report(path):
            self.status.setText(tr("请打开 {path}").format(path=path.resolve()))
            self.status.show()

    def update_draft(self):
        if self.flow:
            self.flow.description = self.description.toPlainText()
            self.flow.include = self.include.isChecked()
        size = len(self.description.toPlainText().strip())
        self.count.setText(tr("{size} / {limit} 字 · 至少 5 字").format(
            size=size, limit=MAX_DESCRIPTION_CHARS))
        self.save.setEnabled(bool(self.flow and not self.flow.busy
                                  and 5 <= size <= MAX_DESCRIPTION_CHARS))

    def refresh(self):
        flow = self.flow
        records = flow.state.unresolved() if flow else []
        self.failure = records[-1] if records else None
        text = tr("记录游戏现场并暂停执行器")
        if self.failure:
            from src.ui.failure_alert import failure_detail

            rec = self.failure
            when = datetime.fromtimestamp(rec["time"]).strftime("%H:%M")
            text = f"{when}　{tr(rec['task_name'])} · {failure_detail(rec)}"
        self.pending.setText(text)
        self.capture.setText(tr("记录现场并开始") if self.failure else tr("记录现场"))
        self.capture.setEnabled(bool(flow and not flow.busy and not self.session))
        self.recover.setVisible(bool(flow and flow.interrupted and not self.session))
        self.recover.setEnabled(bool(flow and not flow.busy))
        self.ignore.setVisible(bool(self.failure and not self.session))
        busy = bool(flow and flow.busy)
        self.spinner.setVisible(busy)
        self.status.setText(flow.message if flow else "")
        self.status.setVisible(bool(self.status.text()))
        snapshot = self.session.snapshot if self.session and not busy else self.shown_snapshot
        result = flow.result if flow else None
        if snapshot is not self.shown_snapshot:
            self.shown_snapshot = snapshot
            if snapshot:
                self.show_snapshot(snapshot)
        ready = bool(self.session and snapshot)
        if not ready:
            self.live.hide()
        self.form.setVisible(bool(ready and not result))
        self.form.setEnabled(not busy)
        self.keep.setVisible(ready)
        self.resume.setVisible(ready)
        self.keep.setEnabled(not busy)
        self.resume.setEnabled(bool(ready and not busy and self.session.can_resume()))
        self.result_card.setVisible(bool(result))
        if result:
            self.result_path.setText(result.archive_path.name)
            self.update_recent()
        if not self.session:
            self.shown_snapshot = None

    @staticmethod
    def clear_row(layout):
        while layout.count():
            item = layout.takeAt(0)
            if widget := item.widget():
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def show_snapshot(self, snap):
        self.clear_row(self.evidence_row)
        self.clear_row(self.thumbs)
        logs = snap.logs or {}
        frames = [f for f in logs.get("failure_frames", ()) if f.get("data")]
        files = logs.get("files", {})
        chips = [tr("故障截图 ×{count}").format(count=len(frames)),
                 tr("运行事件 ×{count}").format(count=len(snap.runtime_events))]
        if any(name.endswith("incidents.log") for name in files):
            chips.append(tr("incidents.log 已留存"))
        if any(name.endswith("recent.log") for name in files):
            chips.append(tr("运行日志"))
        for text in chips:
            self.evidence_row.addWidget(Pill(text))
        self.evidence_row.addStretch()
        for frame in frames[:4]:
            pixmap = QPixmap()
            if not pixmap.loadFromData(base64.b64decode(frame["data"])):
                continue
            thumb = QToolButton()
            thumb.setIcon(QIcon(pixmap))
            thumb.setIconSize(QSize(96, 60))
            thumb.setToolTip(tr(frame.get("reason", "故障截图")))
            thumb.clicked.connect(partial(self.show_image, pixmap))
            self.thumbs.addWidget(thumb)
        self.thumbs.addStretch()
        self.live.setVisible(snap.frame is not None)
        if snap.frame is not None:
            self.preview.setPixmap(frame_pixmap(snap.frame).scaled(
                480, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.preview.clear()
        description, include = self.flow.description, self.flow.include
        self.description.setPlainText(description)
        self.include.setChecked(include)
        self.update_draft()

    def show_image(self, pixmap, checked=False):
        width = min(780, self.window().width() - 64)
        dialog = Dialog(self, tr("故障截图"), ok_text=tr("关闭"), width=width)
        view = Label()
        view.setPixmap(pixmap.scaled(width - 48, self.window().height() - 180,
                                     Qt.KeepAspectRatio, Qt.SmoothTransformation))
        dialog.body.addWidget(view)
        dialog.set_cancel_visible(False)
        dialog.accepted.connect(dialog.deleteLater)
        dialog.rejected.connect(dialog.deleteLater)
        dialog.open()

    def update_recent(self):
        self.clear_row(self.recent)
        files = []
        for path in REPORTS.glob("*.zip"):
            try:
                files.append((path.stat(), path))
            except OSError:
                continue
        for stat, path in sorted(files, key=lambda item: item[0].st_mtime, reverse=True)[:3]:
            card = Card()
            row = QHBoxLayout(card)
            when = datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M")
            row.addWidget(Label(path.name, "strong"), 1)
            row.addWidget(Label(f"{when} · {stat.st_size / 1024:.0f} KB", "caption"))
            button = Button(tr("打开目录"), "folder", size="small")
            button.clicked.connect(lambda checked=False, p=path: ReportFlow.reveal_report(p))
            row.addWidget(button)
            self.recent.addWidget(card)
        if not files:
            self.recent.addWidget(Label(tr("还没有生成过报告"), "secondary"))
