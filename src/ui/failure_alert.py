import time
from html import escape

from ok import Config, og
from ok.core.events import communicate
from ok.ui.qt.kit import Button, Dialog, Label, StatusDot, theme
from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout

from src.tasks.run_history import day_start_ts
from src.tasks.today import find_batch, today_summary
from src.ui.daily import DailyTab
from src.ui.report import ReportTab
from src.ui.segment_bar import SegmentBar, daily_states
from src.ui.task_icons import FAILURE_PROMPT_OPTION, GROUPS


def failure_detail(record):
    info = record.get("info", {})
    return str(next((info[k] for k in ("失败", "Error", "状态") if info.get(k) not in
                     (None, "", "-")), "任务执行失败"))


class FailureState(QObject):
    received = Signal(object)
    succeeded = Signal(str, float)
    changed = Signal()

    def __init__(self, evidence, ledger=None):
        super().__init__()
        self.ledger = (ledger if ledger is not None
                       else Config("bd2_failure_ledger", {"records": []}))
        self.evidence = evidence
        self.received.connect(self.record)
        self.succeeded.connect(self.supersede)
        evidence.failure_notifier = self.received.emit
        evidence.success_notifier = self.succeeded.emit
        self.rollover = QTimer(self)
        self.rollover.setSingleShot(True)
        self.rollover.timeout.connect(self.archive)
        self.archive()

    def archive(self):
        anchor = day_start_ts()
        self.resolve("archived", lambda row: row["time"] < anchor)
        self.rollover.start(max(1, int((anchor + 86400 - time.time()) * 1000) + 100))

    def unresolved(self):
        return [r for r in self.ledger["records"] if r["status"] == "open"
                and r["time"] >= day_start_ts()]

    def record(self, record):
        rows = self.ledger["records"]
        if any(r["run"] == record["run"] for r in rows):
            return
        self.ledger["records"] = [*rows, {**record, "status": "open"}][-100:]
        self.changed.emit()

    def resolve(self, status, match):
        rows = self.ledger["records"]
        updated = [{**r, "status": status} if r["status"] == "open" and match(r) else r
                   for r in rows]
        if updated != rows:
            self.ledger["records"] = updated
            self.changed.emit()

    def acknowledge(self, run):
        self.resolve("acknowledged", lambda r: r["run"] == run)

    def mark_reported(self, run):
        self.resolve("reported", lambda r: r["run"] == run)

    def supersede(self, task, finished):
        self.resolve("superseded", lambda r: r["task"] == task and r["time"] <= finished)


class _ElidedLabel(Label):
    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint

    def paintEvent(self, event):
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideRight, rect.width())
        painter = QPainter(self)
        self.style().drawItemText(
            painter, rect, Qt.AlignLeft | Qt.AlignVCenter, self.palette(),
            self.isEnabled(), text, self.foregroundRole(),
        )


class FailureBanner(QFrame):
    def __init__(self, window, state):
        super().__init__(parent=window)
        self.state = state
        self.host = window
        self.report = window.findChild(ReportTab)
        self.daily = window.findChild(DailyTab)
        self.report.bind_state(state)
        self.record = None
        self.prompted = set()
        self.tray_run = None
        self.setObjectName("bd2RunStrip")
        self.setFixedHeight(40)
        self.dot = StatusDot()
        self.step = Label(role="mono")
        self.summary = _ElidedLabel(role="strong")
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setMinimumWidth(0)
        self.bar = SegmentBar()
        self.tally = Label(role="caption")
        self.issue = Label(role="caption")
        self.has_progress = False
        self.generate = Button("生成报告", "bug", size="small")
        self.generate.setToolTip("生成报告")
        self.generate.setAccessibleName("生成报告")
        self.dismiss = Button("", "x", "subtle", size="small")
        self.dismiss.setToolTip("标记此问题为已知晓")
        self.dismiss.setAccessibleName(self.dismiss.toolTip())
        row = QHBoxLayout(self)
        row.setContentsMargins(24, 0, 24, 0)
        row.setSpacing(8)
        for widget in (self.dot, self.step, self.summary, self.bar, self.tally):
            row.addWidget(widget)
        row.addStretch(1)
        for widget in (self.issue, self.generate, self.dismiss):
            row.addWidget(widget)
        self.generate.clicked.connect(self.open_report)
        self.dismiss.clicked.connect(self.acknowledge)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        self.prompt = QTimer(self)
        self.prompt.setSingleShot(True)
        self.prompt.timeout.connect(self.offer_report)
        for signal in (communicate.task, communicate.task_done, communicate.executor_paused,
                       communicate.global_config):
            signal.connect(self.schedule_refresh)
        self.destroyed.connect(
            lambda: communicate.disconnect_where(lambda cb: getattr(cb, "__self__", None) is self)
        )
        state.changed.connect(self.refresh)
        theme.changed.connect(self.apply_theme)
        window.stack.currentChanged.connect(self.schedule_refresh)
        window.content_layer.layout().insertWidget(0, self)
        self.apply_theme()
        self.refresh()

    def apply_theme(self):
        self.setStyleSheet(
            f"QFrame#bd2RunStrip {{ background: transparent; border: none;"
            f" border-bottom: 1px solid {theme.color('separator').name()}; }}"
        )
        self.issue.setStyleSheet(f"color: {theme.color('danger').name()};")
        self.schedule_refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_width()

    def minimumSizeHint(self):
        # The strip drops optional controls as it shrinks; its wide layout must not size the window.
        return QSize(0, self.height())

    def fit_width(self):
        width = self.width()
        self.bar.setVisible(self.has_progress and width >= 460)
        self.bar.setFixedWidth(248 if width >= 760 else 170)
        self.tally.setVisible(self.has_progress and bool(self.tally.text()) and width >= 760)
        self.summary.setMaximumWidth(320 if width >= 600 else 180)
        self.generate.setText("生成报告" if width >= 600 else "")

    def progress_title(self, running, batch):
        summary = today_summary(og.executor)
        states = daily_states(summary, running, batch)
        self.bar.set_states(states)
        enabled = [item for item in summary["items"] if item["enabled"]]
        labels = [states[item["key"]][0] for item in enabled]
        self.tally.setText(" · ".join(
            f"{name} {labels.count(name)}" for name in ("已完成", "跳过") if name in labels
        ))
        for label in ("执行中", "待执行"):
            if label in labels:
                index = labels.index(label)
                self.step.setText(f"{index + 1}/{len(enabled)}")
                name = enabled[index]["name"]
                return name if label == "执行中" else f"下一项 · {name}"
        self.step.setText(f"{len(enabled)}/{len(enabled)}" if enabled else "")
        return "收尾中" if enabled else "准备日常任务"

    def schedule_refresh(self, *_):
        if not self.timer.isActive() or self.timer.remainingTime() > 150:
            self.timer.start(150)

    def refresh(self):
        records = self.state.unresolved()
        self.record = records[-1] if records else None
        running = og.executor.current_task
        batch = find_batch(og.executor)
        active = running is not None and running is batch
        on_daily_page = self.host.stack.currentWidget() is self.daily
        self.setVisible(bool(records) or (active and not on_daily_page))
        self.generate.setVisible(bool(records))
        self.dismiss.setVisible(bool(records))
        daily_names = GROUPS["日常/周常"][2]
        for page, visible in ((self.daily, any(r["task"] in daily_names for r in records)),
                              (self.report, bool(records))):
            key = page.objectName()
            self.host.navigation.set_badge(key, visible)
            self.host.navigation.item(key).dot.setStyleSheet(
                f"background: {theme.color('danger').name()}; border-radius: 3px;"
            )
        if records or active:
            rec = self.record
            paused = active and bool(og.executor.paused)
            self.has_progress = bool(active or rec["task"] in daily_names)
            if self.has_progress:
                title = self.progress_title(running, batch)
            if rec:
                detail = f"{rec['task_name']}失败 · {failure_detail(rec)}"
                self.issue.setText(f"{len(records)} 个问题")
                self.issue.setToolTip(detail)
                self.generate.setToolTip(f"生成报告 · {detail}")
                if not active:
                    title = detail
            if paused:
                title = f"已暂停 · {title}"
            self.dot.set_tone(("warning" if paused else "accent") if active else "danger")
            self.step.setVisible(active and bool(self.step.text()))
            self.issue.setVisible(active and bool(rec))
            self.summary.setText(title)
            self.summary.setToolTip(title)
            self.summary.setAccessibleName(title)
            self.fit_width()
            offer = (rec and rec["run"] not in self.prompted
                     and self.host.basic_global_config.get(FAILURE_PROMPT_OPTION, True))
            if offer and not self.prompt.isActive():
                self.prompt.start(300)
        if active or (records and offer):
            self.timer.start(1500)

    def acknowledge(self):
        if self.record:
            self.state.acknowledge(self.record["run"])

    def open_report(self, checked=False, record=None):
        self.host.switch_to(self.report)
        self.report.open_report(failure=record or self.record)

    def offer_report(self):
        rec = self.record
        if not rec or rec["run"] in self.prompted or self.report.session:
            return
        if not self.host.basic_global_config.get(FAILURE_PROMPT_OPTION, True):
            return
        if not self.host.isVisible() or self.host.isMinimized():
            if self.tray_run != rec["run"]:
                self.host.tray.showMessage("任务失败", rec["task_name"])
                self.tray_run = rec["run"]
            return
        if (og.executor.current_task or og.app.start_controller.starting
                or any(t.enabled or getattr(t, "_start_after_login", False)
                       for t in og.executor.onetime_tasks)
                or QApplication.activeModalWidget()
                or any(d.isVisible() for d in self.host.findChildren(Dialog))):
            return
        self.prompted.add(rec["run"])
        self.state.evidence.report_action("prompt_offered", rec["run"])
        logs = "，含 incidents.log" if rec["has_incidents_log"] else ""
        body = (f"{escape(failure_detail(rec))}<br><br>已留存 {rec['screenshots']} 张故障截图"
                f"{logs}。")
        dialog = Dialog(self.host, f"{rec['task_name']}执行失败", body,
                        "立即生成问题报告", "暂不生成", width=500)
        dialog.message_label.setTextFormat(Qt.RichText)
        dialog.accepted.connect(lambda: self.open_report(record=rec))
        dialog.accepted.connect(dialog.deleteLater)
        dialog.rejected.connect(dialog.deleteLater)
        dialog.open()
