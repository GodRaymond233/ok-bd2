import time
from html import escape

from ok import Config, og
from ok.core.events import communicate
from ok.ui.qt.kit import Button, Dialog, Label, StatusDot, theme
from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout

from src.tasks.BaseBD2Task import task_info_snapshot
from src.tasks.run_history import day_start_ts
from src.tasks.today import find_batch, today_summary
from src.ui.daily import DailyTab
from src.ui.report import ReportTab
from src.ui.segment_bar import SegmentBar, daily_states
from src.ui.task_icons import FAILURE_PROMPT_OPTION, GROUPS
from src.ui.text import tr
from src.ui.widgets import ElidedLabel
from src.utils.user_action_hint import USER_ACTION_KEY


def failure_detail(record):
    info = record.get("info", {})
    keys = (USER_ACTION_KEY, "失败原因", "Error", "失败", "状态")
    return tr(str(next((info[k] for k in keys if info.get(k) not in (None, "", "-")),
                       "任务执行失败")))


class FailureState(QObject):
    """Persist and broadcast daily task failure records from runtime evidence.

    @param evidence ``RuntimeEvidence`` instance emitting failure and success callbacks.
    @param ledger Optional backing ``Config`` mapping; defaults to ``bd2_failure_ledger``.
    """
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

    def mark_prompted(self, run):
        rows = self.ledger["records"]
        updated = [{**r, "prompted": True} if r["run"] == run and not r.get("prompted") else r
                   for r in rows]
        if updated != rows:
            self.ledger["records"] = updated

    def supersede(self, task, finished):
        self.resolve("superseded", lambda r: r["task"] == task and r["time"] <= finished)


class FailureBanner(QFrame):
    def __init__(self, window, state):
        super().__init__(parent=window)
        self.state = state
        self.host = window
        self.report = window.findChild(ReportTab)
        self.daily = window.findChild(DailyTab)
        self.report.bind_state(state)
        if self.daily is not None:
            self.daily.bind_failures(state, self.open_report)
        self.record = None
        self.shown = None
        self.prompted = set()
        self.tray_run = None
        self.setObjectName("bd2RunStrip")
        self.setFixedHeight(40)
        self.dot = StatusDot()
        self.step = Label(role="mono")
        self.summary = ElidedLabel(role="strong")
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setMinimumWidth(0)
        self.bar = SegmentBar()
        self.tally = Label(role="caption")
        self.issue = Label(role="caption")
        self.has_progress = False
        self.generate = Button(tr("生成报告"), "bug", size="small")
        self.generate.setToolTip(tr("生成报告"))
        self.generate.setAccessibleName(tr("生成报告"))
        self.dismiss = Button("", "x", "subtle", size="small")
        self.dismiss.setToolTip(tr("标记此问题为已知晓"))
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
        # Host assumes ok-script exposes stack, content_layer, navigation, and ReportTab/DailyTab.
        # DailyTab is optional; ReportTab must be present on the mounted window.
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
        self.generate.setText(tr("生成报告") if width >= 600 else "")

    def progress_title(self, running, batch):
        summary = today_summary(og.executor)
        states = daily_states(summary, running, batch)
        self.bar.set_states(states)
        enabled = [item for item in summary["items"] if item["enabled"]]
        labels = [states[item["key"]][0] for item in enabled]
        self.tally.setText(" · ".join(
            f"{tr(name)} {labels.count(name)}" for name in ("已完成", "跳过") if name in labels
        ))
        if running is batch and batch is not None:
            waiting = task_info_snapshot(batch).get("后台等待")
            if waiting:
                self.step.clear()
                return waiting
        for label in ("执行中", "待执行"):
            if label in labels:
                index = labels.index(label)
                self.step.setText(f"{index + 1}/{len(enabled)}")
                item = enabled[index]
                name = tr(states[item["key"]][2] or item["name"])
                return name if label == "执行中" else tr("下一项 · {name}").format(name=name)
        self.step.setText(f"{len(enabled)}/{len(enabled)}" if enabled else "")
        return tr("收尾中") if enabled else tr("准备日常任务")

    def schedule_refresh(self, *_):
        if not self.timer.isActive() or self.timer.remainingTime() > 150:
            self.timer.start(150)

    def refresh(self):
        records = self.state.unresolved()
        self.record = records[-1] if records else None
        running = getattr(og.executor, "current_task", None)
        batch = find_batch(og.executor)
        active = running is not None and running is batch
        on_daily_page = self.host.stack.currentWidget() is self.daily
        daily_names = GROUPS["日常/周常"][2]
        # The daily page shows its own progress and failures; the strip carries the rest there.
        strip = [r for r in records if not (on_daily_page and r["task"] in daily_names)]
        self.shown = strip[-1] if strip else None
        visible = bool(strip) or (active and not on_daily_page)
        self.setVisible(visible)
        self.generate.setVisible(bool(strip))
        self.dismiss.setVisible(bool(strip))
        for page, badge in ((self.daily, any(r["task"] in daily_names for r in records)),
                            (self.report, bool(records))):
            key = page.objectName()
            self.host.navigation.set_badge(key, badge)
            self.host.navigation.item(key).dot.setStyleSheet(
                f"background: {theme.color('danger').name()}; border-radius: 3px;"
            )
        if visible:
            rec = self.shown
            self.has_progress = not on_daily_page and bool(active or rec["task"] in daily_names)
            progress = active and self.has_progress
            paused = progress and bool(og.executor.paused)
            if self.has_progress:
                title = self.progress_title(running, batch)
            if rec:
                failed = tr("{name}失败").format(name=tr(rec["task_name"]))
                detail = f"{failed} · {failure_detail(rec)}"
                self.issue.setText(tr("{count} 个问题").format(count=len(strip)))
                self.issue.setToolTip(detail)
                self.generate.setToolTip(tr("生成报告 · {detail}").format(detail=detail))
                if not progress:
                    title = detail
            if paused:
                title = tr("已暂停 · {title}").format(title=title)
            self.dot.set_tone(("warning" if paused else "accent") if progress else "danger")
            self.step.setVisible(progress and bool(self.step.text()))
            self.issue.setVisible(progress and bool(rec))
            self.summary.setText(title)
            self.summary.setToolTip(title)
            self.summary.setAccessibleName(title)
            self.fit_width()
        rec = self.record
        offer = bool(rec and not rec.get("prompted") and rec["run"] not in self.prompted
                     and self.host.basic_global_config.get(FAILURE_PROMPT_OPTION, True))
        if offer and not self.prompt.isActive():
            self.prompt.start(300)
        if active or offer:
            self.timer.start(1500)

    def acknowledge(self):
        if self.shown:
            self.state.acknowledge(self.shown["run"])

    def open_report(self, checked=False, record=None):
        self.host.switch_to(self.report)
        self.report.open_report(failure=record or self.shown or self.record)

    def offer_report(self):
        rec = self.record
        if not rec or rec.get("prompted") or rec["run"] in self.prompted or self.report.session:
            return
        if not self.host.basic_global_config.get(FAILURE_PROMPT_OPTION, True):
            return
        if not self.host.isVisible() or self.host.isMinimized():
            if self.tray_run != rec["run"]:
                self.host.tray.showMessage(tr("任务失败"), tr(rec["task_name"]))
                self.tray_run = rec["run"]
            return
        if (og.executor.current_task or og.app.start_controller.starting
                or any(t.enabled or getattr(t, "_start_after_login", False)
                       for t in og.executor.onetime_tasks)
                or QApplication.activeModalWidget()
                or any(d.isVisible() for d in self.host.findChildren(Dialog))):
            return
        self.prompted.add(rec["run"])
        self.state.mark_prompted(rec["run"])
        self.state.evidence.report_action("prompt_offered", rec["run"])
        logs = tr("，含 incidents.log") if rec["has_incidents_log"] else ""
        retained = tr("已留存 {count} 张故障截图{logs}。").format(
            count=rec["screenshots"], logs=logs)
        body = f"{escape(failure_detail(rec))}<br><br>{escape(retained)}"
        title = tr("{name}执行失败").format(name=tr(rec["task_name"]))
        dialog = Dialog(self.host, title, body,
                        tr("立即生成问题报告"), tr("暂不生成"), width=500)
        dialog.message_label.setTextFormat(Qt.RichText)
        dialog.accepted.connect(lambda: self.open_report(record=rec))
        dialog.accepted.connect(dialog.deleteLater)
        dialog.rejected.connect(dialog.deleteLater)
        dialog.open()
