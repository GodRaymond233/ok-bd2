import time
from functools import partial

from ok import og
from ok.core.events import communicate
from ok.ui.qt.kit import Button, Card, Label, Pill, Switch, theme
from ok.ui.qt.tasks.config_form import ConfigForm
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QScrollArea, QVBoxLayout

from src.tasks.DailyBatchTask import RUN_MODE_ALL, RUN_MODE_INCOMPLETE
from src.tasks.today import find_batch, today_summary
from src.ui.config_store import save_option
from src.ui.segment_bar import SegmentBar, daily_states
from src.ui.task_dialogs import install_task_actions
from src.ui.task_icons import DAILY_COLOR, TASK_ICONS, apply_task_icons, icon_path, tinted


class DailyTab(CustomTab):
    name = "日常"
    icon = icon_path("page-daily")
    add_after_default_tabs = False

    def __init__(self):
        super().__init__()
        self.progress = Label("今日进度", "title")
        self.add_widget(self.progress)
        self.vBoxLayout.setSpacing(12)
        self.bar = SegmentBar()
        self.add_widget(self.bar)
        actions = QHBoxLayout()
        self.all = Button("运行全部", "play", "primary")
        self.remaining = Button("仅运行未完成", "play")
        for button, mode in ((self.all, RUN_MODE_ALL), (self.remaining, RUN_MODE_INCOMPLETE)):
            button.clicked.connect(partial(self.run_batch, mode))
            actions.addWidget(button)
        actions.addStretch()
        self.addLayout(actions)
        options = QHBoxLayout()
        self.batch_options = {}
        for key, title in (("启用", "启用一键日常"), ("启动自动执行日常", "启动后执行未完成"),
                           ("完成日常后自动关机", "完成后关机")):
            switch = Switch()
            switch.toggled.connect(partial(self.set_option, key))
            self.batch_options[key] = switch
            options.addWidget(Label(title))
            options.addWidget(switch)
            options.addSpacing(12)
        options.addStretch()
        self.addLayout(options)
        self.card = Card()
        self.list_layout = QVBoxLayout(self.card)
        self.add_widget(self.card)
        self.rows = {}
        self.row_details = {}
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        for signal in (communicate.task, communicate.task_done, communicate.executor_paused,
                       communicate.starting_emulator):
            signal.connect(self.schedule_refresh)
        communicate.task_list_updated.connect(self.tasks_changed)
        theme.changed.connect(self.schedule_refresh)
        self.destroyed.connect(
            lambda: communicate.disconnect_where(lambda cb: getattr(cb, "__self__", None) is self)
        )
        self.tasks_changed()

    def tasks_changed(self, *_):
        executor = self.executor or og.executor
        if executor:
            apply_task_icons(executor)
            install_task_actions(executor)
        self.schedule_refresh()

    def schedule_refresh(self, *_):
        if self.isVisible() and (not self.timer.isActive() or self.timer.remainingTime() > 100):
            self.timer.start(100)

    def showEvent(self, event):
        super().showEvent(event)
        self.schedule_refresh()

    def busy(self):
        return bool(self.executor.current_task or og.app.start_controller.starting or any(
            task.enabled or getattr(task, "_start_after_login", False)
            for task in self.executor.onetime_tasks
        ))

    def set_option(self, key, checked):
        batch = find_batch(self.executor)
        if batch and not self.busy():
            try:
                save_option(batch.config, key, checked)
            except (ValueError, OSError) as error:
                communicate.config_validation.emit(str(error))
        self.refresh()

    def run_batch(self, mode, checked=False):
        batch = find_batch(self.executor)
        if batch and batch.config.get("启用", True) and not self.busy():
            batch.request_run_mode(mode)
            if og.app.start_controller.start(batch) is False:
                batch.request_run_mode(RUN_MODE_ALL)
        self.schedule_refresh()

    def configure(self, key, checked=False):
        batch = find_batch(self.executor)
        child = next(child for child in batch.child_tasks if child.config_key == key)
        task = self.executor.get_task_by_class(child.task_class)
        if not task or self.busy():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(task.name)
        dialog.resize(710, 530)
        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        scroll.setWidget(ConfigForm(task, task.config, task.default_config,
                                    task.config_description, task.config_type))
        layout = QVBoxLayout(dialog)
        layout.addWidget(scroll)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()
            self.refresh()

    def add_row(self, key, name, stem):
        row = QHBoxLayout()
        icon = Label()
        icon.setFixedSize(24, 24)
        row.addWidget(icon)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        texts.addWidget(Label(name, "strong"))
        reason = Label(role="caption", word_wrap=True)
        reason.setTextFormat(Qt.PlainText)
        texts.addWidget(reason)
        row.addLayout(texts, 1)
        self.row_details[key] = (icon, tinted(stem, DAILY_COLOR) if stem else None, reason)
        pill = Pill()
        switch = Switch()
        button = Button("配置", "gear", size="small")
        switch.toggled.connect(partial(self.set_option, key))
        button.clicked.connect(partial(self.configure, key))
        for widget in (pill, switch, button):
            row.addWidget(widget)
        self.list_layout.addLayout(row)
        self.rows[key] = pill, switch, button

    def refresh(self):
        if self.executor is None:
            return
        summary = today_summary(self.executor)
        batch = summary["batch"]
        items = summary["items"]
        enabled = [item for item in items if item["enabled"]]
        done = sum(item["done"] for item in enabled)
        batch_task = find_batch(self.executor)
        states = daily_states(summary, self.executor.current_task, batch_task)
        failures = sum(tone == "danger" for _, tone, _ in states.values())
        self.bar.set_states(states)
        danger = f"color: {theme.color('danger').name()};"
        self.progress.setText(f"今日进度　{done} / {len(enabled)}"
                              + (f" · {failures} 项失败" if failures else ""))
        self.progress.setStyleSheet(danger if failures else "")
        busy = self.busy()
        runnable = bool(batch and batch["enabled"] and enabled and not busy)
        self.all.setEnabled(runnable)
        self.remaining.setEnabled(runnable and done < len(enabled))
        for key, state in (("启用", "enabled"), ("启动自动执行日常", "auto_start"),
                           ("完成日常后自动关机", "shutdown")):
            switch = self.batch_options[key]
            switch.setEnabled(bool(batch and not busy))
            with QSignalBlocker(switch):
                switch.setChecked(bool(batch and batch[state]))
        for item in items:
            key = item["key"]
            if key not in self.rows:
                children = batch_task.child_tasks
                child = next(c for c in children if c.config_key == key)
                self.add_row(key, item["name"], TASK_ICONS.get(child.task_class.__name__))
            pill, switch, button = self.rows[key]
            with QSignalBlocker(switch):
                switch.setChecked(item["enabled"])
            switch.setEnabled(not busy)
            button.setEnabled(not busy)
            label, tone, why = states[key]
            icon, artwork, reason = self.row_details[key]
            if artwork:
                icon.setPixmap(artwork.pixmap(24, 24))
            reason.setText(why)
            reason.setStyleSheet(danger)
            reason.setVisible(bool(why))
            pill.setText(label)
            pill.set_tone(tone)
        if self.isVisible():
            # An idle client can cross the Beijing daily or weekly reset without a task event.
            delay = max(1, min(summary["refresh"].values()) - time.time())
            self.timer.start(int(delay * 1000) + 250)
