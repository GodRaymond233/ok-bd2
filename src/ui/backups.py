import threading
from pathlib import Path

from ok import og
from ok.core.events import communicate
from ok.task.exceptions import ExecutorBusyException
from ok.ui.qt.kit import Button, Card, ComboBox, Label, Pill, ProgressRing, theme
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QVBoxLayout

from src.compat.backups import BackupStore, normalized_version
from src.compat.legacy_electron import inspect_legacy_electron, remove_legacy_electron
from src.ui.text import tr


class CleanupWorker(QThread):
    progress = Signal(str)

    def __init__(self, working, parent):
        super().__init__(parent)
        self.working = working
        self.cancel = threading.Event()
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = remove_legacy_electron(
                self.working, cancel=self.cancel, progress=self.progress.emit,
            )
        except Exception as error:
            self.error = str(error)


class BackupDialog(QDialog):
    OWNER = "ok-bd2 config backups"
    WIDTH = 596

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("配置备份与恢复"))
        self.setFixedWidth(self.WIDTH)
        self.worker = None
        self.report = None
        self.ready = False
        self.working = Path.cwd()
        self.store = BackupStore(self.working, og.config.get("config_folder", "configs"))
        self.version = normalized_version(str(og.config["version"]))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(16)
        layout.addWidget(Label(tr("备份与维护"), "title", self))
        layout.addWidget(Label(tr("保留设置与任务进度，让升级与恢复都有据可依。"),
                               "secondary", self))

        card = Card(self)
        body = QVBoxLayout(card)
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(12)
        row = QHBoxLayout()
        row.addWidget(Label(tr("配置备份与恢复"), "strong", card))
        row.addStretch()
        self.baseline = Pill(tr("迁移前基线已保留"), "success", card)
        row.addWidget(self.baseline)
        body.addLayout(row)
        body.addWidget(Label(tr("包含所有设置、任务账本与进度。仅可恢复当前版本的备份；"
                               "恢复将在程序退出后完成。"), "secondary", card, word_wrap=True))
        self.choices = ComboBox(parent=card)
        body.addWidget(self.choices)
        row = QHBoxLayout()
        self.create = Button(tr("立即备份"), "plus", parent=card)
        self.restore = Button(tr("恢复所选备份"), "history", "primary", parent=card)
        row.addWidget(self.create)
        row.addWidget(self.restore)
        row.addStretch()
        body.addLayout(row)
        layout.addWidget(card)

        self.cleanup_card = Card(self)
        body = QVBoxLayout(self.cleanup_card)
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(12)
        row = QHBoxLayout()
        row.addWidget(Label(tr("旧版 Electron 残留"), "strong", self.cleanup_card))
        row.addStretch()
        self.space = Pill("", "neutral", self.cleanup_card)
        row.addWidget(self.space)
        body.addLayout(row)
        body.addWidget(Label(tr("Qt 客户端已独立运行。确认使用正常后，"
                               "可手动释放旧版外壳占用的空间。"),
                             "secondary", self.cleanup_card, word_wrap=True))
        self.paths = Label("", "caption", self.cleanup_card, word_wrap=True)
        self.paths.setTextFormat(Qt.PlainText)
        body.addWidget(self.paths)
        self.cleanup = Button(tr("清理旧版残留"), "trash", parent=self.cleanup_card)
        body.addWidget(self.cleanup, 0, Qt.AlignLeft)
        layout.addWidget(self.cleanup_card)

        row = QHBoxLayout()
        self.spinner = ProgressRing(parent=self)
        self.spinner.hide()
        self.status = Label(tr("恢复前会自动备份当前配置。"), "secondary", self, word_wrap=True)
        self.status.setTextFormat(Qt.PlainText)
        row.addWidget(self.spinner)
        row.addWidget(self.status, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.refresh_button = Button(tr("重新检测"), "refresh", "subtle", parent=self)
        self.cancel_button = Button(tr("取消清理"), parent=self)
        self.cancel_button.hide()
        self.close_button = Button(tr("关闭"), parent=self)
        row.addWidget(self.refresh_button)
        row.addStretch()
        row.addWidget(self.cancel_button)
        row.addWidget(self.close_button)
        layout.addLayout(row)
        theme.install(self)
        theme.changed.connect(self.update)
        self.choices.currentIndexChanged.connect(self.update_actions)
        self.create.clicked.connect(lambda: self.maintain())
        self.restore.clicked.connect(self.confirm_restore)
        self.cleanup.clicked.connect(self.confirm_cleanup)
        self.refresh_button.clicked.connect(self.refresh)
        self.cancel_button.clicked.connect(self.cancel_work)
        self.close_button.clicked.connect(self.reject)
        self.refresh()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("window"))

    def fit_height(self):
        layout = self.layout()
        layout.invalidate()
        layout.activate()
        height = layout.heightForWidth(self.WIDTH)
        self.setFixedHeight(max(layout.minimumSize().height(), height))

    def refresh(self):
        if self.worker is not None:
            return
        self.ready = False
        try:
            items = self.store.list()
            self.choices.clear()
            for item in items:
                valid = not item.get("invalid")
                suffix = f" · {item['version']}" if valid else tr("（无法校验）")
                if item.get("reason") == "pre-qt-migration":
                    suffix += tr(" · 迁移前基线")
                identifier = item["id"] if valid and item["version"] == self.version else None
                self.choices.addItem(item.get("created_at", item["id"])[:19] + suffix, identifier)
            self.baseline.setVisible(any(item.get("reason") == "pre-qt-migration"
                                         for item in items))
            self.report = inspect_legacy_electron(self.working)
            self.cleanup_card.setVisible(bool(self.report.items))
            self.space.setText(tr("可释放 {size:.1f} MB").format(
                size=self.report.bytes / 1024 ** 2))
            self.paths.setText("\n".join(
                str(item.path.relative_to(self.working.parent))
                + (tr("（无法安全清理）") if item.blocked else "") for item in self.report.items
            ))
            if any(item.blocked for item in self.report.items):
                self.status.setText(tr("检测到链接或无法读取的路径，已禁止清理。请检查残留目录。"))
            self.ready = True
        except (OSError, ValueError, RuntimeError) as error:
            self.status.setText(str(error))
        self.update_actions()

    def update_actions(self, *_args):
        busy = self.worker is not None
        self.create.setEnabled(self.ready and not busy)
        self.restore.setEnabled(self.ready and not busy and bool(self.choices.currentData()))
        self.choices.setEnabled(not busy)
        self.cleanup.setEnabled(self.ready and not busy and self.report is not None
                                and bool(self.report.items)
                                and not any(item.blocked for item in self.report.items))
        self.refresh_button.setEnabled(not busy)
        self.close_button.setEnabled(not busy)
        self.spinner.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.fit_height()

    def acquire(self):
        app, executor = og.app, og.executor
        if (app.start_controller.starting or getattr(app, "diagnostic_pause", False)
                or not executor.paused or executor.current_task is not None or executor.current_job
                or executor.exclusive_owner is not None
                or any(task.enabled or getattr(task, "_start_after_login", False)
                       for task in executor.onetime_tasks)):
            self.status.setText(tr("请先结束任务、启动或问题报告，并暂停执行器。"))
            return False
        try:
            acquired = executor.acquire_exclusive(self.OWNER)
        except ExecutorBusyException as error:
            self.status.setText(str(error))
            return False
        if not acquired:
            self.status.setText(tr("其他操作正在控制程序，请稍后重试。"))
            return False
        if executor.current_task is not None or executor.current_job:
            executor.release_exclusive(self.OWNER)
            self.status.setText(tr("请等待任务结束后重试。"))
            return False
        app.diagnostic_pause = True
        return True

    def release(self):
        og.executor.release_exclusive(self.OWNER)
        og.app.diagnostic_pause = False

    def maintain(self, backup_id=None):
        if self.worker is not None or not self.acquire():
            return
        try:
            if backup_id is None:
                self.store.create(self.version, "manual")
                self.refresh()
                self.status.setText(tr("配置与进度已备份。"))
            else:
                self.store.read(backup_id)
                og.app.bd2_config_restore = (backup_id, self.version)
                self.accept()
                communicate.quit.emit()
        except (OSError, ValueError, RuntimeError, ExecutorBusyException) as error:
            self.status.setText(str(error))
        finally:
            if not getattr(og.app, "bd2_config_restore", None):
                self.release()

    def confirm_restore(self):
        from ok.ui.qt.kit import confirm

        backup_id = self.choices.currentData()
        if backup_id and confirm(self, tr("恢复所选备份"),
                                 tr("恢复会替换当前设置与进度，完成后请重新启动。"), danger=True):
            self.maintain(backup_id)

    def confirm_cleanup(self):
        from ok.ui.qt.kit import confirm

        if confirm(self, tr("清理旧版残留"), tr(
            "将删除检测到的旧 Electron 外壳与缓存，不影响配置、账本、备份或 002 语音补丁。"
            "清理后如需降级回 2.2.6，需重新下载外壳。是否继续？"
        ), ok_text=tr("确认清理"), danger=True):
            self.start_cleanup()

    def start_cleanup(self):
        if self.worker is not None or not self.acquire():
            return
        try:
            self.worker = CleanupWorker(self.working, self)
            self.worker.progress.connect(self.status.setText)
            self.worker.finished.connect(self.finished_cleanup)
            self.status.setText(tr("正在清理旧版残留…"))
            self.update_actions()
            self.worker.start()
        except Exception as error:
            if self.worker is not None:
                self.worker.deleteLater()
                self.worker = None
            self.release()
            self.status.setText(str(error))
            self.update_actions()

    def finished_cleanup(self):
        worker, self.worker = self.worker, None
        self.release()
        self.refresh()
        if worker.error:
            self.status.setText(worker.error)
        else:
            result = worker.result
            text = tr("已释放 {size:.1f} MB。").format(size=result.bytes / 1024 ** 2)
            if result.cancelled:
                text += tr("清理已取消，可稍后继续。")
            if result.skipped:
                text += tr("部分文件被占用，请重启电脑后重试。")
                self.status.setToolTip("\n".join(result.skipped))
            self.status.setText(text)
        worker.deleteLater()
        self.fit_height()

    def cancel_work(self):
        if self.worker is not None:
            self.worker.cancel.set()
            self.status.setText(tr("正在取消，等待当前文件操作结束…"))

    def done(self, result):
        if self.worker is not None:
            self.cancel_work()
        else:
            super().done(result)

    def closeEvent(self, event):
        if self.worker is not None:
            self.cancel_work()
            event.ignore()
        else:
            super().closeEvent(event)


def manage_backups():
    dialog = BackupDialog(QApplication.activeWindow())
    dialog.exec()
    dialog.deleteLater()


def recover_matching_config(config, error):
    # Recovery precedes OK initialization and exits before the normal GUI is created.
    app = QApplication.instance() or QApplication([])
    dialog = QDialog()
    dialog.setWindowTitle(f"{app.applicationName() or 'ok-bd2'} · {tr('恢复配置')}")
    layout = QVBoxLayout(dialog)
    text = tr("当前配置来自 {previous}。请选择 {version} 的备份。恢复前会备份当前配置。")
    status = Label(text.format(previous=error.previous, version=error.version), word_wrap=True)
    layout.addWidget(status)
    choices = ComboBox()
    for backup in error.backups:
        choices.addItem(tr("{date} · {count} 个文件").format(
            date=backup["created_at"], count=backup["file_count"]), backup["id"])
    layout.addWidget(choices)
    row = QHBoxLayout()
    restore = Button(tr("恢复所选备份"), variant="primary")
    cancel = Button(tr("退出"))
    row.addWidget(cancel)
    row.addWidget(restore)
    layout.addLayout(row)
    store = BackupStore(Path.cwd(), config.get("config_folder", "configs"))
    restored = False

    def recover():
        nonlocal restored
        try:
            store.restore(choices.currentData(), error.version)
        except (OSError, ValueError, RuntimeError) as failure:
            status.setText(str(failure))
            return
        restored = True
        choices.setEnabled(False)
        restore.setEnabled(False)
        status.setText(tr("配置已恢复。关闭此窗口后重新启动客户端。"))

    restore.clicked.connect(recover)
    cancel.clicked.connect(dialog.reject)
    theme.install(dialog)
    dialog.exec()
    return restored
