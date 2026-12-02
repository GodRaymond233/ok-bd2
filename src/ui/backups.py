from pathlib import Path

from ok import og
from ok.core.events import communicate
from ok.task.exceptions import ExecutorBusyException
from ok.ui.qt.kit import Button, ComboBox, Label, theme
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QVBoxLayout

from src.compat.backups import BackupStore, normalized_version
from src.ui.text import tr


def manage_backups():
    parent = QApplication.activeWindow()
    dialog = QDialog(parent)
    dialog.setWindowTitle(tr("配置备份与恢复"))
    layout = QVBoxLayout(dialog)
    status = Label(tr("恢复会替换当前设置与进度，完成后请重新启动。"), word_wrap=True)
    status.setTextFormat(Qt.PlainText)
    choices = ComboBox()
    create = Button(tr("立即备份"))
    restore = Button(tr("恢复所选备份"), variant="primary")
    layout.addWidget(status)
    layout.addWidget(choices)
    row = QHBoxLayout()
    row.addWidget(create)
    row.addWidget(restore)
    layout.addLayout(row)
    theme.install(dialog)

    def refresh():
        choices.clear()
        for item in store.list():
            valid = not item.get("invalid")
            suffix = f" · {item['version']}" if valid else tr("（无法校验）")
            identifier = item["id"] if valid and item["version"] == version else None
            choices.addItem(item.get("created_at", item["id"]) + suffix, identifier)
        restore.setEnabled(bool(choices.currentData()))

    def maintain(backup_id=None):
        app, executor = og.app, og.executor
        if (app.start_controller.starting or getattr(app, "diagnostic_pause", False)
                or not executor.paused or executor.current_task is not None or executor.current_job
                or executor.exclusive_owner is not None
                or any(task.enabled or getattr(task, "_start_after_login", False)
                       for task in executor.onetime_tasks)):
            status.setText(tr("请先结束任务、启动或问题报告，并暂停执行器。"))
            return
        app.diagnostic_pause = True
        owner = "ok-bd2 config backups"
        try:
            if not executor.acquire_exclusive(owner):
                return
            if executor.current_task is not None or executor.current_job:
                status.setText(tr("请等待任务结束后重试。"))
                return
            if backup_id is None:
                store.create(version, "manual")
                refresh()
                status.setText(tr("配置与进度已备份。"))
            else:
                store.read(backup_id)
                app.bd2_config_restore = (backup_id, version)
                dialog.accept()
                communicate.quit.emit()
        except (OSError, ValueError, RuntimeError, ExecutorBusyException) as error:
            status.setText(str(error))
        finally:
            if not getattr(app, "bd2_config_restore", None):
                executor.release_exclusive(owner)
                app.diagnostic_pause = False

    def confirm_restore():
        from ok.ui.qt.kit import confirm

        backup_id = choices.currentData()
        if backup_id and confirm(dialog, tr("恢复所选备份"),
                                 tr("恢复会替换当前设置与进度，完成后请重新启动。")):
            maintain(backup_id)

    try:
        store = BackupStore(Path.cwd(), og.config.get("config_folder", "configs"))
        version = normalized_version(str(og.config["version"]))
        refresh()
    except (OSError, ValueError, RuntimeError) as error:
        status.setText(str(error))
        create.setEnabled(False)
        restore.setEnabled(False)
    else:
        choices.currentIndexChanged.connect(
            lambda _: restore.setEnabled(bool(choices.currentData())),
        )
        create.clicked.connect(lambda: maintain())
        restore.clicked.connect(confirm_restore)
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
