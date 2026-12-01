from pathlib import Path

from ok.ui.qt.kit import Button, ComboBox, Label, theme
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QVBoxLayout

from src.compat.backups import BackupStore


def recover_matching_config(config, error):
    # Recovery precedes OK initialization and exits before the normal GUI is created.
    app = QApplication.instance() or QApplication([])
    dialog = QDialog()
    dialog.setWindowTitle(f"{app.applicationName() or 'ok-bd2'} · 恢复配置")
    layout = QVBoxLayout(dialog)
    status = Label(f"当前配置来自 {error.previous}。请选择 {error.version} 的备份。"
                   "恢复前会备份当前配置。", word_wrap=True)
    layout.addWidget(status)
    choices = ComboBox()
    for backup in error.backups:
        choices.addItem(f"{backup['created_at']} · {backup['file_count']} 个文件", backup["id"])
    layout.addWidget(choices)
    row = QHBoxLayout()
    restore = Button("恢复所选备份", variant="primary")
    cancel = Button("退出")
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
        status.setText("配置已恢复。关闭此窗口后重新启动客户端。")

    restore.clicked.connect(recover)
    cancel.clicked.connect(dialog.reject)
    theme.install(dialog)
    dialog.exec()
    return restored
