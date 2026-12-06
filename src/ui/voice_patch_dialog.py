import os
import threading
from pathlib import Path

from ok import og
from ok.ui.qt.kit import Button, ComboBox, Label, theme
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QProgressBar,
    QVBoxLayout,
)

from src.compat.voice_patch import (
    MODES,
    import_local_voice_patch,
    inspect_voice_patch,
    install_voice_patch,
    set_voice_patch_mode,
    uninstall_voice_patch,
)


class PatchWorker(QThread):
    progress = Signal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation
        self.cancel = threading.Event()
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.operation(self.cancel, self.progress.emit)
        except Exception as error:
            self.error = str(error)


class VoicePatchDialog(QDialog):
    OWNER = "002 语音补丁管理"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.OWNER)
        self.resize(640, 580)
        self.worker = None
        self.local_files = {}
        self.state = None
        self.manifest_path = (
            Path(og.config.get("config_folder", "configs")) / "voice_patch_manifest.json"
        )
        self.summary = Label("", word_wrap=True)
        self.summary.setTextFormat(Qt.PlainText)
        self.notice = Label(
            "可选的 BD2VoiceRestore 1.2.4 插件通过 BepInEx 在游戏进程内加载。"
            "它会向 002 目录添加文件，并修改必要配置。请先关闭 002；001 可以保持运行。"
            "第三方插件可能与游戏更新或其他 Mod 不兼容，使用风险由你自行决定。",
            word_wrap=True,
        )
        self.consent = QCheckBox("我已了解并同意安装此第三方插件")
        self.disable_old = QCheckBox("将检测到的旧语音插件移至 disabled_plugins 备份，避免冲突")
        self.restore_cfg = QCheckBox("卸载时恢复安装前的 HideManagerGameObject 设置")
        self.mode = ComboBox()
        for value, label in MODES.items():
            self.mode.addItem(label, value)
        mode_info = Label(
            "原版：有旧语音则优先使用，缺失时回退新版。混搭：保留新版有效语音，"
            "将小于等于 50 KB 的空包回退原版。官方：使用游戏默认语音。",
            word_wrap=True,
        )
        self.download = Button("下载并安装", variant="primary")
        self.import_button = Button("导入本地文件")
        self.install_local = Button("安装已导入文件")
        self.apply_mode = Button("保存语音模式")
        self.uninstall = Button("一键卸载")
        self.open_folder = Button("打开 002 目录")
        self.refresh_button = Button("刷新状态")
        self.cancel_button = Button("取消操作")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.status = Label("首次加载原版语音时，游戏可能需要从官方 CDN 下载缓存。", word_wrap=True)
        self.status.setTextFormat(Qt.PlainText)
        layout = QVBoxLayout(self)
        for widget in (
            self.summary,
            self.notice,
            self.consent,
            self.disable_old,
            self.mode,
            mode_info,
        ):
            layout.addWidget(widget)
        for buttons in (
            (self.download, self.import_button, self.install_local),
            (self.apply_mode, self.uninstall),
            (self.open_folder, self.refresh_button, self.cancel_button),
        ):
            row = QHBoxLayout()
            for button in buttons:
                row.addWidget(button)
            layout.addLayout(row)
        for widget in (self.restore_cfg, self.progress, self.status):
            layout.addWidget(widget)
        self.consent.toggled.connect(self.update_actions)
        self.download.clicked.connect(lambda: self.install(False))
        self.install_local.clicked.connect(lambda: self.install(True))
        self.import_button.clicked.connect(self.import_file)
        self.apply_mode.clicked.connect(self.save_mode)
        self.uninstall.clicked.connect(self.remove_patch)
        self.open_folder.clicked.connect(lambda: os.startfile(str(self.state.game_dir)))
        self.refresh_button.clicked.connect(self.refresh)
        self.cancel_button.clicked.connect(self.cancel_work)
        theme.install(self)
        theme.changed.connect(self.update)
        self.refresh()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("window"))

    def refresh(self):
        if self.worker is not None:
            return
        try:
            self.state = inspect_voice_patch()
            state = self.state
            self.summary.setText(
                f"002 目录：{state.game_dir}\n底座：{state.framework}"
                f" · 语音插件：{'已安装 1.2.4' if state.installed else '未安装'}"
                f"\nHideManagerGameObject：{state.hide_manager or '未设置'}"
                + ("\n002 正在运行，请先关闭游戏。" if state.running else "")
                + (f"\n{state.blocked}" if state.blocked else "")
                + ("\n旧插件：" + "、".join(state.conflicts) if state.conflicts else "")
            )
            self.disable_old.setVisible(bool(state.conflicts))
            index = self.mode.findData(state.mode)
            self.mode.setCurrentIndex(max(0, index))
        except (OSError, ValueError) as error:
            self.state = None
            self.summary.setText(str(error))
        self.update_actions()

    def update_actions(self, *_args):
        busy = self.worker is not None
        ready = self.state is not None and not self.state.running and not self.state.blocked
        consent = self.consent.isChecked()
        self.download.setEnabled(not busy and ready and consent)
        self.install_local.setEnabled(not busy and ready and consent and bool(self.local_files))
        self.import_button.setEnabled(not busy)
        installed = ready and self.state.installed
        self.apply_mode.setEnabled(not busy and installed)
        self.uninstall.setEnabled(not busy and ready and self.manifest_path.is_file())
        self.mode.setEnabled(not busy)
        self.disable_old.setEnabled(not busy)
        self.restore_cfg.setEnabled(not busy)
        self.consent.setEnabled(not busy)
        self.refresh_button.setEnabled(not busy)
        self.open_folder.setEnabled(not busy and self.state is not None)
        self.cancel_button.setEnabled(busy)
        self.progress.setVisible(busy)

    def start_work(self, operation):
        if self.worker is not None:
            return
        executor, app = og.executor, og.app
        if (
            app.start_controller.starting
            or getattr(app, "diagnostic_pause", False)
            or not executor.paused
            or executor.current_task is not None
            or executor.current_job
            or executor.exclusive_owner is not None
            or any(
                task.enabled or getattr(task, "_start_after_login", False)
                for task in executor.onetime_tasks
            )
        ):
            self.status.setText("请先结束任务、启动或问题报告，并暂停执行器。")
            return
        if not executor.acquire_exclusive(self.OWNER):
            self.status.setText("其他操作正在控制程序，请稍后重试。")
            return
        if executor.current_task is not None or executor.current_job:
            executor.release_exclusive(self.OWNER)
            self.status.setText("请等待任务结束后重试。")
            return
        try:
            self.worker = PatchWorker(operation, self)
            self.worker.progress.connect(self.status.setText)
            self.worker.finished.connect(self.finished_work)
            self.update_actions()
            self.worker.start()
        except Exception as error:
            executor.release_exclusive(self.OWNER)
            if self.worker is not None:
                self.worker.deleteLater()
                self.worker = None
            self.status.setText(str(error))
            self.update_actions()

    def finished_work(self):
        worker = self.worker
        self.worker = None
        og.executor.release_exclusive(self.OWNER)
        if isinstance(worker.result, dict):
            self.local_files.update(worker.result)
            self.status.setText("本地文件已校验。可继续导入其他文件，然后点击“安装已导入文件”。")
        else:
            self.status.setText(worker.error or str(worker.result))
        worker.deleteLater()
        self.refresh()

    def install(self, offline):
        if not self.state or not self.consent.isChecked():
            return
        game_dir = self.state.game_dir
        mode = self.mode.currentData()
        disable = self.disable_old.isChecked()
        files = dict(self.local_files)
        self.start_work(
            lambda cancel, progress: install_voice_patch(
                game_dir,
                confirmed=True,
                disable_conflicts=disable,
                mode=mode,
                local_files=files if offline else None,
                offline=offline,
                manifest_path=self.manifest_path,
                cancel=cancel,
                progress=progress,
            )
        )

    def import_file(self):
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "导入插件 DLL、插件包或 BepInEx 底座",
            "",
            "插件文件 (*.dll *.zip)",
        )
        if path:
            self.start_work(lambda cancel, _progress: import_local_voice_patch(path, cancel=cancel))

    def save_mode(self):
        if self.state:
            root, mode = self.state.game_dir, self.mode.currentData()
            self.start_work(
                lambda _cancel, _progress: set_voice_patch_mode(
                    root,
                    mode,
                    manifest_path=self.manifest_path,
                )
            )

    def remove_patch(self):
        from ok.ui.qt.kit import confirm

        if self.state and confirm(
            self, "卸载语音补丁", "将按安装清单卸载；其他 Mod 和已改动文件会保留。"
        ):
            root, restore = self.state.game_dir, self.restore_cfg.isChecked()
            self.start_work(
                lambda cancel, _progress: uninstall_voice_patch(
                    root,
                    restore_cfg=restore,
                    manifest_path=self.manifest_path,
                    cancel=cancel,
                )
            )

    def cancel_work(self):
        if self.worker is not None:
            self.worker.cancel.set()
            self.status.setText("正在取消，请等待当前请求结束或写入回滚完成。")

    def reject(self):
        if self.worker is not None:
            self.cancel_work()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.cancel_work()
            event.ignore()
        else:
            super().closeEvent(event)
