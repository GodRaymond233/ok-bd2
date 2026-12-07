from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from ok import og
from ok.core.events import communicate
from ok.task.exceptions import ExecutorBusyException
from ok.ui.qt.kit import (
    Button,
    Card,
    ComboBox,
    Label,
    Pill,
    ProgressRing,
    StatusDot,
    theme,
)
from ok.ui.qt.kit.theme import set_style_property
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.compat.backups import BackupStore, normalized_version
from src.compat.legacy_electron import inspect_legacy_electron, remove_legacy_electron
from src.ui.text import tr

DEFAULT_HINT = "恢复前会自动备份当前配置；仅可恢复当前版本的快照。"


def _format_bytes(size: int) -> str:
    if size >= 1024 ** 2:
        return f"{size / 1024 ** 2:.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{max(0, int(size))} B"


def _format_timestamp(raw: str) -> str:
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone()
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return str(raw)[:19]


class _Hairline(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        theme.changed.connect(self.update)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("separator"))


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
                self.working,
                cancel=self.cancel,
                progress=self.progress.emit,
            )
        except Exception as error:
            self.error = str(error)


class BackupDialog(QDialog):
    OWNER = "ok-bd2 config backups"
    WIDTH = 596

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("kitRoot")
        self.setWindowTitle(tr("配置备份与恢复"))
        self.setFixedWidth(self.WIDTH)
        self.worker = None
        self.report = None
        self.ready = False
        self.cleanup_ready = False
        self.store = None
        self.working = Path.cwd()
        self.version = normalized_version(str(og.config["version"]))

        # ── Header (follows ok-script kit dialog scale: subtitle + caption) ──
        self.baseline = Pill(tr("迁移前基线已保留"), "success", self)
        self.baseline.hide()
        title_line = QHBoxLayout()
        title_line.setContentsMargins(0, 0, 0, 0)
        title_line.setSpacing(10)
        title_line.addWidget(Label(tr("备份与维护"), "subtitle", self))
        title_line.addWidget(self.baseline)
        title_line.addStretch(1)

        subtitle = Label(
            tr("保留设置、任务账本与运行进度；当前版本 {version}").format(version=self.version),
            "caption",
            self,
        )
        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        title_col.addLayout(title_line)
        title_col.addWidget(subtitle)

        self.refresh_button = Button("", "refresh", "subtle", "small", parent=self)
        self.refresh_button.setToolTip(tr("重新检测配置备份与旧版残留"))
        header_box = QWidget(self)
        header_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        header = QHBoxLayout(header_box)
        header.setContentsMargins(0, 0, 0, 2)
        header.setSpacing(6)
        header.addLayout(title_col, 1)
        header.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignTop)

        # ── Section 1: Configuration Backups ─────────────────────────────────
        backup_section = QVBoxLayout()
        backup_section.setContentsMargins(0, 0, 0, 0)
        backup_section.setSpacing(8)
        backup_section.addWidget(Label(tr("配置备份与恢复"), "section", self))

        backup_card = Card(self, look="inset")
        backup_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        b_col = QVBoxLayout(backup_card)
        b_col.setContentsMargins(16, 12, 16, 12)
        b_col.setSpacing(10)

        self.choices = ComboBox(parent=backup_card)
        self.choices.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        b_col.addWidget(self.choices)
        b_col.addWidget(_Hairline(backup_card))

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(8)
        action_note = Label(
            tr("恢复将在程序退出后自动完成"),
            "caption",
            backup_card,
            word_wrap=True,
        )
        action_note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.create = Button(tr("立即备份"), "plus", "secondary", "small", parent=backup_card)
        self.restore = Button(tr("恢复所选备份"), "history", "primary", "small", parent=backup_card)
        action_row.addWidget(action_note, 1, Qt.AlignmentFlag.AlignVCenter)
        action_row.addWidget(self.create)
        action_row.addWidget(self.restore)
        b_col.addLayout(action_row)
        backup_section.addWidget(backup_card)

        # ── Section 2: Legacy Electron Cleanup (contextual, hidden by default) ─
        self.cleanup_card = QWidget(self)
        self.cleanup_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        cleanup_wrap = QVBoxLayout(self.cleanup_card)
        cleanup_wrap.setContentsMargins(0, 0, 0, 0)
        cleanup_wrap.setSpacing(8)
        cleanup_wrap.addWidget(Label(tr("存储维护"), "section", self.cleanup_card))

        inner_card = Card(self.cleanup_card, look="inset")
        inner_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        c_col = QVBoxLayout(inner_card)
        c_col.setContentsMargins(16, 12, 16, 12)
        c_col.setSpacing(9)

        c_head = QHBoxLayout()
        c_head.setContentsMargins(0, 0, 0, 0)
        c_head.setSpacing(7)
        self.cleanup_dot = StatusDot("neutral", inner_card)
        c_head.addWidget(self.cleanup_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        c_head.addWidget(Label(tr("旧版 Electron 残留"), "strong", inner_card))
        c_head.addStretch(1)
        self.space = Pill("", "neutral", inner_card)
        c_head.addWidget(self.space)
        c_col.addLayout(c_head)

        c_desc = Label(
            tr("Qt 客户端已独立运行；确认稳定后可手动释放旧版外壳占用的空间。"),
            "secondary",
            inner_card,
            word_wrap=True,
        )
        c_desc.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        c_col.addWidget(c_desc)

        self.paths = Label("", "mono", inner_card, word_wrap=True)
        self.paths.setTextFormat(Qt.TextFormat.PlainText)
        self.paths.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        c_col.addWidget(self.paths)
        c_col.addWidget(_Hairline(inner_card))

        c_foot = QHBoxLayout()
        c_foot.setContentsMargins(0, 0, 0, 0)
        c_foot.setSpacing(8)
        c_safe = Label(
            tr("不影响配置、账本、备份与 002 语音补丁"),
            "caption",
            inner_card,
            word_wrap=True,
        )
        c_safe.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.cleanup = Button(tr("清理旧版残留"), "trash", "danger", "small", parent=inner_card)
        c_foot.addWidget(c_safe, 1, Qt.AlignmentFlag.AlignVCenter)
        c_foot.addWidget(self.cleanup)
        c_col.addLayout(c_foot)
        cleanup_wrap.addWidget(inner_card)
        self.cleanup_card.hide()

        # ── Live Progress / Quiet Status Strip ───────────────────────────────
        status_bar = QWidget(self)
        status_bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        s_row = QHBoxLayout(status_bar)
        s_row.setContentsMargins(2, 0, 2, 0)
        s_row.setSpacing(8)
        self.spinner = ProgressRing(16, status_bar)
        self.spinner.hide()
        self.status = Label(tr(DEFAULT_HINT), "caption", status_bar, word_wrap=True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.cancel_button = Button(tr("取消"), "x", "subtle", "small", parent=status_bar)
        self.cancel_button.hide()
        s_row.addWidget(self.spinner, 0, Qt.AlignmentFlag.AlignVCenter)
        s_row.addWidget(self.status, 1, Qt.AlignmentFlag.AlignVCenter)
        s_row.addWidget(self.cancel_button, 0, Qt.AlignmentFlag.AlignVCenter)

        # ── Footer ───────────────────────────────────────────────────────────
        self.close_button = Button(tr("关闭"), parent=self)
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)
        footer.addStretch(1)
        footer.addWidget(self.close_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(12)
        layout.addWidget(header_box)
        layout.addLayout(backup_section)
        layout.addWidget(self.cleanup_card)
        layout.addWidget(_Hairline(self))
        layout.addWidget(status_bar)
        layout.addLayout(footer)

        theme.install(self)
        theme.changed.connect(self.update)
        self.choices.currentIndexChanged.connect(self.update_actions)
        self.create.clicked.connect(lambda: self.maintain())
        self.restore.clicked.connect(self.confirm_restore)
        self.cleanup.clicked.connect(self.confirm_cleanup)
        self.refresh_button.clicked.connect(self.refresh)
        self.cancel_button.clicked.connect(self.cancel_work)
        self.close_button.clicked.connect(self.reject)
        self.close_button.setFocus()
        self.refresh()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("window"))

    def _set_status(self, text: str, tone: str = "", tooltip: str = "") -> None:
        self.status.setText(text)
        self.status.setToolTip(tooltip)
        set_style_property(self.status, "tone", tone)

    def fit_height(self) -> None:
        layout = self.layout()
        layout.invalidate()
        layout.activate()
        height = (
            layout.heightForWidth(self.WIDTH)
            if layout.hasHeightForWidth()
            else layout.sizeHint().height()
        )
        if height > 0:
            self.setFixedHeight(max(layout.minimumSize().height(), height))

    def refresh(self) -> None:
        if self.worker is not None:
            return
        self.ready = False
        self.cleanup_ready = False
        self.report = None
        self.cleanup_card.hide()
        status_override: tuple[str, str] | None = None

        try:
            self.store = BackupStore(self.working, og.config.get("config_folder", "configs"))
            items = self.store.list()
            self.choices.clear()
            for item in items:
                valid = not item.get("invalid")
                suffix = f" · v{item['version']}" if valid else tr("（无法校验）")
                if item.get("reason") == "pre-qt-migration":
                    suffix += tr(" · 迁移前基线")
                identifier = item["id"] if valid and item["version"] == self.version else None
                stamp = _format_timestamp(item.get("created_at", item["id"]))
                self.choices.addItem(stamp + suffix, identifier)
            if not items:
                self.choices.addItem(tr("暂无可用备份"), None)
            self.baseline.setVisible(any(item.get("reason") == "pre-qt-migration"
                                         for item in items))
            self.ready = True
        except (OSError, ValueError, RuntimeError) as error:
            self.store = None
            self.baseline.hide()
            self.choices.clear()
            self.choices.addItem(tr("无法读取备份目录"), None)
            status_override = (str(error), "danger")

        try:
            report = inspect_legacy_electron(self.working)
            self.report = report
            has_items = bool(report.items)
            blocked = any(item.blocked for item in report.items)
            self.cleanup_card.setVisible(has_items)
            if has_items:
                self.cleanup_dot.set_tone("danger" if blocked else "warning")
                self.space.set_tone("danger" if blocked else "neutral")
                self.space.setText(
                    tr("存在受阻项")
                    if blocked
                    else tr("可释放 {size}").format(size=_format_bytes(report.bytes))
                )
                lines = []
                for item in report.items:
                    rel = str(item.path.relative_to(self.working.parent))
                    if item.blocked:
                        lines.append(f"{rel}  ·  {tr('无法安全清理')}")
                    else:
                        lines.append(f"{rel}  ·  {_format_bytes(item.bytes)}")
                self.paths.setText("\n".join(lines))
                if blocked and status_override is None:
                    status_override = (
                        tr("检测到链接或无法读取的路径，已禁止清理。请检查残留目录。"),
                        "danger",
                    )
            self.cleanup_ready = has_items and not blocked
        except (OSError, ValueError, RuntimeError) as error:
            self.report = None
            self.cleanup_card.hide()
            self.cleanup_ready = False
            if status_override is None:
                status_override = (str(error), "warning")

        if status_override is not None:
            self._set_status(*status_override)
        else:
            self._set_status(tr(DEFAULT_HINT))
        self.update_actions()

    def update_actions(self, *_args) -> None:
        busy = self.worker is not None
        self.create.setEnabled(self.ready and not busy)
        self.restore.setEnabled(self.ready and not busy and bool(self.choices.currentData()))
        self.choices.setEnabled(self.ready and not busy)
        self.cleanup.setEnabled(self.cleanup_ready and not busy)
        self.refresh_button.setEnabled(not busy)
        self.close_button.setEnabled(not busy)
        self.spinner.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.fit_height()

    def acquire(self) -> bool:
        app, executor = og.app, og.executor
        if (app.start_controller.starting or getattr(app, "diagnostic_pause", False)
                or not executor.paused or executor.current_task is not None or executor.current_job
                or executor.exclusive_owner is not None
                or any(task.enabled or getattr(task, "_start_after_login", False)
                       for task in executor.onetime_tasks)):
            self._set_status(tr("请先结束任务、启动或问题报告，并暂停执行器。"), "warning")
            return False
        try:
            acquired = executor.acquire_exclusive(self.OWNER)
        except ExecutorBusyException as error:
            self._set_status(str(error), "warning")
            return False
        if not acquired:
            self._set_status(tr("其他操作正在控制程序，请稍后重试。"), "warning")
            return False
        if executor.current_task is not None or executor.current_job:
            executor.release_exclusive(self.OWNER)
            self._set_status(tr("请等待任务结束后重试。"), "warning")
            return False
        app.diagnostic_pause = True
        return True

    def release(self) -> None:
        og.executor.release_exclusive(self.OWNER)
        og.app.diagnostic_pause = False

    def maintain(self, backup_id=None) -> None:
        if self.worker is not None or self.store is None or not self.acquire():
            return
        try:
            if backup_id is None:
                self.store.create(self.version, "manual")
                self.refresh()
                self._set_status(tr("配置与进度已备份。"), "success")
            else:
                self.store.read(backup_id)
                og.app.bd2_config_restore = (backup_id, self.version)
                self.accept()
                communicate.quit.emit()
        except (OSError, ValueError, RuntimeError, ExecutorBusyException) as error:
            self._set_status(str(error), "danger")
        finally:
            if not getattr(og.app, "bd2_config_restore", None):
                self.release()

    def confirm_restore(self) -> None:
        from ok.ui.qt.kit import confirm

        backup_id = self.choices.currentData()
        if backup_id and confirm(
            self,
            tr("恢复所选备份"),
            tr("恢复会替换当前设置与进度，完成后请重新启动。"),
            ok_text=tr("确认恢复"),
            danger=True,
        ):
            self.maintain(backup_id)

    def confirm_cleanup(self) -> None:
        from ok.ui.qt.kit import confirm

        if confirm(
            self,
            tr("清理旧版残留"),
            tr(
                "将删除检测到的旧 Electron 外壳与缓存，不影响配置、账本、备份或 002 语音补丁。"
                "清理后如需降级回 2.2.6，需重新下载外壳。是否继续？"
            ),
            ok_text=tr("确认清理"),
            danger=True,
        ):
            self.start_cleanup()

    def start_cleanup(self) -> None:
        if self.worker is not None or not self.acquire():
            return
        try:
            self.worker = CleanupWorker(self.working, self)
            self.worker.progress.connect(lambda msg: self._set_status(msg))
            self.worker.finished.connect(self.finished_cleanup)
            self._set_status(tr("正在清理旧版残留…"))
            self.update_actions()
            self.worker.start()
        except Exception as error:
            if self.worker is not None:
                self.worker.deleteLater()
                self.worker = None
            self.release()
            self._set_status(str(error), "danger")
            self.update_actions()

    def finished_cleanup(self) -> None:
        worker, self.worker = self.worker, None
        self.release()
        self.refresh()
        if worker.error:
            self._set_status(worker.error, "danger")
        else:
            result = worker.result
            text = tr("已释放 {size}。").format(size=_format_bytes(result.bytes))
            tone = "success"
            tooltip = ""
            if result.cancelled:
                text += tr("清理已取消，可稍后继续。")
                tone = "warning"
            if result.skipped:
                text += tr("部分文件被占用，请重启电脑后重试。")
                tone = "warning"
                tooltip = "\n".join(result.skipped)
            self._set_status(text, tone, tooltip)
        worker.deleteLater()
        self.fit_height()

    def cancel_work(self) -> None:
        if self.worker is not None:
            self.worker.cancel.set()
            self._set_status(tr("正在取消，等待当前文件操作结束…"), "warning")

    def done(self, result) -> None:
        if self.worker is not None:
            self.cancel_work()
        else:
            super().done(result)

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.cancel_work()
            event.ignore()
        else:
            super().closeEvent(event)


def manage_backups() -> None:
    dialog = BackupDialog(QApplication.activeWindow())
    dialog.exec()
    dialog.deleteLater()


def recover_matching_config(config, error) -> bool:
    # Recovery precedes OK initialization and exits before the normal GUI is created.
    app = QApplication.instance() or QApplication([])
    dialog = QDialog()
    dialog.setObjectName("kitRoot")
    dialog.setWindowTitle(f"{app.applicationName() or 'ok-bd2'} · {tr('恢复配置')}")
    dialog.setFixedWidth(480)

    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(22, 20, 22, 18)
    layout.setSpacing(12)
    layout.addWidget(Label(tr("恢复匹配版本配置"), "subtitle", dialog))

    text = tr("当前配置来自 v{previous}。请选择 v{version} 的备份；恢复前会自动备份当前配置。")
    status = Label(
        text.format(previous=error.previous, version=error.version),
        "secondary",
        dialog,
        word_wrap=True,
    )
    status.setTextFormat(Qt.TextFormat.PlainText)
    layout.addWidget(status)

    card = Card(dialog, look="inset")
    c_col = QVBoxLayout(card)
    c_col.setContentsMargins(16, 12, 16, 12)
    c_col.setSpacing(8)
    c_col.addWidget(Label(tr("可用快照"), "section", card))
    choices = ComboBox(parent=card)
    for backup in error.backups:
        tag = tr(" · 迁移前基线") if backup.get("reason") == "pre-qt-migration" else ""
        label = tr("{date} · {count} 个文件{tag}").format(
            date=_format_timestamp(backup["created_at"]),
            count=backup["file_count"],
            tag=tag,
        )
        choices.addItem(label, backup["id"])
    c_col.addWidget(choices)
    layout.addWidget(card)
    layout.addWidget(_Hairline(dialog))

    row = QHBoxLayout()
    row.setSpacing(8)
    row.addStretch(1)
    cancel = Button(tr("退出"), parent=dialog)
    restore = Button(tr("恢复所选备份"), "history", "primary", parent=dialog)
    row.addWidget(cancel)
    row.addWidget(restore)
    layout.addLayout(row)

    store = BackupStore(Path.cwd(), config.get("config_folder", "configs"))
    restored = False

    def recover() -> None:
        nonlocal restored
        try:
            store.restore(choices.currentData(), error.version)
        except (OSError, ValueError, RuntimeError) as failure:
            status.setText(str(failure))
            set_style_property(status, "tone", "danger")
            return
        restored = True
        choices.setEnabled(False)
        restore.setEnabled(False)
        status.setText(tr("配置已恢复。关闭此窗口后重新启动客户端。"))
        set_style_property(status, "tone", "success")

    restore.clicked.connect(recover)
    cancel.clicked.connect(dialog.reject)
    theme.install(dialog)
    layout.activate()
    height = (
        layout.heightForWidth(480)
        if layout.hasHeightForWidth()
        else layout.sizeHint().height()
    )
    if height > 0:
        dialog.setFixedHeight(height)
    dialog.exec()
    return restored
