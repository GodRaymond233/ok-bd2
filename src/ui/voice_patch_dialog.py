from __future__ import annotations

import os
import threading
from pathlib import Path

from ok import og
from ok.task.exceptions import ExecutorBusyException
from ok.ui.qt.kit import (
    Button,
    Card,
    Label,
    OptionGroup,
    Pill,
    ProgressRing,
    StatusDot,
    Switch,
    confirm,
    theme,
)
from ok.ui.qt.kit import (
    icon as kit_icon,
)
from PySide6.QtCore import QRectF, QSize, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.compat.voice_patch import (
    BASE_HASHES,
    LOG_FILE,
    PLUGIN,
    UPSTREAM_REPO_URL,
    import_local_voice_patch,
    inspect_voice_patch,
    install_voice_patch,
    manifest_has_managed_files,
    set_voice_patch_mode,
    uninstall_voice_patch,
)

MODE_CHOICES = (
    (
        "FullOriginal",
        "原版语音",
        "优先恢复老声优配音（含角色、有缘之客与剧情，解除剧情静音并保留心契之约）；纯新角色自动回退新版",
        "推荐",
    ),
    (
        "HybridFallback",
        "混搭模式",
        "保留新版已重录的有效语音，仅将 ≤ 50 KB 的静音空包补回原版",
        None,
    ),
    (
        "OfficialR18",
        "官方默认",
        "使用 002 无和谐客户端默认语音逻辑，不重定向语音路径",
        None,
    ),
)
MODE_KEYS = tuple(key for key, *_ in MODE_CHOICES)
DEFAULT_HINT = (
    "首次加载原版语音时，游戏会自动从官方 CDN 拉取缓存，进场可能略慢几秒；"
    "游戏内热切换后角色语音即时生效，剧情与有缘之客需重进生效。"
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


class _TintedBanner(QFrame):
    """Subtle rounded callout bar painted directly from theme tokens."""

    def __init__(self, tone: str = "warning", parent=None):
        super().__init__(parent)
        self._tone = tone
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(14, 10, 14, 10)
        self._layout.setSpacing(8)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        self._icon = QLabel(self)
        self._icon.setFixedSize(16, 18)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
        self.message = Label("", "secondary", self, word_wrap=True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        top.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignTop)
        top.addWidget(self.message, 1, Qt.AlignmentFlag.AlignTop)
        self._layout.addLayout(top)
        theme.changed.connect(self._refresh_visuals)
        self._refresh_visuals()

    def body_layout(self) -> QVBoxLayout:
        return self._layout

    def set_banner(self, tone: str, text: str) -> None:
        self._tone = tone
        self.message.setText(text)
        self._refresh_visuals()

    def _refresh_visuals(self) -> None:
        icon_name = "info" if self._tone == "info" else "alert"
        color_key = "text_secondary" if self._tone == "info" else self._tone
        self._icon.setPixmap(
            kit_icon(icon_name, color_key, 1.9).pixmap(QSize(16, 16), self.devicePixelRatioF())
        )
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._tone == "info":
            fill = theme.color("surface_alt")
            border = theme.color("border")
        else:
            accent = QColor(theme.color(self._tone))
            fill = QColor(accent)
            border = QColor(accent)
            fill.setAlphaF(0.11 if theme.is_dark() else 0.08)
            border.setAlphaF(0.42 if theme.is_dark() else 0.34)
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10.0, 10.0)


class _Hairline(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        theme.changed.connect(self.update)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("separator"))


class _SwitchRow(QWidget):
    """Clickable row pairing a title/description with a native Switch."""

    def __init__(self, title: str, description: str = "", parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.switch = Switch(False, self)
        self.title_label = Label(title, "strong", self, word_wrap=True)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.desc_label = Label(description, "caption", self, word_wrap=True)
        self.desc_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.desc_label.setVisible(bool(description))

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        text_col.addWidget(self.title_label)
        text_col.addWidget(self.desc_label)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        row.addLayout(text_col, 1)
        row.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignVCenter)

    def mouseReleaseEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.switch.isEnabled()
            and self.rect().contains(event.position().toPoint())
            and not self.switch.geometry().contains(event.position().toPoint())
        ):
            self.switch.toggle()
        super().mouseReleaseEvent(event)


class _ElidedPathLabel(Label):
    def __init__(self, parent=None):
        super().__init__("", "mono", parent)
        self._full = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_path(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._update_elide()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elide()

    def _update_elide(self) -> None:
        width = max(120, self.width() - 2)
        elided = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideMiddle, width)
        self.setText(elided)


class VoicePatchDialog(QDialog):
    OWNER = "002 语音补丁管理"
    DIALOG_WIDTH = 596

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.OWNER)
        self.setFixedWidth(self.DIALOG_WIDTH)
        self.worker = None
        self.local_files = {}
        self.state = None
        self._selected_mode = "FullOriginal"
        self._selected_va_names = False
        self._status_tone = "neutral"
        self._has_manifest = False
        self.manifest_path = (
            Path(og.config.get("config_folder", "configs")) / "voice_patch_manifest.json"
        )

        # ── Header ──────────────────────────────────────────────────────────
        self.state_pill = Pill("检测中", "neutral", self)
        title_line = QHBoxLayout()
        title_line.setContentsMargins(0, 0, 0, 0)
        title_line.setSpacing(10)
        title_line.addWidget(Label("002 语音补丁", "subtitle", self))
        title_line.addWidget(self.state_pill)
        title_line.addStretch(1)

        subtitle = Label("BD2VoiceRestore 1.2.4 (MIT) · 仅限 002 客户端", "caption", self)
        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        title_col.addLayout(title_line)
        title_col.addWidget(subtitle)

        self.open_repo = Button("", "github", "subtle", "small", parent=self)
        self.open_repo.setToolTip(f"打开上游开源仓库：{UPSTREAM_REPO_URL}")
        self.open_log = Button("日志", "file", "subtle", "small", parent=self)
        self.open_log.setToolTip("打开 BepInEx 插件运行日志（LogOutput.log）")
        self.open_folder = Button("打开目录", "folder", "subtle", "small", parent=self)
        self.open_folder.setToolTip("在资源管理器中打开 002 安装目录")
        self.refresh_button = Button("", "refresh", "subtle", "small", parent=self)
        self.refresh_button.setToolTip("重新检测 002 目录与补丁状态")
        header_box = QWidget(self)
        header_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        header = QHBoxLayout(header_box)
        header.setContentsMargins(0, 0, 0, 2)
        header.setSpacing(4)
        header.addLayout(title_col, 1)
        header.addWidget(self.open_repo, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.open_log, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.open_folder, 0, Qt.AlignmentFlag.AlignTop)
        header.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignTop)

        # ── Contextual Alert Banner (hidden when clean/normal) ──────────────
        self.alert_banner = _TintedBanner("warning", self)
        self.conflict_row = _SwitchRow(
            "安装前自动停用旧版语音插件",
            "将旧文件移至 BepInEx/disabled_plugins 备份，避免与 1.2.4 冲突",
            self.alert_banner,
        )
        self.disable_old = self.conflict_row.switch
        self.conflict_row.hide()
        self.alert_banner.body_layout().addWidget(self.conflict_row)
        self.alert_banner.hide()

        # ── Environment Summary Card ────────────────────────────────────────
        self.env_card = Card(self, look="inset")
        self.env_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        env_col = QVBoxLayout(self.env_card)
        env_col.setContentsMargins(16, 10, 16, 10)
        env_col.setSpacing(8)

        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(12)
        path_key = Label("安装位置", "caption", self.env_card)
        self.path_label = _ElidedPathLabel(self.env_card)
        path_row.addWidget(path_key, 0, Qt.AlignmentFlag.AlignVCenter)
        path_row.addWidget(self.path_label, 1, Qt.AlignmentFlag.AlignVCenter)
        env_col.addLayout(path_row)
        env_col.addWidget(_Hairline(self.env_card))

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(18)

        self.base_dot = StatusDot("neutral", self.env_card)
        self.base_value = Label("", "secondary", self.env_card)
        meta_row.addWidget(self._meta_item("插件底座", self.base_dot, self.base_value), 1)

        self.keepalive_dot = StatusDot("neutral", self.env_card)
        self.keepalive_value = Label("", "secondary", self.env_card)
        keepalive_box = self._meta_item("场景保活", self.keepalive_dot, self.keepalive_value)
        keepalive_box.setToolTip(
            "对应 BepInEx.cfg [Chainloader] HideManagerGameObject = true，"
            "防止游戏切场景后语音插件失效。"
        )
        meta_row.addWidget(keepalive_box, 1)
        env_col.addLayout(meta_row)

        self.log_sep = _Hairline(self.env_card)
        self.log_dot = StatusDot("neutral", self.env_card)
        self.log_value = Label("", "secondary", self.env_card, word_wrap=True)
        self.log_value.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.log_row_box = QWidget(self.env_card)
        log_row = QHBoxLayout(self.log_row_box)
        log_row.setContentsMargins(0, 0, 0, 0)
        log_row.setSpacing(8)
        log_row.addWidget(
            Label("运行日志", "caption", self.log_row_box), 0, Qt.AlignmentFlag.AlignVCenter
        )
        log_row.addWidget(self.log_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        log_row.addWidget(self.log_value, 1, Qt.AlignmentFlag.AlignVCenter)
        env_col.addWidget(self.log_sep)
        env_col.addWidget(self.log_row_box)
        self.log_sep.hide()
        self.log_row_box.hide()

        # ── Voice Mode Option Cards ─────────────────────────────────────────
        mode_head = QHBoxLayout()
        mode_head.setContentsMargins(0, 0, 0, 0)
        mode_head.setSpacing(8)
        mode_head.addWidget(Label("语音模式", "section", self))
        self.mode_hint = Label("安装后也可在游戏「设置 → 语言」热切换", "caption", self)
        mode_head.addWidget(self.mode_hint)
        mode_head.addStretch(1)
        self.apply_mode = Button("保存设置", "check", "tonal", "small", parent=self)
        self.apply_mode.hide()
        mode_head.addWidget(self.apply_mode)

        self.mode_group = OptionGroup(self)
        self.mode_group.set_options(
            [(title, desc, badge) for _k, title, desc, badge in MODE_CHOICES],
            0,
        )
        self.mode_group.selected.connect(self._on_mode_selected)

        self.va_card = Card(self, look="inset")
        self.va_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        va_col = QVBoxLayout(self.va_card)
        va_col.setContentsMargins(16, 8, 16, 8)
        self.va_row = _SwitchRow(
            "恢复显示声优姓名",
            "仅「原版语音」模式生效；默认关闭，避免在混搭/官方模式下声优归属错位",
            self.va_card,
        )
        self.restore_va_names = self.va_row.switch
        va_col.addWidget(self.va_row)

        mode_section = QVBoxLayout()
        mode_section.setContentsMargins(0, 0, 0, 0)
        mode_section.setSpacing(8)
        mode_section.addLayout(mode_head)
        mode_section.addWidget(self.mode_group)
        mode_section.addWidget(self.va_card)

        # ── Staged Offline Import Strip (hidden until files imported) ───────
        self.staged_card = Card(self, look="inset")
        self.staged_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        staged_row = QHBoxLayout(self.staged_card)
        staged_row.setContentsMargins(14, 7, 10, 7)
        staged_row.setSpacing(8)
        staged_row.addWidget(Label("离线已就绪", "caption", self.staged_card))
        self.staged_plugin_pill = Pill("", "neutral", self.staged_card)
        self.staged_base_pill = Pill("", "neutral", self.staged_card)
        self.clear_local = Button("清除", "x", "subtle", "small", parent=self.staged_card)
        staged_row.addWidget(self.staged_plugin_pill)
        staged_row.addWidget(self.staged_base_pill)
        staged_row.addStretch(1)
        staged_row.addWidget(self.clear_local)
        self.staged_card.hide()

        # ── Risk Consent Card / Uninstall Maintenance Card ──────────────────
        self.consent_card = Card(self, look="inset")
        self.consent_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        consent_col = QVBoxLayout(self.consent_card)
        consent_col.setContentsMargins(16, 10, 16, 10)
        consent_col.setSpacing(9)
        self.consent_note = Label(
            "主程序与更新仓不含任何插件 DLL。确认后将从 CNB 镜像 / GitHub 官方源按需下载并校验 "
            "SHA-256；仅向 002 目录写入 BepInEx 加载器与语音插件，使用风险由你自行承担。",
            "caption",
            self.consent_card,
            word_wrap=True,
        )
        self.consent_note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.consent_sep = _Hairline(self.consent_card)
        self.consent_row = _SwitchRow(
            "我已了解风险并同意安装第三方开源插件",
            "操作前请先关闭 002 客户端（001 可保持运行）",
            self.consent_card,
        )
        self.consent = self.consent_row.switch
        consent_col.addWidget(self.consent_note)
        consent_col.addWidget(self.consent_sep)
        consent_col.addWidget(self.consent_row)

        self.restore_card = Card(self, look="inset")
        self.restore_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        restore_col = QVBoxLayout(self.restore_card)
        restore_col.setContentsMargins(16, 9, 16, 9)
        self.restore_row = _SwitchRow(
            "卸载时恢复安装前的场景保活配置",
            "还原 BepInEx.cfg 中的场景保活项；若装有其他 Mod 建议保持关闭",
            self.restore_card,
        )
        self.restore_row.setToolTip(
            "对应 BepInEx.cfg [Chainloader] HideManagerGameObject，卸载时还原为安装前的值。"
        )
        self.restore_cfg = self.restore_row.switch
        restore_col.addWidget(self.restore_row)
        self.restore_card.hide()

        # ── Live Progress / Quiet Status Strip ──────────────────────────────
        self.status_bar = QWidget(self)
        self.status_bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        status_row = QHBoxLayout(self.status_bar)
        status_row.setContentsMargins(2, 0, 2, 0)
        status_row.setSpacing(8)
        self.spinner = ProgressRing(16, self.status_bar)
        self.spinner.hide()
        self.status = Label(DEFAULT_HINT, "caption", self.status_bar, word_wrap=True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.cancel_button = Button("取消", "x", "subtle", "small", parent=self.status_bar)
        self.cancel_button.hide()
        status_row.addWidget(self.spinner, 0, Qt.AlignmentFlag.AlignVCenter)
        status_row.addWidget(self.status, 1, Qt.AlignmentFlag.AlignVCenter)
        status_row.addWidget(self.cancel_button, 0, Qt.AlignmentFlag.AlignVCenter)

        # ── Single Balanced Footer Action Bar ───────────────────────────────
        self.uninstall = Button("卸载补丁", "trash", "danger", parent=self)
        self.uninstall.hide()
        self.import_button = Button("导入本地包", "file", "secondary", parent=self)
        self.import_button.setToolTip("离线导入官方 BD2VoiceRestore.dll、插件 ZIP 或 BepInEx ZIP")
        self.install_local = Button("安装已导入", "check", "primary", parent=self)
        self.install_local.hide()
        self.download = Button("下载并安装", "download", "primary", parent=self)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)
        footer.addWidget(self.uninstall)
        footer.addWidget(self.import_button)
        footer.addStretch(1)
        footer.addWidget(self.install_local)
        footer.addWidget(self.download)

        # ── Assemble Dialog ─────────────────────────────────────────────────
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(11)
        layout.addWidget(header_box)
        layout.addWidget(self.alert_banner)
        layout.addWidget(self.env_card)
        layout.addLayout(mode_section)
        layout.addWidget(self.staged_card)
        layout.addWidget(self.consent_card)
        layout.addWidget(self.restore_card)
        layout.addWidget(_Hairline(self))
        layout.addWidget(self.status_bar)
        layout.addLayout(footer)

        # ── Signals ─────────────────────────────────────────────────────────
        self.consent.toggled.connect(self.update_actions)
        self.restore_va_names.toggled.connect(self._on_va_names_toggled)
        self.download.clicked.connect(lambda: self.install(False))
        self.install_local.clicked.connect(lambda: self.install(True))
        self.import_button.clicked.connect(self.import_file)
        self.clear_local.clicked.connect(self._clear_local_files)
        self.apply_mode.clicked.connect(self.save_mode)
        self.uninstall.clicked.connect(self.remove_patch)
        self.open_repo.clicked.connect(self._open_upstream_repo)
        self.open_log.clicked.connect(self._open_plugin_log)
        self.open_folder.clicked.connect(self._open_game_folder)
        self.refresh_button.clicked.connect(self.refresh)
        self.cancel_button.clicked.connect(self.cancel_work)

        theme.install(self)
        theme.changed.connect(self._on_theme_changed)
        self.refresh()

    def _meta_item(self, title: str, dot: StatusDot, value_label: Label) -> QWidget:
        box = QWidget(self.env_card)
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        col.addWidget(Label(title, "caption", box))
        val_row = QHBoxLayout()
        val_row.setContentsMargins(0, 0, 0, 0)
        val_row.setSpacing(6)
        val_row.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)
        val_row.addWidget(value_label, 1, Qt.AlignmentFlag.AlignVCenter)
        col.addLayout(val_row)
        return box

    def _on_theme_changed(self) -> None:
        self._apply_status_style()
        self.update()

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        self._status_tone = tone
        self.status.setText(text)
        self._apply_status_style()

    def _apply_status_style(self) -> None:
        if self._status_tone in ("success", "warning", "danger"):
            self.status.setStyleSheet(f"color: {theme.color(self._status_tone).name()};")
        else:
            self.status.setStyleSheet("")

    def _fit_height(self) -> None:
        layout = self.layout()
        layout.invalidate()
        layout.activate()
        hint = (
            layout.heightForWidth(self.DIALOG_WIDTH)
            if layout.hasHeightForWidth()
            else layout.sizeHint().height()
        )
        if hint > 0:
            self.setFixedHeight(hint)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("window"))

    def _on_mode_selected(self, index: int) -> None:
        if 0 <= index < len(MODE_KEYS):
            self._selected_mode = MODE_KEYS[index]
            self.update_actions()

    def _on_va_names_toggled(self, checked: bool) -> None:
        self._selected_va_names = bool(checked)
        self.update_actions()

    def _open_upstream_repo(self) -> None:
        if not QDesktopServices.openUrl(QUrl(UPSTREAM_REPO_URL)):
            self._set_status(f"无法打开项目主页：{UPSTREAM_REPO_URL}", "danger")

    def _open_plugin_log(self) -> None:
        if self.state is None:
            return
        log_path = self.state.game_dir / LOG_FILE
        if not log_path.is_file():
            self._set_status("尚未生成 BepInEx 运行日志，请先启动一次 002 游戏。", "warning")
            return
        try:
            os.startfile(str(log_path))
        except OSError as error:
            self._set_status(f"无法打开插件日志：{error}", "danger")

    def _open_game_folder(self) -> None:
        if self.state is None:
            return
        try:
            os.startfile(str(self.state.game_dir))
        except OSError as error:
            self._set_status(f"无法打开 002 目录：{error}", "danger")

    def _clear_local_files(self) -> None:
        self.local_files.clear()
        self._set_status("已清除暂存的本地文件。", "neutral")
        self.update_actions()

    def refresh(self) -> None:
        if self.worker is not None:
            return
        try:
            state = inspect_voice_patch()
            self.state = state
            self._has_manifest = manifest_has_managed_files(self.manifest_path, state.game_dir)
            self.path_label.set_path(str(state.game_dir))

            if state.framework == "未安装":
                self.base_dot.set_tone("neutral")
                self.base_value.setText("未安装（将自动下载）")
            elif state.framework.startswith("BepInEx 5 Mono"):
                self.base_dot.set_tone("success")
                self.base_value.setText(state.framework)
            else:
                self.base_dot.set_tone("danger")
                self.base_value.setText("不兼容或不完整")

            if (state.hide_manager or "").lower() == "true":
                self.keepalive_dot.set_tone("success")
                self.keepalive_value.setText("已开启")
            else:
                self.keepalive_dot.set_tone("neutral" if not state.installed else "warning")
                self.keepalive_value.setText("安装时自动开启" if not state.installed else "未开启")

            # Header pill & contextual alert banner
            alerts = []
            banner_tone = "warning"
            if state.blocked:
                self.state_pill.setText("环境受阻")
                self.state_pill.set_tone("danger")
                banner_tone = "danger"
                alerts.append(state.blocked)
            elif state.running:
                self.state_pill.setText("002 运行中")
                self.state_pill.set_tone("warning")
                alerts.append(
                    "检测到 002 正在运行，请先关闭后再安装、切换模式或卸载（001 可保持运行）。"
                )
            elif state.installed:
                self.state_pill.setText("已安装 v1.2.4")
                self.state_pill.set_tone("success")
            else:
                self.state_pill.setText("未安装")
                self.state_pill.set_tone("neutral")

            if state.conflicts:
                alerts.append("检测到旧语音插件：" + "、".join(state.conflicts))
            if state.log_warning:
                alerts.append(state.log_warning)
            self.conflict_row.setVisible(bool(state.conflicts))
            if alerts:
                self.alert_banner.set_banner(banner_tone, "\n".join(alerts))
                self.alert_banner.show()
            else:
                self.alert_banner.hide()

            show_log = bool(state.log_status)
            self.log_sep.setVisible(show_log)
            self.log_row_box.setVisible(show_log)
            if show_log:
                if state.log_warning:
                    self.log_dot.set_tone("warning")
                elif "已加载" in state.log_status:
                    self.log_dot.set_tone("success")
                else:
                    self.log_dot.set_tone("neutral")
                self.log_value.setText(state.log_status)

            mode_index = MODE_KEYS.index(state.mode) if state.mode in MODE_KEYS else 0
            self._selected_mode = MODE_KEYS[mode_index]
            self.mode_group.set_current(mode_index)
            self._selected_va_names = bool(state.restore_va_names)
            self.restore_va_names.blockSignals(True)
            self.restore_va_names.setChecked(self._selected_va_names)
            self.restore_va_names.blockSignals(False)
        except (OSError, ValueError) as error:
            self.state = None
            self._has_manifest = False
            self.state_pill.setText("未就绪")
            self.state_pill.set_tone("danger")
            self.path_label.set_path("未检测到 002 目录")
            self.base_dot.set_tone("neutral")
            self.base_value.setText("—")
            self.keepalive_dot.set_tone("neutral")
            self.keepalive_value.setText("—")
            self.log_sep.hide()
            self.log_row_box.hide()
            self.conflict_row.hide()
            self.alert_banner.set_banner("danger", str(error))
            self.alert_banner.show()
        self.update_actions()

    def update_actions(self, *_args) -> None:
        busy = self.worker is not None
        state = self.state
        ready = state is not None and not state.running and not state.blocked
        installed = bool(state is not None and state.installed)
        clean = bool(state is not None and state.framework == "未安装")
        consent = self.consent.isChecked()

        # Staged offline import pills
        has_local = bool(self.local_files)
        has_plugin = PLUGIN in self.local_files
        has_base = BASE_HASHES.keys() <= self.local_files.keys()
        offline_complete = has_plugin and (not clean or has_base)
        self.staged_card.setVisible(has_local)
        if has_local:
            self.staged_plugin_pill.setText("插件 1.2.4" if has_plugin else "缺少插件 DLL")
            self.staged_plugin_pill.set_tone("success" if has_plugin else "warning")
            self.staged_base_pill.setVisible(clean or has_base)
            self.staged_base_pill.setText("BepInEx 底座" if has_base else "还需底座 ZIP")
            self.staged_base_pill.set_tone("success" if has_base else "warning")
        self.clear_local.setEnabled(not busy)

        # Collapse long consent disclaimer once v1.2.4 is already installed
        self.consent_note.setVisible(not installed)
        self.consent_sep.setVisible(not installed)
        self.consent_row.desc_label.setText(
            "仅在校验 / 重装或离线安装时需要开启（001 可保持运行）"
            if installed
            else "操作前请先关闭 002 客户端（001 可保持运行）"
        )

        # Save settings button only when installed
        settings_dirty = installed and (
            self._selected_mode != state.mode
            or self._selected_va_names != bool(state.restore_va_names)
        )
        self.apply_mode.setVisible(installed)
        self.apply_mode.setEnabled(not busy and ready and settings_dirty)
        self.apply_mode.set_variant("primary" if settings_dirty else "tonal")
        self.apply_mode.setText("保存设置" if settings_dirty else "已生效")
        self.mode_hint.setVisible(not installed)

        va_applicable = self._selected_mode == "FullOriginal"
        self.restore_va_names.setEnabled(not busy and va_applicable)
        self.va_row.desc_label.setText(
            "仅「原版语音」模式生效；开启后角色/服装页将恢复显示旧版声优名"
            if va_applicable
            else "当前非「原版语音」模式，插件会自动忽略此项（避免声优归属错位）"
        )

        # Maintenance row only when manifest tracks files
        self.restore_card.setVisible(self._has_manifest)
        self.restore_cfg.setEnabled(not busy)

        # Footer action hierarchy
        self.uninstall.setVisible(self._has_manifest)
        self.uninstall.setEnabled(not busy and ready and self._has_manifest)
        self.import_button.setEnabled(not busy)
        self.import_button.set_variant("subtle" if self._has_manifest else "secondary")
        self.import_button.setText("导入离线包" if self._has_manifest else "导入本地包")

        self.install_local.setVisible(has_local)
        self.install_local.setEnabled(not busy and ready and consent and offline_complete)
        if has_local and not offline_complete:
            missing = "插件 DLL" if not has_plugin else "BepInEx 5.4.23.3 x64 ZIP"
            self.install_local.setToolTip(f"还需要导入 {missing}")
        else:
            self.install_local.setToolTip("仅使用已校验的本地文件离线安装")

        if installed:
            self.download.setText("校验 / 重装")
            self.download.set_icon("refresh")
            self.download.set_variant("secondary")
        else:
            self.download.setText("在线下载安装" if has_local else "下载并安装")
            self.download.set_icon("download")
            self.download.set_variant("secondary" if offline_complete else "primary")
        self.download.setEnabled(not busy and ready and consent)

        self.mode_group.setEnabled(not busy)
        self.disable_old.setEnabled(not busy)
        self.consent.setEnabled(not busy)
        self.refresh_button.setEnabled(not busy)
        self.open_repo.setEnabled(not busy)
        self.open_log.setEnabled(not busy and state is not None and state.has_log)
        self.open_folder.setEnabled(not busy and state is not None)
        self.spinner.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self._fit_height()

    def start_work(self, operation) -> None:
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
            self._set_status("请先结束任务、启动或问题报告，并暂停执行器。", "warning")
            return
        try:
            acquired = executor.acquire_exclusive(self.OWNER)
        except ExecutorBusyException as error:
            self._set_status(str(error), "warning")
            return
        if not acquired:
            self._set_status("其他操作正在控制程序，请稍后重试。", "warning")
            return
        if executor.current_task is not None or executor.current_job:
            executor.release_exclusive(self.OWNER)
            self._set_status("请等待任务结束后重试。", "warning")
            return
        try:
            self.worker = PatchWorker(operation, self)
            self.worker.progress.connect(self._set_status)
            self.worker.finished.connect(self.finished_work)
            self._set_status("正在处理，请稍候…", "neutral")
            self.update_actions()
            self.worker.start()
        except Exception as error:
            executor.release_exclusive(self.OWNER)
            if self.worker is not None:
                self.worker.deleteLater()
                self.worker = None
            self._set_status(str(error), "danger")
            self.update_actions()

    def finished_work(self) -> None:
        worker = self.worker
        self.worker = None
        og.executor.release_exclusive(self.OWNER)
        if worker.error:
            tone = "warning" if "取消" in worker.error else "danger"
            self._set_status(worker.error, tone)
        elif isinstance(worker.result, dict):
            self.local_files.update(worker.result)
            clean = self.state is not None and self.state.framework == "未安装"
            ready_offline = PLUGIN in self.local_files and (
                not clean or BASE_HASHES.keys() <= self.local_files.keys()
            )
            if ready_offline:
                self._set_status(
                    "本地文件 SHA-256 校验通过，勾选同意后即可点击「安装已导入」。",
                    "success",
                )
            else:
                need = (
                    "BD2VoiceRestore.dll"
                    if PLUGIN not in self.local_files
                    else "BepInEx 底座 ZIP"
                )
                self._set_status(f"已校验部分文件，还需继续导入 {need}。", "warning")
        else:
            self._set_status(str(worker.result), "success")
        worker.deleteLater()
        self.refresh()

    def install(self, offline: bool) -> None:
        if not self.state or not self.consent.isChecked():
            return
        game_dir = self.state.game_dir
        mode = self._selected_mode
        restore_va = self._selected_va_names
        disable = self.disable_old.isChecked()
        files = dict(self.local_files)
        self.start_work(
            lambda cancel, progress: install_voice_patch(
                game_dir,
                confirmed=True,
                disable_conflicts=disable,
                mode=mode,
                restore_va_names=restore_va,
                local_files=files if offline else None,
                offline=offline,
                manifest_path=self.manifest_path,
                cancel=cancel,
                progress=progress,
            )
        )

    def import_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "导入插件 DLL、插件包或 BepInEx 底座",
            "",
            "插件文件 (*.dll *.zip)",
        )
        if path:
            self.start_work(lambda cancel, _progress: import_local_voice_patch(path, cancel=cancel))

    def save_mode(self) -> None:
        if self.state:
            root, mode, restore_va = (
                self.state.game_dir,
                self._selected_mode,
                self._selected_va_names,
            )
            self.start_work(
                lambda _cancel, _progress: set_voice_patch_mode(
                    root,
                    mode,
                    restore_va_names=restore_va,
                    manifest_path=self.manifest_path,
                )
            )

    def remove_patch(self) -> None:
        if self.state and confirm(
            self,
            "卸载 002 语音补丁",
            "将按安装清单移除脚本写入的插件文件；其他 Mod 与已修改的配置文件会自动保留。",
            ok_text="确认卸载",
            danger=True,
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

    def cancel_work(self) -> None:
        if self.worker is not None:
            self.worker.cancel.set()
            self._set_status("正在取消，等待当前请求结束或回滚完成…", "warning")

    def reject(self) -> None:
        if self.worker is not None:
            self.cancel_work()
        else:
            super().reject()

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.cancel_work()
            event.ignore()
        else:
            super().closeEvent(event)
