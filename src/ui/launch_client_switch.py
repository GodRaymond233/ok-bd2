from ok import og
from ok.ui.qt.Communicate import communicate
from ok.ui.qt.kit.feedback import Pill
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.options import OptionGroup
from ok.ui.qt.kit.theme import theme
from ok.ui.qt.tasks.config_editors import ConfigEditor
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QEvent,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
)
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QSizePolicy, QWidget

from src.compat.starter_launch import (
    LAUNCH_CLIENT,
    LAUNCH_MODE,
    SHOW_CLIENT_SWITCH,
    STARTER,
    current_launch_choice,
)
from src.game_path import (
    CLIENT_001,
    CLIENT_002,
    CLIENT_GAME_IDS,
    discover_client_installs,
    game_id_for_exe,
)

STATUS_LABELS = {
    "ready": "已就绪",
    "unregistered_dir": "未登记",
    "missing": "未安装",
    "exe_missing": "程序缺失",
    "bad_execute": "登记无效",
    "identity_mismatch": "版本冲突",
}


def _mix_color(start: QColor, end: QColor, ratio: float) -> QColor:
    t = max(0.0, min(1.0, ratio))
    return QColor(
        round(start.red() + (end.red() - start.red()) * t),
        round(start.green() + (end.green() - start.green()) * t),
        round(start.blue() + (end.blue() - start.blue()) * t),
        round(start.alpha() + (end.alpha() - start.alpha()) * t),
    )


class ClientToggleSwitch(QAbstractButton):
    """Large iOS-style in-track toggle: left (off) = 001 原版, right (on) = 002 无和谐."""

    TRACK_WIDTH = 120
    TRACK_HEIGHT = 36
    MARGIN = 3
    PAD = 3
    KNOB_SIZE = 30
    PRESS_STRETCH = 7
    SLIDE_MS = 260
    PRESS_MS = 110

    def __init__(self, checked: bool = True, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("游戏客户端切换开关")
        self._position = 1.0 if checked else 0.0
        self._press = 0.0
        self._hovered = False
        self._alert_tone = ""
        self._keyboard_focus = False

        curve = QEasingCurve(QEasingCurve.Type.OutBack)
        curve.setOvershoot(0.65)
        self._slide_anim = QPropertyAnimation(self, b"position", self)
        self._slide_anim.setDuration(self.SLIDE_MS)
        self._slide_anim.setEasingCurve(curve)

        self._press_anim = QPropertyAnimation(self, b"press", self)
        self._press_anim.setDuration(self.PRESS_MS)
        self._press_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self.setChecked(checked)
        self.toggled.connect(self._animate_slide)
        theme.changed.connect(self.update)

    def sizeHint(self) -> QSize:
        return QSize(self.TRACK_WIDTH + self.MARGIN * 2, self.TRACK_HEIGHT + self.MARGIN * 2)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def _get_position(self) -> float:
        return self._position

    def _set_position(self, value: float) -> None:
        self._position = float(value)
        self.update()

    position = Property(float, _get_position, _set_position)

    def _get_press(self) -> float:
        return self._press

    def _set_press(self, value: float) -> None:
        self._press = max(0.0, min(1.0, float(value)))
        self.update()

    press = Property(float, _get_press, _set_press)

    @property
    def alert_tone(self) -> str:
        return self._alert_tone

    def set_alert_tone(self, tone: str) -> None:
        if tone != self._alert_tone:
            self._alert_tone = tone
            self.update()

    def sync_checked(self, checked: bool) -> None:
        """Sync checked state from config without re-emitting click signals."""
        if self.isChecked() == checked:
            return
        self.blockSignals(True)
        self.setChecked(checked)
        self.blockSignals(False)
        self._animate_slide(checked)

    def _animate_slide(self, checked: bool) -> None:
        target = 1.0 if checked else 0.0
        self._slide_anim.stop()
        if not self.isVisible():
            self._set_position(target)
            return
        self._slide_anim.setStartValue(self._position)
        self._slide_anim.setEndValue(target)
        self._slide_anim.start()

    def _animate_press(self, pressed: bool) -> None:
        target = 1.0 if pressed else 0.0
        self._press_anim.stop()
        if not self.isVisible():
            self._set_press(target)
            return
        self._press_anim.setStartValue(self._press)
        self._press_anim.setEndValue(target)
        self._press_anim.start()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if self._press > 0.0:
            self._animate_press(False)
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._animate_press(True)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._animate_press(False)
        super().mouseReleaseEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.EnabledChange:
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if self.isEnabled()
                else Qt.CursorShape.ArrowCursor
            )
            if not self.isEnabled():
                self._press_anim.stop()
                self._press = 0.0
            self.update()
        super().changeEvent(event)

    def focusInEvent(self, event) -> None:
        self._keyboard_focus = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
        )
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:
        self._keyboard_focus = False
        super().focusOutEvent(event)

    def hitButton(self, pos) -> bool:
        return self._track_rect().contains(QPointF(pos))

    def _track_rect(self) -> QRectF:
        x = (self.width() - self.TRACK_WIDTH) / 2.0
        y = (self.height() - self.TRACK_HEIGHT) / 2.0
        return QRectF(x, y, self.TRACK_WIDTH, self.TRACK_HEIGHT)

    def _off_track_color(self) -> QColor:
        if theme.is_dark():
            base = _mix_color(theme.color("control_hover"), theme.color("switch_off"), 0.5)
            return base.lighter(110) if self._hovered and self.isEnabled() else base
        base = _mix_color(theme.color("border_strong"), theme.color("switch_off"), 0.24)
        return base.darker(104) if self._hovered and self.isEnabled() else base

    def _paint_track(
        self, painter: QPainter, track: QRectF, radius: float, accent: QColor, t: float
    ) -> None:
        track_color = _mix_color(self._off_track_color(), accent, t)
        if self._alert_tone in ("warning", "danger"):
            ring = QColor(theme.color(self._alert_tone))
            ring.setAlphaF(0.55)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ring, 2.0))
            painter.drawRoundedRect(
                track.adjusted(-1.0, -1.0, 1.0, 1.0), radius + 1.0, radius + 1.0
            )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(track, radius, radius)

        inner_rim = QColor(0, 0, 0, 26 if not theme.is_dark() else 48)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(inner_rim, 1.0))
        painter.drawRoundedRect(track.adjusted(0.5, 0.5, -0.5, -0.5), radius - 0.5, radius - 0.5)

    def _paint_labels(self, painter: QPainter, track: QRectF, t: float) -> None:
        label_font = QFont(self.font())
        label_font.setPixelSize(12)
        label_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(label_font)

        if t > 0.02:
            on_rect = QRectF(
                track.left() + 12.0 - 4.0 * (1.0 - t),
                track.top(),
                track.width() - self.KNOB_SIZE - self.PAD - 14.0,
                track.height(),
            )
            painter.setPen(QColor(0, 0, 0, round(42 * t)))
            painter.drawText(on_rect.translated(0.0, 0.7), Qt.AlignmentFlag.AlignCenter, "无和谐")
            on_text = QColor(theme.color("on_accent"))
            on_text.setAlphaF(t)
            painter.setPen(on_text)
            painter.drawText(on_rect, Qt.AlignmentFlag.AlignCenter, "无和谐")

        off_alpha = 1.0 - t
        if off_alpha > 0.02:
            off_rect = QRectF(
                track.left() + self.PAD + self.KNOB_SIZE + 2.0 + 4.0 * t,
                track.top(),
                track.width() - self.KNOB_SIZE - self.PAD - 14.0,
                track.height(),
            )
            off_text = QColor(theme.color("text"))
            off_text.setAlphaF(0.9 * off_alpha)
            painter.setPen(off_text)
            painter.drawText(off_rect, Qt.AlignmentFlag.AlignCenter, "原版")

    def _paint_thumb(
        self, painter: QPainter, track: QRectF, accent: QColor, p: float, t: float
    ) -> None:
        stretch = self.PRESS_STRETCH * self._press
        knob_w = self.KNOB_SIZE + stretch
        knob_h = self.KNOB_SIZE
        min_x = track.left() + self.PAD
        max_x = track.right() - self.PAD - self.KNOB_SIZE
        knob_x = min_x + (max_x - min_x) * p - stretch * t
        knob_x = max(track.left() + 1.5, min(track.right() - 1.5 - knob_w, knob_x))
        knob_y = track.top() + (track.height() - knob_h) / 2.0
        knob_rect = QRectF(knob_x, knob_y, knob_w, knob_h)
        knob_radius = knob_h / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        for dy, expand, alpha in ((2.0, 0.6, 28), (1.0, 0.2, 34)):
            painter.setBrush(QColor(0, 0, 0, alpha if not theme.is_dark() else alpha + 20))
            painter.drawRoundedRect(
                knob_rect.adjusted(-expand, dy - expand, expand, dy + expand),
                knob_radius + expand,
                knob_radius + expand,
            )

        painter.setBrush(theme.color("on_accent"))
        painter.setPen(QPen(QColor(0, 0, 0, 18), 0.6))
        painter.drawRoundedRect(knob_rect, knob_radius, knob_radius)

        code_font = QFont()
        code_font.setFamilies(["Cascadia Mono", "Consolas"])
        code_font.setStyleHint(QFont.StyleHint.Monospace)
        code_font.setPixelSize(9)
        code_font.setWeight(QFont.Weight.Bold)
        painter.setFont(code_font)
        off_code_color = QColor("#4A4A55") if theme.is_dark() else theme.color("text_secondary")
        painter.setPen(_mix_color(off_code_color, accent, t))
        painter.drawText(
            knob_rect.translated(0.0, 0.3),
            Qt.AlignmentFlag.AlignCenter,
            "002" if t >= 0.5 else "001",
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        enabled = self.isEnabled()
        if not enabled:
            painter.setOpacity(0.46)

        if self._slide_anim.state() != QPropertyAnimation.State.Running:
            self._position = 1.0 if self.isChecked() else 0.0
        p = self._position
        t = max(0.0, min(1.0, p))

        track = self._track_rect()
        radius = track.height() / 2.0
        accent = theme.accent()
        if self._hovered and enabled:
            accent = accent.lighter(106) if theme.is_dark() else accent.darker(105)

        self._paint_track(painter, track, radius, accent, t)
        self._paint_labels(painter, track, t)
        self._paint_thumb(painter, track, accent, p, t)

        if self.hasFocus() and self._keyboard_focus:
            painter.setOpacity(1.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme.accent(), 1.6))
            painter.drawRoundedRect(
                track.adjusted(-2.0, -2.0, 2.0, 2.0), radius + 2.0, radius + 2.0
            )


class ClientSwitch(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.bar = window.run_bar
        self.options = og.global_config.get_config("Basic Options")
        self.choices = list(CLIENT_GAME_IDS)
        self.installs = discover_client_installs()
        self._signature = None
        self._starting = False

        # Assumes ok-script's run_bar exposes popover.interaction_group and connection_pill
        # so the 001/002 selector stays aligned with upstream controls.
        popover = self.bar.popover
        self.group = OptionGroup(popover)
        self.group.selected.connect(lambda index: self.select(self.choices[index]))
        self.notice = Label("", "secondary", popover, word_wrap=True)
        layout = popover.layout()
        index = layout.indexOf(popover.interaction_group) + 1
        layout.insertWidget(index, Label("游戏客户端", "section", popover))
        layout.insertWidget(index + 1, self.group)
        layout.insertWidget(index + 2, self.notice)
        popover.installEventFilter(self)
        popover.refresh_button.clicked.connect(self.scan)

        self.toolbar = QWidget(self.bar)
        row = QHBoxLayout(self.toolbar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.toggle = ClientToggleSwitch(current_launch_choice() == CLIENT_002, parent=self.toolbar)
        self.toggle.clicked.connect(
            lambda checked=False: self.select(CLIENT_002 if checked else CLIENT_001)
        )
        row.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        self.status_pill = Pill("", "neutral", self.toolbar)
        self.status_pill.hide()
        row.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignVCenter)
        self.bar.layout().insertWidget(
            self.bar.layout().indexOf(self.bar.connection_pill) + 1,
            self.toolbar,
            0,
            Qt.AlignmentFlag.AlignVCenter,
        )
        self.bar.timer.timeout.connect(self.refresh)
        communicate.starting_emulator.connect(self.on_starting)
        communicate.executor_paused.connect(self.refresh)
        communicate.window.connect(self.refresh)
        self.refresh()

    def eventFilter(self, watched, event):
        if watched is self.bar.popover and event.type() == QEvent.Type.Show:
            self.scan()
        return super().eventFilter(watched, event)

    def scan(self):
        self.installs = discover_client_installs()
        self.refresh()

    def on_starting(self, done, _error, _seconds):
        self._starting = not done
        self.refresh()

    def editable(self):
        controller = getattr(og.app, "start_controller", None)
        return (
            self.options.get(LAUNCH_MODE, STARTER) == STARTER
            and og.executor.paused
            and not og.executor.exclusive_owner
            and not self._starting
            and not bool(getattr(controller, "starting", False))
        )

    def select(self, choice):
        if self.editable():
            self.options[LAUNCH_CLIENT] = choice
        self.refresh()

    def refresh(self, *_args):
        choice = current_launch_choice()
        starter = self.options.get(LAUNCH_MODE, STARTER) == STARTER
        editable = self.editable()
        self.toolbar.setVisible(starter and bool(self.options.get(SHOW_CLIENT_SWITCH, True)))
        self.group.setEnabled(editable)
        manager = og.device_manager
        device = manager.get_preferred_device()
        hwnd = manager.hwnd_window
        connected = bool(device and device.get("connected") and hwnd and hwnd.exists)
        running = game_id_for_exe(str(hwnd.exe_full_path or ""), self.installs) if connected else ""
        target = CLIENT_GAME_IDS.get(choice, "")
        target_install = self.installs.get(target)
        target_ready = bool(target_install and target_install.status == "ready")
        mismatch = bool(running and running != target)
        notice = (
            f"当前连接 {running[-3:]}，下次启动目标为 {target[-3:]}。"
            "切换后请手动关闭当前游戏再启动。"
            if mismatch
            else ("当前连接的客户端版本未识别" if connected and not running else "")
        )
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))

        self.toggle.setEnabled(editable)
        self.toggle.sync_checked(choice == CLIENT_002)
        if target_install is not None and not target_ready:
            status_text = STATUS_LABELS.get(target_install.status, "不可用")
            self.toggle.set_alert_tone("danger")
            self.status_pill.set_tone("danger")
            self.status_pill.setText(f"{target[-3:]} {status_text}")
            self.status_pill.show()
            tooltip = f"下次启动：{choice}（{status_text}，启动时将中止并提示）"
        elif mismatch:
            self.toggle.set_alert_tone("warning")
            self.status_pill.set_tone("warning")
            self.status_pill.setText(f"当前 {running[-3:]}")
            self.status_pill.show()
            tooltip = notice
        elif running:
            self.toggle.set_alert_tone("")
            self.status_pill.set_tone("neutral")
            self.status_pill.setText(f"运行中 {running[-3:]}")
            self.status_pill.show()
            tooltip = f"当前运行并锁定下次启动：{choice}"
        else:
            self.toggle.set_alert_tone("")
            self.status_pill.setText("")
            self.status_pill.hide()
            tooltip = f"下次启动：{choice}（左＝001 原版，右＝002 无和谐）"
        self.toggle.setToolTip(tooltip)
        self.toolbar.setToolTip(tooltip)

        rows = []
        for value, gid in CLIENT_GAME_IDS.items():
            install = self.installs[gid]
            badge = "运行中" if gid == running else STATUS_LABELS[install.status]
            rows.append((value, install.path or "未发现安装目录", badge))
        signature = (choice, tuple(rows))
        if signature != self._signature:
            self._signature = signature
            self.group.set_options(
                rows, self.choices.index(choice) if choice in self.choices else -1
            )
            for card, value in zip(self.group.cards, self.choices):
                install = self.installs[CLIENT_GAME_IDS[value]]
                card.badge.set_tone("success" if install.status == "ready" else "warning")
            if self.bar.popover.isVisible():
                self.bar.popover.reposition()
        self.group.set_current(self.choices.index(choice) if choice in self.choices else -1)
        for editor in self.window.findChildren(ConfigEditor):
            if editor.config is not self.options or editor.key not in {
                LAUNCH_CLIENT,
                SHOW_CLIENT_SWITCH,
                LAUNCH_MODE,
            }:
                continue
            if not getattr(editor, "_bd2_client_bound", False):
                editor._bd2_client_bound = True
                editor.value_changed.connect(self.refresh)
            if editor.key == LAUNCH_CLIENT:
                editor.setEnabled(editable)
            editor.update_value()


def install_client_switch(window):
    """Attach the 001/002 client switch widget to the main window run bar (idempotent).

    @param window Main window exposing ``run_bar`` with ``popover`` and ``connection_pill``.
    @returns None.
    """
    if not hasattr(window, "launch_client_switch"):
        window.launch_client_switch = ClientSwitch(window)
