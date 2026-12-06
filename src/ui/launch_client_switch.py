from ok import og
from ok.ui.qt.Communicate import communicate
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.labels import Label
from ok.ui.qt.kit.options import OptionGroup
from ok.ui.qt.tasks.config_editors import ConfigEditor
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QHBoxLayout, QWidget

from src.compat.starter_launch import (
    LAUNCH_CLIENT,
    LAUNCH_MODE,
    SHOW_CLIENT_SWITCH,
    STARTER,
    current_launch_choice,
)
from src.game_path import CLIENT_GAME_IDS, discover_client_installs, game_id_for_exe

STATUS_LABELS = {
    "ready": "已就绪",
    "unregistered_dir": "未登记",
    "missing": "未安装",
    "exe_missing": "程序缺失",
    "bad_execute": "登记无效",
    "identity_mismatch": "版本冲突",
}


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
        row.setSpacing(2)
        self.buttons = {}
        for choice in self.choices:
            button = Button(choice[:3], variant="subtle", size="small", parent=self.toolbar)
            button.clicked.connect(lambda _checked=False, value=choice: self.select(value))
            row.addWidget(button)
            self.buttons[choice] = button
        self.running_label = Label("", "caption", self.toolbar)
        row.addWidget(self.running_label)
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
        mismatch = bool(running and running != target)
        notice = (
            f"当前连接 {running[-3:]}，下次启动目标为 {target[-3:]}。"
            "切换后请手动关闭当前游戏再启动。"
            if mismatch
            else ("当前连接的客户端版本未识别" if connected and not running else "")
        )
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))
        self.running_label.setText(f"连接 {running[-3:]}" if running else "")
        self.running_label.setVisible(bool(running))
        self.toolbar.setToolTip(notice or f"下次启动：{choice}")
        rows = []
        for value, gid in CLIENT_GAME_IDS.items():
            install = self.installs[gid]
            badge = "运行中" if gid == running else STATUS_LABELS[install.status]
            rows.append((value, install.path or "未发现安装目录", badge))
            button = self.buttons[value]
            button.setEnabled(editable)
            selected = value == choice
            button.set_variant("primary" if selected else "subtle")
            button.setText(
                value[:3] + (" !" if selected and (mismatch or install.status != "ready") else "")
            )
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
    if not hasattr(window, "launch_client_switch"):
        window.launch_client_switch = ClientSwitch(window)
