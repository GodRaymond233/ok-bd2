from ok.core.events import communicate
from ok.ui.qt.kit import Button, Label, theme
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout

from src.compat.starter_guard import starter_wait_status


class StarterWaitDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.cancel_event = None
        self.seconds = 0
        self.setWindowTitle("等待 Neowiz Starter")
        self.message = Label("", word_wrap=True)
        self.message.setTextFormat(Qt.PlainText)
        self.cancel = Button("取消等待")
        self.cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.cancel)
        self.setMinimumWidth(420)
        theme.install(self)
        starter_wait_status.connect(self.on_status)
        communicate.starting_emulator.connect(self.on_starting)
        self.destroyed.connect(lambda: starter_wait_status.disconnect(self.on_status))
        self.destroyed.connect(lambda: communicate.starting_emulator.disconnect(self.on_starting))

    def on_status(self, message, event):
        if not event.is_set():
            self.cancel_event = event
            remaining = f"（剩余 {self.seconds} 秒）" if self.seconds else ""
            self.message.setText(message or f"正在等待游戏窗口{remaining}…")
            self.show()

    def on_starting(self, done, error=None, seconds=0):
        self.seconds = seconds
        if done or error:
            self.cancel_event = None
            self.hide()

    def reject(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
        super().reject()
