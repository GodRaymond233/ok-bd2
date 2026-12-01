from pathlib import Path

from ok import og
from ok.ui.qt.kit import Button, Label, show_toast, theme
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QVBoxLayout,
)

from src.diagnostics.report_session import ReportSession
from src.diagnostics.service import DiagnosticsManager
from src.executor_guard import legacy_guard


class ReportDialog(QDialog):
    built = Signal(object, str)

    def __init__(self, session, parent):
        super().__init__(parent)
        self.session = session
        self.building = False
        self.setWindowTitle("生成问题报告")
        self.resize(640, 480)
        layout = QVBoxLayout(self)
        snapshot = session.snapshot
        preview = Label("当前没有可预览的游戏画面")
        frame = snapshot.frame
        self.include = QCheckBox("附带此刻的游戏截图")
        self.include.setEnabled(frame is not None)
        if frame is not None:
            import cv2

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
            preview.setPixmap(QPixmap.fromImage(image).scaled(
                QSize(580, 240), Qt.KeepAspectRatio, Qt.SmoothTransformation,
            ))
        self.description = QPlainTextEdit()
        self.description.setPlaceholderText("当时在做什么？画面停在哪里？")
        self.status = Label("；".join(snapshot.warnings), word_wrap=True)
        for widget in (preview, self.include, self.description, self.status):
            layout.addWidget(widget)
        row = QHBoxLayout()
        self.cancel = Button("关闭")
        self.resume = Button("继续原任务")
        self.save = Button("生成报告", variant="primary")
        self.cancel.clicked.connect(self.reject)
        self.resume.clicked.connect(self.resume_task)
        self.resume.setEnabled(session.can_resume())
        self.save.clicked.connect(self.build)
        for button in (self.cancel, self.resume, self.save):
            row.addWidget(button)
        layout.addLayout(row)
        self.built.connect(self.on_built)
        theme.install(self)

    def build(self):
        description = self.description.toPlainText()
        include = self.include.isChecked()
        self.building = True
        self.status.setText("正在整理诊断日志…")
        for widget in (self.cancel, self.resume, self.save, self.description, self.include):
            widget.setEnabled(False)

        def build_zip():
            try:
                result = self.session.build(description, include)
            except Exception as error:
                self.built.emit(None, str(error))
            else:
                self.built.emit(result, "")

        QThreadPool.globalInstance().start(build_zip)

    def on_built(self, result, error):
        self.building = False
        self.cancel.setEnabled(True)
        self.resume.setEnabled(self.session.can_resume())
        if error:
            self.status.setText(error)
            self.save.setEnabled(True)
            self.description.setEnabled(True)
            self.include.setEnabled(self.session.snapshot.frame is not None)
        else:
            QApplication.clipboard().setText(result.group_message)
            self.status.setText(f"报告已生成，反馈文案已复制。\n{result.archive_path}")

    def resume_task(self):
        try:
            self.session.finish(True)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.accept()

    def reject(self):
        if not self.building:
            super().reject()

    def closeEvent(self, event):
        if self.building:
            event.ignore()
        else:
            super().closeEvent(event)


class ReportTab(CustomTab):
    name = "问题报告"
    icon = "bug"
    failure_received = Signal(object)

    def __init__(self):
        super().__init__()
        self.failure = None
        self.result = None
        self.session = None
        self.add_widget(Label("问题报告", "title"))
        self.status = Label("记录游戏现场并暂停执行器，生成可供反馈的诊断 ZIP。", word_wrap=True)
        self.add_widget(self.status)
        row = QHBoxLayout()
        self.capture = Button("记录现场", "camera", "primary")
        self.copy = Button("复制反馈文案", "chat")
        self.reveal = Button("打开报告目录", "folder")
        self.capture.clicked.connect(self.open_report)
        self.copy.clicked.connect(self.copy_message)
        self.reveal.clicked.connect(self.reveal_report)
        for button in (self.capture, self.copy, self.reveal):
            row.addWidget(button)
        row.addStretch()
        self.addLayout(row)
        self.copy.setEnabled(False)
        self.reveal.setEnabled(False)
        self.failure_received.connect(self.on_failure)
        self.evidence = og.my_app.diagnostic_evidence
        notifier = self.failure_received.emit
        self.evidence.failure_notifier = notifier

        def disconnect():
            if self.evidence.failure_notifier is notifier:
                self.evidence.failure_notifier = None

        self.destroyed.connect(disconnect)

    def on_failure(self, failure):
        self.failure = failure
        text = f"{failure['task_name']} 执行失败，可生成问题报告。"
        self.status.setText(text)
        self.evidence.report_action("prompt_offered", failure["run"])
        window = self.window()
        show_toast(window, text, tone="warning",
                   action=("查看", lambda: window.switch_to(self)), duration=8000)

    def open_report(self):
        if self.session or og.app.start_controller.starting:
            self.status.setText("请先等待游戏启动或当前报告处理完成。")
            return
        session = ReportSession(
            DiagnosticsManager(project_root=Path.cwd(), output_dir=Path("logs/reports"),
                               app_version=str(og.config["version"])),
            self.executor, og.device_manager, self.evidence,
            lambda: legacy_guard().blocking_message(force=True),
        )
        self.session = session
        og.app.diagnostic_pause = True
        try:
            session.prepare(self.failure)
            self.failure = None
            dialog = ReportDialog(session, self)
            try:
                dialog.exec()
            finally:
                dialog.deleteLater()
            if session.result:
                self.result = session.result
                self.status.setText(str(self.result.archive_path.resolve()))
                self.copy.setEnabled(True)
                self.reveal.setEnabled(True)
        except Exception as error:
            self.status.setText(f"记录现场失败：{error}")
        finally:
            session.finish(False)
            og.app.diagnostic_pause = False
            self.session = None

    def copy_message(self):
        if self.result:
            QApplication.clipboard().setText(self.result.group_message)

    def reveal_report(self):
        from ok.util.explorer import reveal_in_explorer

        if self.result and self.result.archive_path.is_file():
            reveal_in_explorer(self.result.archive_path.resolve())
