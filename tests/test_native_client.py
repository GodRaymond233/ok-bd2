import json
import os
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from ok import Config
from PySide6.QtCore import QUrl
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QApplication, QTextBrowser, QWidget

from src.compat.starter_wait_ui import StarterWaitDialog
from src.diagnostics.report_session import ReportSession
from src.diagnostics.service import DiagnosticsManager
from src.task_guides import GUIDE_ROOT, GUIDES
from src.tasks.quick_hunt_plan import LEGACY_KEYS, PLAN_KEY, load_book
from src.ui.quick_hunt_plan_editor import QuickHuntPlanDialog
from src.ui.task_dialogs import GuideDialog, TradeInventoryDialog


class NativeWidgetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_daily_board_controls_persist_and_dispatch_the_selected_mode(self):
        from src.ui.daily import DailyTab
        from tests.test_today import _batch_executor

        folder = self.enterContext(tempfile.TemporaryDirectory())
        executor, _ = _batch_executor()
        batch = executor.onetime_tasks[0]
        batch.config = Config("batch", {**batch.config, "完成日常后自动关机": False}, folder=folder)
        batch.request_run_mode = Mock()
        for task in executor.onetime_tasks:
            task.enabled = False
        executor.current_task = None
        controller = Mock(starting=False)
        app = SimpleNamespace(start_controller=controller)
        with (
            patch("src.ui.daily.og", SimpleNamespace(app=app, executor=executor)),
            patch("src.ui.daily.install_task_actions"),
        ):
            tab = DailyTab()
            self.addCleanup(tab.deleteLater)
            tab.executor = executor
            tab.refresh()
            tab.all.click()
            tab.remaining.click()
            self.assertEqual(["all", "incomplete"],
                             [call.args[0] for call in batch.request_run_mode.call_args_list])
            controller.start.assert_called_with(batch)
            tab.rows["狩猎"][1].click()
            tab.batch_options["完成日常后自动关机"].click()
            saved = json.loads(Path(batch.config.config_file).read_text("utf-8"))
            self.assertFalse(saved["狩猎"])
            self.assertTrue(saved["完成日常后自动关机"])
            controller.starting = True
            tab.refresh()
            self.assertFalse(tab.all.isEnabled())
            self.assertFalse(tab.batch_options["完成日常后自动关机"].isEnabled())

    def test_hunt_edit_preview_validation_and_atomic_save(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        defaults = {PLAN_KEY: "", "其他设置": 7}
        config = Config("hunt", defaults, folder=folder)
        dialog = QuickHuntPlanDialog(config)
        self.addCleanup(dialog.deleteLater)
        dialog.add_preset(2)
        dialog.reserve.setValue(12)
        self.assertTrue(dialog.preview_label.text())
        path = Path(config.config_file)
        before = path.read_bytes()
        with patch("os.replace", side_effect=OSError("disk full")):
            dialog.save()
        self.assertIn("disk full", dialog.error.text())
        self.assertEqual((before, ""), (path.read_bytes(), config[PLAN_KEY]))
        dialog.save()
        reloaded = Config("hunt", defaults, folder=folder)
        self.assertEqual(dialog.book, load_book(reloaded))
        self.assertEqual(7, reloaded["其他设置"])
        other = QuickHuntPlanDialog(config)
        self.addCleanup(other.deleteLater)
        dict.__setitem__(config, LEGACY_KEYS[0], "changed")
        other.save()
        self.assertIn("重新打开", other.error.text())

    def test_guide_resources_inventory_days_and_starter_cancel(self):
        guide = GuideDialog(GUIDES["MapTradeTask"])
        self.addCleanup(guide.deleteLater)
        document = guide.findChild(QTextBrowser).document()
        self.assertIn("跑商", document.toPlainText())
        image = document.resource(QTextDocument.ImageResource, QUrl.fromLocalFile(
            str(GUIDE_ROOT.parent / "images/usage/trade-warehouse.png")
        ))
        self.assertFalse(image.isNull())
        data = {"days": ["今日", "前日"], "comparison_day": "前日",
                "items": [{"name": "苹果", "quantity": 5, "quantity_change": 2}]}
        with patch("src.ui.task_dialogs.read_inventory_report", return_value=data) as read:
            dialog = TradeInventoryDialog()
            self.addCleanup(dialog.deleteLater)
            self.assertEqual("+2", dialog.table.item(0, 2).text())
            dialog.days.setCurrentIndex(1)
            read.assert_called_with("前日")
        parent = QWidget()
        self.addCleanup(parent.deleteLater)
        wait = StarterWaitDialog(parent)
        first, second = threading.Event(), threading.Event()
        wait.on_status("正在更新", first)
        wait.on_starting(True)
        self.assertFalse(first.is_set())
        wait.on_status("正在检查", second)
        wait.cancel.click()
        self.assertTrue(second.is_set())
        self.assertFalse(wait.isVisible())


class ReportSessionTest(unittest.TestCase):
    def test_frame_is_opt_in_and_resumption_requires_same_paused_task(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        executor = SimpleNamespace(current_task=None, paused=False, nullable_frame=lambda: frame)
        executor.pause = lambda: setattr(executor, "paused", True)
        executor.start = lambda: setattr(executor, "paused", False)
        manager = DiagnosticsManager(project_root=folder, output_dir=folder, app_version="test")
        session = ReportSession(manager, executor, None, Mock(), lambda: None)
        for include in (False, True):
            snapshot = session.prepare({"run": "failed-run"})
            self.assertTrue(executor.paused)
            self.assertIsNot(snapshot.frame, frame)
            report = session.build("任务未能完成。", include)
            self.assertEqual(report.archive_path.name, f"{report.report_id}.zip")
            with zipfile.ZipFile(report.archive_path) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(include, "screenshots/current.webp" in archive.namelist())
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual("failed-run", manifest["report_context"]["failure_run"])
            executor.current_task = object()
            with self.assertRaisesRegex(ValueError, "运行状态已改变"):
                session.finish(True)
            executor.current_task = None
            with patch.object(session, "legacy_check", return_value="旧版正在运行"):
                with self.assertRaisesRegex(ValueError, "旧版正在运行"):
                    session.finish(True)
            session.finish(True)
            self.assertFalse(executor.paused)
