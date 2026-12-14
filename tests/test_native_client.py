import gc
import json
import os
import tempfile
import threading
import time
import unittest
import zipfile
from collections import ChainMap
from gettext import GNUTranslations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from ok import Config
from PySide6.QtCore import QUrl
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QApplication, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget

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

    def test_report_jobs_and_overlapping_evidence_guards_restore_gc_on_gui_thread(self):
        from src.diagnostics.gc_guard import worker_gc_guard
        from src.diagnostics.runtime import RuntimeEvidence
        from src.ui.report import ReportFlow

        self.assertTrue(gc.isenabled())
        with tempfile.TemporaryDirectory() as folder:
            recorder = RuntimeEvidence(Path(folder))
            try:
                recorder.report_action("opened")
                self.assertEqual(1, len(recorder.snapshot()["events"]))
            finally:
                recorder.stop()
        # Stopping RuntimeEvidence without pumping Qt events must not leave GC disabled.
        self.assertTrue(gc.isenabled())

        for fail in (False, True):
            with self.subTest(fail=fail):
                state = QWidget()
                flow = ReportFlow(state)
                observed, completed, restored, collected = [], [], [], []
                started, finish = threading.Event(), threading.Event()
                self.app.processEvents()
                enabled = gc.isenabled()
                gc.enable()
                original_enable = gc.enable
                original_collect = gc.collect

                def overlap():
                    with worker_gc_guard():
                        started.set()
                        finish.wait(3)

                thread = threading.Thread(target=overlap)
                thread.start()
                self.assertTrue(started.wait(3))

                def work():
                    observed.append((threading.current_thread().name, gc.isenabled()))
                    if fail:
                        raise ValueError("诊断失败")
                    return SimpleNamespace(frame=None, warnings=[])

                flow.completed.connect(lambda *args: completed.append(args))

                def enable():
                    restored.append(threading.get_ident())
                    original_enable()

                def collect(generation):
                    collected.append(threading.get_ident())
                    return original_collect(generation)

                try:
                    with (
                        patch("src.diagnostics.gc_guard.gc.enable", side_effect=enable),
                        patch("src.diagnostics.gc_guard.gc.collect", side_effect=collect),
                    ):
                        flow.run_job("prepare", work)
                        deadline = time.monotonic() + 3
                        while flow.busy and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.002)
                        self.assertFalse(flow.busy)
                        self.assertFalse(gc.isenabled())
                        finish.set()
                        thread.join(3)
                        while not gc.isenabled() and time.monotonic() < deadline:
                            self.app.processEvents()
                            time.sleep(0.002)
                    self.assertEqual([("BD2Report-prepare", False)], observed)
                    self.assertEqual("诊断失败" if fail else "", completed[0][2])
                    self.assertEqual([threading.get_ident()], restored)
                    self.assertEqual([threading.get_ident()], collected)
                    self.assertTrue(gc.isenabled())
                finally:
                    finish.set()
                    thread.join(3)
                    self.app.processEvents()
                    if enabled:
                        gc.enable()
                    else:
                        gc.disable()
                    state.deleteLater()

    def test_voice_patch_dialog_consent_background_cancel_and_executor_lock(self):
        from ok.task.exceptions import ExecutorBusyException
        from PySide6.QtGui import QCloseEvent

        from src.compat.voice_patch import Cancelled, PatchState
        from src.ui.voice_patch_dialog import VoicePatchDialog

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state = PatchState(directory, "未安装", False, "FullOriginal", None, (), False)
        executor = SimpleNamespace(
            paused=True,
            current_task=None,
            current_job=None,
            exclusive_owner=None,
            onetime_tasks=[],
            acquire_exclusive=Mock(return_value=True),
            release_exclusive=Mock(),
        )
        runtime = SimpleNamespace(
            config={"config_folder": str(directory)},
            executor=executor,
            app=SimpleNamespace(start_controller=SimpleNamespace(starting=False)),
        )
        started = threading.Event()

        def install(_root, *, cancel, progress, **kwargs):
            self.assertTrue(kwargs["confirmed"])
            started.set()
            if not cancel.wait(3):
                raise RuntimeError("test cancellation timed out")
            progress("cancelled")
            raise Cancelled("操作已取消")

        with (
            patch("src.ui.voice_patch_dialog.og", runtime),
            patch("src.ui.voice_patch_dialog.inspect_voice_patch", return_value=state),
            patch("src.ui.voice_patch_dialog.install_voice_patch", side_effect=install) as backend,
        ):
            dialog = VoicePatchDialog()
            self.assertFalse(dialog.download.isEnabled())
            self.assertTrue(dialog.uninstall.isHidden())
            # An empty leftover manifest must keep uninstall hidden and disabled.
            import json

            dialog.manifest_path.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "game_dir": str(directory),
                        "files": {},
                        "owns_bepinex": True,
                    }
                ),
                encoding="utf-8",
            )
            dialog.refresh()
            self.assertFalse(dialog.uninstall.isEnabled())
            self.assertTrue(dialog.uninstall.isHidden())
            dialog.mode_group._pick(1)
            self.assertEqual("HybridFallback", dialog._selected_mode)
            self.assertFalse(dialog.restore_va_names.isEnabled())
            dialog.mode_group._pick(0)
            self.assertTrue(dialog.restore_va_names.isEnabled())
            self.assertFalse(dialog.open_log.isEnabled())
            dialog.consent.setChecked(True)
            self.assertTrue(dialog.download.isEnabled())
            with patch("src.ui.voice_patch_dialog.os.startfile", side_effect=OSError("missing")):
                dialog._open_game_folder()
            self.assertIn("无法打开", dialog.status.text())
            with patch(
                "src.ui.voice_patch_dialog.QDesktopServices.openUrl", return_value=True
            ) as open_url:
                dialog.open_repo.click()
            open_url.assert_called_once()
            executor.paused = False
            dialog.download.click()
            backend.assert_not_called()
            executor.paused = True
            executor.acquire_exclusive.side_effect = ExecutorBusyException("another job")
            dialog.start_work(backend)
            self.assertIsNone(dialog.worker)
            backend.assert_not_called()
            executor.release_exclusive.assert_not_called()
            executor.acquire_exclusive.side_effect = None
            dialog.download.click()
            self.assertTrue(started.wait(2))
            self.assertFalse(dialog.download.isEnabled())
            self.assertFalse(dialog.cancel_button.isHidden())
            event = QCloseEvent()
            dialog.closeEvent(event)
            self.assertFalse(event.isAccepted())
            deadline = time.monotonic() + 3
            while dialog.worker is not None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertIsNone(dialog.worker)
            self.assertIn("取消", dialog.status.text())
            executor.release_exclusive.assert_called_once_with(dialog.OWNER)
            self.assertTrue(dialog.download.isEnabled())
            self.assertFalse(dialog.grab().isNull())
            dialog.close()
            dialog.deleteLater()

        installed_state = PatchState(
            directory,
            "BepInEx 5 Mono（Doorstop v4）",
            True,
            "FullOriginal",
            "true",
            (),
            False,
            "",
            restore_va_names=False,
            log_status="上次运行已加载 v1.2.4（10 项补丁生效）",
            log_warning=(
                "上次运行日志检测到补丁接口失配（游戏可能已更新），"
                "无需重装 BepInEx，请等待 BD2VoiceRestore 更新。"
            ),
            has_log=True,
        )
        with (
            patch("src.ui.voice_patch_dialog.og", runtime),
            patch("src.ui.voice_patch_dialog.inspect_voice_patch", return_value=installed_state),
        ):
            installed_dialog = VoicePatchDialog()
            self.assertTrue(installed_dialog.open_log.isEnabled())
            self.assertFalse(installed_dialog.log_row_box.isHidden())
            self.assertIn("10 项补丁生效", installed_dialog.log_value.text())
            self.assertFalse(installed_dialog.alert_banner.isHidden())
            self.assertIn("接口失配", installed_dialog.alert_banner.message.text())
            self.assertFalse(installed_dialog.apply_mode.isEnabled())
            installed_dialog.restore_va_names.setChecked(True)
            self.assertTrue(installed_dialog.apply_mode.isEnabled())
            self.assertFalse(installed_dialog.grab().isNull())
            installed_dialog.close()
            installed_dialog.deleteLater()

    def test_launch_client_controls_sync_with_settings_and_lock_during_start(self):
        from ok.ui.qt.kit import Button
        from ok.ui.qt.kit.options import OptionGroup
        from ok.ui.qt.tasks.config_editors import DropDownEditor, SwitchEditor
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QHBoxLayout

        from src.compat.starter_launch import (
            ATTACH,
            LAUNCH_CLIENT,
            LAUNCH_MODE,
            SHOW_CLIENT_SWITCH,
            STARTER,
        )
        from src.game_path import CLIENT_001, CLIENT_002, CLIENT_GAME_IDS, ClientInstall
        from src.ui.launch_client_switch import install_client_switch

        directory = self.enterContext(tempfile.TemporaryDirectory())
        options = Config(
            "test-client",
            {LAUNCH_CLIENT: CLIENT_002, LAUNCH_MODE: STARTER, SHOW_CLIENT_SWITCH: True},
            folder=directory,
        )
        window, bar, popover = QWidget(), QWidget(), QWidget()
        window.run_bar = bar
        bar.popover = popover
        QVBoxLayout(window).addWidget(bar)
        QHBoxLayout(bar)
        bar.connection_pill = Button("游戏窗口", parent=bar)
        bar.layout().addWidget(bar.connection_pill)
        bar.timer = QTimer(bar)
        popover.setParent(bar)
        popover.reposition = Mock()
        QVBoxLayout(popover)
        popover.interaction_group = OptionGroup(popover)
        popover.layout().addWidget(popover.interaction_group)
        popover.refresh_button = Button(parent=popover)
        editor = DropDownEditor({}, list(CLIENT_GAME_IDS), options, LAUNCH_CLIENT)
        show_editor = SwitchEditor({}, options, SHOW_CLIENT_SWITCH)
        for widget in (editor, show_editor):
            window.layout().addWidget(widget)
        runtime = SimpleNamespace(
            global_config=SimpleNamespace(get_config=lambda _name: options),
            executor=SimpleNamespace(paused=True, exclusive_owner=None),
            app=SimpleNamespace(start_controller=SimpleNamespace(starting=False)),
            device_manager=SimpleNamespace(
                get_preferred_device=lambda: {"connected": True},
                hwnd_window=SimpleNamespace(exists=True, exe_full_path="running"),
            ),
        )
        installs = {
            gid: ClientInstall(gid, f"D:/Games/{gid}", "ready") for gid in CLIENT_GAME_IDS.values()
        }
        with (
            patch("src.ui.launch_client_switch.og", runtime),
            patch("ok.og.global_config", runtime.global_config),
            patch("src.ui.launch_client_switch.discover_client_installs", return_value=installs),
            patch("src.ui.launch_client_switch.game_id_for_exe", return_value="10000001"),
        ):
            install_client_switch(window)
            switch = window.launch_client_switch
            install_client_switch(window)
            self.assertIs(switch, window.launch_client_switch)
            self.assertIn("当前连接 001", switch.notice.text())
            self.assertEqual("运行中", switch.group.cards[1].badge.text())
            self.assertTrue(switch.toggle.isChecked())
            self.assertEqual("warning", switch.toggle.alert_tone)
            self.assertEqual("当前 001", switch.status_pill.text())
            switch.toggle.click()
            self.assertEqual(CLIENT_001, options[LAUNCH_CLIENT])
            self.assertFalse(switch.toggle.isChecked())
            self.assertEqual("", switch.toggle.alert_tone)
            self.assertEqual("运行中 001", switch.status_pill.text())
            self.assertEqual(1, editor.combo_box.currentIndex())
            editor.combo_box.setCurrentIndex(0)
            self.assertEqual(CLIENT_002, options[LAUNCH_CLIENT])
            self.assertTrue(switch.toggle.isChecked())
            self.assertEqual(0, switch.group.current())
            switch.group._pick(1)
            self.assertEqual(CLIENT_001, options[LAUNCH_CLIENT])
            self.assertFalse(switch.toggle.isChecked())
            switch.on_starting(False, None, 30)
            self.assertFalse(editor.isEnabled())
            self.assertFalse(switch.toggle.isEnabled())
            switch.toggle.click()
            self.assertEqual(CLIENT_001, options[LAUNCH_CLIENT])
            switch.select(CLIENT_002)
            self.assertEqual(CLIENT_001, options[LAUNCH_CLIENT])
            switch.group._pick(0)
            self.assertEqual(1, switch.group.current())
            switch.on_starting(True, None, 0)
            runtime.executor.paused = False
            switch.refresh()
            self.assertFalse(switch.group.isEnabled())
            self.assertFalse(switch.toggle.isEnabled())
            runtime.executor.paused = True
            installs["10000001"] = ClientInstall(
                "10000001", "D:/Games/10000001", "unregistered_dir"
            )
            switch.refresh()
            self.assertEqual("danger", switch.toggle.alert_tone)
            self.assertEqual("001 未登记", switch.status_pill.text())
            show_editor.on_toggled(False)
            self.assertTrue(switch.toolbar.isHidden())
            options[SHOW_CLIENT_SWITCH] = True
            options[LAUNCH_MODE] = ATTACH
            switch.refresh()
            self.assertTrue(switch.toolbar.isHidden())
            self.assertFalse(editor.isEnabled())
            self.assertFalse(switch.toggle.grab().isNull())
        window.deleteLater()

    def test_manual_restore_defers_replacing_live_config_until_shutdown(self):
        from ok.ui.qt.kit import Button
        from PySide6.QtWidgets import QDialog

        from src.compat.backups import BackupStore
        from src.compat.startup import _restore_after_shutdown
        from src.ui.backups import manage_backups

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = BackupStore(root)
        store.prepare_startup("2.2.6")
        data = root / "configs/progress.json"
        data.write_text('{"progress": 1}', "utf-8")
        app = SimpleNamespace(start_controller=SimpleNamespace(starting=False))
        executor = SimpleNamespace(paused=True, current_task=None, current_job=None,
                                   exclusive_owner=None, onetime_tasks=[], thread=None,
                                   acquire_exclusive=Mock(return_value=True),
                                   release_exclusive=Mock())
        runtime = SimpleNamespace(app=app, executor=executor, config={"version": "v2.2.6"})

        def exercise(dialog):
            actions = {button.text(): button for button in dialog.findChildren(Button)}
            actions["立即备份"].click()
            self.assertEqual(store.list()[0]["reason"], "manual")
            data.write_text('{"progress": 2}', "utf-8")
            actions["恢复所选备份"].click()
            self.assertEqual(json.loads(data.read_text("utf-8"))["progress"], 2)
            self.assertIsNotNone(app.bd2_config_restore)

        with (patch("src.ui.backups.og", runtime), patch.object(Path, "cwd", return_value=root),
              patch.object(QDialog, "exec", exercise),
              patch("ok.ui.qt.kit.confirm", return_value=True),
              patch("src.ui.backups.communicate.quit.emit") as quit_app):
            manage_backups()
            quit_app.assert_called_once()
            engine = SimpleNamespace(task_executor=executor)
            _restore_after_shutdown(engine, {}, app.bd2_config_restore)
        self.assertEqual(json.loads(data.read_text("utf-8"))["progress"], 1)
        self.assertEqual(store.list()[0]["reason"], "before-restore")

    def test_backup_cleanup_visibility_background_cancel_and_executor_lock(self):
        from PySide6.QtGui import QCloseEvent

        from src.compat.legacy_electron import CleanupResult
        from src.ui.backups import BackupDialog

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        working = root / "data/apps/ok-bd2/working"
        working.mkdir(parents=True)
        executor = SimpleNamespace(paused=True, current_task=None, current_job=None,
                                   exclusive_owner=None, onetime_tasks=[],
                                   acquire_exclusive=Mock(return_value=True),
                                   release_exclusive=Mock())
        runtime = SimpleNamespace(app=SimpleNamespace(start_controller=SimpleNamespace(
            starting=False)), executor=executor, config={"version": "2.3.0"})
        started = threading.Event()

        def cleanup(_working, *, cancel, progress):
            started.set()
            progress("Cleaning")
            if not cancel.wait(3):
                raise RuntimeError("test cancellation timed out")
            return CleanupResult(cancelled=True)

        with (patch("src.ui.backups.og", runtime), patch.object(Path, "cwd", return_value=working),
              patch("src.ui.backups.remove_legacy_electron", side_effect=cleanup) as backend,
              patch("ok.ui.qt.kit.confirm", return_value=False) as confirm):
            dialog = BackupDialog()
            self.assertTrue(dialog.cleanup_card.isHidden())
            shell = working.parent / "shell"
            shell.mkdir()
            (shell / "ok-bd2-desktop.exe").write_bytes(b"legacy")
            dialog.refresh()
            self.assertFalse(dialog.cleanup_card.isHidden())
            self.assertIn("6 B", dialog.space.text())
            self.assertNotIn("0.0 MB", dialog.space.text())
            dialog.cleanup.click()
            self.assertTrue(confirm.call_args.kwargs["danger"])
            backend.assert_not_called()
            executor.paused = False
            dialog.start_cleanup()
            executor.acquire_exclusive.assert_not_called()
            executor.paused = True
            dialog.start_cleanup()
            self.assertTrue(started.wait(2))
            self.assertFalse(dialog.create.isEnabled())
            self.assertFalse(dialog.restore.isEnabled())
            self.assertTrue(runtime.app.diagnostic_pause)
            worker = dialog.worker
            close = QCloseEvent()
            dialog.closeEvent(close)
            self.assertFalse(close.isAccepted())
            self.assertTrue(worker.cancel.is_set())
            self.assertTrue(worker.wait(3000))
            deadline = time.monotonic() + 3
            while dialog.worker is not None and time.monotonic() < deadline:
                self.app.processEvents()
            self.assertIsNone(dialog.worker)
            self.assertFalse(runtime.app.diagnostic_pause)
            executor.release_exclusive.assert_called_once_with(dialog.OWNER)
            self.assertIn("取消", dialog.status.text())
            dialog._set_status("部分占用", "warning", "shell-data/lock")
            self.assertEqual(dialog.status.toolTip(), "shell-data/lock")
            dialog.refresh()
            self.assertEqual(dialog.status.toolTip(), "")
            dialog.deleteLater()
        external = SimpleNamespace(
            app=runtime.app,
            executor=executor,
            config={"version": "2.3.0", "config_folder": str(root / "external")},
        )
        with patch("src.ui.backups.og", external), patch.object(Path, "cwd", return_value=working):
            bad_dialog = BackupDialog()
            self.assertFalse(bad_dialog.create.isEnabled())
            self.assertFalse(bad_dialog.restore.isEnabled())
            self.assertIn("配置文件夹", bad_dialog.status.text())
            bad_dialog.deleteLater()
        with (patch("src.ui.backups.og", runtime), patch.object(Path, "cwd", return_value=working),
              patch("src.ui.backups.inspect_legacy_electron", side_effect=ValueError("link"))):
            link_dialog = BackupDialog()
            self.assertTrue(link_dialog.cleanup_card.isHidden())
            self.assertTrue(link_dialog.create.isEnabled())
            self.assertIn("link", link_dialog.status.text())
            link_dialog.deleteLater()

    def test_running_child_shows_status_before_rebinding_persistent_config(self):
        from ok.ui.qt.tasks.config_form import ConfigForm

        from src.ui.daily import DailyTab
        from tests.test_today import _batch_executor

        directory = self.enterContext(tempfile.TemporaryDirectory())
        executor, _ = _batch_executor()
        for task in executor.onetime_tasks:
            task.enabled = False
        batch, child = executor.onetime_tasks[:2]
        persisted = Config("child", {"启用": False, "示例": False}, folder=directory)
        child.default_config = persisted.default
        child.config_type = {}
        child.config_description = {}
        child.config = ChainMap({"启用": True}, persisted)
        executor.current_task = batch
        with (patch("src.ui.daily.og", SimpleNamespace(executor=executor)),
              patch("src.ui.daily.apply_task_icons"), patch("src.ui.daily.install_task_actions")):
            tab = DailyTab()
            tab.executor = executor
            tab.refresh()
            tab.select("日常")
            self.assertNotIsInstance(tab.form, ConfigForm)
            tab.select("狩猎")
            tab.select("日常")
            self.assertFalse(persisted["启用"])
            executor.current_task = None
            child.config = persisted
            tab.refresh()
            self.assertIsInstance(tab.form, ConfigForm)
            self.assertIs(tab.form.config, persisted)
            tab.form.config_widgets[0].update_config(True)
            saved = json.loads(Path(persisted.config_file).read_text("utf-8"))
            self.assertEqual(saved, {"启用": False, "示例": True})
            tab.deleteLater()

    def test_english_report_displays_valid_scheduled_failures_in_time_order(self):
        from src.compat import startup
        from src.ui.report import ReportTab

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rows = (
            {"finished": 100, "task": "Older", "ok": False, "status": "old failure"},
            {"finished": 200, "task": "Newer", "ok": False, "status": "new failure",
             "details": {"退出码": "12"}},
            {"finished": "invalid", "task": "Ignored", "ok": False},
        )
        catalog_file = Path.cwd() / "i18n/en_US/LC_MESSAGES/ok.mo"
        with catalog_file.open("rb") as stream:
            translate = GNUTranslations(stream).gettext
        with (patch.object(startup, "SCHEDULED_FAILURE_DIR", directory),
              patch("src.ui.text.og", SimpleNamespace(app=SimpleNamespace(tr=translate)))):
            tab = ReportTab()
            self.assertTrue(tab.schedule_heading.isHidden())
            for index, row in enumerate(reversed(rows)):
                (directory / f"{index}.json").write_text(json.dumps(row), "utf-8")
            tab.refresh_schedule_failures()
            self.assertEqual(tab.schedule_failures.count(), 2)
            self.assertIn("Newer · Exit code 12\nnew failure",
                          tab.schedule_failures.itemAt(0).widget().text())
            self.assertIn("Older", tab.schedule_failures.itemAt(1).widget().text())
            self.assertNotEqual(tab.capture.text(), "记录现场")
            tab.deleteLater()

    def test_update_handoff_uses_windows_temp_and_requires_helper_acknowledgement(self):
        from win32api import GetTempPath

        from src.compat.update_card_ui import launch_update

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        working = root / "data/apps/ok-bd2/working"
        working.mkdir(parents=True)
        launcher = root / "ok-bd2.exe"
        launcher.touch()
        process = Mock(returncode=1)
        process.poll.return_value = 1
        jobs = []

        def start_helper(args, **kwargs):
            job = Path(args[args.index("-File") + 1]).parent
            jobs.append(job)
            self.assertEqual(Path(GetTempPath()), job.parent)
            return process

        with patch("tempfile.tempdir", str(root)), patch("subprocess.Popen", start_helper):
            with self.assertRaisesRegex(OSError, "更新助手启动失败"):
                launch_update(working, launcher, "v2.2.8", "v2.2.7")
            self.assertFalse(jobs[-1].exists())

    def test_startup_update_check_respects_saved_option_during_game_start(self):
        from ok.ui.qt.MainWindow import MainWindow

        from src.compat.update_card_ui import STARTUP_UPDATE_CHECK, bind_updater
        from src.config import basic_options

        folder = self.enterContext(tempfile.TemporaryDirectory())
        options = Config("Basic Options", basic_options.default_config, folder=folder)
        self.assertIs(options[STARTUP_UPDATE_CHECK], True)
        about = Mock()
        window = SimpleNamespace(basic_global_config=options, about_tab=about,
                                 _game_starting_or_started=lambda: True)
        bind_updater(window)
        with patch("ok.ui.qt.MainWindow.create_app_shortcut"):
            MainWindow._start_background_checks(window)
            about.check_for_updates.assert_called_once_with(automatic=True)
            options[STARTUP_UPDATE_CHECK] = False
            window.basic_global_config = Config("Basic Options", basic_options.default_config,
                                               folder=folder)
            bind_updater(window)
            MainWindow._start_background_checks(window)
            about.check_for_updates.assert_called_once_with(automatic=True)

    def test_daily_board_controls_persist_and_dispatch_the_selected_mode(self):
        from src.ui.daily import DailyTab
        from src.ui.failure_alert import FailureState
        from tests.test_today import _batch_executor

        folder = self.enterContext(tempfile.TemporaryDirectory())
        executor, _ = _batch_executor()
        batch = executor.onetime_tasks[0]
        batch.config = Config("batch", {**batch.config, "完成日常后自动关机": False}, folder=folder)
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
                             [call.kwargs["run_mode"] for call in controller.start.call_args_list])
            controller.start.assert_called_with(batch, run_mode="incomplete")
            tab.rows["狩猎"].click()
            self.assertEqual("狩猎", tab.selected)
            self.assertTrue(batch.config["狩猎"])
            tab.rows["狩猎"].check.click()
            self.assertEqual("狩猎", tab.selected)
            tab.routine_row.click()
            tab.batch_options["完成日常后自动关机"].click()
            saved = json.loads(Path(batch.config.config_file).read_text("utf-8"))
            self.assertFalse(saved["狩猎"])
            self.assertTrue(saved["完成日常后自动关机"])
            controller.starting = True
            tab.refresh()
            self.assertFalse(tab.all.isEnabled())
            self.assertFalse(tab.batch_options["完成日常后自动关机"].isEnabled())
            from src.tasks.run_history import RunHistoryStore
            from src.tasks.today import today_summary

            # An empty history, so only the failure set below shows on the board.
            summary = today_summary(executor, RunHistoryStore(f"{folder}/history.json"))
            summary["items"][0].update(last={"finished": time.time(), "ok": False,
                                             "status": "未找到按钮"})
            state = FailureState(Mock(), {"records": []})
            self.addCleanup(state.deleteLater)
            report = Mock()
            tab.bind_failures(state, report)
            state.record({"run": "daily", "task": "DailyBatchTask", "task_name": "一键完成日常",
                          "time": time.time()})
            with patch("src.ui.daily.today_summary", return_value=summary):
                tab.refresh()
                # The routine's detail lists today's failures with the report beside them.
                pill = tab.rows["日常"].pill
                self.assertEqual(("失败", "danger"), (pill.text(), pill.property("tone")))
                self.assertEqual(["公会、小屋、酒馆", "未找到按钮"], tab.notice.texts())
                self.assertFalse(tab.notice.isHidden())
                tab.notice.report.click()
                self.assertEqual("daily", report.call_args.kwargs["record"]["run"])
                tab.rows["日常"].click()
                self.assertEqual(("公会、小屋、酒馆", ["未找到按钮"]),
                                 (tab.title.text(), tab.notice.texts()))
                self.assertIs(tab.task_page, tab.pages.currentWidget())
                self.assertTrue(tab.notice.ignore.isHidden())
                self.assertTrue(tab.notice.report.isHidden())
                tab.routine_row.click()
                tab.notice.ignore.click()
            self.assertFalse(state.unresolved())
            self.assertTrue(tab.notice.report.isHidden())
            # Locked while starting, but the child still reads as included.
            self.assertTrue(tab.rows["日常"].check.isChecked())
            self.assertFalse(tab.rows["日常"].check.isEnabled())

    def test_daily_board_shows_substeps_partial_progress_and_single_step_rerun(self):
        from ok.ui.qt.kit import Button

        from src.tasks.DailyBatchTask import DailyBatchChild
        from src.tasks.run_history import RunHistoryStore
        from src.tasks.today import today_summary
        from src.ui.daily import DailyTab
        from tests.test_today import _child, _record

        class DailySettlementTask:
            pass

        class PVPTask:
            pass

        folder = self.enterContext(tempfile.TemporaryDirectory())
        now = time.time()
        store = RunHistoryStore(f"{folder}/history.json")
        settle = _child("每日结算")
        settle.enabled = False
        settle.config = {
            "启用": True,
            "每日结算米饭策略": "双倍图优先",
            "每日结算圣石目标": "数量最少的属性",
        }
        pvp = _child("镜中之战")
        pvp.enabled = False
        _record(store, settle, now - 120, status="每日结算完成。")
        _record(store, pvp, now - 60, status="镜中之战失败。")

        batch = SimpleNamespace(
            name="一键完成日常",
            enabled=False,
            config=Config("batch", {"启用": True, "每日结算": True}, folder=folder),
            child_tasks=(
                DailyBatchChild(
                    "每日结算",
                    DailySettlementTask,
                    follow_up=DailyBatchChild("镜中之战", PVPTask),
                ),
            ),
            skip_reasons=lambda: {},
        )
        mapping = {DailySettlementTask: settle, PVPTask: pvp}
        executor = SimpleNamespace(
            onetime_tasks=[batch, settle, pvp],
            current_task=None,
            get_task_by_class=mapping.get,
        )
        controller = Mock(starting=False)
        app = SimpleNamespace(start_controller=controller)
        summary = today_summary(executor, store, now)
        with (
            patch("src.ui.daily.og", SimpleNamespace(app=app, executor=executor)),
            patch("src.ui.daily.today_summary", return_value=summary),
            patch("src.ui.daily.install_task_actions"),
        ):
            tab = DailyTab()
            self.addCleanup(tab.deleteLater)
            tab.executor = executor
            tab.refresh()
            row = tab.rows["每日结算"]
            self.assertEqual("3/4 失败", row.pill.text())
            self.assertEqual("danger", row.pill.property("tone"))
            self.assertFalse(row.dots.isHidden())
            self.assertIn("镜中之战", tab.run_state.text())
            row.click()
            self.assertFalse(tab.substeps.isHidden())
            self.assertIn("跳过已完成步骤", tab.substeps.preview.text())
            self.assertIn("镜中之战", tab.substeps.preview.text())
            retry_buttons = [
                btn for btn in tab.substeps.findChildren(Button) if btn.text() == "单独重试"
            ]
            self.assertEqual(1, len(retry_buttons))
            retry_buttons[0].click()
            controller.start.assert_called_once_with(pvp)

            _record(store, pvp, now, status="后台战斗进行中")
            store.save_stage("PVPTask", "后台自动战斗", "pending", "today", {
                "phase": "running", "multiplier": 1, "count": 40,
                "done_count": 30, "observed_total": 40,
            })
            observed = store.stage("PVPTask", "后台自动战斗")["time"]
            summary.update(today_summary(executor, store, observed))
            batch.info = {"当前子任务": "-", "后台等待": "等待后台 PVP · 30/40"}
            executor.current_task = batch
            tab.refresh()
            self.assertIn("等待后台 PVP", tab.run_state.text())
            self.assertEqual("待核验", row.pill.text())
            self.assertIn("3:25", tab.status.text())
            self.assertIn("复查战报", tab.substeps.preview.text())
            self.assertIn("复查后台战报", tab.remaining.toolTip())
            self.assertIn("30/40", tab.substeps._background_row.description_label.text())
            self.assertFalse(summary["items"][0]["done"])
            batch.info = {"当前子任务": "每日结算"}
            tab.refresh()
            self.assertIn("后台 PVP · 上次 30/40", tab.run_state.text())
            executor.current_task = None
            self.enterContext(patch.object(tab, "isVisible", return_value=True))
            with (Path.cwd() / "i18n/en_US/LC_MESSAGES/ok.mo").open("rb") as stream:
                translate = GNUTranslations(stream).gettext
            with patch("src.ui.text.og", SimpleNamespace(app=SimpleNamespace(tr=translate))):
                summary.update(today_summary(executor, store, observed + 2))
                tab.refresh()
                self.assertIn("Last 30/40 · ~3:23", row.subtitle_label.text())
                self.assertIn("Background PvP", tab.run_state.text())
                self.assertLessEqual(tab.timer.interval(), 2250)
            summary.update(today_summary(executor, store, observed + 210))
            summary["refresh"] = {"daily": time.time() + 600}
            tab.refresh()
            self.assertGreater(tab.timer.interval(), 590000)
            self.assertIn("待核验", tab.run_state.text())
            self.assertNotIn("已全部完成", tab.run_state.text())

    def test_daily_settlement_panel_exposes_follow_up_pvp_multiplier_and_persists(self):
        from ok.ui.qt.tasks.config_form import ConfigForm

        from src.tasks.DailyBatchTask import DailyBatchChild
        from src.tasks.DailySettlementTask import DailySettlementTask
        from src.tasks.PVPTask import PVPTask
        from src.tasks.run_history import RunHistoryStore
        from src.tasks.today import today_summary
        from src.ui.daily import DailyTab
        from tests.test_today import _child

        folder = self.enterContext(tempfile.TemporaryDirectory())
        now = time.time()
        store = RunHistoryStore(f"{folder}/history.json")
        settle = _child("每日结算")
        settle.enabled = False
        settle_cfg = Config(
            "settle",
            {"启用": True, "每日结算米饭策略": "双倍图优先"},
            folder=folder,
        )
        settle.config = settle_cfg
        settle.default_config = settle_cfg.default
        settle.config_type = {}
        settle.config_description = {}

        pvp = _child("镜中之战")
        pvp.enabled = False
        pvp_defaults = {
            "识别成功后等待秒数": 1.0,
            "启用": True,
            "竞技场战斗倍数": 1,
            "加载页面阈值": 0.72,
            "PVP OCR 阈值": 0.2,
            "PVP 箱庭阈值": 0.78,
            "PVP 后台模式": True,
            "后台 PVP 最长等待分钟": 30,
            "PVP 入口": "挑战玩法直达",
            "允许使用非免费鸡尾酒": False,
            "等待后台完成再结束": True,
            "挑战玩法余量预检": True,
        }
        pvp_cfg = Config("pvp", pvp_defaults, folder=folder)
        pvp.config = pvp_cfg
        pvp.default_config = pvp_cfg.default
        pvp.config_type = {
            "竞技场战斗倍数": {"min": 1, "max": 40, "step": 1},
            "PVP 后台模式": {"sub_configs": {True: ["后台 PVP 最长等待分钟"]}},
            "后台 PVP 最长等待分钟": {"min": 1, "max": 120, "step": 1},
        }
        pvp.config_description = {"竞技场战斗倍数": "目标鸡尾酒消耗倍率"}

        batch = SimpleNamespace(
            name="一键完成日常",
            enabled=False,
            config=Config("batch", {"启用": True, "每日结算": True}, folder=folder),
            child_tasks=(
                DailyBatchChild(
                    "每日结算",
                    DailySettlementTask,
                    follow_up=DailyBatchChild("镜中之战", PVPTask),
                ),
            ),
            skip_reasons=lambda: {},
        )
        mapping = {DailySettlementTask: settle, PVPTask: pvp}
        executor = SimpleNamespace(
            onetime_tasks=[batch, settle, pvp],
            current_task=None,
            get_task_by_class=mapping.get,
        )
        summary = today_summary(executor, store, now)
        with (
            patch("src.ui.daily.og", SimpleNamespace(executor=executor)),
            patch("src.ui.daily.today_summary", return_value=summary),
            patch("src.ui.daily.install_task_actions"),
        ):
            tab = DailyTab()
            self.addCleanup(tab.deleteLater)
            tab.executor = executor
            tab.refresh()
            tab.rows["每日结算"].click()
            self.assertIsInstance(tab.form, ConfigForm)
            self.assertIsInstance(tab.follow_up_form, ConfigForm)
            self.assertIs(tab.follow_up_section, tab.task_layout.itemAt(0).widget())
            self.assertIs(tab.form_section, tab.task_layout.itemAt(1).widget())
            self.assertIs(tab.form_section, tab.form.parentWidget())
            self.assertEqual(
                ["竞技场战斗倍数", "PVP 后台模式", "后台 PVP 最长等待分钟"],
                tab.follow_up_form.config_keys,
            )
            bg_editor = tab.follow_up_form.config_widget_by_key["PVP 后台模式"]
            wait_editor = tab.follow_up_form.config_widget_by_key["后台 PVP 最长等待分钟"]
            self.assertFalse(wait_editor.isHidden())
            bg_editor.update_config(False)
            self.assertTrue(wait_editor.isHidden())
            editor = tab.follow_up_form.config_widget_by_key["竞技场战斗倍数"]
            self.assertEqual(1, editor.spin_box.spin_box.minimum())
            self.assertEqual(40, editor.spin_box.spin_box.maximum())
            editor.update_config(10)
            saved = json.loads(Path(pvp_cfg.config_file).read_text("utf-8"))
            self.assertEqual(10, saved["竞技场战斗倍数"])
            # Resetting 每日结算 restores visible daily keys while preserving standalone PVP keys.
            pvp_cfg["允许使用非免费鸡尾酒"] = True
            settle_cfg["每日结算米饭策略"] = "狩猎场 MAX"
            tab.reset_button.click()
            self.assertEqual("双倍图优先", settle_cfg["每日结算米饭策略"])
            self.assertEqual(1, pvp_cfg["竞技场战斗倍数"])
            self.assertTrue(pvp_cfg["PVP 后台模式"])
            self.assertFalse(wait_editor.isHidden())
            self.assertTrue(pvp_cfg["允许使用非免费鸡尾酒"])
            # Switching to 今日进度 tab swaps the detail page and hides reset.
            tab.tabs.set_current("progress")
            self.assertIs(tab.progress_scroll, tab.pages.currentWidget())
            self.assertTrue(tab.reset_button.isHidden())
            tab.tabs.set_current("settings")
            self.assertIs(tab.task_page, tab.pages.currentWidget())
            self.assertFalse(tab.reset_button.isHidden())
            # Inline row play button and detail header Run button both launch the child task.
            controller = Mock(starting=False)
            app = SimpleNamespace(start_controller=controller)
            with patch("src.ui.daily.og", SimpleNamespace(app=app, executor=executor)):
                tab.rows["每日结算"].run_button.click()
                tab.run_task_button.click()
            self.assertEqual([settle, settle], [c.args[0] for c in controller.start.call_args_list])
            tab.routine_row.click()
            self.assertIsNone(tab.form_section)
            self.assertIsNone(tab.follow_up_form)
            self.assertIsNone(tab.follow_up_section)

    def test_daily_settlement_running_follow_up_highlights_pvp_substep_and_subtitle(self):
        from ok.ui.qt.kit import Pill

        from src.tasks.DailyBatchTask import DailyBatchChild
        from src.tasks.run_history import RunHistoryStore
        from src.tasks.today import today_summary
        from src.ui.daily import DailyTab
        from src.ui.failure_alert import FailureBanner
        from tests.test_today import _child, _record

        class DailySettlementTask:
            pass

        class PVPTask:
            pass

        folder = self.enterContext(tempfile.TemporaryDirectory())
        now = time.time()
        store = RunHistoryStore(f"{folder}/history.json")
        settle = _child("每日结算")
        settle.enabled = False
        settle.info = {"状态": "每日结算完成。"}
        settle.config = {
            "启用": True,
            "每日结算米饭策略": "双倍图优先",
            "每日结算圣石目标": "数量最少的属性",
        }
        pvp = _child("镜中之战")
        pvp.enabled = False
        pvp.info = {"当前阶段": "寻找 PVP 舞台"}
        _record(store, settle, now - 60, status="每日结算完成。")

        batch = SimpleNamespace(
            name="一键完成日常",
            enabled=False,
            info={"当前子任务": "镜中之战"},
            config=Config("batch", {"启用": True, "每日结算": True}, folder=folder),
            child_tasks=(
                DailyBatchChild(
                    "每日结算",
                    DailySettlementTask,
                    follow_up=DailyBatchChild("镜中之战", PVPTask),
                ),
            ),
            skip_reasons=lambda: {},
        )
        mapping = {DailySettlementTask: settle, PVPTask: pvp}
        for current_task in (batch, pvp):
            with self.subTest(current=current_task.name):
                executor = SimpleNamespace(
                    onetime_tasks=[batch, settle, pvp],
                    current_task=current_task,
                    get_task_by_class=mapping.get,
                )
                summary = today_summary(executor, store, now)
                with (
                    patch("src.ui.daily.og", SimpleNamespace(executor=executor)),
                    patch("src.ui.daily.today_summary", return_value=summary),
                    patch("src.ui.daily.install_task_actions"),
                ):
                    tab = DailyTab()
                    self.addCleanup(tab.deleteLater)
                    tab.executor = executor
                    tab.refresh()
                    row = tab.rows["每日结算"]
                    self.assertEqual("执行中", row.pill.text())
                    self.assertIn("镜中之战", tab.run_state.text())
                    if current_task is batch:
                        with (
                            patch("src.ui.failure_alert.og", SimpleNamespace(executor=executor)),
                            patch("src.ui.failure_alert.today_summary", return_value=summary),
                        ):
                            banner = Mock()
                            title = FailureBanner.progress_title(banner, batch, batch)
                            self.assertEqual("镜中之战", title)
                            banner.step.setText.assert_called_once_with("1/1")
                    self.assertEqual(("done", "done", "done", "running"), row.dots._states)
                    self.assertEqual("寻找 PVP 舞台", row.subtitle_label.text())
                    row.click()
                    self.assertEqual("progress", tab.tabs.current_key())
                    self.assertEqual("寻找 PVP 舞台", tab.status.text())
                    pills = [p.text() for p in tab.substeps.findChildren(Pill)]
                    self.assertEqual(
                        ["已完成 · 将跳过", "已完成 · 将跳过", "已完成 · 将跳过", "执行中"],
                        pills,
                    )

    def test_failure_ledger_and_badges_follow_each_run(self):
        from src.ui.daily import DailyTab
        from src.ui.failure_alert import FailureBanner, FailureState
        from src.ui.report import ReportTab
        from tests.test_today import _batch_executor

        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("src.ui.report.REPORTS", Path(folder)))
        evidence = Mock()
        ledger = Config("ledger", {"records": []}, folder=folder)
        state = FailureState(evidence, ledger)
        self.addCleanup(state.deleteLater)
        executor = SimpleNamespace(onetime_tasks=[], trigger_tasks=[], current_task=None)
        runtime = SimpleNamespace(executor=executor)
        self.enterContext(patch("src.ui.failure_alert.og", runtime))
        self.enterContext(patch("src.ui.daily.og", runtime))
        self.enterContext(patch("src.ui.daily.install_task_actions"))
        win = QWidget()
        self.addCleanup(win.deleteLater)
        win.content_layer = win
        win.basic_global_config = {}
        layout = QVBoxLayout(win)
        daily, report = DailyTab(), ReportTab()
        win.stack = QStackedWidget()
        layout.addWidget(win.stack)
        win.stack.addWidget(daily)
        win.stack.addWidget(report)
        win.navigation = Mock()
        banner = FailureBanner(win, state)
        now = time.time()
        rec = {"run": "one", "task": "DailyBatchTask", "task_name": "一键日常",
               "time": now, "screenshots": 1, "has_incidents_log": True}
        for _ in range(2):
            evidence.failure_notifier(rec)
        self.assertEqual(1, len(state.unresolved()))
        # The daily page lists its own failures, so the strip stays off that page.
        self.assertTrue(banner.isHidden())
        self.assertEqual(["one"], [r["run"] for r in daily.daily_records()])
        win.navigation.set_badge.assert_any_call(daily.objectName(), True)
        win.navigation.set_badge.assert_any_call(report.objectName(), True)
        other = {**rec, "run": "mail", "task": "MailRewardTask", "task_name": "领取邮件"}
        evidence.failure_notifier(other)
        self.assertFalse(banner.isHidden())
        self.assertFalse(banner.has_progress)
        self.assertEqual("领取邮件失败 · 任务执行失败", banner.summary.text())
        banner.dismiss.click()
        self.assertEqual(["one"], [r["run"] for r in state.unresolved()])
        win.stack.setCurrentWidget(report)
        banner.refresh()
        self.assertFalse(banner.isHidden())
        banner.dismiss.click()
        self.assertTrue(banner.isHidden())
        evidence.failure_notifier({**rec, "run": "two"})
        evidence.success_notifier("DailyBatchTask", now + 1)
        self.assertFalse(state.unresolved())
        evidence.failure_notifier({**rec, "run": "three"})
        with patch("src.ui.failure_alert.day_start_ts", return_value=now + 86400):
            state.archive()
        saved = Config("ledger", {"records": []}, folder=folder)["records"]
        self.assertEqual(["acknowledged", "acknowledged", "superseded", "archived"],
                         [r["status"] for r in saved])

        executor, _ = _batch_executor({"日常": False})
        runtime.executor = executor
        batch = executor.onetime_tasks[0]
        batch.info = {"当前子任务": "每周跑图"}
        executor.current_task, executor.paused = batch, False
        win.stack.setCurrentWidget(daily)
        banner.refresh()
        self.assertTrue(banner.isHidden())
        win.stack.setCurrentWidget(report)
        banner.refresh()
        self.assertEqual(("2/2", "每周跑图"), (banner.step.text(), banner.summary.text()))
        self.assertFalse(banner.isHidden())
        batch.info["后台等待"] = "等待后台 PVP · 30/40"
        banner.refresh()
        self.assertEqual("", banner.step.text())
        self.assertEqual(batch.info["后台等待"], banner.summary.text())
        del batch.info["后台等待"]
        executor.paused = True
        evidence.failure_notifier({**rec, "run": "four", "time": time.time()})
        self.assertEqual("已暂停 · 每周跑图", banner.summary.text())
        self.assertEqual("1 个问题", banner.issue.text())
        banner.dismiss.click()
        self.assertFalse(banner.isHidden())
        self.assertTrue(banner.issue.isHidden())

    def test_failure_prompt_persists_once_across_restarts(self):
        from src.ui.daily import DailyTab
        from src.ui.failure_alert import FailureBanner, FailureState
        from src.ui.report import ReportTab

        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch("src.ui.report.REPORTS", Path(folder)))
        evidence = Mock()
        ledger = Config("ledger", {"records": []}, folder=folder)
        state = FailureState(evidence, ledger)
        self.addCleanup(state.deleteLater)
        executor = SimpleNamespace(onetime_tasks=[], trigger_tasks=[], current_task=None)
        app = SimpleNamespace(start_controller=SimpleNamespace(starting=False))
        runtime = SimpleNamespace(executor=executor, app=app)
        self.enterContext(patch("src.ui.failure_alert.og", runtime))
        self.enterContext(patch("src.ui.daily.og", runtime))
        self.enterContext(patch("src.ui.daily.install_task_actions"))

        def make_banner(cur_state):
            win = QWidget()
            self.addCleanup(win.deleteLater)
            win.content_layer = win
            win.basic_global_config = {}
            layout = QVBoxLayout(win)
            daily, report = DailyTab(), ReportTab()
            win.stack = QStackedWidget()
            layout.addWidget(win.stack)
            win.stack.addWidget(daily)
            win.stack.addWidget(report)
            win.navigation = Mock()
            win.show()
            banner = FailureBanner(win, cur_state)
            self.addCleanup(banner.timer.stop)
            self.addCleanup(banner.prompt.stop)
            return win, banner

        from ok.ui.qt.kit import Dialog

        win1, banner1 = make_banner(state)
        rec = {"run": "once-only", "task": "GlutalkTask", "task_name": "格鲁TALK",
               "time": time.time(), "screenshots": 1, "has_incidents_log": False}
        evidence.failure_notifier(rec)
        with patch.object(Dialog, "open") as dialog_open:
            banner1.offer_report()
            dialog_open.assert_called_once()

        # Simulate reopening ok-bd2 with a fresh FailureState and FailureBanner.
        reloaded = Config("ledger", {"records": []}, folder=folder)
        state2 = FailureState(Mock(), reloaded)
        self.addCleanup(state2.deleteLater)
        self.assertTrue(state2.unresolved()[0].get("prompted"))
        _, banner2 = make_banner(state2)
        self.assertFalse(banner2.prompt.isActive())
        with patch.object(Dialog, "open") as dialog_open2:
            banner2.offer_report()
            dialog_open2.assert_not_called()

    def test_report_tab_builds_from_a_frozen_session_and_keeps_missing_evidence_open(self):
        from src.ui.failure_alert import FailureState
        from src.ui.report import ReportTab

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        state = FailureState(Mock(), {"records": []})
        self.addCleanup(state.deleteLater)
        tab = ReportTab()
        self.addCleanup(tab.deleteLater)
        tab.bind_state(state)
        executor = SimpleNamespace(current_task=None, paused=True, nullable_frame=lambda: None)
        app = SimpleNamespace(start_controller=SimpleNamespace(starting=False))
        runtime = SimpleNamespace(app=app, config={"version": "test"}, device_manager=None)
        self.enterContext(patch("src.ui.report.og", runtime))
        self.enterContext(patch("src.ui.report.REPORTS", folder))
        manager = DiagnosticsManager(project_root=folder, output_dir=folder, app_version="test")
        self.enterContext(patch("src.ui.report.DiagnosticsManager", return_value=manager))
        clipboard = self.enterContext(patch("src.ui.report.QApplication.clipboard"))
        reveal = self.enterContext(patch("src.ui.report.reveal_in_explorer", return_value=True))
        tab.executor = executor
        rec = {"run": "first", "task": "DailyTask", "task_name": "日常", "time": time.time()}
        state.record(rec)
        tab.capture.click()

        def wait_for_worker():
            deadline = time.monotonic() + 10
            while tab.flow.busy and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.01)
            self.assertFalse(tab.flow.busy)

        wait_for_worker()
        self.assertFalse(tab.form.isHidden())
        self.assertTrue(tab.live.isHidden())
        self.assertFalse(tab.save.isEnabled())
        state.record({**rec, "run": "second"})
        tab.description.setPlainText("快速狩猎未能完成")
        tab.save.click()
        wait_for_worker()
        result = tab.flow.result
        self.assertTrue(result.archive_path.is_file())
        clipboard.return_value.setText.assert_called_once_with(result.group_message)
        reveal.assert_called_once_with(result.archive_path.resolve())
        self.assertFalse(result.manifest["report_context"]["failure_evidence_available"])
        self.assertEqual(["first", "second"], [r["run"] for r in state.unresolved()])
        self.assertFalse(tab.result_card.isHidden())
        tab.keep.click()
        self.assertFalse(app.diagnostic_pause)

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
