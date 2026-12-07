import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.compat.backups import BackupStore
from src.compat.legacy_electron import (
    inspect_legacy_electron,
    is_legacy_shell_running,
    remove_legacy_electron,
)


class ConfigurationBackupTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.working = Path(self.temporary.name) / "data/apps/ok-bd2/working"
        self.working.mkdir(parents=True)
        self.store = BackupStore(self.working)
        self.store.configs.mkdir()
        self.data = self.store.configs / "task_run_history.json"
        self.data.write_text('{"version":1,"progress":"before"}', "utf-8")

    def test_first_upgrade_captures_unknown_data_before_marker_and_retains_five(self):
        with patch("src.compat.backups.shutil.copyfile", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.store.prepare_startup("1.4.12")
        self.assertFalse((self.store.configs / ".core_version").exists())
        self.assertEqual(self.store.list(), [])
        first = self.store.prepare_startup("v1.4.12")
        self.assertEqual(first["version"], "unknown")
        self.assertNotIn(".core_version", self.store.read(first["id"])["files"])
        self.assertIsNone(self.store.prepare_startup("1.4.12"))
        manual = self.store.create("1.4.12", "manual")
        for patch_version in range(13, 19):
            self.store.prepare_startup(f"1.4.{patch_version}")
        self.assertEqual(len(self.store.list()), 6)
        self.assertIn(manual["id"], {item["id"] for item in self.store.list()})
        self.assertEqual(self.store.list()[0]["version"], "1.4.17")
        self.assertFalse(self.store.root.is_relative_to(self.working))

    def test_downgrade_refuses_to_load_newer_configs_until_a_matching_restore(self):
        self.store.prepare_startup("1.4.12")
        snapshot = self.store.create("1.4.12", "manual")
        self.store.prepare_startup("1.4.13")
        self.data.write_text("newer data", "utf-8")
        from src.compat.backups import ConfigVersionError

        with self.assertRaisesRegex(ConfigVersionError, "较新版本") as raised:
            self.store.prepare_startup("1.4.12")
        self.assertIn(snapshot["id"], [item["id"] for item in raised.exception.backups])
        self.assertEqual(self.data.read_text("utf-8"), "newer data")
        for backup_id in ("../working", "C:/configs"):
            with self.subTest(backup_id=backup_id), self.assertRaises(ValueError):
                self.store.restore(backup_id, "1.4.12")
            self.assertEqual("newer data", self.data.read_text("utf-8"))
        safety = self.store.restore(snapshot["id"], "1.4.12")
        self.assertEqual(safety["version"], "1.4.13")
        self.assertIsNone(self.store.prepare_startup("1.4.12"))
        self.assertIn("before", self.data.read_text("utf-8"))

        (self.store.root / snapshot["id"] / "configs/task_run_history.json").write_text(
            "tampered", "utf-8"
        )
        with self.assertRaises(ValueError):
            self.store.restore(snapshot["id"], "1.4.12")
        self.assertIn("before", self.data.read_text("utf-8"))
        self.assertTrue(next(b for b in self.store.list() if b["id"] == snapshot["id"])["invalid"])

    def test_interrupted_directory_swap_recovers_original_before_loading_configs(self):
        self.store._root()
        previous = self.store.configs.with_name("configs.before-restore-" + "a" * 32)
        self.store.configs.rename(previous)
        (self.store.root / "restore.json").write_text(
            json.dumps({"previous": previous.name}), "utf-8"
        )
        self.store.prepare_startup("1.4.12")
        self.assertIn("before", self.data.read_text("utf-8"))
        self.assertFalse(previous.exists())

    def test_migration_baseline_survives_updates_and_restores_with_v1_format(self):
        (self.working.parent / "shell").mkdir()
        self.store.prepare_startup("2.2.6")
        snapshot = self.store.prepare_startup("2.3.0")
        self.assertEqual(snapshot["reason"], "pre-qt-migration")
        self.assertEqual(self.store.read(snapshot["id"])["format"], 1)
        self.data.write_text("new configuration", "utf-8")
        for number in range(1, 9):
            self.store.prepare_startup(f"2.3.{number}")
        self.assertEqual(len(self.store.list()), 6)
        self.assertIn(snapshot["id"], [item["id"] for item in self.store.list()])
        self.store.restore(snapshot["id"], "2.2.6")
        self.assertIn("before", self.data.read_text("utf-8"))
        self.store.prepare_startup("2.3.9")
        self.assertEqual([item["id"] for item in self.store.list()
                          if item["reason"] == "pre-qt-migration"], [snapshot["id"]])

    def test_prerelease_qt_upgrade_keeps_migration_baseline_and_blocks_downgrade(self):
        from src.compat.backups import ConfigVersionError

        (self.working.parent / "shell").mkdir()
        self.store.prepare_startup("2.2.6")
        snapshot = self.store.prepare_startup("2.3.0-rc.1")
        self.assertEqual(snapshot["reason"], "pre-qt-migration")
        with self.assertRaises(ConfigVersionError) as ctx:
            self.store.prepare_startup("2.2.6")
        self.assertEqual([item["id"] for item in ctx.exception.backups], [snapshot["id"]])
        self.store.prepare_startup("2.3.0")
        with self.assertRaises(ConfigVersionError) as ctx:
            self.store.prepare_startup("2.3.0-rc.1")
        self.assertTrue(ctx.exception.backups)
        self.assertEqual("2.3.0", (self.store.configs / ".core_version").read_text("utf-8"))
        self.assertEqual([item["id"] for item in self.store.list()
                          if item["reason"] == "pre-qt-migration"], [snapshot["id"]])

    @unittest.skipUnless(os.name == "nt", "Windows path rules")
    def test_configs_must_stay_in_the_working_directory(self):
        for folder in (r"\configs", r"C:configs"):
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                BackupStore(self.working, folder)
        store = BackupStore(self.working, "profile/configs")
        outside = Path(self.temporary.name) / "relocated-profile"
        outside.mkdir()
        subprocess.run(["cmd", "/c", "mklink", "/J", str(store.configs.parent), str(outside)],
                       check=True, capture_output=True)
        with self.assertRaises(ValueError):
            store.prepare_startup("3.0.0")
        self.assertFalse(store.root.exists())
        self.assertEqual([], list(outside.iterdir()))

    def seed_legacy(self):
        paths = [self.working.parent / "shell/1.0/ok-bd2-desktop.exe",
                 self.working.parent / "shell-data/desktop-state.json",
                 self.working / "main_desktop.py", self.working / "src/desktop/bootstrap.py"]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"legacy")
        return paths

    def test_cleanup_only_removes_owned_paths_and_preserves_data_and_dependencies(self):
        paths = self.seed_legacy()
        protected = [self.data, self.working.parent / "python/fastapi/__init__.py",
                     self.working.parent / "python/wsproto/__init__.py",
                     self.working / "src/ui/backups.py", self.working / "src/desktop-other/x.py",
                     self.working.parent / ".removing-electron-user-file"]
        for path in protected[1:]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"keep")
        snapshot = self.store.create("2.2.6", "manual")
        before = {path: path.read_bytes() for path in protected}
        self.assertEqual(inspect_legacy_electron(self.working).bytes, 24)
        with patch("src.compat.legacy_electron.psutil.process_iter", return_value=[]):
            result = remove_legacy_electron(self.working)
        self.assertEqual(result.bytes, 24)
        self.assertEqual(result.skipped, [])
        self.assertTrue(all(not path.exists() for path in paths))
        self.assertEqual(before, {path: path.read_bytes() for path in protected})
        self.store.read(snapshot["id"])
        self.assertEqual(inspect_legacy_electron(self.working).items, [])
        self.assertEqual(inspect_legacy_electron(Path(self.temporary.name)).items, [])

    @unittest.skipUnless(os.name == "nt", "Windows junction protection")
    def test_junction_in_candidate_or_ancestor_blocks_cleanup(self):
        self.seed_legacy()
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("protected")
        for link in (self.working.parent / "shell/link", self.working / "src/desktop/link"):
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)],
                           check=True, capture_output=True)
        report = inspect_legacy_electron(self.working)
        self.assertEqual(len([item for item in report.items if item.blocked]), 2)
        with self.assertRaises(ValueError):
            remove_legacy_electron(self.working)
        ancestor = Path(self.temporary.name) / "alias/data"
        ancestor.parent.mkdir()
        subprocess.run(["cmd", "/c", "mklink", "/J", str(ancestor), str(self.working.parents[2])],
                       check=True, capture_output=True)
        with self.assertRaises(ValueError):
            inspect_legacy_electron(ancestor / "apps/ok-bd2/working")
        self.assertEqual(sentinel.read_text(), "protected")

    def test_running_shell_and_unreadable_executable_refuse_cleanup(self):
        import psutil

        self.seed_legacy()
        base = self.working.parent
        for executable, expected in ((str(base / "shell/1.0/ok-bd2-desktop.exe"), True),
                                     (str(base / "other/ok-bd2-desktop.exe"), False)):
            process = SimpleNamespace(info={"name": "ok-bd2-desktop.exe", "exe": executable})
            with patch("src.compat.legacy_electron.psutil.process_iter", return_value=[process]):
                self.assertEqual(is_legacy_shell_running(base), expected)
                if expected:
                    with self.assertRaisesRegex(RuntimeError, "仍在运行"):
                        remove_legacy_electron(self.working)
        process.info["exe"] = None
        with (patch("src.compat.legacy_electron.psutil.process_iter", return_value=[process]),
              self.assertRaisesRegex(RuntimeError, "无法核验")):
            remove_legacy_electron(self.working)
        zombie = SimpleNamespace(info={"name": "ok-bd2-desktop.exe", "exe": None})
        with patch("src.compat.legacy_electron.psutil.process_iter",
                   return_value=[zombie]):
            with self.assertRaisesRegex(RuntimeError, "无法核验"):
                is_legacy_shell_running(base)

        class _ZombieProc:
            @property
            def info(self):
                raise psutil.ZombieProcess(999)

        with patch("src.compat.legacy_electron.psutil.process_iter",
                   return_value=[_ZombieProc()]):
            self.assertFalse(is_legacy_shell_running(base))
        with (patch("src.compat.legacy_electron.psutil.process_iter",
                    side_effect=psutil.AccessDenied(123)), self.assertRaises(psutil.AccessDenied)):
            remove_legacy_electron(self.working)

    def test_locked_file_and_cancelled_staging_can_be_resumed(self):
        self.seed_legacy()
        unlink = Path.unlink

        def locked(path, *args, **kwargs):
            if path.name == "desktop-state.json":
                raise PermissionError("locked")
            return unlink(path, *args, **kwargs)

        with (patch("src.compat.legacy_electron.psutil.process_iter", return_value=[]),
              patch.object(Path, "unlink", locked)):
            result = remove_legacy_electron(self.working)
        self.assertTrue(result.skipped)
        self.assertTrue(inspect_legacy_electron(self.working).items)
        with patch("src.compat.legacy_electron.psutil.process_iter", return_value=[]):
            self.assertGreater(remove_legacy_electron(self.working).bytes, 0)
        self.seed_legacy()
        rename = Path.rename

        def sharing_violation(path, target):
            if path.name == "shell-data":
                err = OSError("in use")
                err.winerror = 32
                raise err
            return rename(path, target)

        with (patch("src.compat.legacy_electron.psutil.process_iter", return_value=[]),
              patch.object(Path, "rename", sharing_violation)):
            result = remove_legacy_electron(self.working)
        self.assertTrue(any(p.endswith("shell-data") for p in result.skipped))
        self.assertFalse((self.working.parent / "shell").exists())
        with patch("src.compat.legacy_electron.psutil.process_iter", return_value=[]):
            remove_legacy_electron(self.working)
        self.seed_legacy()
        cancel = threading.Event()
        with patch("src.compat.legacy_electron.psutil.process_iter", return_value=[]):
            result = remove_legacy_electron(self.working, cancel=cancel,
                                            progress=lambda _: cancel.set())
            self.assertTrue(result.cancelled)
            self.assertTrue(any(item.path.name.startswith(".removing-electron-")
                                for item in inspect_legacy_electron(self.working).items))
            remove_legacy_electron(self.working)
        self.assertEqual(inspect_legacy_electron(self.working).items, [])
