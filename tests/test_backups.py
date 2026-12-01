import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.compat.backups import BackupStore, clean_legacy_shell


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

    def test_shell_cleanup_only_removes_plain_trees_of_the_installed_app(self):
        base = self.working.parent
        shell = base / "shell"
        shell.mkdir()
        (shell / "old.exe").write_bytes(b"old shell")
        profile = base / "shell-data"
        profile.mkdir()
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(self.store.configs), str(profile / "linked"))
        else:
            (profile / "linked").symlink_to(self.store.configs, target_is_directory=True)
        clean_legacy_shell(self.working)
        self.assertFalse(shell.exists())
        self.assertTrue(self.data.is_file())
        self.assertTrue((profile / "linked").exists())
        other = Path(self.temporary.name) / "data/apps/other/working"
        other.mkdir(parents=True)
        unrelated = other.parent / "shell"
        unrelated.mkdir()
        clean_legacy_shell(other)
        self.assertTrue(unrelated.is_dir())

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
