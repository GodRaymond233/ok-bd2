import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.compat import voice_patch as vp
from src.game_path import ClientInstall


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return stream.getvalue()


class VoicePatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.temp / "BrownDust2_10000002"
        self.root.mkdir()
        (self.root / vp.DEFAULT_GAME_EXE).touch()
        (self.root / "MonoBleedingEdge").mkdir()
        self.manifest = self.temp / "configs/voice_patch_manifest.json"
        self.cache = self.temp / "cache"
        self.files = {name: name.encode() for name in vp.BASE_HASHES}
        self.files["doorstop_config.ini"] = (
            b"[General]\nenabled=true\ntarget_assembly=BepInEx\\core\\BepInEx.Preloader.dll\n"
        )
        self.plugin = b"pinned test plugin"
        hashes = {name: vp._sha(data) for name, data in self.files.items()}
        self.assets = {
            "plugin": replace(vp.ASSETS["plugin"], sha256=vp._sha(self.plugin)),
            "bepinex": replace(vp.ASSETS["bepinex"], sha256=vp._sha(archive(self.files))),
        }
        for target, value in (
            ("BASE_HASHES", hashes),
            ("ASSETS", self.assets),
            ("_KNOWN_LOADERS", {hashes["winhttp.dll"]}),
            ("_KNOWN_CORES", {hashes["BepInEx/core/BepInEx.dll"]}),
            ("_KNOWN_PRELOADERS", {hashes["BepInEx/core/BepInEx.Preloader.dll"]}),
        ):
            self.enterContext(patch.object(vp, target, value))
        self.enterContext(
            patch.object(
                vp,
                "discover_client_installs",
                return_value={
                    "10000002": ClientInstall("10000002", str(self.root), "ready"),
                },
            )
        )
        self.running = self.enterContext(patch.object(vp, "_running", return_value=False))
        self.network = self.enterContext(
            patch.object(
                vp,
                "download_asset",
                side_effect=AssertionError("unexpected download"),
            )
        )

    def install(self, **kwargs):
        args = {
            "confirmed": True,
            "local_files": {**self.files, vp.PLUGIN: self.plugin},
            "manifest_path": self.manifest,
            "offline": True,
        }
        args.update(kwargs)
        return vp.install_voice_patch(self.root, **args)

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def snapshot(self):
        return {
            str(p.relative_to(self.temp)): p.read_bytes()
            for p in self.temp.rglob("*")
            if p.is_file()
        }

    def test_clean_install_mode_save_and_owned_uninstall(self):
        self.install()
        state = vp.inspect_voice_patch(self.root)
        self.assertTrue(state.installed)
        self.assertEqual("true", state.hide_manager)
        self.assertEqual(
            "false",
            vp._ini_value((self.root / vp.VOICE_CONFIG).read_bytes(), "UI", "ShowFloatingButton"),
        )
        for mode in vp.MODES:
            vp.set_voice_patch_mode(self.root, mode, manifest_path=self.manifest)
            self.assertEqual(mode, vp.inspect_voice_patch(self.root).mode)
        msg = vp.uninstall_voice_patch(self.root, manifest_path=self.manifest)
        self.assertNotIn("disabled_plugins", msg)
        self.assertFalse(vp.manifest_has_managed_files(self.manifest, self.root))
        self.assertFalse((self.root / "winhttp.dll").exists())
        self.assertFalse((self.root / vp.PLUGIN).exists())
        self.assertFalse((self.root / "BepInEx").exists())
        self.install()
        self.assertTrue(vp.manifest_has_managed_files(self.manifest, self.root))
        self.assertTrue(vp.inspect_voice_patch(self.root).installed)
        self.network.assert_not_called()

    def test_existing_v3_v4_base_is_preserved_and_config_comments_survive(self):
        for version in (3, 4):
            with self.subTest(version=version):
                for name, data in self.files.items():
                    self.put(name, data)
                if version == 3:
                    self.put(
                        "doorstop_config.ini",
                        b"[UnityDoorstop]\nenabled=true\n"
                        b"targetAssembly=BepInEx\\core\\BepInEx.Preloader.dll\n",
                    )
                config = (
                    b"\xef\xbb\xbf;keep\r\n[Chainloader]\r\n"
                    b"HideManagerGameObject = false # keep\r\n"
                )
                config += b"Other = yes\r\n[Logging]\r\nEnabled=true\r\n"
                self.put(vp.BASE_CONFIG, config)
                base_before = {name: (self.root / name).read_bytes() for name in self.files}
                self.install(local_files={vp.PLUGIN: self.plugin})
                after = (self.root / vp.BASE_CONFIG).read_bytes()
                self.assertEqual(config.replace(b"false # keep", b"true # keep"), after)
                self.assertFalse(json.loads(self.manifest.read_text())["owns_bepinex"])
                self.assertEqual(
                    base_before, {name: (self.root / name).read_bytes() for name in self.files}
                )
                vp.uninstall_voice_patch(self.root, restore_cfg=True, manifest_path=self.manifest)
                self.assertEqual(config, (self.root / vp.BASE_CONFIG).read_bytes())
                self.assertTrue((self.root / "winhttp.dll").exists())
        self.network.assert_not_called()

    def test_config_key_insertion_and_mode_preserve_other_sections(self):
        config = b";header\n[Chainloader]\nOther=true\n[Logging]\nEnabled=false\n"
        self.put(vp.BASE_CONFIG, config)
        self.put(
            vp.VOICE_CONFIG,
            b"[General]\nMode = OfficialR18\nCustom = keep\n[UI]\nShowFloatingButton = true\n",
        )
        self.install()
        self.assertEqual(
            config.replace(b"[Logging]", b"HideManagerGameObject = true\n[Logging]"),
            (self.root / vp.BASE_CONFIG).read_bytes(),
        )
        vp.set_voice_patch_mode(self.root, "HybridFallback", manifest_path=self.manifest)
        data = (self.root / vp.VOICE_CONFIG).read_bytes()
        self.assertIn(b"Mode = HybridFallback", data)
        self.assertIn(b"Custom = keep", data)
        self.assertIn(b"ShowFloatingButton = true", data)
        vp.uninstall_voice_patch(self.root, restore_cfg=True, manifest_path=self.manifest)
        self.assertEqual(config, (self.root / vp.BASE_CONFIG).read_bytes())

    def test_uninstall_keeps_base_for_other_mods_or_changed_base_files(self):
        self.install()
        mod = self.put("BepInEx/patchers/other.dll", b"another mod")
        vp.uninstall_voice_patch(self.root, manifest_path=self.manifest)
        self.assertEqual(b"another mod", mod.read_bytes())
        self.assertTrue((self.root / "winhttp.dll").exists())
        self.assertFalse((self.root / vp.PLUGIN).exists())
        self.install(local_files={vp.PLUGIN: self.plugin})
        mod.unlink()
        modified = self.put("BepInEx/core/Mono.Cecil.dll", b"user changed file")
        vp.uninstall_voice_patch(self.root, manifest_path=self.manifest)
        self.assertTrue((self.root / "winhttp.dll").exists())
        self.assertEqual(b"user changed file", modified.read_bytes())

    def test_reinstall_preserves_user_base_config_and_rejects_tampered_manifest(self):
        self.install()
        config = self.put(
            vp.BASE_CONFIG, b"[Chainloader]\nHideManagerGameObject=true\nOther=keep\n"
        )
        self.install(local_files={vp.PLUGIN: self.plugin})
        vp.uninstall_voice_patch(self.root, manifest_path=self.manifest)
        self.assertIn(b"Other=keep", config.read_bytes())
        self.install()
        record = json.loads(self.manifest.read_text())
        record["files"]["../outside"] = "malicious"
        self.manifest.write_text(json.dumps(record))
        before = self.snapshot()
        with self.assertRaisesRegex(vp.VoicePatchError, "清单无效"):
            vp.uninstall_voice_patch(self.root, manifest_path=self.manifest)
        self.assertEqual(before, self.snapshot())
        with patch.object(Path, "is_junction", lambda p: p == self.root / "BepInEx"):
            with self.assertRaisesRegex(vp.VoicePatchError, "junction"):
                self.install()

    def test_failures_and_cancellation_restore_original_files_and_manifest(self):
        old_cfg = self.put(vp.BASE_CONFIG, b"[Chainloader]\nHideManagerGameObject=false\n")
        old = self.put("BepInEx/plugins/Bd2VoiceVariant.dll", b"old plugin")
        original = self.snapshot()
        atomic = vp._atomic
        for failure_at in (1, 5, len(self.files) + 4):
            calls = 0

            def fail_once(path, data):
                nonlocal calls
                calls += 1
                if calls == failure_at:
                    raise PermissionError(5, "blocked write")
                atomic(path, data)

            with self.subTest(failure_at=failure_at), patch.object(vp, "_atomic", fail_once):
                with self.assertRaisesRegex(vp.VoicePatchError, "已回滚"):
                    self.install(disable_conflicts=True)
            self.assertEqual(original, self.snapshot())
            self.assertTrue(old.exists())
            self.assertEqual(original[str(old_cfg.relative_to(self.temp))], old_cfg.read_bytes())
        quarantined = False

        def quarantine_once(path, data):
            nonlocal quarantined
            atomic(path, data)
            if path.name == "BD2VoiceRestore.dll" and not quarantined:
                quarantined = True
                path.unlink()

        with patch.object(vp, "_atomic", quarantine_once):
            with self.assertRaisesRegex(vp.VoicePatchError, "回读不一致"):
                self.install(disable_conflicts=True)
        self.assertEqual(original, self.snapshot())
        event = threading.Event()
        with self.assertRaises(vp.Cancelled):
            self.install(disable_conflicts=True, cancel=event, progress=lambda _: event.set())
        self.assertEqual(original, self.snapshot())

    def test_old_plugin_requires_consent_and_moves_to_non_loading_backup(self):
        old = self.put("BepInEx/plugins/Bd2VoiceVariant.dll", b"legacy")
        with self.assertRaisesRegex(vp.VoicePatchError, "确认"):
            self.install(confirmed=False)
        with self.assertRaisesRegex(vp.VoicePatchError, "旧"):
            self.install()
        self.install(disable_conflicts=True)
        self.assertFalse(old.exists())
        record = json.loads(self.manifest.read_text())
        backup = self.root / record["disabled_plugins"][0]["backup"]
        self.assertEqual(b"legacy", backup.read_bytes())
        self.assertEqual(".disabled", backup.suffix)
        msg = vp.uninstall_voice_patch(self.root, manifest_path=self.manifest)
        self.assertIn("disabled_plugins", msg)
        self.assertTrue(backup.exists())
        self.install()

    def test_rejects_other_client_running_002_unknown_loader_and_il2cpp(self):
        with self.assertRaisesRegex(vp.VoicePatchError, "002"):
            vp.inspect_voice_patch(self.temp / "001")
        self.running.return_value = True
        with self.assertRaisesRegex(vp.VoicePatchError, "关闭"):
            self.install()
        self.running.return_value = False
        loader = self.put("winhttp.dll", b"unknown proxy")
        with self.assertRaisesRegex(vp.VoicePatchError, "未知加载器"):
            self.install()
        self.assertEqual(b"unknown proxy", loader.read_bytes())
        loader.unlink()
        # Reject mismatched Doorstop v3/v4 loader paired with opposite ini schema.
        v3_bytes = b"doorstop v3 loader"
        v3_sha = vp._sha(v3_bytes)
        v4_sha = vp.BASE_HASHES["winhttp.dll"]
        for name, data in self.files.items():
            self.put(name, data)
        with (
            patch.object(vp, "_V3_LOADER_SHA", v3_sha),
            patch.object(vp, "_KNOWN_LOADERS", {v4_sha, v3_sha}),
        ):
            self.put("winhttp.dll", v3_bytes)
            self.assertIn("不兼容", vp.inspect_voice_patch(self.root).blocked)
            self.put("winhttp.dll", self.files["winhttp.dll"])
            self.put(
                "doorstop_config.ini",
                b"[UnityDoorstop]\nenabled=true\n"
                b"targetAssembly=BepInEx\\core\\BepInEx.Preloader.dll\n",
            )
            self.assertIn("不兼容", vp.inspect_voice_patch(self.root).blocked)
        for name in ("winhttp.dll", "doorstop_config.ini", ".doorstop_version"):
            path = self.root / name
            if path.exists():
                path.unlink()
        shutil.rmtree(self.root / "BepInEx", ignore_errors=True)
        self.put("GameAssembly.dll", b"IL2CPP")
        with self.assertRaisesRegex(vp.VoicePatchError, "IL2CPP"):
            self.install()
        # IL2CPP block reason must not be masked by an incompatible loader present beside it.
        self.put("winhttp.dll", b"unknown proxy")
        self.assertIn("IL2CPP", vp.inspect_voice_patch(self.root).blocked)

    def test_running_client_is_identified_by_full_executable_path(self):
        old = SimpleNamespace(
            info={"name": vp.DEFAULT_GAME_EXE, "exe": str(self.temp / "001" / vp.DEFAULT_GAME_EXE)}
        )
        new = SimpleNamespace(
            info={"name": vp.DEFAULT_GAME_EXE, "exe": str(self.root / vp.DEFAULT_GAME_EXE)}
        )
        with patch("psutil.process_iter", return_value=[old]):
            self.assertFalse(_REAL_RUNNING(self.root))
        with patch("psutil.process_iter", return_value=[old, new]):
            self.assertTrue(_REAL_RUNNING(self.root))

    def test_offline_imports_pin_each_runtime_file_and_reject_unsafe_archives(self):
        for name, data, expected in (
            ("plugin.dll", self.plugin, {vp.PLUGIN}),
            (
                "plugin.zip",
                archive({vp.PLUGIN: self.plugin, "readme.txt": b"ignored"}),
                {vp.PLUGIN},
            ),
            ("base.zip", archive(self.files), set(self.files)),
            ("full.zip", archive({**self.files, vp.PLUGIN: self.plugin}), {*self.files, vp.PLUGIN}),
        ):
            path = self.temp / name
            path.write_bytes(data)
            self.assertEqual(expected, vp.import_local_voice_patch(path).keys())
        for name, data in (
            ("../escape.dll", self.plugin),
            ("/absolute.dll", self.plugin),
            ("C:/absolute.dll", self.plugin),
            (vp.PLUGIN, b"tampered"),
        ):
            with self.subTest(name=name):
                path.write_bytes(archive({name: data}))
                with self.assertRaises(vp.VoicePatchError):
                    vp.import_local_voice_patch(path)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            info = zipfile.ZipInfo("link")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            z.writestr(info, "target")
        path.write_bytes(stream.getvalue())
        with self.assertRaisesRegex(vp.VoicePatchError, "符号链接"):
            vp.import_local_voice_patch(path)
        path.write_bytes(archive({"large": bytes(16 * 1024 * 1024 + 1)}))
        with self.assertRaisesRegex(vp.VoicePatchError, "解压大小"):
            vp.import_local_voice_patch(path)
        with self.assertRaisesRegex(vp.VoicePatchError, "BepInEx"):
            self.install(local_files={vp.PLUGIN: self.plugin})
        self.network.assert_not_called()


_REAL_RUNNING = vp._running


class DownloadTest(unittest.TestCase):
    def test_sources_fallback_hash_cache_limit_and_cancel(self):
        data = b"verified plugin"
        asset = replace(vp.ASSETS["plugin"], sha256=vp._sha(data), limit=20)
        self.assertEqual(asset.china, vp.asset_urls(asset, "china")[0])
        self.assertEqual(asset.global_url, vp.asset_urls(asset, "global")[0])

        def response(body, url=asset.global_url, length=None):
            stream = io.BytesIO(body)
            stream.geturl = lambda: url
            stream.headers = {"Content-Length": str(len(body) if length is None else length)}
            return stream

        with tempfile.TemporaryDirectory() as directory, patch.dict(vp.ASSETS, plugin=asset):
            cache = Path(directory)
            opener = Mock()
            opener.open.side_effect = [response(b"tampered"), response(data)]
            with patch.object(vp.urllib.request, "build_opener", return_value=opener):
                self.assertEqual(
                    data, vp.download_asset("plugin", cache_dir=cache, channel="china")
                )
                self.assertEqual(2, opener.open.call_count)
                opener.open.reset_mock()
                self.assertEqual(data, vp.download_asset("plugin", cache_dir=cache))
                opener.open.assert_not_called()
                (cache / asset.name).write_bytes(b"tampered cache")
                for kind in ("length", "stream", "host", "cancel"):
                    event = threading.Event()
                    opener.open.side_effect = lambda *a, **k: response(
                        b"x" * 21 if kind == "stream" else data,
                        url="https://evil.example/file" if kind == "host" else asset.global_url,
                        length=21 if kind == "length" else 0,
                    )
                    with self.subTest(kind=kind), self.assertRaises(vp.VoicePatchError):
                        vp.download_asset(
                            "plugin",
                            cache_dir=cache,
                            cancel=event,
                            progress=lambda _: event.set() if kind == "cancel" else None,
                        )
                    self.assertFalse(list((cache / ".staging").iterdir()))
                    self.assertEqual(b"tampered cache", (cache / asset.name).read_bytes())
                unsafe = replace(
                    asset, china="http://cnb.cool/file", global_url="https://evil.example"
                )
                with patch.dict(vp.ASSETS, plugin=unsafe), self.assertRaises(vp.VoicePatchError):
                    vp.download_asset("plugin", cache_dir=cache)
                with self.assertRaises(vp.VoicePatchError):
                    vp._Redirects().redirect_request(
                        vp.urllib.request.Request(asset.global_url),
                        None,
                        302,
                        "",
                        {},
                        "http://github.com/unsafe",
                    )

    def test_headless_module_import_does_not_load_qt(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import src.compat.voice_patch; "
                "assert not any(k.startswith('PySide6') for k in sys.modules)",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stderr)
