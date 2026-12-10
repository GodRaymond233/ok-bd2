import os
import subprocess
import sys
import tempfile
import threading
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from src.compat import windows_hwnd as compat

NEGATIVE_HWND = -1407449566
UNSIGNED_HWND = 0xAC1C0622
ROOT = Path(__file__).resolve().parents[1]


class SignedHwndDependencies:
    @classmethod
    def setUpClass(cls):
        compat.enable_signed_hwnd_compat()
        cls.window = import_module("ok.util.window")
        cls.manager = import_module("ok.device.DeviceManager")
        cls.hwnd = import_module("ok.device.capture_methods.hwnd_window")
        cls.base = import_module("ok.device.capture_methods.base")
        cls.browser = import_module("ok.device.capture_methods.browser")
        cls.bitblt = import_module("ok.device.capture_methods.bitblt_utils")

    def setUp(self):
        for module in (self.window, self.manager, self.hwnd, self.bitblt):
            self.enterContext(patch.object(module, "logger"))


class SignedHwndTest(SignedHwndDependencies, unittest.TestCase):
    def enumerate_windows(self, sizes, invalid=()):
        gui = self.window.win32gui
        self.enterContext(patch.object(
            gui, "EnumWindows", side_effect=lambda callback, arg: [
                callback(hwnd, arg) for hwnd in sizes
            ],
        ))
        valid = self.enterContext(patch.object(
            gui, "IsWindow", side_effect=lambda hwnd: bool(hwnd) and hwnd not in invalid,
        ))
        for name, result in (("IsWindowEnabled", True), ("IsWindowVisible", True),
                             ("GetClassName", "Game"), ("GetWindowText", "game")):
            self.enterContext(patch.object(gui, name, return_value=result))
        self.enterContext(patch.object(
            self.window, "get_exe_by_hwnd", return_value=("game.exe", "C:/game.exe", []),
        ))
        self.enterContext(patch.object(
            self.window, "get_window_bounds",
            side_effect=lambda hwnd: (10, 20, *sizes[hwnd], *sizes[hwnd], 1),
        ))
        return valid

    def test_selection_preserves_signed_and_unsigned_values_and_rejects_dead_windows(self):
        sizes = {NEGATIVE_HWND: (100, 100), 123: (120, 100), UNSIGNED_HWND: (110, 100)}
        valid = self.enumerate_windows(sizes)
        for selected, expected in (
            (NEGATIVE_HWND, NEGATIVE_HWND), (123, 123), (UNSIGNED_HWND, UNSIGNED_HWND),
            (0, 123), (None, 123),
        ):
            with self.subTest(selected=selected):
                result = self.window.find_hwnd("game", "game.exe", 0, 0,
                                               selected_hwnd=selected)
                self.assertEqual(expected, result[1])
                self.assertEqual(expected, result[7][0][0])
        valid.side_effect = lambda hwnd: hwnd != NEGATIVE_HWND
        self.assertEqual(123, self.window.find_hwnd(
            "game", "game.exe", 0, 0, selected_hwnd=NEGATIVE_HWND,
        )[1])
        self.assertIn(call(NEGATIVE_HWND), valid.call_args_list)

    def test_last_window_obeys_original_ten_percent_area_hysteresis(self):
        sizes = {NEGATIVE_HWND: (100, 100), 123: (110, 100)}
        self.enumerate_windows(sizes)
        for width, last, expected in (
            (110, NEGATIVE_HWND, NEGATIVE_HWND), (111, NEGATIVE_HWND, 123),
            (110, None, 123), (110, 0, 123),
        ):
            with self.subTest(width=width, last=last):
                sizes[123] = (width, 100)
                self.assertEqual(expected, self.window.find_hwnd(
                    "game", "game.exe", 0, 0, last_hwnd=last,
                )[1])

    def test_no_windows_and_no_filters_keep_original_empty_result(self):
        self.enumerate_windows({0: (100, 100), NEGATIVE_HWND: (100, 100)},
                               invalid=(NEGATIVE_HWND,))
        for title, exe in ((None, None), ("game", "game.exe")):
            self.assertEqual((None, 0, None, 0, 0, 0, 0, []),
                             self.window.find_hwnd(title, exe, 0, 0))

    def make_manager(self):
        manager = object.__new__(self.manager.DeviceManager)
        manager.windows_capture_config = {"exe": "game.exe"}
        manager.config = {}
        manager.device_dict = {"pc_old": {}, "adb": {"device": "adb"}}
        manager._report_child_session_window = Mock()
        return manager

    def test_device_records_keep_raw_handle_and_child_session_reporting(self):
        manager = self.make_manager()
        for hwnd in (NEGATIVE_HWND, 123, UNSIGNED_HWND, 0):
            with self.subTest(hwnd=hwnd), patch.object(
                self.manager, "find_hwnd", return_value=(
                    "game", hwnd, "C:/game.exe", 0, 0, 1280, 720, [],
                ),
            ):
                imei = manager.update_pc_device()
                self.assertEqual(f"pc_{hwnd}" if hwnd else "pc", imei)
                device = manager.device_dict[imei]
                self.assertIs(bool(hwnd), device["connected"])
                self.assertEqual(hwnd, device["real_hwnd"])
                self.assertEqual("1280x720", device["resolution"])
                manager._report_child_session_window.assert_called_with(device)
                self.assertEqual({"adb", imei}, set(manager.device_dict))
        self.assertEqual("C:/game.exe", manager.config["pc_full_path"])

        from ok.device.capture_methods.child_session import ChildSessionCaptureMethod

        manager._report_child_session_window = (
            self.manager.DeviceManager._report_child_session_window.__get__(manager)
        )
        manager._active_capture = Mock(return_value=self.manager.CHILD_SESSION)
        manager.capture_method = object.__new__(ChildSessionCaptureMethod)
        remote = SimpleNamespace(exists=True, width=1600, height=900)
        manager.capture_method.hwnd_window = remote
        with patch.object(self.manager, "find_hwnd",
                          return_value=(None, 0, None, 0, 0, 0, 0, [])):
            for exists in (True, False):
                remote.exists = exists
                self.assertEqual("pc", manager.update_pc_device())
                self.assertIs(exists, manager.device_dict["pc"]["connected"])
                if exists:
                    self.assertEqual("1600x900", manager.device_dict["pc"]["resolution"])

    def test_unfiltered_device_enumeration_is_preserved(self):
        manager = self.make_manager()
        manager.windows_capture_config = {}
        with (patch.object(self.window, "find_all_visible_windows", return_value=[
            (NEGATIVE_HWND, "game", "game.exe", "C:/game.exe"),
            (123, "tiny", "tiny.exe", "C:/tiny.exe"),
        ]), patch.object(self.window, "get_window_bounds", side_effect=[
            (0, 0, 1280, 720, 1280, 720, 1), (0, 0, 0, 0, 0, 0, 1),
        ]), patch.object(self.manager, "find_hwnd") as filtered):
            self.assertIsNone(manager.update_pc_device())
        filtered.assert_not_called()
        manager._report_child_session_window.assert_not_called()
        self.assertEqual({"adb", f"pc_{NEGATIVE_HWND}"}, set(manager.device_dict))
        self.assertTrue(manager.device_dict[f"pc_{NEGATIVE_HWND}"]["connected"])

    def make_window(self):
        window = object.__new__(self.hwnd.HwndWindow)
        for name in (
            "x y window_width window_height client_width client_height width height hwnd "
            "top_hwnd top_offset_x top_offset_y real_x_offset real_y_offset real_width "
            "real_height last_mute_check frame_width frame_height frame_aspect_ratio player_id"
        ).split():
            setattr(window, name, 0)
        window.visible = window.exists = window.pos_valid = False
        window.scaling = 1
        window.title, window.exe_names = "game", "game.exe"
        window.hwnd_class, window.top_hwnd_class = "Game", "Overlay"
        window.hwnds, window.monitors_bounds = [], []
        window.visible_monitors = [Mock()]
        window.global_config = Mock()
        window.global_config.get_config.return_value = {}
        window.device_manager = SimpleNamespace(
            config={}, capture_method=None, executor=None, get_preferred_device=Mock(
                return_value={"connected": False},
            ),
        )
        window.handle_mute = Mock()
        return window

    def test_window_updates_signed_targets_offsets_visibility_and_destroyed_notifications(self):
        window = self.make_window()
        events = self.enterContext(patch.object(self.hwnd, "communicate"))
        self.enterContext(patch.object(self.hwnd, "check_pos", return_value=True))
        self.enterContext(patch.object(self.hwnd, "get_window_bounds",
                                      return_value=(10, 20, 1300, 750, 1280, 720, 1.25)))
        self.enterContext(patch.object(self.hwnd.win32gui, "GetClassName", return_value="Game"))
        valid = self.enterContext(patch.object(self.hwnd.win32gui, "IsWindow", return_value=True))
        visible = self.enterContext(patch.object(self.hwnd, "is_foreground_window",
                                                return_value=True))
        found = self.enterContext(patch.object(self.hwnd, "find_hwnd"))
        for target in (NEGATIVE_HWND, 123, NEGATIVE_HWND):
            with self.subTest(target=target):
                hwnds = [(456, "C:/game.exe", 100, 100, 30, 50, "overlay", "Overlay", 1),
                         (target, "C:/game.exe", 1280, 720, 10, 20, "game", "Game", 1)]
                found.return_value = ("game", target, "C:/game.exe", 3, 4, 1200, 680, hwnds)
                window.do_update_window_size()
                self.assertEqual((target, 456, hwnds), (window.hwnd, window.top_hwnd, window.hwnds))
                self.assertEqual((20, 30), (window.top_offset_x, window.top_offset_y))
                self.assertEqual((3, 4, 1200, 680), (window.real_x_offset, window.real_y_offset,
                                                  window.real_width, window.real_height))
                self.assertTrue(window.exists)
                self.assertTrue(window.visible)
                valid.assert_called_with(target)
                self.assertEqual((1280, 720, 1.25), (window.width, window.height, window.scaling))
        visible.return_value = False
        window.do_update_window_size()
        window.visible_monitors[0].on_visible.assert_called_with(False)
        self.assertFalse(window.visible)
        self.assertGreaterEqual(window.handle_mute.call_count, 4)
        found.return_value = (None, 0, None, 0, 0, 0, 0, [])
        valid.return_value = False
        window.do_update_window_size()
        self.assertEqual(0, window.hwnd)
        self.assertFalse(window.exists)
        events.notification.emit.assert_called_with("Game Exited", None, True, True,
                                                     None, None, None)
        self.assertFalse(window.device_manager.get_preferred_device()["connected"])
        self.assertGreaterEqual(events.window.emit.call_count, 5)
        self.hwnd.logger.error.assert_not_called()

    def test_base_connection_and_browser_property_accept_nonzero_hwnds(self):
        self.assertIsInstance(vars(self.browser.BrowserWindowAdapter)["exists"], property)
        for hwnd in (NEGATIVE_HWND, 123, UNSIGNED_HWND, 0, None):
            for alive in (True, False):
                with self.subTest(hwnd=hwnd, alive=alive):
                    window = SimpleNamespace(hwnd=hwnd, exists=alive)
                    capture = self.base.BaseWindowsCaptureMethod(window)
                    self.assertIs(alive and bool(hwnd), capture.connected())
                    browser = SimpleNamespace(hwnd=hwnd, connected=lambda: alive)
                    self.assertIs(alive and bool(hwnd),
                                  self.browser.BrowserWindowAdapter(browser).exists)
        self.assertFalse(self.base.BaseWindowsCaptureMethod(None).connected())


class BitBltSignedHwndTest(SignedHwndDependencies, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.context = self.bitblt.BitBltCtxDummy()
        self.allocated = []

        def acquire(hwnd):
            dc = 1000 + len(self.allocated)
            self.allocated.append((hwnd, dc))
            return dc

        def bitmap():
            result = Mock()
            result.CreateCompatibleBitmap.side_effect = lambda dc, w, h: setattr(
                result, "pixels", np.full((h, w, 4), 71, dtype=np.uint8).tobytes(),
            )
            result.GetBitmapBits.side_effect = lambda _: result.pixels
            return result

        self.get_dc = self.enterContext(patch.object(self.bitblt.win32gui, "GetWindowDC",
                                                    side_effect=acquire))
        self.release = self.enterContext(patch.object(self.bitblt.win32gui, "ReleaseDC"))
        self.enterContext(patch.object(self.bitblt.win32gui, "DeleteObject"))
        self.create_dc = self.enterContext(patch.object(self.bitblt.win32ui, "CreateDCFromHandle",
                                                       side_effect=lambda _: Mock()))
        self.create_bitmap = self.enterContext(patch.object(self.bitblt.win32ui, "CreateBitmap",
                                                           side_effect=bitmap))

    def capture(self, hwnd, width=3, height=2):
        return self.bitblt.capture_by_bitblt(self.context, hwnd, width, height, 0, 0, False)

    def test_signed_transitions_resize_and_repeated_cleanup_release_original_dc_once(self):
        for hwnd, width in ((NEGATIVE_HWND, 3), (123, 3), (NEGATIVE_HWND, 3),
                            (NEGATIVE_HWND, 4)):
            frame = self.capture(hwnd, width)
            self.assertEqual((2, width, 4), frame.shape)
            self.assertEqual(hwnd, self.context.last_hwnd)
        # A same-size capture reuses its DC.
        self.capture(NEGATIVE_HWND, 4)
        self.assertEqual(4, self.get_dc.call_count)
        self.bitblt.clean_up_bitblt(self.context)
        self.bitblt.clean_up_bitblt(self.context)
        self.assertEqual([call(*pair) for pair in self.allocated], self.release.call_args_list)
        self.assertEqual((0, 0, 0), (self.context.last_hwnd, self.context.last_width,
                                     self.context.last_height))

    def test_invalid_target_or_dimensions_do_not_allocate_dc(self):
        for hwnd, width, height in ((0, 3, 2), (None, 3, 2), (NEGATIVE_HWND, 0, 2),
                                    (NEGATIVE_HWND, -1, 2), (NEGATIVE_HWND, 3, 0),
                                    (NEGATIVE_HWND, 3, -1)):
            with self.subTest(hwnd=hwnd, width=width, height=height):
                self.assertIsNone(self.capture(hwnd, width, height))
        self.get_dc.assert_not_called()
        self.release.assert_not_called()

    def test_partial_allocation_failures_release_each_acquired_dc_once(self):
        for stage in ("window_dc", "dc_object", "compatible_dc", "bitmap", "bitmap_size"):
            with self.subTest(stage=stage):
                self.context = self.bitblt.BitBltCtxDummy()
                acquired_before = len(self.allocated)
                if stage == "window_dc":
                    failing = patch.object(self.bitblt.win32gui, "GetWindowDC",
                                           side_effect=RuntimeError(stage))
                elif stage == "dc_object":
                    failing = patch.object(self.bitblt.win32ui, "CreateDCFromHandle",
                                           side_effect=RuntimeError(stage))
                elif stage == "compatible_dc":
                    failing = patch.object(self.bitblt.win32ui, "CreateDCFromHandle",
                                           return_value=Mock(CreateCompatibleDC=Mock(
                                               side_effect=RuntimeError(stage))))
                elif stage == "bitmap":
                    failing = patch.object(self.bitblt.win32ui, "CreateBitmap",
                                           side_effect=RuntimeError(stage))
                else:
                    failing = patch.object(self.bitblt.win32ui, "CreateBitmap",
                                           return_value=Mock(CreateCompatibleBitmap=Mock(
                                               side_effect=RuntimeError(stage))))
                with failing:
                    self.assertIsNone(self.capture(NEGATIVE_HWND))
                self.bitblt.clean_up_bitblt(self.context)
                self.assertEqual(acquired_before + (stage != "window_dc"), len(self.allocated))
                self.assertIsNone(self.context.window_dc)
        self.assertEqual([call(*pair) for pair in self.allocated], self.release.call_args_list)

    def test_composite_and_wgc_cleanup_resolve_patched_global_and_local_bindings(self):
        bitblt = import_module("ok.device.capture_methods.bitblt")
        wgc = import_module("ok.device.capture_methods.windows_graphics")
        target = SimpleNamespace(
            hwnd=123, x=0, y=0, width=3, height=2, window_width=3, window_height=2,
            real_width=0, real_height=0, real_x_offset=0, real_y_offset=0,
            hwnds=[(NEGATIVE_HWND, "", 3, 2, 0, 0, "", "", 1),
                   (123, "", 3, 2, 0, 0, "", "", 1)],
        )
        capture = bitblt.BitBltCaptureMethod(target)
        with (patch.object(self.bitblt.ctypes.windll.user32, "GetDpiForWindow", return_value=96),
              patch.object(self.bitblt.win32gui, "GetWindowRect", return_value=(0, 0, 3, 2))):
            frame = capture.do_get_frame()
        np.testing.assert_array_equal(np.full((2, 3, 4), 71, dtype=np.uint8), frame)
        self.assertIn(NEGATIVE_HWND, capture.contexts)
        capture.close()
        capture.close()
        self.assertCountEqual([call(*pair) for pair in self.allocated], self.release.call_args_list)

        self.capture(NEGATIVE_HWND)
        capture = object.__new__(wgc.WindowsGraphicsCaptureMethod)
        capture.lock = capture.get_frame_lock = threading.RLock()
        capture._frame_cancel_generation = 0
        capture.frame_requested, capture.frame_event = threading.Event(), threading.Event()
        capture.contexts = {NEGATIVE_HWND: self.context}
        for name in ("frame_pool", "session", "rtdevice", "dxdevice", "immediatedc", "cputex"):
            setattr(capture, name, None)
        capture.close()
        capture.close()
        self.assertCountEqual([call(*pair) for pair in self.allocated], self.release.call_args_list)

    def test_desktop_capture_releases_dc_with_desktop_zero_handle(self):
        context = self.bitblt.BitBltCtxDummy()
        with patch.object(self.bitblt.win32gui, "GetDC", return_value=9001) as desktop_dc:
            frame = self.bitblt.capture_desktop_by_bitblt(context, 3, 2, 0, 0)
        self.assertEqual((2, 3, 4), frame.shape)
        desktop_dc.assert_called_once_with(0)
        self.bitblt.clean_up_desktop_bitblt(context)
        self.bitblt.clean_up_desktop_bitblt(context)
        self.release.assert_called_once_with(0, 9001)
        self.get_dc.assert_not_called()


class SignedHwndInstallationTest(unittest.TestCase):
    def test_inlined_version_controls_installation_without_distribution_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / compat.OK_SCRIPT_VERSION_FILE
            for version in ("3.0.17", "3.0.18", None):
                with self.subTest(version=version):
                    if version is None:
                        marker.unlink()
                    else:
                        marker.write_text(version + "\n", encoding="utf-8")
                    modules, original = self.fake_modules()
                    with (patch.object(compat.util, "find_spec", return_value=SimpleNamespace(
                              origin=str(Path(folder) / "__init__.py"))),
                          patch.object(compat.metadata, "version",
                                       side_effect=compat.metadata.PackageNotFoundError("ok-script")),
                          patch.object(compat, "os", SimpleNamespace(name="nt")),
                          patch.object(compat, "import_module", side_effect=modules.__getitem__)):
                        compat.enable_signed_hwnd_compat()
                    window = modules["ok.util.window"]
                    self.assertEqual(version == "3.0.17",
                                     getattr(window, compat._PATCH_MARKER, False))
                    self.assertEqual(version != "3.0.17", window.find_hwnd is original)

            marker.write_text("3.0.18\n", encoding="utf-8")
            with (patch.object(compat.util, "find_spec", return_value=SimpleNamespace(
                      origin=str(Path(folder) / "__init__.py"))),
                  patch.object(compat.metadata, "version",
                               return_value="3.0.17") as metadata_version,
                  patch.object(compat, "os", SimpleNamespace(name="nt")),
                  patch.object(compat, "import_module") as importer):
                compat.enable_signed_hwnd_compat()
                metadata_version.assert_not_called()
                importer.assert_not_called()

    def test_platform_and_version_gates_leave_original_objects_untouched(self):
        for platform, version in (("posix", "3.0.17"), ("nt", "3.0.14"), ("nt", "3.0.18")):
            with (self.subTest(platform=platform, version=version),
                  patch.object(compat, "os", SimpleNamespace(name=platform)),
                  patch.object(compat.metadata, "version", return_value=version),
                  patch.object(compat, "import_module") as importer):
                compat.enable_signed_hwnd_compat()
                importer.assert_not_called()

    def fake_modules(self):
        def original(*args, **kwargs):
            return None

        modules = {name: SimpleNamespace() for name in (
            "ok.util.window", "ok.device.DeviceManager", "ok.device.capture_methods.hwnd_window",
            "ok.device.capture_methods.base", "ok.device.capture_methods.bitblt_utils",
            "ok.device.capture_methods.browser", "ok.device.capture_methods.bitblt",
            "ok.device.capture_methods.windows_graphics", "ok.device.capture_methods",
            "ok.device.capture",
        )}
        for module in modules.values():
            module.find_hwnd = module.capture_by_bitblt = module.clean_up_bitblt = original
        for name, cls, method in (
            ("ok.device.DeviceManager", "DeviceManager", "update_pc_device"),
            ("ok.device.capture_methods.hwnd_window", "HwndWindow", "do_update_window_size"),
            ("ok.device.capture_methods.base", "BaseWindowsCaptureMethod", "connected"),
            ("ok.device.capture_methods.browser", "BrowserWindowAdapter", "exists"),
        ):
            setattr(modules[name], cls, type(cls, (), {
                method: property(original) if method == "exists" else original,
            }))
        return modules, original

    def test_missing_targets_fail_before_any_binding_changes(self):
        bindings = {
            "find_hwnd": ("ok.util.window", "ok.device.DeviceManager",
                          "ok.device.capture_methods.hwnd_window",
                          "ok.device.capture_methods.browser"),
            "capture_by_bitblt": ("ok.device.capture_methods.bitblt_utils",
                                  "ok.device.capture_methods.bitblt",
                                  "ok.device.capture_methods", "ok.device.capture"),
            "clean_up_bitblt": ("ok.device.capture_methods.bitblt_utils",
                                "ok.device.capture_methods.bitblt",
                                "ok.device.capture_methods.windows_graphics",
                                "ok.device.capture_methods", "ok.device.capture"),
        }
        cases = [(module, None, attribute) for attribute, modules in bindings.items()
                 for module in modules]
        for module, cls, attribute in (
            ("ok.device.DeviceManager", "DeviceManager", "update_pc_device"),
            ("ok.device.capture_methods.hwnd_window", "HwndWindow", "do_update_window_size"),
            ("ok.device.capture_methods.base", "BaseWindowsCaptureMethod", "connected"),
            ("ok.device.capture_methods.browser", "BrowserWindowAdapter", "exists"),
        ):
            cases.extend(((module, cls, attribute), (module, None, cls)))
        for module_name, cls, attribute in cases:
            with self.subTest(module=module_name, cls=cls, attribute=attribute):
                modules, original = self.fake_modules()
                owner = getattr(modules[module_name], cls) if cls else modules[module_name]
                delattr(owner, attribute)
                with (patch.object(compat, "import_module", side_effect=modules.__getitem__),
                      patch.object(compat, "os", SimpleNamespace(name="nt")),
                      patch.object(compat.metadata, "version", return_value="3.0.17")):
                    with self.assertRaisesRegex(RuntimeError, f"3.0.17.*{attribute}"):
                        compat.enable_signed_hwnd_compat()
                if not (module_name == "ok.util.window" and attribute == "find_hwnd"):
                    self.assertIs(original, modules["ok.util.window"].find_hwnd)
                if not (module_name == "ok.device.capture_methods.bitblt_utils"
                        and attribute == "capture_by_bitblt"):
                    self.assertIs(original, modules["ok.device.capture_methods.bitblt_utils"].
                                  capture_by_bitblt)
                self.assertFalse(getattr(modules["ok.util.window"], compat._PATCH_MARKER, False))

    def test_consumers_imported_before_and_after_install_have_identical_bindings(self):
        script = '''
import importlib
import sys
from src.compat.windows_hwnd import enable_signed_hwnd_compat
names = ('ok.util.window', 'ok.device.DeviceManager',
         'ok.device.capture_methods.hwnd_window', 'ok.device.capture_methods.browser',
         'ok.device.capture_methods.bitblt_utils', 'ok.device.capture_methods.bitblt',
         'ok.device.capture_methods.windows_graphics', 'ok.device.capture_methods',
         'ok.device.capture')
if sys.argv[1] == 'before':
    for name in names:
        importlib.import_module(name)
enable_signed_hwnd_compat()
modules = {name: importlib.import_module(name) for name in names}
w = modules['ok.util.window']
b = modules['ok.device.capture_methods.bitblt_utils']
for name in names[:4]:
    assert modules[name].find_hwnd is w.find_hwnd, name
for name in names[4:]:
    if not name.endswith('windows_graphics'):
        assert modules[name].capture_by_bitblt is b.capture_by_bitblt, name
    assert modules[name].clean_up_bitblt is b.clean_up_bitblt, name
assert b.composite_hwnds.__globals__['capture_by_bitblt'] is b.capture_by_bitblt
before = w.find_hwnd, b.capture_by_bitblt, b.clean_up_bitblt
enable_signed_hwnd_compat()
assert before == (w.find_hwnd, b.capture_by_bitblt, b.clean_up_bitblt)
print('bindings verified')
'''
        for order in ("before", "after"):
            with self.subTest(order=order):
                result = subprocess.run([sys.executable, "-c", script, order], cwd=ROOT,
                                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertIn("bindings verified", result.stdout)
