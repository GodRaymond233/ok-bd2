"""Backport nonzero HWND checks for the pinned ok-script 3.0.17 release.

pywin32 311 can expose a valid Win64 USER handle as a signed Python integer.
Keep that exact integer through selection, capture and GDI resource release.
"""

import os
from importlib import import_module, metadata, util
from pathlib import Path
from types import FunctionType

_SUPPORTED_VERSION = "3.0.17"
_PATCH_MARKER = "_ok_bd2_signed_hwnd_enabled"
OK_SCRIPT_VERSION_FILE = "_ok_script_version.txt"


def _replacements(window, manager, hwnd_window, bitblt_utils):
    # These seven bodies follow 3.0.17; only the twelve HWND comparisons differ.
    def find_hwnd(
        title,
        exe_names,
        frame_width,
        frame_height,
        player_id=-1,
        class_name=None,
        selected_hwnd=0,
        top_hwnd_class=None,
        last_hwnd=0,
    ):
        if exe_names is None and title is None:
            return (None, 0, None, 0, 0, 0, 0, [])
        if isinstance(exe_names, str):
            exe_names = [exe_names]
        frame_aspect_ratio = frame_width / frame_height if frame_height != 0 else 0
        top_results = []

        def is_match(hwnd, results):
            if not window.win32gui.IsWindow(hwnd) or not window.win32gui.IsWindowEnabled(hwnd):
                return True
            cname = window.win32gui.GetClassName(hwnd)
            is_main_class = class_name is None or window._match_class_name(cname, class_name) >= 0
            if is_main_class and class_name is None and (not window.win32gui.IsWindowVisible(hwnd)):
                is_main_class = False
            t_idx = (
                window._match_class_name(cname, top_hwnd_class)
                if top_hwnd_class is not None
                else -1
            )
            if not is_main_class and t_idx < 0:
                return True
            text = window.win32gui.GetWindowText(hwnd)
            if t_idx >= 0 and window.win32gui.IsWindowVisible(hwnd):
                name, full_path, cmdline = window.get_exe_by_hwnd(hwnd)
                tx, ty, _, _, tcw, tch, m_ts = window.get_window_bounds(hwnd)
                top_results.append((hwnd, full_path, tcw, tch, tx, ty, text, cname, m_ts, t_idx))
            if not is_main_class:
                return True
            if title:
                if isinstance(title, str):
                    if title != text:
                        return True
                elif not window.re.search(title, text):
                    return True
            name, full_path, cmdline = window.get_exe_by_hwnd(hwnd)
            if exe_names:
                if not name or not any(
                    window.compare_path_safe(name, exe_name)
                    or window.compare_path_safe(exe_name, full_path)
                    for exe_name in exe_names
                ):
                    return True
            if player_id != -1 and player_id != window.get_player_id_from_cmdline(cmdline):
                window.logger.warning(
                    f"player id check failed,cmdline {cmdline} "
                    f"{window.get_player_id_from_cmdline(cmdline)} != {player_id}"
                )
                return True
            x, y, _, _, width, height, m_scaling = window.get_window_bounds(hwnd)
            if width <= 10 or height <= 10:
                return True
            results.append((hwnd, full_path, width, height, x, y, text, cname, m_scaling))
            return True

        results = []
        window.win32gui.EnumWindows(is_match, results)
        if not results:
            return (None, 0, None, 0, 0, 0, 0, [])
        w_biggest = max(results, key=lambda r: r[2] * r[3])
        w_selected = next(
            (r for r in results if bool(selected_hwnd) and selected_hwnd == r[0]), None
        )
        w_last = next((r for r in results if bool(last_hwnd) and last_hwnd == r[0]), None)
        biggest = w_biggest
        if w_selected:
            biggest = w_selected
        elif w_last and w_biggest:
            if w_biggest[2] * w_biggest[3] <= w_last[2] * w_last[3] * 1.1:
                biggest = w_last
        results = [biggest]
        if top_hwnd_class is not None:
            bg_exe_path, bg_dir = (biggest[1], None)
            if bg_exe_path:
                bg_dir = window.os.path.dirname(window.os.path.normpath(bg_exe_path)).lower()
            filtered_top = []
            for result in top_results:
                top_exe_path = result[1]
                if top_exe_path and bg_exe_path:
                    top_exe_path_norm = window.os.path.normpath(top_exe_path).lower()
                    bg_exe_path_norm = window.os.path.normpath(bg_exe_path).lower()
                    if top_exe_path_norm == bg_exe_path_norm or (
                        bg_dir and top_exe_path_norm.startswith(bg_dir + window.os.sep)
                    ):
                        filtered_top.append(result)
            if filtered_top:
                for top_item in reversed(filtered_top):
                    if top_item[0] != biggest[0] and (
                        not any(r[0] == top_item[0] for r in results)
                    ):
                        results.insert(0, top_item[:9] if len(top_item) > 9 else top_item)
                sorted_results = window.sort_hwnds_top_to_bottom(results)
                if [r[0] for r in sorted_results] != [r[0] for r in results]:
                    window.logger.debug(
                        f"find_hwnd sorted hwnds by z-order {[r[0] for r in sorted_results]}"
                    )
                results = sorted_results
                results = window.expand_clickable_hwnds(results, biggest[0], top_hwnd_class)
        x_offset, y_offset, real_width, real_height = (0, 0, biggest[2], biggest[3])
        if class_name is None and frame_aspect_ratio != 0:
            matching_child = window.enum_child_windows(
                biggest, frame_aspect_ratio, frame_width, frame_height
            )
            if matching_child is not None:
                x_offset, y_offset, real_width, real_height = matching_child
            if real_width < 10 or real_height < 10:
                window.logger.error(
                    "find_hwnd real_width, real_height too small return None "
                    f"{(frame_width, frame_height)} {biggest} "
                    f"{(x_offset, y_offset, real_width, real_height)}"
                )
                return (None, 0, None, 0, 0, 0, 0, [])
        return (
            biggest[6],
            biggest[0],
            biggest[1],
            x_offset,
            y_offset,
            real_width,
            real_height,
            results,
        )

    def update_pc_device(self):
        if self.windows_capture_config is not None:
            if (
                not self.windows_capture_config.get("exe")
                and (not self.windows_capture_config.get("hwnd_class"))
                and (not self.windows_capture_config.get("title"))
            ):
                from ok.util.window import find_all_visible_windows, get_window_bounds

                windows = find_all_visible_windows()
                pc_devices = {}
                for hwnd, title, exe_name, full_path in windows:
                    x, y, _, _, width, height, m_scaling = get_window_bounds(hwnd)
                    if width > 0 and height > 0:
                        imei = f"pc_{hwnd}"
                        pc_device = {
                            "address": "",
                            "imei": imei,
                            "device": "windows",
                            "model": "",
                            "nick": title,
                            "width": width,
                            "height": height,
                            "hwnd": title,
                            "capture": "windows",
                            "connected": True,
                            "full_path": full_path,
                            "real_hwnd": hwnd,
                            "exe": exe_name,
                            "resolution": f"{width}x{height}",
                        }
                        pc_devices[imei] = pc_device
                self._replace_pc_devices(pc_devices)
                return None
            name, hwnd, full_path, x, y, width, height, hwnds = manager.find_hwnd(
                self.windows_capture_config.get("title"),
                self.windows_capture_config.get("exe") or self.config.get("selected_exe"),
                0,
                0,
                player_id=-1,
                class_name=self.windows_capture_config.get("hwnd_class"),
                selected_hwnd=self.config.get("selected_hwnd"),
                top_hwnd_class=self.windows_capture_config.get("top_hwnd_class"),
            )
            exe_list = self.windows_capture_config.get("exe") or self.config.get("selected_exe")
            if isinstance(exe_list, str):
                exe_list = [exe_list]
            nick = name or (exe_list[0] if exe_list else "PC")
            imei = f"pc_{hwnd}" if hwnd else "pc"
            pc_device = {
                "address": "",
                "imei": imei,
                "device": "windows",
                "model": "",
                "nick": nick,
                "width": width,
                "height": height,
                "hwnd": nick,
                "capture": "windows",
                "connected": bool(hwnd),
                "full_path": full_path or self.config.get("pc_full_path"),
                "real_hwnd": hwnd,
                "exe": exe_list,
            }
            manager.logger.info(f"update_pc_device pc_device: {pc_device}")
            if full_path and full_path != self.config.get("pc_full_path"):
                manager.logger.info(f"start update_pc_device pc_full_path {full_path}")
                self.config["pc_full_path"] = full_path
            if width != 0:
                pc_device["resolution"] = f"{width}x{height}"
            self._report_child_session_window(pc_device)
            self._replace_pc_devices({imei: pc_device})
            return imei

    def do_update_window_size(self):
        if self.device_manager and getattr(self.device_manager, "capture_method", None):
            from ok.device.capture_methods.browser import BrowserCaptureMethod

            if isinstance(self.device_manager.capture_method, BrowserCaptureMethod):
                return
        try:
            changed = False
            exists = False
            visible, x, y = (self.visible, self.x, self.y)
            window_width, window_height = (self.window_width, self.window_height)
            client_width, client_height = (self.client_width, self.client_height)
            width, height, scaling = (self.width, self.height, self.scaling)
            (
                name,
                find_hwnd_res,
                exe_full_path,
                real_x_offset,
                real_y_offset,
                real_width,
                real_height,
                hwnds,
            ) = hwnd_window.find_hwnd(
                self.title,
                self.exe_names or self.device_manager.config.get("selected_exe"),
                self.frame_width,
                self.frame_height,
                player_id=self.player_id,
                class_name=self.hwnd_class,
                selected_hwnd=self.device_manager.config.get("selected_hwnd"),
                top_hwnd_class=self.top_hwnd_class,
                last_hwnd=self.hwnd,
            )
            if find_hwnd_res and self.hwnd != find_hwnd_res:
                old_hwnd = self.hwnd
                self.hwnd = find_hwnd_res
                self.exe_full_path = exe_full_path
                self._hwnd_title = ""
                hwnd_window.logger.info(
                    f"do_update_window_size hwnd changed from {old_hwnd} to {self.hwnd} "
                    f"top {(hwnds[0][0] if hwnds else self.hwnd)} {self.exe_full_path} "
                    f"{hwnd_window.win32gui.GetClassName(self.hwnd)} "
                    f"real:{real_x_offset},{real_y_offset},{real_width},{real_height}"
                )
                changed = True
            if find_hwnd_res:
                self.hwnds = hwnds
                self.real_x_offset = real_x_offset
                self.real_y_offset = real_y_offset
                self.real_width = real_width
                self.real_height = real_height
                top_hwnd_info = self._top_hwnd_info(hwnds)
                self.top_hwnd = top_hwnd_info[0] if top_hwnd_info else self.hwnd
                self.top_offset_x = 0
                self.top_offset_y = 0
                if top_hwnd_info:
                    bg_hwnd_info = next((w for w in hwnds if w[0] == self.hwnd), None)
                    if bg_hwnd_info:
                        self.top_offset_x = top_hwnd_info[4] - bg_hwnd_info[4]
                        self.top_offset_y = top_hwnd_info[5] - bg_hwnd_info[5]
            exists = bool(self.hwnd)
            if self.hwnd:
                exists = hwnd_window.win32gui.IsWindow(self.hwnd)
                if exists:
                    visible = self.is_foreground()
                    x, y, window_width, window_height, width, height, scaling = (
                        hwnd_window.get_window_bounds(self.hwnd)
                    )
                    client_width, client_height = (width, height)
                    if self.frame_aspect_ratio != 0 and height != 0:
                        window_ratio = width / height
                        if window_ratio < self.frame_aspect_ratio:
                            cropped_window_height = int(width / self.frame_aspect_ratio)
                            height = cropped_window_height
                    pos_valid = hwnd_window.check_pos(x, y, width, height, self.monitors_bounds)
                    if (
                        isinstance(
                            self.device_manager.capture_method, hwnd_window.BaseWindowsCaptureMethod
                        )
                        and (not pos_valid)
                        and (pos_valid != self.pos_valid)
                        and (self.device_manager.executor is not None)
                    ):
                        if self.device_manager.executor.pause():
                            hwnd_window.logger.error(
                                f"og.executor.pause pos_invalid: {(x, y, width, height)}"
                            )
                            hwnd_window.communicate.notification.emit(
                                "Paused because game window is minimized or out of screen!",
                                None,
                                True,
                                True,
                                "start",
                                None,
                                None,
                            )
                    if pos_valid != self.pos_valid:
                        self.pos_valid = pos_valid
                else:
                    if (
                        self.global_config.get_config("Basic Options").get(
                            "Exit App when Game Exits"
                        )
                        and self.device_manager.executor is not None
                        and self.device_manager.executor.pause()
                    ):
                        hwnd_window.alert_info("Auto exit because game exited", True)
                        hwnd_window.communicate.quit.emit()
                    else:
                        hwnd_window.communicate.notification.emit(
                            "Game Exited", None, True, True, None, None, None
                        )
                    self.hwnd = 0
                    visible = False
                if visible != self.visible:
                    self.visible = visible
                    for visible_monitor in self.visible_monitors:
                        visible_monitor.on_visible(visible)
                    changed = True
                if changed or hwnd_window.time.time() - self.last_mute_check > 2:
                    self.handle_mute()
                    self.last_mute_check = hwnd_window.time.time()
                if (
                    window_width != self.window_width
                    or window_height != self.window_height
                    or client_width != self.client_width
                    or (client_height != self.client_height)
                    or (x != self.x)
                    or (y != self.y)
                    or (width != self.width)
                    or (height != self.height)
                    or (scaling != self.scaling)
                ) and (x >= -1 and y >= -1 or self.visible):
                    self.x, self.y = (x, y)
                    self.window_width, self.window_height = (window_width, window_height)
                    self.client_width, self.client_height = (client_width, client_height)
                    self.width, self.height, self.scaling = (width, height, scaling)
                    changed = True
                if self.exists != exists:
                    self.exists = exists
                    changed = True
                if changed:
                    device = self.device_manager.get_preferred_device()
                    if device:
                        hwnd_window.logger.info(f"hwnd changed,connected:{self.exists}")
                        device["connected"] = self.exists
                        device["width"] = width
                        device["height"] = height
                        device["resolution"] = f"{width}x{height}"
                        hwnd_window.communicate.adb_devices.emit(True)
                    hwnd_window.logger.info(
                        f"do_update_window_size changed,visible:{self.visible},"
                        f"exists:{self.exists} x:{self.x} y:{self.y} "
                        f"window:{self.width}x{self.height} "
                        f"self.window:{self.window_width}x{self.window_height} "
                        f"real:{self.real_width}x{self.real_height}"
                    )
                    capture_x, capture_y = self.get_capture_origin()
                    hwnd_window.communicate.window.emit(
                        self.visible,
                        capture_x,
                        capture_y,
                        self.window_width,
                        self.window_height,
                        self.width,
                        self.height,
                        self.scaling,
                    )
        except Exception as e:
            hwnd_window.logger.error("do_update_window_size exception", e)

    def connected(self):
        return (
            self._hwnd_window is not None
            and self._hwnd_window.exists
            and bool(self._hwnd_window.hwnd)
        )

    def clean_up_bitblt(context):
        bitblt_utils.try_delete_dc(context.dc_object)
        bitblt_utils.try_delete_dc(context.compatible_dc)
        if context.window_dc and context.last_hwnd:
            try:
                bitblt_utils.win32gui.ReleaseDC(context.last_hwnd, context.window_dc)
            except Exception:
                pass
        if context.bitmap:
            try:
                bitblt_utils.win32gui.DeleteObject(context.bitmap.GetHandle())
            except Exception:
                pass
        context.window_dc = None
        context.dc_object = None
        context.compatible_dc = None
        context.bitmap = None
        context.last_hwnd = 0
        context.last_width = 0
        context.last_height = 0

    def capture_by_bitblt(context, hwnd, width, height, x, y, render_full_content):
        if not hwnd or width <= 0 or height <= 0:
            bitblt_utils.logger.error(
                f"capture_by_bitblt invalid params: hwnd={hwnd}, w={width}, h={height}"
            )
            return None
        try:
            if (
                context.last_hwnd != hwnd
                or context.last_height != height
                or context.last_width != width
            ):
                if context.last_hwnd:
                    bitblt_utils.clean_up_bitblt(context)
                context.last_hwnd = hwnd
                context.window_dc = bitblt_utils.win32gui.GetWindowDC(hwnd)
                context.dc_object = bitblt_utils.win32ui.CreateDCFromHandle(context.window_dc)
                context.compatible_dc = context.dc_object.CreateCompatibleDC()
                context.bitmap = bitblt_utils.win32ui.CreateBitmap()
                context.bitmap.CreateCompatibleBitmap(context.dc_object, width, height)
                context.last_width = width
                context.last_height = height
            if render_full_content:
                bitblt_utils.ctypes.windll.user32.PrintWindow(
                    hwnd, context.dc_object.GetSafeHdc(), bitblt_utils.PW_RENDERFULLCONTENT
                )
            context.compatible_dc.SelectObject(context.bitmap)
            context.compatible_dc.BitBlt(
                (0, 0), (width, height), context.dc_object, (x, y), bitblt_utils.win32con.SRCCOPY
            )
            image = bitblt_utils.np.frombuffer(
                context.bitmap.GetBitmapBits(True), dtype=bitblt_utils.np.uint8
            )
        except Exception as e:
            bitblt_utils.logger.error(f"capture_by_bitblt exception: {e}")
            bitblt_utils.clean_up_bitblt(context)
            return None
        image.shape = (height, width, bitblt_utils.BGRA_CHANNEL_COUNT)
        return image

    def exists(self):
        return self.capture.connected() and bool(self.capture.hwnd)

    return {
        "find_hwnd": find_hwnd,
        "update_pc_device": update_pc_device,
        "do_update_window_size": do_update_window_size,
        "connected": connected,
        "clean_up_bitblt": clean_up_bitblt,
        "capture_by_bitblt": capture_by_bitblt,
        "exists": property(exists),
    }


def _resolve_ok_script_version() -> str | None:
    spec = util.find_spec("ok")
    if spec is not None and spec.origin:
        marker = Path(spec.origin).parent / OK_SCRIPT_VERSION_FILE
        try:
            # PyAppify bundles the package without distribution metadata.
            return marker.read_text("utf-8").strip()
        except FileNotFoundError:
            pass
    try:
        return metadata.version("ok-script")
    except metadata.PackageNotFoundError:
        return None


def enable_signed_hwnd_compat() -> None:
    if os.name != "nt" or _resolve_ok_script_version() != _SUPPORTED_VERSION:
        return

    def fail(target):
        raise RuntimeError(
            f"ok-script {_SUPPORTED_VERSION}: invalid signed HWND patch target {target}"
        )

    module_names = (
        "ok.util.window",
        "ok.device.DeviceManager",
        "ok.device.capture_methods.hwnd_window",
        "ok.device.capture_methods.base",
        "ok.device.capture_methods.bitblt_utils",
        "ok.device.capture_methods.browser",
        "ok.device.capture_methods.bitblt",
        "ok.device.capture_methods.windows_graphics",
        "ok.device.capture_methods",
        "ok.device.capture",
    )
    modules = {}
    for name in module_names:
        try:
            modules[name] = import_module(name)
        except ImportError as exc:
            raise RuntimeError(
                f"ok-script {_SUPPORTED_VERSION}: missing signed HWND patch target {name}"
            ) from exc
    window = modules["ok.util.window"]
    if getattr(window, _PATCH_MARKER, False):
        return

    bindings = {
        "find_hwnd": module_names[:3] + ("ok.device.capture_methods.browser",),
        "capture_by_bitblt": (
            "ok.device.capture_methods.bitblt_utils",
            "ok.device.capture_methods.bitblt",
            "ok.device.capture_methods",
            "ok.device.capture",
        ),
        "clean_up_bitblt": (
            "ok.device.capture_methods.bitblt_utils",
            "ok.device.capture_methods.bitblt",
            "ok.device.capture_methods.windows_graphics",
            "ok.device.capture_methods",
            "ok.device.capture",
        ),
    }
    targets = []
    for attribute, names in bindings.items():
        original = getattr(modules[names[0]], attribute, None)
        if not isinstance(original, FunctionType):
            fail(f"{names[0]}.{attribute}")
        for name in names:
            if getattr(modules[name], attribute, None) is not original:
                fail(f"{name}.{attribute}")
            targets.append((modules[name], attribute))

    for module, class_name, attribute in (
        ("ok.device.DeviceManager", "DeviceManager", "update_pc_device"),
        ("ok.device.capture_methods.hwnd_window", "HwndWindow", "do_update_window_size"),
        ("ok.device.capture_methods.base", "BaseWindowsCaptureMethod", "connected"),
        ("ok.device.capture_methods.browser", "BrowserWindowAdapter", "exists"),
    ):
        cls = getattr(modules[module], class_name, None)
        if not isinstance(cls, type):
            fail(f"{module}.{class_name}")
        descriptor = vars(cls).get(attribute)
        expected = property if attribute == "exists" else FunctionType
        if not isinstance(descriptor, expected) or (
            isinstance(descriptor, property) and not isinstance(descriptor.fget, FunctionType)
        ):
            fail(f"{module}.{class_name}.{attribute}")
        targets.append((cls, attribute))

    replacements = _replacements(
        window,
        modules["ok.device.DeviceManager"],
        modules["ok.device.capture_methods.hwnd_window"],
        modules["ok.device.capture_methods.bitblt_utils"],
    )
    # Resolve and validate every consumer before mutating any binding.
    for owner, attribute in targets:
        setattr(owner, attribute, replacements[attribute])
    setattr(window, _PATCH_MARKER, True)
