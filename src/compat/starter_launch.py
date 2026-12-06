from __future__ import annotations

import importlib
import ntpath
import os
from functools import wraps
from pathlib import Path
from urllib.parse import urlsplit

from src.game_path import (
    LaunchClientError,
    default_launch_client,
    get_launch_game_id,
    get_launcher_exe_names,
)

_PATCH_MARKER = "_ok_bd2_starter_uri_enabled"
LAUNCH_MODE = "游戏启动方式"
LAUNCH_TARGET = "自定义游戏启动目标"
LAUNCH_CLIENT = "启动客户端版本"
SHOW_CLIENT_SWITCH = "在顶部栏显示客户端切换"
STARTER = "Neowiz Starter"
ATTACH = "仅连接已运行的游戏"
CUSTOM = "自定义启动目标"


def custom_launch_target(value):
    target = str(value).strip().strip('"')
    if urlsplit(target).scheme.lower() in {"browndust2", "googleplaygames"}:
        return target
    path = Path(target)
    if path.is_absolute() and path.suffix.lower() in {".exe", ".lnk", ".url"} and path.is_file():
        return str(path)
    raise ValueError("请选择已有的游戏程序、快捷方式或游戏启动协议")


def start_with_launch_mode(controller, module, original, *args, **kwargs):
    options = module.og.global_config.get_config("Basic Options")
    mode = options.get(LAUNCH_MODE, STARTER)
    if mode == STARTER:
        try:
            device = module.og.device_manager.get_preferred_device()
            if device and device.get("device") == "windows" and not device.get("connected"):
                choice = options.get(LAUNCH_CLIENT)
                get_launch_game_id(choice=choice if choice is not None else default_launch_client())
            return original(controller, *args, **kwargs)
        except LaunchClientError as error:
            module.communicate.starting_emulator.emit(True, str(error), 0)
            return False
    if mode not in (ATTACH, CUSTOM):
        raise ValueError("未知的游戏启动方式")
    device = module.og.device_manager.get_preferred_device()
    if device and device.get("device") != "windows":
        module.communicate.starting_emulator.emit(True, "请先选择 PC 游戏窗口", 0)
        return False
    manager = module.og.device_manager
    child_session = manager.uses_child_session()
    if child_session:
        client = manager.child_session_client()
        if client.try_call("ping") is None:
            module.communicate.child_session_connect.emit()
            module.communicate.starting_emulator.emit(False, None, int(controller.start_timeout))
            if not client.wait_until_reachable(
                controller.start_timeout, controller.exit_event, controller._cancelled,
            ):
                module.communicate.starting_emulator.emit(True, "请先在子会话页完成连接", 0)
                return False
        manager.do_refresh(True)
        window = manager.hwnd_window
        connected = bool(getattr(window, "is_child_session", False) and window.exists)
    else:
        connected = device and device.get("connected")
    if not connected:
        if mode == ATTACH:
            module.communicate.starting_emulator.emit(True, "请先打开游戏，再连接游戏窗口", 0)
            return False
        if not child_session and not module.is_admin():
            module.communicate.starting_emulator.emit(True, "请以管理员权限重新启动客户端", 0)
            module.communicate.restart_admin.emit()
            return False
        try:
            target = custom_launch_target(options.get(LAUNCH_TARGET, ""))
            if controller._cancel_requested.is_set():
                return False
            arguments = starter_launch_arguments(target)
            if child_session:
                client.call("launch", path=target, args=arguments or "")
            elif arguments:
                os.startfile(target, arguments=arguments)
            else:
                os.startfile(target)
        except (ValueError, OSError, RuntimeError) as error:
            module.communicate.starting_emulator.emit(True, f"启动游戏失败：{error}", 0)
            return False
        if not controller._wait_until_started_window_stable():
            return False
    ready = controller._wait_until_device_ready()
    if ready:
        module.communicate.starting_emulator.emit(True, None, 0)
    return ready


def current_launch_choice() -> str:
    from ok import og

    options = og.global_config.get_config("Basic Options") if og.global_config is not None else {}
    choice = options.get(LAUNCH_CLIENT)
    if choice is None:
        choice = default_launch_client()
        options[LAUNCH_CLIENT] = choice
    return choice


def starter_launch_uri() -> str:
    """The URI used by the official Brown Dust 2 desktop shortcut for the installed build."""
    return f"browndust2:games/{get_launch_game_id(choice=current_launch_choice())}?usn=0"


def child_starter_arguments():
    from ok import og

    # The framework launches the configured Starter through the child agent directly.
    if og.device_manager.uses_child_session():
        return f'"{starter_launch_uri()}"'
    return None


def starter_launch_arguments(game_cmd: object, arguments: str | None = None) -> str | None:
    """Add the URI used by the official Brown Dust 2 desktop shortcut."""
    command_path = str(game_cmd or "").strip().strip('"')
    launcher_names = {name.casefold() for name in get_launcher_exe_names()}
    if ntpath.basename(command_path).casefold() not in launcher_names:
        return arguments

    launch_uri = f'"{starter_launch_uri()}"'
    return f"{launch_uri} {arguments}" if arguments else launch_uri


def enable_starter_launch_uri() -> None:
    """Teach ok-script to pass the required URI to the Neowiz Starter."""
    start_controller = importlib.import_module("ok.core.start_controller")
    current_execute = start_controller.execute
    if getattr(current_execute, _PATCH_MARKER, False):
        return

    start_controller.execute = wrap_starter_execute(current_execute)
    original = start_controller.StartController.start_device

    @wraps(original)
    def start_device(controller, *args, **kwargs):
        return start_with_launch_mode(controller, start_controller, original, *args, **kwargs)

    start_controller.StartController.start_device = start_device


def wrap_starter_execute(current_execute):
    """Wrap ok-script's execute function without changing non-Starter launches."""

    @wraps(current_execute)
    def execute_with_starter_uri(game_cmd, arguments=None, start_method="start"):
        return current_execute(
            game_cmd,
            arguments=starter_launch_arguments(game_cmd, arguments),
            start_method=start_method,
        )

    setattr(execute_with_starter_uri, _PATCH_MARKER, True)
    return execute_with_starter_uri
