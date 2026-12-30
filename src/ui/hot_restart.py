"""Hot restart the client without signing out the child session and its games."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

from ok import Logger, og
from ok.core.events import communicate
from ok.ui.qt.kit import Button, show_toast
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QLayout

logger = Logger.get_logger(__name__)

BUTTON_TEXT = "热重启"
BUTTON_TOOLTIP = "重新加载代码并重启客户端，保留子会话与游戏"
MENU_TEXT = "热重启（保留子会话）"
BUSY_MESSAGE = "请先停止当前任务、启动或问题报告，再进行热重启。"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_relaunch_lock = threading.Lock()
_relaunch_started = False
_relaunch_completed = False


def install_exit_watchdog_guard() -> None:
    """Let the hot-restart fallback own termination while ok-script exits."""
    from ok.util import process as ok_process

    current = getattr(ok_process, "start_exit_watchdog", None)
    if getattr(current, "_bd2_hot_restart_guard", False) is True:
        return
    original = current

    def guarded_start_exit_watchdog(*args, **kwargs):
        if getattr(getattr(og, "app", None), "bd2_hot_restart", False):
            logger.info("hot restart: skipping generic exit watchdog")
            return None
        if original is not None:
            return original(*args, **kwargs)
        return None

    guarded_start_exit_watchdog._bd2_hot_restart_guard = True
    guarded_start_exit_watchdog._bd2_original = original
    ok_process.start_exit_watchdog = guarded_start_exit_watchdog


def install_close_handler(main_window_cls) -> None:
    """Finish closing a tray window when the pinned runtime only accepts the event."""
    original = getattr(main_window_cls, "closeEvent", None)
    if not callable(original) or getattr(original, "_bd2_hot_restart_close", False) is True:
        return

    def close_event(window, event):
        if getattr(getattr(window, "app", None), "bd2_hot_restart", False):
            tray = getattr(window, "tray", None)
            if tray is not None:
                try:
                    tray.hide()
                except Exception as error:
                    logger.warning(f"hot restart: hide tray on close failed: {error}")
            event.accept()
            instance = QApplication.instance()
            if instance is not None:
                instance.exit(0)
            return
        return original(window, event)

    close_event._bd2_hot_restart_close = True
    close_event._bd2_original = original
    main_window_cls.closeEvent = close_event


def build_relaunch_command(executable=None, argv=None) -> list[str]:
    """Build the command that starts a fresh client with the current arguments.

    @param executable Optional interpreter or launcher path (defaults to ``sys.executable``).
    @param argv Optional argument list (defaults to ``sys.argv``); empty falls back to main.py.
    @returns The relaunch command as a list of strings.
    """
    executable = str(executable or sys.executable)
    arguments = list(sys.argv if argv is None else argv)
    if not arguments:
        arguments = [str(PROJECT_ROOT / "main.py")]
    else:
        entry = Path(arguments[0])
        candidate = PROJECT_ROOT / entry
        if not entry.is_absolute() and candidate.is_file():
            arguments[0] = str(candidate.resolve())
    return [executable, *arguments]


def spawn_relaunch(command=None, cwd=None):
    """Start the replacement client without waiting for it to exit.

    @param command Optional command list (defaults to :func:`build_relaunch_command`).
    @param cwd Optional working directory (defaults to the project root).
    @returns The spawned ``subprocess.Popen`` process.
    """
    command = list(command) if command else build_relaunch_command()
    cwd = PROJECT_ROOT if cwd is None else Path(cwd)
    creationflags = 0
    if os.name == "nt":
        # A new process group survives the console group of the exiting client;
        # CREATE_NO_WINDOW keeps console interpreters windowless like pythonw.exe.
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        close_fds=True,
        creationflags=creationflags,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.info(f"hot restart: spawned pid={getattr(process, 'pid', None)}")
    return process


def finish_hot_restart(
    *, executor=None, wait_timeout=5.0, release_lock=None, relaunch=None,
) -> bool:
    """Release the instance lock and spawn the replacement client exactly once."""
    global _relaunch_started, _relaunch_completed
    with _relaunch_lock:
        if _relaunch_started:
            return False
        _relaunch_started = True
    worker = getattr(executor, "thread", None)
    if worker is not None:
        worker.join(timeout=wait_timeout)
        if worker.is_alive():
            logger.warning("热重启超时，等待旧进程退出后请手动启动。")
            return False
    if release_lock is None:
        from src.executor_guard import release_executor_lock as release_lock
    release_lock()
    if relaunch is None:
        spawn_relaunch(cwd=PROJECT_ROOT)
    else:
        relaunch()
    _relaunch_completed = True
    return True


def arm_hot_restart_fallback(*, grace_period=10.0, force_exit=os._exit):
    """Bound shutdown even if joining the worker or creating a process hangs."""
    timer = threading.Timer(grace_period, lambda: force_exit(0 if _relaunch_completed else 12))
    timer.daemon = True
    timer.start()
    return timer


def request_hot_restart(window=None) -> bool:
    """Quit the client while keeping the child session alive so it relaunches.

    @param window Optional main window whose child-session view should disconnect.
    @returns True when shutdown was requested, False when a task blocks it.
    """
    app = getattr(og, "app", None)
    if app is None or getattr(app, "bd2_hot_restart", False) or not og.config.get("debug"):
        return False
    executor = getattr(og, "executor", None)
    controller = getattr(app, "start_controller", None)
    if (getattr(controller, "starting", False)
            or getattr(app, "diagnostic_pause", False)
            or getattr(app, "bd2_config_restore", None)
            or getattr(executor, "current_task", None) is not None
            or getattr(executor, "current_job", None)
            or getattr(executor, "exclusive_owner", None)
            or any(getattr(task, "enabled", False) or getattr(task, "running", False)
                   or getattr(task, "_start_after_login", False)
                   for task in (getattr(executor, "onetime_tasks", None) or ()))):
        parent = window if window is not None else getattr(og, "main_window", None)
        try:
            show_toast(parent, BUSY_MESSAGE, BUTTON_TEXT, tone="warning")
        except Exception:
            logger.warning(BUSY_MESSAGE)
        return False

    arm_hot_restart_fallback()
    app.bd2_hot_restart = True
    device_manager = getattr(og, "device_manager", None)
    if device_manager is not None:
        device_manager._child_session_ended = True
    try:
        tab = getattr(window, "child_session_tab", None)
        view = getattr(tab, "view", None)
        disconnect = getattr(view, "disconnect_session", None)
        if callable(disconnect):
            disconnect()
    except Exception as error:
        logger.warning(f"hot restart: disconnect child session view failed: {error}")
    if device_manager is not None:
        try:
            client = getattr(device_manager, "_child_session_client", None)
            close = getattr(client, "close", None)
            if callable(close):
                close()
        except Exception as error:
            logger.warning(f"hot restart: close child session client failed: {error}")
    target_window = window if window is not None else getattr(og, "main_window", None)
    tray = getattr(target_window, "tray", None)
    if tray is not None:
        try:
            tray.hide()
        except Exception as error:
            logger.warning(f"hot restart: hide tray failed: {error}")
    pause = getattr(executor, "pause", None)
    if callable(pause):
        pause()
    request_destroy = getattr(executor, "request_destroy", None)
    if callable(request_destroy):
        request_destroy()
    communicate.quit.emit()
    app_inst = QApplication.instance()
    if app_inst is not None:
        QTimer.singleShot(0, app_inst.exit)
    return True


def _header_layout(page, widget):
    layout_method = getattr(page, "layout", None)
    root = layout_method() if callable(layout_method) else None
    if root is None or widget is None:
        return None
    find_children = getattr(root, "findChildren", None)
    layouts = [root]
    if callable(find_children):
        layouts.extend(find_children(QLayout))
    for layout in layouts:
        index_of = getattr(layout, "indexOf", None)
        if callable(index_of) and index_of(widget) >= 0:
            return layout
    return None


def _add_diagnosis_button(window):
    page = getattr(window, "diagnosis_page", None)
    if page is None or getattr(page, "hot_restart_button", None) is not None:
        return
    button = Button(BUTTON_TEXT, "refresh", "secondary")
    button.setToolTip(BUTTON_TOOLTIP)
    button.clicked.connect(lambda _checked=False: request_hot_restart(window))
    header = _header_layout(page, getattr(page, "dump_button", None))
    if header is not None:
        header.insertWidget(header.indexOf(page.dump_button), button)
    else:
        layout_method = getattr(page, "layout", None)
        layout = layout_method() if callable(layout_method) else None
        if layout is not None:
            layout.addWidget(button)
    page.hot_restart_button = button


def _add_tray_action(window):
    tray = getattr(window, "tray", None)
    context_menu = getattr(tray, "contextMenu", None)
    menu = context_menu() if callable(context_menu) else None
    if menu is None:
        return
    actions_method = getattr(menu, "actions", None)
    actions = list(actions_method()) if callable(actions_method) else []
    if any("热重启" in action.text() for action in actions):
        return
    action = QAction(MENU_TEXT)
    action.triggered.connect(lambda _checked=False: request_hot_restart(window))
    if actions:
        menu.insertAction(actions[-1], action)
    else:
        menu.addAction(action)
    window.hot_restart_action = action


def install_hot_restart(window):
    """Attach the hot-restart button and tray action to ``window`` (idempotent).

    @param window Main window exposing ``diagnosis_page`` and ``tray``.
    @returns None.
    """
    if window is None or getattr(window, "_hot_restart_installed", False) is True:
        return
    install_exit_watchdog_guard()
    install_close_handler(type(window))
    _add_diagnosis_button(window)
    _add_tray_action(window)
    window._hot_restart_installed = True
