"""Hand installed version changes to a process that survives the Qt runtime."""

import os
import re
import shutil
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

from src.compat.backups import installed_base

STARTUP_UPDATE_CHECK = "启动时自动检查脚本更新"


def check_on_start(options, about_tab):
    if options.get(STARTUP_UPDATE_CHECK, True):
        about_tab.check_for_updates(automatic=True)


def launch_update(working, launcher, target, previous):
    from win32api import GetTempPath

    if not launcher or not Path(launcher).is_file():
        raise ValueError("未找到安装版启动器，请通过安装目录中的启动器打开客户端。")
    expected = installed_base(working).parents[2] / "ok-bd2.exe"
    if not expected.is_file() or not expected.samefile(launcher):
        raise ValueError("启动器与当前安装目录不一致，请从本安装的启动器打开客户端。")
    if not all(re.fullmatch(r"v?\d+\.\d+\.\d+(?:[-.](?:alpha|beta|rc)(?:\.\d+)?)?", value)
               for value in (target, previous)):
        raise ValueError("请选择一个有效的版本标签。")
    # PowerShell 5.1 validates the job against the Win32 temporary directory.
    folder = Path(tempfile.mkdtemp(prefix="ok-bd2-update-", dir=GetTempPath()))
    process = None
    try:
        helper = folder / "update.ps1"
        shutil.copyfile(Path(__file__).with_name("update.ps1"), helper)
        system32 = Path(os.environ["SystemRoot"]) / "System32"
        powershell = system32 / "WindowsPowerShell/v1.0/powershell.exe"
        process = subprocess.Popen(
            [str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(helper),
             "-Launcher", str(launcher), "-Working", str(working), "-Target", target,
             "-Previous", previous, "-ClientPid", str(os.getpid())],
            cwd=system32, creationflags=subprocess.CREATE_NO_WINDOW, close_fds=True,
        )
        ready = folder / "ready"
        deadline = time.monotonic() + 5
        while not ready.is_file():
            if process.poll() is not None:
                raise OSError(f"更新助手启动失败（退出码 {process.returncode}），请重试。")
            if time.monotonic() >= deadline:
                raise OSError("更新助手未确认就绪，请重试。")
            time.sleep(0.05)
    except Exception:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if folder.exists():
            shutil.rmtree(folder)
        raise


def bind_updater(window):
    # ok-script schedules this callback once after showing its first window.
    window._startup_update_check = partial(check_on_start, window.basic_global_config,
                                           window.about_tab)
    working = Path.cwd()
    card = window.about_tab.update_card
    if installed_base(working) is None or card is None:
        return
    from ok import og
    from ok.core.events import communicate

    def update_selected(checked=False):
        index = card.version_combo.currentIndex()
        if card._busy or not (0 <= index < len(card.versions)):
            return
        executor = og.executor
        if (og.app.start_controller.starting or getattr(og.app, "diagnostic_pause", False)
                or not executor.paused or executor.current_task
                or executor.exclusive_owner or executor.current_job
                or any(t.enabled or getattr(t, "_start_after_login", False)
                       for t in executor.onetime_tasks)):
            card._set_status("请先结束任务、启动或问题报告，并暂停执行器，再切换版本。", error=True)
            return
        target = str(card.versions[index]["version"])
        if card._direction(card.versions[index]) == 0:
            return
        try:
            launch_update(working, card.pyappify_module.find_pyappify_executable(), target,
                          card.current_version)
        except (OSError, ValueError) as error:
            card._show_error(str(error))
            return
        card._set_busy(True)
        communicate.quit.emit()

    # The button keeps its original bound slot, while the toast resolves it on demand.
    card.update_button.clicked.disconnect(card.update_to_selected_version)
    card.update_to_selected_version = update_selected
    card.update_button.clicked.connect(update_selected)
