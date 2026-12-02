"""Start the installed ParaDesk viewer through its documented CLI."""

import logging
import os
import shutil
import subprocess
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from ok.child_session import win_api

logger = logging.getLogger(__name__)


class ParaDeskViewer:
    def __init__(self, project, *, view_only, expected_session):
        self.executable = self.find_executable(project)
        self.view_only = view_only
        self.connected = False
        self.exit_code = None
        self.lock = Lock()
        status = self.run("--status")
        if status == 3:
            subprocess.Popen([self.executable, "--minimized"], cwd=self.executable.parent)
            deadline = monotonic() + 5
            while status == 3 and monotonic() < deadline:
                sleep(.25)
                status = self.run("--status")
        if status != 0:
            raise RuntimeError(f"ParaDesk 未就绪（退出码 {status}），请打开 ParaDesk 检查配置")
        if win_api.child_session_id() != expected_session:
            raise RuntimeError("分身桌面状态已变化，本次启动已取消")
        self.start = subprocess.Popen(
            [self.executable, "--start", "--wait", "--json"],
            cwd=self.executable.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    @staticmethod
    def find_executable(project):
        configured = os.environ.get("OK_BD2_PARADESK_PATH")
        bundled = Path(project) / "paradesk_bundle" / "ParaDesk.exe"
        path = Path(configured) if configured else bundled
        if not configured and not bundled.is_file():
            path = Path(shutil.which("ParaDesk.exe") or bundled)
        if not path.is_file():
            raise ValueError("未找到 ParaDesk.exe，请安装 ParaDesk 或设置 OK_BD2_PARADESK_PATH")
        return path.resolve()

    def run(self, *args):
        try:
            return subprocess.run(
                [self.executable, *args, "--json"], cwd=self.executable.parent,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False,
            ).returncode
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("等待 ParaDesk 命令响应超时") from error

    def poll(self):
        with self.lock:
            if self.exit_code is not None:
                return self.exit_code
            if self.connected:
                return None if win_api.child_session_id() is not None else 0
            result = self.start.poll()
            if result == 0:
                try:
                    result = self.run("--view-only", "on" if self.view_only else "off")
                    if result == 0:
                        self.run("--topmost", "off")
                except (OSError, RuntimeError):
                    result = 1
                if result == 0:
                    self.connected = True
                    return None
            self.exit_code = result
            return result

    def compact_preview(self):
        try:
            result = self.run("--compact-preview")
        except (OSError, RuntimeError) as error:
            logger.warning("无法缩小 ParaDesk 预览：%s", error)
        else:
            if result != 0:
                logger.warning("无法缩小 ParaDesk 预览（退出码 %s）", result)

    def stop_waiting(self):
        if self.start.poll() is None:
            self.start.terminate()
            self.start.wait(timeout=5)
