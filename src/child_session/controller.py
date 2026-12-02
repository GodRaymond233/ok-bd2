"""Electron-facing setup and lifecycle of the experimental child session."""

import atexit
import logging
import os
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from ok.child_session import host, protocol, win_api
from ok.util.config import Config

from src.child_session.agent import private_json
from src.child_session.compat import BD2AgentClient
from src.child_session.paradesk import ParaDeskViewer
from src.child_session.scheduled_agent import launch_agent_in_session

logger = logging.getLogger(__name__)

AGENT_STARTUP_GRACE = 3
AGENT_READY_TIMEOUT = 25
SESSION_OCCUPIED = "分身桌面已被占用，请先在 ParaDesk 关闭分身桌面"


class ChildSessionController:
    def __init__(self, manager):
        self.manager = manager
        self.project = str(Path.cwd())
        self.client = BD2AgentClient(self.project)
        self.settings = Config(
            "bd2_child_session", {"auto_open": False, "previous_capture": "windows"},
        )
        self.viewer = None
        self.lock = threading.RLock()
        atexit.register(self.close)

    @staticmethod
    def viewer_python():
        executable = Path(sys.executable)
        windowed = executable.with_name("pythonw.exe")
        return str(windowed if os.name == "nt" and windowed.is_file() else executable)

    def state(self):
        session = win_api.child_session_id()
        ready = session is not None and self.client.try_call("ping") is not None
        exit_code = self.viewer.poll() if self.viewer is not None else None
        return {
            "auto_open": self.auto_open,
            "enabled": win_api.is_enabled(),
            "selected": self.manager.config.get("capture") == "ChildSession",
            "ready": ready,
            "viewer": self.viewer is not None and exit_code is None,
            "session": session,
            "occupied": session is not None and not ready and (
                self.viewer is None or exit_code is not None
            ),
            "connection_failed": exit_code is not None and exit_code != 0,
            "resolution": [1920, 1080],
        }

    @property
    def auto_open(self):
        return self.settings.get("auto_open", False)

    def set_auto_open(self, enabled):
        with self.lock:
            capture = self.manager.config.get("capture")
            if enabled and not self.auto_open and capture and capture != "ChildSession":
                self.settings["previous_capture"] = capture
            if not enabled and self.auto_open and capture == "ChildSession":
                self.manager.set_capture(self.settings["previous_capture"])
            self.settings["auto_open"] = enabled
        return self.state()

    def prepare_start(self, cancel, status, timeout=120):
        """Open the viewer once, then wait for Windows login and the BD2 agent."""
        deadline = monotonic() + timeout
        if cancel.is_set():
            return False
        if not win_api.is_enabled():
            status("请完成 Windows 管理员授权以开启子会话", timeout)
            self.enable()
            while not win_api.is_enabled():
                if cancel.wait(.25):
                    return False
                if monotonic() >= deadline:
                    raise RuntimeError("等待 Windows 子会话授权超时")

        opened = False
        ready = False
        try:
            with ExitStack() as agent_launch:
                if self.viewer is None or self.viewer.poll() is not None:
                    if cancel.is_set():
                        return False
                    self.connect(view_only=False, select_capture=False)
                    opened = True
                status(
                    "正在连接 ParaDesk，分身就绪后会自动启动游戏",
                    max(1, int(deadline - monotonic())),
                )
                login_at = None
                fallback_attempted = False
                while not cancel.is_set():
                    viewer = self.viewer
                    exit_code = viewer.poll() if viewer is not None else 0
                    if exit_code:
                        raise RuntimeError(f"ParaDesk 分身启动失败（退出码 {exit_code}）")
                    if exit_code is not None:
                        raise RuntimeError("子会话查看器已关闭，本次游戏启动已取消")
                    if viewer.connected:
                        if login_at is None:
                            if cancel.is_set():
                                return False
                            session = win_api.child_session_id()
                            if session is None:
                                raise RuntimeError("ParaDesk 登录后未找到 Windows 子会话")
                            login_at = monotonic()
                            viewer.compact_preview()
                            logger.info("ParaDesk 已登录分身会话 %s，等待 BD2 代理", session)
                            status("ParaDesk 已登录，正在等待 BD2 代理", AGENT_READY_TIMEOUT)
                            if cancel.is_set():
                                return False
                        if self.client.try_call("ping") is not None:
                            if cancel.is_set():
                                return False
                            self.manager.set_capture("ChildSession")
                            ready = True
                            return True
                        elapsed = monotonic() - login_at
                        if elapsed >= AGENT_READY_TIMEOUT:
                            raise RuntimeError("ParaDesk 已登录，但 BD2 代理未就绪，请查看日志")
                        if elapsed >= AGENT_STARTUP_GRACE and not fallback_attempted:
                            if cancel.is_set():
                                return False
                            fallback_attempted = True
                            try:
                                agent_launch.enter_context(
                                    launch_agent_in_session(
                                        self.project, self.viewer_python(), session,
                                    )
                                )
                            except RuntimeError as error:
                                logger.warning("BD2 代理补启动失败：%s", error)
                    elif monotonic() >= deadline:
                        raise RuntimeError("等待 ParaDesk 登录超时，请检查 Windows 登录")
                    cancel.wait(.25)
                return False
        finally:
            if opened and not ready:
                self.disconnect()

    def enable(self):
        if win_api.is_enabled():
            return self.state()
        import ctypes

        arguments = subprocess.list2cmdline(["-m", "src.child_session.viewer", "--enable"])
        result = ctypes.windll.shell32.ShellExecuteW(
            None, "runas", self.viewer_python(), arguments, self.project, 0
        )
        if result <= 32:
            raise ValueError("未能开启子会话，请完成 Windows 管理员授权")
        return self.state()

    def connect(self, view_only=True, *, select_capture=True):
        with self.lock:
            if not win_api.is_enabled():
                raise ValueError("请先开启 Windows 子会话并完成管理员授权")
            if win_api.in_child_session()[0]:
                raise ValueError("请从宿主 Windows 桌面启动 ok-bd2")
            if self.viewer is not None and self.viewer.poll() is None:
                raise ValueError("子会话查看器已经打开，请在该窗口中继续")
            session = win_api.child_session_id()
            if session is not None and self.client.try_call("ping") is None:
                raise ValueError(SESSION_OCCUPIED)
            device = self.manager.get_preferred_device()
            if not device or device.get("device") != "windows":
                raise ValueError("请先选择 PC 游戏设备")
            path = self.manager.get_exe_path(device)
            if not path or not Path(path).is_file():
                raise ValueError("请先配置正确的 BD2 Starter 位置")
            path = str(Path(path).resolve())
            data = {
                "window": host.window_spec(self.manager.windows_capture_config),
                "close_apps": [], "elevate": False,
                "bd2_launch": {"path": path, "cwd": os.path.dirname(path)},
            }
            private_json(protocol.config_file(self.project), data)
            host.agent_script = lambda: str(Path(__file__).with_name("agent.py"))
            host.install_autostart(self.project)
            try:
                self.viewer = ParaDeskViewer(
                    self.project, view_only=view_only, expected_session=session,
                )
            except Exception:
                host.remove_autostart(self.project)
                raise
            if select_capture:
                self.manager.set_capture("ChildSession")
            return self.state()

    def disconnect(self):
        with self.lock:
            viewer = self.viewer
            self.viewer = None
            try:
                if viewer is not None:
                    viewer.stop_waiting()
                    session = win_api.child_session_id()
                    if session is not None and self.client.try_call("ping") is not None:
                        if win_api.child_session_id() == session:
                            viewer.run("--detach")
            finally:
                host.remove_autostart(self.project)

    def logoff(self):
        with self.lock:
            session = win_api.child_session_id()
            if session is not None:
                if self.client.try_call("ping") is None:
                    raise ValueError(SESSION_OCCUPIED)
                if win_api.child_session_id() != session or not win_api.logoff(session, wait=False):
                    raise RuntimeError("子会话已变化或注销失败")
            self.disconnect()
            self.client.close()
            self.manager.set_capture("windows")
            return self.state()

    def close(self):
        self.disconnect()
        self.client.close()
