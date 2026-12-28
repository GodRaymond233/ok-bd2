"""Keep side-effecting child-session requests from being replayed after dispatch."""

import os
from functools import wraps

from ok.child_session import protocol
from ok.child_session.client import AgentClient
from ok.task.exceptions import TaskDisabledException

READ_ONLY = frozenset({"ping", "window_info", "top_windows", "frame"})
MOUSE_ACTIONS = frozenset({
    "click", "mouse_down", "mouse_up", "move", "move_relative", "scroll", "swipe",
})
TRANSPORT_ERRORS = (OSError, ValueError)
TASK_CREATE_OR_UPDATE = 6
TASK_LOGON_INTERACTIVE_TOKEN = 3
TASK_TRIGGER_LOGON = 9
TASK_ACTION_EXEC = 0
TASK_INSTANCES_PARALLEL = 0


class ChildSessionDeliveryUnknown(RuntimeError):
    """The remote action may already have run."""


class ChildSessionInputStopped(TaskDisabledException):
    """Uncertain input stops the enclosing task and its batch run."""


class ChildSessionClickBlocked(ChildSessionInputStopped):
    """Agent Input.click refused the target before pressing the mouse."""


def request_once(self, cmd, **kwargs):
    failure = ChildSessionInputStopped if cmd in MOUSE_ACTIONS else ChildSessionDeliveryUnknown
    with self._lock:
        for attempt in range(2):
            dispatched = False
            try:
                self._connect()
                # sendall may fail after the peer has received the request.
                dispatched = True
                protocol.send_message(self._sock, dict(kwargs, cmd=cmd))
                reply, payload = protocol.read_message(self._reader)
                if not isinstance(reply, dict):
                    raise ValueError("无效的子会话回复")
                if (cmd not in READ_ONLY and not reply.get("error") and "ok" not in reply
                        and not (cmd == "close_windows" and "closed" in reply)):
                    raise ValueError("子会话回复缺少操作结果")
                break
            except TRANSPORT_ERRORS as error:
                self.close()
                self.last_error = str(error)
                if dispatched and cmd not in READ_ONLY:
                    raise failure(
                        f"子会话操作 {cmd} 投递结果未知，请核对游戏画面后再操作。"
                    ) from error
                if attempt:
                    raise protocol.AgentError(f"子会话请求 {cmd} 失败：{error}") from error

        if reply.get("error"):
            self.last_error = reply["error"]
            if cmd == "click" and str(self.last_error).startswith(
                "game window is not in front (foreground: "
            ):
                raise ChildSessionClickBlocked(self.last_error)
            # The agent can report a failure after changing state. In particular,
            # the framework's interaction methods swallow AgentError.
            if cmd not in READ_ONLY:
                raise failure(f"子会话操作 {cmd} 失败：{self.last_error}")
            raise protocol.AgentError(self.last_error)
        self.last_error = None
        return reply, payload


def enable_child_session_delivery_guard():
    from pathlib import Path

    from ok.child_session import host, win_api
    from ok.util.logger import Logger

    host.agent_script = lambda: str(Path(__file__).resolve().with_name("agent.py"))
    AgentClient.request = request_once

    if getattr(host.install_autostart, "_ok_bd2_logon_task", False):
        return

    logger = Logger.get_logger(__name__)
    original_pythonw = host._pythonw

    def canonical_pythonw():
        path = str(original_pythonw())
        # WScript.Shell stores the shortcut target with an upper-case drive letter.
        if len(path) > 1 and path[1] == ":" and path[0].islower():
            return path[0].upper() + path[1:]
        return path

    host._pythonw = canonical_pythonw
    original_install_autostart = host.install_autostart
    original_remove_autostart = host.remove_autostart
    original_is_autostart_installed = host.is_autostart_installed

    def current_user():
        user = os.environ.get("USERNAME", "")
        domain = os.environ.get("USERDOMAIN", "")
        return f"{domain}\\{user}" if domain else user

    def task_folder():
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()  # status refresh runs on a worker thread
        service = win32com.client.Dispatch("Schedule.Service")
        service.Connect()
        return service, service.GetFolder("\\")

    def install_logon_task(project):
        user = current_user()
        service, root = task_folder()
        definition = service.NewTask(0)
        principal = definition.Principal
        principal.UserId = user
        principal.LogonType = TASK_LOGON_INTERACTIVE_TOKEN
        principal.RunLevel = 1 if win_api.is_elevated() else 0
        settings = definition.Settings
        settings.MultipleInstances = TASK_INSTANCES_PARALLEL
        settings.DisallowStartIfOnBatteries = False
        settings.StopIfGoingOnBatteries = False
        settings.AllowDemandStart = True
        settings.Enabled = True
        settings.Hidden = True
        settings.ExecutionTimeLimit = "PT0S"
        trigger = definition.Triggers.Create(TASK_TRIGGER_LOGON)
        trigger.Enabled = True
        trigger.UserId = user
        action = definition.Actions.Create(TASK_ACTION_EXEC)
        action.Path = host._pythonw()
        action.Arguments = host.autostart_arguments(project)
        action.WorkingDirectory = project
        name = host.autostart_name(project)
        root.RegisterTaskDefinition(
            name, definition, TASK_CREATE_OR_UPDATE, user, None, TASK_LOGON_INTERACTIVE_TOKEN,
        )
        logger.info(f"child session agent logon task installed: {name}")

    def logon_task_installed(project):
        _, root = task_folder()
        try:
            task = root.GetTask(host.autostart_name(project))
        except Exception:
            return False
        if not task.Enabled:
            return False
        action = task.Definition.Actions.Item(1)
        return (
            action.Path == host._pythonw()
            and action.Arguments == host.autostart_arguments(project)
            and action.WorkingDirectory == project
        )

    @wraps(original_install_autostart)
    def install_autostart(project):
        original_install_autostart(project)
        try:
            install_logon_task(project)
        except Exception as error:
            logger.warning(f"cannot install child session agent logon task: {error}")

    @wraps(original_remove_autostart)
    def remove_autostart(project):
        removed_task = False
        try:
            _, root = task_folder()
            try:
                root.DeleteTask(host.autostart_name(project), 0)
                removed_task = True
            except Exception:
                pass
        except Exception as error:
            logger.warning(f"cannot remove child session agent logon task: {error}")
        return bool(original_remove_autostart(project) or removed_task)

    @wraps(original_is_autostart_installed)
    def is_autostart_installed(project):
        if not original_is_autostart_installed(project):
            return False
        try:
            return logon_task_installed(project)
        except Exception:
            return False

    for wrapper in (install_autostart, remove_autostart, is_autostart_installed):
        wrapper._ok_bd2_logon_task = True
    host.install_autostart = install_autostart
    host.remove_autostart = remove_autostart
    host.is_autostart_installed = is_autostart_installed
