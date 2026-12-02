"""Start the ordinary-permission BD2 agent in its Windows child session."""

import logging
import subprocess
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from ok.child_session import win_api

logger = logging.getLogger(__name__)

INTERACTIVE_TOKEN = 3
CREATE_TASK = 2
RUN_IN_SESSION_AS_SID = 0x4 | 0x8


@contextmanager
def launch_agent_in_session(project, python, session):
    import pythoncom
    import pywintypes
    import win32api
    import win32con
    import win32security
    from win32com.client import Dispatch

    def verify_session():
        if (not session or session == win_api.current_session_id()
                or session != win_api.child_session_id()):
            raise RuntimeError("子会话已变化，取消启动代理")

    verify_session()
    pythoncom.CoInitialize()
    service = folder = task = action = registered = None
    try:
        try:
            service = Dispatch("Schedule.Service")
            service.Connect()
            folder = service.GetFolder(chr(92))
            task = service.NewTask(0)
            token = win32security.OpenProcessToken(
                win32api.GetCurrentProcess(), win32con.TOKEN_QUERY,
            )
            try:
                user_sid, _ = win32security.GetTokenInformation(token, win32security.TokenUser)
                sid = win32security.ConvertSidToStringSid(user_sid)
            finally:
                token.Close()
            task.Principal.UserId = sid
            task.Principal.LogonType = INTERACTIVE_TOKEN
            task.Principal.RunLevel = 0
            task.Settings.DisallowStartIfOnBatteries = False
            task.Settings.StopIfGoingOnBatteries = False
            task.Settings.ExecutionTimeLimit = "PT0S"
            action = task.Actions.Create(0)
            action.Path = python
            action.Arguments = subprocess.list2cmdline([
                str(Path(__file__).with_name("agent.py")), "--project", project,
            ])
            action.WorkingDirectory = project
            name = "ok-bd2-ChildAgent-" + uuid4().hex
            registered = folder.RegisterTaskDefinition(
                name, task, CREATE_TASK, sid, None, INTERACTIVE_TOKEN, None,
            )
        except pywintypes.com_error as error:
            raise RuntimeError(f"无法注册分身代理任务（{error.hresult:#x}）") from error

        try:
            verify_session()
            try:
                registered.RunEx(None, RUN_IN_SESSION_AS_SID, session, sid)
            except pywintypes.com_error as error:
                raise RuntimeError(f"无法启动分身代理任务（{error.hresult:#x}）") from error
            logger.info("已请求 Windows 在分身会话 %s 中补启动 BD2 代理", session)
            yield
        finally:
            try:
                folder.DeleteTask(name, 0)
            except pywintypes.com_error as error:
                logger.warning("无法清理分身代理计划任务 %s（%#x）", name, error.hresult)
    finally:
        # Release COM wrappers on this thread before uninitializing its apartment.
        del registered, action, task, folder, service
        pythoncom.CoUninitialize()
