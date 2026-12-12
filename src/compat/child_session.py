"""Keep side-effecting child-session requests from being replayed after dispatch."""

from ok.child_session import protocol
from ok.child_session.client import AgentClient
from ok.task.exceptions import TaskDisabledException

READ_ONLY = frozenset({"ping", "window_info", "top_windows", "frame"})
MOUSE_ACTIONS = frozenset({
    "click", "mouse_down", "mouse_up", "move", "move_relative", "scroll", "swipe",
})
TRANSPORT_ERRORS = (OSError, ValueError)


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

    from ok.child_session import host

    host.agent_script = lambda: str(Path(__file__).resolve().with_name("agent.py"))
    AgentClient.request = request_once
