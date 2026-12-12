"""Project entry point for the ok-script child agent, including elevated restarts."""

import os
import sys
import threading
import time
from pathlib import Path

if __name__ == "__main__":
    if sys.stdout is None or sys.stderr is None:
        stream = open(os.devnull, "w", encoding="utf-8")
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    sys.path[0] = str(Path(__file__).resolve().parents[2])

from ok.child_session import agent, agent_input, agent_server, win_api

from src.compat.task_topmost import TaskTopmost


class TaskInput(agent_input.Input):
    def click(self, hwnd, x=-1, y=-1, key="left", down_time=0.05):
        self._front(hwnd, x, y)
        if x >= 0 and y >= 0:
            self._land(hwnd, x, y)
            point = self._screen(hwnd, x, y)
            blocker = self._blocker(hwnd, point)
            if blocker is not None or self.mouse.position != point:
                raise agent_input.NotInFront(
                    f"game window is not in front (foreground: {self._describe(blocker)})"
                )
        button = self._button(key)
        self.mouse.press(button)
        try:
            time.sleep(max(down_time, 0.01))
        finally:
            self.mouse.release(button)


class TaskAgent(agent_server.Agent):
    def __init__(self, project_dir, log):
        super().__init__(project_dir, log)
        self.topmost = TaskTopmost(self.window, log, win_api.in_child_session()[0])

    def handle(self, cmd, req):
        # The framework authenticates connections before dispatch to handle().
        if cmd == "task_topmost":
            return {"ok": self.topmost.start(threading.current_thread())}, None
        if cmd in {"click", "mouse_down", "swipe", "scroll", "key_down", "send_key"}:
            self.topmost.check()
        return super().handle(cmd, req)

    def serve_connection(self, conn):
        try:
            super().serve_connection(conn)
        finally:
            self.topmost.stop(threading.current_thread())

    def _monitor(self):
        while not self.exit_event.wait(1):
            self.topmost.check()

    def serve(self):
        threading.Thread(target=self._monitor, daemon=True).start()
        try:
            super().serve()
        finally:
            self.exit_event.set()
            self.topmost.stop()


if __name__ == "__main__":
    # ok-script 3.0.17 locates agent.py next to agent_server.__file__ for both
    # restart and UAC relaunch. Keep those paths on this project's entry point.
    agent_server.__file__ = str(Path(__file__).resolve())
    agent_server.Agent = TaskAgent
    agent_input.Input = TaskInput
    sys.exit(agent.main())
