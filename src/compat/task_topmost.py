"""Maintain game Z-order only while a child agent has active task connections."""

import threading

import win32con
import win32gui
import win32process

_FLAGS = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE


class TaskTopmost:
    def __init__(self, window, log, child):
        self.window = window
        self.log = log
        self.child = child
        self.lock = threading.Lock()
        self.owners = set()
        self.target = None
        self.original = False

    def start(self, owner):
        if not self.child:
            return False
        with self.lock:
            self.owners.add(owner)
            self._update()
        return True

    def stop(self, owner=None):
        with self.lock:
            if owner is None:
                self.owners.clear()
            else:
                self.owners.discard(owner)
            if not self.owners:
                self._update()

    def check(self):
        with self.lock:
            if self.owners:
                self._update()

    def _update(self):
        try:
            hwnd = self.window.hwnd if self.owners else 0
            target = (hwnd, win32process.GetWindowThreadProcessId(hwnd)) if hwnd else None
            if self.target and target != self.target:
                old, identity = self.target
                if (not self.original and win32gui.IsWindow(old)
                        and win32process.GetWindowThreadProcessId(old) == identity):
                    win32gui.SetWindowPos(old, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, _FLAGS)
                    self.log(f'restored game window {old}')
                self.target = None
            if not hwnd:
                return
            style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            pinned = bool(style & win32con.WS_EX_TOPMOST)
            if self.target is None:
                self.original = pinned
                self.target = target
            if not pinned:
                win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, _FLAGS)
                self.log(f'task pinned game window {hwnd}')
        except Exception as error:
            self.log(f'task window update failed: {error}')
