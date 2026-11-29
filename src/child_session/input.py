"""Mouse operations executed exclusively inside the child session."""

import time

import win32gui


class MouseInput:
    def __init__(self, log=None):
        from pynput import mouse

        self.mouse = mouse.Controller()
        self.buttons = mouse.Button

    def bring_to_front(self, hwnd):
        if not hwnd:
            return False
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, 9)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        try:
            import ctypes

            user32 = ctypes.windll.user32
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            fg = win32gui.GetForegroundWindow()
            fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
            target_tid = user32.GetWindowThreadProcessId(hwnd, None)
            attached_fg = bool(
                fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True)
            )
            attached_target = bool(
                target_tid
                and target_tid != cur_tid
                and user32.AttachThreadInput(cur_tid, target_tid, True)
            )
            try:
                user32.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            finally:
                if attached_target:
                    user32.AttachThreadInput(cur_tid, target_tid, False)
                if attached_fg:
                    user32.AttachThreadInput(cur_tid, fg_tid, False)
            if win32gui.GetForegroundWindow() != hwnd:
                # Raise above background apps (e.g. auto-started QQ) and click the
                # game's own titlebar with the mouse so Windows grants foreground focus.
                import win32con

                flags = win32con.SWP_NOSIZE | win32con.SWP_NOMOVE | win32con.SWP_SHOWWINDOW
                win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
                win32gui.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
                if (
                    getattr(self, "mouse", None) is not None
                    and getattr(self, "buttons", None) is not None
                ):
                    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                    client_h = win32gui.GetClientRect(hwnd)[3]
                    if right - left >= 160 and bottom - top >= client_h + 16:
                        self.mouse.position = (left + min(80, (right - left) // 4), top + 12)
                        time.sleep(0.02)
                        self.mouse.press(self.buttons.left)
                        time.sleep(0.03)
                        self.mouse.release(self.buttons.left)
                        time.sleep(0.05)
        except Exception:
            pass
        return win32gui.GetForegroundWindow() == hwnd

    def _position(self, hwnd, x, y):
        width, height = win32gui.GetClientRect(hwnd)[2:]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("鼠标目标超出子会话游戏客户区")
        return win32gui.ClientToScreen(hwnd, (int(x), int(y)))

    def _land(self, hwnd, x, y):
        point = self._position(hwnd, x, y)
        if not self.bring_to_front(hwnd):
            raise RuntimeError("子会话游戏未取得前台，请在查看器中确认游戏窗口")
        self.mouse.position = point
        time.sleep(0.08)
        if win32gui.GetForegroundWindow() != hwnd:
            raise RuntimeError("子会话前台窗口已变化，取消鼠标操作")

    def click(self, hwnd, x, y, key="left", down_time=0.05):
        if key not in ("left", "right", "middle"):
            raise ValueError("不支持的鼠标按钮")
        self._land(hwnd, x, y)
        button = getattr(self.buttons, key)
        self.mouse.press(button)
        try:
            time.sleep(min(max(float(down_time), 0.05), 2))
        finally:
            self.mouse.release(button)

    def scroll(self, hwnd, x, y, amount):
        self._land(hwnd, x, y)
        self.mouse.scroll(0, max(-100, min(100, int(amount))))

    def swipe(self, hwnd, from_x, from_y, to_x, to_y, duration=0.5, settle_time=0):
        start = self._position(hwnd, from_x, from_y)
        end = self._position(hwnd, to_x, to_y)
        duration = min(max(float(duration), 0.05), 5)
        self._land(hwnd, from_x, from_y)
        self.mouse.press(self.buttons.left)
        try:
            steps = max(1, round(duration / 0.02))
            for step in range(1, steps + 1):
                if win32gui.GetForegroundWindow() != hwnd:
                    raise RuntimeError("子会话拖拽期间游戏失去前台")
                self.mouse.position = tuple(
                    round(a + (b - a) * step / steps) for a, b in zip(start, end)
                )
                time.sleep(duration / steps)
            time.sleep(min(max(float(settle_time), 0), 2))
        finally:
            self.mouse.release(self.buttons.left)
