"""Mouse operations executed exclusively inside the child session."""

import time

import win32api
import win32con
import win32gui
import win32process


class MouseInputNotSent(RuntimeError):
    def __init__(self, code, detail=None):
        self.code = code
        # Which window blocked the click; logged so the next failure names the culprit.
        self.detail = detail
        super().__init__(code)


class MouseInput:
    def __init__(self, log=None):
        from pynput import mouse

        self.mouse = mouse.Controller()
        self.buttons = mouse.Button

    @staticmethod
    def _button_down():
        return any(win32api.GetAsyncKeyState(button) & 0x8000 for button in (
            win32con.VK_LBUTTON, win32con.VK_RBUTTON, win32con.VK_MBUTTON,
            win32con.VK_XBUTTON1, win32con.VK_XBUTTON2,
        ))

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
            fg_tid = win32process.GetWindowThreadProcessId(fg)[0] if fg else 0
            target_tid = win32process.GetWindowThreadProcessId(hwnd)[0]
            attached = []
            try:
                for tid in {fg_tid, target_tid} - {0, cur_tid}:
                    if user32.AttachThreadInput(cur_tid, tid, True):
                        attached.append(tid)
                win32gui.BringWindowToTop(hwnd)
                win32gui.SetForegroundWindow(hwnd)
            finally:
                for tid in reversed(attached):
                    user32.AttachThreadInput(cur_tid, tid, False)
        except Exception:
            pass
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        try:
            import ctypes

            # Best effort. The caller still checks which window acquired focus.
            ctypes.windll.user32.SwitchToThisWindow(ctypes.c_void_p(hwnd), True)
        except Exception:
            pass
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        return self._click_titlebar(hwnd)

    def _click_titlebar(self, hwnd):
        """Request focus through the game's verified native caption."""
        if getattr(self, "mouse", None) is None or getattr(self, "buttons", None) is None:
            return False
        try:
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            client_height = win32gui.GetClientRect(hwnd)[3]
            if right - left < 160 or bottom - top < client_height + 16:
                return False
            point = (left + min(80, (right - left) // 4), top + 12)
            if not self._caption_at(hwnd, point) or self._button_down():
                return False
            self.mouse.position = point
            time.sleep(.05)
            if (not self._caption_at(hwnd, point) or win32api.GetCursorPos() != point
                    or self._button_down()):
                return False
        except Exception:
            return False
        self.mouse.press(self.buttons.left)
        try:
            time.sleep(.05)
        finally:
            self.mouse.release(self.buttons.left)
        time.sleep(.05)
        return win32gui.GetForegroundWindow() == hwnd

    def _caption_at(self, hwnd, point):
        if self._obscured(hwnd, point):
            return False
        x, y = point
        coords = win32api.MAKELONG(x & 0xFFFF, y & 0xFFFF)
        ok, region = win32gui.SendMessageTimeout(
            hwnd, win32con.WM_NCHITTEST, 0, coords, win32con.SMTO_ABORTIFHUNG, 100,
        )
        return bool(ok) and region == win32con.HTCAPTION

    @staticmethod
    def _obscured(hwnd, point):
        """``(code, detail)`` for the window receiving a click at ``point``, or None."""
        hit = win32gui.WindowFromPoint(point)
        if not hit:
            # No window at that screen point: the window is larger than the session
            # desktop, so the click cannot land where the frame says it should.
            return "outside_screen", f"point={point}"
        root = win32gui.GetAncestor(hit, win32con.GA_ROOT)
        if root == hwnd:
            return None
        try:
            window_class = win32gui.GetClassName(hit)
        except Exception:
            window_class = ""
        # 记下两边的矩形，下一次被挡时能直接看出是任务栏还是别的浮层。
        try:
            hit_rect = win32gui.GetWindowRect(hit)
        except Exception:
            hit_rect = None
        try:
            game_rect = win32gui.GetWindowRect(hwnd)
        except Exception:
            game_rect = None
        return "target_obscured", (
            f"point={point} hit={hit} rect={hit_rect} game_rect={game_rect}"
            f" root={root} class={window_class}"
        )

    def _position(self, hwnd, x, y):
        width, height = win32gui.GetClientRect(hwnd)[2:]
        if not (0 <= x < width and 0 <= y < height):
            raise MouseInputNotSent("outside_client")
        return win32gui.ClientToScreen(hwnd, (int(x), int(y)))

    def _land(self, hwnd, x, y):
        if self._button_down():
            deadline = time.monotonic() + 1
            while self._button_down() and time.monotonic() < deadline:
                time.sleep(.05)
            raise MouseInputNotSent("manual_input")
        before = win32gui.GetClientRect(hwnd)
        if not self.bring_to_front(hwnd):
            raise MouseInputNotSent("foreground_unavailable")
        if win32gui.GetClientRect(hwnd) != before:
            raise MouseInputNotSent("pointer_changed")
        point = self._position(hwnd, x, y)
        blocked = self._obscured(hwnd, point)
        if blocked:
            raise MouseInputNotSent(*blocked)
        self.mouse.position = point
        time.sleep(0.08)
        if win32gui.GetForegroundWindow() != hwnd:
            raise MouseInputNotSent("foreground_unavailable")
        if win32api.GetCursorPos() != point or self._position(hwnd, x, y) != point:
            raise MouseInputNotSent("pointer_changed")
        blocked = self._obscured(hwnd, point)
        if blocked:
            raise MouseInputNotSent(*blocked)
        if self._button_down():
            raise MouseInputNotSent("manual_input")
        return point

    def click(self, hwnd, x, y, key="left", down_time=0.05):
        if key not in ("left", "right", "middle"):
            raise ValueError("不支持的鼠标按钮")
        down_time = min(max(float(down_time), 0.05), 2)
        self._land(hwnd, x, y)
        button = getattr(self.buttons, key)
        self.mouse.press(button)
        try:
            time.sleep(down_time)
        finally:
            self.mouse.release(button)

    def scroll(self, hwnd, x, y, amount):
        self._land(hwnd, x, y)
        self.mouse.scroll(0, max(-100, min(100, int(amount))))

    def swipe(self, hwnd, from_x, from_y, to_x, to_y, duration=0.5, settle_time=0):
        duration = min(max(float(duration), 0.05), 5)
        start = self._land(hwnd, from_x, from_y)
        end = self._position(hwnd, to_x, to_y)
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
