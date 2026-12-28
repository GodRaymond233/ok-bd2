import ctypes
import threading
import time
from contextvars import ContextVar
from typing import Callable

import win32api
import win32con
import win32gui
from ok.device.intercation import INPUT, MOUSEINPUT, PostMessageInteraction, SendInput
from ok.util.logger import Logger
from pywintypes import error as WindowsError
from win32api import GetCursorPos, SetCursorPos
from winerror import ERROR_ACCESS_DENIED, ERROR_INVALID_WINDOW_HANDLE

logger = Logger.get_logger(__name__)

CLICK_MODE_STANDARD = "正式版方案（点击时会占用鼠标）"
CLICK_MODE_BACKGROUND = "测试版方案（后台点击）"
CLICK_MODE_OPTIONS = (CLICK_MODE_STANDARD, CLICK_MODE_BACKGROUND)
INPUT_WAIT_TIMEOUT = 30.0
INPUT_WAIT_INTERVAL = 0.25
POINTER_MOTION_PROBE_SECONDS = 0.02
# 锁屏 / UAC 安全桌面下光标接口报 0 或 5（拒绝访问）。其它窗口类错误（例如
# 1400 无效窗口句柄）跟输入桌面无关，必须原样抛出，不能被当成"等 30 秒"吞掉。
INPUT_DESKTOP_WINERRORS = frozenset({0, ERROR_ACCESS_DENIED})
MOUSE_PRESS_MIN_SECONDS = 0.05
MOUSE_RELEASE_SETTLE_SECONDS = 0.05
MAX_UNSENT_RETRIES = 5
UNSENT_RETRY_PAUSE_SECONDS = 0.3
_unsent_retry_offset = ContextVar("unsent_retry_offset", default=0)
_unsent_retry_depth = ContextVar("unsent_retry_depth", default=0)


class InputTargetChanged(RuntimeError):
    input_not_dispatched = True


class PointerInputInterrupted(InputTargetChanged):
    """Transient user input interrupted an action before its first mouse event."""

    def __init__(self, detail="原因未记录"):
        super().__init__(f"用户输入、指针位置或前台已变化，本次操作尚未发送（{detail}）")
        self.detail = detail


class UnsentInputRetry:
    """Keep the retry budget when an unsent error propagates to a higher layer."""

    def __init__(self):
        self.used = _unsent_retry_offset.get()

    def call(self, action, *args, **kwargs):
        offset = _unsent_retry_offset.set(self.used)
        depth = _unsent_retry_depth.set(_unsent_retry_depth.get() + 1)
        try:
            return action(*args, **kwargs)
        finally:
            _unsent_retry_depth.reset(depth)
            _unsent_retry_offset.reset(offset)

    @staticmethod
    def active():
        return _unsent_retry_depth.get() > 0

    def allow(self, error, *, eligible=True):
        if not getattr(error, "input_not_dispatched", False):
            return False
        self.used = max(self.used, getattr(error, "unsent_retries", 0))
        error.unsent_retries = self.used
        if not eligible or self.used >= MAX_UNSENT_RETRIES:
            return False
        self.used += 1
        return True

    def allow_failed_result(self):
        """Spend one retry on a result the caller judged unsuccessful."""
        if self.used >= MAX_UNSENT_RETRIES:
            return False
        self.used += 1
        return True


def retry_unsent_step(task, observe_and_act, *args, on_retry=None, retry_on_result=None, **kwargs):
    """Retry only steps that reacquire their target from the current screen.

    By default only InputTargetChanged (nothing was dispatched) is retried. A
    caller may pass retry_on_result(result) to also retry a step that returned
    an unconfirmed/failed result; both kinds share the same retry budget.
    """
    retry = UnsentInputRetry()
    while True:
        try:
            result = retry.call(observe_and_act, *args, **kwargs)
        except InputTargetChanged as error:
            if not retry.allow(error):
                raise
        else:
            if retry_on_result is None or not retry_on_result(result):
                return result
            if not retry.allow_failed_result():
                return result
        if on_retry is not None:
            on_retry(retry.used, MAX_UNSENT_RETRIES)
        else:
            task.info_set("输入恢复", f"原地重新识别（{retry.used}/{MAX_UNSENT_RETRIES}）")
        task.sleep(UNSENT_RETRY_PAUSE_SECONDS)


class BD2Interaction(PostMessageInteraction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self.hwnd_window, "is_child_session", False):
            raise ValueError("宿主鼠标输入不能操作子会话窗口")
        self.cursor_position = None
        self._cursor_target = None
        self._operating = False
        self._input_lock = threading.RLock()
        self._click_mode_provider: Callable[[], str] | None = None
        self._activate_required = True
        # ok-script 3.0.10's PostMessageInteraction registers itself already.
        if self not in self.hwnd_window.visible_monitors:
            self.hwnd_window.visible_monitors.append(self)

    def on_visible(self, visible):
        super().on_visible(visible)
        self._activate_required = not visible

    def target_context(self):
        window = getattr(self, "hwnd_window", None)
        if window is None:
            return None
        target = window.top_hwnd or window.hwnd
        # Window messages stay directed at the game while other apps gain focus.
        if not target:
            return target, None, None
        try:
            if not win32gui.IsWindow(target) or win32gui.IsIconic(target):
                return target, None, None
            left, top, right, bottom = win32gui.GetClientRect(target)
            width, height = right - left, bottom - top
            return (target, width, height) if width > 0 and height > 0 else (target, None, None)
        except WindowsError as error:
            if error.winerror != ERROR_INVALID_WINDOW_HANDLE:
                raise
            return target, None, None

    def post(self, message, wParam=0, lParam=0, hwnd=None):
        target = self.hwnd if hwnd is None else hwnd
        try:
            win32gui.PostMessage(target, message, wParam, lParam)
        except Exception as error:
            logger.error(f"PostMessage failed: target={target}, message={message}", error)
            raise

    def client_to_screen(self, x, y):
        window = getattr(self, "hwnd_window", None)
        if window is not None and window.hwnd:
            return win32gui.ClientToScreen(window.hwnd, (int(x), int(y)))
        return self.capture.get_abs_cords(x, y)

    def scroll(self, x, y, scroll_amount):
        with self._input_lock:
            self.try_activate()
            logger.debug(f"scroll {x}, {y}, {scroll_amount}")

            base_hwnd = self.hwnd_window.top_hwnd or self.hwnd_window.hwnd
            if x > 0 and y > 0:
                top_x, top_y = self.hwnd_window.get_top_window_cords(x, y)
                abs_x, abs_y = win32gui.ClientToScreen(base_hwnd, (int(top_x), int(top_y)))
                self.bg_mouse_pos = (top_x, top_y)
                self._dynamic_target_hwnd = self._target_hwnd_at(abs_x, abs_y, base_hwnd)
                long_position = win32api.MAKELONG(abs_x, abs_y)
            else:
                self._dynamic_target_hwnd = base_hwnd
                long_position = 0

            w_param = win32api.MAKELONG(0, win32con.WHEEL_DELTA * scroll_amount)
            self.post(win32con.WM_MOUSEWHEEL, w_param, long_position)

    def _target_hwnd_at(self, abs_x, abs_y, fallback_hwnd):
        for hwnd_info in getattr(self.hwnd_window, "hwnds", []):
            candidate = hwnd_info[0]
            if not win32gui.IsWindow(candidate):
                continue
            try:
                left = hwnd_info[4]
                top = hwnd_info[5]
                right = left + hwnd_info[2]
                bottom = top + hwnd_info[3]
                if left <= abs_x < right and top <= abs_y < bottom:
                    return candidate
            except Exception:
                continue
        return fallback_hwnd

    def click(
        self,
        x=-1,
        y=-1,
        move_back=False,
        name=None,
        down_time=0.01,
        move=True,
        key="left",
    ):
        with self._input_lock:
            self.last_click_delivery = ""
            if self.background_click_enabled():
                if x < 0:
                    x, y = round(self.capture.width * 0.5), round(self.capture.height * 0.5)
                self.last_click_delivery = self._describe_delivery("后台")
                return PostMessageInteraction.click(
                    self,
                    x,
                    y,
                    move_back=False,
                    name=name,
                    down_time=down_time,
                    move=True,
                    key=key,
                )

            self.require_pointer_idle()
            self.try_activate()
            if x < 0:
                x, y = round(self.capture.width * 0.5), round(self.capture.height * 0.5)

            should_restore = move and move_back and not self._operating
            if move:
                if should_restore:
                    self.cursor_position = GetCursorPos()
                abs_x, abs_y = self.client_to_screen(x, y)
                foreground = win32gui.GetForegroundWindow()
                self.place_cursor((abs_x, abs_y))
                landed = GetCursorPos()
                time.sleep(0.025)
                self.last_click_delivery = self._describe_delivery("正式", (abs_x, abs_y))
                self.require_pointer_idle((abs_x, abs_y), foreground, landed=landed)

            click_pos = win32api.MAKELONG(x, y)
            if key == "left":
                btn_down = win32con.WM_LBUTTONDOWN
                btn_mk = win32con.MK_LBUTTON
                btn_up = win32con.WM_LBUTTONUP
            elif key == "middle":
                btn_down = win32con.WM_MBUTTONDOWN
                btn_mk = win32con.MK_MBUTTON
                btn_up = win32con.WM_MBUTTONUP
            else:
                btn_down = win32con.WM_RBUTTONDOWN
                btn_mk = win32con.MK_RBUTTON
                btn_up = win32con.WM_RBUTTONUP
            if move:
                # 点位被其他窗口盖住时，系统把移动消息交给上层窗口，游戏仍停在旧悬停位置。
                # 在最后一次守卫之后、按下之前补发，守卫拒绝时仍然没有发出任何鼠标消息。
                self.post(win32con.WM_MOUSEMOVE, 0, click_pos)
            try:
                self.post(btn_down, btn_mk, click_pos)
                time.sleep(max(down_time, MOUSE_PRESS_MIN_SECONDS))
            finally:
                self.post(btn_up, 0, click_pos)
                # 游戏按帧采样鼠标；松开后先留在目标上，再由外层操作恢复位置。
                time.sleep(MOUSE_RELEASE_SETTLE_SECONDS)

            if should_restore:
                self._restore_cursor()

    def post_swipe(self, x1, y1, x2, y2, duration=0.4, steps=12):
        """Keep all messages on the same game client under the outer operate guard."""
        with self._input_lock:
            hwnd = self.hwnd_window.hwnd
            context = self.target_context()
            if not hwnd or not context or not context[1] or not win32gui.IsWindow(hwnd):
                raise InputTargetChanged("游戏窗口不可用，本次拖动尚未发送")
            self.require_pointer_idle()
            foreground = win32gui.GetForegroundWindow()
            previous = self.client_to_screen(x1, y1)
            self.place_cursor(previous)
            time.sleep(0.03)
            self.require_pointer_idle(previous, foreground)
            if self.target_context() != context or self.hwnd_window.hwnd != hwnd:
                raise InputTargetChanged("游戏窗口已变化，本次拖动尚未发送")
            pos = win32api.MAKELONG(x1, y1)
            self.post(win32con.WM_MOUSEMOVE, 0, pos, hwnd)
            self.post(win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, pos, hwnd)
            try:
                for index in range(1, steps + 1):
                    time.sleep(duration / steps)
                    self.require_pointer_idle(previous, foreground)
                    if self.target_context() != context or self.hwnd_window.hwnd != hwnd:
                        raise RuntimeError("拖动期间游戏窗口已变化")
                    x = round(x1 + (x2 - x1) * index / steps)
                    y = round(y1 + (y2 - y1) * index / steps)
                    previous = self.client_to_screen(x, y)
                    self.place_cursor(previous)
                    pos = win32api.MAKELONG(x, y)
                    self.post(win32con.WM_MOUSEMOVE, win32con.MK_LBUTTON, pos, hwnd)
            except (InputTargetChanged, TimeoutError) as error:
                # 按下已投递，禁止外层把中断当作未发送重试。
                raise RuntimeError("窗口消息拖动中断，已停止本次拖动") from error
            finally:
                self.post(win32con.WM_LBUTTONUP, 0, pos, hwnd)
                time.sleep(MOUSE_RELEASE_SETTLE_SECONDS)

    def set_click_mode_provider(self, provider: Callable[[], str] | None) -> None:
        with self._input_lock:
            self._click_mode_provider = provider

    def background_click_enabled(self) -> bool:
        provider = getattr(self, "_click_mode_provider", None)
        if provider is None:
            return False
        try:
            return provider() == CLICK_MODE_BACKGROUND
        except Exception as error:
            logger.error("read click mode exception", error)
            return False

    def wait_for_input(self, wait=time.sleep, status=None, *, deadline=None):
        """Wait until the input desktop accepts cursor control.

        Reading the cursor is not enough: on the lock screen (or the UAC secure
        desktop) ``GetCursorPos`` still succeeds while ``SetCursorPos`` is
        refused, so a click used to die mid-task with
        ``pywintypes.error: (0, 'SetCursorPos', ...)``.  Probe both APIs here,
        before any callback starts, and wait for the desktop
        to come back the same way the old ``GetCursorPos`` probe did.
        """

        if deadline is None:
            deadline = time.monotonic() + INPUT_WAIT_TIMEOUT
        interrupted = False
        while True:
            try:
                position = GetCursorPos()
                SetCursorPos(position)
            except Exception as error:
                winerror = getattr(error, "winerror", None)
                if winerror is not None and winerror not in INPUT_DESKTOP_WINERRORS:
                    raise
                if not interrupted:
                    interrupted = True
                    message = "输入桌面暂不可用（可能为锁屏/UAC），等待恢复，最长30秒"
                    logger.warning(f"{message}: {error}")
                    if status is not None:
                        status(message)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error_timeout = TimeoutError("等待输入桌面恢复超时，本次操作尚未执行")
                    error_timeout.input_not_dispatched = True
                    raise error_timeout from error
                wait(min(INPUT_WAIT_INTERVAL, remaining))
            else:
                if interrupted:
                    self._activate_required = True
                    if status is not None:
                        status("输入桌面已恢复，继续尚未执行的操作")
                return position

    def operate(
        self, fun: Callable, block=False, restore_cursor=True, *,
        input_wait=time.sleep, input_status=None,
    ):
        with self._input_lock:
            if self.background_click_enabled():
                block = False
                restore_cursor = False
            is_outer_operate = False
            dispatched = False
            try:
                deadline = time.monotonic() + INPUT_WAIT_TIMEOUT
                if not self._operating:
                    self.cursor_position = self.wait_for_input(
                        input_wait, input_status, deadline=deadline,
                    )
                    self._cursor_target = None
                    self._operating = True
                    is_outer_operate = True
                if block:
                    waited = False
                    # BlockInput also discards physical keyboard releases.
                    while self._user_pointer_input_active():
                        if not waited and input_status is not None:
                            input_status("等待鼠标按键和修饰键松开")
                        waited = True
                        self._wait_pointer_interval(input_wait, deadline)
                    if waited and is_outer_operate:
                        self.cursor_position = GetCursorPos()
                        if input_status is not None:
                            input_status("用户输入已释放，继续检查本次操作")
                    if is_outer_operate:
                        position = GetCursorPos()
                        time.sleep(POINTER_MOTION_PROBE_SECONDS)
                        if position != GetCursorPos() or self._user_pointer_input_active():
                            if input_status is not None:
                                input_status("等待鼠标停止移动")
                            self.wait_for_pointer_settle(input_wait, deadline=deadline)
                        self.cursor_position = GetCursorPos()
                dispatched = True
                return fun()
            except Exception as e:
                e.input_not_dispatched = not dispatched or getattr(e, "input_not_dispatched", False)
                if not isinstance(e, PointerInputInterrupted):
                    logger.error("operate exception", e)
                raise
            finally:
                if is_outer_operate:
                    self._operating = False
                    if restore_cursor:
                        self._restore_cursor()

    def wait_until_idle(self, timeout: float = 2.0) -> bool:
        """Wait until the current mouse operation releases the interaction lock."""
        acquired = self._input_lock.acquire(timeout=max(0.0, timeout))
        if acquired:
            self._input_lock.release()
        return acquired

    def move(self, x, y, down_btn=0):
        with self._input_lock:
            return super().move(x, y, down_btn=down_btn)

    def swipe(self, x1, y1, x2, y2, duration=3, settle_time=0):
        with self._input_lock:
            return super().swipe(
                x1,
                y1,
                x2,
                y2,
                duration=duration,
                settle_time=settle_time,
            )

    def right_click(self, x=-1, y=-1, move_back=False, name=None):
        with self._input_lock:
            return super().right_click(x, y, move_back=move_back, name=name)

    def mouse_down(self, x=-1, y=-1, name=None, key="left"):
        with self._input_lock:
            return super().mouse_down(x, y, name=name, key=key)

    def update_mouse_pos(self, x, y, activate=True):
        with self._input_lock:
            return super().update_mouse_pos(x, y, activate=activate)

    def mouse_up(self, key="left"):
        with self._input_lock:
            return super().mouse_up(key=key)

    def place_cursor(self, position, attempts: int = 3):
        """Move the cursor onto the click target; a momentary desktop switch wins
        a retry instead of aborting the whole task."""

        for attempt in range(1, attempts + 1):
            try:
                SetCursorPos(position)
                self._cursor_target = position
                return
            except Exception as error:
                if attempt >= attempts:
                    timeout = TimeoutError(
                        "鼠标位置无法设置（输入桌面不可用），本次点击尚未发送"
                    )
                    timeout.input_not_dispatched = True
                    raise timeout from error
                logger.warning(f"place cursor retry {attempt}/{attempts}: {error}")
                time.sleep(0.05)

    def _restore_cursor(self):
        time.sleep(0.025)
        try:
            if (self._cursor_target is not None and GetCursorPos() == self._cursor_target
                    and not self._mouse_buttons_down()):
                SetCursorPos(self.cursor_position)
        except Exception as e:
            logger.error("restore cursor exception", e)
        finally:
            self._cursor_target = None

    @staticmethod
    def _wait_pointer_interval(wait, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            error = TimeoutError("等待鼠标或修饰键稳定超时，本次操作尚未发送")
            error.input_not_dispatched = True
            raise error
        wait(min(INPUT_WAIT_INTERVAL, remaining))

    def wait_for_pointer_settle(self, wait, *, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + INPUT_WAIT_TIMEOUT
        previous = None
        while True:
            if self._user_pointer_input_active():
                previous = None
            else:
                try:
                    current = (GetCursorPos(), win32gui.GetForegroundWindow())
                except win32api.error as error:
                    if error.winerror not in INPUT_DESKTOP_WINERRORS:
                        raise
                    self._wait_pointer_interval(wait, deadline)
                    self.wait_for_input(wait, deadline=deadline)
                    previous = None
                    continue
                if current == previous:
                    return
                previous = current
            self._wait_pointer_interval(wait, deadline)

    def require_pointer_idle(self, position=None, foreground=None, *, landed=None):
        """Stop on any change; the detail only names the trigger and never relaxes the check."""
        if self._user_pointer_input_active():
            detail = "鼠标按键或修饰键按下"
        elif position is not None and (actual := GetCursorPos()) != position:
            detail = f"指针应在{position}，实际{actual}"
            if landed is not None:
                detail += f"，移动后立即读到{landed}"
        elif foreground is not None and (
            (current := win32gui.GetForegroundWindow()) != foreground
        ):
            detail = f"前台由{self._window_label(foreground)}变为{self._window_label(current)}"
        else:
            return
        raise PointerInputInterrupted(detail)

    def _describe_delivery(self, mode, point=None):
        """Summarize where a click goes. Diagnostics only: it never blocks or redirects input."""
        try:
            detail = f"{mode}，前台={self._window_label(win32gui.GetForegroundWindow())}"
            if point is None:
                return detail
            hit = win32gui.WindowFromPoint(point)
            root = win32gui.GetAncestor(hit, win32con.GA_ROOT) if hit else 0
        except Exception:
            return f"{mode}，窗口状态未知"
        if not root:
            return f"{detail}，点位窗口未知"
        label = self._window_label(root)
        return f"{detail}，点位" + ("可见" if label == "游戏窗口" else f"被{label}遮挡")

    def _window_label(self, hwnd):
        """Describe a window for diagnostics without reading its title or process."""
        window = getattr(self, "hwnd_window", None)
        if hwnd and hwnd in (getattr(window, "hwnd", None), getattr(window, "top_hwnd", None)):
            return "游戏窗口"
        try:
            return f"其他窗口[{win32gui.GetClassName(hwnd)}]" if hwnd else "无前台窗口"
        except Exception:
            return "未知窗口"

    def _user_pointer_input_active(self):
        return self._mouse_buttons_down() or any(
            win32api.GetAsyncKeyState(key) & 0x8000
            for key in (win32con.VK_MENU, win32con.VK_CONTROL, win32con.VK_SHIFT,
                        win32con.VK_LWIN, win32con.VK_RWIN)
        )

    def _mouse_buttons_down(self):
        return any(
            win32api.GetAsyncKeyState(button) & 0x8000
            for button in (
                win32con.VK_LBUTTON, win32con.VK_RBUTTON, win32con.VK_MBUTTON,
                win32con.VK_XBUTTON1, win32con.VK_XBUTTON2,
            )
        )

    def move_mouse_relative(self, dx, dy):
        with self._input_lock:
            mi = MOUSEINPUT(dx, dy, 0, 1, 0, None)
            i = INPUT(0, mi)
            SendInput(1, ctypes.pointer(i), ctypes.sizeof(INPUT))

    def try_activate(self, force=False):
        if self.hwnd_window.is_foreground():
            self._activate_required = False
            return
        # ok-script 3.0.10 sends WM_ACTIVATE once per foreground change; BD2 keeps
        # activating the background game before every input, the behaviour its
        # background clicks were verified with on ok-script 3.0.4.
        super().try_activate(force=True)
        self._activate_required = not self.hwnd_window.is_foreground()
