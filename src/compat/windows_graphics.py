from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import cv2
import numpy as np
import ok
from ok.device.capture_methods import update as capture_update
from ok.device.capture_methods.bitblt_utils import PBYTE
from ok.task.exceptions import CaptureBusyException
from ok.util import window as ok_window
from ok.util.logger import Logger

logger = Logger.get_logger(__name__)

WGC_RESIZE_STABLE_SECONDS = 0.8
WGC_MIN_CAPTURE_SIZE = (1280, 720)
WGC_INVALID_SIZE_LOG_INTERVAL = 5.0
_WGC_PATCH_MARKER = "_ok_bd2_resize_stability_enabled"
_HWND_PATCH_MARKER = "_ok_bd2_capture_identity_enabled"


@dataclass
class ResizeStabilityGate:
    """Track one continuously changing capture size until it becomes stable."""

    delay_seconds: float = WGC_RESIZE_STABLE_SECONDS
    observed_size: tuple[int, int] | None = None
    changed_at: float = 0.0
    active: bool = False

    def observe(self, size: tuple[int, int], now: float) -> bool:
        if not self.active or size != self.observed_size:
            self.observed_size = size
            self.changed_at = now
            self.active = True
            return False
        return now - self.changed_at >= self.delay_seconds

    def defer(self, now: float) -> None:
        self.changed_at = now

    def clear(self) -> None:
        self.observed_size = None
        self.changed_at = 0.0
        self.active = False


def _windows_graphics_available() -> bool:
    if ok_window.WINDOWS_BUILD_NUMBER < ok_window.WGC_MIN_BUILD:
        return False
    try:
        from ok.rotypes.roapi import GetActivationFactory
        from ok.rotypes.Windows.Graphics.Capture import IGraphicsCaptureItemInterop

        GetActivationFactory("Windows.Graphics.Capture.GraphicsCaptureItem").astype(
            IGraphicsCaptureItemInterop
        )
        return True
    except Exception as exc:
        ok_window.logger.error(f"check WGC available failed: {exc}", exception=exc)
        return False


def _capture_size(size: object) -> tuple[int, int]:
    if isinstance(size, tuple):
        return int(size[0]), int(size[1])
    return int(getattr(size, "Width", 0)), int(getattr(size, "Height", 0))


def _valid_capture_size(size: object) -> bool:
    width, height = _capture_size(size)
    min_width, min_height = WGC_MIN_CAPTURE_SIZE
    return width >= min_width and height >= min_height


def _frame_has_visible_pixels(frame: object) -> bool:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return False
    if frame.ndim >= 3 and frame.shape[2] >= 3:
        frame = frame[:, :, :3]
    return bool(np.any(frame))


def _capture_can_produce_visible_frame(capture: object, timeout: float) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout))
    blank_frames = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            frame = capture.get_frame_for_probe(remaining)
        except CaptureBusyException:
            # A competing reader must not disqualify an active WGC session.
            raise
        except Exception as exc:
            logger.warning(f"{capture.get_name()} did not produce a frame: {exc}")
            return False
        if frame is not None:
            if _frame_has_visible_pixels(frame):
                return True
            blank_frames += 1
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.05, remaining))
    if blank_frames:
        logger.warning(
            f"{capture.get_name()} produced only blank frames within {timeout}s; "
            "trying the next capture method"
        )
    else:
        logger.warning(f"{capture.get_name()} did not produce a frame within {timeout}s")
    return False


def _capture_identity_signature(hwnd_window: object) -> tuple:
    """Return only identities that require a full WGC session replacement."""

    hwnds = tuple(
        hwnd_info[0] for hwnd_info in (getattr(hwnd_window, "hwnds", None) or [])
    )
    return (
        getattr(hwnd_window, "hwnd", 0),
        getattr(hwnd_window, "top_hwnd", 0),
        hwnds,
    )


def patch_hwnd_capture_target_signature(hwnd_window_class: type) -> None:
    if getattr(hwnd_window_class, _HWND_PATCH_MARKER, False):
        return
    hwnd_window_class.capture_target_signature = property(
        _capture_identity_signature
    )
    setattr(hwnd_window_class, _HWND_PATCH_MARKER, True)


def _resize_gate(capture: object) -> ResizeStabilityGate:
    gate = getattr(capture, "_ok_bd2_resize_gate", None)
    if gate is None:
        gate = ResizeStabilityGate()
        capture._ok_bd2_resize_gate = gate
    return gate


def _supported_target_signature(capture: object) -> tuple | None:
    return getattr(capture, "_ok_bd2_supported_target_signature", None)


def _remember_supported_target(capture: object) -> None:
    window = getattr(capture, "hwnd_window", None)
    if window is not None:
        capture._ok_bd2_supported_target_signature = _capture_identity_signature(window)


def _validate_and_start_capture(capture, capture_cursor, original_start_or_stop):
    window = getattr(capture, "hwnd_window", None)
    if window is None or not getattr(window, "exists", False):
        return original_start_or_stop(capture, capture_cursor=capture_cursor)
    size = (getattr(window, "width", 0), getattr(window, "height", 0))
    target_signature = _capture_identity_signature(window)
    supported_signature = _supported_target_signature(capture)
    if supported_signature is not None and supported_signature != target_signature:
        capture._ok_bd2_supported_target_signature = None
        supported_signature = None
    if supported_signature is not None and not _valid_capture_size(size):
        now = time.monotonic()
        last_log = float(getattr(capture, "_ok_bd2_last_invalid_size_log", 0.0))
        if now - last_log >= WGC_INVALID_SIZE_LOG_INTERVAL:
            logger.info(
                "WGC closing because the established window is below the "
                f"supported size: {size[0]}x{size[1]}"
            )
            capture._ok_bd2_last_invalid_size_log = now
        capture.close()
        return False
    return original_start_or_stop(capture, capture_cursor=capture_cursor)


def _evaluate_frame_resize(capture, gate, observed_size, current_size, now):
    if not gate.active and observed_size == current_size:
        return None, False, True
    if not gate.observe(observed_size, now):
        return None, False, False
    if not _valid_capture_size(observed_size) and _supported_target_signature(capture) is not None:
        return None, True, False
    if observed_size != current_size:
        return observed_size, False, False
    gate.clear()
    return None, False, False


def _reset_framepool_after_stability(capture, gate, reset_size: tuple[int, int]) -> None:
    try:
        from ok.rotypes.Windows.Graphics import SizeInt32

        size = SizeInt32(*reset_size)
        capture.reset_framepool(size)
        capture.last_size = size
        gate.clear()
        if _valid_capture_size(reset_size):
            _remember_supported_target(capture)
        logger.info(
            "WGC frame pool resized once after stability: "
            f"{reset_size[0]}x{reset_size[1]}"
        )
    except Exception as exc:
        gate.defer(time.monotonic())
        logger.error(
            f"WGC stable resize failed for {reset_size}: {exc}",
            exception=exc,
        )


def _recover_frame_once(capture, frame_deadline, original_do_get_frame):
    generation = capture._frame_cancel_generation
    frame = original_do_get_frame(capture, frame_deadline=frame_deadline)
    if (
        frame is not None
        or capture.exit_event.is_set()
        or generation != capture._frame_cancel_generation
        or (frame_deadline is not None and time.monotonic() >= frame_deadline)
    ):
        return frame
    window = capture.hwnd_window
    if (
        not window.exists
        or not window.hwnd
        or not _valid_capture_size((window.width, window.height))
    ):
        return frame
    # TaskExecutor can time out before the upstream ten-second watchdog.
    logger.warning("WGC frame request timed out; restarting capture once")
    capture.close()
    capture.last_frame_time = time.time()
    return original_do_get_frame(capture, frame_deadline=frame_deadline)


def patch_windows_graphics_capture_class(capture_class: type) -> None:
    """Patch ok-script without editing the installed dependency."""

    if getattr(capture_class, _WGC_PATCH_MARKER, False):
        return

    original_init = capture_class.__init__
    original_start_or_stop = capture_class.start_or_stop
    original_close = capture_class.close
    original_do_get_frame = getattr(capture_class, "_do_get_frame", None)

    def stable_init(self, *args, **kwargs):
        self._ok_bd2_resize_gate = ResizeStabilityGate()
        self._ok_bd2_last_invalid_size_log = 0.0
        self._ok_bd2_supported_target_signature = None
        original_init(self, *args, **kwargs)

    def stable_start_or_stop(self, capture_cursor=False):
        # Size validation can close a session, so it shares the upstream
        # non-blocking request lock and its retryable BUSY semantics.
        if not self.get_frame_lock.acquire(blocking=False):
            raise CaptureBusyException("Windows Graphics Capture is busy")
        try:
            return _validate_and_start_capture(self, capture_cursor, original_start_or_stop)
        finally:
            self.get_frame_lock.release()

    def stable_frame_arrived_callback(self, *args):
        next_frame = None
        frame = None
        observed_size = None
        reset_size: tuple[int, int] | None = None
        close_for_invalid_size = False
        gate = _resize_gate(self)

        # FramePool.Close waits for callbacks while the caller owns this lock.
        # A busy resource must drop this notification so shutdown can complete.
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.exit_event.is_set():
                logger.warning("frame_arrived_callback exit_event.is_set() return")
                return
            try:
                self.last_frame_time = time.time()
                if self.frame_pool is not None:
                    next_frame = self.frame_pool.TryGetNextFrame()
                if next_frame is not None:
                    observed_size = _capture_size(next_frame.ContentSize)
                    current_size = _capture_size(self.last_size)
                    reset_size, close_for_invalid_size, should_convert = (
                        _evaluate_frame_resize(
                            self, gate, observed_size, current_size, time.monotonic()
                        )
                    )
                    if should_convert and self.frame_requested.is_set():
                        if _valid_capture_size(observed_size):
                            _remember_supported_target(self)
                        frame = self.convert_dx_frame(next_frame)
            except Exception as exc:
                logger.error(
                    f"frame_arrived_callback error {exc}", exception=exc
                )
                return
            finally:
                if next_frame is not None and hasattr(next_frame, "Close"):
                    next_frame.Close()

            # Recreate after closing the frame, under the resource lock so
            # close() cannot release D3D resources during the resize.
            if reset_size is not None:
                _reset_framepool_after_stability(self, gate, reset_size)

            if frame is not None:
                self.last_frame = frame
                self.frame_requested.clear()
                self.frame_event.set()
        finally:
            self.lock.release()

        if close_for_invalid_size and observed_size is not None:
            logger.info(
                "WGC closing after the established capture shrank below the "
                f"supported size: {observed_size[0]}x{observed_size[1]}"
            )
            self.close()

    def stable_close(self):
        with self.lock:
            _resize_gate(self).clear()
        return original_close(self)

    def recovering_get_frame(self, frame_deadline=None):
        # All upstream entry points hold get_frame_lock before calling this:
        # polling, bounded BUSY waits, and first-frame probes share recovery.
        if frame_deadline is not None and time.monotonic() >= frame_deadline:
            return None
        # The upstream watchdog recursively calls _do_get_frame after close().
        # Only the outer request owns recovery; recursion shares its budget.
        if getattr(self, "_ok_bd2_frame_request_active", False):
            return original_do_get_frame(self, frame_deadline=frame_deadline)
        self._ok_bd2_frame_request_active = True
        try:
            return _recover_frame_once(self, frame_deadline, original_do_get_frame)
        finally:
            self._ok_bd2_frame_request_active = False

    def read_mapped_bgr_frame(self, mapinfo):
        mapped = np.ctypeslib.as_array(
            ctypes.cast(mapinfo.pData, PBYTE),
            (self.last_size.Height, mapinfo.RowPitch // 4, 4),
        )[:, :self.last_size.Width]
        # Copy before Unmap and remove alpha in one pass; OCR and templates
        # receive owned, contiguous BGR data rather than a strided BGRA view.
        return cv2.cvtColor(mapped, cv2.COLOR_BGRA2BGR)

    capture_class.__init__ = stable_init
    capture_class.start_or_stop = stable_start_or_stop
    capture_class.frame_arrived_callback = stable_frame_arrived_callback
    capture_class.close = stable_close
    capture_class.read_mapped_frame = read_mapped_bgr_frame
    if original_do_get_frame is not None:
        capture_class._do_get_frame = recovering_get_frame
    setattr(capture_class, _WGC_PATCH_MARKER, True)


def enable_windows_10_wgc() -> None:
    ok.windows_graphics_available = _windows_graphics_available
    ok_window.windows_graphics_available = _windows_graphics_available
    capture_update.windows_graphics_available = _windows_graphics_available

    from ok.device.capture_methods.hwnd_window import HwndWindow
    from ok.device.capture_methods.windows_graphics import (
        WindowsGraphicsCaptureMethod,
    )

    patch_hwnd_capture_target_signature(HwndWindow)
    patch_windows_graphics_capture_class(WindowsGraphicsCaptureMethod)
    capture_update._capture_can_produce_frame = _capture_can_produce_visible_frame
