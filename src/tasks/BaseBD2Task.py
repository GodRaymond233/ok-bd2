import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from time import monotonic
from typing import Any, Callable
from weakref import ref

import cv2
import numpy as np
from ok import BaseTask, Box, Logger
from ok.device.interaction_methods.child_session import ChildSessionInteraction
from ok.task.exceptions import FinishedException, TaskDisabledException
from PIL import Image

from src.compat.windows_graphics import WGC_MIN_CAPTURE_SIZE
from src.diagnostics.runtime import (
    FAILURE_FRAME_SUFFIXES,
    capture_failure_frame,
    observe_frame,
    observe_run,
    phase_changed,
    task_error,
    task_stopped,
)
from src.interaction.BD2Interaction import (
    BD2Interaction,
    InputTargetChanged,
    PointerInputInterrupted,
    UnsentInputRetry,
    retry_unsent_step,
)
from src.scene.BD2Scene import BD2Scene
from src.tasks.pvp_background import (
    BACKGROUND_INDICATOR_ROI,
    is_mirror_wars_repeat_result,
    recent_cartridge_state,
    stop_auto_battle_cancel_point,
)
from src.tasks.task_notifications import log_task_completion
from src.utils import task_vision
from src.utils.activity_screen import ActivityScreen
from src.utils.calibration import HD_720
from src.utils.home_confirmation import (
    HOME_ANNOUNCEMENT_CLEAR_RELATIVE_POINT,
    HOME_DIMMED_P95_THRESHOLD_DEFAULT,
    HOME_LEFT_COLUMN_OCR_RELATIVE_ROI,
    HOME_LEFT_COLUMN_REQUIRED_HITS,
    RETURN_HOME_ANNOUNCEMENT_MAX_CLICKS,
    SCENE_HOME_BUTTON_STABILITY_RATIO,
    home_gacha_ocr_matches,
    home_left_column_hits,
    home_left_column_p95_brightness,
    home_popup_kind,
    home_popup_target,
    home_temporary_announcement_detected,
    login_reward_calendar,
    modal_backdrop_point,
    modal_cancel_point,
    modal_close_point,
    modal_dismiss_text_point,
    modal_overlay_dimmed,
    modal_overlay_p95,
    modal_panel_bbox,
    near_home_purchase,
    news_back_point,
    news_page_detected,
    read_home_announcement,
    read_home_center,
    read_home_signals,
    scene_fixed_home_point,
    scene_home_button_point,
    wide_upper_right_button_at,
)
from src.utils.image_utils import (
    best_pixel_valid_match,
    masked_zncc,
    pixel_similarity,
    read_template_image,
    resize_mask,
    resize_template,
    template_match_response,
    to_gray,
)
from src.utils.network_spinner import (
    NETWORK_IDLE_FRAMES,
    NETWORK_IDLE_TIMEOUT,
    network_spinner_visible,
)
from src.utils.ocr_utils import normalize_ocr_text, ocr_box_center
from src.utils.repeated_action import RepeatedAction
from src.utils.template_resolution import offline_template_scale
from src.utils.user_action_hint import report_user_action
from src.utils.vision_models import TemplateSpec

logger = Logger.get_logger(__name__)
_BACKGROUND_HOME_TASK = ContextVar("bd2_background_home_task", default=None)
PROBE_OUTPUT_DIR = Path("probe_outputs")
CARTRIDGE_RECENT_ENTRY_POINT = (0.7875, 0.9111111111111111)
RECENT_CARTRIDGE_SPECIAL_PAGE_SECONDS = 3.0
# Observe home this long before each repeat; the second gap outlasts a slow request.
RECENT_ENTRY_LOST_PAUSES = (2.0, 12.0)
RECENT_CARTRIDGE_SPECIAL_PAGE_MAX_ACTIONS = 3
FIEND_HUNT_REWARD_TITLE = "魔兽追踪者赛季奖励"
FIEND_HUNT_REWARD_DISMISS_TEXT = "奖励已发放至背包"
GOLDEN_ARENA_REWARD_TITLE = "黄金竞技场体验赛季"
GOLDEN_ARENA_REWARD_DISMISS_TEXT = "奖励已通过邮件发放"
RECENT_PVP_CARTRIDGE_TEMPLATE_FILE = "cartridge-image2-left-lower-cutout.png"
RECENT_PVP_CARTRIDGE_TEMPLATE_THRESHOLD = 0.95
RECENT_PVP_CARTRIDGE_PIXEL_THRESHOLD = 0.95
RECENT_PVP_CARTRIDGE_ZNCC_THRESHOLD = 0.85
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "recognition-assets" / "template-assets"
# Shared lock for task instances whose ``__init__`` never ran (object.__new__);
# see ``BaseBD2Task._task_info_lock``.
_INFO_FALLBACK_LOCK = threading.RLock()


OVERLAY_CLEAR_FRAMES = 2

# 场景界面「房子 + H」返回控件单次调用最多点几次（点完由下一轮 _home_scan 复核）。
SCENE_HOME_MAX_CLICKS = 3
# 签到卡点击后等待画面变化的时间；超过后最多补点一次。
LOGIN_CALENDAR_RESPONSE_SECONDS = 2.0
NEWS_PAGE_BACK_MAX_CLICKS = 3

# back_return_bar_arrow.png 是整条左上古返回条（218x76 @1080p），
# 可点的 ‹ 箭头在模板内 (0.79, 0.49)，不是几何中心。
TOP_LEFT_BACK_CHEVRON_RATIO = (0.79, 0.49)


RANK_OVERLAY_TITLES = ("恭喜晋级", "段位下滑")


@dataclass
class _PendingOverlay:
    title: str | None = None
    clear_frames: int = 0
    has_clicked: bool = False

    def observe(self, title: str | None, *, is_readable: bool) -> str | None:
        """Track presence; return a closed title only after consecutive readable clear frames."""
        if title is not None:
            if title != self.title:
                self.has_clicked = False
            self.title = title
            self.clear_frames = 0
            return None
        if self.title is None:
            return None
        self.clear_frames = self.clear_frames + 1 if is_readable else 0
        if self.clear_frames < OVERLAY_CLEAR_FRAMES:
            return None
        closed_title = self.title
        self.title = None
        self.clear_frames = 0
        self.has_clicked = False
        return closed_title


class CartridgeSpecialPageResult(Enum):
    SQUARE_REACHED = "square_reached"
    ABSENT = "absent"
    HANDLED = "handled"
    BLOCKED = "blocked"
    STOP_DIALOG_CANCELLED = "stop_dialog_cancelled"
    BLOCKED_BG_RUNNING = "blocked_bg_running"
    REPEAT_RESULT_SEEN = "repeat_result_seen"


@dataclass(eq=False)
class _HomeModalClose:
    bbox: tuple[int, int, int, int] | None
    point: tuple[float, float]
    action: str
    sample: np.ndarray
    advertisement: str | None = None

    def key(self, frame_height):
        panel = tuple(round(v / frame_height, 2) for v in self.bbox) if self.bbox else None
        return self.action, bool(self.advertisement), tuple(round(v, 2) for v in self.point), panel

    def panel_changed(self, previous: np.ndarray) -> bool:
        difference = cv2.absdiff(self.sample, previous)
        return float(np.mean(difference)) > 3 or float(np.mean(difference > 20)) > .03

    @staticmethod
    def sample_panel(frame, bbox):
        if bbox:
            x, y, width, height = bbox
            region = frame[y:y + height, x:x + width]
        else:
            h, w = frame.shape[:2]
            region = frame[h // 4:h - h // 4, w // 4:w - w // 4]
            if region.size == 0:
                region = frame
        return cv2.resize(to_gray(region), (48, 32), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class RecentPvpCartridgeMatch:
    score: float = -1.0
    pixel_score: float = -1.0
    zncc_score: float = -1.0
    position: tuple[int, int] = (0, 0)
    size: tuple[int, int] = (0, 0)

    @property
    def passed(self) -> bool:
        return (
            self.score >= RECENT_PVP_CARTRIDGE_TEMPLATE_THRESHOLD
            and self.pixel_score >= RECENT_PVP_CARTRIDGE_PIXEL_THRESHOLD
            and self.zncc_score >= RECENT_PVP_CARTRIDGE_ZNCC_THRESHOLD
        )


class HomeModalStuck(RuntimeError):
    """The home overlay is still intercepting input after bounded dismiss attempts."""


class FrameContextUnstable(TimeoutError):
    input_not_dispatched = True


class GameFrameUnavailable(RuntimeError):
    """The capture completed without a game frame."""


class BaseBD2Task(BaseTask):
    DEFAULT_MOVE = False
    return_home_after_run = True
    _last_home_overlay_click_ns = None

    def _ocr_boxes(self, rows, box, match, scale_factor, threshold):
        # ok-script uses only the first and third corners. For steep text their
        # diagonal can collapse even though the quadrilateral has positive area.
        def corrected_rows():
            for pos, text, confidence in rows:
                if len(pos) == 4 and (
                    round(pos[2][0] - pos[0][0]) <= 0 or round(pos[2][1] - pos[0][1]) <= 0
                ):
                    xs, ys = zip(*pos, strict=True)
                    pos = ((min(xs), min(ys)), None, (max(xs), max(ys)))
                yield pos, text, confidence

        return super()._ocr_boxes(corrected_rows(), box, match, scale_factor, threshold)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "run" in cls.__dict__:
            cls.run = observe_run(cls.run)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = False
        self.scene: BD2Scene | None = None
        self._last_interval_action_time = {}
        self._action_interval_lock = threading.Lock()
        # ``task.info`` is a plain dict shared between the TaskExecutor worker
        # thread (info_set/info_clear/log_* and DailyBatchTask child resets)
        # and UI/diagnostics readers.  All mutations go through the mutators
        # below, which serialize on this lock so readers can take a consistent
        # copy via ``info_snapshot``/``task_info_snapshot``.  ``run_task_by_class``
        # rebinds ``task.info`` as a raw attribute, so every locked section must
        # re-read the attribute instead of caching the dict.
        self._info_lock = threading.RLock()
        self._last_home_announcement_clear_at = 0.0
        self._recent_pvp_cartridge_template_cache: (
            tuple[np.ndarray, np.ndarray] | None
        ) = None
        self.default_config.update(
            {
                "识别成功后等待秒数": 1.0,
                "后台PVP经珍藏集绕行": True,
            }
        )
        self.config_description.update(
            {
                "识别成功后等待秒数": "识别成功后，执行下一步点击或切换操作前等待多久。",
            }
        )
        self.config_type["后台PVP经珍藏集绕行"] = {"hidden": True}

    def _cfg_value(self, key: str, fallback: Any = None) -> Any:
        config = getattr(self, "config", None)
        if config is not None and key in config:
            return config[key]
        defaults = getattr(self, "default_config", None)
        if defaults is not None and key in defaults:
            return defaults[key]
        return fallback

    def cfg_bool(self, key: str, default: bool = False) -> bool:
        """Read a boolean setting from task config with default_config fallback.

        @param key Configuration key name.
        @param default Fallback value when the key is absent.
        @returns Boolean configuration value.
        """
        return bool(self._cfg_value(key, default))

    def cfg_int(self, key: str, default: int = 0) -> int:
        """Read an integer setting from task config with default_config fallback.

        @param key Configuration key name.
        @param default Fallback value when the key is absent.
        @returns Integer configuration value.
        """
        return int(self._cfg_value(key, default))

    def cfg_float(self, key: str, default: float = 0.0) -> float:
        """Read a floating-point setting from task config with default_config fallback.

        @param key Configuration key name.
        @param default Fallback value when the key is absent.
        @returns Float configuration value.
        """
        return float(self._cfg_value(key, default))

    def _resolve_ocr_threshold(
        self,
        *fallback_keys: str,
        default: float = 0.2,
    ) -> float:
        config = getattr(self, "config", None) or {}
        own_key = getattr(self, "ocr_threshold_key", None)
        candidate_keys = (*( (own_key,) if own_key else () ), *fallback_keys)
        for key in candidate_keys:
            if key in config:
                return float(config[key])
        defaults = getattr(self, "default_config", None) or {}
        if own_key and own_key in defaults:
            return float(defaults[own_key])
        return default

    def log_completion(self, message: str) -> None:
        """Publish a completion popup unless this task is running as a batch child."""

        log_task_completion(self, message)

    def log_error(self, *args, **kwargs):
        task_error()
        return super().log_error(*args, **kwargs)

    def _task_info_lock(self) -> threading.RLock:
        """The per-instance info lock, or a shared fallback for odd instances.

        Tests routinely build tasks via ``object.__new__`` without running
        ``__init__``; those instances have no ``_info_lock`` yet still go through
        these overrides, so they fall back to one process-wide lock instead of
        raising ``AttributeError``.
        """
        lock = self.__dict__.get("_info_lock")
        return _INFO_FALLBACK_LOCK if lock is None else lock

    def info_clear(self) -> None:
        with self._task_info_lock():
            super().info_clear()

    def info_incr(self, key, inc=1):
        with self._task_info_lock():
            return super().info_incr(key, inc)

    def info_add_to_list(self, key, item):
        with self._task_info_lock():
            return super().info_add_to_list(key, item)

    def info_set(self, key, value):
        if _BACKGROUND_HOME_TASK.get() is self:
            return None
        with self._task_info_lock():
            changed = (
                key in ("状态", "阶段", "当前阶段", "当前子任务")
                and self.info.get(key) != value
            )
            result = super().info_set(key, value)
        if changed:
            phase_changed(key, value)
        return result

    def info_add(self, key, count=1):
        with self._task_info_lock():
            return super().info_add(key, count)

    def info_snapshot(self) -> dict:
        """A consistent point-in-time copy of ``self.info``.

        The copy is taken under the same lock as every mutator, so it can never
        observe a half-applied update or hit "dictionary changed size during
        iteration".  ``self.info`` is re-read inside the lock because
        ``run_task_by_class`` rebinds the attribute as a whole.
        """
        with self._task_info_lock():
            return dict(getattr(self, "info", None) or {})

    @property
    def capture_method_name(self) -> str:
        capture_method = getattr(self.executor.device_manager, "capture_method", None)
        return str(capture_method) if capture_method is not None else "<none>"

    def capture_frame(self, screenshot_name: str | None = None):
        """Capture one frame under a stable game window and input context.

        @param screenshot_name Optional file stem under ``probe_outputs`` to save the frame.
        @returns Captured BGR/BGRA frame array.
        @raises FrameContextUnstable When the window/input context keeps changing during capture.
        @raises GameFrameUnavailable When capture returns ``None`` (e.g., undersized client window).
        """
        for _attempt in range(3):
            self._ensure_input_desktop()
            context = self._input_target_context()
            frame = self.next_frame()
            self._ensure_input_desktop()
            if context == self._input_target_context():
                self._frame_input_context = context
                break
        else:
            raise FrameContextUnstable("截图期间游戏窗口或输入环境反复变化，未取得可用游戏画面。")
        if frame is None:
            message = self._missing_frame_message()
            if "小于最低要求" in message:
                report_user_action(self, message)
            raise GameFrameUnavailable(message)

        observe_frame(self, frame)
        scene = getattr(self.executor, "scene", None)
        if (scene is not None and self in self.executor.onetime_tasks
                and self.executor.is_executor_thread()):
            scene.observe_home(self.executor, frame)
        height, width = frame.shape[:2]
        self.info_set("截图方式", self.capture_method_name)
        self.info_set("游戏分辨率", f"{width}x{height}")
        if screenshot_name:
            self.save_frame(screenshot_name, frame)
        return frame

    def _missing_frame_message(self) -> str:
        """Name an undersized client area, because WGC refuses it until it is restored."""
        message = "未能从 BD2 截取画面。"
        window = getattr(getattr(self.executor, "device_manager", None), "hwnd_window", None)
        width, height = getattr(window, "width", 0), getattr(window, "height", 0)
        if not all(type(value) is int and value > 0 for value in (width, height)):
            return message
        min_width, min_height = WGC_MIN_CAPTURE_SIZE
        if width >= min_width and height >= min_height:
            return message
        return (
            f"{message}游戏画面当前为 {width}×{height}，小于最低要求 {min_width}×{min_height}。"
            "请把游戏窗口恢复到 1920×1080 后重新开始任务。"
        )

    def _input_target_context(self):
        interaction = getattr(self.executor, "interaction", None)
        context = getattr(interaction, "target_context", None)
        return getattr(self, "_input_wait_seconds", 0.0), context() if context else None

    def save_frame(self, name: str, frame) -> Path:
        if name.endswith(FAILURE_FRAME_SUFFIXES):
            capture_failure_frame(self, name, frame)
        PROBE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = PROBE_OUTPUT_DIR / f"{name}.png"
        if frame.ndim == 2:
            image = Image.fromarray(frame)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA))
        elif frame.ndim == 3 and frame.shape[2] == 3:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            raise ValueError(f"Unsupported screenshot frame shape: {frame.shape}")
        image.save(output_path)
        self.info_set("截图文件", str(output_path))
        return output_path

    def ocr_frame(self, frame=None, threshold: float = 0.2, screenshot: bool = False):
        frame = frame if frame is not None else self.capture_frame()
        boxes = self.ocr(frame=frame, threshold=threshold, log=True, screenshot=screenshot)
        texts = [box.name for box in boxes if getattr(box, "name", "")]
        self.info_set("OCR 文本数量", len(texts))
        self.info_set("OCR 文本", ", ".join(texts[:30]))
        return boxes

    def write_probe_text(
        self,
        name: str,
        lines: list[str],
        info_label: str = "OCR 文本文件",
    ) -> Path:
        PROBE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = PROBE_OUTPUT_DIR / name
        output_path.write_text("\n".join(lines), encoding="utf-8")
        self.info_set(info_label, str(output_path))
        return output_path

    def click(
        self,
        x: int | float | Box | list[Box] = -1,
        y=-1,
        move_back=None,
        name=None,
        interval=-1,
        move=None,
        down_time=0.02,
        after_sleep=0,
        key="left",
        hcenter=False,
        vcenter=False,
        action_name=None,
    ) -> Any:
        if action_name is not None:
            if not self._check_action_interval(action_name, interval):
                return False
            interval = -1

        if move is None:
            move = self.DEFAULT_MOVE
        if move_back is None:
            move_back = move

        return super().click(
            x,
            y,
            move_back=move_back,
            name=name,
            interval=interval,
            move=move,
            down_time=down_time,
            after_sleep=after_sleep,
            key=key,
            hcenter=hcenter,
            vcenter=vcenter,
        )

    def operate(self, func: Callable, block: bool = True, restore_cursor: bool = True):
        interaction = getattr(self.executor, "interaction", None)
        if interaction is not None and hasattr(interaction, "operate"):
            if hasattr(interaction, "wait_for_input"):
                return interaction.operate(
                    func, block=block, restore_cursor=restore_cursor,
                    input_wait=self._wait_for_input,
                    input_status=lambda message: self.info_set("输入状态", message),
                )
            return interaction.operate(func, block=block, restore_cursor=restore_cursor)
        return func()

    def _wait_for_input(self, seconds: float) -> None:
        # TaskExecutor.sleep also waits for capture readiness. Cursor access
        # needs its own bounded wait when Windows switches input desktops.
        self.executor.check_enabled()
        started = monotonic()
        try:
            if self.executor.exit_event.wait(seconds):
                raise FinishedException()
        finally:
            self._input_wait_seconds = (
                getattr(self, "_input_wait_seconds", 0.0) + monotonic() - started
            )
        self.executor.check_enabled()
        self.executor.reset_scene(check_enabled=False)

    def _ensure_input_desktop(self) -> None:
        interaction = getattr(self.executor, "interaction", None)
        if interaction is not None and hasattr(interaction, "wait_for_input"):
            interaction.wait_for_input(
                self._wait_for_input,
                lambda message: self.info_set("输入状态", message),
            )

    def _active_time(self, clock=monotonic) -> float:
        """UI deadlines exclude bounded waits for the Windows input desktop."""
        return clock() - getattr(self, "_input_wait_seconds", 0.0)

    def auto_return_home_cooldown_remaining(self) -> float:
        """Return remaining seconds before the next real home-return attempt."""
        return max(
            0.0,
            float(getattr(self, "_auto_return_home_cooldown_until", 0.0))
            - monotonic(),
        )

    def recover_daily_home(self) -> bool:
        """Confirm the safe boundary before continuing an independent daily task."""
        token = _BACKGROUND_HOME_TASK.set(self)
        try:
            # Read-only confirmation is allowed even during the click-recovery cooldown.
            if self._frame_confirms_home(self.capture_frame(), "日常主页"):
                return True
            return self.auto_return_main_home(notify_failure=False)
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.log_warning(f"日常恢复主页失败：{exc}")
            return False
        finally:
            _BACKGROUND_HOME_TASK.reset(token)

    def finish_gameplay_at_home(self) -> bool:
        """Try to restore home without rewriting the completed task's result.

        @returns True when already home, disabled, or home recovery succeeds.
        """
        if not self.return_home_after_run or not bool(self.config.get("启用", True)):
            return True
        return self.recover_daily_home()

    @staticmethod
    def _check_activity_return_progression(last_activity_action: str, activity) -> str | None:
        action = activity[0] if activity else None
        if last_activity_action == "退出活动主页":
            expected = action == last_activity_action
        elif last_activity_action.endswith("列表"):
            expected = action in (last_activity_action, "退出活动主页")
        else:
            expected = action == last_activity_action or bool(
                action and action.endswith("列表")
            )
        if not expected:
            return f"{last_activity_action}后未确认下一页。"
        return None

    def _step_activity_return_control(
        self, activity, activity_clicks: dict, settle: float, trace, input_retry: UnsentInputRetry,
    ) -> tuple[str, str | None, UnsentInputRetry]:
        from src.tasks.ActivityDailyTask import ActivityDailyTask, activity_ap_needs_review

        get_task = getattr(getattr(self, "_executor", None), "get_task_by_class", None)
        daily = get_task(ActivityDailyTask) if get_task else None
        if activity_ap_needs_review(getattr(daily, "config", {})):
            return "abort_ap", "活动快速战斗仍待核对，保留当前页面。", input_retry
        action, point = activity
        if trace is not None:
            trace.update(control=action, located=point is not None)
        if activity_clicks.get(action, 0) >= 2:
            return "break", f"{action}已点击两次，仍未确认离开。", input_retry
        if point is None:
            return "break", f"已识别活动页面，但未确认可用的{action}按钮。", input_retry
        try:
            self.sleep(0.35)
            probe = self._activity_return_control(self.capture_frame())
            if probe is None or probe[0] != action:
                return "skip", None, input_retry
            fresh_point = probe[1]
            if fresh_point is None or max(
                abs(current - previous) for current, previous in zip(fresh_point, point)
            ) > 0.015:
                return "skip", None, input_retry
            input_retry.call(
                self.operate_click,
                *fresh_point,
                name=f"自动返回主页-{action}",
                after_sleep=settle,
                require_fresh_target=True,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            if input_retry.allow(exc):
                self.info_set("自动返回主页", "点击未发送，重新识别返回控件")
                self.sleep(0.5)
                return "retry", None, input_retry
            return "break", f"{action}失败：{exc}", input_retry
        activity_clicks[action] = activity_clicks.get(action, 0) + 1
        if trace is not None:
            target = (
                "游戏主页" if action == "退出活动主页"
                else "活动主页" if action.endswith("列表")
                else "活动战斗列表"
            )
            trace.update(last_action=action, expected=target, clicks=dict(activity_clicks))
        return "acted", action, UnsentInputRetry()

    def _step_house_or_scene_return(
        self, step: int, scene_clicks: int, settle: float, input_retry: UnsentInputRetry,
    ) -> tuple[str, str | None, int, UnsentInputRetry]:
        # 抽抽乐偶发漏识别会把“主页”误判成非主页；先多帧复核主页。
        first_point = getattr(self, "_scene_home_point", None)
        probe_point = None
        probe_frame = None
        for _ in range(2):
            self.sleep(0.4)
            try:
                probe_frame = self.capture_frame()
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as exc:
                return "break", f"复核截图失败：{exc}", scene_clicks, input_retry
            probe_home, probe_house = self._home_scan(probe_frame)
            if probe_home:
                self._auto_return_home_cooldown_until = 0.0
                return "home", None, scene_clicks, input_retry
            if not probe_house:
                return "break", "房子按钮信号不稳定，安全停止，不点击。", scene_clicks, input_retry
            probe_point = getattr(self, "_scene_home_point", None)

        frame = probe_frame
        house_match = self._match_house_button(frame)
        is_scene_point = False
        if house_match is not None:
            frame_h, frame_w = frame.shape[:2]
            x = (house_match.position[0] + house_match.size[0] // 2) / max(1, frame_w)
            y = (house_match.position[1] + house_match.size[1] // 2) / max(1, frame_h)
            detail = f"房子图像 @({house_match.position[0]},{house_match.position[1]})"
        else:
            if scene_clicks >= SCENE_HOME_MAX_CLICKS:
                return (
                    "break",
                    f"场景返回控件已点击 {scene_clicks} 次仍未回到主页，停止。",
                    scene_clicks,
                    input_retry,
                )
            point = self._stable_scene_point(first_point, probe_point)
            if point is None:
                return (
                    "break",
                    "场景返回控件位置前后不一致，安全停止，不点击。",
                    scene_clicks,
                    input_retry,
                )
            x, y = point
            detail = f"场景返回控件 @({x * 100:.2f}%,{y * 100:.2f}%)"
            is_scene_point = True

        self.log_info(f"自动返回主页：第 {step} 步多帧复核确认非主页，点击{detail}。")
        try:
            input_retry.call(
                self.operate_click,
                x,
                y,
                name="自动返回主页-房子",
                after_sleep=settle,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            if input_retry.allow(exc):
                self.info_set("自动返回主页", "点击未发送，重新识别返回控件")
                self.sleep(0.5)
                return "retry", None, scene_clicks, input_retry
            return "break", f"点击房子按钮失败：{exc}", scene_clicks, input_retry
        if is_scene_point:
            scene_clicks += 1
        return "acted", None, scene_clicks, UnsentInputRetry()

    def auto_return_main_home(
        self,
        *,
        notify_failure: bool = True,
    ) -> bool:
        """自动返回主页面（仅主页明确 / 控件正面命中时才动作）。

        规则：
        - 主页判定使用同帧左列关键词、亮度和抽抽乐；已确认主页直接成功。
        - 活动页面按已确认的取消或返回控件逐级退出；有未核对的活动AP时保留现场。
        - 其他非主页页面优先用房子按钮图像识别，OCR ``H`` 仅作辅助；也可命中左上角
          “返回”模板。证据不足时安全停止，绝不盲点。
        - 重试过程只记普通日志；失败后进入冷却，避免连续弹系统提示。

        @param notify_failure Whether to emit a user notification on failure.
        @returns True when the main home screen is confirmed, False otherwise.
        """
        remaining = self.auto_return_home_cooldown_remaining()
        if remaining > 0:
            message = f"自动返回主页：失败冷却中，{remaining:.1f} 秒后重试。"
            self.info_set("自动返回主页", message)
            self.log_info(message)
            return False

        step_limit = int(self.config.get("自动返回主页最大步数", 6))
        settle = float(self.config.get("返回主页步间等待秒数", 2.5))
        acted = False
        scene_clicks = 0
        self._scene_home_point = None
        activity_clicks = {}
        last_activity_action = None
        trace = getattr(self, "_activity_exit_trace", None)
        input_retry = UnsentInputRetry()
        failure_reason = "未能确认主页或返回控件。"
        daily = _BACKGROUND_HOME_TASK.get() is self
        transition_reads = 2 if daily else 0
        back_screen = None

        step = 0
        while step < step_limit:
            step += 1
            try:
                frame = self.capture_frame()
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as exc:
                failure_reason = f"截图失败：{exc}"
                break

            signals = self._read_home_confirmation_signals(frame, "自动返回主页")
            if trace is not None:
                trace.update(
                    home=signals[0],
                    left=signals[1],
                    p95=signals[2],
                    gacha=home_gacha_ocr_matches(signals[3]),
                )
            is_home, has_house_hint = self._home_scan(frame, signals)
            if is_home:
                self._auto_return_home_cooldown_until = 0.0
                if acted:
                    self.log_info("自动返回主页：已回到主页。")
                return True

            # 同一返回条可能跨页存在。页面还在原地时只复读，共用本轮的步数。
            if back_screen is not None:
                current = _HomeModalClose.sample_panel(frame, None)
                if np.mean(cv2.absdiff(current, back_screen)) < 3:
                    if not transition_reads:
                        failure_reason = "点击左上返回后画面仍未变化。"
                        break
                    transition_reads -= 1
                    self.sleep(.5)
                    continue
                back_screen = None

            activity = self._activity_return_control(frame)
            if last_activity_action is not None:
                progression_error = self._check_activity_return_progression(
                    last_activity_action, activity
                )
                if progression_error is not None:
                    failure_reason = progression_error
                    break
            if activity is not None:
                status, detail, input_retry = self._step_activity_return_control(
                    activity, activity_clicks, settle, trace, input_retry
                )
                if status == "abort_ap":
                    return self._finish_auto_return_failure(detail, notify=notify_failure)
                if status == "break":
                    failure_reason = detail
                    break
                if status == "retry":
                    step -= 1
                elif status == "acted":
                    last_activity_action = detail
                    acted = True
                continue

            if self.dismiss_home_announcement(frame, signals, "自动返回主页"):
                acted = True
                continue

            # 深色弹窗（我的小屋→分享设置这类）既没有右上角 ✕、面板又不亮，
            # 必须先关掉它：它挡住整屏，后面点房子/返回箭头都会被遮罩吞掉。
            if self.dismiss_blocking_modal(frame, context="自动返回主页"):
                acted = True
                continue

            if has_house_hint:
                status, detail, scene_clicks, input_retry = self._step_house_or_scene_return(
                    step, scene_clicks, settle, input_retry
                )
                if status == "home":
                    return True
                if status == "break":
                    failure_reason = detail
                    break
                if status == "retry":
                    step -= 1
                else:
                    acted = True
                continue

            try:
                clicked_back = self._click_top_left_back(frame, step)
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as exc:
                return self._finish_auto_return_failure(
                    f"左上返回失败：{exc}", notify=notify_failure,
                )
            if clicked_back:
                if daily:
                    back_screen = _HomeModalClose.sample_panel(frame, None)
                self.sleep(settle)
                acted = True
                continue

            # 新闻/公告整页这类铺满全屏的子页：只有左上角箭头能退出，
            # 上面两条通用信号都命中不了，用 OCR 标题做最后一次确认。
            if self.dismiss_fullscreen_news_page(frame, context="自动返回主页"):
                self.sleep(settle)
                acted = True
                continue
            if getattr(self, "_news_page_back_exhausted", False):
                return self._finish_auto_return_failure(
                    "新闻/公告页返回次数已用尽。", notify=notify_failure,
                )

            if transition_reads and step < step_limit:
                transition_reads -= 1
                self.sleep(.5)
                continue
            failure_reason = (
                "未确认到主页，也未正面识别到房子按钮或左上角返回控件。"
            )
            break
        else:
            failure_reason = f"{step_limit} 步内未回到主页。"

        if acted and self._confirm_home_after_return_action():
            return True

        return self._finish_auto_return_failure(
            failure_reason,
            notify=notify_failure,
        )

    def _activity_return_control(self, frame):
        """Recognize the event header before OCRing possible event exit controls."""
        try:
            header = ActivityScreen(frame, self.ocr(
                x=0.10, y=0.012, to_x=0.88, to_y=0.09, target_height=1080,
                frame=frame, threshold=0.55, name="活动页面标题", log=False,
            ))
            if not (header.menu_header or header.activity_mode):
                return None
            boxes = self.ocr(
                frame=frame, threshold=0.55, target_height=1080, name="活动返回页面", log=False,
            )
            return ActivityScreen(frame, boxes).home_return_control
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return None

    def _confirm_home_after_return_action(self) -> bool:
        """Confirm the final return click instead of relying on another loop step."""
        timeout = max(
            0.0,
            float(self.config.get("返回主页动作确认秒数", 5.0)),
        )
        deadline = monotonic() + timeout
        previous = None
        passive_frames_left = 2
        initial_click = self._last_home_overlay_click_ns
        while True:
            try:
                frame = self.capture_frame()
            except (TaskDisabledException, FinishedException):
                raise
            except Exception:
                return False
            if frame is None:
                return False
            signals = self._read_home_confirmation_signals(frame, "返回主页收尾")
            trace = getattr(self, "_activity_exit_trace", None)
            if trace is not None:
                trace.update(home=signals[0], left=signals[1], p95=signals[2],
                             gacha=home_gacha_ocr_matches(signals[3]),
                             overlay_clicked=self._last_home_overlay_click_ns != initial_click)
            if signals[0]:
                self._auto_return_home_cooldown_until = 0.0
                self.log_info("自动返回主页：已回到主页。")
                return True
            if monotonic() < deadline:
                if not self.dismiss_home_announcement(frame, signals, "返回主页收尾"):
                    self.dismiss_blocking_modal(frame, context="自动返回主页收尾")
            elif self._last_home_overlay_click_ns != initial_click:
                passive_frames_left -= 1
                if passive_frames_left == 0:
                    return False
            else:
                observation = self._late_home_announcement(frame, signals)
                if trace is not None:
                    trace["late_announcement"] = observation is not None
                if observation is None:
                    return False
                identity, close = observation
                if previous is None:
                    previous = identity, close.sample
                else:
                    if identity != previous[0] or close.panel_changed(previous[1]):
                        return False
                    self._dismiss_home_modal_close(
                        close, frame.shape[0], "返回主页收尾连续两帧确认公告",
                    )
                    if self._last_home_overlay_click_ns == initial_click:
                        return False
            self.sleep(0.5)

    def _late_home_announcement(self, frame, signals):
        _, hits, brightness, gacha = signals
        threshold = self._home_p95_threshold()
        if (0 < hits < HOME_LEFT_COLUMN_REQUIRED_HITS and frame.shape[0] <= HD_720.height
                and brightness < threshold and home_gacha_ocr_matches(gacha)):
            left = self._shared_vision().ocr_text(
                frame, "返回主页收尾 左列复读", relative_roi=HOME_LEFT_COLUMN_OCR_RELATIVE_ROI,
                ocr_scale=2.0,
            )
            hits = home_left_column_hits(left)
        if not home_temporary_announcement_detected(
            left_hits=hits, required_left_hits=HOME_LEFT_COLUMN_REQUIRED_HITS,
            brightness=brightness, brightness_threshold=threshold,
            gacha_ocr_text=gacha,
        ):
            return None
        bbox = modal_panel_bbox(frame)
        if home_left_column_p95_brightness(frame, bbox) >= threshold:
            return None
        _, update_notice, advertisement = read_home_announcement(
            frame, self._shared_vision(), gacha, dimmed_home=True,
        )
        if bbox is None and advertisement != "loading":
            return None
        if not (update_notice or advertisement):
            return None
        close = self._home_modal_close_target(
            frame, bbox, dimmed_home=True, advertisement=None if update_notice else advertisement,
        )
        if close is None:
            return None
        identity = (frame.shape[:2], update_notice, advertisement, close.key(frame.shape[0]))
        return identity, close

    def _finish_auto_return_failure(self, reason: str, *, notify: bool) -> bool:
        cooldown = max(
            0.0,
            float(self.config.get("自动返回主页失败冷却秒数", 30.0)),
        )
        self._auto_return_home_cooldown_until = monotonic() + cooldown
        message = f"自动返回主页：{reason}"
        if cooldown > 0:
            message += f"（{cooldown:.0f} 秒内不再自动重试）"
        self.info_set("自动返回主页", message)
        self.log_warning(message, notify=notify)
        return False

    def _match_central_template(self, frame, spec: TemplateSpec, *, min_size: int = 8):
        cache = self.__dict__.setdefault("_central_template_cache", {})

        def loader(_template_dir, template_spec):
            loaded = task_vision.load_template(TEMPLATE_DIR, template_spec, cache=cache)
            return loaded[0], loaded[1]

        return task_vision.match_template(
            frame,
            spec,
            self.config,
            TEMPLATE_DIR,
            cache=cache,
            min_size=min_size,
            loader=loader,
        )

    def _match_house_button(self, frame):
        """用专门的 1080p 基准模板识别右上角小房子按钮。"""
        try:
            threshold = float(self.config.get("返回主页房子模板阈值", 0.85))
            spec = TemplateSpec(
                name="return_home_house_button_alpha",
                # 2026-11-16 重建：旧模板 return_home_house_button.png 是带白色
                # 背景的截图裁切（没有 alpha），在「我的小屋」里对右上角
                # 「⚙ 分享设置」白色胶囊按钮误命中 0.973 @3562,84，点下去会
                # 打开分享设置弹窗 → 退不出来 → 整批日常中止。
                # 新模板只保留图标白色笔画的 alpha（房子+齿轮），白底不再参与
                # 匹配：主页帧 1.000，我的小屋/分享设置弹窗均未命中。
                # 旧文件仍被跑图跑商（箱庭主页房子按钮）引用，故另存新名。
                file_name="return_home_house_button_alpha.png",
                default_threshold=threshold,
                candidate_threshold=threshold,
                # 2026-11-16 实机标定：房子图标在 4K 帧 (3338,80)-(3418,156)，
                # 相对 x 0.869~0.890。旧 ROI 从 0.90 起，把整个按钮切掉了，
                # 于是匹配恒返回 -1.000，格鲁菲餐厅这类没有主页三信号的场景
                # 只能一路失败到「返回键兜底」中止整批任务。
                relative_roi=(0.820, 0.0, 1.0, 0.16),
                candidate_center_roi=(0.840, 0.0, 0.985, 0.13),
                scale_ratios=(0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15),
                min_pixel_score=0.70,
                min_zncc_score=0.70,
            )
            result = self._match_central_template(frame, spec, min_size=4)
            if result.score < threshold:
                self.info_set(
                    "返回主页房子模板",
                    f"未命中 {result.score:.3f}/{threshold:.3f}",
                )
                return None
            center_x = result.position[0] + result.size[0] // 2
            center_y = result.position[1] + result.size[1] // 2
            if wide_upper_right_button_at(frame, (center_x, center_y)):
                return None
            self.info_set(
                "返回主页房子模板",
                f"{result.score:.3f}/{threshold:.3f} @{center_x},{center_y}",
            )
            return result
        except RuntimeError as exc:
            missing = self.__dict__.setdefault(
                "_missing_return_home_templates",
                set(),
            )
            if "return_home_house_button_alpha" not in missing:
                missing.add("return_home_house_button_alpha")
                self.log_warning(f"自动返回主页：房子模板不可用：{exc}")
            return None
        except Exception as exc:
            self.log_warning(f"自动返回主页：房子模板匹配失败：{exc}")
            return None

    def _bd2_ocr_boxes(self, frame, name: str):
        try:
            return list(
                self.ocr(
                    frame=frame,
                    threshold=0.2,
                    log=False,
                    name=name,
                )
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return []

    def _home_scan(self, frame, signals=None) -> tuple[bool, bool]:
        """Confirm the global home page before looking for return controls."""
        if signals is None:
            signals = self._read_home_confirmation_signals(frame, "自动返回主页")
        if signals[0]:
            self._scene_home_point = None
            return True, False

        # 已知场景（格鲁菲餐厅）先认标题、再点固定比例点：同一个场景里回主页按钮
        # 位置不变，这样就不依赖按钮在亮桌布上的成像质量（2026-11-30 实机在
        # 2560x1440 的餐厅帧上几何判据认不出，任务因此中止整批日常）。
        fixed = self._scene_fixed_home_point(frame)
        if fixed is not None:
            self._scene_home_point = fixed
            self.info_set(
                "自动返回主页 固定返回点",
                f"{fixed[0] * 100:.2f}%,{fixed[1] * 100:.2f}%",
            )
            return False, True

        if self._match_house_button(frame) is not None:
            self._scene_home_point = None
            return False, True

        # 场景界面（格鲁菲餐厅等）右上角是「空心房子 + 白底黑 H 方块」，与主页
        # 「房子 + 齿轮」的设置按钮字形不同，模板匹配必然 -1.000（2026-11-16
        # 实机 4K 帧复现）。这里改用几何判据同时给出点击点，避免再有
        # 「有证据但没坐标」的分支去点固定百分比。
        point = scene_home_button_point(frame)
        if point is not None:
            height, width = frame.shape[:2]
            pixel = (round(point[0] * width), round(point[1] * height))
            if wide_upper_right_button_at(frame, pixel):
                point = None
        self._scene_home_point = point
        if point is not None:
            self.info_set(
                "自动返回主页 场景返回控件",
                f"{point[0] * 100:.2f}%,{point[1] * 100:.2f}%",
            )
            return False, True

        return False, False

    def _scene_fixed_home_point(self, frame) -> tuple[float, float] | None:
        """Read a known scene header and return its fixed return-home point."""
        try:
            boxes = self.ocr(
                x=0.0,
                y=0.0,
                to_x=0.30,
                to_y=0.14,
                target_height=1080,
                frame=frame,
                threshold=0.2,
                name="场景标题",
                log=False,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception:
            return None
        for box in boxes:
            point = scene_fixed_home_point(getattr(box, "name", ""))
            if point is not None:
                return point
        return None

    def _stable_scene_point(self, first, second) -> tuple[float, float] | None:
        """Return the averaged scene return point when two frames agree."""
        if first is None or second is None:
            return None
        limit = SCENE_HOME_BUTTON_STABILITY_RATIO
        if abs(first[0] - second[0]) > limit or abs(first[1] - second[1]) > limit:
            return None
        return ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0)

    def dismiss_home_modal_popup(
        self,
        frame,
        *,
        context: str = "自动返回主页",
        dimmed_home: bool = False,
        advertisement: str | None = None,
    ) -> bool:
        """Dismiss a verified home overlay and reconcile each dispatched click."""
        if frame is None:
            return False
        bbox = modal_panel_bbox(frame)
        close = self._home_modal_close_target(
            frame, bbox, dimmed_home=dimmed_home, advertisement=advertisement,
        )
        if close is None:
            self._home_modal_unlocated = bbox is not None
            if advertisement == "loading":
                self.info_set("主页弹窗", f"{context}：等待广告加载或关闭。")
                return False
            self.info_set("主页弹窗", f"{context}：面板 {bbox}，未定位到关闭叉号或安全关闭位置。")
            return False
        return self._dismiss_home_modal_close(close, frame.shape[0], context)

    def _home_modal_close_target(
        self, frame, bbox, *, dimmed_home, advertisement=None, calendar=False,
    ) -> _HomeModalClose | None:
        frame_h, frame_w = frame.shape[:2]
        # 加载中的同一张广告只尝试一次，保留素材加载完毕后的关闭机会。
        loading_ad = advertisement == "loading"
        previous = getattr(self, "_home_modal_before_click", None)
        if loading_ad and previous is not None and previous.advertisement == "loading":
            return None
        backdrop_only = advertisement == "paired" or loading_ad
        if calendar and bbox is not None:
            x, y, w, h = bbox
            backdrop_only = x <= 0 or y <= 0 or x + w >= frame_w or y + h >= frame_h
        point = None if backdrop_only else modal_close_point(bbox, frame_w, frame_h, frame=frame)
        action = "右上角关闭"
        if (not calendar and not backdrop_only and point is None
                and (bbox is not None or dimmed_home)):
            boxes = self._bd2_ocr_boxes(frame, "主页弹窗关闭文字")
            point = modal_dismiss_text_point(boxes, frame_w, frame_h, bbox)
            action = "关闭文字"
        verified_backdrop = (bbox is not None and (dimmed_home or backdrop_only)) or (
            dimmed_home and (calendar or loading_ad)
        )
        if point is None and verified_backdrop:
            point = modal_backdrop_point(frame, bbox, advertisement=bool(advertisement))
            action = "最左侧空白遮罩"
        if point is None:
            return None
        if action == "最左侧空白遮罩":
            try:
                boxes = self.ocr(frame=frame, threshold=.2, log=False, name="弹窗支付区域")
                if near_home_purchase(point, boxes, frame_w, frame_h):
                    return None
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as error:
                self.log_info(f"弹窗支付区域识别失败：{error}")
                return None

        sample = _HomeModalClose.sample_panel(frame, bbox)
        return _HomeModalClose(bbox, point, action, sample, advertisement)

    def _dismiss_home_modal_close(self, close, frame_h, context):
        bbox, point, action = close.bbox, close.point, close.action
        self._home_modal_unlocated = False
        now = monotonic()
        retry = getattr(self, "_home_modal_retry", None)
        previous = getattr(self, "_home_modal_before_click", None)
        if retry is None:
            retry = self._home_modal_retry = RepeatedAction()
        if previous is not None and close.panel_changed(previous.sample):
            retry.reset()
        key = close.key(frame_h)
        total = getattr(self, "_home_modal_clicks", 0)
        edges = getattr(self, "_home_modal_edge_clicks", 0)
        ads = getattr(self, "_home_modal_ad_clicks", 0)
        backdrop = action == "最左侧空白遮罩"
        remaining = 6 - total
        if backdrop:
            remaining = min(remaining, 5 - ads if close.advertisement else 2 - edges)
        if retry.observe(key) or remaining <= 0:
            message = f"{context}：已尝试关闭 {total} 次，请手动关闭主页弹窗。"
            self.info_set("主页弹窗", message)
            self._save_flow_diagnostic("home_modal_stuck")
            raise HomeModalStuck(message)
        if close.advertisement == "loading" and remaining == 1:
            self.info_set("主页弹窗", f"{context}：保留最后一次关闭机会，等待广告加载。")
            return True
        if now - float(getattr(self, "_last_home_modal_close_at", 0.0)) < 1.0:
            return True
        self.info_set("主页弹窗", f"{context}：面板 {bbox}，点击{action} {point}")
        self.log_info(f"{context}：点击{action} {point}，等待下一帧确认弹窗关闭。")
        input_retry = getattr(self, "_home_modal_input_retry", None)
        if input_retry is None:
            input_retry = self._home_modal_input_retry = UnsentInputRetry()
        try:
            dispatched = input_retry.call(
                self.operate_click, *point, name="主页弹窗关闭", after_sleep=0.6,
                require_fresh_target=True,
            )
        except InputTargetChanged as error:
            if not input_retry.allow(error):
                raise
            self.sleep(0.2)
            return True
        if dispatched is False:
            return False
        self._last_home_modal_close_at = monotonic()
        self._last_home_overlay_click_ns = time.monotonic_ns()
        self._home_modal_before_click = close
        self._home_modal_clicks = total + 1
        self._home_modal_edge_clicks = edges + int(backdrop and not close.advertisement)
        self._home_modal_ad_clicks = ads + int(backdrop and bool(close.advertisement))
        self._home_modal_input_retry = None
        retry.dispatched(key)
        return True

    def dismiss_blocking_modal(
        self,
        frame,
        *,
        context: str = "自动返回主页",
    ) -> bool:
        """关掉「深色、无 ✕」的模态弹窗（如 我的小屋 → 分享设置）。

        ``modal_panel_bbox`` 靠绝对亮度找居中亮面板，而这类弹窗面板底色只有
        gray≈45，几何检测完全不成立；画面上也没有右上角叉号，唯一出口是底部
        按钮行里的「取消」。所以判据改成两条同时成立：整屏被遮罩压暗、
        OCR 明确读到取消类按钮（含「确认/领取/购买」字样时一律不点）。

        与 ``dismiss_home_modal_popup`` 一样带重复保护：同一个取消按钮在
        90 秒内点 4 次仍关不掉就停止点击，交给调用方决定是否中止。
        """
        if frame is None:
            return False
        p95 = modal_overlay_p95(frame)
        if not modal_overlay_dimmed(frame):
            return False

        now = monotonic()
        if now - float(getattr(self, "_last_blocking_modal_at", 0.0)) < 1.2:
            return False

        frame_h, frame_w = frame.shape[:2]
        try:
            boxes = self._shared_vision().ocr_boxes(
                frame,
                f"{context} 弹窗按钮",
                target_height=720,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.log_info(f"{context}：弹窗按钮 OCR 失败：{exc}")
            return False

        kind = home_popup_kind(normalize_ocr_text(" ".join(box.name for box in boxes)))
        if kind:
            _, center_boxes = read_home_center(frame, self._shared_vision())
            return self._dismiss_known_home_popup(frame, center_boxes, context, kind)
        point = modal_cancel_point(boxes, frame_w, frame_h)
        if point is None:
            return False

        last_point = getattr(self, "_blocking_modal_point", None)
        same_button = (
            last_point is not None
            and now - float(getattr(self, "_last_blocking_modal_at", 0.0)) < 90.0
            and abs(last_point[0] - point[0]) < 0.02
            and abs(last_point[1] - point[1]) < 0.02
        )
        repeats = (
            int(getattr(self, "_blocking_modal_repeats", 0)) + 1
            if same_button
            else 1
        )
        self._blocking_modal_point = point
        self._blocking_modal_repeats = repeats
        if repeats > 4:
            self.info_set(
                "主页弹窗",
                f"{context}：取消按钮连续 {repeats} 次点不掉，停止点击。",
            )
            self.log_warning(
                f"{context}：弹窗的取消按钮连续 {repeats} 次点击无效，"
                "停止重复点击以免误触其他按钮。",
                notify=False,
            )
            return False

        self._last_blocking_modal_at = now
        self._blocking_modal_repeats = repeats
        self.info_set(
            "主页弹窗",
            f"{context}：深色弹窗（p95={p95:.0f}），点击取消 "
            f"({point[0]:.3f},{point[1]:.3f})",
        )
        self.log_info(
            f"{context}：画面被深色弹窗遮住（p95={p95:.0f}，无右上角叉号），"
            f"点击取消 x={point[0]:.2%}, y={point[1]:.2%}。"
        )
        self.operate_click(
            point[0],
            point[1],
            name="弹窗取消",
            after_sleep=0.8,
        )
        return True

    def dismiss_fullscreen_news_page(
        self,
        frame,
        *,
        boxes: object = None,
        ocr_text: object = None,
        context: str = "自动返回主页",
    ) -> bool:
        """退出铺满全屏的「新闻/公告」页：点左上角返回箭头。

        这类页面亮度均匀、几乎占满画面，``modal_panel_bbox`` 会按面积上限拒绝，
        固定清理点又落在左侧分类栏（只切换分类），所以旧逻辑会一直循环到超时。
        这里只在 OCR 明确读到 新闻／公告 标题或左侧分类时才点击，绝不盲点；
        返回点击达到重试上限后报告失败，由调用方处理。

        @param frame Current game frame.
        @param boxes Optional precomputed OCR boxes for the frame.
        @param ocr_text Optional precomputed full-frame OCR text.
        @param context Caller label used in logs and status updates.
        @returns True when a news/announcement page was detected and handled or throttled.
        """
        width = height = 0
        if frame is not None:
            try:
                height, width = frame.shape[:2]
            except (AttributeError, ValueError):
                width = height = 0

        text = ocr_text
        if text is None:
            if frame is None:
                return False
            try:
                boxes = list(
                    self.ocr(
                        frame=frame,
                        threshold=self._resolve_ocr_threshold("日常 OCR 阈值", default=0.2),
                        target_height=720,
                        log=False,
                        name=f"{context}整页",
                    )
                )
            except (TaskDisabledException, FinishedException):
                raise
            except Exception as exc:
                self.info_set("整页退出", f"{context}：OCR 失败 {exc}")
                return False
            text = " ".join(
                str(getattr(box, "name", ""))
                for box in boxes
                if getattr(box, "name", "")
            )

        if not news_page_detected(text):
            self._news_page_back_attempts = 0
            self._news_page_back_exhausted = False
            self.info_set("整页退出", f"{context}：未检测到新闻/公告页")
            return False

        now = monotonic()
        if now - float(getattr(self, "_news_page_back_at", 0.0)) < 1.5:
            return True

        attempts = int(getattr(self, "_news_page_back_attempts", 0)) + 1
        if attempts > NEWS_PAGE_BACK_MAX_CLICKS:
            if not getattr(self, "_news_page_back_exhausted", False):
                self._news_page_back_exhausted = True
                message = f"{context}：新闻/公告页已点击返回 {attempts - 1} 次，仍未退出。"
                self.info_set("整页退出", message)
                self.log_warning(message)
            return False

        # 防循环：attempts==1 表示这是「重新识别到新闻页」的新一轮。如果在 90 秒
        # 内反复出现这种新的一轮（每次退出后又回到同一个遮挡主页的弹窗），说明
        # 上层弹窗没关掉，继续点只会无限重复，于是停下交给调用方报失败。
        if attempts == 1:
            history = [
                stamp
                for stamp in getattr(self, "_news_page_back_history", ())
                if now - stamp < 90.0
            ]
            if len(history) >= 3:
                self._news_page_back_history = history
                self._news_page_loop_detected = True
                message = (
                    f"{context}：90 秒内已从新闻/公告页退出 {len(history)} 次，"
                    "疑似在弹窗与公告页之间循环，停止点击。"
                )
                self.info_set("整页退出", message)
                self.log_warning(message, notify=True)
                return False
            self._news_page_back_history = history + [now]
        self._news_page_back_attempts = attempts
        self._news_page_back_at = now
        self._news_page_loop_detected = False

        point = news_back_point(boxes, width, height)
        self.info_set(
            "整页退出",
            f"{context}：新闻/公告页，点击左上角返回 "
            f"({point[0]:.3f},{point[1]:.3f}) 第 {attempts} 次",
        )
        self.log_info(
            f"{context}：检测到新闻/公告整页，点击左上角返回 "
            f"x={point[0]:.2%}, y={point[1]:.2%}。"
        )
        dispatched = self.operate_click(
            point[0],
            point[1],
            name="新闻页返回",
            after_sleep=0.8,
        )
        if dispatched is not False:
            self._last_home_overlay_click_ns = time.monotonic_ns()
        return True

    def quick_switch_panel(self):
        from src.tasks.quick_switch_panel import QuickSwitchPanel

        return QuickSwitchPanel(self, self._shared_vision())

    def _shared_vision(self):
        from src.tasks.map_trade.vision import Vision

        vision = getattr(self, "_vision_helper", None)
        if vision is None:
            vision = Vision(self)
            self._vision_helper = vision
        return vision

    def _read_home_confirmation_signals(self, frame, ocr_name: str):
        center = []
        pending = getattr(self, "_pending_home_pvp_result", None)
        verifying = bool(getattr(self, "_known_popup_attempts", None)) or pending is not None
        signals = read_home_signals(
            frame, self._shared_vision(), self._home_p95_threshold(), ocr_name, self.info_set,
            check_center=getattr(self, "_check_home_center", False) or verifying,
            center_sample=center,
        )
        self._check_home_center = False
        self._home_center_sample = (ref(frame), center[0]) if center else None
        if signals[0]:
            if verifying and (not center or not center[0][0]):
                return (False, *signals[1:])
            if pending:
                self._note_dismissed_pvp_result()
            self._reset_home_modal_attempts()
            self._update_notice_clicks = 0
        return signals

    def _reset_home_session_state(self):
        self._auto_return_home_cooldown_until = 0.0
        self._update_notice_clicks = 0
        self._next_notice_click = 0.0
        self._home_modal_unlocated = False
        self._scene_home_point = None
        self._check_home_center = False
        self._blocking_modal_point = None
        self._blocking_modal_repeats = 0
        self._last_blocking_modal_at = 0.0
        self._news_page_back_at = 0.0
        self._last_home_modal_close_at = 0.0
        self._reset_home_modal_attempts()

    def _reset_home_modal_attempts(self):
        self._home_center_sample = None
        self._known_popup_attempts = {}
        self._known_popup_next_try = {}
        self._pending_home_pvp_result = None
        self._login_calendar_clicked_at = None
        self._login_calendar_before_click = None
        self._login_calendar_retried = False
        self._login_calendar_unlocated_since = None
        self._home_modal_retry = None
        self._home_modal_input_retry = None
        self._home_modal_before_click = None
        self._home_modal_clicks = 0
        self._home_modal_edge_clicks = 0
        self._home_modal_ad_clicks = 0

    def _home_p95_threshold(self) -> float:
        return float(self.config.get("主页压暗阈值", HOME_DIMMED_P95_THRESHOLD_DEFAULT))

    def _click_top_left_back(self, frame, step: int) -> bool:
        """左上角 ROI + 统一模板匹配“返回”条；命中才点击。"""
        try:
            threshold = float(self.config.get("左上角返回模板阈值", 0.55))
            spec = TemplateSpec(
                name="top_left_back_bar",
                # root 层 = 1080p 基准；统一 task_vision 按 frame/1920 等比缩放
                file_name="back_return_bar_arrow.png",
                default_threshold=threshold,
                roi=(0, 0, 270, 120),  # 1920x1080 参考：左上角约 300x140(@2560) 区域
                candidate_center_roi=(0.0, 0.0, 0.16, 0.14),
                scale_ratios=(0.95, 1.0, 1.05),
            )
            result = self._match_central_template(frame, spec, min_size=8)
            frame_h, frame_w = frame.shape[:2]
            if result.score < threshold:
                self.info_set("左上角返回模板", f"未命中 {result.score:.3f}/{threshold:.3f}")
                return False
            position = tuple(result.position)
            size = tuple(result.size)
            # 模板 back_return_bar_arrow.png 是整条「返回条」：左边大片空白，
            # 只有右端约 79% 处是可点的 ‹ 箭头。点几何中心会落在空白处，
            # 看上去「点了没反应」（2026-11-16 在「我的小屋」实测：
            # 模板中心 218,99 点不动，箭头实际在 344,97，点下去才回主页）。
            chevron_x = int(position[0] + size[0] * TOP_LEFT_BACK_CHEVRON_RATIO[0])
            chevron_y = int(position[1] + size[1] * TOP_LEFT_BACK_CHEVRON_RATIO[1])
            center_x, center_y = chevron_x, chevron_y
            self.info_set(
                "左上角返回模板",
                f"{result.score:.3f}/{threshold:.3f} @{chevron_x},{chevron_y}",
            )
            self.log_info(
                f"自动返回主页：第 {step} 步 ROI 命中左上角返回 @({chevron_x},{chevron_y})，点击。"
            )
            self.operate_click(
                center_x / max(1, frame_w),
                center_y / max(1, frame_h),
                name="自动返回主页-左上返回",
                after_sleep=0.0,
            )
            return True
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            if _BACKGROUND_HOME_TASK.get() is self:
                raise
            self.log_warning(f"自动返回主页：左上角返回点击失败：{exc}")
            return False

    def _operate_pointer_action(
        self, action, *, block, restore_cursor, revalidate=None, on_retry=None,
        relocate_on_interrupt=False,
    ):
        """Retry a single action only when the physical mouse event did not begin."""
        interaction = getattr(self.executor, "interaction", None)
        if not isinstance(interaction, BD2Interaction):
            return self.operate(action, block=block, restore_cursor=restore_cursor)

        origin = self._input_target_context()
        if origin[1] is None or origin[1][1] is None:
            raise InputTargetChanged("游戏窗口不可用，本次操作尚未发送")
        interrupted = False

        def guarded_action():
            current = self._input_target_context()
            if current[1] is None or current[1][1] is None:
                raise InputTargetChanged("游戏窗口不可用，本次操作尚未发送")
            if current[1] != origin[1]:
                raise InputTargetChanged("游戏窗口尺寸或状态已变化，本次操作尚未发送")
            if interrupted or current[0] != origin[0]:
                if revalidate is not None:
                    revalidate()
                if self._input_target_context()[1] != origin[1]:
                    raise InputTargetChanged("重新核对时游戏窗口已变化，本次操作尚未发送")
                if on_retry is not None:
                    on_retry()
            return action()

        if not block:
            return self.operate(guarded_action, block=False, restore_cursor=restore_cursor)

        input_retry = UnsentInputRetry()
        while True:
            try:
                return input_retry.call(
                    self.operate, guarded_action, block=block, restore_cursor=restore_cursor,
                )
            except InputTargetChanged as error:
                if not input_retry.allow(
                    error, eligible=isinstance(error, PointerInputInterrupted),
                ):
                    raise
                if not interrupted:
                    self.info_set(
                        "输入状态", f"鼠标或焦点变化（{error.detail}），等待稳定后重新核对目标",
                    )
                interrupted = True
                interaction.wait_for_pointer_settle(self._wait_for_input)
                if relocate_on_interrupt:
                    # 外层会重新取帧并计入本次中断。保留异常原计数，避免内外各扣一次。
                    raise

    def operate_click(
        self,
        x: int | float | Box | list[Box] = -1,
        y=-1,
        restore_cursor=True,
        name=None,
        interval=-1,
        down_time=0.02,
        after_sleep=0,
        key="left",
        hcenter=False,
        vcenter=False,
        action_name=None,
        require_fresh_target=False,
        retry_target=None,
        retry_guard=None,
    ) -> Any:
        """Send a guarded mouse click using the active interaction mode.

        @param x Client pixel X, relative X (0-1), or OCR ``Box``/list.
        @param y Client pixel Y or relative Y (0-1) when ``x`` is numeric.
        @param restore_cursor Whether to restore the host cursor after foreground clicks.
        @param name Human-readable label for logs.
        @param interval Optional per-action cooldown in seconds.
        @param down_time Mouse button hold duration in seconds.
        @param after_sleep Post-click sleep duration in seconds.
        @param key Mouse button name (defaults to ``"left"``).
        @param hcenter Whether to center horizontally when clicking a box.
        @param vcenter Whether to center vertically when clicking a box.
        @param action_name Key used to track ``interval`` throttling.
        @param require_fresh_target Require unchanged window/input context before sending.
        @param retry_target Optional callable returning a refreshed ``(x, y)`` target.
        @param retry_guard Optional predicate checked before retrying an unsent click.
        @returns Underlying click result, or ``False`` when throttled by ``interval``.
        @raises InputTargetChanged When the target context changes before the click is dispatched.
        """
        action_name = action_name or "operate_click"
        if not self._check_action_interval(action_name, interval):
            return False
        interaction = getattr(self.executor, "interaction", None)
        background_click = bool(
            interaction is not None
            and hasattr(interaction, "background_click_enabled")
            and interaction.background_click_enabled()
        )
        expected_context = getattr(self, "_frame_input_context", self._input_target_context())
        relocating = UnsentInputRetry.active()

        def reread_target():
            nonlocal x, y
            point = retry_target()
            if point is None:
                raise InputTargetChanged("重新识别未确认原点击目标，本次点击尚未发送")
            x, y = point

        def refresh_context():
            nonlocal expected_context
            if retry_guard is not None and not retry_guard():
                raise InputTargetChanged("等待期间提交条件已变化，本次点击尚未发送")
            if (require_fresh_target and retry_target is None
                    and (relocating or retry_guard is None)):
                raise InputTargetChanged("输入已恢复，需重新识别点击目标，本次点击尚未发送")
            expected_context = self._input_target_context()

        def send():
            if require_fresh_target:
                current_context = self._input_target_context()
                self.info_set("输入投递", f"准备={expected_context}；当前={current_context}")
                if expected_context != current_context:
                    if expected_context[1] != current_context[1]:
                        raise InputTargetChanged("游戏窗口尺寸或状态已变化，本次点击尚未发送")
                    if relocating:
                        self.info_set("输入状态", "输入已恢复，重新识别点击目标")
                        raise InputTargetChanged("目标准备后输入环境变化，本次点击尚未发送")
                    if retry_target is not None:
                        reread_target()
                    refresh_context()
            return self.click(
                x,
                y,
                name=name,
                interval=-1,
                move=True,
                down_time=down_time,
                after_sleep=0,
                key=key,
                hcenter=hcenter,
                vcenter=vcenter,
            )

        result = self._operate_pointer_action(
            send,
            block=not background_click,
            restore_cursor=restore_cursor and not background_click,
            revalidate=reread_target if retry_target is not None else None,
            on_retry=refresh_context,
            relocate_on_interrupt=(
                relocating and require_fresh_target and retry_target is None and retry_guard is None
            ),
        )
        try:
            click_log = self._click_log_message(
                x, y, int(self.width), int(self.height), str(name or action_name),
            )
        except Exception:
            click_log = f"{name or action_name}: target={x!r},{y!r}"
        delivery = getattr(interaction, "last_click_delivery", "")
        if isinstance(delivery, str) and delivery:
            click_log += f"；{delivery}"
        self.info_set("鼠标点击", click_log)
        if require_fresh_target:
            self.info_set("输入投递", f"{click_log}；调用已返回，等待游戏结果确认")
        self.sleep(after_sleep)
        return result

    @staticmethod
    def _click_log_message(x, y, width: int, height: int, action_name: str) -> str:
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if 0 < x < 1 or 0 < y < 1:
                client_x = int(width * x)
                client_y = int(height * y)
                return (
                    f"{action_name}: client=({client_x},{client_y}), "
                    f"relative=({float(x):.6f},{float(y):.6f})"
                )
            return f"{action_name}: client=({int(x)},{int(y)})"

        if isinstance(x, Box):
            return f"{action_name}: box={x.name or '-'} {x.box}"
        if isinstance(x, list):
            return f"{action_name}: boxes={len(x)}"
        return f"{action_name}: target={x!r},{y!r}"

    @staticmethod
    def _drag_background(
        interaction,
        start: tuple[int, int],
        end: tuple[int, int],
        duration: float,
        steps: int,
    ) -> None:
        import win32con

        interaction.move(*start)
        interaction.mouse_down(*start)
        try:
            for index in range(1, steps + 1):
                ratio = index / steps
                interaction.move(
                    round(start[0] + (end[0] - start[0]) * ratio),
                    round(start[1] + (end[1] - start[1]) * ratio),
                    down_btn=win32con.MK_LBUTTON,
                )
                time.sleep(duration / steps)
        finally:
            interaction.mouse_up()

    def _drag_post_if_covered(
        self,
        interaction,
        start_abs: tuple[int, int],
        start: tuple[int, int],
        end: tuple[int, int],
        target,
        duration: float,
        steps: int,
    ) -> bool:
        import win32con
        import win32gui

        hit = win32gui.WindowFromPoint(start_abs)
        if not hit:
            raise InputTargetChanged("无法确认游戏拖动起点，本次拖动尚未发送")
        if win32gui.GetAncestor(hit, win32con.GA_ROOT) == target:
            return False
        import win32process

        try:
            pid = win32process.GetWindowThreadProcessId(hit)[1]
            detail = f"PID={pid}, class={win32gui.GetClassName(hit)}"
        except win32gui.error:
            detail = "遮挡窗口已变化"
        self.info_set("拖动起点被遮挡", f"{detail}，改用游戏窗口消息")
        interaction.post_swipe(*start, *end, duration=duration, steps=steps)
        return True

    def _drag_foreground(
        self,
        interaction,
        start: tuple[int, int],
        end: tuple[int, int],
        duration: float,
        steps: int,
    ) -> None:
        import win32api
        import win32con
        import win32gui

        if interaction is not None and hasattr(interaction, "force_activate"):
            interaction.force_activate()
        elif interaction is not None and hasattr(interaction, "try_activate"):
            interaction.try_activate()
        capture = getattr(interaction, "capture", None)
        desktop = isinstance(interaction, BD2Interaction)

        def to_screen(point: tuple[int, int]) -> tuple[int, int]:
            if desktop:
                return interaction.client_to_screen(*point)
            if capture is not None and hasattr(capture, "get_abs_cords"):
                return capture.get_abs_cords(point[0], point[1])
            return point

        start_abs = to_screen(start)
        end_abs = to_screen(end)
        place_cursor = interaction.place_cursor if desktop else win32api.SetCursorPos
        target = None
        foreground = None
        if desktop:
            interaction.require_pointer_idle()
            window = interaction.hwnd_window
            target = window.top_hwnd or window.hwnd
            if self._drag_post_if_covered(
                interaction, start_abs, start, end, target, duration, steps
            ):
                return
            foreground = win32gui.GetForegroundWindow()
        place_cursor(start_abs)
        time.sleep(0.03)
        if desktop:
            interaction.require_pointer_idle(start_abs, foreground)
            if self._drag_post_if_covered(
                interaction, start_abs, start, end, target, duration, steps
            ):
                return
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        try:
            previous = start_abs
            for index in range(1, steps + 1):
                if desktop and win32api.GetCursorPos() != previous:
                    raise RuntimeError("拖动期间用户移动了指针，已结束本次拖动")
                ratio = index / steps
                previous = (
                    round(start_abs[0] + (end_abs[0] - start_abs[0]) * ratio),
                    round(start_abs[1] + (end_abs[1] - start_abs[1]) * ratio),
                )
                place_cursor(previous)
                time.sleep(duration / steps)
        finally:
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def drag_client(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        duration: float = 0.7,
        after_sleep: float = 0.0,
    ) -> None:
        """Drag between two client-pixel coordinates in the selected mouse mode.

        @param start Starting ``(x, y)`` client-pixel coordinate.
        @param end Ending ``(x, y)`` client-pixel coordinate.
        @param duration Drag duration in seconds.
        @param after_sleep Post-drag sleep duration in seconds.
        """

        interaction = getattr(self.executor, "interaction", None)
        if isinstance(interaction, ChildSessionInteraction):
            interaction.swipe(*start, *end, duration * 1000)
            self.sleep(after_sleep)
            return
        background = bool(
            interaction and hasattr(interaction, "background_click_enabled")
            and interaction.background_click_enabled()
        )

        def action():
            steps = max(6, round(duration / 0.03))
            if background:
                self._drag_background(interaction, start, end, duration, steps)
            else:
                self._drag_foreground(interaction, start, end, duration, steps)

        self._operate_pointer_action(action, block=not background, restore_cursor=not background)
        self.sleep(after_sleep)

    def scroll_client(
        self,
        relative_point: tuple[float, float],
        scroll_amount: int,
        count: int = 1,
        interval: float = 0.1,
        after_sleep: float = 0.0,
    ) -> None:
        """Send mouse-wheel events at a relative client point in the selected mode.

        @param relative_point Normalized ``(x, y)`` coordinate in ``[0, 1]``.
        @param scroll_amount Wheel delta per event (positive up, negative down).
        @param count Number of wheel events to send.
        @param interval Delay in seconds between consecutive wheel events.
        @param after_sleep Post-scroll sleep duration in seconds.
        @raises RuntimeError When the active interaction backend lacks ``scroll``.
        """

        frame = self.capture_frame()
        height, width = frame.shape[:2]
        x = round(max(0.0, min(1.0, relative_point[0])) * width)
        y = round(max(0.0, min(1.0, relative_point[1])) * height)
        wheel_count = max(1, int(count))
        wheel_interval = max(0.0, float(interval))
        interaction = getattr(self.executor, "interaction", None)
        if interaction is None or not hasattr(interaction, "scroll"):
            raise RuntimeError("当前交互对象不支持鼠标滚轮")
        background = isinstance(interaction, ChildSessionInteraction) or bool(
            hasattr(interaction, "background_click_enabled")
            and interaction.background_click_enabled()
        )

        def action():
            import win32api
            import win32gui

            if hasattr(interaction, "force_activate"):
                interaction.force_activate()
            elif hasattr(interaction, "try_activate"):
                interaction.try_activate()
            capture = getattr(interaction, "capture", None)
            if not background and isinstance(interaction, BD2Interaction):
                point = interaction.client_to_screen(x, y)
                interaction.require_pointer_idle()
                foreground = win32gui.GetForegroundWindow()
                interaction.place_cursor(point)
                interaction.require_pointer_idle(point, foreground)
            elif not background and capture is not None and hasattr(capture, "get_abs_cords"):
                win32api.SetCursorPos(capture.get_abs_cords(x, y))
            for index in range(wheel_count):
                interaction.scroll(x, y, int(scroll_amount))
                if index + 1 < wheel_count:
                    time.sleep(wheel_interval)

        self._operate_pointer_action(action, block=not background, restore_cursor=not background)
        self.sleep(after_sleep)

    def _sleep_after_recognition(self) -> None:
        seconds = float(self.config.get("识别成功后等待秒数", 1.0))
        if seconds > 0:
            self.sleep(seconds)

    def dismiss_home_announcement(self, frame, signals, context: str) -> bool:
        """Return True when an identified overlay owns this frame, including while waiting."""
        confirmed, hits, brightness, gacha = signals
        threshold = self._home_p95_threshold()
        if confirmed or frame is None:
            self._update_notice_clicks = 0
            return False
        vision = self._shared_vision()
        sample = getattr(self, "_home_center_sample", None)
        if sample and sample[0]() is frame:
            notice, boxes = sample[1]
        else:
            notice, boxes = read_home_center(frame, vision)
        if kind := home_popup_kind(notice):
            return self._dismiss_known_home_popup(frame, boxes, context, kind)
        if not notice and getattr(self, "_known_popup_attempts", None):
            return True
        if brightness >= threshold:
            self._update_notice_clicks = 0
            # With bright HUD text, only a verified modal can veto same-frame home confirmation.
            if hits >= HOME_LEFT_COLUMN_REQUIRED_HITS and home_gacha_ocr_matches(gacha):
                self.dismiss_home_modal_popup(frame, context=context)
                return True
            return False

        dimmed_home = home_temporary_announcement_detected(
            left_hits=hits, required_left_hits=HOME_LEFT_COLUMN_REQUIRED_HITS,
            brightness=brightness, brightness_threshold=threshold, gacha_ocr_text=gacha,
        )
        notice, update_notice, advertisement = read_home_announcement(
            frame, vision, gacha, notice, dimmed_home=dimmed_home,
        )
        if advertisement and not update_notice:
            self.dismiss_home_modal_popup(
                frame, context=context, dimmed_home=dimmed_home, advertisement=advertisement,
            )
            return True
        if dimmed_home and not update_notice:
            calendar = login_reward_calendar(notice)
            if calendar or getattr(self, "_login_calendar_clicked_at", None) is not None:
                if self._dismiss_login_calendar(frame, context, calendar):
                    return True
            else:
                self._login_calendar_unlocated_since = None
        if dimmed_home and self.dismiss_home_modal_popup(frame, context=context, dimmed_home=True):
            return True

        if update_notice:
            clicks = getattr(self, "_update_notice_clicks", 0)
            now = monotonic()
            next_click = getattr(self, "_next_notice_click", 0.0)
            if clicks < RETURN_HOME_ANNOUNCEMENT_MAX_CLICKS and now >= next_click:
                dispatched = self.operate_click(
                    *HOME_ANNOUNCEMENT_CLEAR_RELATIVE_POINT, after_sleep=0.2,
                )
                if dispatched is not False:
                    self._last_home_overlay_click_ns = time.monotonic_ns()
                self._update_notice_clicks = clicks + 1
                self._next_notice_click = now + 1.0
            return True

        if dimmed_home:
            if not getattr(self, "_home_modal_unlocated", False):
                if self.dismiss_fullscreen_news_page(frame, context=context):
                    return True
            self.info_set("主页临时公告", f"{context}：首页被遮挡，等待可识别的关闭控件。")
            return True

        if "7天" not in notice:
            return False
        full_notice = normalize_ocr_text(vision.ocr_text(frame, "返回主页公告全图"))
        if "7天内不再显示" in full_notice and any(
            word in full_notice for word in ("事前预约", "事前預約")
        ):
            self.info_set("主页临时公告", f"{context}：发现预约公告，等待可识别的关闭控件。")
            return True
        return False

    def _dismiss_known_home_popup(self, frame, boxes, context, kind):
        attempts = getattr(self, "_known_popup_attempts", None)
        if attempts is None:
            attempts = self._known_popup_attempts = {}
            self._known_popup_next_try = {}
        if monotonic() < self._known_popup_next_try.get(kind, 0):
            return True
        used = attempts.get(kind, 0)
        if used >= (3 if kind == "反复战斗结果" else 2):
            self._save_flow_diagnostic("home_modal_stuck")
            raise HomeModalStuck(f"{context}：{kind}经 {used} 次尝试仍未关闭，请手动检查。")
        point, count, summary = home_popup_target(kind, frame, boxes)
        attempts[kind] = used + 1
        self._known_popup_next_try[kind] = monotonic() + 1.0
        if point is None:
            self.info_set("主页弹窗", f"{context}：等待可确认的{kind}关闭控件。")
            return True
        dispatched = self.operate_click(
            *point, name=f"关闭{kind}", after_sleep=.2, require_fresh_target=True,
        )
        if dispatched is not False:
            self._last_home_overlay_click_ns = time.monotonic_ns()
            if kind == "反复战斗结果" and count:
                text = normalize_ocr_text(" ".join(str(box.name) for box in boxes))
                self._pending_home_pvp_result = count, summary, is_mirror_wars_repeat_result(text)
        return True

    def _note_dismissed_pvp_result(self):
        from src.tasks.PVPTask import PVPTask

        count, summary, mirror = self._pending_home_pvp_result
        pvp = self if isinstance(self, PVPTask) else None
        if pvp is None and getattr(self, "_executor", None) is not None:
            pvp = self.executor.get_task_by_class(PVPTask)
        if pvp is not None:
            pvp.info_set("PVP 后台战报", summary)
            if mirror:
                pvp.note_background_result(count)
        self._pending_home_pvp_result = None
        self.log_info(f"已关闭反复战斗结果：{summary}")

    def _dismiss_login_calendar(self, frame, context, calendar=True):
        clicked_at = getattr(self, "_login_calendar_clicked_at", None)
        now = monotonic()
        bbox = modal_panel_bbox(frame)
        if clicked_at is not None:
            before = self._login_calendar_before_click
            changed = before.panel_changed(before.sample_panel(frame, before.bbox))
            if not changed:
                if now - clicked_at < LOGIN_CALENDAR_RESPONSE_SECONDS:
                    return True
                # 点击可能被游戏漏掉。只有新画面仍读到同一类签到卡时才重新定位并补点一次。
                if not calendar or getattr(self, "_login_calendar_retried", False):
                    self._save_flow_diagnostic("home_modal_stuck")
                    raise HomeModalStuck(f"{context}：签到卡点击后画面未变化，请手动检查。")
            self._login_calendar_retried = not changed
            self._login_calendar_clicked_at = self._login_calendar_before_click = None
            if not calendar:
                return False
        close = self._home_modal_close_target(
            frame, bbox, dimmed_home=True, calendar=True,
        )
        if close is None:
            since = getattr(self, "_login_calendar_unlocated_since", None)
            if since is None:
                self._login_calendar_unlocated_since = now
            elif now - since >= 12:
                self._save_flow_diagnostic("home_modal_stuck")
                raise HomeModalStuck(f"{context}：签到卡超过 12 秒未确认关闭位置，请手动检查。")
            self.info_set("主页弹窗", "已识别登录签到卡，等待可确认的关闭位置。")
            return True
        self._login_calendar_unlocated_since = None
        previous = getattr(self, "_home_modal_clicks", 0)
        self._dismiss_home_modal_close(close, frame.shape[0], context)
        if getattr(self, "_home_modal_clicks", 0) > previous:
            self._login_calendar_clicked_at = monotonic()
            self._login_calendar_before_click = close
        return True

    def _frame_confirms_home(self, frame, name: str) -> bool:
        return self._read_home_confirmation_signals(frame, name)[0]

    def prepare_home(
        self, name: str, interval: float = 0.35, timeout: float | None = None,
        *, recover: bool = True, exit_scene=None, max_clicks: int = 1,
        retry_interval: float = 0.0,
    ) -> bool:
        """Acquire home. A scene exit must identify its own control on the supplied frame.

        @param name Context label used for OCR naming and status updates.
        @param interval Poll interval in seconds.
        @param timeout Optional override for ``主页确认等待秒数``.
        @param recover Whether to invoke ``recover_daily_home`` if confirmation times out.
        @param exit_scene Optional callback receiving a frame to exit the current scene.
        @param max_clicks Maximum number of ``exit_scene`` invocations.
        @param retry_interval Minimum seconds between ``exit_scene`` invocations.
        @returns True when the home screen is confirmed, False otherwise.
        """
        if timeout is None:
            timeout = float(self.config.get("主页确认等待秒数", 10.0))
        deadline = self._active_time(monotonic) + max(0.0, timeout)
        next_click = 0.0
        clicks = 0
        unsent = UnsentInputRetry()
        self._check_home_center = True
        while True:
            frame = self.capture_frame()
            signals = self._read_home_confirmation_signals(frame, name)
            if signals[0]:
                return True
            now = self._active_time(monotonic)
            if clicks and now >= deadline:
                break
            if not self.dismiss_home_announcement(frame, signals, name):
                if exit_scene and clicks < max_clicks and now >= next_click:
                    try:
                        exited = unsent.call(exit_scene, frame)
                    except InputTargetChanged as error:
                        if not unsent.allow(error):
                            raise
                        self.info_set("输入恢复", f"{name}：退出未发送，重新识别（{unsent.used}）")
                        exited = False
                else:
                    exited = False
                if exited:
                    clicks += 1
                    now = self._active_time(monotonic)
                    if clicks == 1:
                        deadline = now + max(0.0, timeout)
                    next_click = now + max(0.0, retry_interval)
                    self.info_set(f"{name}点击次数", f"{clicks}/{max_clicks}")
                    continue
            if now >= deadline:
                break
            self.sleep(interval)
        if recover:
            self._save_flow_diagnostic("home_confirmation_failed")
            return self.recover_daily_home()
        return False

    def click_relocating_unsent(self, click: Callable[[], Any]):
        """Click, and when the input layer proved nothing was sent, re-locate and retry.

        The retry re-runs the whole locate step on a fresh frame, so a window that lost
        the foreground (or moved) is found again instead of replaying old coordinates.
        """
        return retry_unsent_step(self, click)

    def _click_recent_cartridge_entry(self):
        """Click the fixed recent-cartridge entry, retrying only an unsent input.

        分身偶尔会在窗口置顶/激活的瞬间拒收固定点点击，并明确回报「按钮没按下」。
        这时重新点同一个位置是安全的；不重试会让镜中之战、广场女神像这类任务
        仅因一次瞬时拒收直接判失败。
        """
        return self.click_relocating_unsent(
            lambda: self.operate_click(*CARTRIDGE_RECENT_ENTRY_POINT, after_sleep=0.0)
        )

    def _recent_entry_click_lost(self, observe: float) -> bool:
        """Whether home stayed on every frame and no request is in flight at the end."""
        end_at = monotonic() + observe
        limit = end_at + NETWORK_IDLE_TIMEOUT
        clear = 0
        while True:
            frame = self.capture_frame()
            if not self._frame_confirms_home(frame, "最近卡带点击后主页复核"):
                return False
            clear = 0 if network_spinner_visible(frame) else clear + 1
            now = monotonic()
            if now >= end_at and clear >= NETWORK_IDLE_FRAMES:
                return True
            if now >= limit:
                return False
            self.sleep(0.5)

    def open_cartridge_quick_switcher(
        self,
        ensure_home: Callable[[], bool],
        click_quick_switch: Callable[[], bool],
        confirm_quick_switch_page: Callable[[], bool],
        *,
        entry_ready: Callable[[], bool] | None = None,
        accept_square: bool = False,
    ) -> bool | CartridgeSpecialPageResult:
        """Open the recent cartridge, click quick-switch, and confirm its page."""
        from src.tasks.PVPTask import PVPTask

        pvp = None
        if not isinstance(self, PVPTask) and getattr(self, "_executor", None) is not None:
            pvp = self.executor.get_task_by_class(PVPTask)
        quick_switch_opened = False
        home_ready = False
        config = getattr(self, "config", None) or {}
        detour_available = not isinstance(self, PVPTask) and config.get("后台PVP经珍藏集绕行", True)
        # Repeat results and lost entry clicks share the same two-click budget.
        for attempt in range(2):
            if not home_ready and not ensure_home():
                return False
            home_ready = False
            if attempt == 0 and pvp is not None and pvp.background_pvp_pending():
                state = pvp.poll_background_pvp(allow_claim=True)
                if state in ("done", "pending") and not ensure_home():
                    return False
            try:
                state = self._recent_cartridge_state()
                if state.bg_completed and pvp is not None:
                    if pvp.poll_background_pvp(allow_claim=True) != "done" or not ensure_home():
                        self._save_flow_diagnostic("background_report_unconfirmed")
                        return False
                    state = self._recent_cartridge_state()
            except RuntimeError as exc:
                self.info_set("最近卡带 PVP 模板错误", str(exc))
                self.log_warning(str(exc), notify=True)
                return False
            recent_cartridge_is_pvp = state.recent_pvp
            pending = pvp is not None and pvp.background_pvp_pending()
            if recent_cartridge_is_pvp and (state.bg_running or pending):
                if detour_available:
                    detour_available = False
                    result = self._try_collection_route(confirm_quick_switch_page, accept_square)
                    if result:
                        return result
                if not self._wait_for_cartridge_pvp(pvp, pending, ensure_home):
                    return False

            self._sleep_after_recognition()
            self.info_set("当前阶段", "点击最近卡带")
            self._click_recent_cartridge_entry()
            entry_options = (
                {"entry_ready": entry_ready}
                if entry_ready is not None and not recent_cartridge_is_pvp else {}
            )
            special_pages = self._handle_recent_cartridge_special_pages(
                allow_pvp_pages=recent_cartridge_is_pvp, **entry_options,
            )
            for pause in RECENT_ENTRY_LOST_PAUSES:
                if (special_pages is not CartridgeSpecialPageResult.ABSENT
                        or not self._recent_entry_click_lost(pause)):
                    break
                self.info_set("当前阶段", "主页未响应最近卡带点击，重新点击")
                self._click_recent_cartridge_entry()
                special_pages = self._handle_recent_cartridge_special_pages(
                    allow_pvp_pages=recent_cartridge_is_pvp, **entry_options,
                )
            else:
                if (special_pages is CartridgeSpecialPageResult.ABSENT
                        and self._recent_entry_click_lost(0.0)):
                    continue
            if special_pages in (CartridgeSpecialPageResult.ABSENT,
                                 CartridgeSpecialPageResult.HANDLED):
                self.info_set("当前阶段", "寻找快速切换按钮")
                quick_switch_opened = click_quick_switch()
                if quick_switch_opened:
                    break
                special_pages = self._handle_recent_cartridge_special_pages(
                    allow_pvp_pages=recent_cartridge_is_pvp, **entry_options,
                )
            if (special_pages is CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED
                    and detour_available and not recent_cartridge_is_pvp):
                if not ensure_home():
                    return False
                detour_available = False
                result = self._try_collection_route(confirm_quick_switch_page, accept_square)
                if result:
                    return result
                if not self._wait_for_cartridge_pvp(pvp, pending, ensure_home):
                    return False
                home_ready = True
                continue
            if self._cartridge_entry_blocked(special_pages):
                return False
            if special_pages is CartridgeSpecialPageResult.REPEAT_RESULT_SEEN:
                if not ensure_home():
                    return False
                home_ready = True
                continue
            if special_pages is CartridgeSpecialPageResult.HANDLED:
                self.info_set("当前阶段", "入场恢复后重试快速切换按钮")
                quick_switch_opened = click_quick_switch()
                break
            if recent_cartridge_is_pvp:
                break
        if not quick_switch_opened:
            self._save_flow_diagnostic("cartridge_quick_switch_failed")
            return False
        confirmed = bool(confirm_quick_switch_page())
        if not confirmed:
            self.info_set("当前阶段", "重新识别快速切换入口并补点")
            # The entry must still be visible; never replay the old coordinates.
            if click_quick_switch():
                confirmed = bool(confirm_quick_switch_page())
        if not confirmed:
            self._save_flow_diagnostic("cartridge_quick_switch_page_failed")
        return confirmed

    def _try_collection_route(self, confirm_page, accept_square):
        from src.tasks.cartridge_collection import CollectionRoute, CollectionRouteUnconfirmed

        route = CollectionRoute(self)
        try:
            if route.enter_square():
                if accept_square:
                    return CartridgeSpecialPageResult.SQUARE_REACHED
                for _ in range(2):
                    if not route.click_switch():
                        break
                    if confirm_page():
                        return True
            if route.exit_home():
                return False
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self._save_flow_diagnostic("collection_route_unconfirmed")
            raise CollectionRouteUnconfirmed(f"珍藏集绕行中断，请检查当前画面：{exc}") from exc
        self._save_flow_diagnostic("collection_route_unconfirmed")
        raise CollectionRouteUnconfirmed("珍藏集绕行后未能确认主页，请检查当前画面。")

    def _wait_for_cartridge_pvp(self, pvp, pending, ensure_home):
        def progress(message):
            self.info_set("当前阶段", message)
            self.info_set("状态", message)

        progress("等待后台 PVP 完成并领取战报")
        if pending and pvp.wait_background_pvp(on_progress=progress):
            return ensure_home()
        if ensure_home():
            self.info_set("卡带跳过原因", "后台 PVP 尚未确认完成")
        self._cartridge_entry_blocked(CartridgeSpecialPageResult.BLOCKED_BG_RUNNING)
        return False

    def _cartridge_entry_blocked(self, result) -> bool:
        if result in (CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED,
                      CartridgeSpecialPageResult.BLOCKED_BG_RUNNING):
            self.log_warning("后台 PVP 仍在进行，无法通过返回战场切换卡带；请等待战斗完成。",
                             notify=True)
        elif result is not CartridgeSpecialPageResult.BLOCKED:
            return False
        self._save_flow_diagnostic("cartridge_quick_switch_failed")
        return True

    def _save_flow_diagnostic(self, name: str) -> None:
        """Keep the current game frame with this run before any recovery action."""
        if capture_failure_frame(self, name):
            return
        try:
            self.save_frame(name, self.capture_frame())
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.log_warning(f"诊断截图保存失败：{exc}")

    def _recent_cartridge_state(self):
        """Detect whether clicking the recent cartridge may open a PVP page."""
        frame = self.capture_frame()
        if not self._frame_confirms_home(frame, "最近卡带主页复核"):
            raise RuntimeError("最近卡带入口未确认干净主页，停止切换。")
        result = self._match_recent_pvp_cartridge(frame)
        boxes = []
        vision = self._shared_vision()
        for roi in ((.70, .82, .99, .99), BACKGROUND_INDICATOR_ROI):
            boxes.extend(vision.ocr_boxes(frame, "主页后台战斗", relative_roi=roi, ocr_scale=2))
        h, w = frame.shape[:2]
        state = recent_cartridge_state(boxes, w, h, result.passed)
        verdict = "PVP" if result.passed else "非 PVP"
        self.info_set(
            "最近卡带 PVP 模板",
            (
                f"{verdict} OCR={state.ocr_hit} 后台={state.bg_running} 完成={state.bg_completed} "
                f"m={result.score:.3f} p={result.pixel_score:.3f} "
                f"z={result.zncc_score:.3f} box={result.position}+{result.size}"
            ),
        )
        return state

    def _match_recent_pvp_cartridge(
        self,
        frame: np.ndarray,
    ) -> RecentPvpCartridgeMatch:
        template, mask = self._load_recent_pvp_cartridge_template()
        frame_gray = to_gray(frame)
        frame_height, frame_width = frame_gray.shape[:2]
        scale = offline_template_scale(
            RECENT_PVP_CARTRIDGE_TEMPLATE_FILE,
            frame_width,
            frame_height,
        )
        scaled_template = resize_template(template, scale)
        scaled_mask = resize_mask(mask, scale)
        height, width = scaled_template.shape[:2]
        offset_x, offset_y = round(.70 * frame_width), round(.82 * frame_height)
        frame_gray = frame_gray[offset_y:round(.99 * frame_height),
                                offset_x:round(.99 * frame_width)]
        if (
            height < 5
            or width < 5
            or height > frame_gray.shape[0]
            or width > frame_gray.shape[1]
        ):
            return RecentPvpCartridgeMatch(size=(width, height))

        try:
            response = template_match_response(
                frame_gray,
                scaled_template,
                scaled_mask,
            )
        except cv2.error as exc:
            raise RuntimeError(f"最近卡带 PVP 模板匹配失败：{exc}") from exc

        candidate = best_pixel_valid_match(
            response,
            frame_gray,
            scaled_template,
            scaled_mask,
            template_threshold=RECENT_PVP_CARTRIDGE_TEMPLATE_THRESHOLD,
            pixel_threshold=RECENT_PVP_CARTRIDGE_PIXEL_THRESHOLD,
            zncc_threshold=RECENT_PVP_CARTRIDGE_ZNCC_THRESHOLD,
        )
        if candidate is not None:
            return RecentPvpCartridgeMatch(
                score=candidate.score,
                pixel_score=candidate.pixel_score,
                zncc_score=candidate.zncc_score,
                position=(candidate.location[0] + offset_x, candidate.location[1] + offset_y),
                size=(width, height),
            )

        _minimum, score, _minimum_location, location = cv2.minMaxLoc(response)
        x, y = location
        region = frame_gray[y : y + height, x : x + width]
        return RecentPvpCartridgeMatch(
            score=float(score),
            pixel_score=pixel_similarity(region, scaled_template, scaled_mask),
            zncc_score=masked_zncc(region, scaled_template, scaled_mask),
            position=(int(x) + offset_x, int(y) + offset_y),
            size=(width, height),
        )

    def _load_recent_pvp_cartridge_template(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        cached = getattr(self, "_recent_pvp_cartridge_template_cache", None)
        if cached is not None:
            return cached

        path = TEMPLATE_DIR / RECENT_PVP_CARTRIDGE_TEMPLATE_FILE
        raw = read_template_image(path)
        if raw is None:
            raise RuntimeError(f"最近卡带 PVP 模板不存在或无法读取：{path}")
        if raw.ndim != 3 or raw.shape[2] < 4:
            raise RuntimeError(f"最近卡带 PVP 模板缺少 Alpha 通道：{path}")

        mask = np.where(raw[:, :, 3] > 0, 255, 0).astype(np.uint8)
        active_pixels = int(np.count_nonzero(mask))
        if active_pixels <= 0 or active_pixels >= mask.size:
            raise RuntimeError(f"最近卡带 PVP 模板 Alpha 遮罩无效：{path}")

        cached = (to_gray(raw), mask)
        self._recent_pvp_cartridge_template_cache = cached
        return cached

    def _handle_recent_cartridge_special_pages(
        self,
        timeout: float = RECENT_CARTRIDGE_SPECIAL_PAGE_SECONDS,
        interval: float = 0.25,
        allow_season_reward: bool = True,
        *,
        allow_pvp_pages: bool = True,
        entry_ready: Callable[[], bool] | None = None,
    ) -> CartridgeSpecialPageResult:
        """Dismiss overlays and accept a caller-confirmed field when requested."""
        end_at = monotonic() + max(0.0, float(timeout))
        handled: set[str] = set()
        action_count = 0
        reads_after_action = OVERLAY_CLEAR_FRAMES
        reward = _PendingOverlay()
        rank = _PendingOverlay()
        field_ready = False
        stop_pending = False
        stop_clicks = stop_clear_frames = 0

        while True:
            boxes = self._recent_cartridge_ocr_boxes()
            stop_state, cancel = stop_auto_battle_cancel_point(boxes, self.width, self.height)
            if stop_state != "absent" or stop_pending:
                if not stop_pending:
                    stop_pending = True
                    end_at = max(end_at, monotonic() + max(0.0, float(timeout)))
                if stop_state == "ready" and stop_clicks < 2:
                    self.operate_click(*cancel, name="取消停止后台战斗", after_sleep=.5,
                                       require_fresh_target=True)
                    stop_clicks += 1
                if stop_state == "absent" and self._frame_confirms_home(
                    self.capture_frame(), "取消停止框后主页复核",
                ):
                    stop_clear_frames += 1
                    if stop_clear_frames >= OVERLAY_CLEAR_FRAMES:
                        return CartridgeSpecialPageResult.STOP_DIALOG_CANCELLED
                else:
                    stop_clear_frames = 0
                if monotonic() >= end_at:
                    return CartridgeSpecialPageResult.BLOCKED_BG_RUNNING
                self.sleep(max(0.0, float(interval)))
                continue
            text = normalize_ocr_text(" ".join(str(box.name) for box in boxes))
            if home_popup_kind(text) == "反复战斗结果":
                return CartridgeSpecialPageResult.REPEAT_RESULT_SEEN
            reads_after_action += 1
            text, action_name, target_box = self._observe_cartridge_overlays(
                boxes, reward, rank, handled,
                allow_pvp_pages=allow_pvp_pages, allow_season_reward=allow_season_reward,
            )
            self.info_set("最近卡带特殊页面 OCR", text or "-")

            if (
                action_name
                and action_name not in handled
                and (action_name != rank.title or not rank.has_clicked)
                and target_box is not None
                and action_count < RECENT_CARTRIDGE_SPECIAL_PAGE_MAX_ACTIONS
                and self._click_cartridge_overlay(action_name, target_box)
            ):
                action_count += 1
                if action_name in RANK_OVERLAY_TITLES:
                    rank.has_clicked = True
                else:
                    handled.add(action_name)
                # A dismissal clicked near the deadline still needs fresh frames to
                # prove it closed; the action limit bounds deadline extensions.
                end_at = max(end_at, monotonic() + max(0.0, float(timeout)))
                reads_after_action = 0

            if (
                entry_ready is not None and reward.title is None and rank.title is None
                and reads_after_action >= OVERLAY_CLEAR_FRAMES and entry_ready()
            ):
                field_ready = True
                break

            if (
                (monotonic() >= end_at and reads_after_action >= OVERLAY_CLEAR_FRAMES)
                or (
                    action_count >= RECENT_CARTRIDGE_SPECIAL_PAGE_MAX_ACTIONS
                    and reward.title is None
                    and rank.title is None
                )
            ):
                break
            self.sleep(max(0.0, float(interval)))

        pending_title = reward.title or rank.title
        if pending_title:
            self.info_set(pending_title, "关闭未确认，停止卡带切换")
            return CartridgeSpecialPageResult.BLOCKED
        return (
            CartridgeSpecialPageResult.HANDLED
            if handled or field_ready else CartridgeSpecialPageResult.ABSENT
        )

    @classmethod
    def _pvp_special_page_action(
        cls,
        boxes: list,
        *,
        allow_season_reward: bool,
    ) -> tuple[str, str, object | None]:
        """Return a strict paired PVP special-page action from one OCR frame."""
        text = " ".join(
            str(getattr(box, "name", ""))
            for box in boxes
            if getattr(box, "name", "")
        )
        normalized = normalize_ocr_text(text)
        if any(word in normalized for word in ("停止自动战斗", "是否要停止", "自动战斗进度")):
            return text, "", None
        if (
            FIEND_HUNT_REWARD_TITLE in normalized
            and FIEND_HUNT_REWARD_DISMISS_TEXT in normalized
        ):
            return (
                text,
                FIEND_HUNT_REWARD_TITLE,
                cls._find_ocr_box(boxes, FIEND_HUNT_REWARD_DISMISS_TEXT),
            )
        if (
            allow_season_reward
            and GOLDEN_ARENA_REWARD_TITLE in normalized
            and GOLDEN_ARENA_REWARD_DISMISS_TEXT in normalized
        ):
            target = cls._find_ocr_box(boxes, GOLDEN_ARENA_REWARD_DISMISS_TEXT)
            return text, GOLDEN_ARENA_REWARD_TITLE, target
        if (
            allow_season_reward
            and "赛季奖励" in normalized
            and "点击画面即可返回" in normalized
        ):
            return text, "赛季奖励", cls._find_ocr_box(boxes, "点击画面即可返回")
        for title in RANK_OVERLAY_TITLES:
            titles = [b for b in boxes
                      if normalize_ocr_text(getattr(b, "name", "")).rstrip("。.!！") == title]
            confirms = [b for b in boxes if normalize_ocr_text(getattr(b, "name", "")) == "确认"]
            if len(titles) == 1 and len(confirms) == 1:
                title_point = cls._ocr_box_center(titles[0])
                confirm_point = cls._ocr_box_center(confirms[0])
                if (title_point and confirm_point and confirm_point[1] > title_point[1]
                        and abs(confirm_point[0] - title_point[0]) <= max(
                            getattr(titles[0], "width", 0), getattr(confirms[0], "width", 0))):
                    return text, title, confirms[0]
        return text, "", None

    def _pvp_special_page_ocr_boxes(
        self,
        frame: np.ndarray | None = None,
        *,
        name: str = "PVP 特殊页面",
    ) -> list:
        try:
            if frame is None:
                frame = self.capture_frame()
            threshold = self._resolve_ocr_threshold(
                "PVP OCR 阈值",
                "跑图跑商 OCR 阈值",
                "跑商 OCR 阈值",
                "跑图 OCR 阈值",
                default=0.2,
            )
            boxes = self.ocr(
                frame=frame,
                threshold=threshold,
                target_height=720,
                log=False,
                name=name,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set(f"{name} OCR 错误", str(exc))
            return []
        return list(boxes)

    def _recent_cartridge_ocr_boxes(self) -> list:
        return self._pvp_special_page_ocr_boxes(name="最近卡带特殊页面")

    @staticmethod
    def _find_ocr_box(boxes: list, keyword: str):
        normalized_keyword = normalize_ocr_text(keyword)
        for box in boxes:
            if normalized_keyword in normalize_ocr_text(getattr(box, "name", "")):
                return box
        return None

    _ocr_box_center = staticmethod(ocr_box_center)

    def _check_action_interval(self, action_name: Any, interval: float) -> bool:
        if interval <= 0:
            return True
        with self._action_interval_lock:
            now = monotonic()
            last_time = self._last_interval_action_time.get(action_name)
            if last_time is not None and now - last_time < interval:
                return False
            self._last_interval_action_time[action_name] = now
            return True

    def mark_logged_in(self) -> None:
        if self.scene is not None:
            self.scene.set_logged_in(True)

    def _task_stop_requested(self) -> bool:
        """Return whether the executor or user disabled this task.

        Long-running debug tasks may otherwise keep issuing clicks after the
        run panel calls ``disable()``.  The fallback attributes keep lightweight
        object.__new__ test doubles and non-standard task hosts compatible.
        """
        if getattr(self, "_enabled", True) is False:
            task_stopped()
            return True
        checker = getattr(self, "exit_is_set", None)
        # Lightweight object.__new__ test doubles do not have the executor
        # state that backs the framework's inherited checker.  Preserve their
        # compatibility while keeping real task instances fail-closed.
        has_runtime_state = bool(
            getattr(self, "__dict__", {}).get("_enabled", None) is not None
            or getattr(self, "__dict__", {}).get("_executor", None) is not None
        )
        if callable(checker) and has_runtime_state:
            try:
                stopped = bool(checker())
                if stopped:
                    task_stopped()
                return stopped
            except Exception:
                # A broken stop signal must fail closed; continuing to issue
                # clicks after the executor becomes unavailable is unsafe.
                task_stopped()
                return True
        return False

    def _observe_cartridge_overlays(
        self, boxes: list, reward: _PendingOverlay, rank: _PendingOverlay, handled: set[str],
        *, allow_pvp_pages: bool, allow_season_reward: bool,
    ) -> tuple[str, str, object | None]:
        """Update pending overlays from one frame and select its confirmed action pair."""
        text = " ".join(str(getattr(box, "name", "")) for box in boxes)
        normalized = normalize_ocr_text(text)
        action_name, target_box = "", None
        if any(word in normalized for word in ("停止自动战斗", "是否要停止", "自动战斗进度")):
            return text, action_name, target_box
        for title, dismiss_text in (
            (FIEND_HUNT_REWARD_TITLE, FIEND_HUNT_REWARD_DISMISS_TEXT),
            (GOLDEN_ARENA_REWARD_TITLE, GOLDEN_ARENA_REWARD_DISMISS_TEXT),
        ):
            if title in normalized or dismiss_text in normalized:
                reward.observe(title, is_readable=True)
                if title in normalized:
                    action_name = title
                    target_box = self._find_ocr_box(boxes, dismiss_text)
                break
        else:
            closed = reward.observe(None, is_readable=bool(normalized))
            if closed:
                self.info_set(closed, "已确认关闭")
        if reward.title is not None:
            # A covering reward page interrupts the rank overlay's clear-frame sequence.
            rank.clear_frames = 0
        if reward.title is None:
            text, action_name, target_box = self._pvp_special_page_action(
                boxes, allow_season_reward=allow_season_reward and allow_pvp_pages,
            )
            rank_title = next((title for title in RANK_OVERLAY_TITLES
                               if any(normalize_ocr_text(b.name).rstrip("。.!！") == title
                                      for b in boxes)), None)
            closed = rank.observe(rank_title, is_readable=bool(normalized))
            if closed:
                handled.add(closed)
        return text, action_name, target_box

    def _click_cartridge_overlay(self, action_name: str, target_box) -> bool:
        point = self._ocr_box_center(target_box)
        if point is None:
            return False
        frame_width = max(1, int(self.width))
        frame_height = max(1, int(self.height))
        self.info_set("当前阶段", f"处理最近卡带{action_name}")
        self.operate_click(
            max(0.0, min(1.0, point[0] / frame_width)),
            max(0.0, min(1.0, point[1] / frame_height)),
            after_sleep=0.5,
        )
        return True


def task_info_snapshot(task) -> dict:
    """Best-effort thread-safe copy of ``task.info`` for any task object.

    ``BaseBD2Task`` (and subclasses) expose a locked ``info_snapshot``; tasks
    outside that hierarchy — raw ok-framework tasks or plain stubs — only get an
    unlocked ``dict`` copy.  For those, a concurrent
    mutation can still surface as ``RuntimeError`` mid-copy, which is swallowed
    into an empty snapshot so UI/diagnostics readers stay alive.
    Callers that must know about snapshot failures (diagnostics) perform their
    own strict copy instead of relying on this fallback.
    """
    snapshot = getattr(task, "info_snapshot", None)
    if callable(snapshot):
        return snapshot()
    try:
        return dict(getattr(task, "info", None) or {})
    except RuntimeError:
        return {}
