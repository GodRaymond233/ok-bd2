import re
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from ok.core.events import communicate
from ok.task.exceptions import CaptureException, FinishedException, TaskDisabledException
from pywintypes import error as WindowsError

from src.diagnostics.runtime import task_error
from src.icons import TaskIcon as FluentIcon
from src.interaction.BD2Interaction import InputTargetChanged
from src.tasks.BaseBD2Task import BaseBD2Task, GameFrameUnavailable, HomeModalStuck
from src.tasks.login_gate import login_ready, release_after_login
from src.tasks.map_trade.models import MatchResult, TemplateSpec
from src.utils import task_vision
from src.utils.ocr_utils import normalize_ocr_text

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_DIR = PROJECT_ROOT / "recognition-assets" / "template-assets"
PRELOGIN_STATES = frozenset({"waiting", "browndustx", "waiting_update", "downloading"})
DOWNLOAD_PROGRESS_PATTERN = re.compile(
    r"(?<!\d)(?:100(?:[.,]0+)?|\d{1,2}(?:[.,]\d+)?)\s*[%％]"
)
TITLE_VERSION_ROI = (0.0, 0.0, 0.40, 0.12)
TITLE_LOGO_ROI = (0.50, 0.25, 0.95, 0.50)
TITLE_VERSION_PATTERN = re.compile(r"v\d+\.\d+\.\d+", re.IGNORECASE)


def _title_box_in_roi(frame, box, roi):
    coordinates = [getattr(box, key, None) for key in ("x", "y", "width", "height")]
    if any(value is None for value in coordinates):
        return False
    x, y, width, height = coordinates
    frame_height, frame_width = frame.shape[:2]
    return (roi[0] <= (x + width / 2) / frame_width <= roi[2]
            and roi[1] <= (y + height / 2) / frame_height <= roi[3])


def _title_version_visible(frame, boxes):
    return any(TITLE_VERSION_PATTERN.search(str(getattr(box, "name", "")))
               and _title_box_in_roi(frame, box, TITLE_VERSION_ROI) for box in boxes)


def title_boot_screen(frame, boxes):
    """The version and game logo must both occupy their title-screen regions."""
    if not _title_version_visible(frame, boxes):
        return False
    return any(
        ("browndust" in normalize_ocr_text(getattr(box, "name", ""), alnum_only=True)
         or "棕色尘埃" in str(getattr(box, "name", "")))
        and _title_box_in_roi(frame, box, TITLE_LOGO_ROI)
        for box in boxes
    )


def touch_prompt_point(frame, boxes):
    """Locate the title prompt, including words split across adjacent OCR boxes."""
    height, width = frame.shape[:2]
    words = []
    for box in boxes:
        word = normalize_ocr_text(box.name, alnum_only=True).replace("0", "o").replace("5", "s")
        if word not in {"touch", "to", "start", "touchto", "tostart", "touchtostart"}:
            continue
        x, y = box.x + box.width / 2, box.y + box.height / 2
        if (.15 <= x / width <= .88 and .5 <= y / height <= .95
                and .012 <= box.height / height <= .09):
            words.append((box.x, box.y, box.width, box.height, word))
    words.sort()
    for index, (left, top, w, h, word) in enumerate(words):
        right, bottom = left + w, top + h
        for x, y, w2, h2, suffix in words[index + 1:]:
            if word == "touchtostart":
                break
            if abs(y + h2 / 2 - top - h / 2) > .6 * max(h, h2) or x - right > .04 * width:
                continue
            right, bottom, word = x + w2, max(bottom, y + h2), word + suffix
        if word == "touchtostart":
            return (left + right) / (2 * width), (top + bottom) / (2 * height)
    return None


class AutoLoginTask(BaseBD2Task):
    status_keys = [
        "阶段",
        "内部状态",
        "最后动作",
        "状态",
        "BrownDustX",
        "BrownDustX 阈值",
        "BrownDustX 像素",
        "BrownDustX 像素阈值",
        "BrownDustX OCR",
        "BrownDustX Confirm",
        "BrownDustX Confirm 阈值",
        "BrownDustX Confirm 像素",
        "BrownDustX Confirm 像素阈值",
        "BrownDustX Confirm OCR",
        "BrownDustX Confirm 点击",
        "登录页 OCR",
        "更新下载",
        "下载进度",
        "更新下载点击",
        "TOUCH TO START",
        "TOUCH TO START 阈值",
        "加载页面",
        "加载页面阈值",
        "主页左列命中数",
        "主页亮度 p95",
        "主页抽抽乐 OCR",
        "主页 UI 等待宽限秒数",
        "主页连续确认秒数",
        "BDXConfirm 点击 X 百分比",
        "BDXConfirm 点击 Y 百分比",
        "登录按钮点击 X 百分比",
        "登录按钮点击 Y 百分比",
        "主页弹窗",
        "整页退出",
        "匹配错误",
        "Log",
        "Warning",
        "Error",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.group_name = "启动"
        self.group_icon = FluentIcon.GAME
        self.name = "自动登录游戏"
        self.description = "游戏启动后自动登录游戏"
        self.icon = FluentIcon.ACCEPT
        self.visible = True
        self.trigger_interval = 1.0
        self.default_config.update(
            {
                "_enabled": True,
                "BrownDustX 阈值": 0.82,
                "BrownDustX 像素阈值": 0.86,
                "BrownDustX Confirm 阈值": 0.82,
                "BrownDustX Confirm 像素阈值": 0.86,
                "BrownDustX OCR 阈值": 0.2,
                "TOUCH TO START 阈值": 0.78,
                "加载页面阈值": 0.72,
                "主页 UI 等待宽限秒数": 15.0,
                "主页连续确认秒数": 3.0,
                "登录后主页总等待秒数": 300.0,
                "登录超时重试间隔秒数": 60.0,
                "BDXConfirm 点击 X 百分比": 50.0,
                "BDXConfirm 点击 Y 百分比": 67.5926,
                "登录按钮点击 X 百分比": 72.2396,
                "登录按钮点击 Y 百分比": 65.0926,
                # 游戏已登录但不在主界面（如格鲁菲餐厅）时，自动返回主页。
                # 纯后台 PostMessage 点击/按键对该 Unity 游戏无效（2026-09-05 实测），
                # 必须走正式 operate_click（移动真实光标）或前台按键。
                "游戏内返回主页尝试间隔秒数": 4.0,
                "游戏内返回主页最大尝试次数": 3,
                "返回主页后加载等待秒数": 6.0,
            }
        )
        # 点击位置是脚本作者标定的固定值，不属于日常可调项；值保留、行隐藏。
        for key in self.default_config:
            if key.endswith("百分比"):
                self.config_type[key] = {"hidden": True}
        self._templates: dict[str, np.ndarray] = {}
        self._template_masks: dict[str, np.ndarray | None] = {}
        self._state = "waiting"
        self._home_bright_since: float | None = None
        self._login_clicked_at: float | None = None
        self._login_retry_not_before = 0.0
        self._last_confirm_click_at = 0.0
        self._last_download_click_at = 0.0
        self._esc_home_attempts = 0
        self._last_esc_home_at = 0.0
        self._esc_home_wait_since: float | None = None
        self._esc_hold_until = 0.0
        self._esc_home_user_notified_at = 0.0
        self._session_window = None
        self.halted_window = None
        self._touch_candidate = None
        self._login_retry_used = False
        self._missing_template_names: set[str] = set()
        self._match_error_names: set[str] = set()
        self._match_pause_until = 0.0
        self._news_page_back_attempts = 0
        self._news_page_back_exhausted = False
        self._window_unstable_since = None
        self._window_unstable_warned = False

    def on_create(self):
        self._enabled = bool(self.config.get("_enabled", True))
        self._set_stage("等待登录页")
        self._set_action("自动登录已启用，等待启动游戏后的画面识别。")

    def enable(self):
        self.resume_session()
        was_enabled = self._enabled
        super().enable()
        self.config["_enabled"] = True
        if not was_enabled:
            self._reset_login_state("自动登录已重新启用，等待启动游戏后的画面识别。")

    def disable(self):
        self.resume_session()
        super().disable()
        self.config["_enabled"] = False
        # 用户停用自动登录后不再有人放行挂起的批次，立即放行让其自行确认主页。
        release_after_login(self.executor)

    def should_trigger(self):
        if not super().should_trigger():
            return False
        if self.halted_window is not None:
            window = self._game_window()
            if not all(window) or window == self.halted_window:
                return False
            self.resume_session()
        self._sync_session_window()
        return not self._finished and monotonic() >= self._login_retry_not_before

    @property
    def _finished(self):
        return self._state == "done"

    def _game_window(self):
        window = getattr(getattr(self.executor, "device_manager", None), "hwnd_window", None)
        return getattr(window, "pid", None), getattr(window, "hwnd", None)

    def _sync_session_window(self):
        window = self._game_window()
        if not all(window):
            return
        if self._session_window is None:
            self._session_window = window
        elif window != self._session_window:
            self._reset_login_state("游戏窗口已更换，重新确认登录。")
            self._session_window = window

    def check_login_screen(self, frame, *, prompt_visible=False):
        if prompt_visible or self._passes(
            self._match(frame, TOUCH_TO_START_TEMPLATE), TOUCH_TO_START_TEMPLATE,
        ):
            self._reset_login_state("已回到开始游戏画面，重新登录。")

    @property
    def login_pending(self):
        window = self._game_window()
        return self._enabled and self.halted_window is None and (
            not self._finished or (all(window) and self._session_window != window)
        )

    def halt_session(self):
        self.halted_window = self._game_window()
        self._set_stage("本次自动登录已停止")

    def resume_session(self):
        if self.halted_window is not None:
            self._reset_login_state()
            self._login_retry_not_before = 0.0
            self.halted_window = None

    def click(self, *args, **kwargs):
        # operate_click may wait for the user's mouse before dispatch.
        if self.halted_window is not None:
            raise TaskDisabledException()
        return super().click(*args, **kwargs)

    def run(self):
        try:
            return self._run_login()
        except InputTargetChanged as error:
            if not error.input_not_dispatched:
                raise
            return self._on_window_unstable()
        except TimeoutError as error:
            if not getattr(error, "input_not_dispatched", False):
                raise
            return self._on_window_unstable()
        except (CaptureException, WindowsError) as error:
            if isinstance(error, WindowsError) and error.winerror != 1400:
                raise
            self._touch_candidate = None
            self._home_bright_since = None
            self._set_stage("等待游戏启动")
            return False
        except HomeModalStuck as error:
            self._state = "modal_stuck"
            self._login_retry_not_before = monotonic() + 60
            self._set_stage("等待手动关闭主页弹窗")
            self.log_warning(str(error), notify=True)
            return False

    def _on_window_unstable(self):
        now = monotonic()
        self._touch_candidate = None
        self._home_bright_since = None
        self._login_retry_not_before = now + 2.0
        self._set_stage("等待游戏窗口稳定")
        if self._window_unstable_since is None:
            self._window_unstable_since = now
        if not self._window_unstable_warned and now - self._window_unstable_since >= 60:
            self._window_unstable_warned = True
            self.log_warning("自动登录：游戏窗口或输入环境持续变化，等待稳定后继续。", notify=True)
            self._save_flow_diagnostic("auto_login_window_unstable")
        return False

    def _run_login(self):
        if self.halted_window is not None:
            return False
        self._sync_session_window()
        if self._finished or monotonic() < self._login_retry_not_before:
            return False
        try:
            frame = self.capture_frame()
        except GameFrameUnavailable:
            self._touch_candidate = None
            self._home_bright_since = None
            self._set_stage("等待游戏启动")
            return False

        self._window_unstable_since = None
        self._window_unstable_warned = False
        now = monotonic()
        signals = self._read_home_confirmation_signals(frame, "登录主页")
        confirmed, hits, brightness, gacha = signals
        if scene := getattr(self.executor, "scene", None):
            scene.record_home(confirmed)
        self.info_set("主页左列命中数", hits)
        self.info_set("主页亮度 p95", round(brightness))
        self.info_set("主页抽抽乐 OCR", gacha or "-")
        if confirmed:
            self._touch_candidate = None
            if self._home_bright_since is None:
                self._home_bright_since = now
            self._set_stage("主页确认中")
            if now - self._home_bright_since >= float(self.config.get("主页连续确认秒数", 3.0)):
                self.mark_logged_in()
                if self._session_window is None:
                    self._session_window = self._game_window()
                self._state = "done"
                self._set_stage("已完成")
                self._set_action("首页已稳定，自动登录结束。")
            return False

        self._home_bright_since = None
        if self._state != "modal_stuck" and self._login_wait_timed_out(now):
            self._handle_login_wait_timeout(now)
            return False
        if (self._state == "waiting_loading" and self._login_clicked_at is not None
                and (self._login_retry_used or now - self._login_clicked_at > 25)):
            self._login_retry_used = True
            self._state = "waiting"
        title = self._state not in PRELOGIN_STATES and self._title_on_screen(frame)
        if title and self._state != "waiting_loading":
            self._reset_login_state("已回到游戏标题画面，重新识别登录。")
            return self._wait_browndustx_then_login(frame)
        if title:
            if (self._login_clicked_at is not None and now - self._login_clicked_at >= 6
                    and self._retry_title_prompt(frame)):
                return False
            self._set_stage("登录加载中")
            return False
        if self.dismiss_home_announcement(frame, signals, "自动登录"):
            self._touch_candidate = None
            if self._login_clicked_at is None:
                self._login_clicked_at = now
            self._state = "clearing"
            self._set_stage("清理弹窗")
            return False
        if self._state == "modal_stuck":
            self._reset_login_state("主页弹窗已移除，重新确认游戏画面。")
        if self._state in PRELOGIN_STATES:
            return self._wait_browndustx_then_login(frame)

        if self._passes(self._match(frame, LOADING_TEMPLATE), LOADING_TEMPLATE):
            self._touch_candidate = None
            self._set_stage("登录加载中")
        elif (self._state == "waiting_loading" and not self._login_retry_used
              and self._login_clicked_at is not None and 6 <= now - self._login_clicked_at <= 25
              and self._retry_title_prompt(frame)):
            return False
        elif not self._escape_news_page(frame) and not self._news_page_back_exhausted:
            if not self._maybe_return_home(frame):
                self._set_stage("等待主页")
        return False

    def after_trigger(self):
        """Publish the successful handoff after the executor has released the input slot."""
        if not self._finished or self.halted_window is not None:
            return
        release_after_login(self.executor)
        communicate.task.emit(self)
        self.log_info("自动登录：已确认首页，登录流程结束。", notify=True)
        login_ready.emit()

    def _wait_browndustx_then_login(self, frame) -> bool:
        previous, self._touch_candidate = self._touch_candidate, None
        boxes, login_text = self._login_page_ocr(frame)
        download_button = self._find_update_download_button(boxes)
        if download_button is not None:
            self._handle_update_download_prompt(download_button)
            return False

        progress = self._download_progress_text(boxes)
        if progress:
            self._login_retry_used = False
            self._state = "downloading"
            self.info_set("更新下载", "正在下载")
            self.info_set("下载进度", progress)
            self.info_set("BrownDustX", "-")
            self.info_set("BrownDustX 像素", "-")
            self.info_set("BrownDustX Confirm", "-")
            self.info_set("BrownDustX Confirm 像素", "-")
            self.info_set("BrownDustX Confirm OCR", "-")
            self.info_set("TOUCH TO START", "-")
            self._set_stage("更新下载中")
            self._set_action(f"检测到游戏数据正在下载，当前进度 {progress}，继续等待。")
            self.log_info(f"自动登录：游戏数据正在下载，progress={progress}")
            return False

        browndustx = self._match(frame, BROWNDUSTX_TEMPLATE)
        self.info_set("BrownDustX", f"{browndustx.score:.3f}")
        self.info_set("BrownDustX 像素", f"{browndustx.pixel_score:.3f}")

        # Confirm must be checked independently. The BrownDustX panel contains
        # version-dependent text, so its coarse template cannot gate the stable
        # Confirm button.
        confirm = self._match(frame, CONFIRM_TEMPLATE)
        self.info_set("BrownDustX Confirm", f"{confirm.score:.3f}")
        self.info_set("BrownDustX Confirm 像素", f"{confirm.pixel_score:.3f}")
        if self._is_browndustx_confirm(frame, confirm):
            self._handle_browndustx_confirm_match(confirm)
            return False

        confirm_box = self._find_browndustx_confirm_ocr_box(boxes)
        if confirm_box is not None:
            self.info_set("BrownDustX Confirm OCR", getattr(confirm_box, "name", "CONFIRM"))
            self._handle_browndustx_confirm_ocr(confirm_box)
            return False

        touch_to_start = self._match(frame, TOUCH_TO_START_TEMPLATE)
        self.info_set("TOUCH TO START", f"{touch_to_start.score:.3f}")
        self.info_set("加载页面", "-")
        self.info_set("小屋按钮", "-")
        panel = self._is_browndustx_present(browndustx)
        blocked = self._prompt_obscured(login_text)
        template = self._passes(touch_to_start, TOUCH_TO_START_TEMPLATE)
        point = None if blocked or panel or template else touch_prompt_point(frame, boxes)
        self._touch_candidate = point
        if point and (not previous or any(abs(a - b) > .03 for a, b in zip(previous, point))):
            self._set_stage("复核登录提示")
            return False
        if not blocked and (template or point):
            if self._login_retry_used:
                self._set_stage("等待登录响应")
                return False
            self.info_set("更新下载", "-")
            self.info_set("下载进度", "-")
            self._click_login_after_touch(touch_to_start, point)
            self._touch_candidate = None
            return False

        if panel:
            self._state = "browndustx"
            self.info_set("BrownDustX OCR", login_text or "-")
            self._set_stage("BrownDustX 加载")
            self._set_action("等待 BrownDustX Confirm、更新下载提示或 TOUCH TO START。")
        elif self._state == "downloading":
            self._set_stage("等待更新下载完成")
            self._set_action("当前帧未读取到下载进度，等待下载转场或 TOUCH TO START。")
        elif self._state == "waiting_update":
            self._set_stage("等待更新或登录页")
            self._set_action("Confirm 已处理，等待更新下载提示或 TOUCH TO START。")
        else:
            if title_boot_screen(frame, boxes):
                self._esc_home_wait_since = None
                self._set_stage("游戏启动中")
                return False
            if self._escape_news_page(frame, boxes=boxes, text=login_text):
                return False
            if getattr(self, "_news_page_back_exhausted", False):
                return False
            if self._maybe_return_home(frame):
                return False
            self._state = "waiting"
            self._set_stage("等待登录页")
            self._set_action("等待 BrownDustX、Confirm、更新下载提示或 TOUCH TO START。")
        self.log_info(
            "自动登录：登录前等待中，"
            f"browndustx={browndustx.score:.3f}, confirm={confirm.score:.3f}, "
            f"touch={touch_to_start.score:.3f}, state={self._state}"
        )
        return False

    def _title_on_screen(self, frame):
        vision = self._quick_vision()
        boxes = vision.ocr_boxes(
            frame, "登录标题版本", relative_roi=TITLE_VERSION_ROI, target_height=0,
            raise_on_error=True,
        )
        if not _title_version_visible(frame, boxes):
            return False
        boxes += vision.ocr_boxes(
            frame, "登录标题标志", relative_roi=TITLE_LOGO_ROI, target_height=0,
            raise_on_error=True,
        )
        return title_boot_screen(frame, boxes)

    def _handle_browndustx_confirm_match(self, confirm: MatchResult) -> None:
        self._login_retry_used = False
        self._state = "waiting_update"
        self._set_stage("BrownDustX 异常确认")
        self._set_action("检测到 BrownDustX Confirm，点击确认按钮。")
        self.log_info(f"自动登录：检测到 BrownDustX Confirm，score={confirm.score:.3f}")
        now = monotonic()
        if now - self._last_confirm_click_at < 2.0:
            return
        self._sleep_after_recognition()
        self._click_match_center(confirm, after_sleep=1.0)
        self._last_confirm_click_at = now

    @staticmethod
    def _prompt_obscured(text):
        return any(word in text.lower() for word in (
            "确认", "取消", "重试", "维护中", "下载容量", "网络错误", "confirm", "sign in",
        ))

    def _retry_title_prompt(self, frame):
        boxes, text = self._login_page_ocr(frame)
        point = None if self._prompt_obscured(text) else touch_prompt_point(frame, boxes)
        previous, self._touch_candidate = self._touch_candidate, point
        if point is None or self._is_browndustx_present(self._match(frame, BROWNDUSTX_TEMPLATE)):
            self._touch_candidate = None
            return False
        if previous and all(abs(a - b) <= .03 for a, b in zip(previous, point)):
            self._login_retry_used = True
            self._click_login_after_touch(self._match(frame, TOUCH_TO_START_TEMPLATE), point)
            self._touch_candidate = None
        return True

    def _handle_browndustx_confirm_ocr(self, confirm_box) -> None:
        self._login_retry_used = False
        self._state = "waiting_update"
        self._set_stage("BrownDustX 异常确认")
        self._set_action("模板未命中，但 OCR 检测到 BrownDustX Confirm，点击文字中心。")
        now = monotonic()
        if now - self._last_confirm_click_at < 2.0:
            return
        self.log_info("自动登录：通过 BrownDustX 上下文与精确 CONFIRM OCR 处理确认页。")
        self._sleep_after_recognition()
        if self._click_ocr_box_center(
            confirm_box,
            status_key="BrownDustX Confirm 点击",
            after_sleep=1.0,
        ):
            self._last_confirm_click_at = now

    def _handle_update_download_prompt(self, download_button) -> None:
        self._login_retry_used = False
        self._state = "downloading"
        self.info_set("更新下载", "等待确认")
        self.info_set("下载进度", "-")
        self._set_stage("确认更新下载")
        self._set_action("检测到游戏数据下载确认页，点击右侧“下载”按钮。")
        now = monotonic()
        if now - self._last_download_click_at < 3.0:
            return
        self.log_info("自动登录：检测到游戏数据下载确认页，点击 OCR 下载按钮中心。")
        self._sleep_after_recognition()
        if self._click_ocr_box_center(
            download_button,
            status_key="更新下载点击",
            after_sleep=1.0,
        ):
            self._last_download_click_at = now
            self.info_set("更新下载", "已点击下载")

    def _login_page_ocr(self, frame) -> tuple[list, str]:
        try:
            boxes = list(
                self.ocr(
                    frame=frame,
                    threshold=float(self.config.get("BrownDustX OCR 阈值", 0.2)),
                    target_height=720,
                    log=False,
                    name="自动登录页面",
                )
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set("登录页 OCR", f"错误：{exc}")
            self.info_set("更新下载", "-")
            self.info_set("下载进度", "-")
            return [], ""

        text = " ".join(
            str(getattr(box, "name", ""))
            for box in boxes
            if getattr(box, "name", "")
        )
        self.info_set("登录页 OCR", text or "-")
        self.info_set("更新下载", "-")
        self.info_set("下载进度", "-")
        return boxes, text

    def _find_browndustx_confirm_ocr_box(self, boxes: list):
        combined = self._normalize_ocr_text(
            " ".join(str(getattr(box, "name", "")) for box in boxes)
        )
        if "browndustx" not in combined and "bdx" not in combined:
            return None
        return next(
            (
                box
                for box in boxes
                if self._normalize_ocr_text(getattr(box, "name", "")) == "confirm"
            ),
            None,
        )

    def _find_update_download_button(self, boxes: list):
        combined = self._normalize_ocr_text(
            " ".join(str(getattr(box, "name", "")) for box in boxes)
        )
        if "下载容量" not in combined or "可用空间" not in combined:
            return None

        cancel_box = next(
            (
                box
                for box in boxes
                if self._normalize_ocr_text(getattr(box, "name", "")) == "取消"
            ),
            None,
        )
        if cancel_box is None:
            return None
        cancel_center = self._ocr_box_center(cancel_box)
        if cancel_center is None:
            return None

        candidates = []
        for box in boxes:
            if self._normalize_ocr_text(getattr(box, "name", "")) != "下载":
                continue
            center = self._ocr_box_center(box)
            if center is None or center[0] <= cancel_center[0]:
                continue
            row_tolerance = 1.5 * max(
                12.0,
                float(getattr(cancel_box, "height", 0) or 0),
                float(getattr(box, "height", 0) or 0),
            )
            if abs(center[1] - cancel_center[1]) > row_tolerance:
                continue
            candidates.append((abs(center[1] - cancel_center[1]), center[0], box))
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2]

    def _download_progress_text(self, boxes: list) -> str:
        combined = self._normalize_ocr_text(
            " ".join(str(getattr(box, "name", "")) for box in boxes)
        )
        if "正在下载" not in combined:
            return ""
        match = DOWNLOAD_PROGRESS_PATTERN.search(combined)
        return match.group(0) if match else ""

    def _click_ocr_box_center(
        self,
        box,
        *,
        status_key: str,
        after_sleep: float,
    ) -> bool:
        point = self._ocr_box_center(box)
        if point is None:
            return False
        x, y = round(point[0]), round(point[1])
        self.info_set(status_key, f"{x},{y}")
        self.operate_click(x, y, after_sleep=after_sleep)
        return True

    def _click_login_after_touch(self, touch_to_start: MatchResult, point=None) -> None:
        self._set_stage("点击登录")
        self._set_action("检测到 TOUCH TO START，点击登录按钮。")
        self.log_info(f"自动登录：TOUCH TO START 模板={touch_to_start.score:.3f}，OCR={point}")
        self._sleep_after_recognition()
        self.operate_click(
            *(point or (self._percent_config("登录按钮点击 X 百分比"),
                        self._percent_config("登录按钮点击 Y 百分比"))),
            after_sleep=2.0,
        )
        self._state = "waiting_loading"
        self._home_bright_since = None
        self._login_clicked_at = monotonic()
        self._login_retry_not_before = 0.0
        self._esc_home_wait_since = None
        self._esc_home_attempts = 0

    def _login_wait_timed_out(self, now: float) -> bool:
        if self._login_clicked_at is None:
            return False
        total_seconds = float(self.config.get("登录后主页总等待秒数", 300.0))
        return now - self._login_clicked_at > total_seconds

    def _handle_login_wait_timeout(self, now: float) -> None:
        self._save_flow_diagnostic("auto_login_home_timeout_failed")
        task_error()
        waited = now - (self._login_clicked_at or 0.0)
        retry_delay = float(self.config.get("登录超时重试间隔秒数", 60.0))
        self.log_warning(
            f"自动登录：登录后等待主页 UI 超时，已等待 {waited:.0f} 秒，"
            f"重置登录流程并延后 {retry_delay:.0f} 秒重试。",
            notify=True,
        )
        self.info_set("状态", "登录后等待主页超时")
        self._reset_login_state()
        self._login_retry_not_before = now + retry_delay

    @staticmethod
    def _empty_match() -> MatchResult:
        return MatchResult(-1.0, (0, 0), (0, 0))

    def _match(self, frame, spec: TemplateSpec) -> MatchResult:
        empty = self._empty_match()
        if monotonic() < self._match_pause_until:
            return empty

        try:
            return task_vision.match_template(
                frame,
                spec,
                self.config,
                TEMPLATE_DIR,
                cache=self._templates,
                min_size=8,
                loader=lambda _template_dir, spec: (
                    self._load_template(spec),
                    self._load_template_mask(spec),
                ),
            )
        except RuntimeError as exc:
            if spec.name not in self._missing_template_names:
                self._missing_template_names.add(spec.name)
                self.log_warning(str(exc), notify=True)
            return empty
        except (cv2.error, MemoryError) as exc:
            self._match_pause_until = monotonic() + 2.0
            message = f"图像匹配内存不足，暂停识别2秒：{spec.name}"
            self.info_set("匹配错误", message)
            if spec.name not in self._match_error_names:
                self._match_error_names.add(spec.name)
                self.log_warning(f"{message}；{exc}", notify=True)
            return empty

    def _load_template(self, spec: TemplateSpec) -> np.ndarray:
        return task_vision.load_template(TEMPLATE_DIR, spec, cache=self._templates)[0]

    def _load_template_mask(self, spec: TemplateSpec) -> np.ndarray | None:
        return task_vision.load_template(TEMPLATE_DIR, spec, cache=self._templates)[1]

    def _passes(self, result: MatchResult, spec: TemplateSpec) -> bool:
        return task_vision.passes_match(result, spec, self.config)

    def _passes_strict(self, result: MatchResult, spec: TemplateSpec) -> bool:
        if not self._passes(result, spec):
            return False
        pixel_key = f"{spec.threshold_key.removesuffix('阈值')}像素阈值"
        pixel_threshold = self.config.get(pixel_key)
        if pixel_threshold is None:
            return True
        return result.pixel_score >= float(pixel_threshold)

    def _is_browndustx_present(self, browndustx: MatchResult) -> bool:
        if self._passes_strict(browndustx, BROWNDUSTX_TEMPLATE):
            return True
        pixel_threshold = float(self.config.get("BrownDustX 像素阈值", 0.86))
        return browndustx.pixel_score >= pixel_threshold

    def _is_browndustx_confirm(
        self,
        frame,
        confirm: MatchResult,
    ) -> bool:
        if not self._passes_strict(confirm, CONFIRM_TEMPLATE):
            self.info_set("BrownDustX Confirm OCR", "-")
            return False

        button_text = self._ocr_match_region_text(frame, confirm, name="browndustx_confirm_ocr")
        self.info_set("BrownDustX Confirm OCR", button_text or "-")
        return "confirm" in self._normalize_ocr_text(button_text)

    def _percent_config(self, key: str) -> float:
        return max(0.0, min(1.0, float(self.config[key]) / 100.0))

    def _click_match_center(self, result: MatchResult, after_sleep: float = 0.0) -> None:
        x = round(result.position[0] + result.size[0] / 2)
        y = round(result.position[1] + result.size[1] / 2)
        self.info_set("BrownDustX Confirm 点击", f"{x},{y}")
        self.operate_click(x, y, after_sleep=after_sleep)

    def _escape_news_page(self, frame, *, boxes=None, text=None) -> bool:
        """退出「新闻/公告」整页；有明确返回控件的子页不消耗返回主页重试预算。

        2026-11-16 实机：登录后停在新闻/公告页，旧逻辑找不到房子按钮、
        也匹配不到左上角返回条，3 次「返回主页」用尽后永久停在提示上。
        """
        if not self.dismiss_fullscreen_news_page(
            frame,
            boxes=boxes,
            ocr_text=text,
            context="自动登录",
        ):
            if getattr(self, "_news_page_back_exhausted", False):
                self._set_stage("等待手动返回主页")
                self._set_action("新闻/公告页返回次数已用尽，请手动返回主页。")
            return False
        if int(getattr(self, "_news_page_back_attempts", 0)) <= 2:
            self._esc_home_attempts = 0
        self._set_stage("退出新闻/公告页")
        self._set_action("检测到新闻/公告整页，点击左上角返回回到主页。")
        return True

    def _maybe_return_home(self, frame) -> bool:
        """既非登录页也非主页（如格鲁菲餐厅）时自动返回主页。

        走到这里时登录页信号已排除、主页未确认。只通过
        BaseBD2Task.auto_return_main_home() 在正面识别到房子图像或左上角“返回”时才点击；
        OCR 失败/无证据则安全停止。不使用抢前台/后台 ESC（评审意见1）。
        """
        now = monotonic()
        attempts = int(getattr(self, "_esc_home_attempts", 0))
        interval = float(self.config.get("游戏内返回主页尝试间隔秒数", 4.0))
        max_attempts = int(self.config.get("游戏内返回主页最大尝试次数", 3))
        load_wait = float(self.config.get("返回主页后加载等待秒数", 6.0))
        grace_seconds = float(self.config.get("主页 UI 等待宽限秒数", 15.0))

        if getattr(self, "_esc_home_wait_since", None) is None:
            self._esc_home_wait_since = now
        wait_since = self._esc_home_wait_since

        # 宽限期内保持“等待登录页”，避免把加载/转场误判成非主页而误操作。
        if attempts == 0 and now - wait_since < grace_seconds:
            return False

        if attempts >= max_attempts:
            if now - getattr(self, "_esc_home_user_notified_at", 0.0) >= 60.0:
                self._esc_home_user_notified_at = now
                self._set_stage("等待手动返回主页")
                self._set_action("多次自动返回主页失败，请在游戏内手动返回主界面。")
                self._save_flow_diagnostic("auto_login_return_home_failed")
                task_error()
                self.log_info(
                    "自动登录：多次自动返回主页失败，请手动返回主界面。",
                    notify=True,
                )
            return True

        cooldown_remaining = self.auto_return_home_cooldown_remaining()
        if cooldown_remaining > 0:
            self._esc_hold_until = max(
                getattr(self, "_esc_hold_until", 0.0),
                now + cooldown_remaining,
            )
            self._set_stage("返回主页")
            self._set_action(
                f"自动返回主页失败冷却中，剩余 {cooldown_remaining:.0f} 秒。"
            )
            return True

        # 刚操作过：游戏可能正在转场加载，先等加载完成，别重复操作。
        if now < getattr(self, "_esc_hold_until", 0.0):
            self._set_stage("返回主页")
            self._set_action("已操作返回主页，等待游戏加载完成后确认主页。")
            return True

        loading = self._match(frame, LOADING_TEMPLATE)
        if self._passes(loading, LOADING_TEMPLATE):
            self._esc_hold_until = max(
                getattr(self, "_esc_hold_until", 0.0),
                now + 1.0,
            )
            self._set_stage("返回主页")
            self._set_action("检测到加载画面，等待加载完成。")
            return True

        if now - getattr(self, "_last_esc_home_at", 0.0) < interval:
            return True

        attempt_no = attempts + 1
        self._esc_home_attempts = attempt_no
        self._last_esc_home_at = now
        self._esc_hold_until = now + load_wait
        self._set_stage("返回主页")
        self._set_action(f"自动返回主页（第 {attempt_no}/{max_attempts} 次）。")
        self.log_info(
            "自动登录：检测到游戏内非主页界面，尝试自动返回主页"
            f"（第 {attempt_no}/{max_attempts} 次）。",
            notify=attempt_no == 1,
        )
        self.auto_return_main_home(notify_failure=False)
        return True

    def _reset_login_state(self, action: str = "重新进入自动登录识别。"):
        self._touch_candidate = None
        self._login_retry_used = False
        if scene := getattr(self.executor, "scene", None):
            scene.set_logged_in(False)
            scene.record_home(None)
        self._state = "waiting"
        self._home_bright_since = None
        self._login_clicked_at = None
        self._login_retry_not_before = 0.0
        self._last_confirm_click_at = 0.0
        self._last_download_click_at = 0.0
        self._esc_home_attempts = 0
        self._last_esc_home_at = 0.0
        self._esc_home_wait_since = None
        self._esc_hold_until = 0.0
        self._esc_home_user_notified_at = 0.0
        self._news_page_back_attempts = 0
        self._news_page_back_exhausted = False
        self._session_window = None
        self._reset_home_session_state()
        self._window_unstable_since = None
        self._window_unstable_warned = False
        self._news_page_loop_detected = False
        self._news_page_back_history = []
        self._set_stage("等待登录页")
        self._set_action(action)

    def _set_stage(self, stage: str) -> None:
        self.info_set("阶段", stage)
        self.info_set("内部状态", self._state)

    def _set_action(self, action: str) -> None:
        self.info_set("最后动作", action)

    def _ocr_match_region_text(self, frame, result: MatchResult, name: str) -> str:
        x, y = result.position
        width, height = result.size
        if width <= 0 or height <= 0:
            return ""

        frame_height, frame_width = frame.shape[:2]
        left = max(0, x)
        top = max(0, y)
        right = min(frame_width, x + width)
        bottom = min(frame_height, y + height)
        if right <= left or bottom <= top:
            return ""

        crop = frame[top:bottom, left:right]
        try:
            boxes = self.ocr(
                frame=crop,
                threshold=float(self.config.get("BrownDustX OCR 阈值", 0.2)),
                target_height=720,
                log=False,
                name=name,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set(f"{name} 错误", str(exc))
            return ""

        return " ".join(box.name for box in boxes if getattr(box, "name", ""))

    _normalize_ocr_text = staticmethod(normalize_ocr_text)


BROWNDUSTX_TEMPLATE = TemplateSpec(
    name="browndustx",
    file_name="browndustx.png",
    threshold_key="BrownDustX 阈值",
    default_threshold=0.82,
    candidate_threshold=0.0,
)

CONFIRM_TEMPLATE = TemplateSpec(
    name="browndustx_confirm",
    file_name="browndustx-confirm.png",
    threshold_key="BrownDustX Confirm 阈值",
    default_threshold=0.82,
)

TOUCH_TO_START_TEMPLATE = TemplateSpec(
    name="touch_to_start",
    file_name="touch-to-start.png",
    threshold_key="TOUCH TO START 阈值",
    default_threshold=0.78,
)

LOADING_TEMPLATE = TemplateSpec(
    name="ui_loading_black",
    file_name="image/UI_loading_black.png",
    threshold_key="加载页面阈值",
    default_threshold=0.72,
)
