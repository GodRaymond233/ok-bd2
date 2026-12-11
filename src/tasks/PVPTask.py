import re
import unicodedata
from datetime import datetime
from pathlib import Path
from threading import RLock
from time import monotonic, time

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.icons import TaskIcon as FluentIcon
from src.interaction.BD2Interaction import (
    MAX_UNSENT_RETRIES,
    InputTargetChanged,
    UnsentInputRetry,
)
from src.tasks import run_history
from src.tasks.BaseBD2Task import (
    FIEND_HUNT_REWARD_TITLE,
    GOLDEN_ARENA_REWARD_TITLE,
    RANK_OVERLAY_TITLES,
    RECENT_CARTRIDGE_SPECIAL_PAGE_MAX_ACTIONS,
    BaseBD2Task,
)
from src.tasks.challenge_page import (
    CHALLENGE_CLICK_ATTEMPTS,
    CHALLENGE_CLICK_RETRY_SECONDS,
    CHALLENGE_TITLE,
    challenge_row,
    open_challenge_row,
    read_screen,
    return_from_challenge,
)
from src.tasks.map_trade.models import MatchResult, TemplateSpec
from src.tasks.pvp_background import (
    BACKGROUND_INDICATOR_FALLBACK_POINT,
    BACKGROUND_INDICATOR_ROI,
    BACKGROUND_STAGE,
    BackgroundIndicator,
    background_progress,
    can_claim_background,
    format_background_progress,
    is_mirror_wars_repeat_result,
    parse_background_indicator,
    recent_cartridge_state,
    stop_auto_battle_cancel_point,
)
from src.tasks.pvp_battle_menu import BACKGROUND, FREE, START_BUTTON, BattleMenu, is_pvp_formation
from src.tasks.run_history import BEIJING_TZ, pvp_settlement_end_ts
from src.ui.text import tr
from src.utils import task_vision
from src.utils.calibration import FHD_1080, HD_720, QHD_1440
from src.utils.cartridge_quick_switch import (
    BATTLE_GAMEPLAY_CATEGORY_LABEL,
    GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO,
    LIFE_GAMEPLAY_CATEGORY_LABEL,
    QUICK_SWITCH_SEARCH_REGIONS,
    read_layout,
)
from src.utils.home_confirmation import (
    HOME_DIMMED_P95_THRESHOLD_DEFAULT,
    HOME_GACHA_OCR_REFERENCE_ROI,
    home_popup_kind,
    home_popup_target,
)
from src.utils.image_utils import (
    reference_roi_frame,
    stabilize_template_match,
)
from src.utils.ocr_utils import normalize_ocr_text

REFERENCE_WIDTH = FHD_1080.width
REFERENCE_HEIGHT = FHD_1080.height
HD720_REFERENCE_WIDTH = HD_720.width
HD720_REFERENCE_HEIGHT = HD_720.height
ENTRY_REFERENCE_WIDTH = QHD_1440.width
ENTRY_REFERENCE_HEIGHT = QHD_1440.height
# 参考系约定：*_SCREEN_* 常量与 *_CLICK_REFERENCE 由 _click_screen_reference /
# _screen_reference_* 按 2560×1440（QHD_1440）归一；带 OCR_REFERENCE_ROI 且经
# _mf_roi 消费的常量是 1280×720（HD_720）参考；其余 *_REFERENCE_* 为 1920×1080。
PVP_RESULT_SCREEN_ROI = (932, 368, 699, 704)  # 2560×1440 参考
PVP_RESULT_CLOSE_SCREEN_POINT = (1585, 410)  # 2560×1440 参考
PVP_FAILURE_LEAVE_REFERENCE_ROI = (696, 952, 535, 87)  # 1920×1080 参考
PVP_SUCCESS_LEAVE_REFERENCE_ROI = (1594, 987, 240, 66)  # 1920×1080 参考
# The PVP hub uses the same top-right sandbox home entry as the validated
# chapter-sandbox calibration.  The old (100, 54) point hovered the applied-
# effects status icon instead of leaving the hub.
PVP_BACK_HOME_REFERENCE_POINT = (1797, 63)  # 1920×1080 参考
PVP_HUB_NOTICE_SCREEN_ROI = (1381, 865, 62, 45)  # 2560×1440 参考
PVP_AUTO_BATTLE_SCREEN_ROI = (1470, 910, 170, 150)
# Reference ROI for the multiplier value in the main auto-battle popup. The value
# sits directly left of the settings gear (reference x ≈ 868 at 1280x720); the ROI
# must exclude the gear, otherwise the OCR det box merges it into the value and the
# anchored ^N$ match fails on artifacts such as "1倍a".
PVP_MULTIPLIER_OCR_REFERENCE_ROI = (800, 213, 65, 33)  # 1280×720 参考
PVP_AUTO_BATTLE_CLICK_REFERENCE = (2026, 1291)  # 2560×1440 参考
PVP_STAGE_CLICK_REFERENCE_OFFSET = (0, -75)  # 1920×1080 参考位移
PVP_BATTLE_START_SCREEN_ROI = (1185, 1040, 415, 85)
PVP_FREE_AP_BALANCE_SCREEN_ROI = (2040, 48, 380, 60)  # 2560×1440 参考
PVP_AUTO_BATTLE_CANCEL_SCREEN_ROI = (970, 1040, 203, 85)
PVP_FORMATION_LABEL_SCREEN_ROI = (190, 1245, 185, 84)
PVP_FORMATION_BATTLE_SCREEN_ROI = (2270, 1274, 150, 80)
PVP_MULTIPLIER_BUTTON_SCREEN_POINT = (1719, 465)  # 2560×1440 参考
PVP_MULTIPLIER_40_OPTION_SCREEN_POINT = (1584, 715)  # 2560×1440 参考
PVP_MULTIPLIER_1_OPTION_SCREEN_POINT = (980, 712)  # 2560×1440 参考
PVP_MULTIPLIER_PLUS_SCREEN_POINT = (1657, 850)  # 2560×1440 参考
PVP_MULTIPLIER_CONFIRM_SCREEN_POINT = (1383, 1007)  # 2560×1440 参考
PVP_AUTO_BATTLE_MENU_OCR_REFERENCE_ROI = (327, 165, 417, 156)  # 1280×720 参考
PVP_BATTLE_ONGOING_OCR_REFERENCE_ROI = (50, 576, 203, 69)  # 1280×720 参考
PVP_MULTIPLIER_SETTING_OCR_REFERENCE_ROI = (451, 101, 379, 184)  # 1280×720 参考
PVP_MULTIPLIER_SETTING_VALUE_OCR_REFERENCE_ROI = (596, 372, 105, 50)  # 1280×720 参考
PVP_RESULT_BASE_MINUTES = 20.0
PVP_RESULT_CLOSE_AFTER_SECONDS = 1.5
PVP_BATTLE_ONGOING_PATTERN = r"正在进行"
PVP_AP_SHORTAGE_PATTERN = r"不足"
PVP_SEASON_REWARD_AFTER_CLICK_SECONDS = 3.0
PVP_RANK_PAGE_AFTER_CLICK_SECONDS = 2.0
PVP_AUTO_BATTLE_MENU_VERIFY_SECONDS = 3.5
# BUG-20260906-01：网络波动会整枪吞掉点击，可验证的单发点击统一按该次数
# 做"点击→确认→失败重试"兜底，BUG-20260908-04 起舞台点击同样适用
# （使者不在台上时首击会被当作移动指令）；确认窗口见各调用点。
PVP_CLICK_VERIFY_ATTEMPTS = 3
QUICK_ROUTE = "快速切换卡带"
CHALLENGE_ROUTE = "挑战玩法直达"
BACKGROUND_PENDING_REASON = "此前的后台战斗仍待核验"
_BACKGROUND_LOCK = RLock()
_MISSING_HOME_FRAMES = 3
# A real promotion flow shows the confirm text while the page is still fading
# in. Waiting for a fresh frame avoids clicking a stale/transient OCR result.
PVP_RANK_CONFIRM_SETTLE_SECONDS = 1.5
PVP_HUB_SPECIAL_PAGE_GRACE_SECONDS = 2.0
HOME_GACHA_OCR_ROI = HOME_GACHA_OCR_REFERENCE_ROI
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "recognition-assets" / "template-assets"


def _background_day(record):
    """Only a real Beijing reset anchor can identify an earlier free allowance."""
    try:
        cycle = float(record["scope"])
    except (KeyError, TypeError, ValueError):
        return None
    today = run_history.day_start_ts()
    if 0 < cycle <= today and (today - cycle) % 86400 == 0:
        return cycle
    return None


class PVPTask(BaseBD2Task):
    waits_for_login = True
    status_keys = [
        "启用",
        "状态",
        "当前阶段",
        "目标倍率",
        "PVP 结算休战",
        "主页抽抽乐 OCR 尝试",
        "主页亮度p95",
        "主页抽抽乐 OCR",
        "快速切换按钮",
        "卡带选择页 OCR",
        "卡带选择页 OCR 命中",
        "战斗玩法游戏卡带 OCR",
        "战斗玩法类别高亮",
        "PVP 箱庭",
        "PVP 入场特殊页面模式",
        "PVP 入场特殊页面 OCR",
        "PVP 箱庭感叹号",
        "PVP 舞台",
        "PVP 自动战斗 OCR",
        "PVP 自动战斗点击",
        "PVP 免费AP",
        "PVP 后台进度",
        "PVP 后台战报",
        "PVP 倍率 OCR",
        "PVP 开始战斗 OCR",
        "PVP 战斗中 OCR",
        "PVP 结算 OCR",
        "PVP 结算命中",
        "PVP 离开 OCR",
        "PVP 离开点击",
        "PVP 升降级确认 OCR",
        "PVP 升降级确认",
        "PVP 升降级确认稳定",
        "PVP 返回主页",
        "PVP AP不足 OCR",
        "匹配错误",
        "Log",
        "Warning",
        "Error",
    ]

    status_key_labels = {
        "快速切换按钮": "快速切换按钮模板",
        "PVP 箱庭": "PVP 箱庭模板",
        "PVP 舞台": "PVP 舞台模板",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "镜中之战"
        self.description = "进行pvp自动战斗；北京时间周日23:00至周一08:00结算期间跳过。"
        self.icon = FluentIcon.GAME
        self.group_name = "日常/周常"
        self.group_icon = FluentIcon.CALENDAR
        # 随「每日结算」在日常页统一编排与配置，任务页隐藏独立入口但保留注册供批次与后台巡检调用。
        self.visible = False
        self._templates: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._missing_template_names: set[str] = set()
        self._match_error_names: set[str] = set()
        self._match_pause_until = 0.0
        self.default_config.update(
            {
                "启用": True,
                # 默认 1 倍并开启后台模式，兼顾日常并行与满场次；配置仍可覆盖（1～40）。
                "竞技场战斗倍数": 1,
                "PVP 后台模式": True,
                "后台 PVP 最长等待分钟": 30,
                "加载页面阈值": 0.72,
                "主页压暗阈值": HOME_DIMMED_P95_THRESHOLD_DEFAULT,
                "PVP OCR 阈值": 0.2,
                "主页确认等待秒数": 10.0,
                "快速卡带等待秒数": 10.0,
                "卡带选择页确认等待秒数": 10.0,
                "玩法类别高亮确认秒数": 3.0,
                "玩法类别高亮像素比例": GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO,
                "PVP 入场等待秒数": 30.0,
                "PVP 菜单等待秒数": 12.0,
                "PVP 战斗开始等待秒数": 30.0,
                "PVP 结算基准等待分钟": PVP_RESULT_BASE_MINUTES,
                "PVP 离开等待秒数": 20.0,
                "PVP 返回箱庭等待秒数": 10.0,
                "PVP 返回主页等待秒数": 20.0,
                "快速切换按钮阈值": 0.88,
                "PVP 箱庭阈值": 0.78,
                "PVP 箱庭感叹号阈值": 0.72,
                "PVP 舞台阈值": 0.72,
                "PVP 定位修正阈值": 0.76,
                "loading 出现等待秒数": 6.0,
                "loading 消失等待秒数": 35.0,
                "允许使用非免费鸡尾酒": False,
                "挑战玩法余量预检": True,
                "PVP 入口": CHALLENGE_ROUTE,
                "等待后台完成再结束": True,
            }
        )
        ordered_keys = ("启用", "竞技场战斗倍数", "PVP 后台模式", "后台 PVP 最长等待分钟")
        self.default_config = {
            **{key: self.default_config[key] for key in ordered_keys if key in self.default_config},
            **{
                key: value
                for key, value in self.default_config.items()
                if key not in ordered_keys
            },
        }
        self.config_type["竞技场战斗倍数"] = {"min": 1, "max": 40, "step": 1}
        self.config_type["PVP 后台模式"] = {"sub_configs": {True: ["后台 PVP 最长等待分钟"]}}
        self.config_type["PVP 入口"] = {
            "type": "drop_down", "options": [CHALLENGE_ROUTE, QUICK_ROUTE],
        }
        self.config_type["后台 PVP 最长等待分钟"] = {"min": 1, "max": 120, "step": 1}
        self.config_description.update(
            {
                "竞技场战斗倍数": (
                    "目标鸡尾酒消耗倍率，支持 1～40 的任意整数（含 2 倍）。"
                    "仅用免费鸡尾酒时，倍率最多取已确认的剩余瓶数。"
                    "开战提示 AP 不足时降到 1 倍重试。"
                ),
                "PVP OCR 阈值": "镜中之战流程 OCR 使用的最低可信度。",
                "PVP 入口": "默认从每日结算的挑战玩法直达，未确认入场时回退快速切换卡带。",
                "PVP 后台模式": "仅用免费鸡尾酒，开战回到主页后继续一键日常。",
                "后台 PVP 最长等待分钟": (
                    "普通日常先领当前奖励。启用自动关游戏或关机时，领奖前或收尾最多等待一次，"
                    "超时后若仍未核验战斗或补领失败，会保留游戏运行。单独运行及切换卡带也使用此上限。"
                ),
                "等待后台完成再结束": "单独运行时等待后台战斗结果。",
                "PVP 结算基准等待分钟": "1 倍自动战斗结算最长等待时间，实际等待为该值除以倍率。",
                "PVP 返回箱庭等待秒数": "离开结算后等待回到 PVP 箱庭的最长时间。",
                "PVP 返回主页等待秒数": "从 PVP 箱庭返回主页后的主页确认最长时间。",
                "主页压暗阈值": "主页左列灰度 p95 低于该值视为被公告压暗（0-255）。",
                "快速切换按钮阈值": "识别 QuickSwitchPlayIco.png 快速切换按钮的模板匹配阈值。",
                "卡带选择页确认等待秒数": (
                    "点击快速切换按钮后，等待 OCR 同时识别最近、剧情游戏卡和"
                    "战斗玩法游戏卡带的时限。"
                ),
                "玩法类别高亮像素比例": (
                    "战斗玩法游戏卡带标签确认为高亮状态所需的最低亮色像素占比。"
                ),
                "PVP 箱庭感叹号阈值": "进入 PVP 箱庭后识别 tanhaoGE.png 的模板匹配阈值。",
                "允许使用非免费鸡尾酒": (
                    "默认关闭：只使用免费鸡尾酒，免费模式无法开启时退出镜中之战，确认回主页后继续后续任务。"
                    "开启后允许消耗背包内的非免费鸡尾酒继续自动战斗（不再强制勾选"
                    "「仅用免费鸡尾酒」），请注意会消耗库存资源。"
                ),
            }
        )

    def run(self):
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "镜中之战已禁用。")
            self.log_info("镜中之战已禁用。")
            return True

        observed = self.poll_background_pvp(reconcile=True)
        record = run_history.read_stage(self, BACKGROUND_STAGE)
        today = run_history.day_start_ts()
        self.info_set("日常周期", today)
        if record.get("state") == "pending":
            cycle = _background_day(record)
            if (cycle != today or observed != "running"
                    or record["evidence"].get("phase") != "running"):
                if cycle is None or not self._should_wait_for_background():
                    self.info_set("PVP 跳过原因", BACKGROUND_PENDING_REASON)
                    self.info_set("状态", "此前的后台战斗仍待核验，今日暂不开战。")
                    return True
                self.info_set("日常周期", cycle)
            return self._finish_background_run()
        if observed == "running":
            self.info_set("状态", "游戏内已有后台战斗，本次不重复开战。")
            return True
        if observed == "pending":
            self.info_set("状态", "后台战报尚未核验，本次不重复开战。")
            return False
        if _background_day(record) == today and self.background_pvp_verified():
            self.info_set("状态", "今日后台镜中之战已完成。")
            return True
        if self._skip_weekly_settlement():
            return True

        target_multiplier = self._target_multiplier()
        self.info_set("状态", "镜中之战启动。")
        self.info_set("目标倍率", target_multiplier)
        self.log_info(f"镜中之战：目标倍率 {target_multiplier}。")

        self._direct_formation = False
        direct = self.config.get("PVP 入口", CHALLENGE_ROUTE) == CHALLENGE_ROUTE
        landing = None
        if direct or self.config.get("挑战玩法余量预检", True):
            row = open_challenge_row(self, "镜中之战")
            if row and row.balance == 0 and not self._allow_paid_cocktail():
                if not return_from_challenge(self):
                    return False
                self.info_set("PVP 鸡尾酒耗尽", True)
                self.info_set("PVP 跳过原因", "免费鲜血鸡尾酒已耗尽")
                self.info_set("状态", "挑战玩法确认免费鲜血鸡尾酒已耗尽，已跳过。")
                return True
            if direct and row:
                landing = self._enter_pvp_from_challenge()
                self._direct_formation = landing == "formation"
            if landing is None and not return_from_challenge(self):
                return False
            if direct and landing is None:
                self.log_info("镜中之战：挑战玩法直达未确认入场，回退快速切换卡带。")
        if landing == "hub":
            self._clear_pvp_hub_notice_if_present()
        if landing is None and not self._ensure_pvp_hub():
            if self._skip_weekly_settlement():
                return self._return_home_after_settlement()
            self.info_set("状态", "镜中之战失败：未能进入 PVP 箱庭。")
            return False

        start_state, current_multiplier = self._start_auto_battle(target_multiplier)
        if start_state == "ap_shortage" and current_multiplier != 1:
            self.log_info("镜中之战：当前倍率 AP 不足，降到 1 倍重试。")
            current_multiplier = 1
            self.info_set("目标倍率", current_multiplier)
            start_state, current_multiplier = self._start_auto_battle(current_multiplier)
        if start_state == "settlement":
            return self._return_home_after_settlement()
        if start_state == "background":
            return self._finish_background_run()
        if start_state == "free_ap_unavailable":
            # 免费鸡尾酒不可用时按「跳过」处理，避免整个一键日常在此中止。
            return True
        if start_state == "home_recovery_failed":
            self.info_set("状态", "镜中之战跳过失败：未能确认返回主页。")
            return False
        if start_state == "ap_depleted":
            outcome = self._skip_cocktail_battle("1 倍战斗所需的鲜血鸡尾酒不足", depleted=True)
            return outcome != "home_recovery_failed"
        if start_state == "ap_shortage":
            self.info_set("状态", "1 倍仍 AP 不足。")
            self.log_completion("镜中之战：1 倍 AP 仍不足，流程结束。")
            return True
        if start_state != "started":
            self.info_set("状态", "镜中之战失败：未能开始战斗。")
            return False

        if not self._wait_result_and_leave(current_multiplier):
            self.info_set("状态", "战斗结算或离开失败。")
            return False

        self.info_set("状态", "镜中之战完成并返回主页。")
        self.log_completion("镜中之战：自动战斗完成并返回主页。")
        return True

    def _skip_weekly_settlement(self) -> bool:
        end_at = pvp_settlement_end_ts()
        self.info_set("PVP 结算休战", end_at is not None)
        if end_at is None:
            return False
        opens_at = datetime.fromtimestamp(end_at, tz=BEIJING_TZ)
        message = (
            "镜中之战赛季结算，PVP未执行，本次跳过；"
            f"北京时间{opens_at:%Y-%m-%d %H:%M}开放后可重试。"
        )
        self.info_set("当前阶段", "赛季结算休战")
        self.info_set("状态", message)
        self.log_info(message)
        return True

    def _return_home_after_settlement(self) -> bool:
        if self.auto_return_main_home(notify_failure=False):
            return True
        # 恢复失败必须走失败记账，不能当作正常跳过。
        self.info_set("PVP 结算休战", False)
        self.info_set("状态", "镜中之战结算期间返回主页失败。")
        return False

    def _enter_pvp_from_challenge(self) -> str | None:
        for _ in range(CHALLENGE_CLICK_ATTEMPTS):
            def enter():
                view = read_screen(self, self.capture_frame())
                if not view.find(CHALLENGE_TITLE, (.07, .005, .26, .065))[1]:
                    return True
                row = challenge_row(view, "镜中之战")
                if not row or view.paid or (row.balance == 0 and not self._allow_paid_cocktail()):
                    return False
                return self.operate_click(
                    *row.go_point, after_sleep=CHALLENGE_CLICK_RETRY_SECONDS,
                    name="镜中之战 立刻前往",
                )

            if self.click_relocating_unsent(enter) is False:
                return None
            view = read_screen(self, self.capture_frame())
            if not view.find(CHALLENGE_TITLE, (.07, .005, .26, .065))[1]:
                return self._wait_direct_landing()
        return None

    def _wait_direct_landing(self) -> str | None:
        landing = "hub"

        def formation_ready(frame):
            nonlocal landing
            if frame is not None and is_pvp_formation(read_screen(self, frame)):
                landing = "formation"
                return True
            return False

        if self._wait_for_pvp_hub_clearing_overlays(
            float(self.config.get("PVP 入场等待秒数", 30)),
            phase="PVP 直达入场", diagnostic="pvp_direct_entry_failed",
            entry_ready=formation_ready,
        ):
            return landing
        return None

    def _exit_direct_scene(self, frame):
        view = read_screen(self, frame)
        if view.find(CHALLENGE_TITLE, (.07, .005, .26, .065))[1]:
            return self.operate_click(.09, .046, after_sleep=.6) is not False
        if is_pvp_formation(view):
            arrow = self._formation_return_arrow(frame)
            if arrow:
                self._click_frame_point(frame, arrow, after_sleep=.8)
                return True
        if self._passes(self._match(frame, PVP_MEDALS_TEMPLATE), PVP_MEDALS_TEMPLATE):
            return self._click_pvp_home(frame)
        return False

    def background_pvp_pending(self) -> bool:
        return run_history.read_stage(self, BACKGROUND_STAGE).get("state") == "pending"

    def background_pvp_verified(self) -> bool:
        record = run_history.read_stage(self, BACKGROUND_STAGE)
        return (record.get("state") == "done"
                and record["evidence"].get("phase") in ("done", "verified", "balance_verified"))

    def _save_background(self, record, phase, **evidence):
        with _BACKGROUND_LOCK:
            current = run_history.read_stage(self, BACKGROUND_STAGE)
            if current.get("state") != "pending" or current != record:
                return
            terminal = phase in ("done", "verified", "balance_verified", "not_started")
            state = "done" if terminal else "pending"
            run_history.save_stage(self, BACKGROUND_STAGE, state, scope=record["scope"],
                                   evidence={**record["evidence"], **evidence, "phase": phase})

    def note_background_result(self, count) -> None:
        record = run_history.read_stage(self, BACKGROUND_STAGE)
        if record.get("state") == "pending":
            matched = type(count) is int and count > 0 and count == record["evidence"].get("count")
            self._save_background(record, "verified" if matched else "partial", result_count=count)

    def _observe_background_balance(self, record):
        evidence = record["evidence"]
        before = evidence.get("balance")
        count, multiplier = evidence.get("count"), evidence.get("multiplier")
        if (evidence.get("phase") not in ("armed", "running")
                or not all(type(n) is int and n > 0 for n in (before, count, multiplier))
                or count * multiplier > before
                or _background_day(record) != run_history.day_start_ts()):
            return True
        row = open_challenge_row(self, "镜中之战")
        if not return_from_challenge(self):
            return False
        if (row and row.balance == before - count * multiplier
                and _background_day(record) == run_history.day_start_ts()):
            self._save_background(record, "balance_verified")
        return True

    def _reconcile_missing_background(self, record):
        # A reset replenishes free cocktails. Archive the old evidence without
        # claiming victory or using the new balance to verify yesterday's run.
        cycle = _background_day(record)
        if cycle is not None and cycle < run_history.day_start_ts():
            with _BACKGROUND_LOCK:
                run_history.default_store().retire_stages(
                    run_history.stage_owner(self), {BACKGROUND_STAGE: record},
                    "跨日后连续确认主页无后台战斗，保留旧战斗记录，重新核对今日免费额度",
                )
            self.log_info("后台镜中之战旧记录已归档，上一周期的结果未确认。")
            return "retired"
        if not self._observe_background_balance(record):
            return "unavailable"
        return "done" if self.background_pvp_verified() else "pending"

    def _read_background_indicator(self, frame):
        vision = self._quick_vision()
        try:
            boxes = vision.ocr_boxes(
                frame, "PVP 后台进度", relative_roi=BACKGROUND_INDICATOR_ROI,
                ocr_scale=2, raise_on_error=True,
            )
            text = " ".join(str(box.name) for box in boxes if getattr(box, "name", ""))
            indicator = parse_background_indicator(text)
            if indicator is None and self.background_pvp_pending():
                # A clipped badge or the recent cartridge can veto a missing-icon
                # observation. Neither authorizes a click or a completed battle.
                lower = vision.ocr_boxes(
                    frame, "主页后台战斗", relative_roi=(.70, .82, .99, .99),
                    ocr_scale=2, raise_on_error=True,
                )
                state = recent_cartridge_state(lower, frame.shape[1], frame.shape[0])
                if (state.bg_running or state.bg_completed
                        or re.search(r"自动|战斗|完成|结束|\d+\s*/\s*\d+|\d{4,}", text)):
                    return BackgroundIndicator("unclear", None, None, text), None
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.log_warning(f"PVP 后台进度无法核验：{exc}")
            return BackgroundIndicator("unclear", None, None, ""), None
        targets = [box for box in boxes if parse_background_indicator(str(box.name))]
        if len(targets) == 1:
            box = targets[0]
            h, w = frame.shape[:2]
            point = ((box.x + box.width / 2) / w, (box.y + box.height / 2) / h)
        else:
            point = BACKGROUND_INDICATOR_FALLBACK_POINT
        return indicator, point

    def _background_home(self, frame):
        self._check_home_center = True
        return self._read_home_confirmation_signals(frame, "PVP 后台巡检")[0]

    def poll_background_pvp(self, *, allow_claim=True, reconcile=False):
        """At explicit rechecks, recover home once and verify a missing icon on fresh frames."""
        state = self._poll_background_frame(allow_claim)
        if not reconcile or not allow_claim or not self.background_pvp_pending():
            return state
        if state == "unavailable":
            if not self.prepare_home("PVP 后台战报复查"):
                return state
            state = self._poll_background_frame(True)
        if state != "missing":
            return state
        record = run_history.read_stage(self, BACKGROUND_STAGE)
        if record.get("state") != "pending":
            return "done" if self.background_pvp_verified() else state
        for _ in range(_MISSING_HOME_FRAMES - 1):
            self.sleep(.4)
            state = self._poll_background_frame(True)
            if state != "missing":
                return state
        return self._reconcile_missing_background(record)

    def _poll_background_frame(self, allow_claim):
        frame = self.capture_frame()
        if frame is None or not self._background_home(frame):
            return "unavailable"
        indicator, _ = self._read_background_indicator(frame)
        if indicator is None:
            return "missing"
        if indicator.status == "unclear":
            return "pending"
        record = run_history.read_stage(self, BACKGROUND_STAGE)
        pending = record.get("state") == "pending"
        expected = record.get("evidence", {}).get("count")
        if pending and indicator.total not in (None, expected):
            self.info_set("PVP 后台进度", tr("进行中（次数未读清）"))
            return "running"
        self.info_set("PVP 后台进度", format_background_progress(indicator, expected))
        if indicator.status == "running":
            # Re-reading the same counter must not restart the estimate for this battle.
            evidence = record.get("evidence", {})
            if pending and evidence.get("phase") != "partial" and (
                evidence.get("phase") == "armed" or
                indicator.done is not None and evidence.get("done_count") != indicator.done
            ):
                self._save_background(record, "running", done_count=indicator.done,
                                      observed_total=indicator.total)
            return "running"
        if not allow_claim:
            return "pending"
        result = self._claim_background_result(record if pending else None)
        return "done" if result == "verified" else "pending"

    def _claim_background_result(self, record=None):
        """Open only a twice-confirmed completed icon; persist success after closing the report."""
        expected = record.get("evidence", {}).get("count") if record else None
        for _ in range(2):
            previous = None
            for look in range(2):
                if look:
                    self.sleep(.4)
                frame = self.capture_frame()
                if frame is None or not self._background_home(frame):
                    return "not_opened"
                indicator, point = self._read_background_indicator(frame)
                if not can_claim_background(indicator, expected):
                    return "not_opened"
                if previous and previous.total != indicator.total:
                    return "not_opened"
                previous = indicator
            sent = self.click_relocating_unsent(
                lambda: self._click_completed_background_icon(expected)
            )
            if sent is False:
                return "not_opened"
            deadline = monotonic() + 6.0
            while monotonic() < deadline:
                frame = self.capture_frame()
                boxes = self._quick_vision().ocr_boxes(frame, "PVP 后台战报", target_height=1080)
                text = normalize_ocr_text(" ".join(box.name for box in boxes))
                # A different background mode may rotate into the shared icon.
                h, w = frame.shape[:2]
                stop_state, cancel = stop_auto_battle_cancel_point(boxes, w, h)
                if stop_state != "absent":
                    if cancel and self._click_cancel_stop_dialog(cancel) is not False:
                        return "aborted_stop_dialog"
                    self.sleep(.5)
                    continue
                if home_popup_kind(text) == "反复战斗结果":
                    return self._close_background_report(record, frame, boxes, text)
                self.sleep(.5)
        return "not_opened"

    def _click_cancel_stop_dialog(self, initial_cancel):
        cancel = initial_cancel
        relocating = False

        def click_cancel():
            nonlocal cancel, relocating
            if relocating:
                fresh = self.capture_frame()
                if fresh is None:
                    return False
                fresh_boxes = self._quick_vision().ocr_boxes(
                    fresh, "PVP 后台战报", target_height=1080,
                )
                fh, fw = fresh.shape[:2]
                fresh_state, cancel = stop_auto_battle_cancel_point(fresh_boxes, fw, fh)
                if fresh_state == "absent":
                    return True
                if not cancel:
                    return False
            relocating = True
            return self.operate_click(
                *cancel, after_sleep=.5, name="取消停止后台战斗", require_fresh_target=True,
            )

        return self.click_relocating_unsent(click_cancel)

    def _click_completed_background_icon(self, expected_total=None):
        frame = self.capture_frame()
        if frame is None or not self._background_home(frame):
            return False
        indicator, point = self._read_background_indicator(frame)
        if not can_claim_background(indicator, expected_total):
            return False
        return self.operate_click(*point, after_sleep=.5, require_fresh_target=True,
                                  name="PVP 后台完成图标")

    def _close_background_report(self, record, frame, boxes, text):
        _, count, summary = home_popup_target("反复战斗结果", frame, boxes)
        mirror = is_mirror_wars_repeat_result(text)
        expected = record.get("evidence", {}).get("count") if record else None
        closed = False
        home_frames = 0
        clicks = 0
        input_retry = UnsentInputRetry()
        deadline = monotonic() + 8.0
        while monotonic() < deadline:
            if home_popup_kind(text) == "反复战斗结果":
                home_frames = 0
                point, _, _ = home_popup_target("反复战斗结果", frame, boxes)
                if point and clicks < 3:
                    try:
                        sent = input_retry.call(
                            self.operate_click,
                            *point,
                            after_sleep=.5,
                            require_fresh_target=True,
                            name="关闭后台战报",
                        )
                    except InputTargetChanged as error:
                        if not input_retry.allow(error):
                            raise
                        self.info_set(
                            "输入恢复",
                            f"原地重新识别（{input_retry.used}/{MAX_UNSENT_RETRIES}）",
                        )
                    else:
                        if sent is not False:
                            input_retry = UnsentInputRetry()
                            clicks += 1
            elif self._background_home(frame):
                home_frames += 1
                if home_frames >= 2:
                    closed = True
                    break
            else:
                home_frames = 0
            self.sleep(.4)
            frame = self.capture_frame()
            boxes = self._quick_vision().ocr_boxes(frame, "PVP 后台战报", target_height=1080)
            text = normalize_ocr_text(" ".join(box.name for box in boxes))
        if not closed:
            return "close_failed"
        self.info_set("PVP 后台战报", summary or "战报次数未读清")
        if not mirror:
            return "other_mode"
        if record:
            if type(count) is not int or count != expected:
                self._save_background(record, "partial", result_count=count, summary=summary)
                return "partial"
            self._save_background(record, "verified", result_count=count, summary=summary)
        return "verified"

    def _should_wait_for_background(self):
        return (not getattr(self, "_daily_batch_active", False)
                and self.config.get("等待后台完成再结束", True))

    def _finish_background_run(self):
        pending = self.background_pvp_pending()
        self.info_set("状态", "PVP 后台进行中" if pending else "后台战斗已完成")
        if not self._should_wait_for_background():
            return True
        return self.wait_background_pvp()

    def wait_background_pvp(self, max_wait=None, *, on_progress=None, adaptive=False) -> bool:
        """Wait for persisted work, including an interrupted start. max_wait is in seconds."""
        if not self.background_pvp_pending():
            return True
        if max_wait is None:
            max_wait = float(self.config.get("后台 PVP 最长等待分钟", 30)) * 60
        started = monotonic()
        deadline = started + max(0, max_wait)
        home_recovered = False
        missing_frames = 0
        while self.background_pvp_pending():
            state = self.poll_background_pvp()
            record = run_history.read_stage(self, BACKGROUND_STAGE)
            if record.get("state") != "pending":
                break
            progress = self.info.get("PVP 后台进度") if state == "running" else None
            if on_progress:
                elapsed = int(monotonic() - started)
                on_progress(tr("等待后台 PVP · {progress} · 已等 {elapsed}").format(
                    progress=progress or tr("待核验"),
                    elapsed=f"{elapsed // 60}:{elapsed % 60:02d}",
                ))
            missing_frames = missing_frames + 1 if state == "missing" else 0
            if missing_frames >= _MISSING_HOME_FRAMES:
                outcome = self._reconcile_missing_background(record)
                if outcome != "done":
                    message = ("上一周期的战斗记录已归档，结果未确认。" if outcome == "retired"
                               else "后台 PVP 图标消失且余额未吻合，可能已中断")
                    self.info_set("状态", message)
                    return False
            elif state == "running":
                self.info_set("状态", f"PVP 后台进行中 {self.info.get('PVP 后台进度', '')}")
            elif state == "unavailable" and not home_recovered and monotonic() < deadline:
                home_recovered = True
                if not self.prepare_home("PVP 后台等待"):
                    return False
            if not self.background_pvp_pending():
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                self.info_set("状态", "后台 PVP 未确认完成")
                return False
            interval = 10
            if adaptive and state == "running":
                observed, estimate = background_progress(record)
                if observed and estimate and estimate > 60 and progress == observed:
                    interval = 30
            self.sleep(min(interval, remaining))
        if not self.background_pvp_verified():
            self.info_set("状态", "后台 PVP 未确认完成")
            return False
        self.info_set("状态", "后台战斗已完成")
        return True

    def _ensure_pvp_hub(self) -> bool:
        self.info_set("当前阶段", "确认镜中之战")
        if self._wait_for_template(
            PVP_MEDALS_TEMPLATE,
            timeout=2.0,
            name="PVP 箱庭",
        ):
            self._clear_pvp_hub_notice_if_present()
            return True

        formation_arrow = self._formation_return_arrow(self.capture_frame())
        if formation_arrow is not None and not self._leave_unstarted_battle():
            return False
        return self._enter_pvp_from_home()

    def _enter_pvp_from_home(self) -> bool:
        self.info_set("当前阶段", "打开卡带快速切换")

        def click_quick_switch():
            # 前台丢失时代理会明确回「未发送」，此时重新截图定位再点一次是安全的。
            return self.click_relocating_unsent(
                lambda: self._click_template_until(
                    QUICK_PACK_TEMPLATE,
                    timeout=float(self.config.get("快速卡带等待秒数", 10.0)),
                    name="快速切换按钮",
                    after_sleep=0.0,
                    stabilize=True,
                )
            )

        if not self.open_cartridge_quick_switcher(
            ensure_home=self._wait_for_cartridge_home,
            click_quick_switch=click_quick_switch,
            confirm_quick_switch_page=self._wait_for_quick_switch_page,
        ):
            self.log_info("镜中之战：未能从主页打开卡带快速切换页面。")
            return False

        self.info_set("当前阶段", "选择战斗玩法游戏卡带")
        if not self._wait_for_battle_gameplay_category():
            self.log_info("镜中之战：点击后未确认战斗玩法游戏卡带类别高亮。")
            return False

        self.info_set("当前阶段", "选择 PVP 卡带1号位")
        before = None

        def record_panel(frame, layout):
            nonlocal before
            before = layout
            self._log_cart_panel("点击前", layout, self._match(frame, PVP_MEDALS_TEMPLATE).score)

        if not self.quick_switch_panel().fixed_slot(
            BATTLE_GAMEPLAY_CATEGORY_LABEL, 1, before_click=record_panel,
        ):
            return False

        if self._wait_for_pvp_hub_after_cart(
            timeout=float(self.config.get("PVP 入场等待秒数", 30.0)),
            initial_panel=before,
        ):
            self._clear_pvp_hub_notice_if_present()
            return True

        return False

    def _wait_for_battle_gameplay_category(self):
        timeout = float(self.config.get("玩法类别高亮确认秒数", 3.0))
        return self.quick_switch_panel().select(BATTLE_GAMEPLAY_CATEGORY_LABEL, timeout)

    def _wait_for_quick_switch_page(self):
        self.info_set("当前阶段", "确认卡带选择页")
        return bool(self.quick_switch_panel().wait_page(
            float(self.config.get("卡带选择页确认等待秒数", 10.0)),
        ))

    def _wait_for_cartridge_home(self, interval: float = 0.35) -> bool:
        self.info_set("当前阶段", "确认主页")
        return self.prepare_home("镜中之战入口", interval=interval, recover=False)

    def _wait_for_pvp_hub_after_cart(
        self,
        timeout: float,
        interval: float = 0.5,
        initial_panel=None,
    ) -> bool:
        return self._wait_for_pvp_hub_clearing_overlays(
            timeout, phase="PVP 入场", diagnostic="pvp_hub_entry_failed", interval=interval,
            from_cart=True, initial_panel=initial_panel,
        )

    def _log_cart_panel(self, phase, layout, score):
        slot = layout.row.slot(1) if layout else None
        self.info_set("PVP 快切复核", (
            f"{phase} 类别={layout.selected if layout else '-'} "
            f"置顶={layout.pinned_slots if layout else '-'} 1号位={slot} 奖牌={score:.3f}"
        ))

    def _wait_for_pvp_hub_clearing_overlays(
        self,
        timeout: float,
        *,
        phase: str,
        diagnostic: str,
        interval: float = 0.5,
        entry_ready=None,
        from_cart=False,
        initial_panel=None,
    ) -> bool:
        """Clear paired special-page controls before accepting a stable PVP hub."""
        end_at = monotonic() + max(0.0, timeout)
        presses: dict[str, int] = {}
        pressed_at: dict[str, float] = {}
        input_retry = UnsentInputRetry()
        candidate = None
        action_count = 0
        last_text = ""
        last_hub_score = -1.0
        hub_candidate_at: float | None = None
        same_panel_reads = 0
        panel_visible = False
        self.info_set(
            f"{phase}特殊页面模式",
            "赛季奖励、魔兽奖励及升降级",
        )

        while True:
            now = monotonic()
            if now > end_at:
                break
            frame = self.capture_frame()
            boxes = self._pvp_special_page_ocr_boxes(
                frame,
                name=f"{phase}特殊页面",
            )
            text, action_name, target_box = self._pvp_special_page_action(
                boxes,
                allow_season_reward=True,
            )
            last_text = text or last_text
            self.info_set(f"{phase}特殊页面 OCR", text or "-")
            has_rank_overlay = any(
                title in self._normalize_text(text) for title in RANK_OVERLAY_TITLES
            )
            if from_cart:
                layout = read_layout(frame, boxes)
                hints = sum(label in text for label in (
                    BATTLE_GAMEPLAY_CATEGORY_LABEL, LIFE_GAMEPLAY_CATEGORY_LABEL, "查看战场奖励",
                ))
                # 全图可能漏掉整排页签，放行背景奖牌或点击特殊页之前再查面板区域。
                ready_to_accept = (hub_candidate_at is not None
                                   and now - hub_candidate_at >= PVP_HUB_SPECIAL_PAGE_GRACE_SECONDS)
                ready_to_press = action_name is not None and action_name == candidate
                if layout is None and (hints or ready_to_accept or ready_to_press):
                    layout = self.quick_switch_panel().observe(
                        frame, BATTLE_GAMEPLAY_CATEGORY_LABEL,
                    )
                panel_visible = layout is not None or hints >= 2
                loading = self._passes(self._match(frame, LOADING_TEMPLATE), LOADING_TEMPLATE)
                if (not layout or not initial_panel or loading or has_rank_overlay or action_name
                        or layout.pinned_slots
                        or abs(layout.row.y - initial_panel.row.y) > .012
                        or not self.quick_switch_panel().confirms(
                            layout, BATTLE_GAMEPLAY_CATEGORY_LABEL,
                        )):
                    initial_panel = None
                else:
                    same_panel_reads += 1
                if panel_visible or loading:
                    candidate = hub_candidate_at = None
                    last_hub_score = self._match(frame, PVP_MEDALS_TEMPLATE).score
                    self._log_cart_panel(
                        "加载中" if loading else "面板仍在", layout, last_hub_score,
                    )
                    self.sleep(interval)
                    continue
                if monotonic() > end_at:
                    break
            if action_name or has_rank_overlay:
                hub_candidate_at = None
                stable_page = candidate == action_name and action_name is not None
                candidate = action_name
                if (
                    stable_page
                    and presses.get(action_name, 0) < 2
                    and now - pressed_at.get(action_name, float("-inf"))
                    >= PVP_RANK_PAGE_AFTER_CLICK_SECONDS
                    and target_box is not None
                    and action_count < RECENT_CARTRIDGE_SPECIAL_PAGE_MAX_ACTIONS * 2
                ):
                    point = self._ocr_box_center(target_box)
                    if point is not None:
                        frame_height, frame_width = frame.shape[:2]
                        self.info_set("当前阶段", f"处理 {phase}{action_name}")
                        after_sleep = (
                            PVP_SEASON_REWARD_AFTER_CLICK_SECONDS
                            if action_name in (
                                "赛季奖励", FIEND_HUNT_REWARD_TITLE, GOLDEN_ARENA_REWARD_TITLE,
                            )
                            else PVP_RANK_PAGE_AFTER_CLICK_SECONDS
                        )
                        try:
                            input_retry.call(
                                self.operate_click,
                                max(0.0, min(1.0, point[0] / max(1, frame_width))),
                                max(0.0, min(1.0, point[1] / max(1, frame_height))),
                                after_sleep=after_sleep,
                                require_fresh_target=True,
                            )
                        except InputTargetChanged as error:
                            if not input_retry.allow(error):
                                raise
                            candidate = None
                            self.sleep(interval)
                            continue
                        input_retry = UnsentInputRetry()
                        presses[action_name] = presses.get(action_name, 0) + 1
                        pressed_at[action_name] = now
                        action_count += 1
                        if not from_cart:
                            end_at = max(end_at, monotonic() + max(0.0, timeout))
                        candidate = None
                        continue
                # The hub artwork can remain visible behind these overlays. Never
                # accept its template from a frame that contains a special page.
                self.sleep(interval)
                continue

            candidate = None
            if entry_ready is not None and entry_ready(frame):
                return True
            self.info_set("当前阶段", "确认 PVP 箱庭")
            hub = self._match(frame, PVP_MEDALS_TEMPLATE)
            last_hub_score = hub.score
            self.info_set("PVP 箱庭", f"{hub.score:.3f}")
            if self._passes(hub, PVP_MEDALS_TEMPLATE):
                if hub_candidate_at is None:
                    hub_candidate_at = now
                stable_seconds = now - hub_candidate_at
                self.info_set(
                    "当前阶段",
                    (
                        "确认 PVP 箱庭并观察特殊页面 "
                        f"{stable_seconds:.1f}/{PVP_HUB_SPECIAL_PAGE_GRACE_SECONDS:.1f}秒"
                    ),
                )
                if stable_seconds >= PVP_HUB_SPECIAL_PAGE_GRACE_SECONDS:
                    return True
            else:
                hub_candidate_at = None

            self.sleep(interval)

        self.info_set(f"{phase}特殊页面 OCR", last_text or "-")
        self.info_set("PVP 箱庭", f"{last_hub_score:.3f}")
        if panel_visible:
            # 面板上的黄色三角无法证明当前卡带身份，不能据此重选或返回。
            self.log_info(
                f"镜中之战：快切面板未收起，初始布局连续 {same_panel_reads} 帧。"
                "无法确认当前卡带，已停止，请收起面板后重试。"
            )
        self.log_info(
            f"镜中之战：{phase}未确认 PVP 箱庭，"
            f"hub={last_hub_score:.3f}, special_page_ocr={last_text or '-'}, "
            f"presses={presses}。"
        )
        self._save_flow_diagnostic(diagnostic)
        return False

    def _clear_pvp_hub_notice_if_present(self) -> None:
        frame = self.capture_frame()
        result = self._match(frame, PVP_HUB_NOTICE_TEMPLATE)
        self.info_set("PVP 箱庭感叹号", f"{result.score:.3f}")
        if not self._passes(result, PVP_HUB_NOTICE_TEMPLATE):
            return

        self.sleep(1.0)
        self._click_screen_reference(
            *self._screen_reference_roi_center(PVP_HUB_NOTICE_SCREEN_ROI),
            after_sleep=5.0,
        )

    def _click_pvp_stage_once(self, timeout: float) -> bool:
        return self._click_template_until(
            PVP_STAGE_TEMPLATE,
            timeout=timeout,
            name="PVP 舞台",
            target_reference_offset=PVP_STAGE_CLICK_REFERENCE_OFFSET,
            after_sleep=3.0,
        )

    def _start_auto_battle(self, multiplier: int) -> tuple[str, int]:
        if self._skip_weekly_settlement():
            return "settlement", multiplier
        if getattr(self, "_direct_formation", False):
            return self._submit_auto_battle(multiplier)
        self.info_set("当前阶段", "寻找 PVP 舞台")
        if not self._click_pvp_stage_once(12.0):
            self._recover_stage_position()
            if not self._click_pvp_stage_once(8.0):
                # BUG-20260908-04：舞台纹理小条失配时无图可查，落帧留存用户
                # 箱庭实景以定位根因（对照 pvp_hub_entry_failed 等埋点）。
                self._save_flow_diagnostic("pvp_stage_not_found")
                self.log_info("镜中之战：未找到 PVP 舞台物件。")
                return "failed", multiplier

        self.info_set("当前阶段", "打开自动战斗")
        menu_timeout = float(self.config.get("PVP 菜单等待秒数", 12.0))
        found_auto = False
        text = ""
        for attempt in range(1, PVP_CLICK_VERIFY_ATTEMPTS + 1):
            found_auto, text = self._wait_for_ocr_patterns(
                [r"自动战斗", r"自动"],
                timeout=menu_timeout,
                name="PVP 自动战斗",
                roi=PVP_AUTO_BATTLE_SCREEN_ROI,
            )
            self.info_set("PVP 自动战斗 OCR", text or "-")
            if found_auto:
                break
            if attempt >= PVP_CLICK_VERIFY_ATTEMPTS:
                break
            # BUG-20260908-04：箱庭是可行走场景，使者不在台上时点台会被当作
            # 移动指令（RPT-20260908-183941 实证：模板与落点全对、台上无人、
            # 菜单不出）。等使者走位/游开后补击，模板再丢时仍走定位修正兜底。
            self.log_info(
                f"镜中之战：第{attempt}/{PVP_CLICK_VERIFY_ATTEMPTS}次点击舞台"
                "后未确认自动战斗菜单，重试。"
            )
            if not self._click_pvp_stage_once(8.0):
                self._recover_stage_position()
                if not self._click_pvp_stage_once(8.0):
                    self._save_flow_diagnostic("pvp_stage_not_found")
                    self.log_info("镜中之战：重试点击时未找到 PVP 舞台物件。")
                    return "failed", multiplier
        if not found_auto:
            self.log_info("镜中之战：多次点击舞台后自动战斗菜单仍未出现。")
            self._save_flow_diagnostic("pvp_auto_battle_failed")
            return "failed", multiplier

        return self._submit_auto_battle(multiplier)

    def _open_battle_menu(self):
        menu_roi = self._mf_roi(*PVP_AUTO_BATTLE_MENU_OCR_REFERENCE_ROI)
        # 2026-09 客户端改版把按钮热区收到图标/背板上（RPT-20260905-201103），
        # OCR 标签中心点击不再打开弹窗；先点校准图标位，未验证到弹窗再兜底
        # 标签中心。BUG-20260906-01：网络波动会整枪吞掉点击，两级各一枪仍
        # 可能全被吞，按 PVP_CLICK_VERIFY_ATTEMPTS 轮流用两种落点重试。
        auto_battle_clicks = (
            (
                "图标校准点",
                lambda: self._click_screen_reference(
                    *PVP_AUTO_BATTLE_CLICK_REFERENCE,
                    after_sleep=1.0,
                ),
            ),
            (
                "OCR标签中心",
                lambda: self._click_ocr_pattern_center(
                    [r"自动战斗", r"自动"],
                    name="PVP 自动战斗",
                    roi=PVP_AUTO_BATTLE_SCREEN_ROI,
                    after_sleep=1.0,
                ),
            ),
        )
        found_menu = False
        menu_text = ""
        for attempt in range(1, PVP_CLICK_VERIFY_ATTEMPTS + 1):
            click_label, click = auto_battle_clicks[
                (attempt - 1) % len(auto_battle_clicks)
            ]
            clicked = click()
            self.info_set(
                "PVP 自动战斗点击",
                (
                    f"第{attempt}次{click_label}"
                    if clicked
                    else f"第{attempt}次{click_label}（不可用）"
                ),
            )
            found_menu, menu_text = self._wait_for_ocr_patterns(
                [r"鲜血鸡尾酒"],
                timeout=PVP_AUTO_BATTLE_MENU_VERIFY_SECONDS,
                name="PVP 自动战斗菜单",
                roi=menu_roi,
            )
            if found_menu:
                break
            if attempt < PVP_CLICK_VERIFY_ATTEMPTS:
                self.log_info(
                    f"镜中之战：第{attempt}/{PVP_CLICK_VERIFY_ATTEMPTS}次点击"
                    "自动战斗后未确认菜单，重试。"
                )
        self.info_set("PVP 自动战斗 OCR", menu_text or "-")
        if not found_menu:
            self.log_info("镜中之战：多次点击后自动战斗菜单仍未出现。")
            self._save_flow_diagnostic("pvp_auto_battle_failed")
        return found_menu

    def _submit_auto_battle(self, multiplier):
        if not self._open_battle_menu():
            return "failed", multiplier
        background = bool(self.config.get("PVP 后台模式"))
        free_only = not self._allow_paid_cocktail()
        balance = self._confirm_free_ap_balance() if free_only else None
        if free_only and not balance:
            reason = "免费鲜血鸡尾酒已耗尽" if balance == 0 else "免费鲜血鸡尾酒余额未确认"
            return self._skip_cocktail_battle(reason, depleted=balance == 0), multiplier
        if balance is not None:
            multiplier = min(balance, multiplier)
            self.info_set("目标倍率", multiplier)

        for attempt in range(2):
            if not self._ensure_menu_switch(BACKGROUND, background):
                return self._skip_cocktail_battle("后台模式开关未确认"), multiplier
            if not self._ensure_menu_switch(FREE, free_only):
                return self._skip_cocktail_battle("免费鸡尾酒开关未确认"), multiplier
            if not self._ensure_multiplier(multiplier):
                return "failed", multiplier
            if not self._select_max_battle_count():
                return self._skip_cocktail_battle("最大战斗次数按钮未确认"), multiplier
            if self._skip_weekly_settlement():
                return "settlement", multiplier
            menu = self._read_battle_menu()
            point, count = menu.start_point(multiplier), menu.count
            if (not point or not count or not menu.controls_match(free_only, background)
                    or (free_only and (menu.free_balance() != balance
                                       or count * multiplier > balance))):
                reason = "开战前的开关、次数、倍率或余额未确认"
                return self._skip_cocktail_battle(reason), multiplier

            self.info_set("当前阶段", "点击战斗开始")
            if background:
                with _BACKGROUND_LOCK:
                    if self.background_pvp_pending():
                        return "failed", multiplier
                    cycle = run_history.day_start_ts()
                    self.info_set("日常周期", cycle)
                    run_history.save_stage(self, BACKGROUND_STAGE, "pending",
                                           scope=str(cycle),
                                           evidence={"phase": "armed", "count": count,
                                                     "multiplier": multiplier, "balance": balance,
                                                     "started": time()})
                    record = run_history.read_stage(self, BACKGROUND_STAGE)
            try:
                sent = self.operate_click(*point, after_sleep=.8, require_fresh_target=True)
            except InputTargetChanged as error:
                if not error.input_not_dispatched:
                    raise
                if background:
                    self._save_background(record, "not_started")
                if not attempt and (not free_only or self._confirm_free_ap_balance() == balance):
                    self.info_set("输入恢复", "开战点击未发送，重新核对设置")
                    continue
                return self._skip_cocktail_battle("开战点击未发送"), multiplier
            if sent is False:
                if background:
                    self._save_background(record, "not_started")
                return "failed", multiplier
            if background:
                if not self.prepare_home("PVP 后台开战", recover=False, timeout=15):
                    return "failed", multiplier
                self._save_background(record, "running")
                return "background", multiplier

            state = self._wait_battle_start_or_ap_shortage(multiplier)
            if state not in ("popup_stuck", "formation"):
                return state, multiplier
            break
        self._save_flow_diagnostic("pvp_battle_start_uncertain")
        return "failed", multiplier

    def _confirm_free_ap_balance(self) -> int | None:
        roi = self._screen_reference_roi_to_reference_roi(PVP_FREE_AP_BALANCE_SCREEN_ROI)
        previous = None
        for attempt in range(3):
            frame = self.capture_frame()
            boxes = self._bd2_ocr_boxes(frame, name="PVP 免费鸡尾酒余额", roi=roi)
            values = []
            for box in boxes:
                text = normalize_ocr_text(unicodedata.normalize("NFKC", str(box.name)))
                for match in re.finditer(r"(?<![\d/])(\d{1,2})/40(?!\d)", text):
                    value = int(match[1])
                    # A numeral at the crop edge can be the suffix of a clipped balance.
                    clipped = match.start() == 0 and box.x < max(2, 0.5 * box.height)
                    values.append(value if value <= 40 and not clipped else None)
            balance = values[0] if len(values) == 1 else None
            if balance is not None and balance == previous:
                return balance
            previous = balance
            if attempt < 2:
                self.sleep(.35)
        return None

    def _wait_battle_start_or_ap_shortage(self, multiplier: int) -> str:
        timeout = float(self.config.get("PVP 战斗开始等待秒数", 30.0))
        started = monotonic()
        deadline = started + max(0.0, timeout)
        previous, since = None, started
        frame = None
        while monotonic() <= deadline:
            frame = self.capture_frame()
            if frame is not None:
                battle_text = self._ocr_text(
                    frame,
                    name="PVP 战斗中",
                    roi=self._mf_roi(*PVP_BATTLE_ONGOING_OCR_REFERENCE_ROI),
                )
                if self._matches_any(battle_text, [PVP_BATTLE_ONGOING_PATTERN]):
                    self.info_set("PVP 战斗中 OCR", battle_text)
                    return "started"

                ap_text = self._ocr_text(frame, name="PVP AP不足")
                if self._matches_any(ap_text, [PVP_BATTLE_ONGOING_PATTERN]):
                    return "started"
                if self._matches_any(ap_text, [PVP_AP_SHORTAGE_PATTERN]):
                    self.info_set("PVP AP不足 OCR", ap_text)
                    if multiplier > 1:
                        return "ap_shortage"
                    return "ap_depleted"

                result_hits = self._ocr_pattern_match_count(
                    ap_text, self._pvp_result_patterns(),
                )
                if result_hits >= 4:
                    return "started"
                now = monotonic()
                state = None
                if now - started >= 3 and not self._allow_paid_cocktail():
                    menu = self._ocr_text(
                        frame, name="PVP 开战菜单复核",
                        roi=self._mf_roi(*PVP_AUTO_BATTLE_MENU_OCR_REFERENCE_ROI),
                    )
                    if "鲜血鸡尾酒" in normalize_ocr_text(menu):
                        button = self._ocr_text(
                            frame, name="PVP 开战按钮复核",
                            roi=self._screen_reference_roi_to_reference_roi(PVP_BATTLE_START_SCREEN_ROI),
                        )
                        if re.fullmatch(START_BUTTON, normalize_ocr_text(button)):
                            state = "popup_stuck"
                    elif "自动战斗" in ap_text and self._formation_return_arrow(frame) is not None:
                        state = "formation"
                if state != previous:
                    previous, since = state, now
                elif state and now - since >= 1:
                    return state
            else:
                previous = None

            self.sleep(0.5)

        if frame is not None:
            result = self._ocr_text(
                frame, name="PVP 快速结算确认",
                roi=self._screen_reference_roi_to_reference_roi(PVP_RESULT_SCREEN_ROI),
            )
            if self._ocr_pattern_match_count(result, self._pvp_result_patterns()) >= 4:
                return "started"
        self.log_warning("镜中之战：开始后未确认战斗或结算，停止等待。")
        self._save_flow_diagnostic("pvp_battle_start_unconfirmed")
        return "failed"

    def _allow_paid_cocktail(self) -> bool:
        return bool(self.config.get("允许使用非免费鸡尾酒") and not self.config.get("PVP 后台模式"))

    def _skip_cocktail_battle(self, reason: str, *, depleted: bool = False) -> str:
        """Cancel the automatic battle menu and confirm home before recording a skip."""
        self.info_set("当前阶段", "跳过并尝试返回主页")
        self.log_info(f"镜中之战：{reason}，跳过本次自动战斗。")
        self._auto_return_home_cooldown_until = 0.0
        unsent = UnsentInputRetry()
        for attempt in range(3):
            try:
                recovered = unsent.call(self._leave_unstarted_battle)
                break
            except (TaskDisabledException, FinishedException):
                raise
            except InputTargetChanged as exc:
                if attempt < 2 and unsent.allow(exc):
                    self.info_set("输入恢复", "镜中之战：离场点击未发送，重新识别")
                    continue
                self.log_warning(f"镜中之战：返回主页异常：{exc}")
            except Exception as exc:
                self.log_warning(f"镜中之战：返回主页异常：{exc}")
            recovered = False
            break
        if not recovered:
            self.info_set("状态", f"{reason}，且未能确认返回主页。")
            self._save_flow_diagnostic("pvp_skip_return_home_failed")
            return "home_recovery_failed"
        self.info_set("状态", f"{reason}，已跳过。")
        self.info_set("PVP 跳过原因", reason)
        self.info_set("PVP 鸡尾酒耗尽", depleted)
        return "free_ap_unavailable"

    def _leave_unstarted_battle(self) -> bool:
        menu_roi = self._mf_roi(*PVP_AUTO_BATTLE_MENU_OCR_REFERENCE_ROI)
        cancel_roi = self._screen_reference_roi_to_reference_roi(PVP_AUTO_BATTLE_CANCEL_SCREEN_ROI)
        frame = self.capture_frame()
        for _ in range(2):
            menu = self._ocr_text(frame, name="PVP 退出自动战斗菜单", roi=menu_roi)
            menu = normalize_ocr_text(menu)
            if "自动战斗" not in menu or "鲜血鸡尾酒" not in menu:
                break
            if not self._click_ocr_pattern_center(
                [r"^取消$"], "PVP 取消自动战斗", cancel_roi, after_sleep=.8, frame=frame,
            ):
                self.sleep(.4)
            frame = self.capture_frame()

        clicked_arrow = False
        for _ in range(2):
            # The formation controls can be visible through the dimmed popup.
            menu = self._ocr_text(frame, name="PVP 自动战斗菜单复核", roi=menu_roi)
            if "鲜血鸡尾酒" in normalize_ocr_text(menu):
                break
            point = self._formation_return_arrow(frame)
            if point is None:
                break
            self._click_frame_point(frame, point, after_sleep=1.0)
            clicked_arrow = True
            frame = self.capture_frame()
            if self._frame_confirms_home(frame, "镜中之战结算"):
                return True
            if self._passes(self._match(frame, PVP_MEDALS_TEMPLATE), PVP_MEDALS_TEMPLATE):
                break
        if clicked_arrow and self._return_home_from_pvp_hub():
            return True
        return self.recover_daily_home()

    def _formation_return_arrow(self, frame) -> tuple[int, int] | None:
        arrow = self._match(frame, PVP_FORMATION_BACK_TEMPLATE)
        if not self._passes(arrow, PVP_FORMATION_BACK_TEMPLATE):
            return None
        battle_roi = self._screen_reference_roi_to_reference_roi(PVP_FORMATION_BATTLE_SCREEN_ROI)
        battle = self._ocr_text(frame, name="PVP 战斗入口", roi=battle_roi)
        battle_visible = self._matches_any(battle, [r"battle"])
        formation_roi = self._screen_reference_roi_to_reference_roi(PVP_FORMATION_LABEL_SCREEN_ROI)
        formation = self._ocr_text(frame, name="PVP 阵形设置", roi=formation_roi)
        formation_visible = "形设置" in normalize_ocr_text(formation)
        if battle_visible and formation_visible:
            return arrow.center
        if battle_visible or formation_visible:
            auto = self._ocr_text(frame, name="PVP 布阵页自动战斗", roi=PVP_AUTO_BATTLE_SCREEN_ROI)
            if "自动战斗" in normalize_ocr_text(auto):
                return arrow.center
        return None

    def _read_battle_menu(self):
        frame = self.capture_frame()
        boxes = self.ocr(frame=frame, threshold=.2, target_height=1080,
                         log=False, name="PVP 自动战斗设置")
        return BattleMenu(frame, boxes)

    def _click_menu_switch(self, label, enabled, initial_control):
        control = initial_control
        relocating = False

        def click_switch():
            nonlocal control, relocating
            if relocating:
                fresh = self._read_battle_menu()
                control = fresh.background() if label == BACKGROUND else fresh.switch(label)
                if control and control[0] == enabled:
                    return "matched"
                if not (control and control[1]):
                    return False
            relocating = True
            return self.operate_click(*control[1], after_sleep=.8, require_fresh_target=True)

        return self.click_relocating_unsent(click_switch)

    def _ensure_menu_switch(self, label, enabled):
        for attempt in range(PVP_CLICK_VERIFY_ATTEMPTS + 1):
            menu = self._read_battle_menu()
            control = menu.background() if label == BACKGROUND else menu.switch(label)
            if control and control[0] == enabled:
                return True
            if attempt == PVP_CLICK_VERIFY_ATTEMPTS:
                break
            if control and control[1]:
                if self._click_menu_switch(label, enabled, control) == "matched":
                    return True
            else:
                self.sleep(.4)
        return False
    def _ensure_multiplier(self, multiplier: int) -> bool:
        self.info_set("当前阶段", "确认战斗倍率")
        if self._multiplier_matches(multiplier):
            return True

        if not self._open_multiplier_setting():
            return False
        if not self._select_setting_multiplier(multiplier):
            return False

        return self._confirm_setting_multiplier(multiplier)

    def _open_multiplier_setting(self) -> bool:
        # BUG-20260906-01：倍率按钮点击被网络吞掉时设置弹窗不会出现，重试点击。
        for attempt in range(1, PVP_CLICK_VERIFY_ATTEMPTS + 1):
            self._click_screen_reference(
                *PVP_MULTIPLIER_BUTTON_SCREEN_POINT,
                after_sleep=0.8,
            )
            found, _text = self._wait_for_ocr_patterns(
                [r"设置.*鲜血鸡尾酒.*消耗量|鲜血鸡尾酒.*消耗量"],
                timeout=8.0,
                name="PVP 倍率设置",
                roi=self._mf_roi(*PVP_MULTIPLIER_SETTING_OCR_REFERENCE_ROI),
            )
            if found:
                return True
            self.log_info(
                f"镜中之战：第{attempt}/{PVP_CLICK_VERIFY_ATTEMPTS}次点击倍率"
                "按钮后未打开设置弹窗"
                + ("，重试。" if attempt < PVP_CLICK_VERIFY_ATTEMPTS else "。")
            )
        self.log_info("镜中之战：未能打开倍率设置。")
        return False

    def _select_setting_multiplier(self, multiplier: int) -> bool:
        # MIN/MAX 可重复点击；加号按计划单向步进，避免误读导致来回调节。
        option_point = (
            PVP_MULTIPLIER_40_OPTION_SCREEN_POINT
            if multiplier == 40
            else PVP_MULTIPLIER_1_OPTION_SCREEN_POINT
        )
        option_value = 40 if multiplier == 40 else 1
        for attempt in range(1, PVP_CLICK_VERIFY_ATTEMPTS + 1):
            self._click_screen_reference(*option_point, after_sleep=0.5)
            if self._setting_multiplier_matches(option_value):
                break
            self.log_info(
                f"镜中之战：倍率选项第{attempt}/{PVP_CLICK_VERIFY_ATTEMPTS}"
                f"次点击后设置值未回读到 {option_value}"
                + ("，重试。" if attempt < PVP_CLICK_VERIFY_ATTEMPTS else "。")
            )
        else:
            self.log_info("镜中之战：设置值暂未读到，调节后再确认主弹窗倍率。")

        for _ in range(multiplier - option_value):
            self._click_screen_reference(
                *PVP_MULTIPLIER_PLUS_SCREEN_POINT,
                after_sleep=0.4,
            )

        for _ in range(PVP_CLICK_VERIFY_ATTEMPTS):
            if self._setting_multiplier_matches(multiplier):
                return True
            current = self._setting_multiplier_value()
            if current is None or not option_value <= current < multiplier:
                break
            for _ in range(multiplier - current):
                self._click_screen_reference(
                    *PVP_MULTIPLIER_PLUS_SCREEN_POINT,
                    after_sleep=0.4,
                )

        # 设置框读空或读数矛盾时不继续调整，确认后仍须主弹窗回读通过。
        self.info_set("PVP 倍率 OCR", "待主弹窗确认")
        return True

    def _setting_multiplier_value(self) -> int | None:
        found, text = self._wait_for_ocr_patterns(
            [r"^(?:[1-9]|[1-3][0-9]|40)$"],
            timeout=0.8,
            name="PVP 倍率设置值",
            roi=self._mf_roi(*PVP_MULTIPLIER_SETTING_VALUE_OCR_REFERENCE_ROI),
            normalize_multiplier=True,
        )
        return int(text) if found else None

    def _confirm_setting_multiplier(self, multiplier: int) -> bool:
        # BUG-20260906-01：确认点击被吞时设置弹窗不关、主弹窗回读不变；仅在
        # 设置弹窗仍开着时重试确认，弹窗已关则不盲重试（避免误点主弹窗）。
        for attempt in range(1, PVP_CLICK_VERIFY_ATTEMPTS + 1):
            self._click_screen_reference(
                *PVP_MULTIPLIER_CONFIRM_SCREEN_POINT,
                after_sleep=1.0,
            )
            if self._multiplier_matches(multiplier, timeout=4.0):
                return True
            if attempt >= PVP_CLICK_VERIFY_ATTEMPTS:
                break
            dialog_open, _text = self._wait_for_ocr_patterns(
                [r"设置.*鲜血鸡尾酒.*消耗量|鲜血鸡尾酒.*消耗量"],
                timeout=1.0,
                name="PVP 倍率设置",
                roi=self._mf_roi(*PVP_MULTIPLIER_SETTING_OCR_REFERENCE_ROI),
            )
            if not dialog_open:
                break
            self.log_info(f"镜中之战：倍率确认第{attempt}次点击未生效，重试。")

        self.info_set("PVP 倍率 OCR", "未确认")
        return False

    def _select_max_battle_count(self) -> bool:
        self.info_set("当前阶段", "选择最大战斗次数")

        def click_max() -> bool:
            menu = self._read_battle_menu()
            _, point = menu.find("max", (.59, .55, .69, .63))
            if not point:
                return False
            return (
                self.operate_click(*point, after_sleep=.8, require_fresh_target=True)
                is not False
            )

        return bool(self.click_relocating_unsent(click_max))

    def _multiplier_matches(self, multiplier: int, timeout: float = 2.0) -> bool:
        found, text = self._wait_for_ocr_patterns(
            [rf"^{multiplier}$", rf"^{multiplier}倍$"],
            timeout=timeout,
            name="PVP 倍率",
            roi=self._mf_roi(*PVP_MULTIPLIER_OCR_REFERENCE_ROI),
            normalize_multiplier=True,
        )
        self.info_set("PVP 倍率 OCR", text or "-")
        return found

    def _setting_multiplier_matches(self, multiplier: int) -> bool:
        found, text = self._wait_for_ocr_patterns(
            [rf"^{multiplier}$", rf"^{multiplier}倍$"],
            timeout=0.8,
            name="PVP 倍率设置值",
            roi=self._mf_roi(*PVP_MULTIPLIER_SETTING_VALUE_OCR_REFERENCE_ROI),
            normalize_multiplier=True,
        )
        self.info_set("PVP 倍率 OCR", text or "-")
        return found

    def _wait_result_and_leave(self, multiplier: int) -> bool:
        self.info_set("当前阶段", "等待战斗结算")
        result_timeout = self._result_wait_timeout(multiplier)
        result_found, result_text = self._wait_for_ocr_pattern_majority(
            self._pvp_result_patterns(),
            min_matches=4,
            timeout=result_timeout,
            name="PVP 结算",
            roi=self._screen_reference_roi_to_reference_roi(PVP_RESULT_SCREEN_ROI),
            extra_wait_patterns=[
                (
                    PVP_BATTLE_ONGOING_PATTERN,
                    self._mf_roi(*PVP_BATTLE_ONGOING_OCR_REFERENCE_ROI),
                    "PVP 战斗中 OCR",
                )
            ],
        )
        self.info_set("PVP 结算 OCR", result_text or "-")
        if not result_found:
            return False

        self._close_result_page()
        if not self._click_leave_button():
            return False
        if getattr(self, "_direct_formation", False):
            return self.prepare_home("镜中之战直达返回", exit_scene=self._exit_direct_scene,
                                     max_clicks=3, retry_interval=1)
        if not self._ensure_pvp_hub_after_leave():
            return False
        return self._return_home_from_pvp_hub()

    def _close_result_page(self) -> None:
        self.info_set("当前阶段", "关闭战斗结算")
        self.sleep(1.0)
        self._click_screen_reference(
            *PVP_RESULT_CLOSE_SCREEN_POINT,
            after_sleep=PVP_RESULT_CLOSE_AFTER_SECONDS,
        )

    def _result_wait_timeout(self, multiplier: int) -> float:
        base_minutes = float(
            self.config.get("PVP 结算基准等待分钟", PVP_RESULT_BASE_MINUTES)
        )
        safe_multiplier = max(1, int(multiplier))
        return max(180.0, base_minutes * 60.0 / safe_multiplier)

    def _pvp_result_patterns(self) -> list[str]:
        return [
            r"反复战斗结果",
            r"胜利分",
            r"已完成\s*[1-9]\d*\s*次.*战斗",
            r"攻击成绩",
            r"积分变化",
            r"斗魂奖牌.*获得量",
        ]

    def _click_leave_button(self) -> bool:
        end_at = monotonic() + float(self.config.get("PVP 离开等待秒数", 20.0))
        last_text = ""
        while monotonic() <= end_at:
            frame = self.capture_frame()
            combined_text, matched_point = self._leave_button_ocr(frame)
            last_text = combined_text or last_text
            self.info_set("PVP 离开 OCR", combined_text or "-")
            if matched_point is not None:
                self.info_set(
                    "PVP 离开点击",
                    f"OCR中心=({matched_point[0]:.0f},{matched_point[1]:.0f})",
                )
                self._click_frame_point(frame, matched_point, after_sleep=2.0)
                return True

            self.sleep(0.5)

        self.info_set("PVP 离开 OCR", last_text or "-")
        return False

    def _leave_button_ocr(
        self,
        frame,
    ) -> tuple[str, tuple[float, float] | None]:
        targets = (
            (
                "失败页",
                "pvp_leave_failure",
                PVP_FAILURE_LEAVE_REFERENCE_ROI,
            ),
            (
                "成功页",
                "pvp_leave_success",
                PVP_SUCCESS_LEAVE_REFERENCE_ROI,
            ),
        )
        ocr_results = []
        matched_point: tuple[float, float] | None = None
        for page_name, ocr_name, roi in targets:
            boxes = self._bd2_ocr_boxes(frame, ocr_name, roi=roi)
            text = " ".join(
                str(getattr(box, "name", ""))
                for box in boxes
                if getattr(box, "name", "")
            )
            ocr_results.append((page_name, text))
            leave_box = self._find_ocr_box(boxes, "离开")
            if matched_point is None and leave_box is not None:
                local_point = self._ocr_box_center(leave_box)
                if local_point is not None:
                    roi_left, roi_top, _roi_frame = self._roi_frame(frame, roi)
                    matched_point = (
                        roi_left + local_point[0],
                        roi_top + local_point[1],
                    )

        combined_text = " | ".join(
            f"{page_name}:{text or '-'}" for page_name, text in ocr_results
        )
        return combined_text, matched_point

    def _ensure_pvp_hub_after_leave(self) -> bool:
        self.info_set("当前阶段", "确认离开结果")
        timeout = float(self.config.get("PVP 返回箱庭等待秒数", 10.0))
        end_at = monotonic() + max(0.0, timeout)
        leave_retried = False
        while True:
            remaining = max(0.0, end_at - monotonic())
            state, text, point = self._wait_for_pvp_hub_or_confirm(
                timeout=remaining,
                return_on_leave=not leave_retried,
            )
            if state == "hub":
                return True

            if state == "leave" and point is not None and not leave_retried:
                frame = self.capture_frame()
                retry_text, retry_point = self._leave_button_ocr(frame)
                self.info_set("PVP 离开 OCR", retry_text or "-")
                leave_retried = True
                if retry_point is None:
                    self.info_set("PVP 离开点击", "重试前新帧未识别到离开，继续等待")
                    continue
                self.info_set(
                    "PVP 离开点击",
                    f"首次点击未生效，重试OCR中心=({retry_point[0]:.0f},"
                    f"{retry_point[1]:.0f})",
                )
                self._click_frame_point(frame, retry_point, after_sleep=2.0)
                continue

            if state == "leave":
                self.info_set("PVP 返回主页", "离开重试后仍停留在结算页")
                return False

            if state == "confirm":
                self.sleep(PVP_RANK_CONFIRM_SETTLE_SECONDS)
                frame = self.capture_frame()
                settled_text, settled_point = self._confirm_button_ocr(frame)
                text = settled_text or text
                self.info_set(
                    "PVP 升降级确认稳定",
                    (
                        f"{PVP_RANK_CONFIRM_SETTLE_SECONDS:.1f}秒后新帧"
                        + ("识别到确认"
                           if settled_point is not None
                           else "未再识别到确认")
                    ),
                )
                if settled_point is None:
                    self.info_set("PVP 升降级确认", "确认可能是动画瞬态，继续等待")
                    continue
                point = settled_point

                self.info_set(
                    "PVP 升降级确认",
                    f"稳定新帧OCR中心=({point[0]:.0f},{point[1]:.0f})",
                )
                self._click_frame_point(frame, point, after_sleep=1.0)
                return self._wait_for_template(
                    PVP_MEDALS_TEMPLATE,
                    timeout=timeout,
                    name="PVP 箱庭",
                )

            break

        # hub/leave/confirm 三种状态都在循环内返回，能到达这里只会是等待超时。
        self.info_set("PVP 升降级确认 OCR", text or "-")
        self.info_set("PVP 返回主页", "未检测到 PVP 箱庭或升降级确认按钮")
        return False

    def _wait_for_pvp_hub_or_confirm(
        self,
        timeout: float,
        interval: float = 0.5,
        return_on_leave: bool = True,
    ) -> tuple[str, str, tuple[float, float] | None]:
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        last_hub_score = -1.0
        last_leave_text = ""
        last_leave_point: tuple[float, float] | None = None
        while monotonic() <= end_at:
            frame = self.capture_frame()

            hub = self._match(frame, PVP_MEDALS_TEMPLATE)
            last_hub_score = hub.score
            self.info_set("PVP 箱庭", f"{hub.score:.3f}")
            if self._passes(hub, PVP_MEDALS_TEMPLATE):
                self.info_set("PVP 返回主页", "已回到 PVP 箱庭")
                return "hub", last_text, None

            text, point = self._confirm_button_ocr(frame)
            last_text = text or last_text
            if point is not None:
                return "confirm", text, point

            leave_text, leave_point = self._leave_button_ocr(frame)
            if leave_point is not None:
                self.info_set("PVP 离开 OCR", leave_text)
                last_text = leave_text or last_text
                last_leave_text = leave_text
                last_leave_point = leave_point
                if return_on_leave:
                    return "leave", leave_text, leave_point
            else:
                last_leave_text = ""
                last_leave_point = None

            self.sleep(interval)

        self.info_set("PVP 箱庭", f"{last_hub_score:.3f}")
        if last_leave_point is not None:
            return "leave", last_leave_text, last_leave_point
        return "timeout", last_text, None

    def _confirm_button_ocr(
        self,
        frame,
    ) -> tuple[str, tuple[float, float] | None]:
        boxes = self._bd2_ocr_boxes(frame, "PVP 升降级确认")
        text = " ".join(
            str(getattr(box, "name", ""))
            for box in boxes
            if getattr(box, "name", "")
        )
        self.info_set("PVP 升降级确认 OCR", text or "-")
        confirm_box = self._find_first_ocr_box(boxes, ("确认", "确定"))
        point = self._ocr_box_center(confirm_box) if confirm_box is not None else None
        return text, point

    def _return_home_from_pvp_hub(self) -> bool:
        self.info_set("当前阶段", "返回主页")
        timeout = float(self.config.get("PVP 返回主页等待秒数", 20.0))
        if self._frame_confirms_home(self.capture_frame(), "PVP 退出前"):
            return True
        hub = self._wait_for_pvp_hub_clearing_overlays(
            float(self.config.get("PVP 返回箱庭等待秒数", 10.0)),
            phase="PVP 退出", diagnostic="pvp_hub_return_failed",
        )
        home = self.prepare_home(
            "PVP 返回主页", timeout=timeout, interval=0.5, recover=False,
            exit_scene=self._click_pvp_home if hub else None, max_clicks=2,
            retry_interval=timeout / 2,
        )
        self.info_set("PVP 返回主页", "通过" if home else "失败")
        return home

    def _click_pvp_home(self, frame) -> bool:
        if not self._passes(self._match(frame, PVP_MEDALS_TEMPLATE), PVP_MEDALS_TEMPLATE):
            return False
        self._click_reference(*PVP_BACK_HOME_REFERENCE_POINT, after_sleep=2.0)
        self._wait_loading_if_present("PVP 返回主页")
        return True

    def _recover_stage_position(self) -> None:
        if self._click_template_until(
            PVP_LOC_RESET_TEMPLATE,
            timeout=2.0,
            name="PVP 定位修正",
            target_offset=(0, 100),
            after_sleep=6.0,
        ):
            return

        for spec in PVP_NO_FIND_TEMPLATES:
            if self._click_template_until(
                spec,
                timeout=0.8,
                name="PVP 舞台搜索",
                after_sleep=5.0,
            ):
                return

    def _click_template_until(
        self,
        spec: TemplateSpec,
        timeout: float,
        name: str,
        target: tuple[int, int] | None = None,
        target_offset: tuple[int, int] = (0, 0),
        target_reference_offset: tuple[int, int] = (0, 0),
        after_sleep: float = 0.0,
        interval: float = 0.35,
        stabilize: bool = False,
    ) -> bool:
        end_at = self._active_time(monotonic) + max(0.0, timeout)
        last_score = -1.0
        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            frame_height, frame_width = frame.shape[:2]
            result = self._match(frame, spec)
            last_score = result.score
            self.info_set(name, f"{result.score:.3f}/{result.pixel_score:.3f}")
            if self._passes(result, spec):
                stable_center = None
                if stabilize:

                    def sample_match():
                        sampled_frame = self.capture_frame()
                        return self._match(sampled_frame, spec), sampled_frame.shape

                    stabilized = stabilize_template_match(
                        result,
                        frame.shape,
                        sample_match=sample_match,
                        passes=lambda candidate: self._passes(candidate, spec),
                        sleep=self.sleep,
                        window_samples=3,
                        minimum_hits=3,
                        on_sample=lambda candidate: self.info_set(
                            name,
                            f"{candidate.score:.3f}/{candidate.pixel_score:.3f}",
                        ),
                    )
                    if stabilized is None:
                        self.info_set(f"{name}稳定识别", "未形成稳定位置")
                        continue
                    consensus, frame_shape = stabilized
                    frame_height, frame_width = frame_shape[:2]
                    stable_center = consensus.center
                    self.info_set(
                        f"{name}稳定识别",
                        (
                            f"center=({stable_center[0]},{stable_center[1]}), "
                            f"hits={consensus.hit_count}/{consensus.sample_count}, "
                            f"match={consensus.average_score:.3f}, "
                            f"pixel={consensus.average_pixel_score:.3f}, "
                            f"spread={consensus.center_spread:.1f}"
                        ),
                    )
                if target is not None:
                    self._click_reference(target[0], target[1], after_sleep=after_sleep)
                else:
                    reference_offset_x = round(
                        target_reference_offset[0] * frame_width / REFERENCE_WIDTH
                    )
                    reference_offset_y = round(
                        target_reference_offset[1] * frame_height / REFERENCE_HEIGHT
                    )
                    center_x, center_y = (
                        stable_center
                        if stable_center is not None
                        else (
                            result.position[0] + result.size[0] // 2,
                            result.position[1] + result.size[1] // 2,
                        )
                    )
                    x = (
                        center_x
                        + target_offset[0]
                        + reference_offset_x
                    )
                    y = (
                        center_y
                        + target_offset[1]
                        + reference_offset_y
                    )
                    self._click_client(x, y, frame_width, frame_height, after_sleep=after_sleep)
                return True
            self.sleep(interval)

        self.info_set(name, f"{last_score:.3f}")
        return False

    def _wait_for_template(
        self,
        spec: TemplateSpec,
        timeout: float,
        name: str,
        interval: float = 0.35,
    ) -> bool:
        end_at = monotonic() + max(0.0, timeout)
        last_score = -1.0
        while monotonic() <= end_at:
            frame = self.capture_frame()
            result = self._match(frame, spec)
            last_score = result.score
            self.info_set(name, f"{result.score:.3f}")
            if self._passes(result, spec):
                return True
            self.sleep(interval)

        self.info_set(name, f"{last_score:.3f}")
        return False

    def _wait_for_ocr_patterns(
        self,
        patterns: list[str],
        timeout: float,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        interval: float = 0.5,
        normalize_multiplier: bool = False,
        extra_wait_patterns: list[tuple[str, tuple[int, int, int, int], str]] | None = None,
    ) -> tuple[bool, str]:
        end_at = monotonic() + max(0.0, timeout)
        last_text = ""
        while monotonic() <= end_at:
            frame = self.capture_frame()
            text = self._ocr_text(frame, name=name, roi=roi)
            if normalize_multiplier:
                text = self._normalize_multiplier_text(text)
            last_text = text or last_text
            self.info_set(f"{name} OCR", text or "-")
            if self._matches_any(text, patterns):
                return True, text

            for pattern, extra_roi, info_key in extra_wait_patterns or []:
                extra_text = self._ocr_text(frame, name=info_key, roi=extra_roi)
                if self._matches_any(extra_text, [pattern]):
                    self.info_set(info_key, extra_text)
                    break
            self.sleep(interval)

        return False, last_text

    def _wait_for_ocr_pattern_majority(
        self,
        patterns: list[str],
        min_matches: int,
        timeout: float,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        interval: float = 0.5,
        extra_wait_patterns: list[tuple[str, tuple[int, int, int, int], str]] | None = None,
    ) -> tuple[bool, str]:
        end_at = monotonic() + max(0.0, timeout)
        hard_end = monotonic() + self._result_wait_timeout(1) + 300
        last_text = ""
        while monotonic() <= end_at:
            frame = self.capture_frame()
            text = self._ocr_text(frame, name=name, roi=roi)
            last_text = text or last_text
            self.info_set(f"{name} OCR", text or "-")
            match_count = self._ocr_pattern_match_count(text, patterns)
            self.info_set("PVP 结算命中", f"{match_count}/{len(patterns)}")
            if match_count >= min_matches:
                return True, text

            for pattern, extra_roi, info_key in extra_wait_patterns or []:
                extra_text = self._ocr_text(frame, name=info_key, roi=extra_roi)
                if self._matches_any(extra_text, [pattern]):
                    self.info_set(info_key, extra_text)
                    end_at = min(hard_end, max(end_at, monotonic() + 90))
                    break
            self.sleep(interval)

        return False, last_text

    def _wait_loading_if_present(self, name: str, interval: float = 0.5) -> None:
        found_loading = self._wait_for_template(
            LOADING_TEMPLATE,
            timeout=float(self.config.get("loading 出现等待秒数", 6.0)),
            name=f"{name}_loading_appear",
            interval=interval,
        )
        if not found_loading:
            return

        end_at = monotonic() + float(self.config.get("loading 消失等待秒数", 35.0))
        while monotonic() <= end_at:
            frame = self.capture_frame()
            result = self._match(frame, LOADING_TEMPLATE)
            self.info_set(f"{name}_loading_gone", f"{result.score:.3f}")
            if not self._passes(result, LOADING_TEMPLATE):
                return
            self.sleep(interval)

    def _match(self, frame, spec: TemplateSpec) -> MatchResult:
        empty = MatchResult(-1.0, (0, 0), (0, 0))
        if monotonic() < self._match_pause_until:
            return empty

        try:
            return task_vision.match_template(
                frame,
                spec,
                self.config,
                TEMPLATE_DIR,
                cache=self._templates,
                min_size=5,
                loader=lambda _template_dir, spec: self._load_template(spec),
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

    def _load_template(self, spec: TemplateSpec) -> tuple[np.ndarray, np.ndarray | None]:
        return task_vision.load_template(TEMPLATE_DIR, spec, cache=self._templates)

    def _passes(self, result: MatchResult, spec: TemplateSpec) -> bool:
        return task_vision.passes_match(result, spec, self.config)

    def _ocr_text(
        self,
        frame,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        ocr_scale: float = 1.0,
    ) -> str:
        return " ".join(
            label
            for label, _confidence in self._ocr_entries(
                frame,
                name,
                roi,
                ocr_scale=ocr_scale,
            )
        )

    def _ocr_entries(
        self,
        frame,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        ocr_scale: float = 1.0,
    ) -> list[tuple[str, float]]:
        boxes = self._bd2_ocr_boxes(
            frame,
            name=name,
            roi=roi,
            ocr_scale=ocr_scale,
        )
        entries = []
        for box in boxes:
            label = getattr(box, "name", "")
            if not label:
                continue
            confidence = float(getattr(box, "confidence", 1.0))
            if confidence > 1.0:
                confidence /= 100.0
            entries.append((label, confidence))
        return entries

    def _bd2_ocr_boxes(
        self,
        frame,
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        ocr_scale: float = 1.0,
    ):
        ocr_frame = self._crop_reference(frame, roi) if roi is not None else frame
        try:
            if ocr_scale <= 0:
                raise ValueError("ocr_scale must be positive")
            if ocr_scale != 1.0:
                ocr_frame = cv2.resize(
                    ocr_frame,
                    None,
                    fx=ocr_scale,
                    fy=ocr_scale,
                    interpolation=cv2.INTER_CUBIC,
                )
            return self.ocr(
                frame=ocr_frame,
                threshold=float(self.config.get("PVP OCR 阈值", 0.2)),
                target_height=720,
                log=False,
                name=name,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set(f"{name} OCR 错误", str(exc))
            return []

    def _click_ocr_pattern_center(
        self,
        patterns: list[str],
        name: str,
        roi: tuple[int, int, int, int] | None = None,
        after_sleep: float = 0.0,
        *, frame=None,
    ) -> bool:
        """Click the center of a matching OCR box in the current frame."""
        if frame is None:
            frame = self.capture_frame()
        boxes = self._bd2_ocr_boxes(frame, name=name, roi=roi)
        left, top, crop = self._roi_frame(frame, roi)
        frame_height, frame_width = frame.shape[:2]
        for box in boxes:
            label = str(getattr(box, "name", ""))
            if not self._matches_any(label, patterns):
                continue
            local_point = self._ocr_box_center(box)
            if local_point is None or not (
                0 <= local_point[0] < crop.shape[1] and 0 <= local_point[1] < crop.shape[0]
            ):
                continue
            point = (left + local_point[0], top + local_point[1])
            self.info_set(
                "PVP 自动战斗点击",
                f"OCR中心=({point[0]:.0f},{point[1]:.0f})",
            )
            self._click_client(
                int(round(point[0])),
                int(round(point[1])),
                frame_width,
                frame_height,
                after_sleep=after_sleep,
            )
            return True
        return False

    def _click_reference(self, x: int, y: int, after_sleep: float = 0.0):
        self.operate_click(
            max(0.0, min(1.0, x / REFERENCE_WIDTH)),
            max(0.0, min(1.0, y / REFERENCE_HEIGHT)),
            after_sleep=after_sleep,
        )

    def _click_frame_point(
        self,
        frame: np.ndarray,
        point: tuple[float, float],
        after_sleep: float = 0.0,
    ) -> None:
        frame_height, frame_width = frame.shape[:2]
        self.operate_click(
            max(0.0, min(1.0, point[0] / max(1, frame_width))),
            max(0.0, min(1.0, point[1] / max(1, frame_height))),
            after_sleep=after_sleep,
        )

    @classmethod
    def _find_first_ocr_box(cls, boxes: list, keywords: tuple[str, ...]):
        for keyword in keywords:
            box = cls._find_ocr_box(boxes, keyword)
            if box is not None:
                return box
        return None

    @staticmethod
    def _mf_point(x: int, y: int) -> tuple[int, int]:
        return (
            round(x * REFERENCE_WIDTH / HD720_REFERENCE_WIDTH),
            round(y * REFERENCE_HEIGHT / HD720_REFERENCE_HEIGHT),
        )

    @staticmethod
    def _mf_roi(x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
        left, top = PVPTask._mf_point(x, y)
        right, bottom = PVPTask._mf_point(x + width, y + height)
        return left, top, max(1, right - left), max(1, bottom - top)

    def _click_screen_reference(self, x: int, y: int, after_sleep: float = 0.0) -> bool:
        return (
            self.operate_click(
                max(0.0, min(1.0, x / ENTRY_REFERENCE_WIDTH)),
                max(0.0, min(1.0, y / ENTRY_REFERENCE_HEIGHT)),
                after_sleep=after_sleep,
            )
            is not False
        )

    @staticmethod
    def _screen_roi_frame(
        frame: np.ndarray,
        roi: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, np.ndarray]:
        if roi is None:
            return 0, 0, frame
        height, width = frame.shape[:2]
        x, y, w, h = roi
        scale_x = width / ENTRY_REFERENCE_WIDTH
        scale_y = height / ENTRY_REFERENCE_HEIGHT
        left = max(0, round(x * scale_x))
        top = max(0, round(y * scale_y))
        right = min(width, round((x + w) * scale_x))
        bottom = min(height, round((y + h) * scale_y))
        return left, top, frame[top:bottom, left:right]

    @staticmethod
    def _crop_screen_reference(frame, roi: tuple[int, int, int, int] | None):
        if roi is None:
            return frame
        _, _, crop = PVPTask._screen_roi_frame(frame, roi)
        return crop

    def _click_client(
        self,
        x: int,
        y: int,
        frame_width: int,
        frame_height: int,
        after_sleep: float = 0.0,
    ):
        self.operate_click(
            max(0.0, min(1.0, x / max(1, frame_width))),
            max(0.0, min(1.0, y / max(1, frame_height))),
            after_sleep=after_sleep,
        )

    @staticmethod
    def _matches_any(text: str, patterns: list[str]) -> bool:
        normalized = PVPTask._normalize_text(text)
        for pattern in patterns:
            normalized_pattern = PVPTask._normalize_text(pattern)
            if re.search(normalized_pattern, normalized, flags=re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _ocr_pattern_match_count(text: str, patterns: list[str]) -> int:
        return sum(1 for pattern in patterns if PVPTask._matches_any(text, [pattern]))

    _normalize_text = staticmethod(normalize_ocr_text)

    @staticmethod
    def _normalize_multiplier_text(text: str) -> str:
        normalized = PVPTask._normalize_text(text)
        return normalized.replace("倍", "").replace("o", "0")

    def _target_multiplier(self) -> int:
        # 默认 1 倍；配置缺失、损坏或越界时回退到 1，与默认后台多场次策略保持一致。
        raw = str(self.config.get("竞技场战斗倍数", 1)).replace("倍", "")
        try:
            multiplier = int(raw)
        except ValueError:
            multiplier = 1
        return multiplier if 1 <= multiplier <= 40 else 1

    @staticmethod
    def _roi_frame(
        frame: np.ndarray,
        roi: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, np.ndarray]:
        return reference_roi_frame(frame, roi, (REFERENCE_WIDTH, REFERENCE_HEIGHT))

    @staticmethod
    def _crop_reference(frame, roi: tuple[int, int, int, int] | None):
        return reference_roi_frame(frame, roi, (REFERENCE_WIDTH, REFERENCE_HEIGHT))[2]

    @staticmethod
    def _screen_reference_roi_to_reference_roi(
        roi: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        x, y, width, height = roi
        left = round(x * REFERENCE_WIDTH / ENTRY_REFERENCE_WIDTH)
        top = round(y * REFERENCE_HEIGHT / ENTRY_REFERENCE_HEIGHT)
        right = round((x + width) * REFERENCE_WIDTH / ENTRY_REFERENCE_WIDTH)
        bottom = round((y + height) * REFERENCE_HEIGHT / ENTRY_REFERENCE_HEIGHT)
        return left, top, max(1, right - left), max(1, bottom - top)

    @staticmethod
    def _screen_reference_roi_center(roi: tuple[int, int, int, int]) -> tuple[int, int]:
        x, y, width, height = roi
        return int(x + width / 2 + 0.5), int(y + height / 2 + 0.5)


LOADING_TEMPLATE = TemplateSpec(
    name="loading",
    file_name="image/UI_loading_black.png",
    threshold_key="加载页面阈值",
    default_threshold=0.72,
)

QUICK_PACK_TEMPLATE = TemplateSpec(
    name="quick_pack",
    file_name="image/green/QuickSwitchPlayIco.png",
    threshold_key="快速切换按钮阈值",
    default_threshold=0.88,
    relative_rois=QUICK_SWITCH_SEARCH_REGIONS,
    green_mask=True,
    scale_ratios=(0.95, 0.975, 1.0, 1.025, 1.05),
    min_pixel_score=0.85,
    minimum_safe_threshold=0.88,
    # 与 SquareGoddessTask.QUICK_SWITCH_TEMPLATE 同一按钮：梦幻广场内暗色
    # 圆底样式在 1600x901 实机帧 zncc 最高 0.838（RPT-20260902-225925），
    # 0.85 门禁确定性误拒；同帧误检 zncc 最高 0.43，0.78 仍有足够余量。
    min_zncc_score=0.78,
)

PVP_FORMATION_BACK_TEMPLATE = TemplateSpec(
    name="pvp_formation_back_arrow",
    file_name="pvp_formation_back_arrow.png",
    default_threshold=0.88,
    relative_roi=(.043, .023, .075, .082),
    scale_ratios=(.90, .95, 1.0, 1.05, 1.10),
    min_pixel_score=0.78,
    min_zncc_score=0.82,
)

PVP_MEDALS_TEMPLATE = TemplateSpec(
    name="pvp_medals",
    file_name="image/pvp-medals.png",
    threshold_key="PVP 箱庭阈值",
    default_threshold=0.78,
    # RPT-20260905-195025：实机箱庭顶栏比校准位置整体上移约 4px，旧 ROI
    # 上边界正卡在图标顶缘（零余量）致峰值 0.726<0.78 确认超时；上下各放
    # 10px 余量后同帧 0.962/pixel 0.936 通过。
    roi=(793, 29, 340, 55),
    scale_ratios=(0.944, 0.96, 0.976, 1.0, 1.04),
    min_pixel_score=0.88,
)

PVP_HUB_NOTICE_TEMPLATE = TemplateSpec(
    name="pvp_hub_notice",
    file_name="image/green/tanhaoGE.png",
    threshold_key="PVP 箱庭感叹号阈值",
    default_threshold=0.72,
    roi=PVPTask._screen_reference_roi_to_reference_roi(PVP_HUB_NOTICE_SCREEN_ROI),
)

PVP_STAGE_TEMPLATE = TemplateSpec(
    name="pvp_stage",
    file_name="image/pvp-stage.png",
    threshold_key="PVP 舞台阈值",
    default_threshold=0.72,
    roi=(190, 238, 900, 620),
)

PVP_LOC_RESET_TEMPLATE = TemplateSpec(
    name="pvp_loc_reset",
    file_name="image/pvp-loc-reset.png",
    threshold_key="PVP 定位修正阈值",
    default_threshold=0.76,
)

PVP_NO_FIND_TEMPLATES = [
    TemplateSpec(
        name="pvp_nofind_UT_bk",
        file_name="image/pvp-nofind-UT-bk.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
    TemplateSpec(
        name="pvp_nofind_ut_bk2",
        file_name="image/pvp-nofind-ut-bk2.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
    TemplateSpec(
        name="pvp_nofind_UT_ft",
        file_name="image/pvp-nofind-UT-ft.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
    TemplateSpec(
        name="pvp_nofind_UT_Rt",
        file_name="image/pvp-nofind-UT-Rt.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
    TemplateSpec(
        name="pvp_nofind_twoaudience",
        file_name="image/pvp-nofind-twoaudience.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
    TemplateSpec(
        name="pvp_nofind_waiter_fr",
        file_name="image/pvp-nofind-waiter-fr.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
    TemplateSpec(
        name="pvp_nofind_aman_sit",
        file_name="image/pvp-nofind-aman-sit.png",
        threshold_key="PVP 定位修正阈值",
        default_threshold=0.76,
    ),
]
