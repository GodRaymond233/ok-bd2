import re
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from ok.task.exceptions import FinishedException, TaskDisabledException

from src.icons import TaskIcon as FluentIcon
from src.tasks.BaseBD2Task import BaseBD2Task, CartridgeSpecialPageResult
from src.tasks.map_trade.models import MatchResult, TemplateSpec
from src.utils import task_vision
from src.utils.calibration import FHD_1080, HD_720
from src.utils.cartridge_quick_switch import (
    CHARACTER_CATEGORY_LABEL,
    EVENT_CATEGORY_LABEL,
    LIFE_GAMEPLAY_CATEGORY_LABEL,
    QUICK_SWITCH_SEARCH_REGIONS,
    RECENT_CATEGORY_LABEL,
    SHOPKEEPER_CATEGORY_LABEL,
)
from src.utils.goddess_navigation import (
    NEW_DAILY_ICON,
    NavigationObservation,
    is_goddess_completion,
    scan_navigation,
)
from src.utils.home_confirmation import (
    HOME_DIMMED_P95_THRESHOLD_DEFAULT,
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
SQUARE_HOME_POINT = (1797 / REFERENCE_WIDTH, 63 / REFERENCE_HEIGHT)
# 主页右下角「返回战场 F」右边那格卡带入口（P），点开就是带类别标签的卡带列表。
CARTRIDGE_LIST_ENTRY_POINT = (0.900, 0.911)
CARTRIDGE_COLLECTION_TITLE_ROI = (220, 20, 245, 65)
CARTRIDGE_COLLECTION_SCROLL_POINT = (0.52, 0.55)
# The dispatch notice sits in the right-center task column; slot 5 in the
# lower action wheel is outside this candidate-center region.
SQUARE_NOTICE_CANDIDATE_CENTER_ROI = (0.68, 0.75, 0.80, 0.92)
SQUARE_NOTICE_MAX_CLICKS = 1
GODDESS_NAVIGATION_CLICKED = "navigation_clicked"
GODDESS_ALREADY_COMPLETE = "already_complete"
GODDESS_PRAYER_READY = "prayer_ready"
QUICK_SWITCH_PAGE_PATTERNS = (
    SHOPKEEPER_CATEGORY_LABEL,
    CHARACTER_CATEGORY_LABEL,
    LIFE_GAMEPLAY_CATEGORY_LABEL,
    EVENT_CATEGORY_LABEL,
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "recognition-assets" / "template-assets"


class SquareGoddessTask(BaseBD2Task):
    waits_for_login = True
    status_keys = [
        "启用",
        "状态",
        "当前阶段",
        "主页抽抽乐 OCR 尝试",
        "主页亮度p95",
        "主页抽抽乐 OCR",
        "广场主页点击次数",
        "快速切换按钮",
        "卡带选择页 OCR",
        "卡带选择页 OCR 命中",
        "广场卡带",
        "梦幻广场",
        "广场感叹号",
        "广场派遣结果",
        "女神像许愿 OCR",
        "广场每日导航",
        "广场导航文本 OCR",
        "女神像许愿结果",
        "匹配错误",
        "Log",
        "Warning",
        "Error",
    ]

    status_key_labels = {
        "梦幻广场": "梦幻广场模板",
        "广场每日导航": "每日导航模板",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "广场女神像"
        self.description = (
            "从卡带列表的梦幻广场卡带进入梦幻广场并完成女神像许愿。"
        )
        self.icon = FluentIcon.GAME
        self.group_name = "日常/周常"
        self.group_icon = FluentIcon.CALENDAR
        self.visible = True
        self._templates: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._missing_template_names: set[str] = set()
        self._match_error_names: set[str] = set()
        self._match_pause_until = 0.0
        self.default_config.update(
            {
                "启用": True,
                "主页压暗阈值": HOME_DIMMED_P95_THRESHOLD_DEFAULT,
                "主页确认等待秒数": 10.0,
                "快速卡带等待秒数": 10.0,
                "快速切换按钮阈值": 0.88,
                "卡带选择页确认等待秒数": 10.0,
                "广场卡带阈值": 0.82,
                "广场 OCR 阈值": 0.2,
                "广场入场等待秒数": 30.0,
                "祈祷完成后感叹号等待秒数": 5.0,
                "女神像导航入口等待秒数": 8.0,
                "女神像导航最长等待秒数": 90.0,
                "女神像完成确认等待秒数": 8.0,
                "女神像许愿最多点击次数": 3,
                "广场返回主页等待秒数": 15.0,
                "广场返回主页最多点击次数": 3,
                "广场返回主页重试间隔秒数": 2.0,
                "广场感叹号阈值": 0.72,
                "梦幻广场阈值": 0.78,
                "广场每日导航阈值": 0.76,
            }
        )
        self.config_description.update(
            {
                "广场 OCR 阈值": "广场入场流程 OCR 使用的最低可信度。",
                "主页压暗阈值": "主页左列灰度 p95 低于该值视为被公告压暗（0-255）。",
                "快速切换按钮阈值": "识别 QuickSwitchPlayIco.png 快速切换按钮的模板匹配阈值。",
                "广场卡带阈值": "在卡带列表里识别梦幻广场卡面 Q_square.png 的匹配阈值。",
                "广场入场等待秒数": "点击广场卡带后等待梦幻广场场景出现的最长时间。",
                "祈祷完成后感叹号等待秒数": (
                    "确认祈祷完成或今日已完成后，再次等待并点击感叹号小任务的最长时间。"
                ),
                "女神像导航最长等待秒数": "点击每日导航后，等待角色靠近女神像的最长时间。",
                "女神像完成确认等待秒数": "点击许愿后等待每日导航文字消失的最长时间。",
                "女神像许愿最多点击次数": "OCR 仍识别到许愿提示时最多重复点击几次。",
                "广场返回主页等待秒数": "许愿完成后点击主页按钮并确认回到主页的最长时间。",
                "广场返回主页最多点击次数": (
                    "返回主页点击未生效且仍明确识别到广场聊天输入时，允许的总点击次数。"
                ),
                "广场返回主页重试间隔秒数": (
                    "返回主页点击后仍停留在广场时，再次点击主页按钮前的最短等待时间。"
                ),
            }
        )

    def _status_set(self, key: str, value) -> None:
        try:
            self.info_set(key, value)
        except AttributeError:
            pass

    def run(self):
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "广场女神像已禁用。")
            self.log_info("广场女神像已禁用。")
            return True

        self.info_set("状态", "广场女神像启动。")
        self.log_info("广场女神像：开始进入梦幻广场。")
        if not self._enter_square_from_home():
            self.info_set("状态", "广场女神像失败：未能进入梦幻广场。")
            return False

        self.info_set("状态", "已进入梦幻广场，开始寻找女神像。")
        if not self._pray_at_goddess():
            self.info_set("状态", "广场女神像失败：未确认许愿或派遣处理完成。")
            self._status_set("女神像许愿结果", "失败")
            return False

        self.info_set("状态", "女神像许愿完成。")
        self._status_set("女神像许愿结果", "完成")
        if not self._return_home_from_square():
            self.info_set("状态", "广场女神像失败：许愿完成，但未能返回主页。")
            return False
        self.info_set("状态", "女神像许愿完成并返回主页。")
        self.log_completion("广场女神像：许愿完成并返回主页。")
        return True

    def _return_home_from_square(self) -> bool:
        self.info_set("当前阶段", "广场返回主页")
        return self.prepare_home(
            "广场主页", timeout=float(self.config.get("广场返回主页等待秒数", 15.0)),
            recover=False, exit_scene=self._click_square_home,
            max_clicks=max(1, int(self.config.get("广场返回主页最多点击次数", 3))),
            retry_interval=float(self.config.get("广场返回主页重试间隔秒数", 2.0)),
        )

    def _click_square_home(self, frame) -> bool:
        if not self._passes(self._match(frame, QUICK_SWITCH_TEMPLATE), QUICK_SWITCH_TEMPLATE):
            return False
        self.operate_click(*SQUARE_HOME_POINT, after_sleep=1.0)
        return True

    def _enter_square_from_home(self) -> bool:
        self.info_set("当前阶段", "打开卡带列表")
        if not self._is_cartridge_collection(self.capture_frame()):
            if not self._wait_for_cartridge_home():
                self.log_info("广场女神像：未确认主页，停止进入梦幻广场。")
                return False
            if not self._open_cartridge_list():
                self.log_info("广场女神像：未能从主页打开卡带列表。")
                return False

        self.info_set("当前阶段", "选择梦幻广场卡带")
        if not self._open_square_cartridge():
            self.log_info("广场女神像：卡带选择页中没有找到梦幻广场卡带。")
            self._save_flow_diagnostic("square_cartridge_not_found")
            return False

        if self._wait_for_template(
            FANTASIA_SQUARE_TEMPLATE,
            timeout=float(self.config.get("广场入场等待秒数", 30.0)),
            name="梦幻广场",
        ):
            return True

        if self._handle_recent_cartridge_special_pages(
            allow_pvp_pages=False,
        ) is CartridgeSpecialPageResult.HANDLED:
            return self._wait_for_template(
                FANTASIA_SQUARE_TEMPLATE,
                timeout=float(self.config.get("广场入场等待秒数", 30.0)),
                name="梦幻广场",
            )

        return False

    def _wait_for_cartridge_home(self, interval: float = 0.35) -> bool:
        return self.prepare_home("广场入口", interval=interval, recover=False)

    def _open_cartridge_list(self) -> bool:
        """主页右下角的卡带入口（P）直接打开卡带列表，不再经过卡带场景。"""
        self.click_relocating_unsent(
            lambda: self.operate_click(*CARTRIDGE_LIST_ENTRY_POINT, after_sleep=0.0)
        )
        return self._wait_for_quick_switch_page()

    def _is_cartridge_collection(self, frame) -> bool:
        title = self._ocr_text(
            frame, name="游戏卡珍藏集标题", roi=CARTRIDGE_COLLECTION_TITLE_ROI
        )
        return "游戏卡珍藏集" in normalize_ocr_text(title)

    def _wait_for_quick_switch_page(self, interval: float = 0.5) -> bool:
        self.info_set("当前阶段", "确认卡带选择页")
        self.sleep(1.0)
        end_at = self._active_time(monotonic) + float(
            self.config.get("卡带选择页确认等待秒数", 10.0)
        )
        last_text = ""
        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            if self._is_cartridge_collection(frame):
                self.info_set("卡带选择页 OCR", "游戏卡珍藏集")
                return True
            text = self._ocr_text(frame, name="卡带选择页")
            last_text = text or last_text
            match_count = sum(
                1 for pattern in QUICK_SWITCH_PAGE_PATTERNS if self._matches_any(text, [pattern])
            )
            self.info_set("卡带选择页 OCR", text or "-")
            self.info_set(
                "卡带选择页 OCR 命中",
                f"{match_count}/{len(QUICK_SWITCH_PAGE_PATTERNS)}",
            )
            # 标签行字号小，容忍少读一个；「最近」是新列表独有的类别。
            if match_count >= 3 or (
                self._matches_any(text, [RECENT_CATEGORY_LABEL])
                and self._matches_any(text, [LIFE_GAMEPLAY_CATEGORY_LABEL])
            ):
                return True
            self.sleep(interval)

        self.log_info(
            "广场女神像：未确认卡带选择页，"
            f"OCR={last_text or '-'}。"
        )
        return False

    def _open_square_cartridge(self) -> bool:
        frame = self.capture_frame()
        if self._is_cartridge_collection(frame):
            return self._search_square_collection(frame)
        if self._click_square_card(frame):
            return True
        point = self._text_point(LIFE_GAMEPLAY_CATEGORY_LABEL)
        if point is None:
            return False
        self.info_set("当前阶段", "切换到生活玩法游戏卡带")
        self.operate_click(*point, after_sleep=0.8)
        for _ in range(6):
            if self._click_square_card():
                return True
            self.sleep(0.4)
        return False

    def _search_square_collection(self, frame) -> bool:
        # 生活玩法卡带靠近列表底部，先向下找，再向上回扫。
        for amount in (0, -3, -3, -3, 3, 3, 3, 3):
            if amount:
                if not self.click_relocating_unsent(
                    lambda: self._scroll_square_collection(amount)
                ):
                    return False
                frame = self.capture_frame()
                if not self._is_cartridge_collection(frame):
                    return False
            point = self._collection_square_card_point(frame)
            if point is None:
                continue
            self.sleep(0.35)
            if self.click_relocating_unsent(lambda: self._click_stable_collection_card(point)):
                return True
        return False

    def _scroll_square_collection(self, amount: int) -> bool:
        if not self._is_cartridge_collection(self.capture_frame()):
            return False
        self.info_set("当前阶段", "向下查找梦幻广场卡带" if amount < 0 else "向上查找梦幻广场卡带")
        self.scroll_client(CARTRIDGE_COLLECTION_SCROLL_POINT, amount, after_sleep=0.7)
        return True

    def _click_stable_collection_card(self, previous_point: tuple[float, float]) -> bool:
        def locate():
            frame = self.capture_frame()
            if not self._is_cartridge_collection(frame):
                return None
            point = self._collection_square_card_point(frame)
            if point is not None and max(
                abs(a - b) for a, b in zip(point, previous_point)
            ) <= 0.008:
                return point
            return None

        point = locate()
        if point is None:
            return False
        self.operate_click(*point, require_fresh_target=True)
        return True

    def _collection_square_card_point(self, frame) -> tuple[float, float] | None:
        point = self._square_card_point(frame)
        if point is not None:
            return point

        # 「游戏中」的遮罩会挡住卡面模板。读取相邻的两行标题以区分梦幻广场和梦幻领地。
        height, width = frame.shape[:2]
        left, top, right, bottom = SQUARE_CARTRIDGE_TEMPLATE.relative_roi
        points = []
        try:
            titles = self.ocr(
                x=left, y=top, to_x=right, to_y=bottom, frame=frame,
                threshold=0.75, name="广场卡带标题", log=False,
            )
            for title in titles:
                text = normalize_ocr_text(title.name, alnum_only=True)
                if text == "fantasiasquare" or (
                    text == "fantasia" and self._has_square_card_subtitle(frame, title)
                ):
                    points.append((
                        (title.x + title.width / 2) / width,
                        (title.y + title.height / 2) / height,
                    ))
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set("广场卡带 OCR 错误", str(exc))
            return None

        if len(points) == 1:
            self.info_set("广场卡带", "OCR 确认 FANTASIA SQUARE")
            return points[0]
        return None

    def _has_square_card_subtitle(self, frame, title) -> bool:
        height, width = frame.shape[:2]
        left, top, right, bottom = SQUARE_CARTRIDGE_TEMPLATE.relative_roi
        x1 = max(round(left * width), round(title.x - title.width * 0.25))
        y1 = max(round(top * height), round(title.y - title.height * 0.35))
        x2 = min(round(right * width), round(title.x + title.width * 1.25))
        y2 = min(round(bottom * height), round(title.y + title.height * 3))
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        scale = max(1.0, min(2.5, 2160 / height))
        if scale > 1:
            patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        lines = self.ocr(frame=patch, threshold=0.75, name="广场卡带副标题", log=False)
        return any(
            line.y > (title.y - y1 + title.height * 0.4) * scale
            and normalize_ocr_text(line.name, alnum_only=True)
            in {"square", "souare", "stuare", "tuare"}
            for line in lines
        )

    def _square_card_point(self, frame) -> tuple[float, float] | None:
        result = self._match(frame, SQUARE_CARTRIDGE_TEMPLATE)
        self.info_set("广场卡带", f"{result.score:.3f}")
        if not self._passes(result, SQUARE_CARTRIDGE_TEMPLATE):
            return None
        height, width = frame.shape[:2]
        return (
            (result.position[0] + result.size[0] / 2) / max(1, width),
            (result.position[1] + result.size[1] / 2) / max(1, height),
        )

    def _click_square_card(self, frame=None) -> bool:
        point = self._square_card_point(self.capture_frame() if frame is None else frame)
        if point is None:
            return False
        self.operate_click(*point, after_sleep=0.0)
        return True

    def _text_point(self, label: str) -> tuple[float, float] | None:
        """OCR 定位一段文字在整帧中的中心点。"""
        frame = self.capture_frame()
        height, width = frame.shape[:2]
        for box in self._bd2_ocr_boxes(frame, name="卡带选择页"):
            if label in self._normalize_text(getattr(box, "name", "")):
                return (
                    (box.x + box.width / 2) / max(1, width),
                    (box.y + box.height / 2) / max(1, height),
                )
        return None

    def _pray_at_goddess(self) -> bool:
        from src.tasks import run_history

        scope = run_history.stage_scope(self)
        record = run_history.read_stage(self, "女神像许愿")
        self.info_set("当前阶段", "检查女神像许愿与每日导航")
        if record.get("state") == "done" and record.get("scope") == scope:
            self.info_set("女神像许愿 OCR", "本周期许愿已确认，继续检查剩余事项")
            return self._click_square_notice_if_present(
                timeout=float(self.config.get("祈祷完成后感叹号等待秒数", 5.0)))
        navigation_result = self._click_goddess_daily_navigation_until(
            timeout=float(self.config.get("女神像导航入口等待秒数", 8.0))
        )
        if navigation_result == GODDESS_ALREADY_COMPLETE:
            self.info_set("女神像许愿 OCR", "已确认女神像许愿任务完成")
            self.log_info("广场女神像：已确认女神像许愿任务完成。")
        elif navigation_result not in (GODDESS_NAVIGATION_CLICKED, GODDESS_PRAYER_READY):
            # The completion row can move outside the navigation crop. Accept only
            # explicit full-screen completion evidence, never an absent row.
            text = self._ocr_text(self.capture_frame(), name="许愿完成状态复核")
            normalized = self._normalize_text(text)
            if not re.search(r"向女神像许愿(?:1/1|2/2)完成", normalized):
                self.info_set("女神像许愿 OCR", "未确认女神像每日导航，停止本次任务")
                self.log_info("广场女神像：未确认许愿完成；已恢复主页后可继续其他日课。")
                return False
        else:
            self.info_set("当前阶段", "等待并完成女神像许愿")
            if not self._wait_for_goddess_prayer_completion(
                timeout=float(self.config.get("女神像导航最长等待秒数", 90.0))
            ):
                self.log_info("广场女神像：等待许愿或完成确认超时。")
                return False

        run_history.save_stage(self, "女神像许愿", "done", scope=scope,
                               evidence={"result": "许愿或当日完成文字已确认"})

        self.info_set("当前阶段", "祈祷完成后检查广场感叹号")
        return self._click_square_notice_if_present(
            timeout=float(self.config.get("祈祷完成后感叹号等待秒数", 5.0))
        )

    def _click_square_notice_if_present(
        self,
        timeout: float = 3.0,
        interval: float = 0.35,
    ) -> bool:
        end_at = self._active_time(monotonic) + max(0.0, timeout)
        click_count = 0
        absent_hits = 0
        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            frame_height, frame_width = frame.shape[:2]
            result = self._match(frame, SQUARE_NOTICE_TEMPLATE)
            self.info_set("广场感叹号", f"{result.score:.3f}")
            if self._passes(result, SQUARE_NOTICE_TEMPLATE):
                if click_count < SQUARE_NOTICE_MAX_CLICKS:
                    self._click_client(
                        result.position[0] + result.size[0] // 2,
                        result.position[1] + result.size[1] // 2,
                        frame_width,
                        frame_height,
                        after_sleep=1.0,
                    )
                    click_count += 1
                    self.info_set("广场派遣结果", "已点击叹号")
                    return True
            elif self._passes(
                self._match(frame, FANTASIA_SQUARE_TEMPLATE), FANTASIA_SQUARE_TEMPLATE
            ):
                absent_hits += 1
            else:
                absent_hits = 0
            if absent_hits >= 2:
                self.info_set("广场派遣结果", "无待领取叹号")
                return True
            self.sleep(interval)

        self.log_info("广场女神像：未确认派遣叹号处理完成。")
        return False

    def _click_goddess_daily_navigation_until(
        self,
        timeout: float,
        interval: float = 0.35,
    ) -> str | None:
        end_at = self._active_time(monotonic) + max(0.0, timeout)
        previous = None
        completion_hits = 0
        absent_since = None
        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            point, prayer_visible, text = self._goddess_prayer_signals(frame)
            self.info_set("女神像许愿 OCR", text or "-")
            if point is not None:
                return GODDESS_PRAYER_READY
            if prayer_visible:
                previous = None
                completion_hits = 0
                absent_since = None
                self.sleep(interval)
                continue
            observation = self._observe_goddess_navigation(frame)
            if is_goddess_completion(observation.text):
                completion_hits += 1
                previous = None
                absent_since = None
                if completion_hits >= 2:
                    return GODDESS_ALREADY_COMPLETE
                self.sleep(interval)
                continue
            completion_hits = 0
            if (
                observation.state == "absent" and observation.text.strip()
                and text.strip()
                and self._passes(
                    self._match(frame, FANTASIA_SQUARE_TEMPLATE), FANTASIA_SQUARE_TEMPLATE
                )
            ):
                now = self._active_time(monotonic)
                if absent_since is not None and now - absent_since >= 2.0:
                    return GODDESS_ALREADY_COMPLETE
                if absent_since is None:
                    absent_since = now
            else:
                absent_since = None
            nav = observation.navigation
            if nav is not None and previous is not None:
                tolerance = max(nav.height, previous.height)
                if all(abs(a - b) <= tolerance for a, b in zip(nav.center, previous.center)):
                    self._click_client(*nav.center, frame.shape[1], frame.shape[0], after_sleep=2.0)
                    return GODDESS_NAVIGATION_CLICKED
            previous = nav
            self.sleep(interval)
        return None

    def _wait_for_goddess_prayer_completion(
        self,
        timeout: float,
        interval: float = 0.5,
    ) -> bool:
        end_at = self._active_time(monotonic) + max(0.0, timeout)
        max_clicks = max(1, int(self.config.get("女神像许愿最多点击次数", 3)))
        click_count = 0

        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            frame_height, frame_width = frame.shape[:2]
            point, _prayer_visible, text = self._goddess_prayer_signals(frame)
            self.info_set("女神像许愿 OCR", text or "-")

            if point is not None and click_count < max_clicks:
                self._click_client(
                    point[0],
                    point[1],
                    frame_width,
                    frame_height,
                    after_sleep=2.0,
                )
                click_count += 1
            # Completion can arrive after a confirmation window or after the
            # click budget is exhausted, so keep observing until the deadline.
            if click_count and self._wait_for_daily_navigation_to_disappear(
                timeout=min(
                    max(0.0, float(self.config.get("女神像完成确认等待秒数", 8.0))),
                    max(0.0, end_at - self._active_time(monotonic)),
                )
            ):
                return True
            self.sleep(interval)

        return False

    def _wait_for_daily_navigation_to_disappear(
        self,
        timeout: float,
        interval: float = 0.5,
    ) -> bool:
        end_at = self._active_time(monotonic) + max(0.0, timeout)
        absent_since = None
        completion_hits = 0
        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            observation = self._observe_goddess_navigation(frame)
            _point, prayer_visible, prayer_text = self._goddess_prayer_signals(frame)
            square = self._passes(
                self._match(frame, FANTASIA_SQUARE_TEMPLATE), FANTASIA_SQUARE_TEMPLATE
            )
            completion_hits = (
                completion_hits + 1 if square and is_goddess_completion(observation.text) else 0
            )
            if completion_hits >= 2:
                return True
            # Empty OCR cannot prove that an action or navigation row disappeared.
            if (
                observation.state == "absent" and observation.text.strip()
                and prayer_text.strip() and not prayer_visible and square
            ):
                now = self._active_time(monotonic)
                if absent_since is not None and now - absent_since >= 2.0:
                    return True
                if absent_since is None:
                    absent_since = now
            else:
                absent_since = None
            self.sleep(interval)
        return False

    def _click_template_until(
        self,
        spec: TemplateSpec,
        timeout: float,
        name: str,
        target_offset_mf: tuple[int, int] = (0, 0),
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
                offset_x, offset_y = self._mf_offset_for_frame(
                    target_offset_mf[0],
                    target_offset_mf[1],
                    frame_width,
                    frame_height,
                )
                center_x, center_y = (
                    stable_center
                    if stable_center is not None
                    else (
                        result.position[0] + result.size[0] // 2,
                        result.position[1] + result.size[1] // 2,
                    )
                )
                x = center_x + offset_x
                y = center_y + offset_y
                self._click_client(x, y, frame_width, frame_height, after_sleep=after_sleep)
                return True
            self.sleep(interval)

        self.info_set(name, f"{last_score:.3f}")
        return False

    def _goddess_prayer_signals(self, frame) -> tuple[tuple[int, int] | None, bool, str]:
        boxes = self._bd2_ocr_boxes(frame, name="女神像许愿")
        text = " ".join(getattr(box, "name", "") for box in boxes if getattr(box, "name", ""))
        prompts = [
            box for box in boxes
            if box.width > 0 and box.height > 0
            and self._normalize_text(box.name) in ("向女神像许愿", "女神像许愿", "许愿")
            and not any(
                re.fullmatch(
                    r"(?:\d+/\d+.*|(?:任务)?(?:已)?完成[!！]?)",
                    self._normalize_text(other.name),
                )
                and abs((other.y + other.height / 2) - (box.y + box.height / 2))
                <= max(box.height, other.height) * 0.5
                and -max(box.height, other.height) * 0.2
                <= other.x - box.x - box.width
                <= max(box.height, other.height) * 1.5
                for other in boxes
            )
        ]
        if len(prompts) != 1:
            return None, bool(prompts), text
        box = prompts[0]
        confidence = float(box.confidence)
        if confidence > 1.0:
            confidence /= 100.0
        if confidence < 0.85:
            return None, True, text
        return (round(box.x + box.width / 2), round(box.y + box.height / 2)), True, text

    def _observe_goddess_navigation(self, frame):
        try:
            observation = scan_navigation(
                frame, ocr=self.ocr, normalize=self._normalize_text,
                match=self._match, passes=self._passes,
                icon_specs=(SQUARE_DAILY_ICON_TEMPLATE, NEW_DAILY_ICON),
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            observation = NavigationObservation("unknown", f"识别异常：{exc}")
        self.info_set("广场每日导航", observation.state)
        self.info_set("广场导航文本 OCR", observation.text or "-")
        return observation

    def _wait_for_template(
        self,
        spec: TemplateSpec,
        timeout: float,
        name: str,
        interval: float = 0.35,
    ) -> bool:
        end_at = self._active_time(monotonic) + max(0.0, timeout)
        last_score = -1.0
        while self._active_time(monotonic) <= end_at:
            frame = self.capture_frame()
            result = self._match(frame, spec)
            last_score = result.score
            self.info_set(name, f"{result.score:.3f}")
            if self._passes(result, spec):
                return True
            self.sleep(interval)

        self.info_set(name, f"{last_score:.3f}")
        return False

    def _match(self, frame, spec: TemplateSpec) -> MatchResult:
        empty = MatchResult(-1.0, (0, 0), (0, 0))
        if self._active_time(monotonic) < self._match_pause_until:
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
            self._match_pause_until = self._active_time(monotonic) + 2.0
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
                threshold=float(self.config.get("广场 OCR 阈值", 0.2)),
                target_height=720,
                log=False,
                name=name,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as exc:
            self.info_set(f"{name} OCR 错误", str(exc))
            return []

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
    def _mf_point(x: int, y: int) -> tuple[int, int]:
        return (
            round(x * REFERENCE_WIDTH / HD720_REFERENCE_WIDTH),
            round(y * REFERENCE_HEIGHT / HD720_REFERENCE_HEIGHT),
        )

    @staticmethod
    def _mf_roi(x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
        left, top = SquareGoddessTask._mf_point(x, y)
        right, bottom = SquareGoddessTask._mf_point(x + width, y + height)
        return left, top, max(1, right - left), max(1, bottom - top)

    @staticmethod
    def _mf_offset_for_frame(
        x: int,
        y: int,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int]:
        return (
            round(x * frame_width / HD720_REFERENCE_WIDTH),
            round(y * frame_height / HD720_REFERENCE_HEIGHT),
        )

    @staticmethod
    def _matches_any(text: str, patterns: list[str]) -> bool:
        normalized = SquareGoddessTask._normalize_text(text)
        for pattern in patterns:
            normalized_pattern = SquareGoddessTask._normalize_text(pattern)
            if re.search(normalized_pattern, normalized, flags=re.IGNORECASE):
                return True
        return False

    _normalize_text = staticmethod(normalize_ocr_text)
    @staticmethod
    def _roi_frame(
        frame: np.ndarray,
        roi: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, np.ndarray]:
        return reference_roi_frame(frame, roi, (REFERENCE_WIDTH, REFERENCE_HEIGHT))

    @staticmethod
    def _crop_reference(frame, roi: tuple[int, int, int, int] | None):
        return reference_roi_frame(frame, roi, (REFERENCE_WIDTH, REFERENCE_HEIGHT))[2]

QUICK_SWITCH_TEMPLATE = TemplateSpec(
    name="quick_switch",
    file_name="image/green/QuickSwitchPlayIco.png",
    threshold_key="快速切换按钮阈值",
    default_threshold=0.88,
    relative_rois=QUICK_SWITCH_SEARCH_REGIONS,
    green_mask=True,
    scale_ratios=(0.95, 0.975, 1.0, 1.025, 1.05),
    min_pixel_score=0.85,
    minimum_safe_threshold=0.88,
    # 梦幻广场内的快捷切换按钮是白图标+深色圆底样式，与模板采样的浅色
    # 样式存在结构差异：1600x901 实机帧 zncc 最高 0.838（RPT-20260902-225925），
    # 0.85 门禁会确定性误拒；同帧误检位置 zncc 最高 0.43，0.78 仍有足够余量。
    min_zncc_score=0.78,
)

FANTASIA_SQUARE_TEMPLATE = TemplateSpec(
    name="fantasia_square",
    file_name="image/Mirror_FantasiaSquare_Ico.png",
    threshold_key="梦幻广场阈值",
    default_threshold=0.78,
    roi=SquareGoddessTask._mf_roi(656, 622, 77, 66),
)

# 卡带列表的卡面大小随客户端分辨率变化，模板没有实测基准，用较宽的缩放带覆盖。
SQUARE_CARTRIDGE_TEMPLATE = TemplateSpec(
    name="square_cartridge",
    file_name="Q_square.png",
    threshold_key="广场卡带阈值",
    default_threshold=0.82,
    relative_roi=(0.0, 0.12, 0.62, 0.98),
    scale_ratios=(
        0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10,
        1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65,
        1.70, 1.75,
    ),
    min_pixel_score=0.78,
)

SQUARE_NOTICE_TEMPLATE = TemplateSpec(
    name="square_notice",
    file_name="image/green/tanhaoGE.png",
    threshold_key="广场感叹号阈值",
    default_threshold=0.72,
    roi=(1376, 862, 66, 51),
    green_mask=True,
    scale_ratios=(0.90, 0.925, 0.95, 0.975, 1.0),
    min_pixel_score=0.72,
    candidate_center_roi=SQUARE_NOTICE_CANDIDATE_CENTER_ROI,
)

SQUARE_DAILY_ICON_TEMPLATE = TemplateSpec(
    name="square_daily_icon",
    file_name="image/Square_DailyIco.png",
    threshold_key="广场每日导航阈值",
    default_threshold=0.76,
    min_pixel_score=0.72,
)
