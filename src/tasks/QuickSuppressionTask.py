from time import monotonic

from src.icons import TaskIcon as FluentIcon
from src.tasks.BaseBD2Task import BaseBD2Task
from src.tasks.task_vision_mixin import LOADING_TEMPLATE, TaskVisionMixin
from src.utils.calibration import FHD_1080

REFERENCE_WIDTH = FHD_1080.width

# All interaction positions are ratios derived from the supplied 1920x1080 points.
SUPPRESSION_POINTS = {
    "4号位": (0.875, 0.6851851851851852),
    "5号位": (0.9333333333333333, 0.7324074074074074),
}
NEW_CARTRIDGE_NOTICE = "立刻前往探索告示板"


class QuickSuppressionTask(TaskVisionMixin, BaseBD2Task):
    ocr_threshold_key = "压制 OCR 阈值"
    ocr_error_key = "卡带确认 OCR 错误"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "刷压制等级"
        self.description = "在第一章战斗地图中开始，同时要求第二章也处于战斗地图中"
        self.icon = FluentIcon.SYNC
        self.group_name = "自动刷级"
        self.group_icon = FluentIcon.SYNC
        self.visible = True
        self._init_vision_state()
        self.default_config.update(
            {
                "启用": True,
                "刷几号位": "4号位",
                "加载页面阈值": 0.72,
                "压制 OCR 阈值": 0.2,
                "loading 出现等待秒数": 10.0,
                "loading 消失等待秒数": 45.0,
                "loading 识别间隔秒数": 0.5,
            }
        )
        self.config_description.update(
            {
                "刷几号位": "选择循环开启4号位或5号位压制，默认4号位。",
                "加载页面阈值": "UI_loading_black.png 的最低匹配可信度。",
                "压制 OCR 阈值": "确认新卡带提示文字时使用的最低可信度。",
                "loading 出现等待秒数": "点击章节后等待加载画面出现的最长时间。",
                "loading 消失等待秒数": "加载画面出现后等待其消失的最长时间。",
                "loading 识别间隔秒数": "连续识别加载画面的时间间隔。",
            }
        )
        self.config_type.update(
            {
                "刷几号位": {
                    "type": "drop_down",
                    "options": ["4号位", "5号位"],
                },
                "加载页面阈值": {"min": 0.5, "max": 0.95, "step": 0.01},
                "压制 OCR 阈值": {"min": 0.05, "max": 0.95, "step": 0.01},
                "loading 出现等待秒数": {"min": 2.0, "max": 60.0, "step": 1.0},
                "loading 消失等待秒数": {"min": 10.0, "max": 120.0, "step": 1.0},
                "loading 识别间隔秒数": {"min": 0.1, "max": 2.0, "step": 0.1},
            }
        )

    def run(self):
        if not bool(self.config.get("启用", True)):
            self.info_set("状态", "刷压制等级已禁用。")
            self.log_info("刷压制等级已禁用。")
            return True

        slot = str(self.config.get("刷几号位", "4号位"))
        if slot not in SUPPRESSION_POINTS:
            slot = "4号位"
            self.log_warning("刷几号位配置无效，已改用4号位。")

        self.info_set("刷几号位", slot)
        self.info_set("完成循环数", 0)
        self.info_set("状态", "刷压制等级运行中。")
        self.log_info(f"刷压制等级：启动{slot}循环。")
        self.sleep(1.0)

        completed_cycles = 0
        while True:
            if self._task_stop_requested():
                self.info_set("状态", "刷压制等级已停止。")
                return False
            if not self._run_cycle(slot):
                self.info_set("状态", "刷压制等级确认失败，任务结束。")
                return False
            completed_cycles += 1
            self.info_set("完成循环数", completed_cycles)
            self.log_info(f"刷压制等级：已完成 {completed_cycles} 个循环。")

    def _run_cycle(self, slot: str) -> bool:
        suppression_point = SUPPRESSION_POINTS[slot]

        self.info_set("当前阶段", f"开启{slot}压制并切换第二章")
        self.operate_click(*suppression_point, after_sleep=2.0)
        if not self._switch_chapter("第二章", 2):
            return False

        self.info_set("当前阶段", f"开启{slot}压制并切换第一章")
        self.operate_click(*suppression_point, after_sleep=2.0)
        return self._switch_chapter("第一章", 1)

    def _switch_chapter(self, chapter_name: str, number: int) -> bool:
        from src.tasks.map_trade.navigator import Navigator

        navigator = Navigator(self, self._shared_vision())
        if not navigator.click_chapter_from_sandbox(number):
            return False

        if not self._wait_for_loading_cycle(chapter_name):
            return False

        self.sleep(2.0)
        frame = self.capture_frame()
        text = self._ocr_text(frame, name=f"刷压制等级_{chapter_name}")
        self.info_set("卡带确认 OCR", text or "-")
        if self._contains_notice(text):
            self.log_info(f"刷压制等级：已确认进入{chapter_name}新卡带。")
            return True

        self.log_info(f"刷压制等级：{chapter_name}未识别到“{NEW_CARTRIDGE_NOTICE}”。")
        return False

    def _wait_for_loading_cycle(self, chapter_name: str) -> bool:
        interval = max(0.1, float(self.config.get("loading 识别间隔秒数", 0.5)))
        appear_end = monotonic() + float(self.config.get("loading 出现等待秒数", 10.0))
        while monotonic() <= appear_end:
            result = self._match(self.capture_frame(), LOADING_TEMPLATE)
            self.info_set("loading 出现", f"{result.score:.3f}")
            if self._passes(result, LOADING_TEMPLATE):
                break
            self.sleep(interval)
        else:
            self.log_info(f"刷压制等级：切换{chapter_name}时未检测到加载画面。")
            return False

        disappear_end = monotonic() + float(self.config.get("loading 消失等待秒数", 45.0))
        while monotonic() <= disappear_end:
            result = self._match(self.capture_frame(), LOADING_TEMPLATE)
            self.info_set("loading 消失", f"{result.score:.3f}")
            if not self._passes(result, LOADING_TEMPLATE):
                return True
            self.sleep(interval)

        self.log_info(f"刷压制等级：切换{chapter_name}后加载画面未在限定时间内消失。")
        return False

    @staticmethod
    def _contains_notice(text: str) -> bool:
        normalized_text = "".join(str(text).split())
        normalized_notice = "".join(NEW_CARTRIDGE_NOTICE.split())
        return normalized_notice in normalized_text
