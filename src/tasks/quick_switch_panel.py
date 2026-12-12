from time import monotonic

from src.interaction.BD2Interaction import retry_unsent_step
from src.utils.cartridge_quick_switch import (
    FIXED_CARTRIDGE_SLOT_PRE_CLICK_DELAY_SECONDS,
    GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO,
    KNOWN_TAB_ORDER,
    PANEL_REGION,
    read_layout,
)


class QuickSwitchPanel:
    def __init__(self, task, vision):
        self.task = task
        self.vision = vision
        self.absent = None

    def observe(self, frame, label=None):
        if frame is None:
            return None
        if label:
            from src.tasks.map_trade.vision import Vision

            geometry = Vision.evaluate_frame_geometry(frame)
            if not geometry.accepted:
                h, w = frame.shape[:2]
                if (label != "剧情游戏卡" or w < 1280 or h < 720
                        or abs(geometry.aspect_ratio / (16 / 9) - 1) > 0.03
                        or geometry.content_rect != (0, 0, w, h)):
                    return None
        boxes = self.vision.ocr_boxes(frame, "卡带页签", relative_roi=PANEL_REGION)
        layout = read_layout(frame, boxes, self.vision.simplify)
        if not layout or not label or label in layout.tabs:
            return layout
        height, width = frame.shape[:2]
        index = KNOWN_TAB_ORDER.index(label)
        # Weekly rewards and event cartridges are optional. Check all plausible
        # lattice positions, accepting only a unique matching label on the row.
        nearest = min(layout.tabs, key=lambda key: abs(KNOWN_TAB_ORDER.index(key) - index))
        distance = index - KNOWN_TAB_ORDER.index(nearest)
        center = layout.tabs[nearest].center[0] / width + distance * layout.pitch
        roi = (max(0.0, center - 1.5 * layout.pitch), layout.row.offset(-30),
               min(1.0, center + 1.5 * layout.pitch), layout.row.offset(30))
        if roi[0] >= roi[2]:
            return layout
        for scale in (1.0, 2.0):
            extra = self.vision.ocr_boxes(frame, "卡带缺词复核", relative_roi=roi,
                                          target_height=0, ocr_scale=scale)
            matches = [b for b in extra if self.vision.simplify(str(b.name)).strip() == label
                       and roi[0] <= (b.x + b.width / 2) / width <= roi[2]
                       and roi[1] <= (b.y + b.height / 2) / height <= roi[3]]
            if matches:
                return read_layout(frame, [*boxes, *matches], self.vision.simplify)
        return layout

    def _now(self):
        return self.task._active_time(monotonic)

    def wait_page(self, timeout):
        end = self._now() + timeout
        while True:
            layout = self.observe(self.vision.capture())
            if layout and layout.selected:
                return layout
            if self._now() >= end:
                return None
            self.task.sleep(0.35)

    def confirms(self, layout, label):
        threshold = float(self.task.config.get(
            "玩法类别高亮像素比例", GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO,
        ))
        if label in ("战斗玩法游戏卡带", "生活玩法游戏卡带"):
            tab = layout.tabs.get(label) if layout else None
            self.task.info_set(f"{label} OCR", label if tab else "-")
            self.task.info_set(f"{label[:2]}玩法类别高亮", f"{tab.highlight:.3f}" if tab else "-")
        return bool(layout and layout.confirms(label, threshold))

    def select(self, label, timeout=3.0):
        self.absent = None
        missing_since = None
        clicks = 0
        next_click = 0
        end = self._now() + timeout

        def locate():
            nonlocal clicks, next_click, missing_since
            frame = self.vision.capture()
            layout = self.observe(frame, label)
            if self.confirms(layout, label):
                return True
            if layout and layout.selected and label not in layout.tabs:
                core = set(KNOWN_TAB_ORDER) - {"每周奖励", "活动游戏卡"}
                if core <= layout.tabs.keys():
                    if missing_since is None:
                        missing_since = self._now()
                    elif self._now() - missing_since >= 0.5:
                        self.absent = label
                        return False
                    return None
            missing_since = None
            if layout and layout.selected and label in layout.tabs and clicks < 2:
                if self._now() >= next_click:
                    self.task._sleep_after_recognition()
                    frame = self.vision.capture()
                    layout = self.observe(frame, label)
                    if self.confirms(layout, label):
                        return True
                    if layout and layout.selected and label in layout.tabs:
                        self.vision.click_client(layout.tabs[label].center, frame.shape)
                        clicks += 1
                        next_click = self._now() + 0.6
            return None

        while True:
            result = retry_unsent_step(self.task, locate)
            if result is not None:
                return result
            if self._now() >= end:
                return False
            self.task.sleep(0.25)

    def fixed_slot(self, label, number, *, before_click=None):
        self.task.sleep(FIXED_CARTRIDGE_SLOT_PRE_CLICK_DELAY_SECONDS)

        def locate():
            frame = self.vision.capture()
            layout = self.observe(frame, label)
            if not self.confirms(layout, label):
                return False
            if layout.pinned_slots:
                self.task.log_info("该类别有置顶卡带，固定槽位不可信，请取消置顶后重试")
                return False
            height, width = frame.shape[:2]
            x, y = layout.row.slot(number)
            if before_click is not None:
                before_click(frame, layout)
            self.vision.click_client((round(x * width), round(y * height)), frame.shape)
            return True

        return retry_unsent_step(self.task, locate)
