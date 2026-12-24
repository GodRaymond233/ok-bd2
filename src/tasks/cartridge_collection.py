"""Recognize the game cartridge collection and enter Fantasia Square from its shelf."""

import re
from functools import lru_cache
from pathlib import Path
from time import monotonic

from src.tasks.pvp_background import stop_auto_battle_cancel_point
from src.utils.calibration import FHD_1080
from src.utils.cartridge_quick_switch import QUICK_SWITCH_SEARCH_REGIONS
from src.utils.home_confirmation import home_popup_kind
from src.utils.image_utils import (
    independent_match_candidates,
    read_template_image,
    resize_template,
    template_match_response,
    to_gray,
)
from src.utils.ocr_utils import normalize_ocr_text
from src.utils.vision_models import TemplateSpec

HOME_COLLECTION_ENTRY = (.881, .908)
COLLECTION_SCROLL_POINT = (.52, .55)
SCROLL_STEPS = (0, 3, 3, -3, -3, -3, -3)
SHELF_ART = (Path(__file__).resolve().parents[2] / "recognition-assets/template-assets"
             / "fantasia_square_shelf.png")
SHELF_ROW = re.compile(
    r"(?:(?:故事|角色)游戏卡|(?:战斗|生活)玩法游戏卡带)\d+/?\d+|可体验.*的游戏卡")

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

# 1280x720 参考框 (656, 622, 77, 66) 等比例映射至 1920x1080 参考系。
FANTASIA_SQUARE_TEMPLATE = TemplateSpec(
    name="fantasia_square",
    file_name="image/Mirror_FantasiaSquare_Ico.png",
    threshold_key="梦幻广场阈值",
    default_threshold=0.78,
    roi=(984, 933, 116, 99),
)


class CollectionRouteUnconfirmed(Exception):
    pass


def collection_title(labels):
    return next((box for text, x, y, box in labels
                 if normalize_ocr_text(text, alnum_only=True) == "游戏卡珍藏集"
                 and .07 < x < .37 and y < .10), None)


def _overlay(frame, labels):
    boxes = [b for _, _, _, b in labels]
    state, cancel = stop_auto_battle_cancel_point(boxes, frame.shape[1], frame.shape[0])
    if state == "absent" and home_popup_kind("".join(t for t, *_ in labels)) == "反复战斗结果":
        state = "report"
    return state, cancel


def is_cartridge_collection(frame, labels, panel_layout):
    return bool(frame is not None and panel_layout is None and collection_title(labels)
                and any(SHELF_ROW.search(t) for t, *_ in labels)
                and _overlay(frame, labels)[0] == "absent")


def collection_labels(task, frame):
    h, w = frame.shape[:2]
    boxes = task._shared_vision().ocr_boxes(frame, "游戏卡珍藏集", target_height=720,
                                           raise_on_error=True)
    return [(normalize_ocr_text(b.name), (b.x + b.width / 2) / w, (b.y + b.height / 2) / h, b)
            for b in boxes if b.width > 0 and b.height > 0]


def on_shelf(task, frame, labels):
    return bool(collection_title(labels) and is_cartridge_collection(
        frame, labels, task.quick_switch_panel().observe(frame)))


@lru_cache(maxsize=1)
def _cover_art():
    art = read_template_image(SHELF_ART)
    if art is None:
        raise RuntimeError("奇幻广场木架封面模板缺失")
    return to_gray(art)


def square_cover_point(frame, labels):
    h, w = frame.shape[:2]
    life = [(y, b.x / w) for t, _, y, b in labels if re.match(r"生活玩法游戏卡带\d", t)]
    combat = [y for t, _, y, _ in labels if re.match(r"战斗玩法游戏卡带\d", t)]
    if len(life) != 1 or len(combat) != 1:
        return None
    search = to_gray(frame)
    art = resize_template(_cover_art(), h / FHD_1080.height)
    response = template_match_response(search, art)
    hits = independent_match_candidates(response, search, art, None,
                                        template_threshold=.80, max_matches=2)
    if (not hits or hits[0].zncc_score < .90
            or (len(hits) > 1 and hits[0].score - hits[1].score < .10)):
        return None
    x, y = hits[0].location
    ah, aw = art.shape[:2]
    cx, cy = (x + aw / 2) / w, (y + ah / 2) / h
    row_y, row_left = life[0]
    if not (.07 <= cy - row_y <= .15 and cy - combat[0] >= .24 and abs(cx - row_left - .20) <= .03):
        return None
    for text, _, _, box in labels:
        if (re.search(r"战斗中|season", text)
                and box.x < x + aw * 1.15 and box.x + box.width > x - aw * .15
                and box.y < y + ah * 1.15 and box.y + box.height > y - ah * .15):
            return None
    return (x + aw * .4) / w, (y + ah * .6) / h


class CollectionRoute:
    def __init__(self, task):
        self.task = task
        self.vision = task._shared_vision()
        self.interrupted = False

    def _read(self):
        frame = self.task.capture_frame()
        labels = collection_labels(self.task, frame)
        state, cancel = _overlay(frame, labels)
        if state != "absent":
            self.interrupted = True
            if cancel:
                self.task.operate_click(*cancel, name="取消停止后台战斗", require_fresh_target=True,
                                        after_sleep=.5)
        return frame, labels

    def _stable_square(self, *, click_switch=False):
        deadline = monotonic() + (5 if click_switch else 30)
        previous = None
        while monotonic() < deadline:
            frame, labels = self._read()
            if self.interrupted:
                return False
            square = self.vision.match(frame, FANTASIA_SQUARE_TEMPLATE)
            point = None
            if labels and self.vision.passes(square, FANTASIA_SQUARE_TEMPLATE):
                target = square
                if click_switch:
                    target = self.vision.match(frame, QUICK_SWITCH_TEMPLATE)
                if not click_switch or self.vision.passes(target, QUICK_SWITCH_TEMPLATE):
                    x, y = target.center
                    point = x / frame.shape[1], y / frame.shape[0]
            if point and previous and max(abs(a-b) for a, b in zip(point, previous)) <= .008:
                return not click_switch or self.task.operate_click(
                    *point, name="奇幻广场快速切换", after_sleep=.5, require_fresh_target=True,
                ) is not False
            previous = point
            self.task.sleep(.35)
        return False

    def enter_square(self):
        task = self.task
        frame, _ = self._read()
        if self.interrupted:
            return False

        def open_collection():
            nonlocal frame
            if frame is None:
                # 恢复输入只复核主页，避免把取消停止战斗也纳入入口重试。
                frame = task.capture_frame()
                if _overlay(frame, collection_labels(task, frame))[0] != "absent":
                    return False
            if not task._frame_confirms_home(frame, "珍藏集入口"):
                return False
            frame = None
            task.info_set("当前阶段", "经游戏卡珍藏集进入奇幻广场")
            return task.operate_click(*HOME_COLLECTION_ENTRY, name="打开游戏卡珍藏集",
                                      require_fresh_target=True, after_sleep=.5)

        if task.click_relocating_unsent(open_collection) is False:
            return False
        deadline = monotonic() + 10
        while monotonic() < deadline:
            frame, labels = self._read()
            if self.interrupted:
                return False
            if on_shelf(task, frame, labels):
                break
            task.sleep(.4)
        else:
            return False
        for scroll in SCROLL_STEPS:
            if scroll:
                task.scroll_client(COLLECTION_SCROLL_POINT, scroll, count=1, after_sleep=.7)
                frame, labels = self._read()
                if self.interrupted or not on_shelf(task, frame, labels):
                    return False
            first = square_cover_point(frame, labels)
            if first is None:
                continue
            task.sleep(.35)
            frame, labels = self._read()
            if self.interrupted or not on_shelf(task, frame, labels):
                return False
            point = square_cover_point(frame, labels)
            if point and max(abs(a-b) for a, b in zip(point, first)) <= .008:
                if task.operate_click(*point, name="木架奇幻广场", require_fresh_target=True,
                                      after_sleep=.5) is False:
                    return False
                return self._stable_square()
        return False

    def click_switch(self):
        return not self.interrupted and self._stable_square(click_switch=True)

    def exit_home(self):
        task = self.task
        frame = task.capture_frame()
        labels = collection_labels(task, frame)
        if task._frame_confirms_home(frame, "珍藏集返回主页"):
            return True
        if not on_shelf(task, frame, labels) and _overlay(frame, labels)[0] != "report":
            return False

        def back(frame):
            labels = collection_labels(task, frame)
            if on_shelf(task, frame, labels):
                title = collection_title(labels)
                if abs(title.x / frame.shape[1] - .125) <= .02:
                    return task.operate_click(
                        .0895, .0463, name="退出游戏卡珍藏集", after_sleep=.5,
                        require_fresh_target=True) is not False
            return False

        return task.prepare_home("珍藏集返回主页", recover=False, exit_scene=back,
                                 max_clicks=2, retry_interval=1.5)
