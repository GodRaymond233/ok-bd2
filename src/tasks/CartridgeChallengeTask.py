"""Mouse navigation shared by the independent cartridge challenges."""

from time import monotonic

import cv2

from src.tasks.HomeRewardTasks import HomePageTask
from src.tasks.PVPTask import QUICK_PACK_TEMPLATE
from src.utils.cartridge_quick_switch import (
    BATTLE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION,
    BATTLE_GAMEPLAY_CATEGORY_LABEL,
    BATTLE_GAMEPLAY_CATEGORY_POINT,
    GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO,
    QUICK_SWITCH_PAGE_LABELS,
    category_highlight_ratio,
)

BATTLE_CATEGORY_FALLBACK_RETRY = 6


def red_silhouette(frame):
    blue, green, red = cv2.split(frame[:, :, :3])
    contrast = cv2.subtract(red, cv2.max(blue, green))
    return cv2.bitwise_and(cv2.inRange(red, 151, 255), cv2.inRange(contrast, 66, 255))


class CartridgeChallengeTask(HomePageTask):
    waits_for_login = True

    @staticmethod
    def _on_quick_switch(labels):
        texts = " ".join(text for text, _x, _y, _ in labels)
        hits = sum(1 for label in QUICK_SWITCH_PAGE_LABELS if label in texts)
        return hits >= 2 or BATTLE_GAMEPLAY_CATEGORY_LABEL in texts

    def _click_quick_switch_button(self, arrived, timeout=12.0):
        def _locate_and_click():
            deadline = monotonic() + timeout
            while monotonic() < deadline:
                frame, labels = self._read()
                if arrived(frame, labels) or self._on_quick_switch(labels):
                    return True
                match = self._match(frame, QUICK_PACK_TEMPLATE)
                if self._passes(match, QUICK_PACK_TEMPLATE):
                    height, width = frame.shape[:2]
                    x, y = match.center
                    self.operate_click(x / width, y / height, after_sleep=0.0)
                    return True
                self.sleep(.35)
            return False

        return bool(self.click_relocating_unsent(_locate_and_click))

    def _confirm_quick_switch_or_arrived(self, arrived, timeout=10.0):
        self.sleep(.8)
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            frame, labels = self._read()
            if arrived(frame, labels) or self._on_quick_switch(labels):
                return True
            self.sleep(.4)
        return False

    def _card_center(self, frame, card):
        cover = self._match(frame, card)
        if not self._passes(cover, card):
            return None
        height, width = frame.shape[:2]
        x, y = cover.center
        return x / width, y / height

    def _select_battle_category(self, frame, labels):
        if frame is not None and (
            category_highlight_ratio(frame, BATTLE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION)
            >= GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO
        ):
            return frame, labels
        self.info_set("状态", "切换到战斗玩法游戏卡带")
        self.operate_click(*BATTLE_GAMEPLAY_CATEGORY_POINT, after_sleep=.5)
        for _ in range(BATTLE_CATEGORY_FALLBACK_RETRY):
            frame, labels = self._read()
            if (
                frame is None
                or category_highlight_ratio(frame, BATTLE_GAMEPLAY_CATEGORY_HIGHLIGHT_REGION)
                >= GAMEPLAY_CATEGORY_HIGHLIGHT_MIN_RATIO
            ):
                return frame, labels
            self.sleep(.35)
        return frame, labels

    def _enter_cartridge(self, frame, labels, card, arrived):
        if not self._on_quick_switch(labels):
            opened = self.open_cartridge_quick_switcher(
                ensure_home=lambda: self.prepare_home(self.name),
                click_quick_switch=lambda: self._click_quick_switch_button(arrived),
                confirm_quick_switch_page=lambda: self._confirm_quick_switch_or_arrived(arrived),
                entry_ready=lambda: arrived(*self._read()),
            )
            if not opened:
                return None
            frame, labels = self._read()
            if arrived(frame, labels):
                return frame, labels
        if not self._on_quick_switch(labels):
            return None
        frame, labels = self._select_battle_category(frame, labels)
        for _ in range(6):
            if not self._on_quick_switch(labels):
                return None
            first = self._card_center(frame, card)
            if first is None:
                self.sleep(.35)
                frame, labels = self._read()
                continue
            self.sleep(.35)
            frame, labels = self._read()
            if not self._on_quick_switch(labels):
                return None
            second = self._card_center(frame, card)
            if second is not None and max(abs(a - b) for a, b in zip(first, second)) <= .008:
                self.info_set("状态", "载入目标卡带")
                self.operate_click(*second, after_sleep=.5)
                return self._wait_cartridge(arrived)
        return None

    def _wait_cartridge(self, arrived):
        deadline = monotonic() + 25
        while monotonic() < deadline:
            frame, labels = self._read()
            if arrived(frame, labels):
                return frame, labels
            self.sleep(.5)
        return None
