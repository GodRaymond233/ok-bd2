"""Capture distinct item strips on a confirmed daily settlement reward screen."""

from time import time_ns

import cv2
from ok.task.exceptions import FinishedException, TaskDisabledException


def _item_pixels(frame):
    h, w = frame.shape[:2]
    strip = cv2.resize(frame[round(0.475 * h) : round(0.547 * h), :, :3], (640, 32))
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    backdrop = cv2.inRange(hsv, (94, 95, 50), (115, 255, 255))
    strip[backdrop > 0] = 0
    return strip


def capture_reward_pages(task, view, read):
    """Save the current page, then drag the observed 16-slot strip if more items exist."""
    if view.paid or not view.reward_dismiss:
        return view
    match, _ = view.find(r"获得(\d+)种", (0.35, 0.30, 0.65, 0.40))
    kinds = int(match[1]) if match else 0
    stamp = time_ns()
    task.save_frame(f"每日结算_奖励_{stamp}_1", view.frame)
    previous = _item_pixels(view.frame)
    for page in range(2, min(8, 1 + max(0, kinds - 16 + 11) // 12) + 1):
        h, w = view.frame.shape[:2]
        try:
            task.drag_client(
                (round(0.88 * w), round(0.51 * h)),
                (round(0.12 * w), round(0.51 * h)),
                duration=0.65,
                after_sleep=0.6,
            )
        except (TaskDisabledException, FinishedException):
            raise
        except Exception as error:
            if getattr(error, "input_not_dispatched", False) is not True:
                raise
            task.info_set("每日结算奖励截图", "翻页未发送，保留已截奖励页")
            break
        view = read()
        if view.paid or not view.reward_dismiss:
            break
        current = _item_pixels(view.frame)
        if (cv2.absdiff(previous, current).max(axis=2) > 34).mean() < 0.08:
            break
        task.save_frame(f"每日结算_奖励_{stamp}_{page}", view.frame)
        previous = current
    return view
