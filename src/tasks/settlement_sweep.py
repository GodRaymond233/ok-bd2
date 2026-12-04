"""Collect the two reward rows in the daily settlement list."""

from time import monotonic

import numpy as np

from src.tasks.challenge_page import return_from_challenge
from src.tasks.daily_settlement_vision import SettlementScreen
from src.tasks.mission_rewards import reward_popup


def _row_button(view, name, action):
    _, title = view.find(r".{0,2}" + name + r".{0,2}", (.12, .10, .38, .89))
    if title is None:
        return None
    _, point = view.find(f"{action}|完成", (.89, title[1] - .012, .95, title[1] + .064))
    if point is None:
        return None
    x, y = point
    # The light button fill extends beside the lettering on an enabled row.
    h, w = view.frame.shape[:2]
    fill = view.frame[round((y - .008) * h):round((y + .008) * h),
                      round((x - .018) * w):round((x - .012) * w), :3]
    brightness = float(np.median(fill)) if fill.size else None
    if brightness is None or 105 < brightness < 155:
        return None
    return point, brightness >= 155


def sweep_reward_rows(task):
    """True on verified sweep, None for legacy fallback, False on uncertain claim."""
    def read():
        frame, boxes = task._read_reward_frame()
        return SettlementScreen(frame, boxes)

    if not task.prepare_home("每日结算扫尾入口"):
        return None
    view = read()
    if not task._frame_confirms_home(view.frame, "每日结算扫尾入口复核"):
        return None
    _, entry = view.find(r".{0,2}每日结算", (0, .10, .30, .50))
    if entry is None:
        return None
    task.operate_click(*entry, name="每日结算扫尾", after_sleep=.6)
    pending = None
    dismissed = False
    completed = set()
    deadline = monotonic() + 40
    while monotonic() < deadline:
        view = read()
        dismiss = reward_popup(view.frame, view.boxes)
        if pending and dismiss and not dismissed:
            task.operate_click(*dismiss, name="关闭扫尾奖励", after_sleep=.6)
            dismissed = True
            continue
        if view.paid:
            return False
        if not view.settlement_page or dismiss:
            task.sleep(.4)
            continue
        scroll = True
        for name, action in (("玩法奖励", "结算"), ("任务奖励", "领取")):
            if name in completed or (pending and pending != name):
                continue
            button = _row_button(view, name, action)
            if button is None:
                continue
            point, enabled = button
            if not enabled:
                completed.add(name)
                pending = None
            elif pending is None:
                pending = name
                dismissed = False
                task.operate_click(*point, name=name, after_sleep=.65)
            scroll = False
            break
        if len(completed) == 2:
            return bool(return_from_challenge(task))
        if scroll:
            if view.contains("助手工作情况") and not pending:
                break
            task.scroll_client((.60, .64), -4, count=2, after_sleep=.5)
        else:
            task.sleep(.35)
    if pending or not return_from_challenge(task):
        return False
    return None
