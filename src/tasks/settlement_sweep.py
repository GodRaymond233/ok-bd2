"""Collect the two reward rows in the daily settlement list."""

from time import monotonic

import numpy as np

from src.tasks.challenge_page import return_from_challenge
from src.tasks.daily_settlement_vision import SettlementScreen
from src.tasks.mission_rewards import reward_popup


def _row_button(task, view, title, action):
    y = title[1]
    bounds = (.89, y - .012, .95, y + .064)
    pattern = f"{action}|完成"
    _, point = view.find(pattern, bounds)
    if point is None and not any(text in (action, "完成") for text, _, _ in view.labels_in(bounds)):
        # Small grey lettering can disappear in the full-page OCR.
        boxes = task.ocr(
            frame=view.frame, x=.886, y=y - .022, to_x=.956, to_y=y + .078,
            target_height=2 * view.height, threshold=float(task.config.get("奖励 OCR 阈值", .55)),
            log=False, name="结算奖励行按钮",
        )
        _, point = SettlementScreen(view.frame, boxes).find(pattern, bounds)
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
    """True for verified missions, None for a missing entry/row, False on uncertainty."""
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
    awaiting_popup = False
    mission_seen = False
    completed = set()
    deadline = monotonic() + 40
    extra_search_until = deadline
    while monotonic() < deadline:
        view = read()
        dismiss = reward_popup(view.frame, view.boxes)
        if dismiss is None and not view.paid:
            dismiss = view.reward_dismiss
        if awaiting_popup and dismiss:
            task.operate_click(*dismiss, name="关闭扫尾奖励", after_sleep=.6)
            awaiting_popup = False
            continue
        if view.paid:
            return False
        if not view.settlement_page or dismiss:
            task.sleep(.4)
            continue
        scroll = True
        for name, title_pattern, action in (
            ("任务奖励", "任务奖励", "领取"),
            ("玩法奖励", "(?:游戏内容奖励|玩法奖励|内容奖励)", "结算"),
        ):
            if name in completed:
                continue
            _, title = view.find(f".{{0,2}}{title_pattern}.{{0,2}}", (.12, .10, .38, .89))
            if title is None:
                continue
            if name == "任务奖励":
                mission_seen = True
            button = _row_button(task, view, title, action)
            if button is None:
                continue
            point, enabled = button
            if not enabled:
                completed.add(name)
                if pending == name:
                    pending = None
                if name == "任务奖励":
                    task.info_set("任务奖励", "每日、每周当前可领取奖励已领完")
                    extra_search_until = monotonic() + 5
                else:
                    task.info_set("玩法奖励", "当前可领取奖励已领完")
            elif pending is None:
                pending = name
                awaiting_popup = True
                task.operate_click(*point, name=name, after_sleep=.65)
            elif pending != name:
                continue
            scroll = False
            break
        if len(completed) == 2:
            break
        if scroll and not pending:
            if view.contains("助手工作情况") or monotonic() >= extra_search_until:
                break
            task.scroll_client((.60, .64), -4, count=2, after_sleep=.5)
        else:
            task.sleep(.35)
    if "玩法奖励" not in completed:
        task.info_set("玩法奖励", "领取结果未确认" if pending == "玩法奖励" else "本次未确认")
    mission_done = "任务奖励" in completed
    if not mission_done and (mission_seen or pending):
        return False
    if not return_from_challenge(task):
        return False
    return True if mission_done else None
