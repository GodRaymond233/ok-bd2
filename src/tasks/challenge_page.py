"""Navigate from the lobby to a named row on the 挑战玩法 page."""

from dataclasses import dataclass
from time import monotonic

from src.tasks.daily_settlement_vision import TITLE_ROI, SettlementScreen

CHALLENGE_TITLE = "x?挑战玩法"


@dataclass(frozen=True)
class ChallengeRow:
    balance: int
    capacity: int
    go_point: tuple[float, float]


def read_screen(task, frame):
    boxes = task.ocr(frame=frame, threshold=0.2, target_height=1080, log=False, name="挑战玩法")
    return SettlementScreen(frame, boxes)


def challenge_row(view, name):
    if not view.find(CHALLENGE_TITLE, TITLE_ROI)[1]:
        return None
    title, capacity = {
        "镜中之战": ("镜中之战", 40),
        "救赎之塔": (r"恶魔城[·・. ]?救赎之塔", 10),
    }[name]
    _, label = view.find(title, (0.13, 0.08, 0.38, 0.93))
    if not label:
        return None
    y = label[1]
    match, _ = view.find(
        rf"(\d{{1,2}})/{capacity}(?:[|丨]?\+[\d.,]+[KkMm]?)?", (0.72, y - 0.02, 0.84, y + 0.045)
    )
    _, go = view.find("立刻前往", (0.84, y - 0.02, 0.95, y + 0.045))
    if match and go and int(match[1]) <= capacity:
        return ChallengeRow(int(match[1]), capacity, go)
    return None


def open_challenge_row(task, name) -> ChallengeRow | None:
    """Leave the named, twice-confirmed row on screen for the caller."""
    if not task.prepare_home("挑战玩法入口"):
        return None
    frame = task.capture_frame()
    if not task._frame_confirms_home(frame, "挑战玩法入口"):
        return None
    _, entry = read_screen(task, frame).find("每日结算", (0.04, 0.15, 0.28, 0.30))
    if not entry or task.operate_click(*entry, after_sleep=0.5) is False:
        return None
    tab_clicked = False
    previous = None
    deadline = monotonic() + 12
    while monotonic() < deadline:
        view = read_screen(task, task.capture_frame())
        row = challenge_row(view, name)
        if row and previous and row.balance == previous.balance:
            return row
        previous = row
        if not tab_clicked and view.find("每日结算", TITLE_ROI)[1] and view.settlement_page:
            # Second tab is the crossed-swords icon in the user's settlement capture.
            if task.operate_click(0.09, 0.23, after_sleep=0.5) is False:
                return None
            tab_clicked = True
        else:
            task.sleep(0.35)
    return None


def return_from_challenge(task):
    def leave(frame):
        view = read_screen(task, frame)
        if view.find(f"{CHALLENGE_TITLE}|每日结算", TITLE_ROI)[1]:
            return task.operate_click(0.09, 0.046, after_sleep=0.5) is not False
        return False

    return task.prepare_home("挑战玩法返回主页", exit_scene=leave)
