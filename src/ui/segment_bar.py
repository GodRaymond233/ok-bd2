from ok.ui.qt.kit import theme
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QPainter
from PySide6.QtWidgets import QHBoxLayout, QWidget

from src.tasks.BaseBD2Task import task_info_snapshot
from src.tasks.DailyBatchTask import DAILY_BATCH_CHILDREN
from src.tasks.run_history import task_day_start_ts


def daily_states(summary, current, batch):
    active = task_info_snapshot(current).get("当前子任务") if current else None
    if current is not None and current is not batch and not active:
        active = getattr(current, "name", None)
    batch_started = getattr(batch, "start_time", 0) or 0
    states = {}
    for item in summary["items"]:
        key = item["key"]
        anchor = task_day_start_ts(item["name"])
        last = item["last"] or {}
        today = last.get("finished", 0) >= anchor
        substeps = {
            name: step
            for step in item.get("substeps") or ()
            for name in (step.get("label"), step.get("task_name"))
            if name
        }
        step = substeps.get(active)
        if active in (key, item["name"]) or step:
            detail = step["label"] if step and step["id"] == "follow_up" else ""
            state = "执行中", "accent", detail
        elif not item["enabled"]:
            state = "未参与", "neutral", ""
        elif today and not last["ok"] and not last.get("skipped"):
            state = "失败", "danger", last["status"] or "任务未完成"
        elif item.get("background_pvp"):
            state = "待核验", "warning", item["background_pvp"]
        elif item["done"]:
            state = "已完成", "success", ""
        elif ((today and last.get("skipped")) or
              (batch_started >= max(anchor, last.get("finished", 0))
               and key in summary["skipped"])):
            state = "跳过", "neutral", ""
        else:
            state = "待执行", "neutral", ""
        states[key] = state
    return states


class Segment(QWidget):
    def __init__(self):
        super().__init__()
        self.state = ("待执行", "neutral", "")
        self.setFixedHeight(14)
        theme.changed.connect(self.update)

    def paintEvent(self, event):
        label, tone, _ = self.state
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        tint = theme.color("border_strong" if tone == "neutral" else tone)
        if label == "未参与":
            tint.setAlphaF(.35)
        height = 8 if label == "执行中" else 6
        rect = QRectF(0, (self.height() - height) / 2, self.width(), height)
        painter.setBrush(tint)
        painter.drawRoundedRect(rect, 3, 3)
        if label == "跳过":
            painter.setBrush(QBrush(theme.color("text_tertiary"), Qt.BDiagPattern))
            painter.drawRoundedRect(rect, 3, 3)


class SegmentBar(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.segments = {}
        for child in DAILY_BATCH_CHILDREN:
            cell = Segment()
            layout.addWidget(cell, 1)
            self.segments[child.config_key] = cell
        self.set_states({})

    def set_states(self, states):
        for index, (key, cell) in enumerate(self.segments.items(), 1):
            cell.state = states.get(key, ("待执行", "neutral", ""))
            label, _, reason = cell.state
            cell.setToolTip(f"{index} {key} · {label}" + (f" · {reason}" if reason else ""))
            cell.setAccessibleName(cell.toolTip())
            cell.update()
