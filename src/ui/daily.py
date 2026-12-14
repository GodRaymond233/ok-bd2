"""Daily task selection, settings and run results."""

import time
from datetime import datetime
from functools import partial

from ok import og
from ok.core.events import communicate
from ok.ui.qt.kit import (
    Button,
    Card,
    Label,
    Pill,
    SettingGroup,
    SettingRow,
    StatusDot,
    Switch,
    TabStrip,
    theme,
)
from ok.ui.qt.kit.icons import icon as kit_icon
from ok.ui.qt.kit.icons import icon_file
from ok.ui.qt.kit.motion import AnimatedStackedWidget
from ok.ui.qt.kit.theme import rgba, set_style_property
from ok.ui.qt.tasks.config_form import ConfigForm
from ok.ui.qt.widget.CustomTab import CustomTab
from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.tasks.BaseBD2Task import task_info_snapshot
from src.tasks.DailyBatchTask import RUN_MODE_ALL, RUN_MODE_INCOMPLETE
from src.tasks.run_history import task_day_start_ts
from src.tasks.today import find_batch, today_summary
from src.ui.config_store import save_option
from src.ui.segment_bar import daily_states
from src.ui.task_dialogs import install_task_actions
from src.ui.task_icons import DAILY_COLOR, GROUPS, TASK_ICONS, apply_task_icons, icon_path, tinted
from src.ui.text import tr

# Matches ok.ui.qt.tasks.tasks_page geometry so 日常 and 任务 feel like one surface.
LIST_WIDTH = 372
ROW_HEIGHT = 58
HEADER_HEIGHT = 46
ICON_SIZE = 28
HEADER_ICON_SIZE = 20
INCLUDE_WIDTH = 22

DAILY_TASKS = GROUPS["日常/周常"][2]
# Rows show a state only when it says more than the check box and the name already do.
PILL_STATES = ("执行中", "已完成", "失败", "跳过", "待核验")
BATCH_OPTIONS = (
    ("启用", "enabled", "启用一键日常"),
    ("启动自动执行日常", "auto_start", "启动后执行未完成"),
    ("完成日常后自动关机", "shutdown", "完成后关机"),
)
ROUTINE_NOTE = "勾选任务加入日常，点击任务名称查看设置。"
SKIP_REASONS = {
    "off": "未加入一键日常",
    "stopped": "前一项失败后未能回到主页，本次未执行",
    "done": "今日已完成，本次跳过",
    "settlement": "赛季结算期间，本次跳过",
    "cocktail": "鲜血鸡尾酒不足，本次跳过战斗",
    "cartridge": "后台 PVP 尚未确认完成，本次跳过切卡",
    "background": "此前的后台战斗仍待核验",
    "not_due": "失败后等待重试",
}
COMPLETION = {"week": "本周已完成", "quota": "今日额度已用完"}
# Preferred visible keys when a task runs as a daily follow-up.
FOLLOW_UP_VISIBLE_KEYS = {
    "PVPTask": (
        "竞技场战斗倍数",
        "PVP 后台模式",
        "后台 PVP 最长等待分钟",
    ),
}
# Keys overridden by DailyBatchTask or standalone-only when a task runs as a daily follow-up.
FOLLOW_UP_HIDDEN_KEYS = {
    "PVPTask": frozenset({
        "PVP 入口",
        "允许使用非免费鸡尾酒",
        "等待后台完成再结束",
        "挑战玩法余量预检",
    }),
}


def _scroll_area():
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return scroll


def _clock(timestamp):
    return datetime.fromtimestamp(timestamp).strftime("%H:%M")


class ElidedLabel(Label):
    """A single line that can shrink to keep adjacent actions visible."""

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint

    def paintEvent(self, event):
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width())
        painter = QPainter(self)
        self.style().drawItemText(painter, rect, Qt.AlignLeft | Qt.AlignVCenter, self.palette(),
                                  self.isEnabled(), text, self.foregroundRole())


class _IncludeBox(QCheckBox):
    """Whether a child takes part; the whole cell takes the click, not only the 16 px box."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(INCLUDE_WIDTH, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def hitButton(self, pos):
        return self.rect().contains(pos)


class _SubstepDots(QWidget):
    """Compact inline progress dots for composite daily tasks (e.g. 每日结算 + 镜中之战)."""

    DOT_SIZE = 6
    DOT_GAP = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._states = ()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedHeight(self.DOT_SIZE + 4)
        self.hide()
        theme.changed.connect(self.update)

    def set_states(self, states):
        states = tuple(states)
        if states == self._states:
            return
        self._states = states
        if len(states) > 1:
            width = len(states) * self.DOT_SIZE + (len(states) - 1) * self.DOT_GAP
            self.setFixedWidth(width)
            self.show()
        else:
            self.hide()
        self.update()

    def paintEvent(self, event):
        if len(self._states) <= 1:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        y = (self.height() - self.DOT_SIZE) // 2
        for index, state in enumerate(self._states):
            if state == "done":
                color = theme.color("success")
            elif state == "failed":
                color = theme.color("danger")
            elif state == "running":
                color = theme.color("accent")
            elif state == "background":
                color = theme.color("warning")
            else:
                color = theme.color("border_strong")
                color.setAlphaF(0.65)
            painter.setBrush(color)
            x = index * (self.DOT_SIZE + self.DOT_GAP)
            painter.drawEllipse(x, y, self.DOT_SIZE, self.DOT_SIZE)


SUBSTEP_PILLS = {
    "background": ("战报待核验", "warning"),
    "done": ("已完成 · 将跳过", "success"),
    "failed": ("失败 · 将重试", "danger"),
    "running": ("执行中", "accent"),
    "skipped": ("已跳过", "neutral"),
    "off": ("已关闭", "neutral"),
    "pending": ("待执行", "neutral"),
}


class SubstepPanel(QWidget):
    """Native SettingGroup showing per-substep progress and optional single-step rerun."""

    run_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._signature = None
        self._group = None
        self._background_row = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(8)
        self.preview = Label("", "caption", self, word_wrap=True)
        self.preview.hide()
        self._layout.addWidget(self.preview)
        self._layout.addStretch(1)
        self.hide()

    def set_substeps(self, substeps, *, enabled: bool, busy: bool, active_name: str = ""):
        steps = list(substeps or ())
        if not steps:
            if self._signature is not None:
                self._clear_group()
                self._signature = None
            self.preview.hide()
            self.hide()
            return

        resolved = []
        for step in steps:
            state = step["state"]
            if active_name and active_name in (step.get("label"), step.get("task_name")):
                state = "running"
            resolved.append({**step, "state": state})

        signature = (
            tuple(
                (
                    s["id"], s["label"], s["state"],
                    "" if s["state"] == "background" else s.get("detail", ""),
                    s.get("finished"), s.get("will_run"), s.get("task_name"),
                )
                for s in resolved
            ),
            bool(enabled),
            bool(busy),
        )
        background = next((s for s in resolved if s["state"] == "background"), None)
        if signature == self._signature:
            if background and self._background_row is not None:
                self._background_row.description_label.setText(background["detail"])
            self.show()
            return
        self._signature = signature

        self._clear_group()
        group = SettingGroup(None, self)
        for step in resolved:
            state = step["state"]
            pill_text, tone = SUBSTEP_PILLS.get(state, ("待执行", "neutral"))
            if not enabled and state in ("pending", "failed"):
                pill_text = "失败" if state == "failed" else "未参与"

            desc_parts = []
            if step.get("finished"):
                desc_parts.append(tr("今日 {clock}").format(clock=_clock(step["finished"])))
            if step.get("detail"):
                desc_parts.append(step["detail"] if state == "background" else tr(step["detail"]))
            description = " · ".join(desc_parts)

            control = QWidget(group)
            control.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            ctrl_layout = QHBoxLayout(control)
            ctrl_layout.setContentsMargins(0, 0, 0, 0)
            ctrl_layout.setSpacing(8)
            pill = Pill(tr(pill_text), tone, control)
            ctrl_layout.addWidget(pill, 0, Qt.AlignmentFlag.AlignVCenter)

            task_name = step.get("task_name")
            if task_name:
                btn_label = tr("单独重试") if state == "failed" else tr("单独运行")
                run_btn = Button(btn_label, variant="subtle", size="small", parent=control)
                run_btn.setEnabled(not busy)
                run_btn.setToolTip(tr("仅运行「{name}」，不影响其他日常项").format(name=tr(task_name)))
                run_btn.clicked.connect(partial(self.run_requested.emit, task_name))
                ctrl_layout.addWidget(run_btn, 0, Qt.AlignmentFlag.AlignVCenter)

            row = SettingRow(tr(step["label"]), description or None, control, parent=group)
            group.add_row(row)
            if state == "background":
                self._background_row = row

        self._group = group
        self._layout.insertWidget(0, group)

        will_run = [tr(s["label"]) for s in resolved if s["state"] in ("pending", "failed")]
        done_steps = [tr(s["label"]) for s in resolved if s["state"] == "done"]
        if not enabled:
            self.preview.setText(tr("当前未勾选加入一键日常；可使用右侧按钮单独运行。"))
        elif background:
            self.preview.setText(tr("镜中之战待核验，「仅运行未完成」会复查战报。"))
        elif will_run and done_steps:
            self.preview.setText(
                tr("「仅运行未完成」将跳过已完成步骤，仅执行：{steps}").format(
                    steps="、".join(will_run)
                )
            )
        elif will_run:
            self.preview.setText(
                tr("「仅运行未完成」将执行：{steps}").format(steps="、".join(will_run))
            )
        else:
            self.preview.setText(tr("今日步骤已全部完成，「仅运行未完成」将自动跳过。"))
        self.preview.show()
        self.show()

    def _clear_group(self):
        self._background_row = None
        if self._group is not None:
            self._layout.removeWidget(self._group)
            self._group.hide()
            self._group.deleteLater()
            self._group = None


class DailyRow(QPushButton):
    """The section header (``key`` None) or one task row styled after ``TaskRow``."""

    picked = Signal(object)
    run_requested = Signal(object)

    def __init__(self, key, name, stem, parent=None, *, description: str = ""):
        super().__init__(parent)
        self.key = key
        self.name = name
        self._description = description
        self.artwork = tinted(stem, DAILY_COLOR) if stem else None
        self.setProperty("selected", False)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clicked.connect(lambda: self.picked.emit(self.key))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.name_label = ElidedLabel(tr(name), "strong", self)
        self.dots = _SubstepDots(self)
        self.pill = Pill("", "neutral", self)
        self.pill.hide()
        self.subtitle_label = ElidedLabel(tr(description) if description else "", "caption", self)
        self.run_button = None

        if key is None:
            self.setObjectName("bd2DailyHeader")
            self.setFixedHeight(HEADER_HEIGHT)
            self._icon_size = HEADER_ICON_SIZE
            self.icon = QLabel(self)
            self.icon.setFixedSize(HEADER_ICON_SIZE, HEADER_ICON_SIZE)
            self.check = None
            self.subtitle_label.hide()
            for widget in (self.icon, self.name_label, self.dots, self.pill):
                widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout = QHBoxLayout(self)
            layout.setContentsMargins(14, 0, 14, 0)
            layout.setSpacing(10)
            layout.addWidget(self.icon)
            layout.addWidget(self.name_label, 1)
            layout.addWidget(self.pill, 0, Qt.AlignmentFlag.AlignVCenter)
        else:
            self.setObjectName("bd2DailyRow")
            self.setFixedHeight(ROW_HEIGHT)
            self._icon_size = ICON_SIZE
            self.icon = QLabel(self)
            self.icon.setFixedSize(ICON_SIZE, ICON_SIZE)
            self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.check = _IncludeBox(self)
            self.check.setAccessibleName(tr("{name}加入一键日常").format(name=tr(name)))
            self.check.setToolTip(tr("加入一键日常"))
            for label in (self.name_label, self.subtitle_label):
                label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                label.setMinimumWidth(1)
            for widget in (self.icon, self.name_label, self.dots, self.subtitle_label, self.pill):
                widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

            sub_row = QHBoxLayout()
            sub_row.setContentsMargins(0, 0, 0, 0)
            sub_row.setSpacing(6)
            sub_row.addWidget(self.dots, 0, Qt.AlignmentFlag.AlignVCenter)
            sub_row.addWidget(self.subtitle_label, 1)

            text = QVBoxLayout()
            text.setContentsMargins(0, 0, 0, 0)
            text.setSpacing(2)
            text.addStretch(1)
            text.addWidget(self.name_label)
            text.addLayout(sub_row)
            text.addStretch(1)

            self.run_button = Button(icon="play", variant="secondary", size="small", parent=self)
            self.run_button.setFixedSize(32, 32)
            self.run_button.setToolTip(tr("单独运行「{name}」").format(name=tr(name)))
            self.run_button.clicked.connect(lambda: self.run_requested.emit(self.key))

            layout = QHBoxLayout(self)
            layout.setContentsMargins(10, 0, 10, 0)
            layout.setSpacing(10)
            layout.addWidget(self.check)
            layout.addWidget(self.icon)
            layout.addLayout(text, 1)
            layout.addWidget(self.pill, 0, Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(self.run_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.included = True
        self.paint_icon()

    def paint_icon(self):
        if self.artwork is None:
            return
        mode = QIcon.Mode.Normal if self.included else QIcon.Mode.Disabled
        size = QSize(self._icon_size, self._icon_size)
        self.icon.setPixmap(self.artwork.pixmap(size, self.devicePixelRatioF(), mode))

    def set_included(self, included, editable):
        with QSignalBlocker(self.check):
            self.check.setChecked(included)
        self.check.setEnabled(editable)
        self.included = included
        self.name_label.setEnabled(included)
        self.subtitle_label.setEnabled(included)
        if self.run_button is not None:
            self.run_button.setEnabled(editable)
        self.paint_icon()

    def set_pill(self, text, tone="neutral"):
        self.pill.setVisible(bool(text))
        if text:
            self.pill.setText(text)
            self.pill.set_tone(tone)

    def set_subtitle(self, text):
        if self.key is None:
            return
        self.subtitle_label.setText(text)
        self.subtitle_label.setVisible(bool(text) or not self.dots.isHidden())

    def set_state(self, label, tone, reason, substeps=(), active_name="", subtitle=""):
        active_steps = [s for s in (substeps or ()) if s.get("state") != "off"]
        dot_states = [
            "running" if active_name and active_name in (s.get("label"), s.get("task_name"))
            else s.get("state", "pending")
            for s in active_steps
        ]
        self.dots.set_states(dot_states if len(dot_states) > 1 else ())
        done_count = sum(1 for st in dot_states if st == "done")
        pill_text = tr(label) if label in PILL_STATES else ""
        if len(dot_states) > 1 and 0 < done_count < len(dot_states):
            if label == "失败":
                pill_text = f"{done_count}/{len(dot_states)} {tr('失败')}"
            elif label == "待执行":
                pill_text = f"{done_count}/{len(dot_states)}"
        self.set_pill(pill_text, tone)
        self.set_subtitle(subtitle or (tr(self._description) if self._description else ""))
        tip = f"{tr(self.name)} · {tr(label)}"
        if reason:
            tip += " · " + (reason if label == "待核验" else tr(reason))
        if len(active_steps) > 1:
            parts = []
            for step, st in zip(active_steps, dot_states):
                st_label = SUBSTEP_PILLS.get(st, ("待执行",))[0].split(" · ")[0]
                parts.append(f"{tr(step['label'])}：{tr(st_label)}")
            tip += "\n" + " / ".join(parts)
        self.setToolTip(tip)
        self.setAccessibleName(tip)

    def set_selected(self, selected):
        set_style_property(self, "selected", selected)


class FailureNotice(QFrame):
    """Today's failures where they are fixed: the reasons, the report and the acknowledgement."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("bd2DailyNotice")
        self.mark = QLabel(self)
        self.mark.setFixedSize(16, 16)
        self.title = Label("", "strong", self)
        self.report = Button(tr("生成报告"), "bug", parent=self)
        self.ignore = Button(tr("已知晓"), variant="subtle", parent=self)
        self.ignore.setToolTip(tr("标记此问题为已知晓"))
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.title, 1)
        head.addWidget(self.report)
        head.addWidget(self.ignore)
        self.lines = QGridLayout()
        self.lines.setHorizontalSpacing(16)
        self.lines.setVerticalSpacing(6)
        self.lines.setColumnStretch(1, 1)
        self.line_labels = []
        self.content = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 12, 14)
        layout.setSpacing(8)
        layout.addLayout(head)
        layout.addLayout(self.lines)
        theme.changed.connect(self.apply_theme)
        self.apply_theme()

    def apply_theme(self):
        danger = theme.color("danger")
        self.setStyleSheet(
            f"QFrame#bd2DailyNotice {{ background: {rgba(danger, .07)};"
            f" border: 1px solid {rgba(danger, .32)}; border-radius: 10px; }}"
        )
        self.title.setStyleSheet(f"color: {danger.name()};")
        icon = kit_icon("alert", "danger", 2)
        self.mark.setPixmap(icon.pixmap(QSize(16, 16), self.devicePixelRatioF()))

    def set_lines(self, lines):
        """``lines`` is ``[(name, reason)]``; an empty name gives the reason the full width."""

        content = tuple(lines)
        if self.content == content:
            return
        self.content = content
        for label in self.line_labels:
            self.lines.removeWidget(label)
            label.hide()
            label.deleteLater()
        self.line_labels = []
        for index, (name, reason) in enumerate(lines):
            text = Label(reason, word_wrap=True, parent=self)
            text.setTextFormat(Qt.TextFormat.PlainText)
            text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            if name:
                title = Label(name, "strong", self)
                title.setTextFormat(Qt.TextFormat.PlainText)
                self.lines.addWidget(title, index, 0, Qt.AlignmentFlag.AlignTop)
                self.lines.addWidget(text, index, 1)
                self.line_labels.append(title)
            else:
                self.lines.addWidget(text, index, 0, 1, 2)
            self.line_labels.append(text)

    def texts(self):
        return [label.text() for label in self.line_labels]


class DailyTab(CustomTab):
    name = "日常"
    icon = icon_path("page-daily")
    add_after_default_tabs = False

    def __init__(self):
        super().__init__()
        self.failure_state = None
        self.notice_record = None
        self.report_entry = None
        self.selected = None
        self.rows = {}
        self.form = None
        self.form_section = None
        self.follow_up_form = None
        self.follow_up_section = None
        self.form_key = None
        self._active_tab_key = "settings"
        self._tab_choice_for = None

        self.vBoxLayout.setContentsMargins(20, 18, 20, 16)
        self.vBoxLayout.setSpacing(16)

        # Top page bar matching TasksPage: display title, live summary, and batch actions.
        self.page_title = Label(tr("日常"), "display", self.view)
        self.run_dot = StatusDot(parent=self.view)
        self.run_state = ElidedLabel("", "secondary", self.view)
        self.all = Button(tr("运行全部"), "play", parent=self.view)
        self.all.setToolTip(tr("按顺序重新执行所有已勾选的任务，包括今日已完成的"))
        self.remaining = Button(tr("仅运行未完成"), "play", "primary", parent=self.view)
        self.remaining.setToolTip(tr("跳过今日已完成的任务"))
        for button, mode in ((self.all, RUN_MODE_ALL), (self.remaining, RUN_MODE_INCOMPLETE)):
            button.clicked.connect(partial(self.run_batch, mode))

        top_bar = QHBoxLayout()
        top_bar.setSpacing(12)
        top_bar.addWidget(self.page_title, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addSpacing(4)
        top_bar.addWidget(self.run_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self.run_state, 1, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self.all, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addWidget(self.remaining, 0, Qt.AlignmentFlag.AlignVCenter)
        self.vBoxLayout.addLayout(top_bar)

        # Left list card matching TaskSection geometry (372px width, 46px header, 58px rows).
        self.list_card = Card(self.view)
        self.list_card.setFixedWidth(LIST_WIDTH)
        list_layout = QVBoxLayout(self.list_card)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(0)
        self.routine_row = DailyRow(
            None, "一键完成日常", TASK_ICONS["DailyBatchTask"], self.list_card,
        )
        self.routine_row.picked.connect(self.select)
        list_layout.addWidget(self.routine_row)
        self.list_scroll = _scroll_area()
        contents = QWidget()
        contents.setObjectName("scrollContents")
        self.list_layout = QVBoxLayout(contents)
        self.list_layout.setContentsMargins(6, 6, 6, 6)
        self.list_layout.setSpacing(2)
        self.list_layout.addStretch(1)
        self.list_scroll.setWidget(contents)
        list_layout.addWidget(self.list_scroll, 1)
        self.empty = Label(tr("未找到一键完成日常任务。"), "secondary", word_wrap=True)
        self.empty.setContentsMargins(14, 14, 14, 14)
        self.empty.hide()
        list_layout.addWidget(self.empty)

        # Right detail card matching TaskDetail: fixed header + underline tabs + scrolled pages.
        self.detail = Card(self.view)
        detail_layout = QVBoxLayout(self.detail)
        detail_layout.setContentsMargins(24, 22, 24, 20)
        detail_layout.setSpacing(14)

        text = QVBoxLayout()
        text.setSpacing(6)
        self.title = Label("", "title", word_wrap=True)
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.description = Label("", "secondary", word_wrap=True)
        self.status = Label("", "caption", word_wrap=True)
        self.status.hide()
        for widget in (self.title, self.description, self.status):
            text.addWidget(widget)

        self.run_task_button = Button(tr("运行任务"), "play", "primary", parent=self.detail)
        self.run_task_button.clicked.connect(self.run_selected_child)
        self.run_task_button.hide()

        header = QHBoxLayout()
        header.setSpacing(16)
        header.addLayout(text, 1)
        header.addWidget(self.run_task_button, 0, Qt.AlignmentFlag.AlignVCenter)
        detail_layout.addLayout(header)

        self.notice = FailureNotice(self.detail)
        self.notice.hide()
        self.notice.report.clicked.connect(self.open_report)
        self.notice.ignore.clicked.connect(self.ignore_failure)
        detail_layout.addWidget(self.notice)

        self.tabs = TabStrip("underline", parent=self.detail)
        self.tabs.add_tab("settings", tr("设置"), icon="gear")
        self.tabs.add_tab("progress", tr("今日进度"), icon="file")
        self.tabs.item("progress").hide()
        self.tabs.current_changed.connect(self._on_tab_changed)
        self.reset_button = Button(tr("重置配置"), "reset", "subtle", "small", parent=self.detail)
        self.reset_button.clicked.connect(self.reset_selected_config)
        self.reset_button.hide()
        self.tabs.layout().addWidget(self.reset_button, 0, Qt.AlignmentFlag.AlignVCenter)
        detail_layout.addWidget(self.tabs)

        self.routine_scroll = _scroll_area()
        routine_holder = QWidget()
        routine_holder.setObjectName("scrollContents")
        routine_holder_layout = QVBoxLayout(routine_holder)
        routine_holder_layout.setContentsMargins(0, 0, 0, 0)
        routine_holder_layout.setSpacing(0)
        self.routine_page = SettingGroup()
        self.batch_options = {}
        self.option_rows = {}
        for key, _, title in BATCH_OPTIONS:
            switch = Switch()
            switch.setAccessibleName(title)
            switch.toggled.connect(partial(self.set_option, key))
            self.batch_options[key] = switch
            self.option_rows[key] = self.routine_page.add_row(SettingRow(tr(title), None, switch))
        routine_holder_layout.addWidget(self.routine_page)
        routine_holder_layout.addStretch(1)
        self.routine_scroll.setWidget(routine_holder)

        self.task_page = _scroll_area()
        self.task_contents = QWidget()
        self.task_contents.setObjectName("scrollContents")
        self.task_layout = QVBoxLayout(self.task_contents)
        self.task_layout.setContentsMargins(0, 0, 0, 0)
        self.task_layout.setSpacing(14)
        self.task_layout.addStretch(1)
        self.task_page.setWidget(self.task_contents)

        self.progress_scroll = _scroll_area()
        progress_holder = QWidget()
        progress_holder.setObjectName("scrollContents")
        progress_layout = QVBoxLayout(progress_holder)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(0)
        self.substeps = SubstepPanel(progress_holder)
        self.substeps.run_requested.connect(self.run_single_task)
        progress_layout.addWidget(self.substeps)
        progress_layout.addStretch(1)
        self.progress_scroll.setWidget(progress_holder)

        self.pages = AnimatedStackedWidget(Qt.Orientation.Horizontal, parent=self.detail)
        self.pages.addWidget(self.routine_scroll)
        self.pages.addWidget(self.task_page)
        self.pages.addWidget(self.progress_scroll)
        detail_layout.addWidget(self.pages, 1)

        content = QHBoxLayout()
        content.setSpacing(16)
        content.addWidget(self.list_card)
        content.addWidget(self.detail, 1)
        self.vBoxLayout.addLayout(content, 1)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        for signal in (communicate.task, communicate.task_done, communicate.executor_paused,
                       communicate.starting_emulator):
            signal.connect(self.schedule_refresh)
        communicate.task_list_updated.connect(self.tasks_changed)
        theme.changed.connect(self.apply_theme)
        self.destroyed.connect(
            lambda: communicate.disconnect_where(lambda cb: getattr(cb, "__self__", None) is self)
        )
        self.apply_theme()
        self.tasks_changed()

    def apply_theme(self):
        accent = theme.accent()
        hover = theme.color("control_hover").name()
        separator = theme.color("separator").name()
        self.list_card.setStyleSheet(
            "QPushButton#bd2DailyHeader { background: transparent; border: 0;"
            f" border-bottom: 1px solid {separator};"
            " border-top-left-radius: 12px; border-top-right-radius: 12px; }"
            f"QPushButton#bd2DailyHeader:hover {{ background: {hover}; }}"
            f'QPushButton#bd2DailyHeader[selected="true"] {{ background: {rgba(accent, .10)}; }}'
            "QPushButton#bd2DailyRow { background: transparent; border: 1px solid transparent;"
            " border-radius: 10px; }"
            f"QPushButton#bd2DailyRow:hover {{ background: {hover}; }}"
            f'QPushButton#bd2DailyRow[selected="true"] {{ background: {rgba(accent, .12)};'
            f" border-color: {rgba(accent, .30)}; }}"
            f"QPushButton#bd2DailyRow:focus {{ border-color: {accent.name()}; }}"
            "QCheckBox::indicator:checked:disabled {"
            f" background: {rgba(accent, .45)}; border-color: transparent;"
            f' image: url("{icon_file("check", "#FFFFFF", 2.6)}"); }}'
        )
        for row in (self.routine_row, *self.rows.values()):
            row.paint_icon()
        self.schedule_refresh()

    def bind_failures(self, state, open_report):
        """Show daily failure records alongside their tasks."""

        self.failure_state = state
        self.report_entry = open_report
        state.changed.connect(self.schedule_refresh)
        self.schedule_refresh()

    def daily_records(self):
        if self.failure_state is None:
            return []
        return [r for r in self.failure_state.unresolved() if r["task"] in DAILY_TASKS]

    def open_report(self, checked=False):
        if self.report_entry is not None and self.notice_record is not None:
            self.report_entry(record=self.notice_record)

    def ignore_failure(self, checked=False):
        if self.notice_record is not None:
            self.failure_state.acknowledge(self.notice_record["run"])
        self.refresh()

    def tasks_changed(self, *_):
        executor = self.executor or og.executor
        if executor:
            apply_task_icons(executor)
            install_task_actions(executor)
        self.drop_form()
        self.schedule_refresh()

    def schedule_refresh(self, *_):
        if self.isVisible() and (not self.timer.isActive() or self.timer.remainingTime() > 100):
            self.timer.start(100)

    def showEvent(self, event):
        super().showEvent(event)
        if self.form is not None and hasattr(self.form, "update_config"):
            # Settings may have changed on the Tasks page while this page was hidden.
            self.form.update_config()
        if self.follow_up_form is not None and hasattr(self.follow_up_form, "update_config"):
            self.follow_up_form.update_config()
        self.schedule_refresh()

    def starting(self):
        controller = getattr(getattr(og, "app", None), "start_controller", None)
        return bool(getattr(controller, "starting", False))

    def busy(self):
        return bool(self.executor.current_task or self.starting() or any(
            task.enabled or getattr(task, "_start_after_login", False)
            for task in self.executor.onetime_tasks
        ))

    def set_option(self, key, checked):
        batch = find_batch(self.executor)
        if batch and not self.busy():
            try:
                save_option(batch.config, key, checked)
            except (ValueError, OSError) as error:
                communicate.config_validation.emit(str(error))
        self.refresh()

    def run_batch(self, mode, checked=False):
        batch = find_batch(self.executor)
        if batch and batch.config.get("启用", True) and not self.busy():
            og.app.start_controller.start(batch, run_mode=mode)
        self.schedule_refresh()

    def run_single_task(self, task_name):
        if self.executor is None or self.busy():
            return
        task = next(
            (t for t in getattr(self.executor, "onetime_tasks", ())
             if str(getattr(t, "name", "")) == task_name),
            None,
        )
        if task is not None:
            og.app.start_controller.start(task)
        self.schedule_refresh()

    def run_child_key(self, key):
        if self.executor is None or self.busy():
            return
        task = self.child_task(key)
        if task is not None:
            og.app.start_controller.start(task)
        self.schedule_refresh()

    def run_selected_child(self, checked=False):
        if self.selected is not None:
            self.run_child_key(self.selected)

    def reset_selected_config(self, checked=False):
        if self.selected is None or self.busy():
            return
        task = self.child_task(self.selected)
        if task is not None and hasattr(getattr(task, "config", None), "reset_to_default"):
            task.config.reset_to_default()
            if self.form is not None and hasattr(self.form, "update_config"):
                self.form.update_config()
        _, follow_up = self.follow_up_task(self.selected)
        if follow_up is not None and self.follow_up_form is not None:
            defaults = getattr(follow_up, "default_config", None) or {}
            config = getattr(follow_up, "config", None)
            if config is not None:
                for key in self.follow_up_form.config_keys:
                    if key in defaults:
                        config[key] = defaults[key]
                self.follow_up_form.update_config()
        self.schedule_refresh()

    def _on_tab_changed(self, tab_key):
        self._active_tab_key = tab_key
        self._tab_choice_for = self.selected
        self._sync_detail_page()

    def _sync_detail_page(self):
        if self.selected is None:
            self.pages.setCurrentWidget(self.routine_scroll)
        elif self._active_tab_key == "progress" and not self.tabs.item("progress").isHidden():
            self.pages.setCurrentWidget(self.progress_scroll)
        else:
            self.pages.setCurrentWidget(self.task_page)
        self._sync_reset_visibility()

    def _sync_reset_visibility(self):
        can_reset = (
            self.selected is not None
            and self._active_tab_key == "settings"
            and isinstance(self.form, ConfigForm)
            and not self.form.is_empty
        )
        self.reset_button.setVisible(can_reset)

    def select(self, key):
        selected = key if key in self.rows else None
        if self.selected != selected:
            for scroll in (self.routine_scroll, self.task_page, self.progress_scroll):
                scroll.verticalScrollBar().setValue(0)
            if selected is None:
                self.drop_form()
            self._tab_choice_for = None
        self.selected = selected
        self.refresh()

    def child_entry(self, key):
        batch = find_batch(self.executor)
        return next((c for c in getattr(batch, "child_tasks", ()) if c.config_key == key), None)

    def child_task(self, key):
        child = self.child_entry(key)
        return self.executor.get_task_by_class(child.task_class) if child else None

    def follow_up_task(self, key):
        child = self.child_entry(key)
        follow_up = getattr(child, "follow_up", None)
        if follow_up is None:
            return None, None
        return follow_up, self.executor.get_task_by_class(follow_up.task_class)

    def _active_child_task(self, child_entry, active_name: str = ""):
        if child_entry is None:
            return None
        follow = getattr(child_entry, "follow_up", None)
        if follow is not None and active_name:
            follow_task = self.executor.get_task_by_class(follow.task_class)
            follow_names = {follow.config_key}
            if follow_task is not None and getattr(follow_task, "name", None):
                follow_names.add(str(follow_task.name))
            if active_name in follow_names and follow_task is not None:
                return follow_task
        return self.executor.get_task_by_class(child_entry.task_class)

    def drop_form(self):
        if self.form_section is not None:
            self.task_layout.removeWidget(self.form_section)
            self.form_section.hide()
            self.form_section.deleteLater()
        elif self.form is not None:
            self.task_layout.removeWidget(self.form)
            self.form.hide()
            self.form.deleteLater()
        if self.follow_up_section is not None:
            self.task_layout.removeWidget(self.follow_up_section)
            self.follow_up_section.hide()
            self.follow_up_section.deleteLater()
        self.form = None
        self.form_section = None
        self.follow_up_form = None
        self.follow_up_section = None
        self.form_key = None

    def show_form(self, key, busy):
        task = self.child_task(key)
        config = getattr(task, "config", None)
        editable = not busy and hasattr(config, "has_user_config")
        follow_up_entry, follow_up = self.follow_up_task(key)
        follow_up_config = getattr(follow_up, "config", None)
        follow_up_editable = (
            follow_up is not None
            and not busy
            and hasattr(follow_up_config, "has_user_config")
            and hasattr(follow_up, "default_config")
        )
        form_key = (
            key,
            id(task),
            id(config) if editable else None,
            editable,
            id(follow_up),
            id(follow_up_config) if follow_up_editable else None,
            follow_up_editable,
        )
        if self.form_key == form_key:
            return
        self.drop_form()
        if task is None or not hasattr(task, "default_config"):
            form = Label(tr("该任务没有可调整的设置。"), "secondary")
        elif not editable:
            form = Label(
                tr("任务运行期间可查看状态，结束后可调整设置。"), "secondary", word_wrap=True,
            )
        else:
            # The batch overrides the child's standalone enable flag. Its other settings
            # must remain editable here even when standalone execution is disabled.
            types = {**(task.config_type or {}), "启用": {"hidden": True}}
            form = ConfigForm(
                task, config, task.default_config, task.config_description, types,
            )
            # Some settings change what counts as done today.
            for editor in form.config_widgets:
                changed = getattr(editor, "value_changed", None)
                if changed is not None:
                    changed.connect(self.schedule_refresh)
        self.form = form
        if editable and follow_up_editable:
            follow_up_cls = follow_up_entry.task_class.__name__
            visible_keys = FOLLOW_UP_VISIBLE_KEYS.get(follow_up_cls)
            hidden_keys = set(FOLLOW_UP_HIDDEN_KEYS.get(follow_up_cls, ()))
            if visible_keys is not None:
                visible_set = set(visible_keys)
                all_keys = set(follow_up_config.keys()) | set(follow_up.default_config.keys())
                hidden_keys.update(all_keys - visible_set)
            follow_up_types = {
                **(getattr(follow_up, "config_type", None) or {}),
                "启用": {"hidden": True},
                **{hidden_key: {"hidden": True} for hidden_key in hidden_keys},
            }
            follow_up_form = ConfigForm(
                follow_up,
                follow_up_config,
                follow_up.default_config,
                getattr(follow_up, "config_description", None) or {},
                follow_up_types,
            )
            if not follow_up_form.is_empty:
                for editor in follow_up_form.config_widgets:
                    changed = getattr(editor, "value_changed", None)
                    if changed is not None:
                        changed.connect(self.schedule_refresh)
                section = QWidget(self.task_contents)
                section_layout = QVBoxLayout(section)
                section_layout.setContentsMargins(0, 0, 0, 0)
                section_layout.setSpacing(8)
                heading = Label(
                    tr(str(getattr(follow_up, "name", follow_up_entry.config_key))),
                    "section",
                    section,
                )
                section_layout.addWidget(heading)
                section_layout.addWidget(follow_up_form)
                self.task_layout.insertWidget(0, section)
                self.follow_up_section = section
                self.follow_up_form = follow_up_form

                primary_section = QWidget(self.task_contents)
                primary_layout = QVBoxLayout(primary_section)
                primary_layout.setContentsMargins(0, 0, 0, 0)
                primary_layout.setSpacing(8)
                primary_heading = Label(
                    tr(str(getattr(task, "name", key))),
                    "section",
                    primary_section,
                )
                primary_layout.addWidget(primary_heading)
                primary_layout.addWidget(form)
                self.task_layout.insertWidget(1, primary_section)
                self.form_section = primary_section
            else:
                follow_up_form.deleteLater()
        if self.form_section is None:
            self.task_layout.insertWidget(0, form)
        self.form_key = form_key

    def add_row(self, item, task_class):
        task = self.executor.get_task_by_class(task_class) if self.executor else None
        description = str(getattr(task, "description", "") or "")
        row = DailyRow(
            item["key"],
            item["name"],
            TASK_ICONS.get(task_class.__name__),
            self.list_scroll.widget(),
            description=description,
        )
        row.picked.connect(self.select)
        row.check.toggled.connect(partial(self.set_option, item["key"]))
        row.run_requested.connect(self.run_child_key)
        self.list_layout.insertWidget(self.list_layout.count() - 1, row)
        self.rows[item["key"]] = row

    def _row_subtitle(self, item, label, reason, task):
        last = item.get("last") or {}
        if label == "执行中":
            return self._running_status(task)
        if label == "待核验":
            return reason
        if label == "失败" and reason:
            return tr(reason)
        if (label == "已完成" and last.get("ok")
                and last.get("finished", 0) >= task_day_start_ts(item.get("name", ""))):
            return tr("今日 {clock}").format(clock=_clock(last["finished"]))
        if not item.get("enabled"):
            return tr("未加入一键日常")
        desc = str(getattr(task, "description", "") or "")
        return tr(desc) if desc else ""

    def refresh(self):
        if self.executor is None:
            return
        summary = today_summary(self.executor)
        batch = summary["batch"]
        items = summary["items"]
        batch_task = find_batch(self.executor)
        states = daily_states(summary, self.executor.current_task, batch_task)
        enabled = [item for item in items if item["enabled"]]
        done = sum(item["done"] for item in enabled)
        background = next((i["background_pvp"] for i in items if i.get("background_pvp")), "")
        busy = self.busy()

        self.empty.setVisible(batch is None)
        for widget in (self.routine_row, self.list_scroll):
            widget.setVisible(batch is not None)
        children = {child.config_key: child for child in getattr(batch_task, "child_tasks", ())}
        for key in self.rows.keys() - children.keys():
            self.rows.pop(key).deleteLater()
        current = self.executor.current_task
        active_name = str(task_info_snapshot(current).get("当前子任务") or "") if current else ""
        if current is not None and current is not batch_task and not active_name:
            active_name = str(getattr(current, "name", "") or "")
        for item in items:
            key = item["key"]
            if key not in self.rows:
                self.add_row(item, children[key].task_class)
            row = self.rows[key]
            label, tone, reason = states[key]
            task = (
                self._active_child_task(children[key], active_name)
                if label == "执行中"
                else self.executor.get_task_by_class(children[key].task_class)
            )
            subtitle = self._row_subtitle(item, label, reason, task)
            row.set_included(item["enabled"], not busy)
            row.set_state(
                label,
                tone,
                reason,
                substeps=item.get("substeps"),
                active_name=active_name,
                subtitle=subtitle,
            )
        if self.selected is not None and self.selected not in self.rows:
            self.drop_form()
            self.selected = None
            self._tab_choice_for = None
        self.routine_row.set_selected(self.selected is None)
        for key, row in self.rows.items():
            row.set_selected(key == self.selected)
        if batch_task is not None:
            self.routine_row.name = str(batch_task.name)
            self.routine_row.name_label.setText(tr(self.routine_row.name))
        if batch and not batch["enabled"]:
            self.routine_row.set_pill(tr("已停用"))
        elif enabled:
            complete = done == len(enabled)
            self.routine_row.set_pill(f"{done}/{len(enabled)}",
                                      "success" if complete else "neutral")
        else:
            self.routine_row.set_pill("")
        self.routine_row.setToolTip(tr("今日已完成 {done} 组，共勾选 {total} 组").format(
            done=done, total=len(enabled)))

        for key, state, _ in BATCH_OPTIONS:
            switch = self.batch_options[key]
            switch.setEnabled(bool(batch and not busy))
            with QSignalBlocker(switch):
                switch.setChecked(bool(batch and batch[state]))
            row = self.option_rows[key]
            description = tr(getattr(batch_task, "config_description", {}).get(key, ""))
            if row.description_label.text() != description:
                row.description_label.setText(description)
                row.description_label.setVisible(bool(description))

        runnable = bool(batch and batch["enabled"] and enabled and not busy)
        self.all.setEnabled(runnable)
        self.remaining.setEnabled(runnable)
        self.show_run_state(batch, batch_task, items, states, enabled, done, busy, background)
        self.show_detail(summary, states, batch_task, busy, active_name=active_name)

        if self.isVisible():
            # An idle client can cross the Beijing daily or weekly reset without a task event.
            delay = max(1, min(summary["refresh"].values()) - time.time())
            if busy or any(item.get("background_eta") for item in items):
                delay = min(delay, 2)
            self.timer.start(int(delay * 1000) + 250)

    def show_run_state(self, batch, batch_task, items, states, enabled, done, busy, background):
        current = self.executor.current_task
        text, tone = "", "neutral"
        if current is not None and current is batch_task:
            name = next((states[item["key"]][2] or item["name"] for item in items
                         if states[item["key"]][0] == "执行中"), "")
            waiting = task_info_snapshot(current).get("后台等待")
            paused = bool(getattr(self.executor, "paused", False))
            detail = waiting or (tr(name) if name else "")
            if background and not waiting and name:
                detail += " · " + tr("后台 PVP · {progress}").format(progress=background)
            text = tr("已暂停" if paused else "执行中") + (f" · {detail}" if detail else "")
            tone = "warning" if paused else "accent"
        elif self.starting():
            text, tone = tr("正在启动游戏"), "accent"
        elif batch_task is not None and getattr(batch_task, "_start_after_login", False):
            text, tone = tr("登录游戏后自动执行"), "accent"
        elif busy:
            text = (tr("{name} 运行中").format(name=tr(str(current.name))) if current is not None
                    else tr("其他任务排队中"))
        elif batch and not batch["enabled"]:
            text = tr("一键日常已停用 · 在「一键完成日常」的设置中开启")
        elif background:
            text = tr("后台 PVP · {progress} · 下次日常复查战报").format(progress=background)
            tone = "warning"
        elif enabled and done == len(enabled):
            text, tone = tr("今日已全部完成"), "success"
        pending_steps = []
        for item in enabled:
            steps = item.get("substeps") or ()
            if steps:
                pending_steps.extend(
                    tr(step["label"])
                    for step in steps
                    if step.get("will_run") or step.get("state") in ("pending", "failed")
                )
            elif not item["done"]:
                pending_steps.append(tr(item["name"]))
        if background:
            tip = tr("复查后台战报和已勾选的奖励")
            if pending_steps:
                tip += "\n" + tr("未完成步骤：{steps}").format(steps="、".join(pending_steps))
            self.remaining.setToolTip(tip)
        elif pending_steps:
            joined = "、".join(pending_steps)
            self.remaining.setToolTip(
                tr("跳过今日已完成步骤，仅执行：{steps}").format(steps=joined)
            )
            if not text:
                text = tr("仅运行未完成将执行：{steps}").format(steps=joined)
        else:
            self.remaining.setToolTip(tr("跳过今日已完成的任务"))
        self.run_state.setText(text)
        self.run_state.setToolTip(text)
        self.run_dot.set_tone(tone)
        self.run_dot.setVisible(bool(text))

    def show_detail(self, summary, states, batch_task, busy, active_name=""):
        items = {item["key"]: item for item in summary["items"]}
        key = self.selected
        records = self.daily_records()
        self.notice_record = records[-1] if records else None
        if key is None:
            self.title.setText(tr(str(getattr(batch_task, "name", "一键完成日常"))))
            self.description.setText(tr(ROUTINE_NOTE) if batch_task is not None else "")
            self.status.hide()
            self.run_task_button.hide()
            self.substeps.set_substeps((), enabled=True, busy=busy)
            self.tabs.item("progress").hide()
            self._active_tab_key = "settings"
            self.tabs.set_current("settings")
            failed = [item for item in summary["items"] if states[item["key"]][1] == "danger"]
            lines = [
                (tr(item["name"]), tr(states[item["key"]][2] or "任务未完成")) for item in failed
            ]
            heading = tr("今日 {count} 项失败").format(count=len(failed))
            if not lines and records:
                from src.ui.failure_alert import failure_detail

                record = records[-1]
                lines = [("", failure_detail(record))]
                heading = tr("{name}失败").format(name=tr(record["task_name"]))
            self._sync_detail_page()
        else:
            item = items[key]
            task = self.child_task(key)
            owner = (item["last"] or {}).get("task_class", type(task).__name__)
            self.notice_record = next(
                (r for r in reversed(records) if r["task"] == owner), None,
            )
            label, tone, reason = states[key]
            self.title.setText(tr(item["name"]))
            self.description.setText(tr(str(getattr(task, "description", "") or "")))
            status_task = (
                self._active_child_task(self.child_entry(key), active_name)
                if label == "执行中"
                else task
            )
            status, status_tone = self.child_status(
                item, label, summary["skipped"].get(key), status_task,
            )
            self.status.setText(status)
            self.status.setStyleSheet(f"color: {theme.color(status_tone).name()};")
            self.status.setVisible(bool(status))
            self.run_task_button.setVisible(task is not None)
            self.run_task_button.setEnabled(not busy)

            substeps = list(item.get("substeps") or ())
            if label == "执行中" and len(substeps) == 1:
                substeps = [{**substeps[0], "state": "running"}]
            self.substeps.set_substeps(
                substeps, enabled=item["enabled"], busy=busy, active_name=active_name,
            )
            has_progress = bool(substeps)
            self.tabs.item("progress").setVisible(has_progress)
            if not has_progress:
                target_tab = "settings"
            elif self._tab_choice_for == key:
                target_tab = self._active_tab_key
            else:
                needs_attention = any(
                    step.get("state") in ("failed", "running", "background")
                    or (active_name and active_name in (step.get("label"), step.get("task_name")))
                    for step in substeps
                )
                target_tab = "progress" if needs_attention else "settings"
                self._tab_choice_for = key
            self._active_tab_key = target_tab
            if self.tabs.current_key() != target_tab:
                self.tabs.set_current(target_tab)

            lines = [("", tr(reason or "任务未完成"))] if tone == "danger" else []
            heading = tr("今日执行失败")
            self.show_form(key, busy)
            self._sync_detail_page()

        self.description.setVisible(bool(self.description.text()))
        self.notice.title.setText(heading)
        self.notice.set_lines(lines)
        self.notice.setVisible(bool(lines))
        latest = self.notice_record
        self.notice.report.setVisible(self.report_entry is not None and latest is not None)
        if latest is not None:
            from src.ui.failure_alert import failure_detail

            self.notice.report.setToolTip(
                tr("生成报告 · {name} · {reason}").format(
                    name=tr(latest["task_name"]), reason=failure_detail(latest))
            )
            self.notice.ignore.setToolTip(tr("标记「{name}」此条问题为已知晓").format(
                name=tr(latest["task_name"])))
        self.notice.ignore.setVisible(latest is not None)

    @staticmethod
    def _running_status(task):
        info = task_info_snapshot(task) if task else {}
        status = info.get("当前阶段") or info.get("状态") or tr("正在执行")
        return " ".join(str(status).split())[:90]

    @classmethod
    def child_status(cls, item, label, skip, task=None):
        last = item["last"] or {}
        if label == "执行中":
            return cls._running_status(task), "accent"
        if label == "待核验":
            return tr("后台 PVP · {progress}").format(progress=item["background_pvp"]), "warning"
        if label == "已完成":
            text = tr(COMPLETION.get(item["completion"], "今日已完成"))
            if (last.get("ok")
                    and last.get("finished", 0) >= task_day_start_ts(item.get("name", ""))):
                text += f" · {_clock(last['finished'])}"
            return text, "success"
        if label == "跳过":
            reason = (skip or {}).get("reason")
            text = tr(SKIP_REASONS.get(reason, "本次跳过"))
            if reason == "not_due" and skip.get("minutes") is not None:
                text += tr("，约 {minutes} 分钟后可执行").format(minutes=skip["minutes"])
            return text, "text_tertiary"
        if label == "未参与":
            return tr("未加入一键日常"), "text_tertiary"
        if label == "待执行":
            text = tr("今日未完成")
            if last.get("finished"):
                stamp = datetime.fromtimestamp(last["finished"]).strftime("%m-%d %H:%M")
                text += tr(" · 上次执行 {stamp}").format(stamp=stamp)
            return text, "text_tertiary"
        return "", "text_tertiary"
