import sqlite3
from functools import partial

from ok import og
from ok.ui.qt.kit import Button, ComboBox, Label, Table, theme
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHeaderView,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from src.task_guides import GUIDE_ROOT, GUIDES
from src.tasks.quick_hunt_plan import PLAN_KEY
from src.tasks.TradeInventoryTask import read_inventory_report
from src.ui.hide_config_rows import mark_hidden_config_keys
from src.ui.quick_hunt_plan_editor import QuickHuntPlanDialog


class GuideDialog(QDialog):
    def __init__(self, guide, parent=None):
        super().__init__(parent)
        title, stem, _ = guide
        self.setWindowTitle(title)
        self.resize(800, 620)
        browser = QTextBrowser(self)
        browser.setOpenLinks(False)
        source = GUIDE_ROOT / f"{stem}.md"
        browser.document().setBaseUrl(QUrl.fromLocalFile(str(source)))
        try:
            browser.setMarkdown(source.read_text("utf-8"))
        except OSError as error:
            browser.setPlainText(f"无法读取任务指南：{error}")
        layout = QVBoxLayout(self)
        layout.addWidget(browser)
        theme.install(self)


class TradeInventoryDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("跑商库存")
        self.resize(650, 460)
        layout = QVBoxLayout(self)
        self.days = ComboBox()
        self.summary = Label()
        self.table = Table(0, 3)
        self.table.setHorizontalHeaderLabels(["商品", "库存", "较前次变化"])
        self.table.setEditTriggers(Table.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for widget in (self.days, self.summary, self.table):
            layout.addWidget(widget)
        self.refresh()
        self.days.currentTextChanged.connect(self.refresh)
        theme.install(self)

    def refresh(self, day=""):
        try:
            report = read_inventory_report(day or None)
        except (OSError, ValueError, sqlite3.Error) as error:
            self.table.setRowCount(0)
            self.summary.setText(f"库存读取失败：{error}")
            return
        if not self.days.count():
            self.days.addItems(report["days"])
        comparison = report["comparison_day"]
        self.summary.setText(f"对比日期 {comparison}" if comparison else
                             ("首次盘点" if report["items"] else "暂无库存盘点记录"))
        self.table.setRowCount(len(report["items"]))
        for row, item in enumerate(report["items"]):
            change = item["quantity_change"]
            for col, value in enumerate((item["name"], str(item["quantity"]),
                                         "—" if change is None else f"{change:+d}")):
                self.table.setItem(row, col, QTableWidgetItem(value))


class ResolutionDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        from src.window_resolution import DEFAULT_MANUAL_RESOLUTION, MANUAL_RESOLUTIONS

        self.setWindowTitle("游戏窗口校准")
        self.sizes = ComboBox()
        for width, height in MANUAL_RESOLUTIONS:
            self.sizes.addItem(f"{width} × {height}", (width, height))
        self.sizes.setCurrentIndex(MANUAL_RESOLUTIONS.index(DEFAULT_MANUAL_RESOLUTION))
        self.status = Label("选择游戏客户区分辨率。", word_wrap=True)
        apply = Button("调整窗口", variant="primary")
        apply.clicked.connect(self.resize_game)
        layout = QVBoxLayout(self)
        for widget in (self.sizes, self.status, apply):
            layout.addWidget(widget)
        theme.install(self)

    def resize_game(self):
        from src.window_resolution import resize_game_window

        if og.app.start_controller.starting:
            self.status.setText("请先等待游戏启动完成。")
            return
        if og.device_manager.uses_child_session():
            self.status.setText("子会话分辨率由连接设置管理。")
            return
        try:
            result = resize_game_window(
                og.device_manager, tuple(self.sizes.currentData()), executor=og.executor,
            )
        except (RuntimeError, OSError) as error:
            self.status.setText(str(error))
        else:
            self.status.setText(f"游戏客户区　{result.width} × {result.height}")


def open_dialog(factory, args, checked=False):
    dialog = factory(*args, parent=QApplication.activeWindow())
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()


def install_task_actions(executor):
    for task in (*executor.onetime_tasks, *executor.trigger_tasks):
        name = type(task).__name__
        if guide := GUIDES.get(name):
            task.config_type["使用指南"] = {
                "type": "button", "callback": partial(open_dialog, GuideDialog, (guide,)),
            }
        if name in {"QuickHuntTask", "DailySettlementTask"}:
            task.config_type[PLAN_KEY] = {"hidden": True}
            task.config_type["编辑刷取方案"] = {
                "type": "button",
                "callback": partial(open_dialog, QuickHuntPlanDialog, (task.config, task)),
            }
        if name == "MapTradeTask":
            task.config_type["查看库存"] = {
                "type": "button", "callback": partial(open_dialog, TradeInventoryDialog, ()),
            }
        mark_hidden_config_keys(task)
