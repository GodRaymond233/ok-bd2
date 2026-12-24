"""Make the Tasks page filter TabStrip wrap cleanly instead of crushing tabs."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLayout,
    QLayoutItem,
    QSizePolicy,
    QWidget,
    QWidgetItem,
)

SEPARATOR_OBJECT_NAME = "tabSeparator"
PILL_MARGIN = 3
PILL_H_SPACING = 4
PILL_V_SPACING = 4
FIRST_ROW_MIN_HEIGHT = 36


def _is_separator(item: QLayoutItem) -> bool:
    widget = item.widget()
    return widget is not None and widget.objectName() == SEPARATOR_OBJECT_NAME


def _item_active(item: QLayoutItem) -> bool:
    widget = item.widget()
    if widget is None:
        return True
    if widget.objectName() == SEPARATOR_OBJECT_NAME:
        return True
    return not widget.isHidden()


class TabFlowLayout(QLayout):
    """Row-wrapping layout compatible with ok-script's ``TabStrip`` API.

    When all tabs fit on one row, ``TabStrip`` keeps its compact single-row size
    and divider. When the window is narrower, tabs wrap onto additional rows at
    their full ``sizeHint()`` width and boundary dividers are hidden so no tab
    label or count badge is ever clipped.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        margin: int = PILL_MARGIN,
        h_spacing: int = PILL_H_SPACING,
        v_spacing: int = PILL_V_SPACING,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_spacing = h_spacing
        self._v_spacing = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def insertWidget(
        self,
        index: int,
        widget: QWidget,
        stretch: int = 0,
        alignment: Qt.AlignmentFlag | None = None,
    ) -> None:
        del stretch
        self.addChildWidget(widget)
        item = QWidgetItem(widget)
        if alignment:
            item.setAlignment(alignment)
        pos = max(0, min(index, len(self._items)))
        self._items.insert(pos, item)
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            self.invalidate()
            return item
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, max(1, width), 0), apply_geometry=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, apply_geometry=True)

    def sizeHint(self) -> QSize:
        margins = self.contentsMargins()
        active = [item for item in self._items if _item_active(item)]
        width = 0
        height = 0
        visible_count = 0
        for index, item in enumerate(active):
            if _is_separator(item):
                has_prev = visible_count > 0
                has_next = any(not _is_separator(other) for other in active[index + 1:])
                if not (has_prev and has_next):
                    continue
            hint = item.sizeHint()
            if visible_count:
                width += self._h_spacing
            width += hint.width()
            height = max(height, hint.height())
            visible_count += 1
        return QSize(
            width + margins.left() + margins.right(),
            height + margins.top() + margins.bottom(),
        )

    def minimumSize(self) -> QSize:
        margins = self.contentsMargins()
        max_w = 0
        max_h = 0
        for item in self._items:
            if not _item_active(item) or _is_separator(item):
                continue
            hint = item.sizeHint()
            max_w = max(max_w, hint.width())
            max_h = max(max_h, hint.height())
        return QSize(
            max_w + margins.left() + margins.right(),
            max_h + margins.top() + margins.bottom(),
        )

    def _do_layout(self, rect: QRect, *, apply_geometry: bool) -> int:
        margins = self.contentsMargins()
        inner = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        available_w = max(1, inner.width())
        active = [item for item in self._items if _item_active(item)]

        rows: list[list[tuple[QLayoutItem, int, int]]] = []
        current_row: list[tuple[QLayoutItem, int, int]] = []
        row_x = 0

        for idx, item in enumerate(active):
            hint = item.sizeHint()
            item_w = min(hint.width(), available_w)
            item_h = hint.height()

            if _is_separator(item):
                next_tab = next(
                    (other for other in active[idx + 1:] if not _is_separator(other)),
                    None,
                )
                if not current_row or next_tab is None:
                    if apply_geometry:
                        self._hide_separator(item)
                    continue
                next_w = min(next_tab.sizeHint().width(), available_w)
                needed = self._h_spacing + item_w + self._h_spacing + next_w
                if row_x + needed <= available_w:
                    current_row.append((item, item_w, item_h))
                    row_x += self._h_spacing + item_w
                elif apply_geometry:
                    self._hide_separator(item)
                continue

            step_w = (self._h_spacing + item_w) if current_row else item_w
            if current_row and row_x + step_w > available_w:
                rows.append(current_row)
                current_row = [(item, item_w, item_h)]
                row_x = item_w
            else:
                current_row.append((item, item_w, item_h))
                row_x += step_w

        if current_row:
            rows.append(current_row)

        y = inner.y()
        for row_idx, row in enumerate(rows):
            if row_idx:
                y += self._v_spacing
            row_height = max(h for _, _, h in row)
            x = inner.x()
            for item_idx, (item, item_w, item_h) in enumerate(row):
                if item_idx:
                    x += self._h_spacing
                if apply_geometry:
                    widget = item.widget()
                    if _is_separator(item) and widget is not None and not widget.isVisible():
                        widget.setVisible(True)
                    item_y = y + (row_height - item_h) // 2
                    item.setGeometry(QRect(QPoint(x, item_y), QSize(item_w, item_h)))
                x += item_w
            y += row_height

        return y - rect.y() + margins.bottom()

    @staticmethod
    def _hide_separator(item: QLayoutItem) -> None:
        widget = item.widget()
        if widget is not None and widget.isVisible():
            widget.setVisible(False)
        item.setGeometry(QRect(0, 0, 0, 0))


def apply_filter_wrap(tasks_page: QWidget | None) -> bool:
    """Install ``TabFlowLayout`` onto a ``TasksPage``'s pill filter strip (idempotent).

    Assumes ``tasks_page`` exposes ``filter_tabs`` and optionally a top ``QHBoxLayout``
    containing ``title_label``; safely returns ``False`` when the host page lacks them.

    @param tasks_page Host ``TasksPage`` widget, or ``None``.
    @returns ``True`` when the wrapping layout is installed, ``False`` if degraded safely.
    """

    strip = getattr(tasks_page, "filter_tabs", None)
    if strip is None:
        return False
    if isinstance(strip.layout(), TabFlowLayout):
        return True

    old_layout = strip.layout()
    preserved: list[tuple[QWidget, Qt.AlignmentFlag]] = []
    if old_layout is not None:
        while old_layout.count():
            item = old_layout.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                preserved.append((widget, item.alignment()))
        # Reparent the old layout onto a temporary widget so Qt releases ownership cleanly.
        holder = QWidget()
        holder.setLayout(old_layout)
        holder.deleteLater()

    flow = TabFlowLayout(strip)
    for widget, alignment in preserved:
        flow.insertWidget(flow.count(), widget, 0, alignment)
    strip.setLayout(flow)

    policy = QSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
    policy.setHeightForWidth(True)
    strip.setSizePolicy(policy)

    page_layout = tasks_page.layout()
    top_item = page_layout.itemAt(0) if page_layout is not None and page_layout.count() else None
    top_layout = top_item.layout() if top_item is not None else None
    title_label = getattr(tasks_page, "title_label", None)
    if isinstance(top_layout, QHBoxLayout) and title_label is not None:
        title_label.setMinimumHeight(FIRST_ROW_MIN_HEIGHT)
        top_layout.setAlignment(title_label, Qt.AlignmentFlag.AlignTop)
        top_layout.setAlignment(strip, Qt.AlignmentFlag.AlignTop)

    strip.updateGeometry()
    tasks_page.updateGeometry()
    return True


def install_task_filter_wrap(window) -> bool:
    """Apply filter-tab wrapping to the main window's Tasks page if present.

    @param window Main window optionally exposing ``tasks_page``.
    @returns ``True`` when applied, ``False`` if ``tasks_page`` or ``filter_tabs`` is absent.
    """

    return apply_filter_wrap(getattr(window, "tasks_page", None))
