"""Shared Qt widgets and layout helpers across native UI tabs and dialogs."""

from __future__ import annotations

from ok.ui.qt.kit import Label, theme
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget


class Hairline(QWidget):
    """1-pixel horizontal theme-aware separator line inside cards and dialogs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        theme.changed.connect(self.update)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.color("separator"))


class ElidedLabel(Label):
    """A single-line label that shrinks gracefully to keep adjacent actions visible."""

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint

    def paintEvent(self, event):
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width())
        painter = QPainter(self)
        self.style().drawItemText(
            painter,
            rect,
            Qt.AlignLeft | Qt.AlignVCenter,
            self.palette(),
            self.isEnabled(),
            text,
            self.foregroundRole(),
        )


def clear_layout(layout) -> None:
    """Remove and schedule deletion for all child widgets currently inside ``layout``."""
    while layout.count():
        item = layout.takeAt(0)
        if widget := item.widget():
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
