"""Small composites the pages are built from.

Styling is done through object names and dynamic properties picked up by the
stylesheet in `theme`, so these classes only arrange things.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import repolish


def label(text: str = "", name: str | None = None, wrap: bool = False, selectable: bool = False) -> QLabel:
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    if selectable:
        widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return widget


def button(text: str, slot=None, primary: bool = False, name: str | None = None, tip: str = "") -> QPushButton:
    widget = QPushButton(text)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if name:
        widget.setObjectName(name)
    if primary:
        widget.setProperty("primary", True)
    if tip:
        widget.setToolTip(tip)
    if slot is not None:
        widget.clicked.connect(slot)
    return widget


def set_primary(widget: QPushButton, primary: bool = True, danger: bool = False) -> None:
    widget.setProperty("primary", primary and not danger)
    widget.setProperty("danger", danger)
    repolish(widget)


def row(*widgets, spacing: int = 8, stretch_at: int | None = None) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(spacing)
    layout.setContentsMargins(0, 0, 0, 0)
    for index, item in enumerate(widgets):
        if item is None:
            layout.addStretch(1)
        elif isinstance(item, QWidget):
            layout.addWidget(item)
        else:
            layout.addLayout(item)
        if stretch_at == index:
            layout.setStretch(index, 1)
    return layout


class Badge(QLabel):
    """A pill with a tone: ok, warn, bad, busy or neutral."""

    def __init__(self, text: str = "", tone: str = "neutral"):
        super().__init__(text)
        self.setObjectName("badge")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set(text, tone)

    def set(self, text: str, tone: str = "neutral") -> None:
        self.setText(text)
        self.setProperty("tone", tone)
        repolish(self)


class Card(QFrame):
    """A rounded surface with an optional title and a vertical body."""

    def __init__(self, title: str = "", subtitle: str = "", spacing: int = 10):
        super().__init__()
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 16)
        self.body.setSpacing(spacing)
        if title:
            self.body.addWidget(label(title, "sectionTitle"))
        if subtitle:
            self.body.addWidget(label(subtitle, "hint", wrap=True))

    def add(self, item):
        if isinstance(item, QWidget):
            self.body.addWidget(item)
        else:
            self.body.addLayout(item)
        return item


class StatTile(QFrame):
    """A label, a large value and a one-line detail, for the overview grid."""

    def __init__(self, caption: str):
        super().__init__()
        self.setObjectName("tile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(4)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(label(caption, "tileLabel"))
        header.addStretch(1)
        self.badge = Badge("", "neutral")
        self.badge.hide()
        header.addWidget(self.badge)
        layout.addLayout(header)
        self.value = label("—", "tileValue")
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.value)
        self.detail = label("", "tileDetail", wrap=True)
        layout.addWidget(self.detail)
        layout.addStretch(1)

    def set(self, value: str, detail: str = "", status: tuple[str, str] | None = None) -> None:
        self.value.setText(value)
        self.detail.setText(detail)
        if status:
            self.badge.set(*status)
            self.badge.show()
        else:
            self.badge.hide()


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(label(title, "pageTitle"))
        if subtitle:
            text.addWidget(label(subtitle, "pageSubtitle", wrap=True))
        layout.addLayout(text, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        layout.addLayout(self.actions)

    def add_action(self, widget: QWidget) -> QWidget:
        self.actions.addWidget(widget)
        return widget


class Page(QWidget):
    """A scrollable page body with a header, used by every panel section."""

    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(28, 24, 28, 20)
        self.layout_.setSpacing(16)
        self.header = PageHeader(title, subtitle)
        self.layout_.addWidget(self.header)

    def add(self, item, stretch: int = 0):
        if isinstance(item, QWidget):
            self.layout_.addWidget(item, stretch)
        else:
            self.layout_.addLayout(item, stretch)
        return item
