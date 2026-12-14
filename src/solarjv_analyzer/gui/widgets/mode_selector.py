"""The Advanced tab's measurement-mode selector.

A drop-down instead of one button per mode: the button row was full at three
modes (J-V Sweep, MPP, SPO) and a fourth would not fit the sidebar.

Closed, it is a filled teal header: a "MEASUREMENT MODE" caption, the mode's
name, a chip with its short code, and a chevron. Open, each mode is a row with
its code badge, name and a one-line description; the active mode is tinted
and ticked. Everything is painted here so it can follow the design tokens;
QSS cannot draw the two-line rows or the header.

The selector only REQUESTS a mode (`mode_requested`). The window decides
whether the switch is allowed and then calls `set_current_key()`, so a refused
switch never shows the wrong mode, not even for one frame.
"""
from __future__ import annotations

from PyQt5 import QtCore, QtGui, QtWidgets

from solarjv_analyzer.gui.theme import tokens as T
from solarjv_analyzer.gui.theme.fonts import body_family, heading_family

KEY_ROLE = QtCore.Qt.UserRole + 1
CODE_ROLE = QtCore.Qt.UserRole + 2
DESCRIPTION_ROLE = QtCore.Qt.UserRole + 3

HEADER_HEIGHT = 58
ROW_HEIGHT = 56
CAPTION = "MEASUREMENT MODE"


def _font(size_px: int, weight: int = QtGui.QFont.Normal,
          family: str | None = None) -> QtGui.QFont:
    font = QtGui.QFont(family or body_family())
    font.setPixelSize(size_px)
    font.setWeight(weight)
    return font


def _translucent(color: str, alpha: int) -> QtGui.QColor:
    qcolor = QtGui.QColor(color)
    qcolor.setAlpha(alpha)
    return qcolor


def _draw_chevron(painter: QtGui.QPainter, cx: float, cy: float, color,
                  width: float = 10, height: float = 6) -> None:
    path = QtGui.QPainterPath()
    path.moveTo(cx - width / 2, cy - height / 2)
    path.lineTo(cx, cy + height / 2)
    path.lineTo(cx + width / 2, cy - height / 2)
    pen = QtGui.QPen(QtGui.QColor(color), 2)
    pen.setCapStyle(QtCore.Qt.RoundCap)
    pen.setJoinStyle(QtCore.Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawPath(path)


class _ModeRowDelegate(QtWidgets.QStyledItemDelegate):
    """One row of the open list: badge, name, description, tick if active."""

    def __init__(self, selector: "ModeSelector"):
        super().__init__(selector)
        self._selector = selector

    def sizeHint(self, option, index):
        return QtCore.QSize(option.rect.width(), ROW_HEIGHT)

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = option.rect.adjusted(6, 3, -6, -3)
        enabled = bool(index.flags() & QtCore.Qt.ItemIsEnabled)
        active = index.row() == self._selector.currentIndex()
        pointed = bool(option.state & QtWidgets.QStyle.State_Selected)

        if active or (pointed and enabled):
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(
                T.SECONDARY_CONTAINER if active else T.SURFACE_LOW))
            painter.drawRoundedRect(QtCore.QRectF(rect), T.RADIUS_SM, T.RADIUS_SM)

        badge = QtCore.QRect(rect.x() + 10, rect.center().y() - 16, 40, 32)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(T.PRIMARY if enabled else T.SURFACE_HIGH))
        painter.drawRoundedRect(QtCore.QRectF(badge), T.RADIUS_SM, T.RADIUS_SM)
        painter.setPen(QtGui.QColor(T.ON_PRIMARY if enabled else T.OUTLINE))
        painter.setFont(_font(11, QtGui.QFont.Bold, heading_family()))
        painter.drawText(badge, QtCore.Qt.AlignCenter, index.data(CODE_ROLE) or "")

        text_x = badge.right() + 12
        text_w = rect.right() - text_x - 36
        half = rect.height() // 2
        painter.setPen(QtGui.QColor(T.ON_SURFACE if enabled else T.OUTLINE))
        painter.setFont(_font(13, QtGui.QFont.DemiBold, heading_family()))
        painter.drawText(QtCore.QRect(text_x, rect.y(), text_w, half + 2),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
                         index.data(QtCore.Qt.DisplayRole) or "")
        painter.setPen(QtGui.QColor(T.ON_SURFACE_VARIANT if enabled else T.OUTLINE))
        painter.setFont(_font(12))
        metrics = QtGui.QFontMetrics(painter.font())
        painter.drawText(QtCore.QRect(text_x, rect.y() + half + 3, text_w, half),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop,
                         metrics.elidedText(index.data(DESCRIPTION_ROLE) or "",
                                            QtCore.Qt.ElideRight, text_w))

        if active:
            pen = QtGui.QPen(QtGui.QColor(T.PRIMARY), 2)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            pen.setJoinStyle(QtCore.Qt.RoundJoin)
            painter.setPen(pen)
            x, y = rect.right() - 22, rect.center().y()
            painter.drawPolyline(QtGui.QPolygonF([
                QtCore.QPointF(x - 5, y), QtCore.QPointF(x - 1, y + 4),
                QtCore.QPointF(x + 6, y - 4)]))
        painter.restore()


class ModeSelector(QtWidgets.QComboBox):
    """Drop-down of measurement modes, addressed by key ("jv", "mpp", ...)."""

    #: The operator picked `key`. Nothing has switched yet.
    mode_requested = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ModeSelector")
        self.setAccessibleName("Measurement mode")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFixedHeight(HEADER_HEIGHT)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                           QtWidgets.QSizePolicy.Fixed)
        self.setItemDelegate(_ModeRowDelegate(self))
        # Drop the list below the header instead of over it, whatever the
        # platform style prefers.
        self.setStyleSheet("QComboBox#ModeSelector { combobox-popup: 0; }")
        self.view().setStyleSheet(
            f"QListView {{ background: {T.SURFACE_LOWEST};"
            f" border: 1px solid {T.OUTLINE_VARIANT};"
            f" border-radius: {T.RADIUS_SM}px; padding: 4px; outline: none; }}")
        self.view().setMouseTracking(True)
        self.activated.connect(self._on_activated)

    # ---- building ---------------------------------------------------------
    def add_mode(self, key: str, name: str, code: str, description: str) -> None:
        self.addItem(name)
        row = self.count() - 1
        self.setItemData(row, key, KEY_ROLE)
        self.setItemData(row, code, CODE_ROLE)
        self.setItemData(row, description, DESCRIPTION_ROLE)
        self.setItemData(row, description, QtCore.Qt.ToolTipRole)

    def set_mode_enabled(self, key: str, enabled: bool, tooltip: str = "") -> None:
        """Grey out a mode that cannot run (its module is not installed)."""
        row = self.index_of(key)
        if row < 0:
            return
        item = self.model().item(row)
        item.setEnabled(enabled)
        if tooltip:
            self.setItemData(row, tooltip, QtCore.Qt.ToolTipRole)

    # ---- state --------------------------------------------------------------
    def index_of(self, key: str) -> int:
        return self.findData(key, KEY_ROLE)

    def keys(self) -> list:
        return [self.itemData(row, KEY_ROLE) for row in range(self.count())]

    def current_key(self) -> str | None:
        return self.itemData(self.currentIndex(), KEY_ROLE)

    def is_mode_enabled(self, key: str) -> bool:
        row = self.index_of(key)
        return row >= 0 and self.model().item(row).isEnabled()

    def set_current_key(self, key: str) -> None:
        """Show `key` as the active mode without requesting a switch."""
        row = self.index_of(key)
        if row < 0 or row == self.currentIndex():
            return
        blocked = self.blockSignals(True)
        try:
            self.setCurrentIndex(row)
        finally:
            self.blockSignals(blocked)
        self.update()

    def _on_activated(self, row: int) -> None:
        key = self.itemData(row, KEY_ROLE)
        if key is not None:
            self.mode_requested.emit(key)

    # ---- input --------------------------------------------------------------
    def wheelEvent(self, event):
        # Scrolling the sidebar over the header must not change the mode.
        event.ignore()

    # ---- painting -----------------------------------------------------------
    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect())
        width, height = self.width(), self.height()

        gradient = QtGui.QLinearGradient(0, 0, rect.width(), 0)
        gradient.setColorAt(0, QtGui.QColor(T.PRIMARY))
        gradient.setColorAt(1, QtGui.QColor(T.PRIMARY_CONTAINER))
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(gradient)
        painter.drawRoundedRect(rect, 12, 12)
        if self.underMouse() and self.isEnabled():
            painter.setBrush(_translucent(T.ON_PRIMARY, 16))
            painter.drawRoundedRect(rect, 12, 12)
        if self.hasFocus():
            painter.setPen(QtGui.QPen(QtGui.QColor(T.PRIMARY_FIXED_DIM), 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 11, 11)

        caption = _font(10, QtGui.QFont.Bold)
        caption.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.2)
        painter.setFont(caption)
        painter.setPen(QtGui.QColor(T.PRIMARY_FIXED_DIM))
        painter.drawText(QtCore.QRect(16, 9, width - 32, 14),
                         QtCore.Qt.AlignLeft, CAPTION)

        code = self.itemData(self.currentIndex(), CODE_ROLE) or ""
        chip_font = _font(11, QtGui.QFont.Bold)
        chip_width = QtGui.QFontMetrics(chip_font).horizontalAdvance(code) + 16
        chip = QtCore.QRectF(width - 56 - chip_width, height / 2 - 11, chip_width, 22)

        painter.setPen(QtGui.QColor(T.ON_PRIMARY))
        painter.setFont(_font(16, QtGui.QFont.DemiBold, heading_family()))
        name_width = int(chip.left()) - 16 - 8
        name = QtGui.QFontMetrics(painter.font()).elidedText(
            self.currentText(), QtCore.Qt.ElideRight, name_width)
        painter.drawText(QtCore.QRect(16, 24, name_width, 26),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, name)

        if code:
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(_translucent(T.ON_PRIMARY, 40))
            painter.drawRoundedRect(chip, 11, 11)
            painter.setPen(QtGui.QColor(T.ON_PRIMARY))
            painter.setFont(chip_font)
            painter.drawText(chip, QtCore.Qt.AlignCenter, code)

        painter.setPen(QtGui.QPen(_translucent(T.ON_PRIMARY, 60), 1))
        painter.drawLine(width - 44, 14, width - 44, height - 14)
        _draw_chevron(painter, width - 22, height / 2 + 1, T.ON_PRIMARY)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)
