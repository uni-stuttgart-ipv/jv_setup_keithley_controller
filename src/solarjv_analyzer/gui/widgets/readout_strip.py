"""
A row of "Caption value" readouts that folds into aligned columns when space
runs out, instead of cutting words off.

Made for the combined view's MPP heading, which carries six live readouts
(Channel, Start, Tracked, Power, Drift, Elapsed). They fit on one line beside
the title only in a window about 1900 px wide; at the window's 1000 px minimum
the panel is under 300 px. The old row let every label shrink to zero, so Qt
clipped them mid-word ("Chann", "Sta", "Tracke").

Here each caption stays glued to its value. The strip uses the fewest lines
whose columns fit (1, then 2, then 3...), splitting the readouts evenly so
the columns line up. ``heightChanged`` tells the owner when the number of
lines changes, so the panel beside it can grow its heading by the same amount
and the two plots stay the same height.
"""

import math

from PyQt5 import QtCore, QtWidgets

from ..theme import tokens as T


class _Readout(QtWidgets.QWidget):
    """'Caption:' and its value, side by side, never separated."""

    def __init__(self, caption, value_label, parent=None):
        super().__init__(parent)
        box = QtWidgets.QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        self.caption = QtWidgets.QLabel(caption + ":")
        self.caption.setStyleSheet(
            "font-size: 11px; color: %s; background: transparent;" % T.OUTLINE)
        value_label.setStyleSheet(
            "font-size: 11px; font-weight: 600; color: %s; background: transparent;"
            % T.ON_SURFACE_VARIANT)
        box.addWidget(self.caption)
        box.addWidget(value_label)
        self.value = value_label


class ReadoutStrip(QtWidgets.QWidget):
    """Readouts laid out in as few aligned lines as fit the width."""

    heightChanged = QtCore.pyqtSignal(int)

    LINE_H = 16       # one line of 11 px text
    LINE_GAP = 2
    COLUMN_GAP = 14

    def __init__(self, parent=None):
        super().__init__(parent)
        self._readouts = []
        self._lines = 1
        sp = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                   QtWidgets.QSizePolicy.Preferred)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    def add(self, caption, value_label):
        readout = _Readout(caption, value_label, self)
        self._readouts.append(readout)
        self._relayout()
        return readout

    # -- geometry -----------------------------------------------------------

    def _plan(self, width):
        """(lines, column widths) for the fewest lines that fit ``width``."""
        widths = [r.sizeHint().width() for r in self._readouts]
        n = len(widths)
        if n == 0:
            return 1, []
        for lines in range(1, n + 1):
            cols = math.ceil(n / lines)
            col_w = [max(widths[c::cols]) for c in range(cols)]
            if sum(col_w) + self.COLUMN_GAP * (cols - 1) <= width:
                return lines, col_w
        return n, [max(widths)]

    def height_for_lines(self, lines):
        return lines * self.LINE_H + (lines - 1) * self.LINE_GAP

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.height_for_lines(self._plan(width)[0])

    def sizeHint(self):
        lines, col_w = self._plan(10 ** 6)
        width = sum(col_w) + self.COLUMN_GAP * max(0, len(col_w) - 1)
        return QtCore.QSize(width, self.height_for_lines(lines))

    def minimumSizeHint(self):
        # Zero width: the strip must not set the panel's minimum, or the
        # splitter between the two plots drifts off 50/50.
        return QtCore.QSize(0, self.LINE_H)

    def lines(self):
        return self._lines

    # -- layout -------------------------------------------------------------

    def event(self, event):
        # A value's text changed: its width may have too.
        if event.type() == QtCore.QEvent.LayoutRequest:
            self._relayout()
        return super().event(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout()

    def _relayout(self):
        lines, col_w = self._plan(self.width())
        cols = len(col_w)
        for i, readout in enumerate(self._readouts):
            row, col = divmod(i, cols) if cols else (0, 0)
            x = sum(col_w[:col]) + self.COLUMN_GAP * col
            y = row * (self.LINE_H + self.LINE_GAP)
            hint = readout.sizeHint()
            readout.setGeometry(x, y, hint.width(), self.LINE_H)
        if lines != self._lines:
            self._lines = lines
            self.updateGeometry()
            self.heightChanged.emit(self.height_for_lines(lines))


class TitledReadouts(QtWidgets.QWidget):
    """A plot heading: the title, with the readouts beside it, or under it
    when beside it they would take more than ``MAX_BESIDE`` lines (a narrow
    window). ``heightChanged`` reports the height the heading needs."""

    heightChanged = QtCore.pyqtSignal(int)

    MAX_BESIDE = 3
    TITLE_GAP = 10

    def __init__(self, title_label, title_height, parent=None):
        super().__init__(parent)
        self.title = title_label
        self.title.setParent(self)
        self.title.setFixedHeight(title_height)
        self.strip = ReadoutStrip(self)
        self._title_h = title_height
        self._pad = (title_height - ReadoutStrip.LINE_H) // 2
        self._needed = title_height
        self.beside = True
        self.strip.heightChanged.connect(lambda _h: self._place())

    def add(self, caption, value_label):
        readout = self.strip.add(caption, value_label)
        self._place()
        return readout

    def needed_height(self):
        return self._needed

    def minimumSizeHint(self):
        return QtCore.QSize(0, self._title_h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def _place(self):
        width = self.width()
        tw = self.title.sizeHint().width()
        self.title.setGeometry(0, 0, tw, self._title_h)
        beside_w = max(0, width - tw - self.TITLE_GAP)
        lines = self.strip._plan(beside_w)[0]
        self.beside = lines <= self.MAX_BESIDE
        if self.beside:
            strip_h = self.strip.height_for_lines(lines)
            self.strip.setGeometry(tw + self.TITLE_GAP, self._pad, beside_w, strip_h)
            needed = max(self._title_h, strip_h + 2 * self._pad)
        else:
            lines = self.strip._plan(width)[0]
            strip_h = self.strip.height_for_lines(lines)
            self.strip.setGeometry(0, self._title_h, width, strip_h)
            needed = self._title_h + strip_h + self._pad
        if needed != self._needed:
            self._needed = needed
            self.heightChanged.emit(needed)
