"""
What stands in for a "Channel Selection" card while the MUX is bypassed.

With "Bypass MUX" on, the cell is wired straight to the Keithley, so there
are no channels to pick. Every channel card in the window (J-V, Combined,
SPO, MPP, SPC) is hidden and this card is shown in its place, saying what
will be measured and how to get the channels back.

The swap is by visibility only: the channel card keeps its state, so
switching the bypass off brings back exactly what was selected before.
"""

from PyQt5 import QtWidgets

#: The title every channel card shares. The window finds every channel card
#: by it (and `CombinedTab` its own, with the same literal).
CHANNEL_CARD_TITLE = "Channel Selection"

_TEXT = ("Bypass MUX is on: the cell wired straight to the Keithley is "
         "measured, and its reports say Direct. Switch Bypass MUX off in the "
         "Instrument tab to choose MUX channels again.")


class DirectChannelCard(QtWidgets.QGroupBox):
    """The "Channel" card shown while the MUX is bypassed."""

    def __init__(self, parent=None):
        # Not CHANNEL_CARD_TITLE: code that looks a channel card up by its
        # title must never find this one.
        super().__init__("Channel: Direct", parent)
        layout = QtWidgets.QVBoxLayout(self)
        self.note = QtWidgets.QLabel(_TEXT)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.hide()


def place_beside(card: QtWidgets.QWidget) -> DirectChannelCard:
    """Put a hidden `DirectChannelCard` straight after `card` in its layout.

    Handles the two layouts channel cards live in: a form row spanning both
    columns, and a vertical box.
    """
    parent = card.parentWidget()
    layout = parent.layout() if parent is not None else None
    direct = DirectChannelCard(parent)
    if isinstance(layout, QtWidgets.QFormLayout):
        row, _role = layout.getWidgetPosition(card)
        layout.insertRow(row + 1, direct)
    elif isinstance(layout, QtWidgets.QBoxLayout):
        layout.insertWidget(layout.indexOf(card) + 1, direct)
    else:
        raise TypeError(f"no way to place a card in {type(layout).__name__}")
    return direct
