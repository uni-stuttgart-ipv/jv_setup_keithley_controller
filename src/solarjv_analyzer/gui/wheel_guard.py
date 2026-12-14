"""The mouse wheel never changes a drop-down or a number box.

Qt's default is that the wheel changes any QComboBox or QAbstractSpinBox
under the pointer, clicked or not. Scrolling a sidebar past Sense Mode flipped
2-wire to 4-wire, and past a unit selector turned "10 mA" into "0.01 A", with
nothing on screen to say why the next run was different.

One application-wide filter, installed once in main.py, covers every such
field in every window, present and future. The wheel event is ignored, so
Qt passes it on to the parent and the panel behind scrolls instead. Values
are still picked by clicking, typing or the arrow keys; an open drop-down's
list is a separate view and still scrolls.
"""

from PyQt5 import QtCore, QtWidgets

_GUARDED = (QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox)


class _WheelGuard(QtCore.QObject):
    def eventFilter(self, obj, event):                    # noqa: N802
        if event.type() == QtCore.QEvent.Wheel and isinstance(obj, _GUARDED):
            # Not accepted, so QApplication offers it to the parent next:
            # the scroll area scrolls as if the field were not there.
            event.ignore()
            return True
        return False


def install_wheel_guard(app: QtWidgets.QApplication) -> None:
    """Install the filter on `app`. Calling it again does nothing."""
    if getattr(app, "_wheel_guard", None) is None:
        app._wheel_guard = _WheelGuard(app)      # parented: lives with the app
        app.installEventFilter(app._wheel_guard)
