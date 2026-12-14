"""Scrolling over a drop-down or a number box must not change it.

Qt's default: the wheel changes any QComboBox / QSpinBox under the pointer,
focused or not. Scrolling the sidebar past Sense Mode flipped 2-wire to
4-wire with nothing on screen to say so. One application-wide filter
(gui/wheel_guard.py) stops it and lets the panel behind scroll instead.
"""

import inspect

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402


@pytest.fixture
def app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from solarjv_analyzer.gui.wheel_guard import install_wheel_guard
    install_wheel_guard(app)
    return app


def wheel(widget, notches=-1):
    """One wheel event over `widget`, delivered the way Qt delivers it."""
    pos = QtCore.QPointF(5, 5)
    event = QtGui.QWheelEvent(
        pos, QtCore.QPointF(widget.mapToGlobal(pos.toPoint())),
        QtCore.QPoint(0, 0), QtCore.QPoint(0, 120 * notches),
        QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(widget, event)
    QtWidgets.QApplication.processEvents()


@pytest.fixture
def panel(app):
    """A drop-down, a spin box and a double spin box in a tall scroll area."""
    area = QtWidgets.QScrollArea()
    inner = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(inner)
    combo = QtWidgets.QComboBox()
    combo.addItems(["2-wire", "4-wire"])
    spin = QtWidgets.QSpinBox()
    spin.setValue(5)
    double = QtWidgets.QDoubleSpinBox()
    double.setValue(1.5)
    for widget in (combo, spin, double):
        layout.addWidget(widget)
    layout.addSpacing(3000)
    area.setWidget(inner)
    area.resize(300, 300)
    area.show()
    app.processEvents()
    yield area, combo, spin, double
    area.close()


def test_the_wheel_changes_none_of_them(panel):
    _, combo, spin, double = panel
    for widget in (combo, spin, double):
        wheel(widget)
    assert (combo.currentText(), spin.value(), double.value()) == ("2-wire", 5, 1.5)


def test_not_even_once_clicked(panel):
    """A field keeps focus after a click; the next sidebar scroll must still
    not change it."""
    _, combo, spin, _ = panel
    for widget in (combo, spin):
        widget.setFocus()
        wheel(widget)
    assert (combo.currentText(), spin.value()) == ("2-wire", 5)


def test_the_scroll_is_left_for_the_panel(panel):
    """For a real mouse or trackpad, QApplication offers an unaccepted wheel
    event to the parent next, so the panel scrolls. Events built in code are
    not passed up (Qt only propagates spontaneous ones), so offscreen this
    checks the condition for it: the field leaves the event unaccepted."""
    _, combo, spin, _ = panel
    for widget in (combo, spin):
        pos = QtCore.QPointF(5, 5)
        event = QtGui.QWheelEvent(
            pos, pos, QtCore.QPoint(0, 0), QtCore.QPoint(0, -120),
            QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase,
            False)
        QtWidgets.QApplication.sendEvent(widget, event)
        assert not event.isAccepted(), f"{type(widget).__name__} kept the scroll"


def test_the_keyboard_still_works(panel):
    _, combo, spin, _ = panel
    combo.setFocus()
    QtWidgets.QApplication.sendEvent(combo, QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_Down, QtCore.Qt.NoModifier))
    spin.setFocus()
    QtWidgets.QApplication.sendEvent(spin, QtGui.QKeyEvent(
        QtCore.QEvent.KeyPress, QtCore.Qt.Key_Up, QtCore.Qt.NoModifier))
    assert (combo.currentText(), spin.value()) == ("4-wire", 6)


def test_installing_twice_is_harmless(app, panel):
    from solarjv_analyzer.gui.wheel_guard import install_wheel_guard
    install_wheel_guard(app)
    _, combo, _, _ = panel
    wheel(combo)
    assert combo.currentText() == "2-wire"


def test_main_installs_it_before_any_window():
    import solarjv_analyzer.main as main_module
    source = inspect.getsource(main_module.main)
    assert "install_wheel_guard(app)" in source
    assert source.index("install_wheel_guard(app)") < source.index("show_login_dialog()"), \
        "installed after the first window"


def test_the_real_fields_ignore_the_wheel(app, tmp_path, monkeypatch):
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("tester")
    try:
        fields = [win.instr_tab.sense_mode,                       # instrument
                  win.spc_param_tab.compliance_input.unit,        # a unit
                  win.spc_param_tab.averages_input]               # a number
        before = [f.currentText() if isinstance(f, QtWidgets.QComboBox)
                  else f.value() for f in fields]
        for field in fields:
            wheel(field, notches=-1)
            wheel(field, notches=+1)
            wheel(field, notches=-1)
        after = [f.currentText() if isinstance(f, QtWidgets.QComboBox)
                 else f.value() for f in fields]
        assert after == before
    finally:
        win.close()
        DirectoryManager._instance = None
