"""The "Bypass MUX" checkbox in the Instrument tab (GitHub issue 21).

A cell (e.g. a tandem) wired straight to the Keithley is measured with no
MUX. The switch lives on both Instrument tabs (Combined, and Advanced, which
every Advanced mode shares), and the two always agree. Switching it on asks
for confirmation; meanwhile it hides the MUX and switches its relays off off
the GUI thread. Confirmed, it swaps every channel card
for a "Direct" card and greys the MUX light. It is refused during a run and
never saved: every new window - every login - starts with it off.
"""
import logging
import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets                                    # noqa: E402

from solarjv_analyzer.gui.theme import tokens                  # noqa: E402
from solarjv_analyzer.instruments import port_resolver as pr    # noqa: E402
from solarjv_analyzer.instruments.instrument_manager import (   # noqa: E402
    InstrumentManager,
)
from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def clean_logging():
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    yield
    from solarjv_analyzer.gui.widgets import log_panel as module
    module.reset_for_tests()
    for handler in list(root.handlers):
        if handler not in saved:
            root.removeHandler(handler)
    for handler in saved:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level)


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    pr.reset_for_tests()
    monkeypatch.setattr(pr, "settings_path",
                        lambda: str(tmp_path / ".solarjv" / "config.json"))
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    yield
    DirectoryManager._instance = None
    pr.reset_for_tests()


class _Messages(list):
    """Dialogs shown, as (kind, title, text). `answer` replies to questions."""
    answer = QtWidgets.QMessageBox.Yes


@pytest.fixture
def messages(monkeypatch):
    shown = _Messages()
    for kind in ("information", "warning"):
        monkeypatch.setattr(
            QtWidgets.QMessageBox, kind,
            staticmethod(lambda parent, title, text, *a, k=kind, **kw:
                         shown.append((k, title, text))))

    def _question(parent, title, text, *a, **kw):
        shown.append(("question", title, text))
        return shown.answer

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(_question))
    return shown


def _warnings(messages):
    return [m for m in messages if m[0] != "question"]


class _Serial:
    is_open = True
    port = "COM7"

    def close(self):
        self.is_open = False


class _Mux:
    def __init__(self):
        self.ser = _Serial()
        self.off = []

    def open_all(self, channels=range(1, 7)):
        self.off.extend(channels)
        return []

    def close(self):
        self.ser.close()


def _window(app, manager=None):
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    return JVAnalyzerWindow("yaman3397", instrument_manager=manager)


@pytest.fixture
def window(app):
    win = _window(app)
    yield win
    thread = getattr(win, "_mux_release_thread", None)
    if thread is not None:
        thread.wait(5000)
    win.close()
    win.deleteLater()
    app.processEvents()


def _tick(window, tab, on=True):
    tab.bypass_mux.setChecked(on)
    thread = window._mux_release_thread
    if thread is not None:
        thread.wait(5000)
    QtWidgets.QApplication.processEvents()


def test_both_instrument_tabs_have_the_switch_and_stay_in_step(window, messages):
    from solarjv_analyzer.gui.widgets.toggle_switch import ToggleSwitch
    for tab in (window.instr_tab, window.combined_instr_tab):
        assert isinstance(tab.bypass_mux, ToggleSwitch)
        assert not tab.bypass_mux.isChecked()
    _tick(window, window.combined_instr_tab)
    assert window.instr_tab.bypass_mux.isChecked()
    assert window.instrument_manager.mux_bypassed
    _tick(window, window.instr_tab, False)
    assert not window.combined_instr_tab.bypass_mux.isChecked()
    assert not window.instrument_manager.mux_bypassed
    assert [m[0] for m in messages] == ["question"], "only switching on asks"
    assert "disconnect the MUX board" in messages[0][2]


def test_cancel_puts_everything_back(window, messages):
    messages.answer = QtWidgets.QMessageBox.Cancel
    _tick(window, window.instr_tab)
    assert not window.instrument_manager.mux_bypassed
    for tab in (window.instr_tab, window.combined_instr_tab):
        assert not tab.bypass_mux.isChecked()
    for card, direct in window._direct_channel_cards:
        assert not card.isHidden() and direct.isHidden()
    assert window.mux_light.toolTip() != "MUX: Bypassed"


def test_the_relays_switch_off_while_the_question_is_open(window, messages,
                                                         monkeypatch):
    """The confirmation is the operator's reading time; the ~3 s release
    has already started under it."""
    mux = _Mux()
    window.instrument_manager.mux = mux
    seen = {}

    def _question(parent, title, text, *a, **kw):
        window._mux_release_thread.wait(5000)
        seen["off_during_question"] = list(mux.off)
        return QtWidgets.QMessageBox.Yes

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(_question))
    _tick(window, window.instr_tab)
    assert seen["off_during_question"] == [1, 2, 3, 4, 5, 6]


def test_ticking_switches_the_relays_off_and_releases_the_mux(window, messages):
    mux = _Mux()
    window.instrument_manager.mux = mux
    _tick(window, window.instr_tab)
    assert mux.off == [1, 2, 3, 4, 5, 6]
    assert not mux.ser.is_open
    assert window.instrument_manager.mux is None
    assert _warnings(messages) == []


def test_no_false_alarm_on_a_rig_with_no_mux(window, messages):
    """The startup connect failed (no MUX plugged in), leaving a controller
    whose port never opened. Switching the bypass on must not warn that six
    relays are stuck."""
    from solarjv_analyzer.instruments.mux_controller import MuxController
    window.instrument_manager.mux = MuxController(port="COM99")
    _tick(window, window.instr_tab)
    assert _warnings(messages) == []


def test_a_relay_that_stays_on_is_reported(window, messages):
    mux = _Mux()
    mux.open_all = lambda channels=range(1, 7): [4]
    window.instrument_manager.mux = mux
    _tick(window, window.instr_tab)
    warnings = _warnings(messages)
    assert [m[1] for m in warnings] == ["MUX relays"]
    assert "4" in warnings[0][2]
    assert messages[0][0] == "question", "the warning waits for the question"


def test_every_channel_card_gives_way_to_a_direct_card(window, messages):
    """J-V, Combined, SPO, MPP and SPC each have a channel card."""
    pairs = window._direct_channel_cards
    assert len(pairs) >= 5, [c.parentWidget() for c, _ in pairs]
    _tick(window, window.instr_tab)
    for card, direct in pairs:
        assert card.isHidden() and not direct.isHidden()
        assert "Direct" in direct.note.text()
    _tick(window, window.instr_tab, False)
    for card, direct in pairs:
        assert not card.isHidden() and direct.isHidden()


def test_the_mux_light_is_grey_and_says_bypassed(window, messages):
    _tick(window, window.instr_tab)
    assert tokens.OUTLINE_VARIANT in window.mux_light.styleSheet()
    assert window.mux_light.toolTip() == "MUX: Bypassed"
    _tick(window, window.instr_tab, False)
    assert window.mux_light.toolTip() in ("MUX: Connected", "MUX: Not connected")


@pytest.mark.parametrize("flag", ["is_busy", "spo_running", "mpp_running",
                                  "spc_running", "_combined_mode"])
def test_refused_while_a_measurement_is_queued_or_running(
        window, messages, flag, monkeypatch):
    controller = window.controller
    if isinstance(getattr(type(controller), flag, None), property):
        monkeypatch.setattr(type(controller), flag, property(lambda self: True))
    else:
        monkeypatch.setattr(controller, flag, True)
    _tick(window, window.instr_tab)
    assert not window.instrument_manager.mux_bypassed
    assert not window.instr_tab.bypass_mux.isChecked()
    assert not window.combined_instr_tab.bypass_mux.isChecked()
    assert [m[0] for m in messages] == ["information"]


def test_a_new_window_starts_with_the_bypass_off(app, messages):
    """Logging out and back in builds a new window on the SAME manager, so
    the window, not the manager, has to put the bypass back."""
    manager = InstrumentManager()
    manager.set_mux_bypass(True)
    win = _window(app, manager)
    try:
        assert not manager.mux_bypassed
        assert not win.instr_tab.bypass_mux.isChecked()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_the_bypass_is_never_saved(window, messages):
    _tick(window, window.instr_tab)
    path = pr.settings_path()
    assert not os.path.exists(path) or "bypass" not in open(path).read().lower()


def test_the_combined_mpp_readout_says_direct(window):
    c = window.controller
    c._run_direct = True
    c._show_combined_mpp_setpoint(1, -0.85)
    assert window.combined_mpp_channel.text() == "Direct"
    c._run_direct = False
    c._show_combined_mpp_setpoint(3, -0.85)
    assert window.combined_mpp_channel.text() == "Ch 3"


def test_a_relay_warning_after_cancel_gives_mux_advice(window, messages,
                                                       monkeypatch):
    """The release ran while the question was open, a relay stayed on, and
    the operator cancelled: the advice is about the MUX, not a direct cell."""
    mux = _Mux()
    mux.open_all = lambda channels=range(1, 7): [2]
    window.instrument_manager.mux = mux

    def _question(parent, title, text, *a, **kw):
        window._mux_release_thread.wait(5000)
        QtWidgets.QApplication.processEvents()      # deliver `released`
        messages.append(("question", title, text))
        return QtWidgets.QMessageBox.Cancel

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(_question))
    _tick(window, window.instr_tab)
    warnings = _warnings(messages)
    assert [m[1] for m in warnings] == ["MUX relays"]
    assert "directly wired cell" not in warnings[0][2]
    assert "next run" in warnings[0][2]


def test_the_mpp_readout_says_direct_when_bypassed(window, messages):
    _tick(window, window.instr_tab)
    window.mpp_widget.start_mpp()
    assert window.mpp_widget.channel_label.text() == "Direct"
    window.mpp_widget._running = False
