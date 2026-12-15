"""Logout stops a running SPC hold or Quick JV *before* it disconnects.

`logged_out` leads to `auth_logout()`, which closes the Keithley at once;
the window's `closeEvent` (which also joins workers) only runs after that.
So `_confirm_logout` itself must abort AND join anything still talking to
the instrument, or the VISA session is closed under a `:READ?` with the
source possibly on.
"""

import logging

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets                                    # noqa: E402

from solarjv_analyzer.instruments import port_resolver as pr    # noqa: E402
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
    # Every question answered Yes: abort the run, and log out.
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "question",
        staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
    yield
    DirectoryManager._instance = None
    pr.reset_for_tests()


class _Worker:
    """A run's worker: abort() only sets a flag; wait() is the join."""

    def __init__(self, stops=True):
        self.aborted = False
        self.joined = False
        self.stops = stops          # False: still in a :READ? at the timeout

    def abort(self):
        self.aborted = True

    def wait(self, timeout_ms=None):
        self.joined = self.stops
        return self.stops

    def isRunning(self):
        return not self.joined


@pytest.fixture
def window(app):
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("operator")
    yield win
    win.close()
    win.deleteLater()
    app.processEvents()


def _joined_at_logout(window, worker):
    """Whether `worker` had been joined when `logged_out` was emitted."""
    seen = []
    window.logged_out.connect(lambda: seen.append(worker.joined))
    window._confirm_logout()
    assert seen, "logout did not go ahead"
    return seen[0]


def test_logout_joins_a_running_spc_hold_before_disconnecting(window):
    runner = window.controller.spc
    worker = _Worker()
    runner.running, runner.worker = True, worker
    try:
        assert _joined_at_logout(window, worker)
        assert worker.aborted
    finally:
        runner.running, runner.worker = False, None


@pytest.mark.parametrize("tab_name", ["spo_param_tab", "mpp_param_tab",
                                      "spc_param_tab"])
def test_logout_stops_a_quick_jv_on_every_setpoint_card(window, tab_name):
    card = getattr(window, tab_name).vmpp_card
    worker = _Worker()
    card._quick_jv_running, card._quick_jv_worker = True, worker
    try:
        assert _joined_at_logout(window, worker)
        assert worker.aborted
    finally:
        card._quick_jv_running, card._quick_jv_worker = False, None


@pytest.mark.parametrize("where", ["spc", "quick_jv"])
def test_logout_waits_out_a_run_that_has_not_stopped(window, monkeypatch, where):
    """The join timed out (a Quick JV :READ? cannot be cut short): logging
    out would close the Keithley under it, so logout is refused."""
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(
        lambda parent, title, text, *a, **k: warnings.append(title)))
    worker = _Worker(stops=False)
    emitted = []
    window.logged_out.connect(lambda: emitted.append(True))
    runner, card = window.controller.spc, window.spc_param_tab.vmpp_card
    if where == "spc":
        runner.running, runner.worker = True, worker
    else:
        card._quick_jv_running, card._quick_jv_worker = True, worker
    try:
        window._confirm_logout()
    finally:
        runner.running, runner.worker = False, None
        card._quick_jv_running, card._quick_jv_worker = False, None
    assert worker.aborted
    assert emitted == [], "logged out with the run still talking to the Keithley"
    assert warnings == ["Still Stopping"]
