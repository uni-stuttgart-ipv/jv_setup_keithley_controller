"""Logout stops every running measurement *before* it disconnects.

`logged_out` leads to `auth_logout()`, which closes the Keithley at once;
the window's `closeEvent` (which also joins workers) only runs after that.
So `_confirm_logout` itself must abort AND join anything still talking to
the instrument, or the VISA session is closed under a `:READ?` with the
source possibly on.
"""

import logging
import threading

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


@pytest.mark.parametrize("mode", ["spo", "mpp"])
def test_logout_joins_a_running_spo_or_mpp_before_disconnecting(window, mode):
    c = window.controller
    worker = _Worker()
    setattr(c, f"{mode}_running", True)
    setattr(c, f"_{mode}_worker", worker)
    try:
        assert _joined_at_logout(window, worker)
        assert worker.aborted
    finally:
        setattr(c, f"{mode}_running", False)
        setattr(c, f"_{mode}_worker", None)


class _Sweep(threading.Thread):
    """pymeasure's J-V Worker: a plain thread whose stop() sets a flag. The
    thread ends only once `release` is set (the sweep's :READ? returning)."""

    def __init__(self, ends_on_stop=True):
        super().__init__(daemon=True)
        self._stop_flag = threading.Event()
        self.release = threading.Event()
        self.ends_on_stop = ends_on_stop

    def run(self):
        self.release.wait(5)

    def stop(self):
        self._stop_flag.set()
        if self.ends_on_stop:
            self.release.set()

    def should_stop(self):
        return self._stop_flag.is_set()


def test_logout_joins_a_running_jv_sweep(window, monkeypatch):
    c = window.controller
    sweep = _Sweep()
    sweep.start()
    monkeypatch.setattr(c.manager, "_worker", sweep, raising=False)
    monkeypatch.setattr(c.manager, "abort", lambda: sweep.stop())
    c.is_busy = True
    seen = []
    window.logged_out.connect(lambda: seen.append(sweep.is_alive()))
    try:
        window._confirm_logout()
    finally:
        c.is_busy = False
    assert seen == [False], "logged out while the sweep was still running"


def test_logout_is_refused_while_a_jv_sweep_is_still_stopping(window, monkeypatch):
    monkeypatch.setattr(
        "solarjv_analyzer.gui.jv_analyzer_window.JVAnalyzerWindow._wait_for_run",
        staticmethod(lambda worker, timeout_s: worker is None))
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(
        lambda parent, title, text, *a, **k: warnings.append(title)))
    c = window.controller
    sweep = _Sweep(ends_on_stop=False)
    monkeypatch.setattr(c.manager, "_worker", sweep, raising=False)
    monkeypatch.setattr(c.manager, "abort", lambda: sweep.stop())
    emitted = []
    window.logged_out.connect(lambda: emitted.append(True))
    c.is_busy = True
    try:
        window._confirm_logout()
    finally:
        c.is_busy = False
    assert sweep.should_stop()
    assert emitted == [] and warnings == ["Still Stopping"]


def test_logout_from_a_paused_queue_does_not_abort(window, monkeypatch):
    """A paused queue: busy, but no sweep running. Manager.abort() would
    raise in a Qt slot; logout just goes ahead."""
    c = window.controller
    monkeypatch.setattr(c.manager, "_worker", None, raising=False)
    calls = []
    monkeypatch.setattr(c.manager, "abort", lambda: calls.append(1))
    emitted = []
    window.logged_out.connect(lambda: emitted.append(True))
    c.is_busy = True
    try:
        window._confirm_logout()
    finally:
        c.is_busy = False
    assert calls == [] and emitted == [True]


def _questions(monkeypatch, answer):
    asked = []

    def _question(parent, title, text, *a, **k):
        asked.append((title, text))
        return answer

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(_question))
    return asked


@pytest.mark.parametrize("mode", ["spo", "mpp", "spc", "quick_jv"])
def test_no_to_logout_leaves_the_run_running(window, monkeypatch, mode):
    """One question, asked before anything is touched: No costs nothing.
    (It used to abort first and ask "Are you sure?" last.)"""
    asked = _questions(monkeypatch, QtWidgets.QMessageBox.No)
    c, worker = window.controller, _Worker()
    card = window.spc_param_tab.vmpp_card
    if mode == "spc":
        c.spc.running, c.spc.worker = True, worker
    elif mode == "quick_jv":
        card._quick_jv_running, card._quick_jv_worker = True, worker
    else:
        setattr(c, f"{mode}_running", True)
        setattr(c, f"_{mode}_worker", worker)
    emitted = []
    window.logged_out.connect(lambda: emitted.append(True))
    try:
        window._confirm_logout()
    finally:
        c.spc.running, c.spc.worker = False, None
        card._quick_jv_running, card._quick_jv_worker = False, None
        for m in ("spo", "mpp"):
            setattr(c, f"{m}_running", False)
            setattr(c, f"_{m}_worker", None)
    assert len(asked) == 1, asked
    assert asked[0][0] == "Measurement In Progress"
    assert not worker.aborted, "the run was aborted though logout was declined"
    assert emitted == []


def test_yes_asks_once_and_names_what_is_running(window, monkeypatch):
    asked = _questions(monkeypatch, QtWidgets.QMessageBox.Yes)
    c, worker = window.controller, _Worker()
    c.spo_running, c._spo_worker = True, worker
    try:
        window._confirm_logout()
    finally:
        c.spo_running, c._spo_worker = False, None
    assert len(asked) == 1
    assert "SPO hold" in asked[0][1]
    assert worker.aborted and worker.joined


def test_idle_logout_asks_the_plain_question(window, monkeypatch):
    asked = _questions(monkeypatch, QtWidgets.QMessageBox.Yes)
    emitted = []
    window.logged_out.connect(lambda: emitted.append(True))
    window._confirm_logout()
    assert [t for t, _ in asked] == ["Confirm Logout"]
    assert emitted == [True]


def test_a_paused_queue_is_called_paused_not_running(window, monkeypatch):
    asked = _questions(monkeypatch, QtWidgets.QMessageBox.No)
    c = window.controller
    monkeypatch.setattr(c.manager, "_worker", None, raising=False)
    c.is_busy = True
    try:
        window._confirm_logout()
    finally:
        c.is_busy = False
    assert asked[0][0] == "J-V Queue Paused"
    assert "running" not in asked[0][1]


def test_two_runs_read_as_one_sentence(window, monkeypatch):
    asked = _questions(monkeypatch, QtWidgets.QMessageBox.No)
    c = window.controller
    card = window.spo_param_tab.vmpp_card
    c.mpp_running, c._mpp_worker = True, _Worker()
    card._quick_jv_running, card._quick_jv_worker = True, _Worker()
    try:
        window._confirm_logout()
    finally:
        c.mpp_running, c._mpp_worker = False, None
        card._quick_jv_running, card._quick_jv_worker = False, None
    assert asked[0][1].startswith(
        "An MPP run and a Quick JV sweep are running.")
