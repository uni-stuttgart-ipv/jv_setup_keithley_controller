"""SPC as a mode of the real window: selector, run guards, start, report.

The instrument side is pinned in tests/spc; this checks the wiring that
makes an SPC run behave like SPO and MPP in the window -- most of all that
every shared "is anything running?" guard sees it.
"""

import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402

ADVANCED = 1


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("tester")
    win._on_mode_button_click(ADVANCED)
    app.processEvents()
    yield win
    win.close()
    DirectoryManager._instance = None


@pytest.fixture
def warnings_shown(monkeypatch):
    shown = []
    for name in ("warning", "information"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name,
                            lambda *a, **k: shown.append(a[1:3]))
    return shown


def pick(window, key):
    selector = window.mode_selector
    selector.setCurrentIndex(selector.index_of(key))
    selector.activated.emit(selector.currentIndex())


def ready(window, size="1.5"):
    window.file_panel.filename_input.setText("cellA")
    window.spc_param_tab.vmpp_card.vmpp_input.setText(size)


# --- the mode ---------------------------------------------------------------

def test_spc_is_the_fourth_mode(window):
    assert window.mode_selector.keys() == ["jv", "mpp", "spo", "spc"]
    assert window.mode_selector.is_mode_enabled("spc")


def test_choosing_spc_shows_its_tab_view_and_buttons(window):
    pick(window, "spc")

    assert window._active_mode == "spc"
    for part in ("spc_param_tab", "spc_display", "spc_start_button",
                 "spc_abort_button"):
        assert getattr(window, part).isVisibleTo(window), part
    for part in ("spo_param_tab", "spo_display", "spo_start_button"):
        assert not getattr(window, part).isVisibleTo(window), part
    # The J-V queue's run control stays the J-V pair: SPC runs its own.
    assert window.active_run_controls() == (window.queue_button,
                                            window.abort_button)


def test_the_folder_is_spc_and_the_shared_mode_is_restored(window):
    pick(window, "spc")
    folder = window.file_panel.directory_input.text()
    assert os.path.basename(folder) == "SPC"
    assert window.dir_manager.mode == "JV", "the singleton was left on SPC"


def test_start_needs_a_filename_and_a_hold_current(window):
    pick(window, "spc")
    assert not window.spc_start_button.isEnabled()

    window.file_panel.filename_input.setText("cellA")
    assert not window.spc_start_button.isEnabled(), "no hold current yet"

    window.spc_param_tab.vmpp_card.vmpp_input.setText("1.5")
    assert window.spc_start_button.isEnabled()

    window.spc_param_tab.vmpp_card.vmpp_input.setText("-1.5")
    assert not window.spc_start_button.isEnabled(), "a typed sign is refused"


# --- an SPC run is seen by every shared guard ---------------------------------

@pytest.fixture
def spc_running(window):
    pick(window, "spc")                    # in SPC mode, then a run starts
    window.controller.spc.running = True
    window.controller.is_busy = True
    yield window
    window.controller.spc.running = False
    window.controller.is_busy = False


def test_the_controller_counts_spc_as_a_running_measurement(spc_running):
    """The idle watchdog asks this. Missing it, the watchdog would return
    the window to idle mid-hold and disable Abort with the source on."""
    assert spc_running.controller.spc_running is True
    assert spc_running.controller._second_phase_running() is True


def test_switching_mode_is_refused_during_spc(spc_running, warnings_shown):
    window = spc_running
    pick(window, "jv")

    assert window._active_mode == "spc"
    assert window.mode_selector.current_key() == "spc"
    assert warnings_shown and "SPC" in warnings_shown[-1][0]


def test_other_runs_are_refused_during_spc(spc_running, warnings_shown):
    spc_running.controller.start_spo()
    assert spc_running.controller.spo_running is False
    assert warnings_shown


# --- starting ---------------------------------------------------------------

class _Signal:
    def connect(self, slot):
        pass


class _Worker:
    def __init__(self, procedure):
        self.procedure = procedure
        self.results_ready = self.status_changed = _Signal()
        self.run_finished = self.run_failed = _Signal()

    def start(self):
        pass

    def isRunning(self):
        return False


@pytest.fixture
def no_hardware(window, monkeypatch):
    manager = window.instrument_manager
    calls = []
    monkeypatch.setattr(manager, "connect_keithley",
                        lambda **kw: calls.append("keithley"))
    monkeypatch.setattr(manager, "connect_mux", lambda **kw: None)
    monkeypatch.setattr(window.controller, "_keithley_usable", lambda ctx: True)
    monkeypatch.setattr("solarjv_analyzer.spc.spc_runner.SpoWorker", _Worker)
    yield calls
    window.controller.spc.running = False
    window.controller.is_busy = False


def test_start_holds_a_negative_current_for_n_i_p(window, no_hardware):
    pick(window, "spc")
    ready(window)
    window.instr_tab.sense_mode.setCurrentText("4-wire")

    window.spc_start_button.click()

    proc = window.controller.spc.worker.procedure
    assert proc.hold_current == pytest.approx(-1.5e-3)
    assert proc.architecture == "n-i-p"
    assert proc.sense_mode == "4-wire"
    assert proc.compliance_voltage == 21.0
    assert window.controller.spc_running
    assert window.spc_abort_button.isEnabled()
    assert not window.spc_start_button.isEnabled()


def test_start_holds_a_positive_current_for_p_i_n(window, no_hardware):
    pick(window, "spc")
    ready(window)
    window.params_tab.get_parameters = lambda: {"architecture": "p-i-n"}

    window.spc_start_button.click()

    assert window.controller.spc.worker.procedure.hold_current == pytest.approx(1.5e-3)


def test_a_fixed_source_range_too_small_is_refused_before_hardware(
        window, no_hardware, warnings_shown):
    pick(window, "spc")
    ready(window, size="15")                       # 15 mA
    tab = window.spc_param_tab
    tab.source_range_auto.setChecked(False)
    tab.source_range_input.set_value(0.01)         # 10 mA range

    window.spc_start_button.click()

    assert not window.controller.spc_running
    assert no_hardware == [], "the instrument was connected anyway"
    assert warnings_shown


# --- finishing and opening --------------------------------------------------

def _finish_a_run(window, tmp_path):
    """Feed three samples through the runner and end the run, with a real
    SpcReport behind it."""
    from solarjv_analyzer.spc.spc_report import SpcReport
    report = SpcReport(str(tmp_path / "spc_ch1_raw.csv"))
    report.init({"Hold Current": (-1.5e-3, "A"), "Channel": (1, "")})
    runner = window.controller.spc
    runner.running, window.controller.is_busy = True, True
    for t, v, status in ((0.0, 1.10, "OK"), (1.0, 1.09, "OK"),
                         (2.0, 21.0, "COMPLIANCE")):
        record = {"Channel": 1, "Time (s)": t, "Voltage (V)": v,
                  "Current (A)": -1.5e-3, "Power (W)": v * -1.5e-3,
                  "Status": status}
        report.write_row(t, v, -1.5e-3, v * -1.5e-3, status)
        runner._on_results(record)

    class Proc:
        pass
    proc = Proc()
    proc.report = report
    runner._on_finished(proc)
    return report


def test_finishing_writes_the_report_and_returns_to_idle(window, tmp_path,
                                                         monkeypatch):
    monkeypatch.setattr(window.controller, "_disconnect_instruments", lambda: None)
    pick(window, "spc")
    ready(window)

    _finish_a_run(window, tmp_path)

    report = tmp_path / "spc_ch1_report.csv"
    assert report.exists()
    assert not window.controller.spc_running
    assert not window.controller.is_busy
    assert window.spc_widget.status_label.text() == "Complete"
    assert window.spc_widget.readouts["hits"].text() == "1"
    assert window.spc_start_button.isEnabled()
    assert not window.spc_abort_button.isEnabled()


def test_opening_an_spc_report_shows_the_spc_view(window, tmp_path, monkeypatch):
    monkeypatch.setattr(window.controller, "_disconnect_instruments", lambda: None)
    _finish_a_run(window, tmp_path)
    window._on_mode_button_click(0)                  # start from J-V + MPP

    window.controller.load_files([str(tmp_path / "spc_ch1_report.csv")])

    assert window.sidebar_mode_tabs.currentIndex() == ADVANCED
    assert window._active_mode == "spc"
    assert window.spc_widget.readouts["current"].text() == "-0.0015 A"
    assert len(window.spc_widget._times) == 3


def test_without_the_spc_package_the_window_still_runs(app, tmp_path, monkeypatch):
    """spc/ is optional like spo/ and mpp/: missing, the mode is greyed out
    and every guard still works (`controller.spc` is None)."""
    import solarjv_analyzer.gui.jv_analyzer_window as module
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(module, "SPC_AVAILABLE", False)
    win = module.JVAnalyzerWindow("tester")
    try:
        assert not win.mode_selector.is_mode_enabled("spc")
        assert "spc" not in win.MODE_SPECS
        assert win.controller.spc is None
        assert win.controller.spc_running is False
        assert win.controller._second_phase_running() is False
        win.file_panel.filename_input.setText("cellA")    # refresh path
    finally:
        win.close()
        DirectoryManager._instance = None


class _Hold:
    """A running hold's worker: records the abort."""
    aborted = False

    def abort(self):
        self.aborted = True

    def isRunning(self):
        return True


@pytest.mark.parametrize("mode", ["spo", "spc"])
def test_the_abort_button_still_aborts_its_own_run(window, mode):
    """Rig, 2026-12-17: Abort SPO and Abort SPC did nothing, and the log said
    "Abort ignored: no experiment is running". Entering the mode repainted the
    J-V queue's run control onto this mode's Abort button and rewired its
    click to the J-V abort."""
    pick(window, mode)
    c, worker = window.controller, _Hold()
    button = getattr(window, f"{mode}_abort_button")
    if mode == "spo":
        c.spo_running, c._spo_worker = True, worker
    else:
        c.spc.running, c.spc.worker = True, worker
    button.setEnabled(True)
    try:
        button.click()
    finally:
        if mode == "spo":
            c.spo_running, c._spo_worker = False, None
        else:
            c.spc.running, c.spc.worker = False, None
    assert worker.aborted, f"Abort {mode.upper()} did not reach the {mode} run"
    assert button.text() == f"Abort {mode.upper()}"
