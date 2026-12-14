"""The Notes section: one widget, in every view that runs a measurement.

The J-V tests were written before the section was moved out of ParameterTab,
so the move has something to be measured against.
"""

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402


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
    yield win
    win.close()
    DirectoryManager._instance = None


JV_TABS = {"advanced": lambda w: w.params_tab,
           "combined": lambda w: w.combined_tab.jv_params}


@pytest.mark.parametrize("which", JV_TABS)
def test_the_jv_notes_look(window, which):
    tab = JV_TABS[which](window)
    field = tab.notes_field
    assert field.objectName() == "notes_field"       # combined tab finds it so
    assert field.placeholderText() == "Enter any notes or comments..."
    assert field.maximumHeight() == 80
    assert tab.save_notes_checkbox.text() == "Save in file"
    assert tab.save_notes_checkbox.isChecked(), "saved by default"
    assert tab.clear_notes_button.text() == "Clear"
    headings = [label.text() for label in
                field.parentWidget().findChildren(QtWidgets.QLabel)]
    assert "Notes" in headings


@pytest.mark.parametrize("which", JV_TABS)
def test_the_jv_run_gets_the_notes(window, which):
    tab = JV_TABS[which](window)
    tab.notes_field.setPlainText("  cell 7, after 2 h light soak \n")

    params = tab.get_parameters()
    assert (params["notes_text"], params["save_notes"]) == (
        "cell 7, after 2 h light soak", True)

    tab.save_notes_checkbox.setChecked(False)          # not wanted in the file
    params = tab.get_parameters()
    assert (params["notes_text"], params["save_notes"]) == ("", False)


@pytest.mark.parametrize("which", JV_TABS)
def test_clear_empties_the_notes(window, which):
    tab = JV_TABS[which](window)
    tab.notes_field.setPlainText("something")
    tab.clear_notes_button.click()
    assert tab.notes_field.toPlainText() == ""


def test_the_combined_tab_shows_and_locks_the_notes(window):
    combined = window.combined_tab
    field = combined.jv_params.notes_field
    assert combined.isAncestorOf(field)

    combined.set_config_enabled(False)
    assert not field.isEnabledTo(combined), "notes editable during a run"
    combined.set_config_enabled(True)
    assert field.isEnabledTo(combined)


# --- standalone SPO, MPP and SPC ---------------------------------------------

MODES = {"spo": "spo_param_tab", "mpp": "mpp_param_tab", "spc": "spc_param_tab"}


def _box(widget, origin):
    top = widget.mapTo(origin, widget.rect().topLeft()).y()
    return top, top + widget.height()


@pytest.mark.parametrize("mode", MODES)
def test_each_hold_view_has_the_same_notes_under_channel_selection(window, app, mode):
    from solarjv_analyzer.gui.widgets.notes_section import NotesSection
    window._on_mode_button_click(1)
    window._show_mode(mode)
    app.processEvents()
    tab = getattr(window, MODES[mode])

    notes = tab.notes_section
    assert isinstance(notes, NotesSection), "not the shared section"
    assert notes.isVisibleTo(window)
    channel = next(g for g in tab.findChildren(QtWidgets.QGroupBox)
                   if g.title() == "Channel Selection")
    assert _box(channel, tab)[1] <= _box(notes, tab)[0], \
        "Notes is not below Channel Selection"
    below = [w for w in tab.findChildren(QtWidgets.QGroupBox)
             if w.parentWidget() is tab and _box(w, tab)[0] > _box(notes, tab)[0]]
    assert below == [], "Notes is not the last section, as in J-V"


@pytest.mark.parametrize("mode", MODES)
def test_the_notes_lock_during_a_run(window, mode):
    tab = getattr(window, MODES[mode])
    tab.set_config_enabled(False)
    assert not tab.notes_section.isEnabled()
    tab.set_config_enabled(True)
    assert tab.notes_section.isEnabled()


class _Signal:
    def connect(self, slot):
        pass


class _Worker:
    def __init__(self, procedure):
        self.procedure = procedure
        self.results_ready = self.status_changed = _Signal()
        self.run_finished = self.run_failed = self.finished = _Signal()

    def start(self):
        pass

    def isRunning(self):
        return False


class _Procedure:
    def __init__(self, **kwargs):
        self.report = None

    def __getattr__(self, name):
        return None


def _start(window, monkeypatch, mode):
    """Press Start in `mode` with the hardware and the worker stubbed."""
    controller = window.controller
    manager = window.instrument_manager
    monkeypatch.setattr(manager, "connect_keithley", lambda **kw: None)
    monkeypatch.setattr(manager, "connect_mux", lambda **kw: None)
    monkeypatch.setattr(controller, "_keithley_usable", lambda ctx: True)
    window.file_panel.filename_input.setText("cellA")
    if mode == "spc":
        monkeypatch.setattr("solarjv_analyzer.spc.spc_runner.SpoWorker", _Worker)
        window.spc_param_tab.vmpp_card.vmpp_input.setText("1.5")
        controller.spc.start()
    elif mode == "spo":
        monkeypatch.setattr(controller.spo_widget, "has_valid_hold_voltage",
                            lambda: True)
        monkeypatch.setattr(controller.spo_widget, "start_spo", lambda: None)
        monkeypatch.setattr("solarjv_analyzer.gui.app_controller.SpoProcedure",
                            _Procedure)
        monkeypatch.setattr("solarjv_analyzer.gui.app_controller.SpoWorker", _Worker)
        controller.start_spo()
    else:
        monkeypatch.setattr(window.mpp_param_tab, "has_valid_start_voltage",
                            lambda: True)
        monkeypatch.setattr("solarjv_analyzer.gui.app_controller.MppProcedure",
                            _Procedure)
        monkeypatch.setattr("solarjv_analyzer.gui.app_controller.MppWorker", _Worker)
        controller.start_mpp()


@pytest.mark.parametrize("mode", MODES)
def test_start_takes_the_notes_of_its_own_view(window, monkeypatch, mode):
    """Standalone MPP and SPC wrote the notes of the last J-V run into their
    report; SPO wrote none."""
    controller = window.controller
    controller.current_notes_text, controller.current_save_notes = "J-V leftover", True
    window._show_mode(mode)
    getattr(window, MODES[mode]).notes_section.notes_field.setPlainText(
        f"  {mode} cell 7 \n")
    try:
        _start(window, monkeypatch, mode)
        assert (controller.current_notes_text, controller.current_save_notes) == (
            f"{mode} cell 7", True)
    finally:
        for flag in ("spo_running", "mpp_running", "is_busy"):
            setattr(controller, flag, False)
        if controller.spc is not None:
            controller.spc.running = False


@pytest.mark.parametrize("mode", MODES)
def test_unticked_notes_reach_no_run(window, monkeypatch, mode):
    controller = window.controller
    controller.current_notes_text, controller.current_save_notes = "J-V leftover", True
    window._show_mode(mode)
    section = getattr(window, MODES[mode]).notes_section
    section.notes_field.setPlainText("private")
    section.save_notes_checkbox.setChecked(False)
    try:
        _start(window, monkeypatch, mode)
        assert (controller.current_notes_text, controller.current_save_notes) == ("", False)
    finally:
        for flag in ("spo_running", "mpp_running", "is_busy"):
            setattr(controller, flag, False)
        if controller.spc is not None:
            controller.spc.running = False


def _notes_block(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    if "[[ NOTES ]]" not in lines:
        return None
    start = lines.index("[[ NOTES ]]") + 1
    return lines[start]


def test_the_spo_report_carries_the_notes(window, tmp_path, monkeypatch):
    from solarjv_analyzer.spo.spo_report import SpoReport
    controller = window.controller
    monkeypatch.setattr(controller, "_disconnect_instruments", lambda: None)
    report = SpoReport(str(tmp_path / "spo_ch1_raw.csv"))
    report.init({"Hold Voltage": (-0.85, "V"), "Channel": (1, "")})
    for t in range(3):
        report.write_row(float(t), -0.85, 0.0106, -0.85 * 0.0106)
    controller._spo_times = [0.0, 1.0, 2.0]
    controller._spo_currents = [0.0106] * 3
    controller._spo_voltages = [-0.85] * 3
    controller.current_notes_text, controller.current_save_notes = "spo cell 7", True

    class Proc:
        pass
    proc = Proc()
    proc.report = report
    controller.spo_running = controller.is_busy = True
    controller._on_spo_run_finished(proc)

    assert _notes_block(tmp_path / "spo_ch1_report.csv") == "spo cell 7"


def test_the_spc_report_carries_the_notes(window, tmp_path, monkeypatch):
    from solarjv_analyzer.spc.spc_report import SpcReport
    controller = window.controller
    monkeypatch.setattr(controller, "_disconnect_instruments", lambda: None)
    report = SpcReport(str(tmp_path / "spc_ch1_raw.csv"))
    report.init({"Hold Current": (-1.5e-3, "A"), "Channel": (1, "")})
    runner = controller.spc
    for t in range(3):
        report.write_row(float(t), 1.1, -1.5e-3, 1.1 * -1.5e-3, "OK")
        runner._samples.append((float(t), 1.1, -1.5e-3, "OK"))
    controller.current_notes_text, controller.current_save_notes = "spc cell 7", True

    class Proc:
        pass
    proc = Proc()
    proc.report = report
    runner.running = controller.is_busy = True
    runner._on_finished(proc)

    assert _notes_block(tmp_path / "spc_ch1_report.csv") == "spc cell 7"
