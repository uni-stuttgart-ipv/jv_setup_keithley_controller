"""The JV + MPP combined tab.

A combined run is two phases: J-V sweeps on every selected channel, then the
MPP tracker on whichever channel won, seeded with that channel's SIGNED Vmpp.
Seeding is the point. One probe step is 10 mV and a cycle takes about 90 s at
the default settings, so a tracker started 100 mV from the maximum never
reaches it inside a short run -- and still writes a report that looks
plausible. That is the failure these tests exist to keep out.

What is deliberately NOT here: a Start Voltage card. The standalone MPP tab
has one because the operator must supply a start voltage; this tab gets it
from the sweep that runs first, and a card would offer a second answer to a
settled question.
"""
import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

pytest.importorskip("solarjv_analyzer.mpp.mpp_procedure")

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402

ADVANCED_TAB = 1


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def fresh_dirs(tmp_path, monkeypatch):
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    yield tmp_path
    DirectoryManager._instance = None


@pytest.fixture
def window(app, fresh_dirs):
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("yaman3397")
    yield win
    controller = getattr(win, "controller", None)
    if controller is not None:
        try:
            controller._reset_combined_state()
        except Exception:
            pass
    win.close()
    win.deleteLater()
    app.processEvents()


# --- the settings are shared, not copied ------------------------------------

def test_the_combined_defaults_match_the_standalone_tab(window):
    """The reason MppSettingsGroup exists.

    Two screens that are meant to agree, each with its own copy of nine
    defaults, agree exactly until the first time somebody tunes one of them.
    """
    combined = window.combined_tab.get_mpp_parameters()
    standalone = window.mpp_param_tab.get_parameters()

    for key, value in combined.items():
        assert standalone[key] == value, (
            f"{key} differs: combined {value}, standalone {standalone[key]}")


def test_the_two_tabs_do_not_share_their_values(window):
    """Same defaults, separate state. Editing a combined run's settings must
    not reach into a standalone run's, and the reverse."""
    window.combined_tab.mpp_settings.run_time_input.setText("42")

    assert window.combined_tab.get_mpp_parameters()["run_time"] == 42.0
    assert window.mpp_param_tab.get_parameters()["run_time"] == 5.0


def test_the_combined_tab_has_no_start_voltage_card(window):
    """The J-V phase supplies it. A card here would be a second answer."""
    from solarjv_analyzer.gui.widgets.vmpp_card import VmppCard

    assert window.combined_tab.findChild(VmppCard) is None


def test_the_combined_settings_omit_what_the_jv_phase_decides(window):
    """`start_voltage` and `active_channel` are the controller's to fill in."""
    sent = window.combined_tab.get_mpp_parameters()

    assert "start_voltage" not in sent
    assert "active_channel" not in sent


def test_every_combined_parameter_is_one_the_procedure_declares(window):
    """pymeasure drops unknown parameters without a word."""
    from solarjv_analyzer.mpp.mpp_procedure import MppProcedure

    sent = set(window.combined_tab.get_mpp_parameters())
    declared = set(MppProcedure().parameter_objects())

    orphans = sent - declared
    assert not orphans, (
        f"the combined tab sends {sorted(orphans)}, which MppProcedure does "
        f"not declare")


# --- what reaches the tracker -----------------------------------------------

class _FakeInstruments:
    keithley = object()
    mux = object()

    def connect_keithley(self, **kwargs):
        pass

    def connect_mux(self, **kwargs):
        pass

    def is_keithley_alive(self):
        return True

    def is_mux_alive(self):
        return True


def _armed(window, monkeypatch, best=(3, -0.8423)):
    """Get the controller to the point where the MPP phase can start."""
    window.instrument_manager = _FakeInstruments()
    monkeypatch.setattr(window.controller.manager, "queue",
                        lambda experiment: None)
    window.file_panel.filename_input.setText("Test")
    monkeypatch.setattr(window.controller, "_select_best_channel",
                        lambda experiments: best)
    return window.controller


def test_the_jv_phase_seeds_the_tracker_with_the_signed_vmpp(
    window, monkeypatch
):
    """The sign is not cosmetic: a p-i-n cell tracks around a negative
    voltage, and an unsigned seed would start the tracker in the wrong
    quadrant entirely."""
    controller = _armed(window, monkeypatch, best=(3, -0.8423))
    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.report = None

        def __getattr__(self, name):
            return None

    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppProcedure", _Recorder)
    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppWorker",
        lambda procedure: _FakeWorker())

    controller.start_combined_run()
    controller._start_mpp_phase()

    assert captured["start_voltage"] == pytest.approx(-0.8423)
    assert captured["active_channel"] == 3


class _FakeWorker:
    """A worker that never runs. The signals are the only surface used."""

    class _Signal:
        def connect(self, slot):
            pass

    def __init__(self):
        self.results_ready = self._Signal()
        self.status_changed = self._Signal()
        self.run_finished = self._Signal()
        self.run_failed = self._Signal()

    def start(self):
        pass


def test_the_tracker_gets_the_cell_described_by_the_jv_half(
    window, monkeypatch
):
    """Area, compliance and architecture come from this tab's own J-V
    parameters -- one cell, described once. Architecture matters because the
    standalone tab reads it from the Hold Voltage card, which this tab does
    not have."""
    controller = _armed(window, monkeypatch)
    window.combined_tab.jv_params.architecture_toggle.setChecked(True)  # p-i-n
    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.report = None

        def __getattr__(self, name):
            return None

    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppProcedure", _Recorder)
    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppWorker",
        lambda procedure: _FakeWorker())

    jv = window.combined_tab.get_jv_parameters()
    controller.start_combined_run()
    controller._start_mpp_phase()

    assert captured["architecture"] == "p-i-n"
    assert captured["device_area"] == pytest.approx(jv["device_area"])
    assert captured["compliance_current"] == pytest.approx(
        jv["compliance_current"])


def test_the_settings_are_snapshotted_when_the_run_starts(window, monkeypatch):
    """Editing a field during the J-V phase must not reach the MPP phase.

    The fields are locked during a run, so this is belt and braces -- but the
    lock is a UI affordance and the snapshot is the guarantee.
    """
    controller = _armed(window, monkeypatch)
    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.report = None

        def __getattr__(self, name):
            return None

    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppProcedure", _Recorder)
    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppWorker",
        lambda procedure: _FakeWorker())

    window.combined_tab.mpp_settings.run_time_input.setText("11")
    controller.start_combined_run()
    window.combined_tab.mpp_settings.run_time_input.setText("999")
    controller._start_mpp_phase()

    assert captured["run_time"] == 11.0


# --- the panel ---------------------------------------------------------------

def test_a_live_sample_draws_both_traces_and_fills_the_readouts(window):
    controller = window.controller
    controller._reset_combined_mpp_view()

    controller._on_combined_mpp_results(
        {"Time (s)": 12.5, "Voltage (V)": -0.842, "Power (W)": 0.0191})

    times, powers = window.combined_mpp_curve.getData()
    assert list(times) == [12.5]
    assert powers[0] == pytest.approx(-19.1)      # generated power, mW

    v_times, voltages = window.combined_mpp_voltage_curve.getData()
    assert list(v_times) == [12.5]
    assert voltages[0] == pytest.approx(-0.842)

    assert window.combined_mpp_tracked.text() == "-842 mV"
    assert window.combined_mpp_elapsed.text() == "12.5 s"
    assert "mW" in window.combined_mpp_power.text()


def test_generated_power_is_positive_while_the_cell_delivers(window):
    """V*I is negative in both generating quadrants, so the panel plots
    -(V*I). A cell that is consuming must plot below zero rather than being
    flipped positive by an abs()."""
    controller = window.controller
    controller._reset_combined_mpp_view()

    # Q4: positive V, negative I -> generating.
    controller._on_combined_mpp_results(
        {"Time (s)": 1.0, "Voltage (V)": 0.85, "Power (W)": -0.017})
    # Q2: negative V, positive I -> also generating.
    controller._on_combined_mpp_results(
        {"Time (s)": 2.0, "Voltage (V)": -0.85, "Power (W)": -0.017})
    # Consuming: V and I the same sign.
    controller._on_combined_mpp_results(
        {"Time (s)": 3.0, "Voltage (V)": 0.85, "Power (W)": 0.017})

    _, powers = window.combined_mpp_curve.getData()
    assert powers[0] > 0 and powers[1] > 0
    assert powers[2] < 0, "a consuming cell must not be shown as generating"


def test_clearing_the_panel_removes_both_traces(window):
    controller = window.controller
    controller._on_combined_mpp_results(
        {"Time (s)": 1.0, "Voltage (V)": 0.5, "Power (W)": -0.01})

    controller._reset_combined_mpp_view()

    # pyqtgraph reports a cleared curve as None rather than an empty array.
    def is_empty(curve):
        xs = curve.getData()[0]
        return xs is None or len(xs) == 0

    assert is_empty(window.combined_mpp_curve)
    assert is_empty(window.combined_mpp_voltage_curve)
    assert window.combined_mpp_tracked.text() == "— mV"


def test_the_panel_has_all_six_readouts(window):
    for name in ("channel", "start", "tracked", "power", "drift", "elapsed"):
        assert hasattr(window, f"combined_mpp_{name}"), name


def test_a_run_locks_the_mpp_settings(window):
    settings = window.combined_tab.mpp_settings

    window.combined_tab.set_config_enabled(False)
    assert not settings.run_time_input.isEnabled()
    assert not settings.probe_step_input.isEnabled()

    window.combined_tab.set_config_enabled(True)
    assert settings.run_time_input.isEnabled()


def test_the_run_button_says_what_it_runs(window):
    assert window.combined_run_button.text() == "Run JV + MPP"


# --- the run-state guards must know about the tracker ------------------------
#
# Found in review. The combined run's second phase used to set `spo_running`,
# and every "is anything running?" guard in the controller tested exactly that
# flag. The MPP phase sets `mpp_running` instead, so each of those guards went
# blind at once. The worst is the idle watchdog: it decides nothing is running,
# calls `_return_to_idle()` about 6 s into the tracking phase, re-enables the
# Run button and DISABLES Abort — on a run that can last three hours, driving
# a Keithley that is still sourcing.

def test_the_idle_watchdog_leaves_a_running_tracker_alone(window, monkeypatch):
    controller = window.controller
    controller.is_busy = True
    controller.mpp_running = True
    window.combined_tab.set_config_enabled(False)   # locked, as during a run

    returned = []
    monkeypatch.setattr(controller, "_return_to_idle",
                        lambda: returned.append(True))

    for _ in range(5):                  # well past the 3-tick threshold
        controller._idle_watchdog()

    assert not returned, (
        "the watchdog unlocked the window while the tracker was running")


def test_clearing_the_queue_leaves_a_running_tracker_alone(window, monkeypatch):
    controller = window.controller
    controller.mpp_running = True

    returned = []
    monkeypatch.setattr(controller, "_return_to_idle",
                        lambda: returned.append(True))

    controller.clear_experiments()

    assert not returned


def test_a_second_run_is_refused_while_the_tracker_runs(window, monkeypatch):
    """`is_busy` alone is not enough: anything that clears it (a stray
    `_return_to_idle`) would otherwise let a J-V queue start on the same
    Keithley the tracker is driving."""
    controller = window.controller
    controller.is_busy = False
    controller.mpp_running = True

    refused = []
    monkeypatch.setattr(controller, "_refuse_busy",
                        lambda action: refused.append(action))

    controller.queue_experiment()
    assert refused, "a J-V queue started while the tracker was running"

    refused.clear()
    controller.start_spo()
    assert refused, "an SPO run started while the tracker was running"


def test_the_refusal_names_the_tracker(window):
    """Told "press Resume or Clear" during an MPP run, the operator presses
    Clear — which is the very thing that used to unlock the window."""
    controller = window.controller
    controller.mpp_running = True
    shown = {}

    from PyQt5 import QtWidgets
    original = QtWidgets.QMessageBox.information
    QtWidgets.QMessageBox.information = staticmethod(
        lambda parent, title, text: shown.update(title=title, text=text))
    try:
        controller._refuse_busy("a new queue")
    finally:
        QtWidgets.QMessageBox.information = original

    assert "MPP" in shown.get("text", ""), shown
    assert "Clear" not in shown.get("text", ""), shown


def test_the_tracker_inherits_the_sweep_s_sense_mode(window, monkeypatch):
    """`*RST` leaves the Keithley 2-wire. A J-V sweep run with Kelvin leads
    that seeds a tracker running without them applies a start voltage that is
    off by I x lead resistance — against a 10 mV probe step."""
    controller = _armed(window, monkeypatch)
    window.combined_instr_tab.sense_mode.setCurrentText("4-wire")
    captured = {}

    class _Recorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.report = None

        def __getattr__(self, name):
            return None

    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppProcedure", _Recorder)
    monkeypatch.setattr(
        "solarjv_analyzer.gui.app_controller.MppWorker",
        lambda procedure: _FakeWorker())

    controller.start_combined_run()
    controller._start_mpp_phase()

    assert captured["sense_mode"] == "4-wire"


def test_the_run_button_is_disabled_when_mpp_is_not_installed(
    app, fresh_dirs, monkeypatch
):
    """`mpp/` is optional. The combined tab is the landing view, so a Run
    button that looks live and then shows a modal is the wrong affordance —
    the MPP and SPO mode buttons both disable themselves with a tooltip.

    Verified for real by building the window with src/solarjv_analyzer/mpp/
    deleted; this pins the gate so it stays true.
    """
    import solarjv_analyzer.gui.jv_analyzer_window as window_module

    monkeypatch.setattr(window_module, "MPP_AVAILABLE", False)
    win = window_module.JVAnalyzerWindow("yaman3397")
    try:
        win.file_panel.filename_input.setText("Test")
        assert not win.combined_run_button.isEnabled()
        assert "not installed" in win.combined_run_button.toolTip()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


# --- opening saved reports on this tab ---------------------------------------
_SPO_REPORT = """[[ EXPERIMENTAL PARAMETERS ]]
Channel,Hold Voltage (V)
2,0.85

[[ ANALYSIS SUMMARY ]]
Channel,Mean Power (mW)
2,1.5

[[ TIME SERIES DATA ]]
Time (s),Voltage (V),Current (A),Power (mW)
0.0,0.85,-0.0018,-1.53
1.0,0.85,-0.0017,-1.445
"""

_MPP_REPORT = """[[ EXPERIMENTAL PARAMETERS ]]
Channel,Start Voltage (V)
2,0.80

[[ ANALYSIS SUMMARY ]]
Channel,Mean Power (mW)
2,1.5

[[ TIME SERIES DATA ]]
Time (s),Voltage (V),Current (A),Power (mW),Phase
0.0,0.80,-0.0019,-1.52,track
1.0,0.81,-0.0019,-1.539,probe
"""


def test_an_old_spo_report_is_left_to_the_spo_loader(window, tmp_path):
    """Combined runs filed SPO reports until this release, and the tab
    promises to open them. Both reports share the `[[ TIME SERIES DATA ]]`
    block, so the MPP parser used to take SPO files too: the hold voltage
    came up as "Tracked" and the SPO loader behind it never ran."""
    from solarjv_analyzer.mpp.mpp_widget import MppWidget

    spo = tmp_path / "old_spo.csv"
    spo.write_text(_SPO_REPORT)

    with pytest.raises(ValueError):
        MppWidget.parse_report(str(spo))
    assert window.load_mpp_report_into_combined(str(spo)) is False
    assert window.load_spo_report_into_combined(str(spo)) is True


def test_an_mpp_report_still_opens(window, tmp_path):
    from solarjv_analyzer.mpp.mpp_widget import MppWidget

    mpp = tmp_path / "mpp.csv"
    mpp.write_text(_MPP_REPORT)

    times, powers, voltages, _ = MppWidget.parse_report(str(mpp))
    assert times == [0.0, 1.0]
    assert voltages == [0.80, 0.81]
    assert powers == [1.52, 1.539]          # generated power, positive
    assert window.load_mpp_report_into_combined(str(mpp)) is True


# --- the MPP heading readouts are never cut off ------------------------------

_WIDE_VALUES = ("Ch 3", "-812 mV", "-805 mV", "12.34 mW", "-1.23 %", "1234.5 s")


@pytest.mark.parametrize("width", [1000, 1280, 1440, 1920])
def test_mpp_readouts_are_whole_at_every_window_width(window, app, width):
    """Six readouts need ~760 px on one line, more than the panel has on most
    screens. They used to shrink to zero and be clipped mid-word ("Chann",
    "Sta", "Tracke"). Now they fold into columns: every caption and value is
    drawn at its full width and inside the heading."""
    labels = (window.combined_mpp_channel, window.combined_mpp_start,
              window.combined_mpp_tracked, window.combined_mpp_power,
              window.combined_mpp_drift, window.combined_mpp_elapsed)
    for label, text in zip(labels, _WIDE_VALUES):
        label.setText(text)
    window.resize(width, 900)
    window.show()
    app.processEvents()
    strip = window.combined_mpp_readouts
    heading = strip.parentWidget()
    for readout in strip._readouts:
        assert readout.width() >= readout.sizeHint().width(), readout.value.text()
        for label in (readout.caption, readout.value):
            assert label.width() >= label.sizeHint().width(), label.text()
        corner = readout.mapTo(heading, readout.rect().bottomRight())
        assert heading.rect().contains(corner), readout.value.text()


@pytest.mark.parametrize("width", [1000, 1440])
def test_folded_readouts_keep_both_plots_the_same_height(window, app, width):
    """When the readouts take extra lines, the J-V heading grows with the MPP
    one, so the two plots below stay pixel-matched in height."""
    window.resize(width, 900)
    window.show()
    app.processEvents()
    assert window.combined_mpp_readouts.lines() > 1
    jv = window.plot_widget.plot.getViewBox().sceneBoundingRect()
    mpp = window.combined_mpp_plot.getPlotItem().getViewBox().sceneBoundingRect()
    assert abs(jv.height() - mpp.height()) <= 1


# --- ... and about a Quick JV ------------------------------------------------
#
# Found in review, 2026-12-17. A Quick JV on a setpoint card only sets
# `is_busy`, and `_second_phase_running()` did not know it, so about 6 s into
# the sweep the watchdog took it for a stuck window and cleared `is_busy`.
# Queue, Start SPO/MPP/SPC and a second Quick JV were then all accepted on the
# same Keithley, and Quick JV's end disconnects the instruments under them.
# Clear and a J-V Abort with no sweep running went through the same door.

@pytest.fixture
def quick_jv_running(window):
    card = window.spo_param_tab.vmpp_card
    card._quick_jv_running = True
    window.controller.is_busy = True
    yield card
    card._quick_jv_running = False
    window.controller.is_busy = False


@pytest.mark.parametrize("card_tab", ["spo_param_tab", "mpp_param_tab",
                                      "spc_param_tab"])
def test_a_running_quick_jv_counts_as_running(window, card_tab):
    card = getattr(window, card_tab).vmpp_card
    card._quick_jv_running = True
    try:
        assert window.controller._second_phase_running()
    finally:
        card._quick_jv_running = False
    assert not window.controller._second_phase_running()


@pytest.mark.parametrize("trigger", ["watchdog", "clear", "jv_abort"])
def test_nothing_returns_to_idle_under_a_quick_jv(window, monkeypatch,
                                                  quick_jv_running, trigger):
    controller = window.controller
    window.combined_tab.set_config_enabled(False)
    returned = []
    monkeypatch.setattr(controller, "_return_to_idle",
                        lambda: returned.append(True))
    if trigger == "watchdog":
        for _ in range(5):                  # well past the 3-tick threshold
            controller._idle_watchdog()
    elif trigger == "clear":
        controller.clear_experiments()
    else:
        controller.abort_experiment()
    assert returned == [], "the window was unlocked under a running Quick JV"


def test_a_refused_start_names_the_quick_jv(window, monkeypatch,
                                            quick_jv_running):
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(
        lambda parent, title, text, *a, **k: shown.append(text)))
    window.controller._refuse_busy("a new queue")
    assert shown and "Quick JV" in shown[0], shown
