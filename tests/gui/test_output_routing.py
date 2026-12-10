"""Each run mode must file its artifacts in its own folder.

Bug history (2026-09-17): a combined run wrote its second-phase raw CSV and
report into the **Main** folder next to the JV report. `start_combined_run`
built both paths from `file_params['directory']`, which is the file panel's
path and therefore always the "JV" mode folder. A *standalone* run was
unaffected because the procedure resolves its own folder — but in combined
mode the controller passes an explicit `csv_path`, which bypasses that
entirely.

The combined tab ran SPO when that bug was found and runs MPP now; the trap
is the same either way, which is why these tests outlived the swap.
"""
import logging
import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402


@pytest.fixture
def clean_logging():
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    yield
    for h in list(root.handlers):
        if h not in saved:
            root.removeHandler(h)
    for h in saved:
        if h not in root.handlers:
            root.addHandler(h)
    root.setLevel(level)


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def fresh_dirs(tmp_path, monkeypatch):
    """Isolate the DirectoryManager singleton — its mode leaks between tests."""
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")   # no publishing in tests
    yield tmp_path
    DirectoryManager._instance = None


class _FakeInstruments:
    """Enough of InstrumentManager to get past the pre-flight checks."""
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


def _teardown(app, window):
    """Close a window without leaving Qt objects half-destroyed.

    `start_combined_run` leaves combined state set, so clear it through the
    controller's own API rather than dropping the controller reference: the
    controller owns the pymeasure Manager, and letting that be garbage
    collected mid-teardown is how this suite gets a fatal abort rather than a
    test failure.
    """
    controller = getattr(window, "controller", None)
    if controller is not None:
        try:
            controller._reset_combined_state()
        except Exception:
            pass
    window.close()
    window.deleteLater()
    app.processEvents()


def _window(app, monkeypatch):
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow

    window = JVAnalyzerWindow("yaman3397")
    window.instrument_manager = _FakeInstruments()
    # Swallow queued experiments instead of running them: this test is about
    # the paths the controller chooses, not about driving a sweep.
    monkeypatch.setattr(window.controller.manager, "queue",
                        lambda experiment: None)
    window.file_panel.filename_input.setText("Test")
    return window


def test_combined_run_files_jv_and_mpp_in_their_own_folders(
    app, fresh_dirs, clean_logging, monkeypatch
):
    window = _window(app, monkeypatch)
    try:
        controller = window.controller
        assert window.combined_tab.get_selected_channels(), "no channels toggled"

        controller.start_combined_run()

        def folder_of(path):
            return os.path.basename(os.path.dirname(path))

        assert folder_of(controller.merged_file_path) == "JV"
        assert folder_of(controller._combined_mpp_csv_path) == "MPP"
        assert folder_of(controller._combined_mpp_report_path) == "MPP"

        # The journal and the report must not share a name: MppReport
        # .finalize() opens the report with "w" and would truncate the raw
        # data it is supposed to be derived from.
        assert (controller._combined_mpp_csv_path
                != controller._combined_mpp_report_path)

        # The singleton's mode must be put back, or every later JV run files
        # itself under MPP.
        assert window.dir_manager.mode == "JV"
    finally:
        _teardown(app, window)


def test_combined_panel_reports_the_mpp_channel_and_start_voltage(
    app, fresh_dirs, clean_logging, monkeypatch
):
    """In combined mode the app picks the channel, so the operator must be told.

    The start voltage is shown SIGNED: Vmpp is signed and is used directly to
    seed the tracker, so a p-i-n cell legitimately starts negative. Displaying
    a magnitude here would look like the wrong-polarity bug the metric
    contract exists to prevent.
    """
    window = _window(app, monkeypatch)
    try:
        controller = window.controller

        controller._show_combined_mpp_setpoint(3, -0.8423)
        assert window.combined_mpp_channel.text() == "Ch 3"
        assert window.combined_mpp_start.text() == "-842.3 mV"

        controller._show_combined_mpp_setpoint(2, 0.912)
        assert window.combined_mpp_start.text() == "+912.0 mV"

        controller._show_combined_mpp_setpoint()
        assert window.combined_mpp_channel.text() == "—"
        assert window.combined_mpp_start.text() == "— mV"
    finally:
        _teardown(app, window)


def test_calibration_report_goes_to_the_calibration_folder(
    app, fresh_dirs, clean_logging, monkeypatch
):
    from solarjv_analyzer.windows.calibration_window import CalibrationWindow

    monkeypatch.setattr(CalibrationWindow, "_connect_hardware", lambda self: None)
    window = CalibrationWindow("yaman3397")
    try:
        path = window._get_calibration_file_path()
        assert os.path.basename(os.path.dirname(path)) == "Calibration", path
    finally:
        _teardown(app, window)
