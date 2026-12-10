"""A completed sweep always produces a file, whatever the analysis concluded.

Found from a controlled run with an empty sample holder (2026-12-07). Every
channel failed the contact-threshold gate, so `_select_best_channel` raised
and the combined run took its "no valid JV data" branch -- which returned
WITHOUT merging the J-V temp files into reports. The sweeps had run, 141 of
141 points were parsed, and the data was left on disk as orphaned `_temp`
files that nothing turned into a report.

That is the wrong trade. Measurement time on a real cell is expensive and
irreplaceable; analysis is cheap and can be redone. Nothing the analysis
concludes should decide whether the measurement survives -- and a dead cell's
curve is exactly what tells you whether it was shunted or never contacted.

`_finalize_run()` already does the merge and already carries a docstring
about this same class of mistake on the abort path. That path was fixed; this
one was missed.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

pytest.importorskip("solarjv_analyzer.mpp.mpp_procedure")

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402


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
    try:
        win.controller._reset_combined_state()
    except Exception:
        pass
    win.close()
    win.deleteLater()
    app.processEvents()


def test_no_analysable_channel_still_writes_the_jv_report(window, monkeypatch):
    """The empty-holder case: every channel below the contact threshold."""
    controller = window.controller
    controller._combined_mode = True

    # No channel produced finite metrics -- what `_select_best_channel` does
    # when every sweep is at the noise floor.
    def _nothing_analysable(experiments):
        raise ValueError("no analysable channel")
    monkeypatch.setattr(controller, "_select_best_channel", _nothing_analysable)

    # The modal would block the test; the run-ending path is what matters.
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: None))

    merged = []
    monkeypatch.setattr(controller, "_merge_channel_files",
                        lambda: merged.append("single"))
    monkeypatch.setattr(controller, "_process_multi_files",
                        lambda: merged.append("multi"))

    controller._start_mpp_phase()

    assert merged, (
        "the J-V sweeps ran and were parsed, but nothing merged them into a "
        "report -- the measurement was discarded because the analysis was "
        "uninteresting")


def test_the_window_still_returns_to_idle(window, monkeypatch):
    """Writing the file must not cost the cleanup that was already there."""
    controller = window.controller
    controller._combined_mode = True
    controller.is_busy = True

    monkeypatch.setattr(controller, "_select_best_channel",
                        lambda experiments: (_ for _ in ()).throw(ValueError()))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(controller, "_merge_channel_files", lambda: None)
    monkeypatch.setattr(controller, "_process_multi_files", lambda: None)

    controller._start_mpp_phase()

    assert controller.is_busy is False
    assert controller._combined_mode is False
    assert window.combined_run_button.isEnabled()
    assert not window.combined_abort_button.isEnabled()
