"""The calibration gate speaks milliamps, end to end.

This is the one place Isc is an INPUT: the operator types a Target Isc for
the reference cell and the run passes or fails on `|measured - target|`. When
`compute_jv_metrics` moved Isc to mA, every one of these sites had to move
with it — a target still read as amperes would make a mandatory gate wrong by
a factor of 1000 and pass a dead cell.

The screen already showed the operator mA everywhere except the input box
(`Target: 59.6 mA` under a spinbox reading `0.0596 A`), so this also removed
a real inconsistency rather than introducing one.
"""
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.windows.calibration_window import CalibrationWindow  # noqa: E402


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    monkeypatch.setattr(CalibrationWindow, "_connect_hardware", lambda self: None)
    win = CalibrationWindow("yaman3397")
    yield win
    win.close()
    win.deleteLater()
    app.processEvents()


def test_the_target_is_entered_in_milliamps(window):
    assert window.spin_target_isc.suffix().strip() == "mA"
    assert window.spin_target_isc.value() == pytest.approx(59.6)


def test_the_target_readout_matches_the_box(window):
    """These two disagreed by 1000 before: the box said 0.0596 A and the
    label under it said 59.6 mA. Now they are the same number."""
    window.spin_target_isc.setValue(59.6)
    window._refresh_measurement_targets()

    assert "59.6" in window.lbl_target_isc.text()
    assert "mA" in window.lbl_target_isc.text()


def test_a_cell_on_target_reads_a_hundred_percent(window):
    """The whole gate in one assertion: a reference cell measured at exactly
    the target must read 100%, not 0.1% or 100000%."""
    window.spin_target_isc.setValue(59.6)
    window.spin_area.setValue(4.0)

    window._update_measurement_card(59.6, 59.6 / 4.0)

    assert window.lbl_isc_pct.text() == "100.0%"
    assert window.lbl_jsc_pct.text() == "100.0%"


def test_the_target_line_is_drawn_in_amperes(window):
    """The plot's left axis is labelled 'A' and is fed the procedure's raw
    current, so the target line — and only the target line — converts back."""
    window.spin_target_isc.setValue(59.6)
    window._update_target_line()

    assert window._target_line.value() == pytest.approx(-0.0596)


def test_the_target_jsc_follows_the_area(window):
    """Target Jsc is mA/cm2. With the target already in mA that is a plain
    division; the old code multiplied by 1000 first."""
    window.spin_target_isc.setValue(59.6)
    window.spin_area.setValue(4.0)
    window._refresh_measurement_targets()

    assert "14.9" in window.lbl_target_jsc.text()


def test_the_report_labels_isc_in_milliamps(window, tmp_path):
    """`compute_jv_metrics` returns Isc in mA; the report row must say so.
    A value of 59.6 labelled `A` reads as a 59.6 A reference cell."""
    from types import SimpleNamespace

    procedure = SimpleNamespace(
        start_voltage=1.2, stop_voltage=-0.2, step_size=-0.01, sweep_rate=0.1,
        device_area=4.0, compliance_current=0.18, user_name="yaman3397",
        compliance_clipped_points=0,
        _voltages=[0.0, 0.5], _currents=[-0.0596, -0.05],
        filter_compliance_points=lambda v, i, c: (v, i, 0),
    )
    metrics = {"Isc": 59.6, "Jsc": 14.9, "Voc": 1000.0, "FF": 80.0, "EFF": 12.0}
    path = tmp_path / "calibration.csv"

    window._write_calibration_report(str(path), procedure, metrics, "PASS")

    rows = path.read_text(encoding="utf-8").splitlines()
    isc_rows = [r for r in rows if r.startswith("Isc,")]
    assert isc_rows == ["Isc,59.600000,mA"]


def test_the_fail_dialog_shows_the_measured_milliamps(window, monkeypatch):
    """Measured and target already arrive in mA; multiplying again showed
    the operator `59600.00 mA` for a 59.6 mA reference cell."""
    from PyQt5 import QtWidgets
    shown = {}
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning",
        staticmethod(lambda parent, title, text: shown.update(text=text)))

    window._set_fail_state("Tolerance", 50.0, 59.6, 12.5)

    assert "Measured Isc: <b>50.00 mA</b>" in shown["text"]
    assert "Target Isc: <b>59.60 mA</b>" in shown["text"]
    assert "-16.1%" in shown["text"]
