"""The report's data column is current density, says so, and reads back.

Audit D1, found end-to-end 2026-12-07. The `[[ MEASUREMENT DATA ]]` column
labelled `J` was never J:

* reports with both sweep directions wrote the raw current in **A**
  (`_combine_forward_reverse_data` copied the column untouched);
* single-direction reports wrote current in **mA** (`_format_channel_dataframe`
  divided by `analysis_dict.get("Area", 1.0)`, but the metrics key is `A`,
  so the area was always 1.0);
* calibration reports wrote **A**.

`load_files` read the column as A, so reopening a single-sweep report
plotted the curve 1000x too large. A script reading the column got A or mA
depending on a checkbox, and mA/cm2 never.

Ground truth here is constructed, not measured: a current of -1.0 mA on an
area of 0.05 cm2 is exactly -20 mA/cm2. 0.05 is deliberately not the 0.089
default, so a silent fallback to the default area cannot pass.
"""
import logging
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402

AREA = 0.05                                   # cm2
V = np.array([1.2, 0.6, 0.0, -0.2])           # V
I = np.array([4.0e-3, -0.9e-3, -1.0e-3, -1.002e-3])   # A
J = I / AREA * 1e3                            # mA/cm2: [80, -18, -20, -20.04]
ISC_MA = 1.0


@pytest.fixture(autouse=True)
def clean_logging():
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        if handler not in saved:
            root.removeHandler(handler)
    for handler in saved:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level)


@pytest.fixture
def app(monkeypatch):
    # A failed load raises a modal "Load Error" box; offscreen it would
    # block the run forever instead of failing the test.
    def _fail(parent, title, text, *a, **k):
        raise AssertionError(f"{title}: {text}")
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(_fail))
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("yaman3397")
    yield win
    win.close()
    win.deleteLater()
    app.processEvents()
    DirectoryManager._instance = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _temp_file(path, direction, voltages, currents, *, with_area_metric=True):
    """A per-sweep `_temp` file as JVProcedure + pymeasure leave it."""
    lines = [
        "#Procedure: <solarjv_analyzer.procedures.jv_procedure.JVProcedure>",
        "#Parameters:",
        f"#\tDevice Area: {AREA} cm2",
        "#\tDevice Architecture: n-i-p",
        "#Data:",
        "Channel,Voltage (V),Current (A),Time (s),Status",
    ]
    lines += [f"1,{float(v)!r},{float(i)!r},1.0,OK" for v, i in zip(voltages, currents)]
    lines += ["", "[[ANALYSIS]]", f"Channel\t1_{direction}",
              f"Isc\t{ISC_MA:.6f}\tmA"]
    if with_area_metric:
        lines.append(f"A\t{AREA:.6f}\tcm2")
    lines.append("[[/ANALYSIS]]")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _data_block(path):
    """{(channel, direction, label): values} from a written report."""
    text = open(path, encoding="utf-8").read()
    body = text.split("[[ MEASUREMENT DATA ]]")[1].strip().splitlines()
    head = [row.split(",") for row in body[:3]]
    rows = [row.split(",") for row in body[3:]]
    out = {}
    for j in range(1, len(head[0])):
        vals = [float(r[j]) for r in rows if j < len(r) and r[j] != ""]
        out[(head[0][j], head[1][j], head[2][j])] = np.array(vals)
    return out


def _run_multi_file(controller, tmp_path, directions, **kw):
    files = {}
    for d in directions:
        v, i = (V, I) if d == "forward" else (V[::-1], I[::-1])
        files[f"1_{d}"] = _temp_file(tmp_path / f"Test_ch1_{d}_temp.csv",
                                     d.capitalize(), v, i, **kw)
    controller.experiment_files = files
    controller.processed_files = set()
    controller._run_base_name, controller._run_ext = "Test", ".csv"
    controller._process_multi_files()
    reports = [p for p in tmp_path.glob("Test*.csv") if "_temp" not in p.name]
    assert len(reports) == 1, reports
    return str(reports[0])


def _run_single_file(controller, tmp_path, directions, **kw):
    files = {}
    for d in directions:
        v, i = (V, I) if d == "forward" else (V[::-1], I[::-1])
        files[f"1_{d}"] = _temp_file(tmp_path / f"Test_ch1_{d}_temp.csv",
                                     d.capitalize(), v, i, **kw)
    controller.experiment_files = files
    controller.merged_file_path = str(tmp_path / "Merged_ch1.csv")
    controller.merged_data_written = False
    controller._merge_channel_files()
    return controller.merged_file_path


def _loaded_currents(controller, path):
    """What reopening the report puts on the plot: {direction: (V, I in A)}."""
    controller.load_files([path])
    out = {}
    for exp in controller.manager.experiments.queue:
        d = exp.results.data.sort_values("Voltage (V)")
        out[exp.procedure.sweep_direction] = (
            d["Voltage (V)"].to_numpy(), d["Current (A)"].to_numpy())
    return out


def _assert_current_is(loaded, direction):
    v, i = loaded[direction]
    order = np.argsort(V)
    np.testing.assert_allclose(v, V[order])
    np.testing.assert_allclose(i, I[order], rtol=1e-6)


# ---------------------------------------------------------------------------
# 1. What the report says
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("writer", [_run_multi_file, _run_single_file],
                         ids=["one-file-per-channel", "all-channels-one-file"])
@pytest.mark.parametrize("directions", [["forward", "reverse"], ["forward"]],
                         ids=["dual-sweep", "single-sweep"])
def test_the_data_column_is_current_density_in_ma_per_cm2(
        window, tmp_path, writer, directions):
    path = writer(window.controller, tmp_path, directions)
    block = _data_block(path)
    labels = {key[2] for key in block}
    assert labels == {"V", "J (mA/cm2)"}, labels
    fwd = block[("1", "Forward", "J (mA/cm2)")]
    np.testing.assert_allclose(fwd, J, rtol=1e-6)


def test_the_area_comes_from_the_run_when_no_metrics_were_computed(
        window, tmp_path):
    """An all-compliance sweep has no analysis block -- and so no `A`
    metric -- but the run's Device Area is still in its parameters."""
    path = _run_multi_file(window.controller, tmp_path, ["forward"],
                           with_area_metric=False)
    np.testing.assert_allclose(
        _data_block(path)[("1", "Forward", "J (mA/cm2)")], J, rtol=1e-6)


def test_a_dark_current_is_not_rounded_away(window, tmp_path):
    """The block used to be rounded to 6 decimals in whatever unit it held.
    An empty holder's 160 pA on 0.05 cm2 is 3.2e-6 mA/cm2 -- it must
    survive with its own precision, not become 0.000003."""
    i_dark = np.array([1.6e-10, 1.1e-10, 0.4e-10, -0.3e-10])
    path = str(tmp_path / "Test_ch1_forward_temp.csv")
    _temp_file(tmp_path / "Test_ch1_forward_temp.csv", "Forward", V, i_dark)
    c = window.controller
    c.experiment_files = {"1_forward": path}
    c.processed_files = set()
    c._run_base_name, c._run_ext = "Test", ".csv"
    c._process_multi_files()
    report = [p for p in tmp_path.glob("Test*.csv") if "_temp" not in p.name][0]
    got = _data_block(str(report))[("1", "Forward", "J (mA/cm2)")]
    np.testing.assert_allclose(got, i_dark / AREA * 1e3, rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. Reopening a report puts the measured current back on the plot
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("directions", [["forward", "reverse"], ["forward"]],
                         ids=["dual-sweep", "single-sweep"])
def test_a_reopened_report_plots_the_current_that_was_measured(
        window, tmp_path, directions):
    path = _run_multi_file(window.controller, tmp_path, directions)
    loaded = _loaded_currents(window.controller, path)
    for d in directions:
        _assert_current_is(loaded, d.capitalize())


# ---------------------------------------------------------------------------
# 3. Reports written before the fix still open at the right scale
# ---------------------------------------------------------------------------
def _legacy_report(path, columns, *, isc_ma=ISC_MA, summary_rows=None):
    """A pre-fix report: value row says plain `J`, whatever it held."""
    head = ["channel", "direction", "value"]
    lines = ["[[ EXPERIMENTAL PARAMETERS ]]",
             "Device Architecture,Device Area,User Name",
             f"n-i-p,{AREA} cm2,yaman3397", "",
             "[[ ANALYSIS SUMMARY ]]",
             "Channel,EFF (%),Isc (mA),Area (cm2)"]
    for row in summary_rows or [key[1] for key, _ in columns[::2]]:
        lines.append(f"1_{row},1.0,{isc_ma},{AREA}")
    lines += ["", "[[ MEASUREMENT DATA ]]"]
    for k, name in enumerate(head):
        lines.append(",".join([name] + [str(col[k]) for col, _ in columns]))
    n = max(len(vals) for _, vals in columns)
    for r in range(n):
        lines.append("," + ",".join(
            repr(float(vals[r])) if r < len(vals) else "" for _, vals in columns))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_a_legacy_dual_sweep_report_holding_amperes_opens_unchanged(
        window, tmp_path):
    path = _legacy_report(tmp_path / "old_dual.csv", [
        (("1", "Forward", "V"), list(V)), (("1", "Forward", "J"), list(I)),
        (("1", "Reverse", "V"), list(V[::-1])), (("1", "Reverse", "J"), list(I[::-1])),
    ])
    loaded = _loaded_currents(window.controller, path)
    _assert_current_is(loaded, "Forward")
    _assert_current_is(loaded, "Reverse")


def test_a_legacy_single_sweep_report_holding_milliamps_is_converted(
        window, tmp_path):
    """The case seen end-to-end: the plot showed -2.0 'A' for a 2 mA cell."""
    path = _legacy_report(tmp_path / "old_single.csv", [
        (("1", "Forward", "V"), list(V)), (("1", "Forward", "J"), list(I * 1e3)),
    ])
    _assert_current_is(_loaded_currents(window.controller, path), "Forward")


def test_a_legacy_split_single_sweep_is_judged_by_its_isc(window, tmp_path):
    """An off-grid stop (audit S5) made the single-sweep writer split one
    sweep into two directions, so the column holds mA even though both
    directions are present. The recorded Isc settles which unit it is."""
    path = _legacy_report(tmp_path / "old_split.csv", [
        (("1", "Reverse", "V"), list(V[:3])), (("1", "Reverse", "J"), list(I[:3] * 1e3)),
        (("1", "Forward", "V"), list(V[2:])), (("1", "Forward", "J"), list(I[2:] * 1e3)),
    ], summary_rows=["Forward"])
    loaded = _loaded_currents(window.controller, path)
    np.testing.assert_allclose(np.sort(loaded["Reverse"][1]),
                               np.sort(I[:3]), rtol=1e-6)


def test_a_legacy_report_without_an_isc_falls_back_to_its_shape(
        window, tmp_path):
    """An empty holder has no usable Isc; a single-direction legacy report
    can only have come from the writer that stored mA."""
    i_dark = np.array([1.6e-10, 1.1e-10, 0.4e-10, -0.3e-10])
    path = _legacy_report(tmp_path / "old_dark.csv", [
        (("1", "Forward", "V"), list(V)), (("1", "Forward", "J"), list(i_dark * 1e3)),
    ], isc_ma="nan")
    v, i = _loaded_currents(window.controller, path)["Forward"]
    np.testing.assert_allclose(i, i_dark[np.argsort(V)], rtol=1e-6)


# ---------------------------------------------------------------------------
# 4. Calibration reports follow the same rule
# ---------------------------------------------------------------------------
@pytest.fixture
def calibration():
    """Only the report writer is under test, so it runs against a stand-in
    for the window: building a real CalibrationWindow next to the main
    window in one test hangs offscreen (see audit G1 for the family)."""
    from types import SimpleNamespace
    from solarjv_analyzer.windows.calibration_window import CalibrationWindow
    stand_in = SimpleNamespace(
        spin_target_isc=SimpleNamespace(value=lambda: ISC_MA),
        spin_tolerance=SimpleNamespace(value=lambda: 5.0),
        _discard_calibration_raw=lambda: None,
    )
    stand_in._write_calibration_report = (
        lambda *a: CalibrationWindow._write_calibration_report(stand_in, *a))
    return stand_in


def _write_calibration(calibration, path):
    from types import SimpleNamespace
    procedure = SimpleNamespace(
        start_voltage=1.2, stop_voltage=-0.2, step_size=-0.01, sweep_rate=0.1,
        device_area=AREA, compliance_current=0.18, user_name="yaman3397",
        compliance_clipped_points=0,
        _voltages=list(V), _currents=list(I),
        filter_compliance_points=lambda v, i, c: (v, i, 0),
    )
    metrics = {"Isc": ISC_MA, "Jsc": ISC_MA / AREA, "Voc": 1000.0,
               "FF": 80.0, "EFF": 12.0}
    calibration._write_calibration_report(str(path), procedure, metrics, "PASS")
    return str(path)


def test_a_calibration_report_stores_current_density(calibration, tmp_path):
    path = _write_calibration(calibration, tmp_path / "calibration.csv")
    block = _data_block(path)
    assert {key[2] for key in block} == {"V", "J (mA/cm2)"}
    np.testing.assert_allclose(block[("1", "Forward", "J (mA/cm2)")], J, rtol=1e-6)


def test_a_calibration_report_reopens_at_the_measured_current(
        calibration, window, tmp_path):
    path = _write_calibration(calibration, tmp_path / "calibration.csv")
    _assert_current_is(_loaded_currents(window.controller, path), "Forward")


def test_a_legacy_calibration_report_holding_amperes_opens_unchanged(
        window, tmp_path):
    """Calibration reports keep their parameters one per row and carry no
    per-channel summary, so there is no Isc to compare against; the old
    calibration writer stored amperes."""
    lines = ["[[ EXPERIMENTAL PARAMETERS ]]", "Parameter,Value,Unit",
             f"Device Area,{AREA},cm²", "User Name,yaman3397,", "",
             "[[ ANALYSIS SUMMARY ]]", "Parameter,Value,Unit",
             f"Isc,{ISC_MA:.6f},mA", "Result,PASS,", "",
             "[[ MEASUREMENT DATA ]]", "channel,1,1",
             "direction,Forward,Forward", "value,V,J"]
    lines += [f",{float(v)!r},{float(i)!r}" for v, i in zip(V, I)]
    path = tmp_path / "old_calibration.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _assert_current_is(_loaded_currents(window.controller, str(path)), "Forward")


# ---------------------------------------------------------------------------
# The MUX bypass (issue 21): the one cell is "Direct", and reads back
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("writer", [_run_multi_file, _run_single_file],
                         ids=["one-file-per-channel", "all-channels-one-file"])
def test_a_direct_report_names_no_pixel_and_reads_back(window, tmp_path, writer):
    """Bypassed, the report must not claim pixel 1: Channel reads Direct,
    the data header says Direct and a MUX line says why. The loader turned
    every Channel field into an int and silently skipped anything else, so
    a Direct report would have opened empty."""
    c = window.controller
    c._run_direct = True
    path = writer(c, tmp_path, ["forward", "reverse"])
    text = open(path, encoding="utf-8").read()

    params = text.split("[[ EXPERIMENTAL PARAMETERS ]]\n")[1].splitlines()
    row = dict(zip(params[0].split(","), params[1].split(",")))
    assert row["MUX"] == "bypassed (direct)"
    summary = text.split("[[ ANALYSIS SUMMARY ]]\n")[1].splitlines()
    assert [r.split(",")[0] for r in summary[1:3]] == ["Direct_Forward",
                                                       "Direct_Reverse"]
    block = _data_block(path)
    np.testing.assert_allclose(block[("Direct", "Forward", "J (mA/cm2)")],
                               J, rtol=1e-6)

    loaded = _loaded_currents(c, path)
    assert set(loaded) == {"Forward", "Reverse"}
    _assert_current_is(loaded, "Forward")


def test_a_direct_per_channel_report_is_named_direct(window, tmp_path):
    c = window.controller
    c._run_direct = True
    path = _run_multi_file(c, tmp_path, ["forward"])
    assert os.path.basename(path).endswith("_direct.csv"), path


def test_a_normal_report_has_no_mux_line(window, tmp_path):
    path = _run_single_file(window.controller, tmp_path, ["forward"])
    text = open(path, encoding="utf-8").read()
    assert "MUX" not in text.split("[[ ANALYSIS SUMMARY ]]")[0]
    assert ("1", "Forward", "J (mA/cm2)") in _data_block(path)


def test_a_bypassed_run_measures_the_one_cell_only(window):
    """Six ticked channels would otherwise sweep the same cell six times."""
    c = window.controller
    window.instrument_manager.set_mux_bypass(True)
    try:
        assert c._run_channels([1, 2, 3, 4, 5, 6]) == [1]
        assert c._run_direct is True
        assert c._channels_tag([1]) == "direct"
    finally:
        window.instrument_manager.set_mux_bypass(False)
    assert c._run_channels([2, 5]) == [2, 5]
    assert c._run_direct is False
    assert c._channels_tag([2, 5]) == "ch2_5"
