"""Isc is reported in milliamps.

It used to be amperes, which read badly in the Channel Analysis table beside
Jsc in mA/cm2 — a 59.6 mA cell showed as 0.0596. Isc is a RESULT, never an
input, so the unit could be changed at its source and everything that displays
or files it follows. The one genuine input, the calibration gate's Target Isc,
moved with it (tests/gui/test_calibration_isc_units.py).

These tests exist because the unit lives in three places that have to agree:
the declared label, the computed number, and whatever reads a saved report
back. A label changed without its value is a silent factor of 1000.
"""
import math

import numpy as np
import pytest

from solarjv_analyzer.analysis.analysis import (
    ANALYSIS_LABELS_UNITS,
    compute_jv_metrics,
)


def test_the_declared_unit_is_milliamps():
    assert dict(ANALYSIS_LABELS_UNITS)["Isc"] == "mA"


def test_isc_is_the_current_in_milliamps(ideal_linear_cell_data):
    """The fixture's cell short-circuits at 0.1 A by construction, so the
    metric must read 100 — the same current, expressed in mA, not the same
    number relabelled."""
    metrics = compute_jv_metrics(
        ideal_linear_cell_data["v_raw"],
        ideal_linear_cell_data["i_raw"],
        area_cm2=ideal_linear_cell_data["area_cm2"],
        incident_power_mw_per_cm2=ideal_linear_cell_data[
            "incident_power_mw_per_cm2"],
    )

    assert metrics["Isc"] == pytest.approx(100.0, rel=1e-3)


def test_isc_and_jsc_agree_by_a_plain_division(ideal_linear_cell_data):
    """Jsc is a current DENSITY in mA/cm2 and was always in milliamps. With
    Isc in mA too, Isc / area IS Jsc. If these ever differ by 1000, one was
    converted and the other was not."""
    area = ideal_linear_cell_data["area_cm2"]
    metrics = compute_jv_metrics(
        ideal_linear_cell_data["v_raw"],
        ideal_linear_cell_data["i_raw"],
        area_cm2=area,
        incident_power_mw_per_cm2=100.0,
    )

    assert metrics["Isc"] / area == pytest.approx(metrics["Jsc"], rel=1e-2)


def test_a_microamp_cell_is_not_rounded_away():
    """Isc was rounded to 6 decimals in amperes — one microamp. Three
    decimals in milliamps is exactly that resolution; fewer would discard
    measurement the instrument actually made."""
    voltage = np.arange(-0.1, 0.71, 0.01).round(2)
    current = -(0.0000125 - 0.0000125 * voltage)      # 12.5 uA at V=0

    metrics = compute_jv_metrics(voltage, current, area_cm2=1.0,
                                 incident_power_mw_per_cm2=100.0)

    assert math.isfinite(metrics["Isc"])
    assert metrics["Isc"] == pytest.approx(0.0125, abs=5e-4), (
        "a microamp-scale Isc was rounded away")
