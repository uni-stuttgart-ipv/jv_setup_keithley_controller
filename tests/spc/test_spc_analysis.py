"""SPC metrics, against values worked out by hand from a constructed series.

SPC holds a current and logs the voltage (docs/plans/spc-mode.md). The
summary is the voltage's start, end, mean and drift, plus SPO's power
metrics computed from the generated power P_gen = -(V*I).

Reference series (n-i-p, generating in Q4):
    t = 0, 1, ..., 99 s
    V(t) = 1.10 - 0.001 t   V   (a linear Voc-like decay)
    I    = -1.0e-3 A           (held)
so P_gen = V * 1e-3 W, i.e. numerically P_gen in mW equals V in volts.

    initial V = mean of t = 0..4   = 1.10 - 0.002 = 1.098 V
    final V   = mean of t = 95..99 = 1.10 - 0.097 = 1.003 V
    mean V    = 1.10 - 0.0495       = 1.0505 V
    voltage drift = (1.003 - 1.098) / 1.098 * 100 = -8.65209... %
    mean P    = 1.0505 mW, power drift equal to the voltage drift
    energy    = 1e-3 * (1.10*99 - 0.001*99**2/2) = 0.1039995 J
                (trapezoid is exact on a linear integrand)
"""

import math

import numpy as np
import pytest
from pytest import approx

from solarjv_analyzer.spc.spc_analysis import (
    SPC_METRICS_UNITS,
    compute_spc_metrics,
)

T = np.arange(100, dtype=float)
V = 1.10 - 0.001 * T
I_NIP = np.full_like(T, -1.0e-3)
DRIFT = (1.003 - 1.098) / 1.098 * 100.0


def test_voltage_metrics_of_a_linear_decay():
    m = compute_spc_metrics(T, V, I_NIP)

    assert m["hold_current_a"] == approx(-1.0e-3)
    assert m["initial_voltage_v"] == approx(1.098, abs=1e-9)
    assert m["final_voltage_v"] == approx(1.003, abs=1e-9)
    assert m["mean_voltage_v"] == approx(1.0505, abs=1e-9)
    # Rounded to 3 decimals, like SPO's drift.
    assert m["voltage_drift_percent"] == approx(DRIFT, abs=5e-4)
    assert m["voltage_drift_percent"] < 0, "a decline reads negative"
    assert m["hold_duration_s"] == approx(99.0)
    assert m["sample_count"] == 100


def test_power_metrics_use_generated_power():
    """P_gen = -(V*I) is positive while the cell generates, so a decay
    reads as negative drift, as it does in SPO."""
    m = compute_spc_metrics(T, V, I_NIP)

    assert m["mean_power_mw"] == approx(1.0505, abs=1e-4)
    assert m["initial_power_mw"] == approx(1.098, abs=1e-4)
    assert m["final_power_mw"] == approx(1.003, abs=1e-4)
    assert m["power_drift_percent"] == approx(DRIFT, abs=5e-4)
    assert m["max_power_mw"] == approx(1.10, abs=1e-4)
    assert m["min_power_mw"] == approx(1.001, abs=1e-4)
    assert m["total_energy_j"] == approx(0.1039995, abs=1e-6)


def test_p_i_n_is_the_same_cell_mirrored():
    """V -> -V, I -> -I (Q2). Drift is (V_f - V_i) / V_i, unchanged when
    both voltages flip sign, so it is identical; the
    reported voltages keep their sign, like Vmpp."""
    nip = compute_spc_metrics(T, V, I_NIP)
    pin = compute_spc_metrics(T, -V, -I_NIP)

    assert pin["initial_voltage_v"] == approx(-1.098, abs=1e-9)
    assert pin["final_voltage_v"] == approx(-1.003, abs=1e-9)
    assert pin["hold_current_a"] == approx(+1.0e-3)
    for key in ("voltage_drift_percent", "power_drift_percent",
                "mean_power_mw", "total_energy_j"):
        assert pin[key] == approx(nip[key]), key


def test_open_circuit_has_no_power_drift():
    """0 A is Voc tracking: the voltage is the result and the power is zero,
    so a power drift is undefined -- NaN, not 0 (SPO's rule)."""
    m = compute_spc_metrics(T, V, np.zeros_like(T))

    assert m["hold_current_a"] == 0.0
    assert m["mean_power_mw"] == 0.0
    assert math.isnan(m["power_drift_percent"])
    assert m["voltage_drift_percent"] == approx(DRIFT, abs=5e-4)


def test_a_zero_voltage_baseline_has_no_voltage_drift():
    m = compute_spc_metrics(T, np.zeros_like(T), I_NIP)
    assert math.isnan(m["voltage_drift_percent"])


def test_compliance_hits_are_counted_not_removed():
    """Plan B4: samples at the compliance limit are flagged and counted;
    they stay in every metric."""
    status = ["OK"] * 100
    for k in (10, 50, 99):
        status[k] = "COMPLIANCE"

    m = compute_spc_metrics(T, V, I_NIP, status=status)

    assert m["compliance_hits"] == 3
    assert m["sample_count"] == 100
    assert m["mean_voltage_v"] == approx(1.0505, abs=1e-9)


def test_a_nan_sample_is_dropped_from_every_metric():
    v = V.copy()
    v[50] = np.nan
    m = compute_spc_metrics(T, v, I_NIP)

    assert m["sample_count"] == 99
    expected_mean = (V.sum() - V[50]) / 99
    # Voltages are reported to 1 uV (6 decimals), so half of that.
    assert m["mean_voltage_v"] == approx(expected_mean, abs=5e-7)
    assert m["mean_power_mw"] == approx(expected_mean, abs=1e-4)


def test_out_of_order_samples_are_sorted_by_time():
    order = np.random.default_rng(0).permutation(100)
    m = compute_spc_metrics(T[order], V[order], I_NIP[order])
    assert m["initial_voltage_v"] == approx(1.098, abs=1e-9)
    assert m["final_voltage_v"] == approx(1.003, abs=1e-9)


def test_no_samples_gives_an_empty_summary():
    m = compute_spc_metrics([], [], [])
    assert m["sample_count"] == 0
    assert set(m) == {key for key, _ in SPC_METRICS_UNITS}


def test_every_metric_has_a_unit():
    m = compute_spc_metrics(T, V, I_NIP)
    assert list(m) == [key for key, _ in SPC_METRICS_UNITS]


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError):
        compute_spc_metrics(T, V[:-1], I_NIP)


@pytest.mark.parametrize("sign", [+1.0, -1.0], ids=["n-i-p", "p-i-n"])
def test_a_cell_driven_into_reverse_bias_reads_as_a_collapse(sign):
    """The cell stops carrying the held current and the Keithley drives it
    through 0 V to the compliance limit, in reverse bias.

    n-i-p (sign +1): V = +0.90 V for t = 0..9, then -21.0 V for t = 10..19,
    I = -1 mA held. p-i-n (sign -1) is the mirror: V = -0.90 -> +21.0 V,
    I = +1 mA. Edge means are 0.90 and -21.0 (times sign), so

        voltage drift = (V_f - V_i) / V_i * 100 = (-21.9 / 0.9) * 100
                      = -2433.333... %

    negative: the cell collapsed. |V| grows here (0.9 -> 21), so a drift on
    |V| reads +2233 % -- a dead cell reported as a large improvement.
    P_gen = -(V*I) goes 0.9 mW -> -21 mW, so the power drift is the same
    -2433.333 % (constant current: power drift equals voltage drift).
    """
    t = np.arange(20, dtype=float)
    v = sign * np.where(t < 10, 0.90, -21.0)
    i = np.full_like(t, -sign * 1.0e-3)
    m = compute_spc_metrics(t, v, i)
    expected = (-21.0 - 0.90) / 0.90 * 100.0
    assert m["voltage_drift_percent"] == approx(expected, abs=5e-4)
    assert m["voltage_drift_percent"] < 0, "a collapse must read negative"
    assert m["power_drift_percent"] == approx(expected, abs=5e-4)
