"""A failed contact suppresses performance claims, not the whole measurement.

The gate used to set all twelve metrics to NaN. That deleted precisely the
numbers that diagnose a dead cell — Rsh above all, which separates a shunted
device from a disconnected one — and it did so at the only moment anybody
needs them. Two users spent days on it: a 3 eV cell at microamps and a dark
scan where Isc is zero by definition both came back completely blank, read as
"the software says my cells are shunted".

The split is by what each metric CLAIMS, not by whether it can be computed:

  * EFF, FF, Vmpp, Jmpp, Pmpp assert the device generated power. Computed
    from a noise floor they are fabrications -- an empty sample holder
    produces a confident Vmpp of -190 mV. These stay suppressed.

  * Voc, Isc, Jsc, Rsh, Rs, Rho_shunt, Rsq describe the measured curve. They
    stay honest at any magnitude and are the whole point of measuring a cell
    that does not work. These are kept.
"""
import numpy as np
import pytest

from solarjv_analyzer.analysis.analysis import compute_jv_metrics

PERFORMANCE = ("EFF", "FF", "Vmpp", "Jmpp", "Pmpp")
# Rs is not here: it is defined as the slope AT Voc, and a curve with no
# photocurrent has no Voc. See the dark-scan test below.
DIAGNOSTIC = ("Isc", "Jsc", "Rsh")


def _shunt_only(resistance_ohm=5.0e6, area=0.089):
    """A pure resistor: no photocurrent, so Isc = 0 and the gate must fire."""
    v = np.round(np.arange(1.2, -0.201, -0.01), 2)
    return v, v / resistance_ohm, area


def test_the_gate_still_fires():
    v, i, area = _shunt_only()
    m = compute_jv_metrics(v, i, area_cm2=area, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3)
    assert m["contact_ok"] is False


def test_performance_metrics_are_still_suppressed():
    """These would be invented from noise, so they must not be reported."""
    v, i, area = _shunt_only()
    m = compute_jv_metrics(v, i, area_cm2=area, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3)
    for key in PERFORMANCE:
        assert np.isnan(m[key]), f"{key} asserts power generation and must be NaN"


def test_the_diagnostics_survive():
    v, i, area = _shunt_only()
    m = compute_jv_metrics(v, i, area_cm2=area, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3)
    for key in DIAGNOSTIC:
        assert not np.isnan(m[key]), (
            f"{key} describes the curve and is what diagnoses a dead cell")


def test_rsh_still_tells_a_short_from_an_open_circuit():
    """The question a dead cell actually poses. A 5 kOhm shunt and an open
    holder must come back as visibly different numbers, not as two NaNs."""
    shunted = compute_jv_metrics(*_shunt_only(5.0e3)[:2], area_cm2=0.089,
                                 incident_power_mw_per_cm2=100.0,
                                 contact_threshold_a=1e-3)
    open_circuit = compute_jv_metrics(*_shunt_only(5.0e9)[:2], area_cm2=0.089,
                                      incident_power_mw_per_cm2=100.0,
                                      contact_threshold_a=1e-3)

    assert shunted["Rsh"] == pytest.approx(5.0e3, rel=0.05)
    assert open_circuit["Rsh"] > 1e8
    assert open_circuit["Rsh"] > shunted["Rsh"] * 1000


def test_a_dark_scan_reports_its_shunt_and_no_fake_series_resistance():
    """Isc is zero by definition in the dark, so the gate always fires.

    Ground truth (analytic): I = I0(exp(V/nVt) - 1) + V/Rsh with I0 = 1e-12,
    n = 1.8, Rsh = 5 MOhm. The local resistance at V = 0 is
    1/(I0/(n*Vt) + 1/Rsh) = 4.9995 MOhm. Tolerance 2 %: the curve is linear
    to 1e-5 over the +-25 mV fit window, so the only error is the window
    average itself.

    Rs is the slope at Voc, and with no photocurrent there is no Voc. The
    previous version asserted only that Rs was finite, and it passed on
    Rs = 5 MOhm -- the shunt again, read at V = 0 where a dark "Voc" of 0
    put the Rs window. A number that is just Rsh relabelled must not be
    reported as a series resistance."""
    v = np.round(np.arange(1.2, -0.201, -0.01), 2)
    i = 1e-12 * (np.exp(v / (1.8 * 0.0257)) - 1.0) + v / 5.0e6

    m = compute_jv_metrics(v, i, area_cm2=0.089, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3, sample_thickness_um=500)

    assert m["contact_ok"] is False
    assert m["Rsh"] == pytest.approx(4.9995e6, rel=0.02)
    assert np.isnan(m["Voc"]), "a dark curve has no open-circuit voltage"
    assert not np.isfinite(m["Rs"]), (
        f"Rs = {m['Rs']:.4g} Ohm is the shunt read at V = 0, not Rs")
    assert np.isnan(m["EFF"]), "a dark scan has no efficiency"


def test_an_empty_holder_has_no_voc():
    """Pure noise, no device: Iph = 0, so no open-circuit voltage exists.

    134 pA rms is the empty-holder level measured on the rig. Any zero
    crossing of that noise is an accident of the noise, exactly like the
    -190 mV Vmpp the gate already suppresses, so Voc must be NaN too --
    and Rs, which is read at Voc, with it. Seeded so the test is
    deterministic. The fitted Isc is ~0.1 nA (the intercept of a fit to
    noise), an order of magnitude below the 1 nA noise floor."""
    v = np.round(np.arange(-0.2, 1.201, 0.01), 2)
    i = np.random.default_rng(7).normal(0.0, 134e-12, v.size)

    m = compute_jv_metrics(v, i, area_cm2=0.089, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3)

    assert m["contact_ok"] is False
    assert np.isnan(m["Voc"]), f"Voc = {m['Voc']} mV was made from noise"
    assert not np.isfinite(m["Rs"])
    assert np.isfinite(m["Rsh"]), "Rsh is what says 'nothing connected'"
    assert m["Rsh"] > 1e8


def _wide_bandgap_cell(isc_a):
    """Ideal 3 eV cell, analytic: n = 1.8, Voc = 1.9 V by construction
    (I0 = Isc / exp(Voc/(n*Vt))), Rsh = 1 GOhm, swept -0.2 .. 2.2 V."""
    vt, n, rsh = 0.0257, 1.8, 1e9
    i0 = isc_a / np.exp(1.9 / (n * vt))
    v = np.round(np.arange(-0.2, 2.201, 0.01), 2)
    i = -(isc_a - i0 * (np.exp(v / (n * vt)) - 1.0) - v / rsh)
    return v, i


def test_a_real_cell_below_the_gate_keeps_its_voc():
    """The noise-floor rule must not touch a real cell: a 3 eV cell at
    1.6 uA (the weakest case reported) is 1600x above the 1 nA noise floor.

    Ground truth: brentq root of the analytic I(V) = 1899.9 mV. Tolerance
    5 mV: 10 mV steps on a smooth curve, local linear fit across the
    bracketing points, so the error is a small fraction of one step."""
    v, i = _wide_bandgap_cell(1.6e-6)

    m = compute_jv_metrics(v, i, area_cm2=0.089, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3)

    assert m["contact_ok"] is False          # 1.6 uA < 1 mA: the gate fires
    assert m["Voc"] == pytest.approx(1899.9, abs=5.0)


def test_the_default_gate_separates_an_empty_holder_from_a_3ev_cell():
    """The default threshold is a judgement about which currents are
    "nothing connected". The two measured anchors are an empty holder at
    134 pA and the weakest real 3 eV cell at 1.6 uA. The old 1 mA default
    sat 600x ABOVE that cell, so every wide-bandgap measurement was
    declared a failed contact. The default must lie between the two."""
    from solarjv_analyzer.procedures.jv_procedure import JVProcedure

    default = float(JVProcedure().contact_threshold)

    v, i = _wide_bandgap_cell(1.6e-6)
    cell = compute_jv_metrics(v, i, area_cm2=0.089,
                              incident_power_mw_per_cm2=100.0,
                              contact_threshold_a=default)
    v = np.round(np.arange(-0.2, 1.201, 0.01), 2)
    noise = np.random.default_rng(7).normal(0.0, 134e-12, v.size)
    empty = compute_jv_metrics(v, noise, area_cm2=0.089,
                               incident_power_mw_per_cm2=100.0,
                               contact_threshold_a=default)

    assert cell["contact_ok"] is True, f"default {default} A gates a real cell"
    assert np.isfinite(cell["EFF"]) and cell["EFF"] > 0
    assert empty["contact_ok"] is False, f"default {default} A passes noise"


def test_the_inputs_are_never_touched():
    v, i, area = _shunt_only()
    m = compute_jv_metrics(v, i, area_cm2=area, incident_power_mw_per_cm2=100.0,
                           contact_threshold_a=1e-3)
    assert m["A"] == pytest.approx(area)
    assert m["Incd. Pwr"] == pytest.approx(100.0)
