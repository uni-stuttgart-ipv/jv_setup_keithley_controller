"""SPC summary metrics: what the voltage did under a held current.

The voltage metrics are new; the power metrics are SPO's own
(`compute_spo_metrics`), from the generated power P_gen = -(V*I), so a
decaying cell reads as negative drift in both modes.
"""

import logging

import numpy as np

from solarjv_analyzer.spo.spo_analysis import compute_spo_metrics

logger = logging.getLogger(__name__)

SPC_METRICS_UNITS = [
    ("hold_current_a", "A"),
    ("hold_duration_s", "s"),
    ("initial_voltage_v", "V"),
    ("final_voltage_v", "V"),
    ("mean_voltage_v", "V"),
    ("std_voltage_v", "V"),
    ("voltage_drift_percent", "%"),
    ("mean_power_mw", "mW"),
    ("std_power_mw", "mW"),
    ("power_drift_percent", "%"),
    ("max_power_mw", "mW"),
    ("min_power_mw", "mW"),
    ("initial_power_mw", "mW"),
    ("final_power_mw", "mW"),
    ("total_energy_j", "J"),
    ("compliance_hits", ""),
    ("sample_count", ""),
]

COMPLIANCE = "COMPLIANCE"     # the Status of a sample at the voltage limit

# SPO's keys, under the names they get here.
_POWER_KEYS = {
    "hold_duration_s": "hold_duration_s",
    "mean_power_mw": "mean_power_mw",
    "std_power_mw": "std_power_mw",
    "power_drift_percent": "drift_percent",
    "max_power_mw": "max_power_mw",
    "min_power_mw": "min_power_mw",
    "initial_power_mw": "initial_power_mw",
    "final_power_mw": "final_power_mw",
    "total_energy_j": "total_energy_j",
}


def compute_spc_metrics(time_s, voltage_v, current_a, status=None) -> dict:
    """Summarise a constant-current hold.

    Voltages keep their sign (p-i-n holds in Q2, so its voltage is
    negative); the drift is relative to the signed initial voltage,
    (V_f - V_i) / V_i, so a decline reads negative for either architecture
    -- including a cell driven through 0 V into reverse bias, where a drift
    on |V| would read as a large gain. Edges are the mean of the first / last 5 samples,
    as in SPO. Samples at the compliance limit are counted, never removed.
    """
    t = np.asarray(time_s, dtype=float)
    v = np.asarray(voltage_v, dtype=float)
    i = np.asarray(current_a, dtype=float)
    if not (t.size == v.size == i.size):
        raise ValueError(
            f"time/voltage/current length mismatch: {t.size}/{v.size}/{i.size}")

    hits = sum(1 for s in (status or ()) if s == COMPLIANCE)
    keep = ~(np.isnan(t) | np.isnan(v) | np.isnan(i))
    t, v, i = t[keep], v[keep], i[keep]
    n = t.size
    if n == 0:
        logger.warning("compute_spc_metrics called with no usable samples.")
        empty = {key: 0.0 for key, _ in SPC_METRICS_UNITS}
        empty.update(compliance_hits=hits, sample_count=0)
        return empty

    order = np.argsort(t, kind="stable")
    t, v, i = t[order], v[order], i[order]

    edge = min(5, n)
    initial_v = float(np.mean(v[:edge]))
    final_v = float(np.mean(v[-edge:]))
    if abs(initial_v) > 1e-6:                  # > 1 uV: a measurable baseline
        drift = (final_v - initial_v) / initial_v * 100.0
    else:
        drift = float("nan")                   # undefined, not 0
        logger.warning("Initial voltage ~0; voltage drift is undefined (NaN).")

    power = compute_spo_metrics(t, i, v)
    out = {
        "hold_current_a": float(np.mean(i)),
        "initial_voltage_v": round(initial_v, 6),
        "final_voltage_v": round(final_v, 6),
        "mean_voltage_v": round(float(np.mean(v)), 6),
        "std_voltage_v": round(float(np.std(v)), 6),
        "voltage_drift_percent": round(drift, 3),
    }
    out.update({key: power[src] for key, src in _POWER_KEYS.items()})
    out.update(compliance_hits=hits, sample_count=int(n))
    return {key: out[key] for key, _ in SPC_METRICS_UNITS}
