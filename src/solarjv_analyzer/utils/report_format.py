"""The current column of a report's ``[[ MEASUREMENT DATA ]]`` block.

One rule, shared by every writer and the reader (audit D1): the column is
current density in mA/cm2 and its label says so. Before 2026-12-07 it was
labelled plain ``J`` and held amperes in dual-sweep and calibration reports
but milliamps in single-sweep reports -- never mA/cm2.
"""
from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

#: Current density, what every new report writes.
J_COLUMN = "J (mA/cm2)"
#: Raw current. Written only when a sweep's device area is unknown, so the
#: file is still labelled truthfully instead of guessing an area.
CURRENT_COLUMN = "I (A)"
#: The pre-fix label. Its unit has to be inferred: see `legacy_current_scale`.
LEGACY_J_COLUMN = "J"

#: Significant figures for the data block. The Keithley 2400 resolves 6.5
#: digits; fixed decimals would erase low currents (160 pA on 0.05 cm2 is
#: 3.2e-6 mA/cm2, which six decimals round to 0.000003).
DATA_FLOAT_FORMAT = "%.8g"


def valid_area(area) -> float | None:
    """`area` as a positive, finite float in cm2, or None."""
    try:
        value = float(area)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def parse_area(text) -> float | None:
    """Area from a parameter value such as ``"0.089 cm2"`` or ``0.089``."""
    if isinstance(text, str):
        text = text.strip().split()[0] if text.strip() else ""
    return valid_area(text)


def current_column(currents_a, area_cm2):
    """``(label, values)`` for one sweep's current column.

    J in mA/cm2 when the area is known; otherwise the raw current under its
    own label, so the file never carries a number in an unstated unit.
    """
    currents = np.asarray(currents_a, dtype=float)
    area = valid_area(area_cm2)
    if area is None:
        logger.error(
            "Device area unknown for this sweep -- writing raw current "
            f"under '{CURRENT_COLUMN}' instead of current density.")
        return CURRENT_COLUMN, currents
    return J_COLUMN, currents / area * 1e3


def legacy_current_scale(voltages, values, isc_ma, *, both_directions,
                         calibration) -> float:
    """Factor that turns a pre-fix ``J`` column into amperes (1.0 or 1e-3).

    The old writers stored amperes (both sweep directions, and calibration)
    or milliamps (single direction). The recorded Isc decides when there is
    one: the column's value nearest V = 0 is compared with Isc read both
    ways, and the closer reading wins -- the two candidates are 1000x apart.
    Without a usable Isc (an empty holder, a calibration file) the file's
    shape decides. The shape alone misreads one case: an off-grid stop
    (audit S5) made the single-direction writer split one sweep in two.
    """
    v = np.asarray(voltages, dtype=float)
    j = np.asarray(values, dtype=float)
    ok = np.isfinite(v) & np.isfinite(j)
    try:
        isc = abs(float(isc_ma))
    except (TypeError, ValueError):
        isc = float("nan")
    if math.isfinite(isc) and isc > 0 and np.any(ok):
        near_zero = abs(j[ok][int(np.argmin(np.abs(v[ok])))])
        if near_zero > 0:
            off_if_amperes = abs(math.log10(near_zero * 1e3 / isc))
            off_if_milliamps = abs(math.log10(near_zero / isc))
            return 1.0 if off_if_amperes < off_if_milliamps else 1e-3
    return 1.0 if (calibration or both_directions) else 1e-3
