"""The SPC report: SPO's report with a Status column, and its reader.

Writing is `SpoReport`'s (journal, verified report, block tags); SPC only
adds the Status column. A `Hold Current (A)` parameter is what marks a file
as SPC: the SPO loader refuses files that carry it.
"""

from solarjv_analyzer.spo.spo_report import SpoReport

MARKER = "Hold Current (A)"     # in the [[ EXPERIMENTAL PARAMETERS ]] header


class SpcReport(SpoReport):
    RAW_HEADER = SpoReport.RAW_HEADER + ["Status"]
    SERIES_HEADER = SpoReport.SERIES_HEADER + ",Status"
    MODE_NAME = "SPC"

    @staticmethod
    def _series_line(row) -> str:
        *base, status = row
        return SpoReport._series_line(base) + f",{status}"


def _strip_unit(header: str) -> str:
    """`Hold Current (A)` -> `Hold Current`."""
    return header.rsplit(" (", 1)[0] if header.endswith(")") else header


def _block(lines, tag):
    """The (header, values) rows of a column-wise block, or ([], [])."""
    if tag not in lines:
        return [], []
    start = lines.index(tag)
    rows = lines[start + 1:start + 3]
    if len(rows) < 2:
        return [], []
    return [c.strip() for c in rows[0].split(",")], [c.strip() for c in rows[1].split(",")]


def _number(text):
    try:
        return float(text)
    except ValueError:
        return text


def read_report(path: str) -> dict:
    """Read a finalised SPC report.

    Returns times (s), voltages (V), currents (A), powers_mw (as written:
    V*I, negative while generating), status, metrics and parameters (by name
    without unit, values as text). Raises ValueError for any file that is
    not an SPC report.
    """
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()

    names, values = _block(lines, "[[ EXPERIMENTAL PARAMETERS ]]")
    if MARKER not in names:
        raise ValueError("not an SPC report (no Hold Current parameter)")
    parameters = {_strip_unit(n): v for n, v in zip(names, values)}

    names, values = _block(lines, "[[ ANALYSIS SUMMARY ]]")
    metrics = {_strip_unit(n): _number(v) for n, v in zip(names, values)
               if n.lower() != "channel"}

    tag = "[[ TIME SERIES DATA ]]"
    if tag not in lines:
        raise ValueError("no [[ TIME SERIES DATA ]] section")
    # Last occurrence: operator notes above it could contain the tag text.
    start = len(lines) - 1 - lines[::-1].index(tag)
    data = {"times": [], "voltages": [], "currents": [], "powers_mw": [],
            "status": []}
    for row in lines[start + 2:]:                 # skip the tag and header
        parts = row.split(",")
        if len(parts) < 5:
            continue
        try:
            numbers = [float(p) for p in parts[:4]]
        except ValueError:
            continue
        for key, value in zip(("times", "voltages", "currents", "powers_mw"),
                              numbers):
            data[key].append(value)
        data["status"].append(parts[4].strip())
    if not data["times"]:
        raise ValueError("no time-series rows")
    data.update(metrics=metrics, parameters=parameters)
    return data
