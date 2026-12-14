"""What SpoProcedure sends to the Keithley and writes to disk, pinned exactly.

A characterisation test: the expected values are what SPO did before the
hook refactor that SPC is built on (docs/plans/spc-mode.md, step 4). SPO
holds real cells on a real SourceMeter, so a refactor that reorders one SCPI
command or renames one file is a behaviour change, and this file says so.

The instrument is a recorder and the clock is fake, so a 3-sample hold runs
in microseconds and the sample times are exact.
"""

import os

import pytest

from solarjv_analyzer.procedures import jv_procedure
from solarjv_analyzer.spo import spo_procedure
from solarjv_analyzer.spo.spo_procedure import SpoProcedure
from solarjv_analyzer.store import paths


class FakeClock:
    """time.time / sleep / strftime, advanced only by sleep()."""

    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, float(seconds))

    @staticmethod
    def strftime(_fmt):
        return "2026-12-14T10-00-00"


class Keithley:
    """Records every write and query; answers :READ? from a script."""

    def __init__(self, readings):
        self.log = []
        self._readings = list(readings)

    def write(self, cmd):
        self.log.append(("write", cmd))

    def ask(self, cmd):
        self.log.append(("ask", cmd))
        if cmd == ":SYST:ERR?":
            return '0,"No error"'
        if cmd == ":READ?":
            return self._readings.pop(0)
        raise AssertionError(f"unexpected query {cmd}")


class Mux:
    def __init__(self):
        self.log = []

    def select_channel(self, ch):
        self.log.append(("select", ch))

    def deselect_channel(self, ch):
        self.log.append(("deselect", ch))


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(spo_procedure, "time", c)
    monkeypatch.setattr(jv_procedure, "time", c)
    return c


def make(tmp_path, readings, **params):
    keithley = Keithley(readings)
    mux = Mux()
    proc = SpoProcedure(instrument=keithley, mux=mux, username="tester",
                        csv_path=str(tmp_path / "spo_ch3_raw.csv"))
    proc.hold_voltage = -0.85
    proc.hold_duration = 3.0
    proc.sampling_interval = 1.0
    proc.preconditioning_time = 0.5
    proc.active_channel = 3
    proc.sense_mode = "4-wire"
    proc.compliance_current = 0.05
    proc.nplc = 1.0
    proc.device_area = 0.09
    for k, v in params.items():
        setattr(proc, k, v)
    events = []
    proc.emit = lambda topic, record: events.append((topic, record))
    proc.should_stop = lambda: False
    return proc, keithley, mux, events


READINGS = ["-8.500000E-01,1.700000E-03",
            "-8.500000E-01,1.690000E-03",
            "-8.500000E-01,1.680000E-03"]


STARTUP_SCPI = [
    ("write", ":OUTP OFF"),
    ("write", ":ABOR"),
    ("write", ":TRIG:CLE"),
    ("write", "*CLS"),
    ("write", "*RST"),
    ("ask", ":SYST:ERR?"),
    ("write", ":SOUR:FUNC VOLT"),
    ("write", ":SOUR:VOLT:MODE FIX"),
    ("write", ":SOUR:VOLT -0.85"),
    ("write", ":SENS:FUNC 'CURR'"),
    ("write", ":SYST:RSEN ON"),
    ("write", ":SENS:CURR:PROT 0.05"),
    ("write", ":SENS:CURR:NPLC 1.000"),
    ("write", ":SENS:CURR:RANG:AUTO ON"),
    ("write", ":FORM:ELEM VOLT,CURR"),
    ("write", ":FORM:DATA ASC"),
    ("ask", ":SYST:ERR?"),
]


def test_startup_sends_exactly_this_configuration(tmp_path, clock):
    proc, keithley, _, events = make(tmp_path, READINGS)

    proc.startup()

    assert keithley.log == STARTUP_SCPI
    assert events == [("status", "Configuring instrument..."),
                      ("status", "Pre-conditioning...")]


def test_two_wire_turns_remote_sense_off(tmp_path, clock):
    proc, keithley, _, _ = make(tmp_path, READINGS, sense_mode="2-wire")
    proc.startup()
    assert ("write", ":SYST:RSEN OFF") in keithley.log
    assert ("write", ":SYST:RSEN ON") not in keithley.log


def test_a_hold_samples_logs_and_journals_exactly_this(tmp_path, clock):
    proc, keithley, mux, events = make(tmp_path, READINGS)
    proc.startup()
    keithley.log.clear()
    events.clear()

    proc.execute()

    assert keithley.log == [
        ("write", ":OUTP ON"), ("ask", ":SYST:ERR?"),
        ("ask", ":READ?"), ("ask", ":READ?"), ("ask", ":READ?"),
    ]
    assert mux.log == [("select", 3), ("deselect", 3)]

    results = [r for t, r in events if t == "results"]
    assert [r["Time (s)"] for r in results] == [0.0, 1.0, 2.0]
    assert results[0] == {"Channel": 3, "Time (s)": 0.0,
                          "Voltage (V)": -0.85, "Current (A)": 0.0017,
                          "Power (W)": -0.85 * 0.0017}
    assert [r["Current (A)"] for r in results] == [0.0017, 0.00169, 0.00168]
    assert [e for e in events if e[0] == "status"] == [
        ("status", "Running"), ("status", "Complete")]
    progress = [r for t, r in events if t == "progress"]
    assert progress[-1] == 100.0

    assert proc.csv_path == str(tmp_path / "spo_ch3_raw.csv")
    assert proc.report.raw_path == proc.csv_path + paths.JOURNAL_SUFFIX
    with open(proc.report.raw_path, encoding="utf-8", newline="") as fh:
        journal = fh.read()                 # exact bytes: csv writes CRLF
    assert journal == (
        "# Hold Voltage: -0.85 V\n"
        "# Hold Duration: 3.0 s\n"
        "# Sampling Interval: 1.0 s\n"
        "# Pre-conditioning Time: 0.5 s\n"
        "# Channel: 3\n"
        "# Device Area: 0.09 cm2\n"
        "# User Name: tester\n"
        "\n"
        "Time (s),Voltage (V),Current (A),Power (W)\r\n"
        f"0.0,-0.85,0.0017,{-0.85 * 0.0017}\r\n"
        f"1.0,-0.85,0.00169,{-0.85 * 0.00169}\r\n"
        f"2.0,-0.85,0.00168,{-0.85 * 0.00168}\r\n"
    )


def test_the_final_report_is_exactly_this(tmp_path, clock):
    proc, _, _, _ = make(tmp_path, READINGS)
    proc.startup()
    proc.execute()
    proc.shutdown()

    target = proc.report.finalize({"Mean Power": 1.4}, {"Mean Power": "mW"},
                                  notes_text="lamp warm", save_notes=True)

    assert target == str(tmp_path / "spo_ch3_report.csv")
    with open(target, encoding="utf-8") as fh:
        report = fh.read()
    assert report == (
        "[[ EXPERIMENTAL PARAMETERS ]]\n"
        "Hold Voltage (V),Hold Duration (s),Sampling Interval (s),"
        "Pre-conditioning Time (s),Channel,Device Area (cm2),User Name\n"
        "-0.85,3.0,1.0,0.5,3,0.09,tester\n"
        "\n"
        "[[ ANALYSIS SUMMARY ]]\n"
        "Channel,Mean Power (mW)\n"
        "3,1.4\n"
        "\n"
        "[[ NOTES ]]\n"
        "lamp warm\n"
        "\n"
        "[[ TIME SERIES DATA ]]\n"
        "Time (s),Voltage (V),Current (A),Power (mW)\n"
        f"0.0,-0.85,0.0017,{-0.85 * 0.0017 * 1000.0}\n"
        f"1.0,-0.85,0.00169,{-0.85 * 0.00169 * 1000.0}\n"
        f"2.0,-0.85,0.00168,{-0.85 * 0.00168 * 1000.0}\n"
    )
    assert not os.path.exists(proc.report.raw_path)


def test_one_garbled_reading_is_retried_once(tmp_path, clock):
    proc, keithley, _, events = make(
        tmp_path, ["-8.5E-01"] + READINGS, hold_duration=1.0)
    proc.startup()
    proc.execute()

    results = [r for t, r in events if t == "results"]
    assert len(results) == 1
    assert results[0]["Current (A)"] == 0.0017
    assert keithley.log.count(("ask", ":READ?")) == 2


def test_two_garbled_readings_abort_the_hold_safely(tmp_path, clock):
    proc, keithley, mux, _ = make(tmp_path, ["-8.5E-01", "-8.5E-01"])
    proc.startup()
    keithley.log.clear()

    with pytest.raises(IndexError):
        proc.execute()

    assert keithley.log[-3:] == [
        ("write", ":OUTP OFF"), ("write", ":ABOR"), ("write", "*CLS")]
    assert mux.log[-1] == ("deselect", 3)


def test_an_abort_stops_sampling_and_says_aborted(tmp_path, clock):
    proc, _, _, events = make(tmp_path, READINGS)
    proc.startup()
    taken = []
    proc.should_stop = lambda: len(taken) >= 2
    real = proc._measure_point

    def measure():
        taken.append(1)
        return real()
    proc._measure_point = measure

    proc.execute()

    assert len([e for e in events if e[0] == "results"]) == 2
    assert ("status", "Aborted") in events


def test_an_abort_during_preconditioning_writes_no_file(tmp_path, clock):
    proc, keithley, _, _ = make(tmp_path, READINGS)
    proc.startup()
    proc.should_stop = lambda: True

    proc.execute()

    assert proc.report is None
    assert ("ask", ":READ?") not in keithley.log


def test_shutdown_turns_the_output_off_then_aborts(tmp_path, clock):
    proc, keithley, _, _ = make(tmp_path, READINGS)
    proc.startup()
    proc.execute()
    keithley.log.clear()

    proc.shutdown()

    assert keithley.log == [
        ("write", ":OUTP OFF"),
        ("write", ":OUTP OFF"), ("write", ":ABOR"), ("write", "*CLS")]


def test_without_a_path_it_writes_to_the_spo_folder(tmp_path, clock, monkeypatch):
    from solarjv_analyzer.utils.directory_manager import DirectoryManager
    import solarjv_analyzer.config as cfg
    monkeypatch.setattr(DirectoryManager, "_instance", None)
    monkeypatch.setattr(cfg, "RESULTS_ROOT", str(tmp_path / "results"))
    proc, _, _, _ = make(tmp_path, READINGS)
    proc._custom_csv_path = None
    dm = DirectoryManager()
    before = dm.mode

    proc.startup()
    proc.execute()

    folder, name = os.path.split(proc.csv_path)
    assert name == "spo_ch3_2026-12-14T10-00-00_raw.csv"
    assert "SPO" in folder.split(os.sep)
    assert dm.mode == before, "the shared DirectoryManager mode leaked"


def test_a_subclass_report_can_carry_an_extra_column(tmp_path):
    """The seam SPC's Status column uses: extra write_row values go to the
    journal after Power, and `_series_line` decides how the report shows
    them. SPO passes none, so its files are the ones pinned above."""
    from solarjv_analyzer.spo.spo_report import SpoReport

    class Tagged(SpoReport):
        RAW_HEADER = SpoReport.RAW_HEADER + ["Status"]
        SERIES_HEADER = SpoReport.SERIES_HEADER + ",Status"

        @staticmethod
        def _series_line(row):
            *base, status = row
            return SpoReport._series_line(base) + f",{status}"

    report = Tagged(str(tmp_path / "x_raw.csv"))
    report.init({"Channel": (1, "")})
    report.write_row(0.0, 1.2, 0.0, 0.0, "OK")
    report.write_row(1.0, 21.0, 0.0, 0.0, "COMPLIANCE")
    target = report.finalize({})

    with open(target, encoding="utf-8") as fh:
        tail = fh.read().split("[[ TIME SERIES DATA ]]\n")[1]
    assert tail == ("Time (s),Voltage (V),Current (A),Power (mW),Status\n"
                    "0.0,1.2,0.0,0.0,OK\n"
                    "1.0,21.0,0.0,0.0,COMPLIANCE\n")
    assert not os.path.exists(report.raw_path), "verified, so discarded"


# --- the MUX bypass (issue 21) ----------------------------------------------

class _BypassedManager:
    """What the instrument manager looks like with Bypass MUX ticked."""
    mux_bypassed = True
    mux = None
    keithley = None


def test_a_bypassed_hold_never_touches_a_mux_and_says_direct(tmp_path, clock):
    """With the cell wired straight to the Keithley the report must not
    claim a pixel: Channel reads Direct and a MUX line says why."""
    keithley = Keithley(READINGS)
    proc = SpoProcedure(instrument=keithley, mux=None, manager=_BypassedManager(),
                        username="tester",
                        csv_path=str(tmp_path / "spo_direct_raw.csv"))
    proc.hold_voltage = -0.85
    proc.hold_duration = 3.0
    proc.sampling_interval = 1.0
    proc.preconditioning_time = 0.5
    proc.active_channel = 1
    proc.sense_mode = "4-wire"
    proc.compliance_current = 0.05
    proc.nplc = 1.0
    proc.device_area = 0.09
    proc.emit = lambda topic, record: None
    proc.should_stop = lambda: False

    proc.startup()
    assert proc.mux is None, "startup() fetched a MUX despite the bypass"
    proc.execute()
    proc.shutdown()
    target = proc.report.finalize({"Mean Power": 1.4}, {"Mean Power": "mW"})

    with open(target, encoding="utf-8") as fh:
        report = fh.read()
    assert (
        "Hold Voltage (V),Hold Duration (s),Sampling Interval (s),"
        "Pre-conditioning Time (s),Channel,MUX,Device Area (cm2),User Name\n"
        "-0.85,3.0,1.0,0.5,Direct,bypassed (direct),0.09,tester\n"
    ) in report
    assert "[[ ANALYSIS SUMMARY ]]\nChannel,Mean Power (mW)\nDirect,1.4\n" in report
