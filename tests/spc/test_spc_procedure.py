"""What SpcProcedure sends to the Keithley and writes to disk.

SPC sources a CURRENT and measures VOLTAGE (docs/plans/spc-mode.md, B2):
`:SOUR:FUNC CURR`, `:SENS:FUNC 'VOLT'`, the compliance is a voltage, and
source and measure ranges are Auto or fixed. Everything else -- reset,
sense mode, pre-conditioning, timing, journal, abort -- is SpoProcedure's
loop, pinned in tests/spo/test_spo_procedure_contract.py.

The instrument is a recorder and the clock is fake.
"""

import os

import pytest

from solarjv_analyzer.procedures import jv_procedure
from solarjv_analyzer.spo import spo_procedure
from solarjv_analyzer.spc.spc_procedure import SpcProcedure
from solarjv_analyzer.spc.spc_report import read_report


class FakeClock:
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
    def __init__(self, readings):
        self.log = []
        self._readings = list(readings)

    def write(self, cmd):
        self.log.append(("write", cmd))

    def ask(self, cmd):
        self.log.append(("ask", cmd))
        if cmd == ":SYST:ERR?":
            return '0,"No error"'
        return self._readings.pop(0)


class Mux:
    def select_channel(self, ch):
        pass

    def deselect_channel(self, ch):
        pass


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(spo_procedure, "time", c)
    monkeypatch.setattr(jv_procedure, "time", c)
    return c


def make(tmp_path, readings, **params):
    keithley = Keithley(readings)
    proc = SpcProcedure(instrument=keithley, mux=Mux(), username="tester",
                        csv_path=str(tmp_path / "spc_ch2_raw.csv"))
    proc.hold_current = -1.5e-3
    proc.architecture = "n-i-p"
    proc.compliance_voltage = 21.0
    proc.hold_duration = 3.0
    proc.sampling_interval = 1.0
    proc.active_channel = 2
    proc.sense_mode = "4-wire"
    proc.nplc = 1.0
    proc.device_area = 0.09
    for k, v in params.items():
        setattr(proc, k, v)
    events = []
    proc.emit = lambda topic, record: events.append((topic, record))
    proc.should_stop = lambda: False
    return proc, keithley, events


READINGS = ["1.100000E+00,-1.500000E-03",
            "1.090000E+00,-1.500000E-03",
            "2.095000E+01,-1.500000E-03"]


def test_defaults_match_the_plan():
    proc = SpcProcedure()
    assert proc.hold_current == 0.0, "0 A: open circuit"
    assert proc.compliance_voltage == 21.0, "the 2400's maximum"
    assert proc.source_range_auto is True
    assert proc.measure_range_auto is True
    assert proc.averages == 1
    assert proc.sampling_interval == 1.0
    assert proc.preconditioning_time == 0.0


def test_startup_sources_current_and_measures_voltage(tmp_path, clock):
    proc, keithley, _ = make(tmp_path, READINGS)

    proc.startup()

    assert keithley.log == [
        ("write", ":OUTP OFF"), ("write", ":ABOR"), ("write", ":TRIG:CLE"),
        ("write", "*CLS"), ("write", "*RST"), ("ask", ":SYST:ERR?"),
        ("write", ":SOUR:FUNC CURR"),
        ("write", ":SOUR:CURR:MODE FIX"),
        ("write", ":SOUR:CURR:RANG:AUTO ON"),
        ("write", ":SOUR:CURR -0.0015"),
        ("write", ":SENS:FUNC 'VOLT'"),
        ("write", ":SYST:RSEN ON"),
        ("write", ":SENS:VOLT:PROT 21.0"),
        ("write", ":SENS:VOLT:NPLC 1.000"),
        ("write", ":SENS:VOLT:RANG:AUTO ON"),
        ("write", ":FORM:ELEM VOLT,CURR"),
        ("write", ":FORM:DATA ASC"),
        ("ask", ":SYST:ERR?"),
    ]


def test_fixed_ranges_are_sent_instead_of_auto(tmp_path, clock):
    proc, keithley, _ = make(tmp_path, READINGS,
                             source_range_auto=False, source_range=0.01,
                             measure_range_auto=False, measure_range=2.0)
    proc.startup()

    sent = [cmd for _, cmd in keithley.log]
    assert ":SOUR:CURR:RANG 0.01" in sent
    assert ":SENS:VOLT:RANG 2.0" in sent
    assert not any("RANG:AUTO" in cmd for cmd in sent)
    # Range before level: the level must fit the range it is set on.
    assert sent.index(":SOUR:CURR:RANG 0.01") < sent.index(":SOUR:CURR -0.0015")


def test_p_i_n_sources_the_positive_current_it_is_given(tmp_path, clock):
    """The sign is decided upstream (the card); the procedure sends what it
    is given and never abs()es it."""
    proc, keithley, _ = make(tmp_path, READINGS, hold_current=1.5e-3,
                             architecture="p-i-n")
    proc.startup()
    assert ("write", ":SOUR:CURR 0.0015") in keithley.log


def test_a_hold_logs_voltage_with_a_status(tmp_path, clock):
    proc, keithley, events = make(tmp_path, READINGS)
    proc.startup()

    proc.execute()

    results = [r for t, r in events if t == "results"]
    assert [r["Voltage (V)"] for r in results] == [1.10, 1.09, 20.95]
    assert [r["Status"] for r in results] == ["OK", "OK", "COMPLIANCE"]
    assert results[0]["Power (W)"] == pytest.approx(1.10 * -1.5e-3)
    assert keithley.log.count(("ask", ":READ?")) == 3


def test_averages_take_that_many_readings_per_sample(tmp_path, clock):
    readings = ["1.0E+00,-1.5E-03", "1.2E+00,-1.5E-03"] * 2
    proc, keithley, events = make(tmp_path, readings, averages=2,
                                  hold_duration=2.0)
    proc.startup()
    proc.execute()

    results = [r for t, r in events if t == "results"]
    assert len(results) == 2
    assert results[0]["Voltage (V)"] == pytest.approx(1.1)
    assert keithley.log.count(("ask", ":READ?")) == 4


def test_a_clipped_reading_inside_an_average_marks_the_sample(tmp_path, clock):
    """Averages = 2: one reading at the 21 V compliance, one at 0.9 V. The
    mean, 10.95 V, is under 0.99 x 21 V, but the sample is not a voltage the
    cell had: it is marked COMPLIANCE. The next sample, both readings real,
    is OK again."""
    readings = ["-2.1E+01,-1.5E-03", "9.0E-01,-1.5E-03",
                "9.0E-01,-1.5E-03", "8.9E-01,-1.5E-03"]
    proc, _, events = make(tmp_path, readings, averages=2, hold_duration=2.0)
    proc.startup()
    proc.execute()
    assert [r["Status"] for t, r in events if t == "results"] == ["COMPLIANCE", "OK"]


def test_a_fixed_measure_range_is_the_real_ceiling(tmp_path, clock):
    """With a fixed 2 V measure range the instrument cannot report past
    2 V however high the compliance is, so 1.99 V is at the limit."""
    proc, _, events = make(tmp_path, ["1.99E+00,-1.5E-03"], hold_duration=1.0,
                           measure_range_auto=False, measure_range=2.0)
    proc.startup()
    proc.execute()
    assert [r["Status"] for t, r in events if t == "results"] == ["COMPLIANCE"]


def test_a_typed_range_is_rounded_up_to_the_instruments_range(tmp_path, clock):
    """A fixed 1 V measure range is not a 2400 range: it measures on its
    2 V range. 1.05 V is a real reading there, not the ceiling, and 1.99 V
    is at the ceiling of the range actually in use."""
    proc, _, events = make(tmp_path, ["1.05E+00,-1.5E-03", "1.99E+00,-1.5E-03"],
                           hold_duration=2.0,
                           measure_range_auto=False, measure_range=1.0)
    proc.startup()
    proc.execute()
    assert [r["Status"] for t, r in events if t == "results"] == ["OK", "COMPLIANCE"]


@pytest.mark.parametrize("typed, used", [(0.1, 0.2), (0.2, 0.2), (0.5, 2.0),
                                         (2.0, 2.0), (5.0, 20.0), (20.0, 20.0),
                                         (21.0, 20.0)])
def test_selected_voltage_range(typed, used):
    from solarjv_analyzer.spc.spc_procedure import selected_voltage_range
    assert selected_voltage_range(typed) == used


def test_the_report_marks_itself_as_spc(tmp_path, clock):
    proc, _, _ = make(tmp_path, READINGS)
    proc.startup()
    proc.execute()
    proc.shutdown()

    target = proc.report.finalize({"Mean Voltage": 1.1}, {"Mean Voltage": "V"})

    assert target == str(tmp_path / "spc_ch2_report.csv")
    with open(target, encoding="utf-8") as fh:
        text = fh.read()
    header = text.splitlines()[1].split(",")
    assert header[:2] == ["Hold Current (A)", "Architecture"]
    assert "Compliance Voltage (V)" in header
    assert text.splitlines()[2].split(",")[:2] == ["-0.0015", "n-i-p"]
    assert ("Time (s),Voltage (V),Current (A),Power (mW),Status\n"
            in text)
    assert text.rstrip().endswith(",COMPLIANCE")
    assert not os.path.exists(proc.report.raw_path)


def test_the_report_reads_back(tmp_path, clock):
    proc, _, _ = make(tmp_path, READINGS)
    proc.startup()
    proc.execute()
    target = proc.report.finalize({"Mean Voltage": 1.1}, {"Mean Voltage": "V"})

    data = read_report(target)

    assert data["times"] == [0.0, 1.0, 2.0]
    assert data["voltages"] == [1.10, 1.09, 20.95]
    assert data["currents"] == [-1.5e-3] * 3
    assert data["status"] == ["OK", "OK", "COMPLIANCE"]
    assert data["powers_mw"][0] == pytest.approx(1.10 * -1.5e-3 * 1000.0)
    assert data["metrics"] == {"Mean Voltage": 1.1}
    assert data["parameters"]["Hold Current"] == "-0.0015"


def test_an_spo_report_is_not_read_as_spc(tmp_path):
    from solarjv_analyzer.spo.spo_report import SpoReport
    spo = SpoReport(str(tmp_path / "spo_ch1_raw.csv"))
    spo.init({"Hold Voltage": (-0.85, "V"), "Channel": (1, "")})
    spo.write_row(0.0, -0.85, 0.0017, -0.0014)
    path = spo.finalize({})

    with pytest.raises(ValueError):
        read_report(path)


def test_the_spo_loader_refuses_an_spc_report(tmp_path, clock):
    """Same class of bug as the MPP loader opening SPO reports (fixed
    2026-12-08): the SPO view would have drawn an SPC file as power."""
    pytest.importorskip("PyQt5")
    from solarjv_analyzer.spo.spo_widget import SpoWidget
    proc, _, _ = make(tmp_path, READINGS)
    proc.startup()
    proc.execute()
    target = proc.report.finalize({})

    with pytest.raises(ValueError):
        SpoWidget.parse_report(target)


def test_without_a_path_it_writes_to_the_spc_folder(tmp_path, clock, monkeypatch):
    from solarjv_analyzer.utils.directory_manager import DirectoryManager
    import solarjv_analyzer.config as cfg
    monkeypatch.setattr(DirectoryManager, "_instance", None)
    monkeypatch.setattr(cfg, "RESULTS_ROOT", str(tmp_path / "results"))
    proc, _, _ = make(tmp_path, READINGS)
    proc._custom_csv_path = None

    proc.startup()
    proc.execute()

    folder, name = os.path.split(proc.csv_path)
    assert name == "spc_ch2_2026-12-14T10-00-00_raw.csv"
    assert "SPC" in folder.split(os.sep)


def test_a_second_bad_reading_turns_the_output_off(tmp_path, clock):
    proc, keithley, _ = make(tmp_path, ["1.1E+00", "1.1E+00"])
    proc.startup()
    keithley.log.clear()

    with pytest.raises(IndexError):
        proc.execute()

    assert keithley.log[-3:] == [
        ("write", ":OUTP OFF"), ("write", ":ABOR"), ("write", "*CLS")]
