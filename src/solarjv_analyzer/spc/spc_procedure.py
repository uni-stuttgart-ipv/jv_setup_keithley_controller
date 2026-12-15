"""SPC on the instrument: hold a current, measure the voltage.

Built on SpoProcedure's hooks, so the run itself -- reset, sense mode,
pre-conditioning, timing, retry, journal, abort, MUX -- is SPO's, already
proven on the rig. Only what is sourced, measured and recorded differs.
"""

from pymeasure.experiment.parameters import (
    BooleanParameter, FloatParameter, IntegerParameter)

from solarjv_analyzer.spc.spc_analysis import COMPLIANCE
from solarjv_analyzer.spc.spc_report import SpcReport
from solarjv_analyzer.spo.spo_procedure import SpoProcedure

# A reading within 1 % of the voltage limit is the instrument's ceiling, not
# the cell's voltage -- the same 0.99 rule the J-V sweep uses for current.
COMPLIANCE_FRACTION = 0.99

# The 2400's voltage measure ranges. `:SENS:VOLT:RANG x` selects the lowest
# one that holds x, so a typed 1 V measures on the 2 V range.
VOLTAGE_RANGES = (0.2, 2.0, 20.0)


def selected_voltage_range(requested: float) -> float:
    """The range the 2400 actually uses for a requested fixed range."""
    requested = abs(float(requested))
    for full_scale in VOLTAGE_RANGES:
        if requested <= full_scale * (1 + 1e-9):
            return full_scale
    if requested <= 21.0 * (1 + 1e-9):
        return VOLTAGE_RANGES[-1]    # the 2400 takes up to 21 V: 20 V range
    return requested                 # above 21 V: the instrument refuses it


class SpcProcedure(SpoProcedure):
    """Hold `hold_current` (signed, A) and log voltage, current and power.

    The sign is decided before this point (the setpoint card, from the
    architecture) and is sent exactly as given: never abs()-ed here.
    """

    MODE_NAME = "SPC"
    REPORT_CLASS = SpcReport
    DATA_COLUMNS = SpoProcedure.DATA_COLUMNS + ["Status"]

    hold_current = FloatParameter("Hold Current", units="A", default=0.0)
    compliance_voltage = FloatParameter("Compliance Voltage", units="V", default=21.0)
    source_range_auto = BooleanParameter("Source Range Auto", default=True)
    source_range = FloatParameter("Source Range", units="A", default=0.01)
    measure_range_auto = BooleanParameter("Measure Range Auto", default=True)
    measure_range = FloatParameter("Measure Range", units="V", default=2.0)
    averages = IntegerParameter("Averages per Sample", default=1)
    preconditioning_time = FloatParameter("Pre-conditioning Time", units="s", default=0.0)

    def _configure_source(self):
        self._write(":SOUR:FUNC CURR", "Source function")
        self._write(":SOUR:CURR:MODE FIX", "Fixed current mode")
        if self.source_range_auto:
            self._write(":SOUR:CURR:RANG:AUTO ON", "Source range auto")
        else:
            self._write(f":SOUR:CURR:RANG {float(self.source_range)}", "Source range")
        self._write(f":SOUR:CURR {float(self.hold_current)}", "Hold current")
        self._write(":SENS:FUNC 'VOLT'", "Measure voltage")

    def _configure_measurement(self):
        self._write(f":SENS:VOLT:PROT {float(self.compliance_voltage)}", "Compliance")
        self._write(f":SENS:VOLT:NPLC {float(self.nplc):.3f}", "NPLC")
        if self.measure_range_auto:
            self._write(":SENS:VOLT:RANG:AUTO ON", "Measure range auto")
        else:
            self._write(f":SENS:VOLT:RANG {float(self.measure_range)}", "Measure range")

    def _measure_point(self):
        """Mean of `averages` readings.

        Notes whether ANY reading was at the voltage limit: averaged with
        real readings, a clipped one pulls the mean below the 0.99 rule, and
        the sample would be logged "OK" at a voltage the cell never had.
        """
        count = max(1, int(self.averages))
        readings = [super(SpcProcedure, self)._measure_point() for _ in range(count)]
        self._any_reading_at_limit = any(self._at_limit(v) for v, _ in readings)
        return (sum(v for v, _ in readings) / count,
                sum(i for _, i in readings) / count)

    def _at_limit(self, voltage) -> bool:
        return abs(voltage) >= COMPLIANCE_FRACTION * self._voltage_limit()

    def _voltage_limit(self) -> float:
        """The highest voltage the instrument can report: the compliance,
        or a fixed measure range below it -- the range the 2400 selects for
        the typed value, not the typed value itself."""
        limit = abs(float(self.compliance_voltage))
        if not self.measure_range_auto:
            limit = min(limit, selected_voltage_range(self.measure_range))
        return limit

    def _log_sample(self, channel, elapsed, voltage, current, power):
        at_limit = (self._at_limit(voltage)
                    or getattr(self, "_any_reading_at_limit", False))
        status = COMPLIANCE if at_limit else "OK"
        self.emit('results', {
            "Channel": channel,
            "Time (s)": round(elapsed, 3),
            "Voltage (V)": voltage,
            "Current (A)": current,
            "Power (W)": power,
            "Status": status,
        })
        self._report.write_row(elapsed, voltage, current, power, status)

    def _describe_hold(self) -> str:
        return (f"hold={float(self.hold_current):+.6g} A ({self.architecture}), "
                f"compliance={float(self.compliance_voltage):g} V")

    def _report_parameters(self, channel: int) -> dict:
        def range_value(auto, value):
            return "Auto" if auto else float(value)
        return {
            # First: it is the marker that makes this file an SPC report.
            "Hold Current": (float(self.hold_current), "A"),
            "Architecture": (self.architecture, ""),
            "Compliance Voltage": (float(self.compliance_voltage), "V"),
            "Source Range": (range_value(self.source_range_auto, self.source_range), "A"),
            "Measure Range": (range_value(self.measure_range_auto, self.measure_range), "V"),
            "Averages per Sample": (int(self.averages), ""),
            "Hold Duration": (float(self.hold_duration), "s"),
            "Sampling Interval": (float(self.sampling_interval), "s"),
            "Pre-conditioning Time": (float(self.preconditioning_time), "s"),
            **self._channel_rows(channel),
            "Device Area": (float(self.device_area), "cm2"),
            "Sense Mode": (self.sense_mode, ""),
            "User Name": (self.username or self.user_name or "", ""),
        }
