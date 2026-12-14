"""
Keithley 2400 J-V Measurement Procedure

Implements hardware-controlled staircase sweep for solar cell characterization.
Supports dual-direction sweeps (Forward + Reverse) by default, with option for single sweep mode.
Uses the instrument's built-in sweep capability with automatic NPLC calculation
from user-specified sweep rate.
"""

import logging
import time
import sys
from typing import Optional
from math import isclose

import numpy as np
import pyvisa
from pymeasure.experiment import Procedure
from pymeasure.experiment.parameters import (
    FloatParameter, BooleanParameter, Parameter, IntegerParameter
)

from solarjv_analyzer.analysis.analysis import compute_jv_metrics, ANALYSIS_LABELS_UNITS
from solarjv_analyzer.utils.channel_label import (
    MUX_BYPASSED_TEXT, channel_label,
)
from solarjv_analyzer.instruments.instrument_manager import visa_session_open

# Configure module logger
logger = logging.getLogger(__name__)


class JVProcedure(Procedure):
    """
    J-V sweep procedure for Keithley 2400 SourceMeter.

    Executes a hardware-controlled staircase sweep from start_voltage to stop_voltage
    with specified step_size. By default, performs Forward + Reverse sweeps.
    Single sweep mode (Forward only) can be enabled in Analysis tab.

    Signals:
        results: Emits individual data points during sweep
        progress: Emits progress percentage (0-100)
        analysis: Emits computed J-V metrics after sweep completion
    """

    signals = ['results', 'progress', 'log', 'status', 'analysis']

    DATA_COLUMNS = ["Channel", "Voltage (V)", "Current (A)", "Time (s)", "Status"]
    ANALYSIS_LABELS_UNITS = ANALYSIS_LABELS_UNITS

    # =========================================================================
    # Experiment Parameters
    # =========================================================================

    # Hardware
    mux = Parameter("MUX Object", default=None)
    gpib_address = Parameter("GPIB Address", default="GPIB::1")

    # Sweep Configuration
    start_voltage = FloatParameter("Start Voltage", units="V", default=1.2)
    stop_voltage = FloatParameter("Stop Voltage", units="V", default=-0.2)
    step_size = FloatParameter("Step Size", units="V", default=-0.01)
    sweep_rate = FloatParameter("Sweep Rate", units="V/s", default=0.1)
    compliance_current = FloatParameter("Compliance Current", units="A", default=0.18)

    # Channel Selection
    channel1 = BooleanParameter("Channel 1", default=True)
    channel2 = BooleanParameter("Channel 2", default=True)
    channel3 = BooleanParameter("Channel 3", default=True)
    channel4 = BooleanParameter("Channel 4", default=True)
    channel5 = BooleanParameter("Channel 5", default=True)
    channel6 = BooleanParameter("Channel 6", default=True)
    active_channel = Parameter("Active Channel", default="1")

    # Measurement Settings
    nplc = FloatParameter("NPLC", default=0.1)
    delay_between_points = FloatParameter("Dwell Time", units="s", default=0.0)
    pre_sweep_delay = FloatParameter("Pre-Sweep Delay", units="s", default=0.0)
    measurement_range = Parameter("Measurement Range", default="Auto")
    sense_mode = Parameter("Sense Mode", default="2-wire")

    # Sample Information
    device_area = FloatParameter("Device Area", units="cm2", default=0.089)
    incident_power = FloatParameter("Incident Power", units="mW/cm2", default=100)
    user_name = Parameter("User Name", default="")
    architecture = Parameter("Device Architecture", default="n-i-p")

    # Advanced Timing
    auto_zero = BooleanParameter("Auto Zero", default=False)
    # 50 Hz — European mains, which is where this rig runs. This is the SINGLE
    # source of truth for the NPLC timing model on every path. A `:SYST:LFR?`
    # query used to sit in startup()'s fallback-connect branch, which only runs
    # when no instrument was handed in; in normal operation it never fired, so
    # the value was 50 anyway — but on the rare fallback path the sweep silently
    # used different timing. Deterministic beats occasionally-cleverer.
    #
    # On 60 Hz mains this must be changed: NPLC is computed as
    # `time_per_point * line_frequency`, so a wrong value makes the sweep run
    # at a different rate than the one recorded in the report.
    line_frequency = FloatParameter("Line Frequency", units="Hz", default=50.0)

    # Analysis (4-Probe)
    # 100 nA: between an empty holder (134 pA, measured) and the weakest real
    # cell seen (3 eV absorber, 1.6 uA). The old 1 mA gated every
    # wide-bandgap cell. The Analysis tab's default must match this.
    contact_threshold = FloatParameter("Contact Threshold", units="A", default=1e-7)
    lateral_factor = FloatParameter("4-Probe Lateral Factor", default=1.0)
    probe_spacing = FloatParameter("4-Probe Spacing", units="um", default=2290)
    sample_thickness = FloatParameter("Sample Thickness", units="um", default=500)

    # Sweep Mode
    single_sweep_mode = BooleanParameter("Single Sweep Mode", default=False)
    sweep_direction = Parameter("Sweep Direction", default="Forward")

    # Debug & Validation
    simulation = BooleanParameter("Simulation Mode", default=False)
    check_errors_between_points = BooleanParameter("Check Errors Between Points", default=False)
    enable_validation = BooleanParameter("Enable Validation", default=False)
    voltage_retry_attempts = IntegerParameter("Voltage Retry Attempts", default=3)

    # Current range mapping from GUI selection to Amperes
    RANGE_MAP = {
        "1A": 1.0,
        "100 mA": 0.1,
        "10 mA": 0.01,
        "1 mA": 0.001,
        "100 uA": 0.0001,
    }

    def __init__(self, *args, manager=None, mux=None, instrument=None, **kwargs):
        """Initialize the procedure with instrument references."""
        super().__init__(*args, **kwargs)
        self.manager = manager
        self.mux = mux
        self.instrument = instrument
        self._sim = bool(self.simulation)
        # The MUX bypass (cell wired straight to the Keithley), as it stood
        # when the run was built; it cannot change during a run. `is True`,
        # not bool(): a mock manager's attribute is truthy.
        self.mux_bypassed = getattr(manager, "mux_bypassed", False) is True

        # Data storage
        self._voltages = []
        self._currents = []
        self._expected_voltages = []
        self.analysis_results = {}
        self._last_metrics = None
        # True once every expected point came back from the instrument. Read
        # by the controller when a sweep ends ABORTED: the sweep is one
        # blocking :READ? (audit C3), so an abort usually lands after the
        # data is complete, and "aborted" must not be taken to mean "partial".
        self.sweep_complete = False

        # Internal state
        self._total_points = 0
        self._configured = False
        self._visa_resource = None
        self._line_freq = float(self.line_frequency)

        logger.info(f"JVProcedure initialized (Channel {self.active_channel}, "
                    f"Rate={self.sweep_rate} V/s, AutoZero={'ON' if self.auto_zero else 'OFF'}, "
                    f"SingleSweep={'ON' if self.single_sweep_mode else 'OFF'}")

    # -------------------------------------------------------------------------
    # Hardware Communication
    # -------------------------------------------------------------------------

    def _write(self, cmd: str, description: str = ""):
        """Send a command to the instrument with optional logging."""
        if self._sim:
            return
        try:
            logger.debug(f"Sending: {description or cmd}")
            self.instrument.write(cmd)
            time.sleep(0.02)
        except Exception as e:
            logger.error(f"Failed to send {description}: {e}")
            raise

    def _query(self, cmd: str, description: str = "") -> str:
        """Send a query and return the response."""
        if self._sim:
            return "0,No error"
        try:
            logger.debug(f"Query: {description or cmd}")
            response = self.instrument.ask(cmd)
            logger.debug(f"Response: {response[:200]}")
            return response
        except Exception as e:
            logger.error(f"Failed to query {description}: {e}")
            raise

    def _check_errors(self, context: str):
        """Check the instrument's error queue and log any errors."""
        if self._sim:
            return
        try:
            response = self._query(":SYST:ERR?", "Error check")
            if not response.startswith("0,"):
                logger.warning(f"Error at {context}: {response}")
        except Exception as e:
            logger.error(f"Error check failed: {e}")

    def _set_timeout(self, seconds: float):
        """Configure VISA timeout for the instrument."""
        if self._sim or not self.instrument:
            return
        try:
            if hasattr(self.instrument, 'adapter') and hasattr(self.instrument.adapter, 'connection'):
                self._visa_resource = self.instrument.adapter.connection
                self._visa_resource.timeout = int(seconds * 1000)
                logger.debug(f"VISA timeout: {seconds:.1f}s")
        except Exception as e:
            logger.warning(f"Could not set VISA timeout: {e}")

    def _safety_abort(self):
        """Emergency abort: turn off output and return instrument to idle."""
        if self._sim or not self.instrument:
            return
        if not visa_session_open(self.instrument):
            # Nothing can be sent down a closed session. Say so once instead
            # of raising "Invalid session handle" three more times, which
            # buried the real first error in the log.
            logger.warning(
                "Safety abort skipped: the VISA session is closed "
                "(the output could not be commanded off from here)."
            )
            return
        try:
            logger.warning("Safety abort initiated")
            self.instrument.write(":OUTP OFF")
            time.sleep(0.05)
            self.instrument.write(":ABOR")
            time.sleep(0.05)
            self.instrument.write("*CLS")
            logger.info("Safety abort complete")
        except Exception as e:
            logger.error(f"Safety abort failed: {e}")

    def _ensure_idle(self):
        """Bring instrument to IDLE state before configuration."""
        if self._sim or not self.instrument:
            return
        logger.debug("Ensuring idle state")
        self._write(":OUTP OFF", "Output off")
        self._write(":ABOR", "Abort")
        time.sleep(0.1)
        self._write(":TRIG:CLE", "Clear triggers")
        self._write("*CLS", "Clear status")
        time.sleep(0.05)

    # -------------------------------------------------------------------------
    # Sweep Parameter Calculation
    # -------------------------------------------------------------------------

    def _generate_voltage_sequence(self):
        """Generate voltage sequence based on sweep direction."""
        start = float(self.start_voltage)
        stop = float(self.stop_voltage)
        step = abs(float(self.step_size))

        if step <= 0:
            raise ValueError(
                f"Step size must be greater than zero (received {step})."
            )

        # Generate sequence
        voltages = []
        current = start
        
        if self.sweep_direction == "Reverse":
            # Reverse: start at stop, go to start
            current = start
            if start > stop:
                while current >= stop - (0.5 * step):
                    voltages.append(round(current, 6))
                    current -= step
            else:
                while current <= stop + (0.5 * step):
                    voltages.append(round(current, 6))
                    current += step
        else:
            # Forward: start to stop
            if start > stop:
                while current >= stop - (0.5 * step):
                    voltages.append(round(current, 6))
                    current -= step
            else:
                while current <= stop + (0.5 * step):
                    voltages.append(round(current, 6))
                    current += step
        
        # Ensure stop voltage is included
        if voltages and abs(voltages[-1] - stop) > step * 0.1:
            voltages.append(stop)

        if len(voltages) < 2:
            raise ValueError(
                f"Sweep range produces only {len(voltages)} point(s). "
                f"Check start voltage ({start}), stop voltage ({stop}), "
                f"and step size ({step}). At least 2 points are required "
                f"for a valid sweep."
            )

        return voltages

    def _calculate_nplc(self) -> tuple:
        """
        Calculate NPLC and source delay from the requested sweep rate.

        Uses professor's method: total_time = voltage_range / sweep_rate
        time_per_point = total_time / single_points
        NPLC = time_per_point * line_frequency

        Returns:
            tuple: (nplc_value, source_delay_seconds)
        """
        start = float(self.start_voltage)
        stop = float(self.stop_voltage)
        step = abs(float(self.step_size))

        single_points = int(abs(stop - start) / step) + 1

        if self.single_sweep_mode:
            total_points = single_points
        else:
            total_points = (single_points * 2) - 1

        # If sweep_rate is not specified, use user-provided NPLC
        if self.sweep_rate <= 0:
            return float(self.nplc), float(self.delay_between_points)

        voltage_range = abs(stop - start)
        total_time = voltage_range / self.sweep_rate
        time_per_point = total_time / single_points

        nplc = time_per_point * self._line_freq
        nplc = max(0.01, min(10.0, nplc))

        # Account for auto-zero measurement cycles
        measurement_time = (nplc / self._line_freq) * (3 if self.auto_zero else 1)
        source_delay = max(0, time_per_point - measurement_time)

        logger.info(f"Sweep timing: {total_time:.2f}s total, {time_per_point*1000:.1f}ms/point, "
                    f"NPLC={nplc:.3f}, delay={source_delay*1000:.1f}ms")
        logger.info(f"Points: single direction={single_points}, total={total_points}")

        return nplc, source_delay

    # -------------------------------------------------------------------------
    # Instrument Configuration
    # -------------------------------------------------------------------------

    def _configure_instrument(self) -> int:
        """
        Configure Keithley 2400 for hardware-controlled staircase sweep.

        Sets up source mode, measurement parameters, buffer, and trigger model.
        The sweep automatically stores readings in the buffer.

        Returns:
            int: Number of points in the sweep
        """
        if self._configured:
            return self._total_points

        if not self._sim and self.instrument is not None \
                and not visa_session_open(self.instrument):
            # Fail with something the operator can act on. Previously the
            # first :OUTP OFF raised a raw pyvisa InvalidSession from four
            # frames down, with no hint that the instrument simply needed
            # reconnecting.
            raise RuntimeError(
                "The Keithley's VISA session is closed — the instrument must "
                "be reconnected before a sweep can run."
            )

        self._ensure_idle()

        # Generate voltage sequence and calculate timing
        self._expected_voltages = self._generate_voltage_sequence()
        total_points = len(self._expected_voltages)

        if total_points > 2500:
            raise ValueError(f"Sweep requires {total_points} points > 2500 buffer limit")

        self._total_points = total_points
        nplc_val, source_delay = self._calculate_nplc()

        # Calculate timeout with safety margin
        measurement_time = (nplc_val / self._line_freq) * (3 if self.auto_zero else 1)
        time_per_point = measurement_time + source_delay
        total_time = total_points * time_per_point
        self._set_timeout(max(30, total_time * 3))

        # Reset instrument
        self._write("*RST", "Reset")
        time.sleep(0.2)
        self._check_errors("After reset")

        # Configure source for staircase sweep
        start_v = self._expected_voltages[0]
        stop_v = self._expected_voltages[-1]
        step_v = self._expected_voltages[1] - self._expected_voltages[0]

        self._write(":SOUR:FUNC VOLT", "Source function")
        # Manual Table 10-4, footnote 1: the sweep MODE command "should
        # normally be sent after START, STOP, and STEP to avoid delays caused
        # by rebuilding sweep when each command is sent."
        self._write(f":SOUR:VOLT:STAR {start_v}", "Start voltage")
        self._write(f":SOUR:VOLT:STOP {stop_v}", "Stop voltage")
        self._write(f":SOUR:VOLT:STEP {step_v}", "Step size")
        self._write(":SOUR:VOLT:MODE SWE", "Sweep mode")
        self._check_errors("After source config")

        # Configure measurement
        self._write(":SENS:FUNC 'CURR'", "Measure current")

        sense_cmd = ":SYST:RSEN ON" if self.sense_mode == "4-wire" else ":SYST:RSEN OFF"
        self._write(sense_cmd, f"Sense mode: {self.sense_mode}")

        self._write(f":SENS:CURR:NPLC {nplc_val:.3f}", "NPLC")

        # Measurement range
        if self.measurement_range == "Auto":
            self._write(":SENS:CURR:RANG:AUTO ON", "Auto range")
        else:
            self._write(":SENS:CURR:RANG:AUTO OFF", "Auto range off")
            range_val = self.RANGE_MAP.get(self.measurement_range)
            if range_val:
                self._write(f":SENS:CURR:RANG {range_val}", f"Fixed range: {self.measurement_range}")

        self._write(f":SENS:CURR:PROT {self.compliance_current}", "Compliance")
        self._check_errors("After measurement config")

        # Source delay
        self._write(f":SOUR:DEL {source_delay:.6f}", "Source delay")
        self._write(":SOUR:DEL:AUTO OFF", "Auto delay off")

        # Auto-zero
        if self.auto_zero:
            self._write(":SYST:AZER ON", "Auto-zero on")
        else:
            self._write(":SYST:AZER OFF", "Auto-zero off")

        # Buffer configuration (sweep automatically stores readings)
        self._write(":TRAC:CLE", "Clear buffer")
        self._write(f":TRAC:POIN {total_points}", "Buffer size")
        self._write(":TRAC:FEED SENS", "Buffer feed")
        self._write(":TRAC:FEED:CONT NEXT", "Buffer control")

        # Data format
        self._write(":FORM:ELEM VOLT,CURR", "Format: Voltage,Current")
        self._write(":FORM:DATA ASC", "Format: ASCII")

        # Trigger model
        self._write(":TRIG:SOUR IMM", "Trigger source")
        self._write(f":TRIG:COUN {total_points}", "Trigger count")
        self._write(":TRIG:DEL 0", "Trigger delay")
        self._write(":TRIG:OUTP NONE", "No output triggers")
        self._write(":ARM:OUTP NONE", "No arm triggers")

        time.sleep(0.1)
        self._check_errors("End of configuration")

        self._configured = True
        logger.info(f"Instrument configured: {total_points} points")
        return total_points

    # -------------------------------------------------------------------------
    # Sweep Execution
    # -------------------------------------------------------------------------

    def _execute_sweep(self, total_points: int, channel: int) -> bool:
        """
        Execute the sweep and collect measurement data.

        Uses :READ? which triggers the sweep, waits for completion, and returns
        all data. Results are parsed and emitted for real-time display.

        Args:
            total_points: Number of points expected in the sweep
            channel: Active channel number

        Returns:
            bool: True if all points were collected successfully
        """
        measured_voltages = []
        measured_currents = []

        # Enable output
        self._write(":OUTP ON", "Output on")
        if self.pre_sweep_delay > 0:
            time.sleep(self.pre_sweep_delay)
        self._check_errors("After output on")

        logger.info(f"Starting sweep on Channel {channel}")
        sweep_start = time.time()

        try:
            response = self._query(":READ?", "Sweep data")
        except pyvisa.errors.VisaIOError as e:
            logger.error(f"Sweep timeout: {e}")
            self._safety_abort()
            raise
        except Exception as e:
            logger.error(f"Sweep failed: {e}")
            self._safety_abort()
            raise

        duration = time.time() - sweep_start
        logger.info(f"Sweep completed in {duration:.2f}s")

        # Turn output off for safety
        self._write(":OUTP OFF", "Output off")

        # Parse results (format: VOLT,CURR,VOLT,CURR,...)
        values = [v.strip() for v in response.split(',') if v.strip()]
        logger.debug(f"Received {len(values)} values")

        points_parsed = 0
        compliance_a = abs(float(self.compliance_current))
        n_clipped = 0
        for i in range(0, len(values) - 1, 2):
            try:
                voltage = float(values[i])
                current = float(values[i+1])

                measured_voltages.append(voltage)
                measured_currents.append(current)
                points_parsed += 1

                # A reading at (>=99% of) the compliance limit is the
                # instrument's clamp, not the device's J-V curve. Such
                # points are NOT emitted at all — they never appear on the
                # plot or in the data file; only real measurements do. They
                # are still appended to the internal arrays above so the
                # sweep-completeness validation and the forward/reverse
                # index split operate on the raw point count.
                at_compliance = abs(current) >= 0.99 * compliance_a
                if at_compliance:
                    n_clipped += 1
                else:
                    self.emit('results', {
                        "Channel": channel,
                        "Voltage (V)": voltage,
                        "Current (A)": current,
                        "Time (s)": duration,
                        "Status": "OK",
                    })

            except (ValueError, IndexError) as e:
                logger.warning(f"Failed to parse point {i//2}: {e}")

        if n_clipped:
            # Record immediately so the count is available even if the
            # analysis stage never runs (e.g. an all-clamped sweep).
            self.compliance_clipped_points = n_clipped
            logger.warning(
                f"{n_clipped} point(s) at the compliance limit "
                f"({compliance_a} A) suppressed - clamped by the instrument, "
                "not measurements of the cell. Reduce the start voltage or "
                "raise compliance."
            )

        self.emit("progress", 100)
        logger.info(f"Parsed {points_parsed}/{total_points} points")

        self._voltages = measured_voltages
        self._currents = measured_currents
        self._check_errors("After sweep")

        if points_parsed < total_points:
            logger.warning(f"Only {points_parsed}/{total_points} points received")
            return False
        return True

    # -------------------------------------------------------------------------
    # Analysis and File Writing
    # -------------------------------------------------------------------------

    def _write_analysis_to_file(self, channel: int, metrics: dict, direction: str = "Forward"):
        """Write analysis block to the temp file with direction."""
        try:
            results_obj = getattr(self, "results", None)
            data_path = None

            # Locate the data file
            for name in ("data_filename", "data_path", "filename", "datafile", "data_file"):
                p = getattr(results_obj, name, None)
                if isinstance(p, str) and p:
                    data_path = p
                    break

            if data_path is None and hasattr(results_obj, "_data_file"):
                try:
                    data_path = results_obj._data_file.name
                except:
                    pass

            if not data_path or not metrics:
                return

            # Avoid duplicate analysis blocks
            try:
                with open(data_path, 'r', encoding='utf-8') as f:
                    if f"Channel\t{channel}_{direction}" in f.read():
                        logger.debug(f"Analysis for Channel {channel} ({direction}) already exists")
                        return
            except FileNotFoundError:
                pass

            # Write analysis block
            with open(data_path, "a", encoding="utf-8") as f:
                f.write("\n[[ANALYSIS]]\n")
                f.write(f"Channel\t{channel}_{direction}\n")
                for label, unit in self.ANALYSIS_LABELS_UNITS:
                    val = metrics.get(label, 0.0)
                    if isinstance(val, float):
                        formatted = f"{val:.6e}" if abs(val) >= 1000 or (abs(val) < 0.01 and val != 0) else f"{val:.6f}"
                    else:
                        formatted = str(val)
                    f.write(f"{label}\t{formatted}\t{unit}\n")
                f.write("[[/ANALYSIS]]\n")

            logger.debug(f"Analysis written for Channel {channel} ({direction})")

        except Exception as e:
            logger.warning(f"Failed to write analysis: {e}")

    def _validate_measurement(self):
        """Compare measured voltages against expected sequence (debug only)."""
        if not self._voltages or not self._expected_voltages:
            return

        measured = np.array(self._voltages)
        expected = np.array(self._expected_voltages[:len(measured)])

        diff = measured - expected
        logger.debug(f"Voltage validation: mean error={np.mean(np.abs(diff)):.6f}V, "
                    f"max error={np.max(np.abs(diff)):.6f}V")

    # -------------------------------------------------------------------------
    # Lifecycle Methods
    # -------------------------------------------------------------------------

    def check_parameters(self):
        """pymeasure's check, except that no MUX is allowed while bypassed.

        pymeasure's Worker calls this before a run and refuses any parameter
        that is None. With the MUX bypassed there is deliberately no MUX, so
        that one parameter is skipped - only then. A run without a MUX that
        is NOT bypassed is still refused, as before.
        """
        if not (self.mux_bypassed and self.mux is None):
            return super().check_parameters()
        for name, parameter in self._parameters.items():
            if name != "mux" and getattr(self, name) is None:
                raise NameError("Missing {} '{}' in {}".format(
                    parameter.__class__, name, self.__class__))

    def _channel_rows(self, channel) -> dict:
        """The Channel line of `[[ EXPERIMENTAL PARAMETERS ]]`, plus a MUX
        line when bypassed, so the data is never taken for pixel 1."""
        rows = {"Channel": (channel_label(channel, self.mux_bypassed), "")}
        if self.mux_bypassed:
            rows["MUX"] = (MUX_BYPASSED_TEXT, "")
        return rows

    def startup(self):
        """Initialize instrument connections."""
        logger.info("Initializing instrument")

        try:
            # Get references from manager if not provided
            if self.instrument is None and self.manager:
                self.instrument = getattr(self.manager, "keithley", None)
            if self.mux is None and self.manager:
                self.mux = getattr(self.manager, "mux", None)

            # Connect if needed
            if self.instrument is None and not self._sim:
                from solarjv_analyzer.instruments.instrument_manager import get_keithley
                self.instrument = get_keithley(address=self.gpib_address)
                logger.info(f"Connected to Keithley at {self.gpib_address}")

            self._configured = False
            self._last_metrics = None
            logger.info("Startup complete")

        except Exception as e:
            logger.error(f"Startup failed: {e}")
            raise

    def execute(self):
        """Run the complete J-V sweep procedure."""
        logger.info("=" * 50)
        logger.info("Starting J-V sweep")

        try:
            channel = int(self.active_channel)
            mode = "Single (Forward only)" if self.single_sweep_mode else "Dual (Forward + Reverse)"
            logger.info(f"Channel {channel}: {self.start_voltage}V -> {self.stop_voltage}V, "
                       f"step={self.step_size}V, rate={self.sweep_rate}V/s, mode={mode}")

            # Select MUX channel
            if self.mux is not None:
                self.mux.select_channel(channel)
                time.sleep(self.pre_sweep_delay)

            # Configure and execute
            total_points = self._configure_instrument()
            self._voltages = []
            self._currents = []

            success = self._execute_sweep(total_points, channel)
            self.sweep_complete = bool(success)

            if not success and not self.should_stop():
                raise RuntimeError(f"Sweep incomplete: {len(self._voltages)}/{total_points}")

            if self.enable_validation:
                self._validate_measurement()

            self._finalize_analysis(channel)

        except pyvisa.errors.VisaIOError as e:
            logger.error(f"VISA timeout: {e}")
            self._safety_abort()
            raise
        except Exception as e:
            logger.error(f"Execution failed: {e}")
            self._safety_abort()
            raise
        finally:
            if self.mux is not None:
                try:
                    self.mux.deselect_channel(channel)
                except:
                    pass
            self._configured = False
            logger.info("Sweep execution finished")
            logger.info("=" * 50)

    @staticmethod
    def filter_compliance_points(voltages, currents, compliance_a, threshold=0.99):
        """Split off points clamped at the compliance limit.

        A reading with |I| >= threshold x |compliance| is the SourceMeter's
        programmed ceiling, not the device's J-V characteristic (verified:
        a real clamped sweep read 0.09999789 A at a 0.1 A limit). Returns
        (clean_v, clean_i, n_flagged).
        """
        v = np.asarray(voltages, dtype=float)
        i = np.asarray(currents, dtype=float)
        keep = np.abs(i) < threshold * abs(float(compliance_a))
        return v[keep], i[keep], int(i.size - np.count_nonzero(keep))

    def _analysis_kwargs(self) -> dict:
        """Extra analysis parameters forwarded to compute_jv_metrics.

        Wires the Analysis-Settings fields (architecture, contact threshold,
        4-probe geometry) into the metric computation so they have a real
        effect rather than remaining front-end decoration.
        """
        return {
            "architecture": self.architecture,
            "contact_threshold_a": float(self.contact_threshold),
            "sample_thickness_um": float(self.sample_thickness),
            "lateral_factor": float(self.lateral_factor),
        }

    def _finalize_analysis(self, channel: int):
        """
        Compute J-V metrics, store results, and write to file.

        For dual sweep mode, computes separate metrics for Forward and Reverse directions.
        For single sweep mode, computes metrics for the current sweep direction only.
        """
        try:
            if not self._voltages or not self._currents:
                return

            min_len = min(len(self._voltages), len(self._currents))
            voltages = self._voltages[:min_len]
            currents = self._currents[:min_len]

            # Compliance-clamped points are the instrument's current ceiling,
            # not measurements of the device (a 0.7 V start at 0.1 A
            # compliance produces a flat J = 0.0999... plateau). They are
            # excluded from METRIC computation per branch below — AFTER the
            # forward/reverse index split, which must operate on the raw
            # point count. The raw data file keeps every point, tagged in
            # its Status column.
            compliance_a = float(self.compliance_current)
            self.compliance_clipped_points = 0

            total_points = len(voltages)

            # Calculate points per direction
            start = float(self.start_voltage)
            stop = float(self.stop_voltage)
            step = abs(float(self.step_size))
            points_per_direction = int(abs(stop - start) / step) + 1

            if self.single_sweep_mode or total_points == points_per_direction:
                # Single sweep mode — use the actual sweep direction
                direction = self.sweep_direction  # "Forward" or "Reverse"

                v_clean, i_clean, n_clip = self.filter_compliance_points(
                    voltages, currents, compliance_a
                )
                self.compliance_clipped_points = n_clip
                if n_clip:
                    logger.warning(
                        f"Excluding {n_clip} compliance-clamped point(s) from analysis."
                    )
                if v_clean.size == 0:
                    logger.error("All points at compliance - no valid data to analyse.")
                    return

                metrics = compute_jv_metrics(
                    v_raw=v_clean,
                    i_raw=i_clean,
                    area_cm2=float(self.device_area),
                    incident_power_mw_per_cm2=float(self.incident_power),
                    **self._analysis_kwargs(),
                )

                self.analysis_results[channel] = {direction: metrics}
                self._last_metrics = {"Channel": channel, "Direction": direction, **metrics}
                
                self.emit('analysis', {"Channel": channel, "Direction": direction, **metrics})
                self._write_analysis_to_file(channel, metrics, direction)

                logger.info(f"Channel {channel} ({direction}): "
                        f"EFF={metrics.get('EFF', 0):.2f}%, "
                        f"FF={metrics.get('FF', 0):.2f}%, "
                        f"Voc={metrics.get('Voc', 0):.2f}mV, "
                        f"Jsc={metrics.get('Jsc', 0):.3f}mA/cm2")

            else:
                # Dual sweep mode — split into Forward and Reverse FIRST
                # (index-based split needs the raw point count), THEN drop
                # compliance-clamped points per branch.
                forward_v = voltages[:points_per_direction]
                forward_i = currents[:points_per_direction]

                reverse_v = list(reversed(voltages[points_per_direction - 1:]))
                reverse_i = list(reversed(currents[points_per_direction - 1:]))

                fwd_v, fwd_i, n_clip_f = self.filter_compliance_points(
                    forward_v, forward_i, compliance_a
                )
                rev_v, rev_i, n_clip_r = self.filter_compliance_points(
                    reverse_v, reverse_i, compliance_a
                )
                self.compliance_clipped_points = n_clip_f + n_clip_r
                if self.compliance_clipped_points:
                    logger.warning(
                        f"Excluding {n_clip_f} forward / {n_clip_r} reverse "
                        "compliance-clamped point(s) from analysis."
                    )
                if fwd_v.size == 0 or rev_v.size == 0:
                    logger.error("A full branch was at compliance - no valid data.")
                    return

                forward_metrics = compute_jv_metrics(
                    v_raw=fwd_v,
                    i_raw=fwd_i,
                    area_cm2=float(self.device_area),
                    incident_power_mw_per_cm2=float(self.incident_power),
                    **self._analysis_kwargs(),
                )

                reverse_metrics = compute_jv_metrics(
                    v_raw=rev_v,
                    i_raw=rev_i,
                    area_cm2=float(self.device_area),
                    incident_power_mw_per_cm2=float(self.incident_power),
                    **self._analysis_kwargs(),
                )

                self.analysis_results[channel] = {
                    "Forward": forward_metrics,
                    "Reverse": reverse_metrics
                }

                self.emit('analysis', {"Channel": channel, "Direction": "Forward", **forward_metrics})
                self.emit('analysis', {"Channel": channel, "Direction": "Reverse", **reverse_metrics})

                self._write_analysis_to_file(channel, forward_metrics, "Forward")
                self._write_analysis_to_file(channel, reverse_metrics, "Reverse")

                logger.info(f"Channel {channel} - Forward: "
                        f"EFF={forward_metrics.get('EFF', 0):.2f}%, "
                        f"FF={forward_metrics.get('FF', 0):.2f}%, "
                        f"Voc={forward_metrics.get('Voc', 0):.2f}mV, "
                        f"Jsc={forward_metrics.get('Jsc', 0):.3f}mA/cm2")
                logger.info(f"Channel {channel} - Reverse: "
                        f"EFF={reverse_metrics.get('EFF', 0):.2f}%, "
                        f"FF={reverse_metrics.get('FF', 0):.2f}%, "
                        f"Voc={reverse_metrics.get('Voc', 0):.2f}mV, "
                        f"Jsc={reverse_metrics.get('Jsc', 0):.3f}mA/cm2")

        except Exception as e:
            logger.warning(f"Analysis failed: {e}")

    def shutdown(self):
        """Clean shutdown - return instrument to safe state."""
        logger.info("Shutting down")
        self._safety_abort()
        logger.info("Shutdown complete")