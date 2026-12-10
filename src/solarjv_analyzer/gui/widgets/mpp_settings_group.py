"""The MPP tracker's settings, in one reusable group.

Both the standalone MPP tab and the combined J-V + MPP tab need exactly these
fields with exactly these defaults. Defining them in two places is how two
screens that are meant to agree quietly stop agreeing after the first time
somebody tunes one of them, so they are defined here once and embedded in
both -- the same move the Hold Voltage card made.

What is deliberately NOT here: the start voltage and the channel. The
standalone tab gets both from the operator, through the Hold Voltage card and
the channel selector. The combined tab gets both from the J-V sweep that runs
first: the winning channel and its signed Vmpp. A widget that tried to serve
both would need a mode flag, and each owner already knows its own answer.

This lives under `gui/widgets/` rather than in `mpp/` on purpose. The `mpp/`
package is optional -- `app_controller` imports it behind `MPP_AVAILABLE` --
and the combined tab is part of the main window, which must build whether or
not MPP is installed.
"""

from PyQt5 import QtWidgets

from .unit_field import UnitField

MAX_RUN_TIME_MIN = 180.0        # 3 hours, agreed with the professor


def _float_or_none(text):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


class MppSettingsGroup(QtWidgets.QWidget):
    """The nine tracker settings as a bare form, with no heading of its own.

    No QGroupBox here: the standalone tab lists these rows directly among its
    own, while the combined tab wraps this widget in a titled box. Owning the
    frame would force one of those two to look wrong.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    # -- construction -----------------------------------------------------

    def _build_ui(self):
        form = QtWidgets.QFormLayout(self)
        # Flush, so an embedding form's own margins decide the inset.
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(8)

        # Every dimensioned field carries its own unit selector, as on the
        # J-V tab. The unit is no longer baked into the label, so an operator
        # who thinks in volts or in minutes is not doing arithmetic in their
        # head before typing.
        self.run_time_input = UnitField("time_min", 5.0, "min")
        self.run_time_input.setToolTip(
            f"Maximum {MAX_RUN_TIME_MIN:.0f} minutes (3 hours).")
        form.addRow("Run Time:", self.run_time_input)

        self.probe_step_input = UnitField("voltage", 0.010, "mV")
        self.probe_step_input.setToolTip(
            "How far the tracker steps when it probes for a better voltage.")
        form.addRow("Probe Step:", self.probe_step_input)

        self.probe_interval_input = UnitField("time_s", 60.0, "s")
        self.probe_interval_input.setToolTip(
            "How long it holds still between probes. One cycle is this plus "
            "Probe Points x Data Interval, and the tracker moves one Probe "
            "Step per cycle -- so this sets how fast it can travel.")
        form.addRow("Probe Interval:", self.probe_interval_input)

        self.data_interval_input = UnitField("time_s", 10.0, "s")
        form.addRow("Data Interval:", self.data_interval_input)

        self.probe_points_input = QtWidgets.QLineEdit("3")
        form.addRow("Probe Points:", self.probe_points_input)

        self.averages_input = QtWidgets.QLineEdit("10")
        form.addRow("Averages per Point:", self.averages_input)

        self.max_excursion_input = UnitField("voltage", 0.300, "mV")
        self.max_excursion_input.setToolTip(
            "The tracked voltage may not leave this window around the start. "
            "Hitting it is counted and reported, not silently obeyed.")
        form.addRow("Max Excursion:", self.max_excursion_input)

        self._create_threshold_row(form)

        self.preconditioning_input = UnitField("time_s", 5.0, "s")
        self.preconditioning_input.setToolTip(
            "Held at the start voltage before any data is recorded.")
        form.addRow("Pre-conditioning:", self.preconditioning_input)

    def _create_threshold_row(self, form):
        """The noise gate, off by default.

        A 2% gate never opens anywhere the tracker actually operates -- a
        10 mV probe near a maximum moves the power by well under 1%, because
        P(V) is flat there -- so switching it on at that value freezes the
        tracker at its start voltage. It is here so real runs can tell us what
        scale works, not because 2% is a sensible default.
        """
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.threshold_check = QtWidgets.QCheckBox()
        self.threshold_check.setChecked(False)
        self.threshold_check.setToolTip(
            "Off by default. A probe must beat the baseline by this much to "
            "be kept; set too high, the tracker never moves.")
        layout.addWidget(self.threshold_check)

        self.threshold_input = QtWidgets.QLineEdit("2.0")
        self.threshold_input.setEnabled(False)
        layout.addWidget(self.threshold_input)
        layout.addStretch(1)

        self.threshold_check.toggled.connect(self.threshold_input.setEnabled)
        form.addRow("Noise Threshold (%):", row)

    # -- public API -------------------------------------------------------

    def get_parameters(self) -> dict:
        """The tracker settings, falling back to the documented defaults.

        Run time is capped here as well as in the procedure: the operator
        should see the value that will actually be used.

        The caller adds `start_voltage` and `active_channel`, which this
        widget does not know.
        """
        # UnitField.value() already returns the base unit (minutes, seconds,
        # volts), so the only conversions left are the two the procedure
        # declares in millivolts.
        run_time = min(abs(self.run_time_input.value(5.0)), MAX_RUN_TIME_MIN)

        def number(field, default):
            value = _float_or_none(field.text())
            return default if value is None else value

        return {
            "run_time": run_time,
            "probe_step": abs(self.probe_step_input.value(0.010)) * 1000.0,
            "probe_interval": abs(self.probe_interval_input.value(60.0)),
            "data_interval": abs(self.data_interval_input.value(10.0)),
            "probe_points": max(1, int(number(self.probe_points_input, 3))),
            "averages_per_point": max(1, int(number(self.averages_input, 10))),
            "max_excursion": abs(self.max_excursion_input.value(0.300)) * 1000.0,
            "use_noise_threshold": bool(self.threshold_check.isChecked()),
            "noise_threshold_percent": number(self.threshold_input, 2.0),
            "preconditioning_time": abs(self.preconditioning_input.value(5.0)),
        }

    def set_config_enabled(self, enabled: bool):
        """Lock every input while a run is in progress."""
        for widget in (
            self.run_time_input, self.probe_step_input,
            self.probe_interval_input, self.data_interval_input,
            self.probe_points_input, self.averages_input,
            self.max_excursion_input, self.threshold_check,
            self.preconditioning_input,
        ):
            widget.setEnabled(enabled)
        # Only meaningful when the gate is on, whatever the run state.
        self.threshold_input.setEnabled(
            enabled and self.threshold_check.isChecked())
