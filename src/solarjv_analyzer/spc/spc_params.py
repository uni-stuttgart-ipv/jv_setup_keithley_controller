"""SPC's Parameters tab: run settings, instrument limits, hold current,
channel. Built from the shared pieces SPO and MPP use."""

from PyQt5 import QtCore, QtWidgets

from solarjv_analyzer.gui.widgets.single_channel_selector import SingleChannelSelector
from solarjv_analyzer.gui.widgets.notes_section import NotesSection
from solarjv_analyzer.gui.widgets.unit_field import UnitField
from solarjv_analyzer.gui.widgets.vmpp_card import VmppCard


class SpcParameterTab(QtWidgets.QWidget):
    """Lives in the sidebar's Parameters slot while SPC is the mode."""

    hold_current_ready = QtCore.pyqtSignal(bool)

    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self._build_ui()

    def _build_ui(self):
        form = QtWidgets.QFormLayout(self)
        # Same zero side inset as SPO/MPP, so the cards line up with File
        # Output below them.
        form.setContentsMargins(0, 9, 0, 9)
        form.setVerticalSpacing(8)

        self.duration_input = UnitField("time_s", 300.0, "s")
        form.addRow("Hold Duration:", self.duration_input)
        self.interval_input = UnitField("time_s", 1.0, "s")
        form.addRow("Sampling Interval:", self.interval_input)
        self.averages_input = QtWidgets.QSpinBox()
        self.averages_input.setRange(1, 100)
        self.averages_input.setValue(1)
        form.addRow("Averages per Sample:", self.averages_input)
        self.preconditioning_input = UnitField("time_s", 0.0, "s")
        self.preconditioning_input.setToolTip(
            "Time at the hold current before logging starts.")
        form.addRow("Pre-conditioning:", self.preconditioning_input)

        # The LabVIEW DC tab's three instrument settings.
        self.compliance_input = UnitField("voltage", 21.0, "V")
        self.compliance_input.setToolTip(
            "Voltage limit. If the cell cannot carry the held current the "
            "Keithley drives it up to this voltage; such samples are marked "
            "COMPLIANCE in the report.")
        form.addRow("Compliance Voltage:", self.compliance_input)
        self.source_range_input, self.source_range_auto = self._range_row(
            form, "Source Range:", UnitField("current", 0.01, "mA"))
        self.measure_range_input, self.measure_range_auto = self._range_row(
            form, "Measure Range:", UnitField("voltage", 2.0, "V"))

        # Built before it is added: Quick JV asks the selector which channel
        # to sweep. Named `vmpp_card` like SPO's and MPP's, which is what the
        # window's close and run guards look for.
        self.channel_selector = SingleChannelSelector()
        self.vmpp_card = VmppCard(
            self.main_window, title="Hold Current",
            placeholder="Enter hold current size", quantity="current",
            channel_provider=self.get_selected_channel)
        self.vmpp_card.voltage_ready.connect(self.hold_current_ready.emit)
        form.addRow(self.vmpp_card)
        form.addRow(self.channel_selector)
        # Last, as in the J-V tab: the shared Notes section.
        self.notes_section = NotesSection()
        form.addRow(self.notes_section)

    @staticmethod
    def _range_row(form, label, field):
        """A range field with an Auto box; Auto greys the field out."""
        auto = QtWidgets.QCheckBox("Auto")
        auto.setChecked(True)
        field.setEnabled(False)
        auto.toggled.connect(lambda on: field.setEnabled(not on))
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(field, stretch=1)
        row.addWidget(auto)
        form.addRow(label, row)
        return field, auto

    # -- read by the runner -----------------------------------------------
    def get_selected_channel(self) -> int:
        return self.channel_selector.selected_channel()

    def has_valid_hold_current(self) -> bool:
        return self.vmpp_card.has_valid_current()

    def device_settings(self) -> dict:
        """Area, architecture, incident power: the card decides where from."""
        return self.vmpp_card.device_settings()

    def get_parameters(self) -> dict:
        """SpcProcedure's parameters. `hold_current` is SIGNED (the card
        applies the architecture); limits and ranges are magnitudes."""
        return {
            "hold_current": self.vmpp_card.current(0.0),
            "hold_duration": self.duration_input.value(300.0),
            "sampling_interval": self.interval_input.value(1.0),
            "averages": int(self.averages_input.value()),
            "preconditioning_time": self.preconditioning_input.value(0.0),
            "compliance_voltage": abs(self.compliance_input.value(21.0)),
            "source_range_auto": self.source_range_auto.isChecked(),
            "source_range": abs(self.source_range_input.value(0.01)),
            "measure_range_auto": self.measure_range_auto.isChecked(),
            "measure_range": abs(self.measure_range_input.value(2.0)),
            "active_channel": self.get_selected_channel(),
        }

    def set_config_enabled(self, enabled: bool):
        """Lock every input while a run is in progress."""
        for widget in (self.duration_input, self.interval_input,
                       self.averages_input, self.preconditioning_input,
                       self.compliance_input, self.source_range_auto,
                       self.measure_range_auto):
            widget.setEnabled(enabled)
        self.source_range_input.setEnabled(
            enabled and not self.source_range_auto.isChecked())
        self.measure_range_input.setEnabled(
            enabled and not self.measure_range_auto.isChecked())
        self.vmpp_card.set_config_enabled(enabled)
        self.channel_selector.set_config_enabled(enabled)
        self.notes_section.setEnabled(enabled)
