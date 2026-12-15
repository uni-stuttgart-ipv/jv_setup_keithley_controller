"""The MPP sidebar fields and the live tracking display.

Two pieces, matching the SPO split: `MppParameterTab` goes into the sidebar's
"Parameters" slot, `MppWidget` replaces the J-V plot area.

The display differs from SPO's on purpose. SPO holds one voltage, so power
against time says everything. MPP moves the voltage, and watching it hunt is
how an operator tells a working tracker from a stuck one — so the tracked
voltage is drawn on a second axis beside the power.
"""

import logging
import os

import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from solarjv_analyzer.gui.theme import (
    MPP_POWER_COLOR as POWER_COLOR,
    MPP_VOLTAGE_COLOR as VOLTAGE_COLOR,
    SecondYAxis,
)
from solarjv_analyzer.gui.widgets.mpp_settings_group import (  # noqa: F401
    MAX_RUN_TIME_MIN,
    MppSettingsGroup,
)
from solarjv_analyzer.gui.widgets.single_channel_selector import SingleChannelSelector
from solarjv_analyzer.utils.channel_label import DIRECT_LABEL
from solarjv_analyzer.gui.widgets.notes_section import NotesSection
from solarjv_analyzer.gui.widgets.vmpp_card import VmppCard

logger = logging.getLogger(__name__)



class MppParameterTab(QtWidgets.QWidget):
    """MPP configuration, in the sidebar's Parameters tab."""

    # Mirrors SpoParameterTab.vmpp_ready: the window uses it to enable Start.
    start_voltage_ready = QtCore.pyqtSignal(bool)

    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self._build_ui()

    def _build_ui(self):
        form = QtWidgets.QFormLayout(self)
        # Cards added to this form (Hold Voltage, Channel Selection) must line
        # up with File Output, which is not nested in here. Qt's default 9px
        # form inset is what pushed them in and made them narrower.
        form.setContentsMargins(0, 9, 0, 9)
        form.setVerticalSpacing(8)

        # The tracker settings themselves, shared verbatim with the J-V + MPP
        # tab. The group carries no heading of its own, so its rows read as
        # rows of this form -- which is what they used to be.
        self.settings = MppSettingsGroup()
        form.addRow(self.settings)

        # Built first because the Quick JV sweep needs to know which channel
        # to measure and asks the selector -- but added to the form LAST, so
        # that Hold Voltage sits above Channel Selection. Order is Parameters,
        # Hold Voltage, Channel Selection, matching SPO.
        self.channel_selector = SingleChannelSelector()

        # Typing the start voltage by hand is not good enough here. One probe
        # step is 10 mV and a cycle takes about 90 s, so a 5-minute run
        # travels roughly 30 mV in total — a start voltage 100 mV out is a run
        # that never reaches the maximum and a report that still looks
        # plausible.
        self.vmpp_card = VmppCard(
            self.main_window,
            title="Start Voltage",
            placeholder="Enter start voltage (V)",
            channel_provider=self.get_selected_channel,
        )
        self.vmpp_card.voltage_ready.connect(self.start_voltage_ready.emit)
        form.addRow(self.vmpp_card)
        form.addRow(self.channel_selector)
        # Last, as in the J-V tab: the shared Notes section.
        self.notes_section = NotesSection()
        form.addRow(self.notes_section)

    # -- the shared settings, reachable as if they were still ours ---------
    # Callers and tests have always said `tab.run_time_input`. That the field
    # now lives one widget down is an implementation detail, not a change to
    # this tab's surface.
    @property
    def run_time_input(self):
        return self.settings.run_time_input

    @property
    def probe_step_input(self):
        return self.settings.probe_step_input

    @property
    def probe_interval_input(self):
        return self.settings.probe_interval_input

    @property
    def data_interval_input(self):
        return self.settings.data_interval_input

    @property
    def probe_points_input(self):
        return self.settings.probe_points_input

    @property
    def averages_input(self):
        return self.settings.averages_input

    @property
    def max_excursion_input(self):
        return self.settings.max_excursion_input

    @property
    def threshold_check(self):
        return self.settings.threshold_check

    @property
    def threshold_input(self):
        return self.settings.threshold_input

    @property
    def preconditioning_input(self):
        return self.settings.preconditioning_input

    # -- validation -------------------------------------------------------
    def has_valid_start_voltage(self) -> bool:
        """True when the card holds a finite start voltage."""
        return self.vmpp_card.has_valid_voltage()

    def set_start_voltage(self, voltage: float, source: str = "manual"):
        """Seed the card — from a J-V run's signed Vmpp, or by hand."""
        self.vmpp_card.set_voltage(voltage, source)

    # -- public API -------------------------------------------------------
    def get_selected_channel(self) -> int:
        return self.channel_selector.selected_channel()

    def get_parameters(self) -> dict:
        """The shared tracker settings, plus the two this tab owns."""
        return {
            **self.settings.get_parameters(),
            "start_voltage": self.vmpp_card.voltage(0.0),
            "active_channel": self.get_selected_channel(),
        }

    def set_config_enabled(self, enabled: bool):
        """Lock every input while a run is in progress."""
        self.settings.set_config_enabled(enabled)
        self.vmpp_card.set_config_enabled(enabled)
        self.channel_selector.set_config_enabled(enabled)
        self.notes_section.setEnabled(enabled)


class MppWidget(QtWidgets.QWidget):
    """Live power and tracked voltage for an MPP run."""

    def __init__(self, main_window, param_tab, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.param_tab = param_tab

        self._running = False
        self._times = []
        self._powers = []
        self._voltages = []
        self._report_path = None

        self._build_ui()

    def _build_ui(self):
        """Same shape as SpoWidget: a plot card that takes the slack, and a
        metrics card at its natural height below it. Keeping the two views
        laid out identically means an operator who learns one can read the
        other without re-orienting."""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        layout.addWidget(self._build_plot_card(), stretch=1)
        layout.addWidget(self._build_metrics_card())

    def _build_plot_card(self):
        container = QtWidgets.QGroupBox("Live Power and Tracked Voltage")
        layout = QtWidgets.QVBoxLayout(container)

        # One plot, two y axes: power on the left, the tracked voltage on the
        # right. The voltage trace is what distinguishes a working tracker
        # from a stuck one, and it belongs against the same time axis.
        #
        # A second y axis means adding a ViewBox to the plot's scene by hand,
        # and pyqtgraph keeps every ViewBox in a module-level registry that is
        # weak on the Python wrapper but NOT on the C++ object. One left
        # behind by a closed window is walked, and dereferenced, the next time
        # any plot is built. `release()` hands it back, and
        # `test_pyqtgraphs_view_registry_does_not_grow_per_window` proves it.
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground("w")
        plot_item = self.plot_widget.plotItem
        plot_item.showGrid(x=True, y=True, alpha=0.3)
        plot_item.setLabel("bottom", "Time", units="s")
        plot_item.setLabel("left", "Power", units="mW")
        plot_item.getAxis("left").setPen(pg.mkPen(POWER_COLOR))
        self.power_curve = plot_item.plot(
            [], [], pen=pg.mkPen(POWER_COLOR, width=2))

        self._voltage_axis = SecondYAxis(
            self.plot_widget, "Tracked", units="V", color=VOLTAGE_COLOR)
        self.voltage_curve = self._voltage_axis.add_item(pg.PlotCurveItem(
            pen=pg.mkPen(VOLTAGE_COLOR, width=2, style=QtCore.Qt.DashLine)))

        layout.addWidget(self.plot_widget)

        # As on the SPO view: the J-V side opens reports from the experiment
        # browser, which is not reachable from here, so MPP needs its own.
        button_row = QtWidgets.QHBoxLayout()
        button_row.setContentsMargins(0, 0, 0, 0)
        button_row.addStretch(1)
        self.open_report_button = QtWidgets.QPushButton("Open MPP Report…")
        self.open_report_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.open_report_button.setToolTip(
            "Load a previously saved MPP report into this view.")
        self.open_report_button.clicked.connect(self._on_open_report_clicked)
        button_row.addWidget(self.open_report_button)
        layout.addLayout(button_row)
        return container

    def _build_metrics_card(self):
        """Label/value grid, same treatment as SpoWidget's Live Metrics.

        Six readouts rather than SPO's four: MPP adds the tracked voltage,
        which moves, and the channel, because a tracking run is always on one.
        """
        group = QtWidgets.QGroupBox("Live Metrics")
        grid = QtWidgets.QGridLayout(group)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        self.mean_power_label = QtWidgets.QLabel("--")
        self.drift_label = QtWidgets.QLabel("--")
        self.tracked_label = QtWidgets.QLabel("--")
        self.elapsed_label = QtWidgets.QLabel("--")
        self.channel_label = QtWidgets.QLabel("--")
        self.status_label = QtWidgets.QLabel("Idle")

        grid.addWidget(QtWidgets.QLabel("Mean Power"), 0, 0)
        grid.addWidget(self.mean_power_label, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Drift %"), 0, 2)
        grid.addWidget(self.drift_label, 0, 3)

        grid.addWidget(QtWidgets.QLabel("Tracked Voltage"), 1, 0)
        grid.addWidget(self.tracked_label, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Elapsed Time"), 1, 2)
        grid.addWidget(self.elapsed_label, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Channel"), 2, 0)
        grid.addWidget(self.channel_label, 2, 1)
        grid.addWidget(QtWidgets.QLabel("Status"), 2, 2)
        grid.addWidget(self.status_label, 2, 3)

        return group

    # -- opening a saved report -------------------------------------------
    def _on_open_report_clicked(self):
        """Pick a saved MPP report and show it here.

        Starts in the MPP folder on the store, where finished reports live,
        rather than the staging directory they pass through on the way.
        """
        refuse = getattr(self.main_window, "refuse_if_running", None)
        if refuse is not None and refuse("opening a report"):
            return              # would replace the live plot (AUDIT A11)
        start_dir = os.path.expanduser("~")
        manager = getattr(self.main_window, "dir_manager", None)
        if manager is not None:
            try:
                start_dir = manager.dialog_start_dir("MPP")
            except Exception:                     # noqa: BLE001
                pass

        path, _filter = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open MPP Report", start_dir,
            "CSV Files (*.csv);;All Files (*)")
        if not path:
            return
        if not self.load_report(path):
            QtWidgets.QMessageBox.warning(
                self, "Not an MPP Report",
                f"{os.path.basename(path)} does not contain an MPP time "
                "series.\n\nOpen J-V reports from the experiment browser "
                "instead.")

    @staticmethod
    def parse_report(path: str):
        """Pull the time series and the metrics out of a saved MPP report.

        Raises ValueError when the file is not one, so `load_report` can tell
        the caller to try a different loader rather than showing nothing.
        """
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()

        marker = "[[ TIME SERIES DATA ]]"
        if marker not in lines:
            raise ValueError("no time series block")
        # The LAST occurrence: a note could legitimately contain the marker.
        start = len(lines) - 1 - lines[::-1].index(marker)
        # An SPO report has the same block, minus the Phase column every MPP
        # report writes. Without this check an old JV+SPO report opened here
        # as an MPP run, and the SPO loader behind this one never ran.
        header = lines[start + 1].split(",") if start + 1 < len(lines) else []
        if "Phase" not in (column.strip() for column in header):
            raise ValueError("time series has no Phase column (not an MPP report)")

        times, powers, voltages = [], [], []
        for line in lines[start + 2:]:            # +2 skips the column header
            if not line.strip():
                break
            parts = line.split(",")
            if len(parts) < 4:
                continue
            try:
                times.append(float(parts[0]))
                voltages.append(float(parts[1]))
                # The report stores the raw signed product in mW; negate it
                # to the generated power the live view plots.
                powers.append(-float(parts[3]))
            except ValueError:
                continue
        if not times:
            raise ValueError("time series block held no rows")

        metrics = {}
        summary = "[[ ANALYSIS SUMMARY ]]"
        if summary in lines:
            head = lines.index(summary)
            try:
                labels = lines[head + 1].split(",")[1:]   # past "Channel"
                values = lines[head + 2].split(",")
                # The channel is the summary's first column, and it is the
                # one thing a reader cannot recover from anywhere else in the
                # file. Dropping it along with its header is why a loaded
                # report used to show "—" where the channel should be.
                try:
                    metrics["channel"] = int(float(values[0]))
                except (ValueError, IndexError):
                    # A Bypass MUX report names no pixel: keep its "Direct".
                    if values and values[0].strip() == DIRECT_LABEL:
                        metrics["channel"] = DIRECT_LABEL
                for label, value in zip(labels, values[1:]):
                    name = label.split(" (")[0].strip()
                    try:
                        metrics[name] = float(value)
                    except ValueError:
                        metrics[name] = value.strip()
            except IndexError:
                pass
        return times, powers, voltages, metrics

    def load_report(self, path: str) -> bool:
        """Show a saved MPP report. Never raises; False means "not mine"."""
        try:
            times, powers, voltages, metrics = self.parse_report(path)
        except (OSError, ValueError) as exc:
            logger.debug(f"Not a loadable MPP report ({path}): {exc}")
            return False

        self._times, self._powers, self._voltages = (
            list(times), list(powers), list(voltages))
        self.power_curve.setData(self._times, self._powers)
        if self.voltage_curve is not None:
            self.voltage_curve.setData(self._times, self._voltages)
        # autoRange() rescales now; enableAutoRange() only arms it for a next
        # update, which never comes for a static loaded curve.
        self.plot_widget.autoRange()
        if getattr(self, "_voltage_axis", None) is not None:
            self._voltage_axis.sync()

        self.on_mpp_finished(metrics, report_path=path)
        self.elapsed_label.setText(f"{times[-1]:.1f} s")
        self.status_label.setText(f"Loaded — {os.path.basename(path)}")
        logger.info(f"Loaded MPP report: {path} ({len(times)} points)")
        return True

    # -- public API, mirroring SpoWidget ----------------------------------
    def set_mode_mpp(self):
        """Called when the window switches into MPP mode."""
        if not self._running:
            self.status_label.setText("Idle")

    def set_filename(self, text: str) -> None:
        self.main_window.file_panel.filename_input.setText(text)
        if hasattr(self.main_window, "_on_filename_changed"):
            self.main_window._on_filename_changed(text)

    def start_mpp(self):
        """Reset the live views for a new run."""
        self._running = True
        self._times, self._powers, self._voltages = [], [], []
        self._report_path = None
        self.power_curve.setData([], [])
        self.voltage_curve.setData([], [])
        bypassed = getattr(getattr(self.main_window, "instrument_manager", None),
                           "mux_bypassed", False) is True
        self.channel_label.setText(
            DIRECT_LABEL if bypassed else str(self.param_tab.get_selected_channel()))
        self.tracked_label.setText("--")
        self.mean_power_label.setText("--")
        self.drift_label.setText("--")
        self.elapsed_label.setText("0 s")
        self.status_label.setText("Tracking")
        self.param_tab.set_config_enabled(False)

    def abort_mpp(self):
        self.status_label.setText("Aborting...")

    def update_plot(self, elapsed_s: float, power_w: float, voltage_v: float):
        """Append one sample to both traces."""
        self._times.append(elapsed_s)
        # GENERATED power, -(V x I) in mW: positive while the cell generates,
        # in quadrant 2 and quadrant 4 alike. The same transform SPO's live
        # view uses, and the same one `load_report` applies, so a reopened
        # report draws the curve the operator watched.
        #
        # Not abs(): a cell that is consuming rather than generating plots
        # below zero, which is exactly what you want to see. abs() would draw
        # it as a healthy positive trace.
        self._powers.append(-power_w * 1000.0)
        self._voltages.append(voltage_v)                # signed, like Vmpp
        self.power_curve.setData(self._times, self._powers)
        self.voltage_curve.setData(self._times, self._voltages)
        self.tracked_label.setText(f"{voltage_v:+.3f} V")
        self.elapsed_label.setText(f"{elapsed_s:.0f} s")
        if self._powers:
            mean = sum(self._powers) / len(self._powers)
            self.mean_power_label.setText(f"{mean:.3f} mW")
            first = self._powers[0]
            if abs(first) > 1e-12:
                drift = (self._powers[-1] - first) / abs(first) * 100.0
                self.drift_label.setText(f"{drift:+.2f} %")

    def on_mpp_finished(self, metrics: dict, report_path: str = None):
        """Settle the display once the run ends."""
        self._running = False
        self._report_path = report_path
        self.status_label.setText("Complete")
        self.param_tab.set_config_enabled(True)
        if metrics:
            self.mean_power_label.setText(
                f"{metrics.get('mean_power_mw', 0.0):.3f} mW")
            self.drift_label.setText(
                f"{metrics.get('drift_percent', 0.0):+.2f} %")
            self.tracked_label.setText(
                f"{metrics.get('final_voltage_v', 0.0):+.3f} V")

    @property
    def report_path(self):
        return self._report_path

    def release(self):
        """Hand the second ViewBox back to pyqtgraph.

        Called from the window's closeEvent: a child widget's own closeEvent
        does NOT fire when its parent window closes, so this cannot be left to
        `closeEvent`.
        """
        axis, self._voltage_axis = getattr(self, "_voltage_axis", None), None
        if axis is not None:
            axis.release()
        self.voltage_curve = None

    def closeEvent(self, event):
        self.release()
        super().closeEvent(event)
