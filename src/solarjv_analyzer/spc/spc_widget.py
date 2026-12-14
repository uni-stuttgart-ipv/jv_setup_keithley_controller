"""SPC's live view: voltage against time, power on a second tab, readouts.

Same shape as the SPO and MPP views (a plot card that takes the slack, a
metrics card below), so an operator who knows one reads the others.
"""

import logging
import os

import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from solarjv_analyzer.gui.theme import MPP_POWER_COLOR, MPP_VOLTAGE_COLOR
from solarjv_analyzer.spc.spc_analysis import COMPLIANCE
from solarjv_analyzer.spc.spc_report import read_report

logger = logging.getLogger(__name__)


def _plot(left_label: str, units: str, color: str):
    widget = pg.PlotWidget()
    widget.setBackground("w")
    widget.showGrid(x=True, y=True, alpha=0.3)
    widget.setLabel("bottom", "Time", units="s")
    widget.setLabel("left", left_label, units=units)
    curve = widget.plot([], [], pen=pg.mkPen(color, width=2))
    return widget, curve


class SpcWidget(QtWidgets.QWidget):
    """Replaces the J-V display while SPC is the mode."""

    def __init__(self, main_window, param_tab, parent=None):
        super().__init__(parent)
        self.main_window = main_window
        self.param_tab = param_tab
        self._times, self._voltages, self._powers_mw = [], [], []
        self._hits = 0
        self._build_ui()

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)
        layout.addWidget(self._build_plot_card(), stretch=1)
        layout.addWidget(self._build_metrics_card())

    def _build_plot_card(self):
        card = QtWidgets.QGroupBox("Live Voltage and Power vs Time")
        layout = QtWidgets.QVBoxLayout(card)
        self.voltage_plot, self.voltage_curve = _plot(
            "Voltage", "V", MPP_VOLTAGE_COLOR)
        self.power_plot, self.power_curve = _plot("Power", "W", MPP_POWER_COLOR)
        self.plot_tabs = QtWidgets.QTabWidget()
        self.plot_tabs.setDocumentMode(True)
        self.plot_tabs.addTab(self.voltage_plot, "Voltage")
        self.plot_tabs.addTab(self.power_plot, "Power")
        layout.addWidget(self.plot_tabs)

        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.open_report_button = QtWidgets.QPushButton("Open SPC Report…")
        self.open_report_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.open_report_button.setToolTip(
            "Load a previously saved SPC report into this view.")
        self.open_report_button.clicked.connect(self._on_open_report_clicked)
        row.addWidget(self.open_report_button)
        layout.addLayout(row)
        return card

    def _build_metrics_card(self):
        group = QtWidgets.QGroupBox("Live Metrics")
        grid = QtWidgets.QGridLayout(group)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        names = [("voltage", "Voltage"), ("initial", "Initial Voltage"),
                 ("drift", "Voltage Drift"), ("current", "Held Current"),
                 ("power", "Power"), ("hits", "Compliance Hits"),
                 ("elapsed", "Elapsed Time"), ("status", "Status")]
        self.readouts = {}
        for k, (key, title) in enumerate(names):
            value = QtWidgets.QLabel("--")
            self.readouts[key] = value
            grid.addWidget(QtWidgets.QLabel(title), k // 2, (k % 2) * 2)
            grid.addWidget(value, k // 2, (k % 2) * 2 + 1)
        self.status_label = self.readouts["status"]
        self.status_label.setText("Idle")
        return group

    # -- a run ------------------------------------------------------------
    def start(self, hold_current_a: float):
        self._times, self._voltages, self._powers_mw = [], [], []
        self._hits = 0
        self.voltage_curve.setData([], [])
        self.power_curve.setData([], [])
        for key in ("voltage", "initial", "drift", "power", "hits"):
            self.readouts[key].setText("--")
        self.readouts["current"].setText(f"{hold_current_a:+.6g} A")
        self.readouts["elapsed"].setText("0 s")
        self.status_label.setText("Running")
        self.param_tab.set_config_enabled(False)

    def add_sample(self, record: dict):
        """One live sample. Power is drawn as GENERATED power, -(V*I),
        positive while the cell delivers -- as SPO and MPP draw it."""
        elapsed, voltage = record["Time (s)"], record["Voltage (V)"]
        power_w = -record["Power (W)"]
        self._times.append(elapsed)
        self._voltages.append(voltage)
        self._powers_mw.append(power_w * 1000.0)
        self.voltage_curve.setData(self._times, self._voltages)
        self.power_curve.setData(self._times, [p / 1000.0 for p in self._powers_mw])
        if record.get("Status") == COMPLIANCE:
            self._hits += 1
        self.readouts["voltage"].setText(f"{voltage:+.4f} V")
        if len(self._voltages) == 1:
            self.readouts["initial"].setText(f"{voltage:+.4f} V")
        self.readouts["power"].setText(f"{power_w * 1000.0:.4g} mW")
        self.readouts["hits"].setText(str(self._hits))
        self.readouts["elapsed"].setText(f"{elapsed:.1f} s")

    def update_metrics(self, metrics: dict):
        """From compute_spc_metrics: a live partial or the final summary."""
        if "initial_voltage_v" in metrics:
            self.readouts["initial"].setText(f"{metrics['initial_voltage_v']:+.4f} V")
        if "voltage_drift_percent" in metrics:
            self.readouts["drift"].setText(f"{metrics['voltage_drift_percent']:+.2f} %")
        if "compliance_hits" in metrics:
            self.readouts["hits"].setText(str(int(metrics["compliance_hits"])))

    def abort(self):
        self.status_label.setText("Aborting...")

    def on_finished(self, metrics: dict, report_path):
        self.update_metrics(metrics)
        self.status_label.setText("Complete" if report_path else "Aborted (no data)")
        self.param_tab.set_config_enabled(True)

    # -- a saved report ---------------------------------------------------
    def load_report(self, path: str) -> bool:
        """Show a saved SPC report. False (never an exception) when it is not
        one, so the caller can try another loader."""
        try:
            data = read_report(path)
        except (OSError, ValueError) as exc:
            logger.debug(f"Not a loadable SPC report ({path}): {exc}")
            return False
        self._times = data["times"]
        self._voltages = data["voltages"]
        self._powers_mw = [-p for p in data["powers_mw"]]   # as drawn live
        self._hits = data["status"].count(COMPLIANCE)
        self.voltage_curve.setData(self._times, self._voltages)
        self.power_curve.setData(self._times, [p / 1000.0 for p in self._powers_mw])
        self.voltage_plot.autoRange()
        self.power_plot.autoRange()
        held = data["parameters"].get("Hold Current", "--")
        self.readouts["current"].setText(f"{held} A")
        self.readouts["voltage"].setText(f"{self._voltages[-1]:+.4f} V")
        self.readouts["hits"].setText(str(self._hits))
        self.readouts["elapsed"].setText(f"{self._times[-1]:.1f} s")
        metrics = data["metrics"]
        for key, name, fmt in (("initial", "initial_voltage_v", "{:+.4f} V"),
                               ("drift", "voltage_drift_percent", "{:+.2f} %"),
                               ("power", "mean_power_mw", "{:.4g} mW")):
            if isinstance(metrics.get(name), float):
                self.readouts[key].setText(fmt.format(metrics[name]))
        self.status_label.setText(f"Loaded — {os.path.basename(path)}")
        logger.info(f"Loaded SPC report: {path} ({len(self._times)} points)")
        return True

    def _on_open_report_clicked(self):
        start_dir = os.path.expanduser("~")
        manager = getattr(self.main_window, "dir_manager", None)
        if manager is not None:
            start_dir = manager.dialog_start_dir("SPC")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open SPC Report", start_dir, "CSV Files (*.csv);;All Files (*)")
        if path and not self.load_report(path):
            QtWidgets.QMessageBox.warning(
                self, "Not an SPC Report",
                f"{os.path.basename(path)} is not an SPC report.")
