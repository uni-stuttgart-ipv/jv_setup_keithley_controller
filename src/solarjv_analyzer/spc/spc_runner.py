"""An SPC run from Start to report: SPO's controller lifecycle, for SPC.

Owned by the AppController as `controller.spc`. The controller's shared
guards read `running` (through `controller.spc_running`), so an SPC run
blocks every other run, the mode switch and the idle watchdog exactly as
SPO and MPP do.
"""

import logging

from PyQt5 import QtWidgets

from solarjv_analyzer.spc.spc_analysis import SPC_METRICS_UNITS, compute_spc_metrics
from solarjv_analyzer.spc.spc_procedure import SpcProcedure
from solarjv_analyzer.spo.spo_procedure import SpoWorker
from solarjv_analyzer.utils.channel_label import channel_label

logger = logging.getLogger(__name__)


class SpcRunner:
    def __init__(self, controller, window, param_tab, widget,
                 start_button, abort_button):
        self.controller = controller
        self.window = window
        self.param_tab = param_tab
        self.widget = widget
        self.start_button = start_button
        self.abort_button = abort_button
        self.running = False
        self.worker = None
        self._samples = []

    # -- start / abort ----------------------------------------------------
    def start(self):
        c, w = self.controller, self.window
        if c.is_busy or c._second_phase_running():
            c._refuse_busy("an SPC run")
            return
        if not self.param_tab.has_valid_hold_current():
            logger.warning("Cannot start SPC: no valid hold current.")
            return
        params = self.param_tab.get_parameters()
        if (not params["source_range_auto"]
                and abs(params["hold_current"]) > params["source_range"]):
            # The Keithley would refuse the level and only log an error
            # (AUDIT S6), holding something other than what was asked.
            QtWidgets.QMessageBox.warning(
                w, "Source Range Too Small",
                f"The hold current {params['hold_current']:+.6g} A does not fit "
                f"the fixed source range of {params['source_range']:g} A.\n\n"
                "Choose a larger range, or Auto.")
            return

        settings = self.param_tab.device_settings()
        sense_mode = w.active_instr_tab.get_parameters().get("sense_mode", "2-wire")
        try:
            w.instrument_manager.connect_keithley(simulation=False)
            w.instrument_manager.connect_mux(simulation=False)
        except Exception as exc:                          # noqa: BLE001
            logger.error(f"SPC hardware connection failed: {exc}")
            w.update_instrument_lights()
            return
        w.update_instrument_lights()
        if not c._keithley_usable("SPC run"):
            return

        procedure = SpcProcedure(
            instrument=w.instrument_manager.keithley,
            mux=w.instrument_manager.mux,
            manager=w.instrument_manager,
            simulation=False,
            device_area=settings["device_area"],
            incident_power=settings["incident_power"],
            architecture=settings["architecture"],
            sense_mode=sense_mode,
            nplc=1.0,                     # a stable DC reading, as SPO uses
            user_name=w.username,
            username=w.username,
            check_errors_between_points=False,
            **params,
        )
        # This run's notes, read once now, as a J-V queue does: they go into
        # its report. Never the last J-V run's.
        c.current_notes_text, c.current_save_notes = (
            self.param_tab.notes_section.values())
        self._samples = []
        self.worker = SpoWorker(procedure)
        self.worker.results_ready.connect(self._on_results)
        self.worker.run_finished.connect(self._on_finished)
        self.worker.run_failed.connect(
            lambda message: logger.error(f"SPC run failed: {message}"))

        self.running = True
        c.is_busy = True
        self.widget.start(params["hold_current"])
        self.start_button.setEnabled(False)
        self.abort_button.setEnabled(True)
        self.worker.start()
        channel = channel_label(params["active_channel"], procedure.mux_bypassed)
        logger.info(f"SPC started on Channel {channel} at "
                    f"{params['hold_current']:+.6g} A ({settings['architecture']})")

    def abort(self):
        if not self.running or self.worker is None:
            return
        logger.info("SPC abort requested")
        self.abort_button.setEnabled(False)
        self.widget.abort()
        self.worker.abort()

    def is_worker_running(self) -> bool:
        try:
            return self.worker is not None and self.worker.isRunning()
        except RuntimeError:              # the C++ thread object is gone
            return False

    # -- during and after -------------------------------------------------
    def _metrics(self):
        times, volts, amps, status = zip(*self._samples)
        return compute_spc_metrics(times, volts, amps, status=status)

    def _on_results(self, record: dict):
        self._samples.append((record["Time (s)"], record["Voltage (V)"],
                              record["Current (A)"], record["Status"]))
        self.widget.add_sample(record)
        if len(self._samples) % 5 == 0:
            self.widget.update_metrics(self._metrics())

    def _on_finished(self, procedure):
        """SpoWorker emits this on every way out, failure included, so the
        run is wound up here and only here."""
        c = self.controller
        self.running = False
        c.is_busy = False
        self.abort_button.setEnabled(False)

        metrics, report_path = {}, None
        try:
            if self._samples:
                metrics = self._metrics()
                report = getattr(procedure, "report", None)
                if report is not None:
                    report_path = report.finalize(
                        metrics, dict(SPC_METRICS_UNITS),
                        notes_text=getattr(c, "current_notes_text", ""),
                        save_notes=getattr(c, "current_save_notes", False))
                    logger.info(f"SPC report saved: {report_path}")
                if metrics.get("compliance_hits"):
                    logger.warning(
                        f"SPC: {metrics['compliance_hits']} sample(s) were at the "
                        "compliance voltage (marked COMPLIANCE in the report): "
                        "the cell could not carry the held current there.")
        except Exception as exc:                          # noqa: BLE001
            logger.error(f"Failed to finalize SPC report: {exc}")

        self.widget.on_finished(metrics, report_path)
        c._disconnect_instruments()
        self.worker = None
        self.refresh_start()

    def refresh_start(self):
        """Start needs a filename, a hold current, and nothing running."""
        ready = (getattr(self.window, "_filename_valid", False)
                 and self.param_tab.has_valid_hold_current()
                 and not self.running
                 and not getattr(self.controller, "is_busy", False))
        self.start_button.setEnabled(bool(ready))
        self.start_button.style().unpolish(self.start_button)
        self.start_button.style().polish(self.start_button)

    # -- opening a report -------------------------------------------------
    def load_report(self, path: str) -> bool:
        """Show `path` in the SPC view if it is an SPC report; True if shown."""
        if not self.widget.load_report(path):
            return False
        w = self.window
        try:
            w._on_mode_button_click(1)                    # Advanced
            w._show_mode("spc")
            w.spc_graph_tab_bar.setCurrentIndex(0)
            w.spc_graph_stack.setCurrentIndex(0)
        except Exception as exc:                          # noqa: BLE001
            logger.warning(f"Could not switch to the SPC view: {exc}")
        return True
