"""
Main Window for JV Analyzer Application

Provides the graphical user interface for the JV measurement system,
including parameter input, instrument control, live plotting, and log display.
"""

import logging
import re
import threading
import os
import sys
from datetime import datetime

from pathlib import Path
from PyQt5.QtGui import QIcon
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter
from PyQt5 import QtWidgets, QtCore, QtGui
from pymeasure.display.widgets import PlotWidget, BrowserWidget

from solarjv_analyzer.gui.widgets.log_panel import LogPanel
from solarjv_analyzer.gui.widgets.mode_selector import ModeSelector

from solarjv_analyzer.config import RESULTS_ROOT, DATE_FORMAT
from solarjv_analyzer.instruments.instrument_manager import InstrumentManager
from solarjv_analyzer.procedures.jv_procedure import JVProcedure
from solarjv_analyzer.utils.directory_manager import DirectoryManager

from .widgets.parameter_tab import ParameterTab
from .widgets.instrument_tab import InstrumentTab
from .widgets.analysis_settings_tab import AnalysisSettingsTab
from .widgets.file_panel import FilePanel
from .widgets.analysis_panel import AnalysisPanel
from .widgets.combined_tab import CombinedTab
from .widgets.readout_strip import TitledReadouts
from .app_controller import AppController
from .style import BASE_STYLESHEET
from .theme import MPP_POWER_COLOR, MPP_VOLTAGE_COLOR, SecondYAxis


def _signed_mv(volts) -> str:
    """Format a voltage chip in millivolts, keeping the sign.

    Vmpp is signed and a p-i-n cell legitimately tracks negative, so "+" is
    forced: an unsigned readout beside a negative one looks like a bug.
    """
    if not isinstance(volts, (int, float)):
        return "— mV"
    return f"{volts * 1000.0:+.1f} mV"

# SPO is a self-contained, optional module: if the spo/ package is removed,
# the JV application must still compile and run (SPO mode is simply hidden).
try:
    from solarjv_analyzer.spo.spo_widget import SpoWidget, SpoParameterTab
    SPO_AVAILABLE = True
except ImportError:
    SpoWidget = None
    SpoParameterTab = None
    SPO_AVAILABLE = False

# MPP is optional in the same way, and for the same reason.
try:
    from solarjv_analyzer.mpp.mpp_widget import MppWidget, MppParameterTab
    MPP_AVAILABLE = True
except ImportError:
    MppWidget = None
    MppParameterTab = None
    MPP_AVAILABLE = False

# SPC is optional in the same way. It builds and wires itself into the
# window (spc/spc_install.py); the window only asks `controller.spc_running`.
try:
    from solarjv_analyzer.spc import spc_install
    SPC_AVAILABLE = True
except ImportError:
    spc_install = None
    SPC_AVAILABLE = False

logger = logging.getLogger(__name__)


class ModeSpec:
    """One Advanced-tab mode: what it shows, and what it does on arrival.

    Replaces a pair of hand-written show()/hide() lists. Those were fine for
    two modes and became a liability at three: every widget had to be named in
    every list, and a widget forgotten in one of them is invisible in a mode
    nobody tested.

    Here each widget is named ONCE, in the mode that owns it. `_show_mode()`
    hides everything the other modes own and shows this mode's, so a new mode
    is a new row rather than an edit to every existing list.
    """

    def __init__(self, key, widgets, folder, on_enter=None):
        self.key = key
        self.widgets = tuple(w for w in widgets if w is not None)
        self.folder = folder
        self.on_enter = on_enter



class TightStackedWidget(QtWidgets.QStackedWidget):
    """QStackedWidget that sizes to the *current* page, not the maximum page.

    Standard QStackedWidget.sizeHint() returns the largest page's size.
    This subclass delegates to the current widget so the stack tightens
    around whichever page is visible.
    """

    def sizeHint(self):
        w = self.currentWidget()
        if w is not None:
            return w.sizeHint()
        return super().sizeHint()

    def minimumSizeHint(self):
        w = self.currentWidget()
        if w is not None:
            return w.minimumSizeHint()
        return super().minimumSizeHint()

    def hasHeightForWidth(self):
        # The base QStackedWidget/QStackedLayout reports hasHeightForWidth()
        # as True and computes heightForWidth() as the *maximum* across all
        # pages (including hidden ones). Since sizeHint()/minimumSizeHint()
        # above are already tightened to the current page, box layouts must
        # not fall back to that stale height-for-width path, or dead space
        # reappears below the current page whenever another page is taller.
        return False


class TightTabWidget(QtWidgets.QTabWidget):
    """QTabWidget that sizes to the *current* page, not the maximum page."""

    def sizeHint(self):
        w = self.currentWidget()
        if w is not None:
            return w.sizeHint()
        return super().sizeHint()

    def minimumSizeHint(self):
        w = self.currentWidget()
        if w is not None:
            return w.minimumSizeHint()
        return super().minimumSizeHint()

    def hasHeightForWidth(self):
        # See TightStackedWidget.hasHeightForWidth() above: QTabWidget's
        # internal stack otherwise reports the tallest tab's height, which
        # would leave dead space below shorter tabs (e.g. SPO Parameters).
        return False


class _HardwareCheckThread(QtCore.QThread):
    """One hardware status check, off the GUI thread.

    Enumerating serial ports is a pure read, but opening one is not: a busy or
    ghost COM port can block for seconds, and the project forbids serial I/O on
    the GUI thread. So the whole check runs here and reports back by signal.

    `may_connect` is False while a measurement is running — the check must then
    only *look*, never open, close or touch an instrument.
    """

    checked = QtCore.pyqtSignal(dict)

    def __init__(self, instrument_manager, may_connect=True, parent=None):
        super().__init__(parent)
        self._manager = instrument_manager
        self._may_connect = may_connect

    def run(self):
        from solarjv_analyzer.instruments import port_status
        from solarjv_analyzer.instruments.port_resolver import (
            active_keithley_resource, active_mux_port,
        )

        # The RESOLVED ports, not config.py — otherwise the lights would watch
        # the wrong port precisely when dynamic resolution has done its job.
        MUX_PORT = active_mux_port()
        GPIB_ADDRESS = active_keithley_resource()

        result = {"mux_error": "", "keithley_error": ""}
        try:
            available = port_status.port_names()
            keithley_port = port_status.visa_to_port(GPIB_ADDRESS)

            mux_present = port_status.is_port_present(MUX_PORT, available)
            keithley_present = port_status.is_port_present(keithley_port, available)

            # Only try to open a port that Windows is actually offering. This
            # is what keeps a missing instrument from being hammered every few
            # seconds, and it costs one registry read rather than a failed
            # open with its timeout.
            if self._may_connect and mux_present and not self._manager.is_mux_alive():
                try:
                    self._manager.connect_mux(simulation=False)
                except Exception as exc:
                    result["mux_error"] = str(exc)

            result.update(
                mux_present=mux_present,
                keithley_present=keithley_present,
                mux_port=MUX_PORT,
                keithley_port=keithley_port or GPIB_ADDRESS,
                mux_description=port_status.describe(MUX_PORT),
                keithley_description=port_status.describe(keithley_port),
                # Connected means BOTH: we hold an open handle, and the adapter
                # is still plugged in. `is_open` alone stays True after the USB
                # device is pulled.
                mux_connected=self._manager.is_mux_alive() and mux_present,
                keithley_connected=self._manager.is_keithley_alive() and keithley_present,
            )
        except Exception as exc:
            result["error"] = str(exc)
        self.checked.emit(result)


class _MuxReleaseThread(QtCore.QThread):
    """Switch every MUX relay off and close the port, for Bypass MUX.

    Six relay commands at 0.5 s each: serial I/O the GUI thread must not do.
    `released` carries the channels whose relay could not be switched off,
    and an error message if the release failed outright.
    """

    released = QtCore.pyqtSignal(list, str)

    def __init__(self, instrument_manager, parent=None):
        super().__init__(parent)
        self._manager = instrument_manager

    def run(self):
        try:
            failed = self._manager.release_mux_for_bypass()
            error = ""
        except Exception as exc:                      # noqa: BLE001
            logger.error(f"Releasing the MUX for bypass failed: {exc}")
            failed, error = [], str(exc)
        self.released.emit(list(failed), error)


_VISA_RESOURCE_RE = re.compile(
    r"^(ASRL\d+|GPIB\d*::\d+(::\d+)?|TCPIP\d*::[^:]+(::.+)?|USB\d*::.+)::INSTR$",
    re.IGNORECASE)


def _looks_like_visa_resource(text: str) -> bool:
    """Catch the obvious typo before it becomes a VISA error at run start."""
    return bool(_VISA_RESOURCE_RE.match(text.strip()))


class JVAnalyzerWindow(QtWidgets.QMainWindow):
    """
    Main application window for J‑V measurement and analysis.

    Provides:
    - Parameter input tabs for experiment configuration
    - Live plot of current vs voltage during measurement
    - Log tab for system messages and debug output
    - Browser for managing multiple experiments
    - Analysis panel for displaying solar cell metrics
    """
    # Signal emitted when the user confirms logout
    logged_out = QtCore.pyqtSignal()

    # -------------------------------------------------------------------------
    # Modern stylesheet
    @staticmethod
    def _app_stylesheet() -> str:
        return BASE_STYLESHEET + """
            /* Dock Widget */
            QDockWidget { border: none; }
            QDockWidget::title {
                font-weight: 600;
                font-size: 14px;
                color: #0f172a;
                padding: 12px;
                background: #ffffff;
                border-bottom: 1px solid #f1f5f9;
            }

            /* Primary Button (Queue / Start) */
            QPushButton#QueueButton {
                background-color: #053a46;
                color: white;
                border: none;
                font-weight: 600;
            }
            QPushButton#QueueButton:hover { background-color: #24515e; }
            QPushButton#QueueButton:pressed { background-color: #047857; }
            QPushButton#QueueButton:disabled {
                background-color: #e2e8f0;
                color: #64748b;
            }

            /* Danger Button (Abort) */
            QPushButton#AbortButton {
                background-color: #ef4444;
                color: white;
                border: none;
                font-weight: 600;
            }
            QPushButton#AbortButton:hover { background-color: #dc2626; }
            QPushButton#AbortButton:pressed { background-color: #b91c1c; }
            QPushButton#AbortButton:disabled {
                background-color: #e2e8f0;
                color: #64748b;
            }

            /* Hold-voltage source picker (Manual / Quick JV) in Advanced→SPO.
               Both options must read as CHOICES. The previous style painted
               the unselected one pale grey on transparent, which is exactly
               what a disabled button looks like. */
            QPushButton#HoldModeButton {
                font-size: 12px;
                font-weight: 600;
                padding: 5px 16px;
                border-radius: 10px;
                color: #053a46;
                background: #ffffff;
                border: 1px solid #a1cddd;
            }
            QPushButton#HoldModeButton:hover {
                background: #eef6f8;
                border-color: #24515e;
            }
            QPushButton#HoldModeButton:checked {
                background-color: #053a46;
                color: #ffffff;
                border: 1px solid #053a46;
            }
            QPushButton#HoldModeButton:checked:hover { background-color: #24515e; }
            QPushButton#HoldModeButton:disabled {
                color: #94a3b8;
                background: #f1f5f9;
                border-color: #e2e8f0;
            }

            /* Save Plot — primary teal (design-system accent) */
            QPushButton#SavePlotButton {
                background-color: #053a46;
                color: white;
                border: none;
                font-weight: 600;
                margin: 8px 0px;
            }
            QPushButton#SavePlotButton:hover { background-color: #24515e; }

            /* ── Bottom Tab Bar – pill-style, centre-aligned ── */
            QTabBar#BottomTabBar {
                alignment: center;
            }
            QTabBar#BottomTabBar::tab {
                padding: 10px 28px;
                min-width: 160px;
                font-size: 13px;
                font-weight: bold;
                border-radius: 8px;
                margin: 4px 6px;
                color: #64748b;
                background: transparent;
                border: 1px solid #e2e8f0;
            }
            QTabBar#BottomTabBar::tab:hover {
                color: #0f172a;
                background: #f1f5f9;
                border-color: #cbd5e1;
            }
            QTabBar#BottomTabBar::tab:selected {
                background-color: #053a46;
                color: white;
                border: 1px solid #24515e;
            }

            /* ── Plot / Log switch above the JV+SPO graphs ── */
            QTabBar#GraphTabBar::tab {
                padding: 5px 22px;
                min-width: 74px;
                font-size: 12px;
                font-weight: 600;
                border-radius: 7px;
                margin: 0px 4px;
                color: #64748b;
                background: transparent;
                border: 1px solid #e2e8f0;
            }
            QTabBar#GraphTabBar::tab:hover {
                color: #0f172a;
                background: #f1f5f9;
                border-color: #cbd5e1;
            }
            QTabBar#GraphTabBar::tab:selected {
                background-color: #053a46;
                color: white;
                border: 1px solid #24515e;
            }

            /* ── Live log page ── */
            QPlainTextEdit#LogView {
                background: #fbfcfc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 8px;
                color: #1a1c1d;
                selection-background-color: #cfe3e9;
            }
            QComboBox#LogLevelFilter {
                padding: 3px 8px;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                background: white;
                font-size: 12px;
                min-width: 130px;
            }
            QPushButton#LogAction {
                padding: 4px 14px;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                background: white;
                color: #41484b;
                font-size: 12px;
            }
            QPushButton#LogAction:hover {
                background: #f1f5f9;
                border-color: #cbd5e1;
                color: #0f172a;
            }
            QCheckBox#LogFollow { font-size: 12px; color: #64748b; }
        """


    def __init__(self, username=None, instrument_manager=None):
        """
        Initialize the main window.

        Args:
            username: Name of the user operating the system
            instrument_manager: The process-wide InstrumentManager handed over
                by the calibration window. Passing the manager itself (rather
                than copying its instrument objects into a second manager)
                keeps a single owner for the VISA session — two owners meant
                whichever disconnected first silently invalidated the other's
                handle. A manager is created here only when the window is
                built standalone (tests, previews).
        """
        super().__init__()
        self.username = username
        self.instrument_manager = (
            instrument_manager if instrument_manager is not None else InstrumentManager()
        )

        # Initialize directory manager FIRST (before UI)
        self.dir_manager = DirectoryManager(username=self.username, parent=self, mode="JV")
        self.dir_manager.set_mode("JV")

        self.setWindowTitle("JV Analyzer")
        self.resize(1200, 720)
        self.setMinimumSize(1000, 700)

        # Apply modern stylesheet globally
        self.setStyleSheet(self._app_stylesheet())

        # Build the user interface (this will also set up the file panel)
        self._layout()

        # Initialize controller
        self.controller = AppController(self)

        # Connect signals and set initial state
        self.connect_signals()
        self._update_save_directory()

        # Bypass MUX starts off in every new window. Each login builds one,
        # so logging out and back in (or restarting) always returns to normal
        # MUX use, even though the instrument manager outlives the window.
        self._install_bypass_mux()

        # Filename validation — buttons disabled until user enters a name
        self._filename_valid = False
        self.file_panel.filename_input.textChanged.connect(
            self._on_filename_changed
        )
        self._on_filename_changed("")  # enforce initial state

        # Configure logging to display in Log tab
        self._setup_logging()

        # Debug checkbox connections are wired after all tabs are created
        # (see end of _layout)

        # Connect parameter changes for NPLC preview
        self._connect_nplc_preview_signals()
        self._update_nplc_from_sweep_rate()

        # Initial UI state
        self.browser_widget.show_button.setEnabled(False)
        self.browser_widget.hide_button.setEnabled(False)
        self.browser_widget.clear_button.setEnabled(False)

        logger.info("Application started")

    # -------------------------------------------------------------------------
    # UI Construction
    # -------------------------------------------------------------------------

    def _layout(self):
        """Construct the user interface layout."""
        # Before any plot exists: pyqtgraph's ViewBox registry still holds
        # every ViewBox from a previously closed window, and building a new
        # one walks the whole list. See forget_dead_viewboxes().
        from solarjv_analyzer.gui.theme import forget_dead_viewboxes
        forget_dead_viewboxes()

        self.main = QtWidgets.QWidget(self)
        self.setCentralWidget(self.main)

        # ---- Core plot widgets (created once, shared by both views) -------
        self.plot_widget = PlotWidget(
            name="Plot",
            columns=JVProcedure.DATA_COLUMNS,
            x_axis="Voltage (V)",
            y_axis="Current (A)"
        )
        self.plot_widget.plot.showGrid(x=True, y=True, alpha=0.3)
        # Live log. One LogPanel per view (see the class docstring for why
        # pymeasure's LogWidget could not be used); they share a single root
        # handler, so all three show the same stream.
        self.log_panel = LogPanel()

        # ---- Sidebar mode selector: button bar + stacked content ----------
        # Using QStackedWidget (not QTabWidget) so each page sizes
        # independently to its content height — no "max page" penalty.

        L1_TAB_STYLE = """
            QPushButton {
                padding: 10px 24px;
                font-size: 13px;
                font-weight: 500;
                color: #94a3b8;
                background: transparent;
                border: none;
                border-bottom: 2px solid transparent;
                min-width: 60px;
            }
            QPushButton:hover {
                color: #64748b;
                background: transparent;
            }
            QPushButton:checked {
                color: #0f172a;
                font-weight: 600;
                background: transparent;
                border-bottom: 2px solid #053a46;
            }
        """

        self._mode_btn_jvspo = QtWidgets.QPushButton("JV + MPP")
        self._mode_btn_jvspo.setCheckable(True)
        self._mode_btn_jvspo.setChecked(True)
        self._mode_btn_jvspo.setCursor(QtCore.Qt.PointingHandCursor)
        self._mode_btn_jvspo.setStyleSheet(L1_TAB_STYLE)
        self._mode_btn_jvspo.clicked.connect(lambda: self._on_mode_tab_clicked(0))

        self._mode_btn_adv = QtWidgets.QPushButton("Advanced")
        self._mode_btn_adv.setCheckable(True)
        self._mode_btn_adv.setCursor(QtCore.Qt.PointingHandCursor)
        self._mode_btn_adv.setStyleSheet(L1_TAB_STYLE)
        self._mode_btn_adv.clicked.connect(lambda: self._on_mode_tab_clicked(1))

        self._mode_btn_group = QtWidgets.QButtonGroup(self)
        self._mode_btn_group.setExclusive(True)
        self._mode_btn_group.addButton(self._mode_btn_jvspo, 0)
        self._mode_btn_group.addButton(self._mode_btn_adv, 1)

        mode_bar = QtWidgets.QHBoxLayout()
        mode_bar.setSpacing(16)
        mode_bar.addStretch()
        mode_bar.addWidget(self._mode_btn_jvspo)
        mode_bar.addWidget(self._mode_btn_adv)
        mode_bar.addStretch()

        # ---- Inner tab styles (L2 + L3) -----------------------------------
        INNER_TAB_STYLE = """
            QTabWidget::pane { border: none; background: transparent; }
            QTabBar::tab {
                padding: 8px 16px;
                font-size: 12px;
                font-weight: 400;
                color: #94a3b8;
                background: transparent;
                border: none;
                margin: 0px 2px;
                min-width: 60px;
            }
            QTabBar::tab:hover { color: #64748b; background: transparent; }
            QTabBar::tab:selected {
                color: #0f172a;
                font-weight: 600;
                background: transparent;
                border: none;
            }
        """

        # -- Page 0: Combined JV + SPO (default) ---------------------------
        self.combined_tab = CombinedTab()
        self.combined_instr_tab = InstrumentTab()
        self.combined_analysis_tab = AnalysisSettingsTab()
        combined_tab_widget = TightTabWidget()
        combined_tab_widget.addTab(self.combined_tab, "Parameters")
        combined_tab_widget.addTab(self.combined_instr_tab, "Instrument")
        combined_tab_widget.addTab(self.combined_analysis_tab, "Analysis")
        combined_tab_widget.setDocumentMode(True)
        combined_tab_widget.setStyleSheet(INNER_TAB_STYLE)
        combined_tab_widget.tabBar().setExpanding(False)

        # -- Tab 1: Advanced (existing JV / SPO as sub-tabs) ----------------
        # Preserve the EXISTING mode buttons + params_stack + input_tabs in
        # a container widget — zero changes to their internal logic.
        advanced_container = QtWidgets.QWidget()
        advanced_layout = QtWidgets.QVBoxLayout(advanced_container)
        # No left/right inset. FilePanel sits directly in the sidebar, so
        # anything nested in here starts further right than it does and every
        # card below ends up narrower than File Output, with its title out of
        # line. Vertical padding stays.
        advanced_layout.setContentsMargins(0, 8, 0, 8)
        advanced_layout.setSpacing(12)

        # Measurement-mode selector. A drop-down rather than one button per
        # mode: the button row was full at three modes.
        self.mode_selector = ModeSelector()
        self.mode_selector.add_mode(
            "jv", "J-V Sweep", "JV", "Forward and reverse current-voltage sweep")
        self.mode_selector.add_mode(
            "mpp", "MPP Tracking", "MPP", "Follows the maximum power point over time")
        self.mode_selector.add_mode(
            "spo", "SPO", "SPO", "Holds Vmpp, logs current and power")
        self.mode_selector.add_mode(
            "spc", "SPC", "SPC", "Holds Impp, logs voltage and power")
        if not SPC_AVAILABLE:
            self.mode_selector.set_mode_enabled(
                "spc", False, "SPC module is not installed.")
        advanced_layout.addWidget(self.mode_selector)

        # Existing parameter tabs with their own Instrument/Analysis instances
        input_tabs = TightTabWidget()
        self.params_tab = ParameterTab()
        self.instr_tab = InstrumentTab()
        self.analysis_settings_tab = AnalysisSettingsTab()

        # SPO fields share the "Parameters" tab slot with JV params.
        # Using a plain QWidget with show/hide (not QStackedWidget) so
        # each child's natural height is preserved — no forced stretching
        # to the largest page.
        self.params_stack = QtWidgets.QWidget()
        params_stack_layout = QtWidgets.QVBoxLayout(self.params_stack)
        params_stack_layout.setContentsMargins(0, 0, 0, 0)
        self.params_tab = ParameterTab()
        params_stack_layout.addWidget(self.params_tab)
        if SPO_AVAILABLE:
            self.spo_param_tab = SpoParameterTab(self)
        else:
            logger.warning("SPO module unavailable; SPO mode disabled.")
            self.spo_param_tab = QtWidgets.QWidget()
        self.spo_param_tab.hide()
        params_stack_layout.addWidget(self.spo_param_tab)

        if MPP_AVAILABLE:
            self.mpp_param_tab = MppParameterTab(self)
        else:
            logger.warning("MPP module unavailable; MPP mode disabled.")
            self.mpp_param_tab = QtWidgets.QWidget()
        self.mpp_param_tab.hide()
        params_stack_layout.addWidget(self.mpp_param_tab)

        input_tabs.addTab(self.params_stack, "Parameters")
        input_tabs.addTab(self.instr_tab, "Instrument")
        input_tabs.addTab(self.analysis_settings_tab, "Analysis")
        input_tabs.setDocumentMode(True)
        input_tabs.setStyleSheet(INNER_TAB_STYLE)
        input_tabs.tabBar().setExpanding(False)
        advanced_layout.addWidget(input_tabs)

        # ---- TightStackedWidget: each page sizes to its own content -----------
        self.sidebar_mode_tabs = TightStackedWidget()
        self.sidebar_mode_tabs.addWidget(combined_tab_widget)    # page 0
        self.sidebar_mode_tabs.addWidget(advanced_container)      # page 1

        # ---- Common sidebar elements (shared by both modes) ---------------
        self.file_panel = FilePanel()

        # JV buttons (shown in Advanced tab)
        self.queue_button = QtWidgets.QPushButton("Queue")
        self.queue_button.setObjectName("QueueButton")
        self.abort_button = QtWidgets.QPushButton("Abort")
        self.abort_button.setObjectName("AbortButton")

        button_layout = QtWidgets.QHBoxLayout()
        button_layout.setSpacing(12)
        button_layout.addWidget(self.queue_button)
        button_layout.addWidget(self.abort_button)

        # Advanced-mode SPO buttons
        self.spo_start_button = QtWidgets.QPushButton("Start SPO")
        self.spo_start_button.setObjectName("QueueButton")
        self.spo_start_button.setEnabled(False)
        self.spo_abort_button = QtWidgets.QPushButton("Abort SPO")
        self.spo_abort_button.setObjectName("AbortButton")
        self.spo_abort_button.setEnabled(False)

        spo_button_layout = QtWidgets.QHBoxLayout()
        spo_button_layout.setSpacing(12)
        spo_button_layout.addWidget(self.spo_start_button)
        spo_button_layout.addWidget(self.spo_abort_button)

        # Advanced-mode MPP buttons
        self.mpp_start_button = QtWidgets.QPushButton("Start MPP")
        self.mpp_start_button.setObjectName("QueueButton")
        self.mpp_start_button.setEnabled(False)
        self.mpp_abort_button = QtWidgets.QPushButton("Abort MPP")
        self.mpp_abort_button.setObjectName("AbortButton")
        self.mpp_abort_button.setEnabled(False)

        mpp_button_layout = QtWidgets.QHBoxLayout()
        mpp_button_layout.setSpacing(12)
        mpp_button_layout.addWidget(self.mpp_start_button)
        mpp_button_layout.addWidget(self.mpp_abort_button)

        # Combined-mode buttons
        self.combined_run_button = QtWidgets.QPushButton("Run JV + MPP")
        self.combined_run_button.setObjectName("QueueButton")
        self.combined_run_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.combined_abort_button = QtWidgets.QPushButton("Abort")
        self.combined_abort_button.setObjectName("AbortButton")
        self.combined_abort_button.setEnabled(False)
        self.combined_abort_button.setCursor(QtCore.Qt.PointingHandCursor)

        combined_button_layout = QtWidgets.QHBoxLayout()
        combined_button_layout.setSpacing(12)
        combined_button_layout.addWidget(self.combined_run_button)
        combined_button_layout.addWidget(self.combined_abort_button)

        # ---- Button stack: swap visibility based on active sidebar tab ----
        self._button_stack = TightStackedWidget()
        combined_btn_wrapper = QtWidgets.QWidget()
        combined_btn_wrapper.setLayout(combined_button_layout)
        self._button_stack.addWidget(combined_btn_wrapper)  # page 0: combined
        advanced_btn_wrapper = QtWidgets.QWidget()
        adv_btn_stack = QtWidgets.QVBoxLayout(advanced_btn_wrapper)
        adv_btn_stack.setContentsMargins(0, 0, 0, 0)
        adv_btn_stack.setSpacing(10)
        adv_btn_stack.addLayout(button_layout)
        adv_btn_stack.addLayout(mpp_button_layout)
        adv_btn_stack.addLayout(spo_button_layout)
        self._button_stack.addWidget(advanced_btn_wrapper)  # page 1: advanced

        # ---- Instrument status lights --------------------------------------
        lights_row = self._create_status_lights()

        # ---- Left sidebar -------------------------------------------------
        sidebar_widget = QtWidgets.QWidget()
        sidebar_widget.setMinimumWidth(400)

        sidebar_layout = QtWidgets.QVBoxLayout(sidebar_widget)
        sidebar_layout.setContentsMargins(16, 16, 16, 16)
        sidebar_layout.setSpacing(12)

        sidebar_layout.addLayout(mode_bar)
        sidebar_layout.addWidget(self.sidebar_mode_tabs)
        sidebar_layout.setStretchFactor(self.sidebar_mode_tabs, 0)
        sidebar_layout.addWidget(self.file_panel)
        sidebar_layout.addLayout(lights_row)
        sidebar_layout.addWidget(self._button_stack)
        sidebar_layout.addStretch(stretch=1)

        # Start in combined mode (tab 0), hide advanced-specific buttons
        self._button_stack.setCurrentIndex(0)
        self.spo_start_button.hide()
        self.spo_abort_button.hide()

        # Wrap in a scroll area for small screens
        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll_area.setWidget(sidebar_widget)

        sidebar_dock = QtWidgets.QDockWidget("Inputs")
        sidebar_dock.setWidget(scroll_area)
        sidebar_dock.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
        # Qt draws a dock's title bar itself, in the platform style, and only
        # part of it answers to a stylesheet -- which is why "Inputs" came out
        # left-aligned in a different colour from every other heading. Supply
        # our own title bar widget and it is just a label we control. The dock
        # has no features enabled, so there is nothing else in that bar to lose.
        from solarjv_analyzer.gui.theme import tokens as _tokens
        dock_title = QtWidgets.QLabel("Inputs")
        dock_title.setObjectName("DockTitle")
        dock_title.setAlignment(QtCore.Qt.AlignCenter)
        dock_title.setStyleSheet(
            f"#DockTitle {{"
            f"  font-weight: 600;"
            f"  font-size: 14px;"
            f"  color: {_tokens.SECONDARY};"      # the group-box title colour
            f"  padding: 12px;"
            f"  background: {_tokens.SURFACE_LOWEST};"
            f"  border-bottom: 1px solid {_tokens.SURFACE_VARIANT};"
            f"}}"
        )
        sidebar_dock.setTitleBarWidget(dock_title)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, sidebar_dock)

        # ---- Main display area stack --------------------------------------
        # Page 0: Side-by-side combined view (JV + SPO)
        # Page 1: Legacy view (vertical_splitter + spo_widget overlay)
        #
        # There is exactly ONE bottom section (Experiment Queue browser +
        # Channel Analysis panel). It is SHARED between both views and
        # reparented on view switch — the same pattern used for plot_widget.
        # Creating a second instance per view is a bug: the PyMeasure Manager
        # and the controller bind to self.browser_widget/self.analysis_panel,
        # so whichever view holds the *other* instance shows nothing.
        self.bottom_section = self._create_bottom_section()
        combined_display = self._create_combined_display()
        plot_container = self._create_plot_container()
        self.vertical_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.vertical_splitter.addWidget(plot_container)
        # bottom_section starts inside the combined view (page 0 is shown
        # first); _on_mode_button_click moves it into this splitter when the
        # user switches to the Advanced view.
        self.vertical_splitter.setStretchFactor(0, 2)
        self.vertical_splitter.setStretchFactor(1, 1)

        # Legacy display wrapper (holds vertical_splitter + spo_widget overlay)
        legacy_display = QtWidgets.QWidget()
        legacy_layout = QtWidgets.QVBoxLayout(legacy_display)
        legacy_layout.setContentsMargins(0, 0, 0, 0)
        legacy_layout.addWidget(self.vertical_splitter)

        # MPP view: like SPO, it replaces the JV display area while active.
        if MPP_AVAILABLE:
            self.mpp_widget = MppWidget(self, self.mpp_param_tab)
        else:
            self.mpp_widget = QtWidgets.QWidget()
            self.mode_selector.set_mode_enabled(
                "mpp", False, "MPP module is not installed.")
        # SPO view: replaces the JV display area entirely while active.
        if SPO_AVAILABLE:
            self.spo_widget = SpoWidget(self, self.spo_param_tab)
        else:
            self.spo_widget = QtWidgets.QWidget()
            self.mode_selector.set_mode_enabled(
                "spo", False, "SPO module is not installed.")
        # Wrap the SPO view in the same Plot|Log frame as every other graph
        # area, so Advanced→SPO has a log page too — it previously had none,
        # because this widget replaces the whole JV display when it is shown.
        (self.spo_display, self.spo_log_panel, self.spo_graph_tab_bar,
         self.spo_graph_stack) = self._wrap_in_plot_log(
            # A placeholder (spo/ not installed) has no plot, so no button.
            self.spo_widget, getattr(self.spo_widget, "plot_widget", None), "SPO")
        self.spo_display.hide()
        legacy_layout.addWidget(self.spo_display)

        # Wrap the MPP view in the same Plot|Log frame as every other graph
        # area. Like SPO's, this widget replaces the whole J-V display while
        # it is showing, so without its own page an operator in MPP mode had
        # nowhere to read a warning the run had just logged.
        (self.mpp_display, self.mpp_log_panel, self.mpp_graph_tab_bar,
         self.mpp_graph_stack) = self._wrap_in_plot_log(
            self.mpp_widget, getattr(self.mpp_widget, "plot_widget", None), "MPP")
        self.mpp_display.hide()
        # Parented here, beside the SPO view. Built without this it was an
        # orphan top-level widget: MPP mode would have shown nothing, and
        # nothing in it was ever destroyed, which leaked a ViewBox per plot
        # per window into pyqtgraph's registry.
        legacy_layout.addWidget(self.mpp_display)

        self._main_display_stack = QtWidgets.QStackedWidget()
        self._main_display_stack.addWidget(combined_display)   # page 0: combined
        self._main_display_stack.addWidget(legacy_display)      # page 1: legacy

        main_layout = QtWidgets.QVBoxLayout(self.main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self._main_display_stack)

        # ----- Top‑right user info + logout button -----
        logout_toolbar = QtWidgets.QToolBar("Logout")
        logout_toolbar.setMovable(False)
        logout_toolbar.setContentsMargins(12, 12, 12, 0)   # left, top, right, bottom

        # Spacer that pushes the user info + button to the right edge
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        logout_toolbar.addWidget(spacer)

        # Logged-in username pill, shown to the left of the Logout button
        self.user_label = QtWidgets.QLabel(f"👤 {self.username or 'Guest'}")
        self.user_label.setStyleSheet("""
            QLabel {
                background-color: #f1f5f9;
                color: #334155;
                border-radius: 6px;
                padding: 6px 14px;
                font-size: 13px;
                font-weight: 600;
                margin-right: 8px;
            }
        """)
        logout_toolbar.addWidget(self.user_label)

        self.logout_btn = QtWidgets.QPushButton("Logout")
        self.logout_btn.setToolTip("Logout and return to login screen")
        self.logout_btn.setCursor(QtCore.Qt.PointingHandCursor)
        # Updated to match the new flat UI aesthetic
        self.logout_btn.setStyleSheet("""
            QPushButton {
                background-color: #fee2e2;
                color: #ef4444;
                border: none;
                border-radius: 6px;
                padding: 6px 14px;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #fca5a5;
            }
        """)
        self.logout_btn.clicked.connect(self._confirm_logout)

        logout_toolbar.addWidget(self.logout_btn)
        self.addToolBar(QtCore.Qt.TopToolBarArea, logout_toolbar)

        self.update_instrument_lights()

        # Wire debug checkbox for both analysis tabs (created above)
        self.combined_analysis_tab.connect_debug_signal(self.toggle_debug_logging)
        self.analysis_settings_tab.connect_debug_signal(self.toggle_debug_logging)

    @property
    def active_instr_tab(self):
        """Return the Instrument tab for the currently active sidebar tab."""
        if self.sidebar_mode_tabs.currentIndex() == 0:
            return self.combined_instr_tab
        return self.instr_tab

    @property
    def active_analysis_tab(self):
        """Return the Analysis tab for the currently active sidebar tab."""
        if self.sidebar_mode_tabs.currentIndex() == 0:
            return self.combined_analysis_tab
        return self.analysis_settings_tab

    def _create_status_lights(self):
        """Create instrument connection status indicators."""
        lights_row = QtWidgets.QHBoxLayout()
        lights_row.setSpacing(8) # Unified spacing

        self.keithley_light = QtWidgets.QLabel("  ")
        self.keithley_light.setFixedSize(12, 12)
        self.keithley_light.setStyleSheet("border-radius:6px; background:#ef4444;")

        self.mux_light = QtWidgets.QLabel("  ")
        self.mux_light.setFixedSize(12, 12)
        self.mux_light.setStyleSheet("border-radius:6px; background:#ef4444;")

        # These are indicators, not controls: green means connected, red means
        # not. Everything behind that — polling, re-opening a port, deciding
        # whether the adapter is still plugged in — is the monitor's business
        # and stays out of the operator's way. The detail goes to the session
        # log, not to the screen.

        lights_row.addStretch(1)
        lights_row.addWidget(self.keithley_light)
        lights_row.addWidget(QtWidgets.QLabel("Keithley"))
        lights_row.addSpacing(20)
        lights_row.addWidget(self.mux_light)
        lights_row.addWidget(QtWidgets.QLabel("MUX"))
        lights_row.addStretch(1)

        return lights_row

    def _make_plot_log_switch(self, log_panel, on_change):
        """The centred `Plot | Log` pill bar used above every graph area.

        Every view gets the SAME control in the same place — the JV+SPO
        graphs, the Advanced JV plot and the Advanced SPO plot — so switching
        view never changes where the log lives or what it looks like.
        """
        bar = QtWidgets.QTabBar()
        bar.setObjectName("GraphTabBar")
        bar.setExpanding(False)
        bar.setDrawBase(False)
        bar.setCursor(QtCore.Qt.PointingHandCursor)
        bar.addTab("Plot")
        bar.addTab("Log")
        bar.currentChanged.connect(on_change)

        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.addStretch(1)
        row.addWidget(bar)
        row.addStretch(1)

        log_panel.attention_changed.connect(
            lambda active, b=bar: self._mark_log_tab(b, active))
        return bar, row

    @staticmethod
    def _mark_log_tab(bar, active):
        """A warning or error arrived while the log was hidden — say so on the
        tab instead of making the operator go looking."""
        bar.setTabText(1, "Log  •" if active else "Log")
        from solarjv_analyzer.gui.theme import tokens
        bar.setTabTextColor(
            1, QtGui.QColor(tokens.LOG_ERROR) if active else QtGui.QColor())

    def _create_plot_container(self):
        """The Advanced (JV) plot area: the same Plot|Log switch as the
        JV+SPO view, plus the Save Plot button.

        Note: plot_widget is NOT added here — it is reparented on view switch
        by _on_mode_button_click() to avoid Qt parent conflicts.
        """
        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(12, 8, 12, 12)

        self.jv_log_panel = LogPanel()
        self.jv_graph_tab_bar, tab_row = self._make_plot_log_switch(
            self.jv_log_panel, self._on_jv_graph_tab_changed)
        layout.addLayout(tab_row)

        # plot_widget is inserted at index 0 of this page by
        # _on_mode_button_click(); the page exists so the log can take its
        # place without disturbing the Save button or the queue below.
        self.jv_plot_page = QtWidgets.QWidget()
        self._jv_plot_layout = QtWidgets.QVBoxLayout(self.jv_plot_page)
        self._jv_plot_layout.setContentsMargins(0, 0, 0, 0)

        self.jv_graph_stack = QtWidgets.QStackedWidget()
        self.jv_graph_stack.addWidget(self.jv_plot_page)     # page 0
        self.jv_graph_stack.addWidget(self.jv_log_panel)     # page 1
        layout.addWidget(self.jv_graph_stack, stretch=1)

        self.save_plot_button = QtWidgets.QPushButton("Save Plot as PNG")
        self.save_plot_button.setObjectName("SavePlotButton")
        layout.addWidget(self.save_plot_button)

        return container

    def _log_panels(self):
        """Every live log page: JV+MPP, Advanced/JV, Advanced/SPO, Advanced/MPP.

        One handler feeds all of them (see `log_panel.install_root_handler`),
        so a panel missing from this list is one that never gets detached at
        shutdown — it keeps receiving records into a half-destroyed widget.
        """
        return [panel for panel in (getattr(self, name, None) for name in
                                    ("log_panel", "jv_log_panel",
                                     "spo_log_panel", "mpp_log_panel",
                                     "spc_log_panel"))
                if panel is not None]

    def _wrap_in_plot_log(self, graph, plot=None, folder=None):
        """`graph` and a log page of its own behind a Plot|Log switch.

        For the SPO, MPP and SPC views, which replace the whole J-V display
        while they are shown and so would otherwise have nowhere to read the
        log. Given `plot`, it also adds the J-V view's "Save Plot as PNG"
        button (as `display.save_plot_button`), saving into `folder`.
        Returns (display, log_panel, tab_bar, stack).
        """
        display = QtWidgets.QWidget()
        display.save_plot_button = (
            None if plot is None else self._add_save_button(graph, plot, folder))
        layout = QtWidgets.QVBoxLayout(display)
        layout.setContentsMargins(0, 0, 0, 0)
        log_panel = LogPanel()
        stack = QtWidgets.QStackedWidget()

        def show_page(index):
            stack.setCurrentIndex(index)
            if index == 1:
                log_panel.mark_seen()

        tab_bar, tab_row = self._make_plot_log_switch(log_panel, show_page)
        layout.addLayout(tab_row)
        stack.addWidget(graph)        # page 0
        stack.addWidget(log_panel)    # page 1
        layout.addWidget(stack, stretch=1)
        return display, log_panel, tab_bar, stack

    def _add_save_button(self, graph, plot, folder):
        """Put a "Save Plot as PNG" button just below `plot`, as in the J-V
        view: right after the item of `graph`'s layout that holds the plot
        (its card), so it comes before Live Metrics. Being inside `graph`, it
        is hidden with the plot when the Log page is shown."""
        button = QtWidgets.QPushButton("Save Plot as PNG")
        button.setObjectName("SavePlotButton")        # styled as the J-V one
        button.clicked.connect(lambda: self._save_plot_png(plot, folder))
        layout = graph.layout()
        holder = plot
        while holder.parentWidget() is not graph:
            holder = holder.parentWidget()
        layout.insertWidget(layout.indexOf(holder) + 1, button)
        return button

    def _on_jv_graph_tab_changed(self, index: int):
        self.jv_graph_stack.setCurrentIndex(index)
        self.save_plot_button.setVisible(index == 0)
        if index == 1:
            self.jv_log_panel.mark_seen()

    def _create_combined_display(self):
        """Build the side-by-side JV + SPO graph area for the combined tab.

        Both graph panels have identical chrome (heading + bare PlotWidget)
        so they render at exactly the same size. A single "Save Both Plots"
        button is centred below the pair.
        """
        from .widgets.analysis_panel import AnalysisPanel

        container = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Side-by-side graphs (equal-sized panels) --------------------
        h_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        # Both panels are built with IDENTICAL chrome so the two plot
        # canvases render at exactly the same size: a fixed-height heading
        # row on top, canvas below (stretch=1), nothing else. The SPO live
        # metrics live IN the heading row (right-aligned chips), and the
        # pymeasure plot widget's internal chrome (axis selector row +
        # coordinates label) is hidden while in the combined view — see
        # _set_plot_widget_chrome_visible(). Both left axes are pinned to
        # the same fixed width so the canvases also align horizontally
        # ("Current (A)" and "Power (mW)" tick labels differ in width).
        HEADING_H = 30

        def _heading(text):
            lbl = QtWidgets.QLabel(text)
            lbl.setStyleSheet(
                "font-weight: 600; font-size: 13px; color: #1a1c1d;"
                " background: transparent;"
            )
            return lbl

        # -- Left: JV I-V Curve -------------------------------------------
        jv_panel = QtWidgets.QWidget()
        self._combined_jv_layout = QtWidgets.QVBoxLayout(jv_panel)
        self._combined_jv_layout.setContentsMargins(12, 8, 6, 8)
        self._combined_jv_layout.setSpacing(4)

        jv_heading_row = QtWidgets.QWidget()
        jv_heading_row.setFixedHeight(HEADING_H)
        jv_heading_layout = QtWidgets.QHBoxLayout(jv_heading_row)
        jv_heading_layout.setContentsMargins(0, 0, 0, 0)
        jv_title = _heading("JV I‑V Curve")
        jv_title.setFixedHeight(HEADING_H)
        jv_heading_layout.addWidget(jv_title, 0, QtCore.Qt.AlignTop)
        jv_heading_layout.addStretch()
        self._combined_jv_layout.addWidget(jv_heading_row)
        # plot_widget is inserted at index 1 by _on_mode_button_click()
        # so it lands after the heading. We add it here initially too so it
        # is visible on first paint.
        self._combined_jv_layout.addWidget(self.plot_widget, stretch=1)
        self._set_plot_widget_chrome_visible(False)

        h_splitter.addWidget(jv_panel)

        # -- Right: MPP Power & Tracked Voltage vs Time -------------------
        mpp_panel = QtWidgets.QWidget()
        mpp_layout = QtWidgets.QVBoxLayout(mpp_panel)
        mpp_layout.setContentsMargins(6, 8, 12, 8)
        mpp_layout.setSpacing(4)

        mpp_heading_row = TitledReadouts(_heading("MPP Power vs Time"), HEADING_H)
        mpp_heading_row.setFixedHeight(HEADING_H)

        # Live readouts beside the title.
        #
        # Channel and Start come first: they say what this MPP phase is doing
        # — which channel the JV phase picked as best, and the Vmpp it seeded
        # the tracker with — which the operator cannot otherwise tell in
        # combined mode, since the app chooses the channel rather than the
        # user. Both voltages are shown SIGNED, because Vmpp is signed and a
        # p-i-n cell legitimately tracks negative.
        #
        # Tracked is the one readout SPO had no use for: watching it pull
        # away from Start is how you tell a working tracker from a stuck one.
        #
        # Beside the title they fit on one line only in a ~1900 px window, so
        # ReadoutStrip folds them into aligned columns rather
        # than clipping them mid-word. When it folds, BOTH headings grow by
        # the same amount, so the two plots below keep the same height. In a
        # narrow window the readouts move under the title instead.
        self.combined_mpp_readouts = mpp_heading_row.strip
        self.combined_mpp_channel = QtWidgets.QLabel("—")
        self.combined_mpp_start = QtWidgets.QLabel("— mV")
        self.combined_mpp_tracked = QtWidgets.QLabel("— mV")
        self.combined_mpp_power = QtWidgets.QLabel("— mW")
        self.combined_mpp_drift = QtWidgets.QLabel("— %")
        self.combined_mpp_elapsed = QtWidgets.QLabel("— s")
        for caption, lbl in (("Channel", self.combined_mpp_channel),
                             ("Start", self.combined_mpp_start),
                             ("Tracked", self.combined_mpp_tracked),
                             ("Power", self.combined_mpp_power),
                             ("Drift", self.combined_mpp_drift),
                             ("Elapsed", self.combined_mpp_elapsed)):
            mpp_heading_row.add(caption, lbl)
        def _match_headings(height):
            jv_heading_row.setFixedHeight(height)
            mpp_heading_row.setFixedHeight(height)
        mpp_heading_row.heightChanged.connect(_match_headings)
        mpp_layout.addWidget(mpp_heading_row)

        self.combined_mpp_plot = pg.PlotWidget()
        self.combined_mpp_plot.setBackground('#ffffff')
        self.combined_mpp_plot.setLabel('bottom', 'Time', units='s')
        self.combined_mpp_plot.setLabel('left', 'Power', units='mW')
        self.combined_mpp_curve = self.combined_mpp_plot.plot(
            [], [], pen=pg.mkPen(color=MPP_POWER_COLOR, width=2)
        )
        # The tracked voltage on its own axis, exactly as the standalone MPP
        # view draws it. `release()` in closeEvent hands the ViewBox back —
        # see SecondYAxis for why that is not optional.
        self.combined_mpp_voltage_axis = SecondYAxis(
            self.combined_mpp_plot, "Tracked", units="V",
            color=MPP_VOLTAGE_COLOR)
        self.combined_mpp_voltage_curve = \
            self.combined_mpp_voltage_axis.add_item(pg.PlotCurveItem(
                pen=pg.mkPen(MPP_VOLTAGE_COLOR, width=2,
                             style=QtCore.Qt.DashLine)))
        mpp_layout.addWidget(self.combined_mpp_plot, stretch=1)
        h_splitter.addWidget(mpp_panel)

        # Identical axis geometry on both canvases.
        from solarjv_analyzer.gui.theme import style_plot
        style_plot(self.plot_widget.plot)
        style_plot(self.combined_mpp_plot.getPlotItem())

        h_splitter.setSizes([500, 500])  # force equal initial widths
        h_splitter.setStretchFactor(0, 1)
        h_splitter.setStretchFactor(1, 1)  # keep growth symmetric on resize

        # ---- Plot | Log switch, centred above the graphs -----------------
        # The graphs and the log occupy the same space rather than sharing it:
        # both want the full width, and an operator is reading one or the
        # other, never both.
        self.graph_tab_bar, tab_row = self._make_plot_log_switch(
            self.log_panel, self._on_graph_tab_changed)
        outer.addLayout(tab_row)

        self.graph_stack = QtWidgets.QStackedWidget()
        self.graph_stack.addWidget(h_splitter)        # page 0: the two plots
        self.graph_stack.addWidget(self.log_panel)    # page 1: live log
        outer.addWidget(self.graph_stack, stretch=2)

        # ---- Save button (centred, just above the results section) --------
        self.combined_save_button = QtWidgets.QPushButton("Save Both Plots as PNG")
        self.combined_save_button.setObjectName("SavePlotButton")
        self.combined_save_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.combined_save_button.setMaximumWidth(300)

        save_row = QtWidgets.QHBoxLayout()
        save_row.setContentsMargins(0, 8, 0, 4)
        save_row.addStretch()
        save_row.addWidget(self.combined_save_button)
        save_row.addStretch()
        self._combined_save_row = QtWidgets.QWidget()
        self._combined_save_row.setLayout(save_row)
        outer.addWidget(self._combined_save_row)

        # ---- Bottom section (Experiment Queue / Channel Analysis) ---------
        # Embed the SHARED bottom section (created once in _init_ui before
        # this method runs). Do NOT create a second instance here — see the
        # comment at the _create_bottom_section() call site.
        self._combined_outer_layout = outer
        outer.addWidget(self.bottom_section, stretch=1)
        return container

    def _on_address_edited(self, resource: str):
        """Apply a typed Keithley address for this session.

        Refused while anything is running: the address decides which VISA
        session `connect_keithley()` opens, and swapping it mid-sweep would
        leave the running worker talking to a handle the manager no longer
        owns.
        """
        from solarjv_analyzer.instruments import port_resolver

        busy = bool(getattr(self.controller, "is_busy", False)
                    or getattr(self.controller, "spo_running", False))
        if busy:
            QtWidgets.QMessageBox.information(
                self, "Measurement running",
                "The instrument address cannot be changed while a measurement "
                "is running. Stop the run and try again.")
            self._sync_address_tabs(port_resolver.active_keithley_resource())
            return

        resource = (resource or "").strip()
        if resource and not _looks_like_visa_resource(resource):
            QtWidgets.QMessageBox.warning(
                self, "Not a VISA resource",
                f"'{resource}' is not a VISA resource address.\n\n"
                "Expected something like ASRL3::INSTR, GPIB0::24::INSTR or "
                "USB0::0x05E6::0x2400::...::INSTR.")
            self._sync_address_tabs(port_resolver.active_keithley_resource())
            return

        applied = port_resolver.set_session_keithley_resource(resource)
        # Drop the current session so the next connect uses the new address.
        try:
            self.instrument_manager.disconnect_keithley()
            self.instrument_manager.connect_keithley(simulation=False)
            logger.info(f"Reconnected the Keithley at {applied}")
        except Exception as exc:
            logger.warning(f"Could not connect at {applied}: {exc}")
        self._sync_address_tabs(applied)
        self.update_instrument_lights()

    def _sync_address_tabs(self, resource: str):
        """Keep both Instrument tabs showing the address actually in force."""
        for tab in (self.instr_tab, self.combined_instr_tab):
            tab.set_address(resource)

    # -------------------------------------------------------------------------
    # Bypass MUX (issue 21): a cell wired straight to the Keithley
    # -------------------------------------------------------------------------

    def _install_bypass_mux(self):
        """Start switched off, and put a "Direct" card beside every channel card.

        Every channel card in the window - J-V, Combined, SPO, MPP, SPC -
        shares the title "Channel Selection", so one sweep finds them all.
        """
        from solarjv_analyzer.gui.widgets.direct_channel_card import (
            CHANNEL_CARD_TITLE, place_beside,
        )
        self._mux_release_thread = None
        self._confirming_bypass = False
        self._pending_mux_release = None
        self.instrument_manager.set_mux_bypass(False)
        self._direct_channel_cards = [
            (card, place_beside(card))
            for card in self.findChildren(QtWidgets.QGroupBox)
            if card.title() == CHANNEL_CARD_TITLE
        ]
        self._sync_bypass_tabs(False)

    def _bypass_change_refused(self) -> "tuple[str, str] | None":
        """(title, message) when Bypass MUX may not change now, else None.

        Stricter than switching view: a queued or paused J-V run has its
        procedures built already, each holding the MUX it will switch, so
        changing the wiring under it is refused too.
        """
        release = self._mux_release_thread
        if release is not None and release.isRunning():
            return ("Releasing the MUX",
                    "The MUX relays are still being switched off.\n\n"
                    "Try again in a few seconds.")
        blocked = self._run_blocking("changing Bypass MUX")
        if blocked:
            return blocked
        if (getattr(self.controller, "is_busy", False)
                or getattr(self.controller, "_combined_mode", False)):
            return ("Measurement queued",
                    "A measurement is queued, paused or running.\n\n"
                    "Let it finish, or abort it, before changing Bypass MUX.")
        return None

    _BYPASS_CONFIRM_TEXT = (
        "Measure a cell wired straight to the Keithley, with no MUX?\n\n"
        "Every MUX relay is being switched off now. Runs in every mode will "
        "measure that one cell, and its reports will say Direct instead of a "
        "channel number.\n\n"
        "Before measuring, disconnect the MUX board from the Keithley outputs, "
        "or a pixel can end up in parallel with the cell.\n\n"
        "This lasts until you switch it off, log out or restart.")

    def _on_bypass_mux_toggled(self, on: bool):
        """Apply Bypass MUX being switched on or off from either Instrument tab.

        Checked BEFORE anything changes: refused, both switches go back to the
        state in force and nothing else happens. Switching it on asks for
        confirmation, and the relays are already being switched off while the
        operator reads it (six relays take about 3 s); Cancel puts it back.
        """
        manager = self.instrument_manager
        refused = self._bypass_change_refused()
        if refused:
            QtWidgets.QMessageBox.information(self, *refused)
            self._sync_bypass_tabs(manager.mux_bypassed)
            return

        manager.set_mux_bypass(on)
        self._sync_bypass_tabs(on)
        if on:
            # The last release has finished (a running one refuses the change).
            if self._mux_release_thread is not None:
                self._mux_release_thread.deleteLater()
            thread = _MuxReleaseThread(manager, parent=self)
            thread.released.connect(self._on_mux_released)
            self._mux_release_thread = thread
            thread.start()
            self._confirming_bypass = True
            try:
                answer = QtWidgets.QMessageBox.question(
                    self, "Bypass MUX", self._BYPASS_CONFIRM_TEXT,
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
                    QtWidgets.QMessageBox.Cancel)
            finally:
                self._confirming_bypass = False
            if answer != QtWidgets.QMessageBox.Yes:
                # The MUX may already be released; the next run reconnects it.
                manager.set_mux_bypass(False)
                self._sync_bypass_tabs(False)
                logger.info("Bypass MUX cancelled - MUX channels in use.")
                self._report_mux_release()
                self.update_instrument_lights()
                return

        self._show_direct_channel_cards(on)
        logger.info("Bypass MUX %s.", "ON - measuring the cell wired to the "
                    "Keithley (Direct)" if on else "off - MUX channels in use")
        self._report_mux_release()
        self.update_instrument_lights()

    def _on_mux_released(self, failed: list, error: str):
        """Keep the release's outcome; report it unless a question is open."""
        self._pending_mux_release = (list(failed), error)
        if not getattr(self, "_confirming_bypass", False):
            self._report_mux_release()
        self.update_instrument_lights()

    def _report_mux_release(self):
        """Tell the operator if any relay may still be closed."""
        pending = getattr(self, "_pending_mux_release", None)
        self._pending_mux_release = None
        if not pending:
            return
        failed, error = pending
        if error or failed:
            what = (f"MUX channel(s) {', '.join(map(str, failed))} could not be "
                    "switched off" if failed else
                    f"The MUX could not be released ({error})")
            advice = ("Disconnect the MUX board from the Keithley before "
                      "measuring the directly wired cell."
                      if self.instrument_manager.mux_bypassed else
                      "The next run switches the MUX channels again; check "
                      "the MUX if this keeps happening.")
            QtWidgets.QMessageBox.warning(
                self, "MUX relays",
                f"{what}.\n\nA pixel may still be connected to the Keithley. "
                + advice)

    def _sync_bypass_tabs(self, on: bool):
        """Keep both Instrument tabs showing the bypass actually in force."""
        for tab in (self.instr_tab, self.combined_instr_tab):
            tab.set_bypass_mux(on)

    def _show_direct_channel_cards(self, on: bool):
        """Swap every channel card for its "Direct" card, or back."""
        for card, direct in self._direct_channel_cards:
            card.setVisible(not on)
            direct.setVisible(on)

    def _on_graph_tab_changed(self, index: int):
        """Swap the graph area between the plots (0) and the live log (1)."""
        self.graph_stack.setCurrentIndex(index)
        # "Save Both Plots as PNG" belongs to the plots, not the log.
        self._combined_save_row.setVisible(index == 0)
        if index == 1:
            self.log_panel.mark_seen()

    def _create_bottom_section(self):
        """Build the bottom dashboard: centred pill tab bar, persistent action
        bar, and a QStackedWidget that swaps between the experiment-queue
        browser and the channel-analysis matrix."""
        display_parameters = [
            "active_channel",
            "compliance_current",
            "delay_between_points",
            "device_area",
            "incident_power",
            "lateral_factor",
            "pre_sweep_delay",
            "sense_mode",
            "start_voltage",
            "step_size",
            "stop_voltage",
            "user_name"
        ]

        self.browser_widget = BrowserWidget(
            JVProcedure,
            display_parameters,
            JVProcedure.DATA_COLUMNS
        )

        # Hide BrowserWidget's built-in action buttons — the persistent
        # action bar handles Show / Hide / Clear / Open for both views.
        self.browser_widget.show_button.hide()
        self.browser_widget.hide_button.hide()
        self.browser_widget.clear_button.hide()
        self.browser_widget.open_button.hide()
        # Strip internal margins so the browser view sits flush against
        # the action bar — matching the zero-margin analysis panel.
        if self.browser_widget.layout():
            self.browser_widget.layout().setContentsMargins(0, 0, 0, 0)

        self.analysis_panel = AnalysisPanel(self)
        self.analysis_panel.curve_visibility_changed.connect(
            self.on_analysis_visibility_changed)

        # ---- Pill Tab Bar (centred via stylesheet) ---------------------------
        self.bottom_tab_bar = QtWidgets.QTabBar()
        self.bottom_tab_bar.setObjectName("BottomTabBar")
        self.bottom_tab_bar.setExpanding(False)
        self.bottom_tab_bar.setDrawBase(False)
        self.bottom_tab_bar.addTab("Experiment Queue")
        self.bottom_tab_bar.addTab("Channel Analysis")

        # ---- Persistent Action Bar -------------------------------------------
        from solarjv_analyzer.gui.style import SPACING_SM, SPACING_MD

        self.action_show_all = QtWidgets.QPushButton("Show all")
        self.action_hide_all = QtWidgets.QPushButton("Hide all")
        self.action_clear_all = QtWidgets.QPushButton("Clear all")
        self.action_open = QtWidgets.QPushButton("Open")

        for btn in (self.action_show_all, self.action_hide_all,
                     self.action_clear_all, self.action_open):
            btn.setCursor(QtCore.Qt.PointingHandCursor)

        # ---- Channel colour indicators (populated dynamically) ----------------
        self._channel_indicators = []  # list[QtWidgets.QLabel]
        self._channel_indicators_layout = QtWidgets.QHBoxLayout()
        self._channel_indicators_layout.setSpacing(SPACING_SM)
        self._channel_indicators_container = QtWidgets.QWidget()
        self._channel_indicators_container.setLayout(
            self._channel_indicators_layout
        )

        # ---- 3-section action bar for absolute centering ---------------------
        # Left section  (stretch 1) — action buttons, content pinned left
        left_section = QtWidgets.QHBoxLayout()
        left_section.setSpacing(SPACING_MD)
        left_section.addWidget(self.action_show_all)
        left_section.addWidget(self.action_hide_all)
        left_section.addWidget(self.action_clear_all)
        left_section.addStretch()

        # Centre section (stretch 0) — channel badges + architecture badge
        centre_section = QtWidgets.QHBoxLayout()
        centre_section.setSpacing(SPACING_SM)
        centre_section.addWidget(self._channel_indicators_container)

        self._architecture_badge = QtWidgets.QLabel("n-i-p")
        self._architecture_badge.setStyleSheet(
            "background-color: rgba(255,255,255,0.08);"
            " color: #94a3b8; border: 1px solid rgba(148,163,184,0.2);"
            " border-radius: 4px; padding: 2px 8px;"
            " font-size: 11px; font-weight: 600;"
        )
        self._architecture_badge.hide()
        centre_section.addWidget(self._architecture_badge)

        # Right section  (stretch 1) — Open button, content pinned right
        right_section = QtWidgets.QHBoxLayout()
        right_section.setSpacing(SPACING_MD)
        right_section.addStretch()
        right_section.addWidget(self.action_open)

        action_bar = QtWidgets.QHBoxLayout()
        action_bar.setContentsMargins(0, SPACING_SM, 0, SPACING_SM)
        action_bar.addLayout(left_section, stretch=1)
        action_bar.addLayout(centre_section, stretch=0)
        action_bar.addLayout(right_section, stretch=1)

        # ---- Content Stack (tab bar drives this) -----------------------------
        self.bottom_stack = QtWidgets.QStackedWidget()
        self.bottom_stack.addWidget(self.browser_widget)   # page 0
        self.bottom_stack.addWidget(self.analysis_panel)    # page 1

        self.bottom_tab_bar.currentChanged.connect(
            self.bottom_stack.setCurrentIndex
        )

        # ---- Wrap ------------------------------------------------------------
        from solarjv_analyzer.gui.style import SPACING_MD

        wrapper = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(wrapper)
        layout.setContentsMargins(SPACING_MD, 0, SPACING_MD, SPACING_MD)
        layout.setSpacing(0)
        layout.addWidget(self.bottom_tab_bar)
        layout.addLayout(action_bar)
        layout.addWidget(self.bottom_stack, 1)

        return wrapper

    def _create_file_panel(self):
        """Create the file output panel with directory from manager."""
        self.file_panel = FilePanel()

        self.dir_manager.set_mode("JV")
        self.dir_manager.set_username(self.username)

        # Set the directory to the full JV path
        main_dir = self.dir_manager.get_current_directory(create=True)
        self.file_panel.set_directory(main_dir)
        return self.file_panel

    # -------------------------------------------------------------------------
    # Logout
    # -------------------------------------------------------------------------

    def _confirm_logout(self):
        """Ask the user to confirm logout, then emit logged_out if accepted."""
        # Every run below is aborted AND joined before `logged_out`: logout
        # disconnects the Keithley at once, and closeEvent (which also joins)
        # runs only after that. Abort alone just sets a flag.
        if getattr(self.controller, 'spo_running', False):
            if not self._confirm_abort_spo(
                "An SPO measurement is currently running.\n\n"
                "Logging out will abort it and save the partial data. Continue?"
            ):
                return
            if not self._wait_for_run(
                    getattr(self.controller, '_spo_worker', None), 15.0):
                self._refuse_logout_still_stopping("The SPO hold")
                return

        if getattr(self.controller, 'mpp_running', False):
            if not self._confirm_abort_mpp(
                "An MPP measurement is currently running.\n\n"
                "Logging out will abort it and save the partial data. Continue?"
            ):
                return
            if not self._wait_for_run(
                    getattr(self.controller, '_mpp_worker', None), 15.0):
                self._refuse_logout_still_stopping("The MPP run")
                return

        spc = getattr(self.controller, 'spc', None)
        if spc is not None and spc.running:
            if not self._ask_yes_no(
                "SPC Running",
                "An SPC measurement is currently running.\n\n"
                "Logging out will abort it and save the partial data. Continue?"
            ):
                return
            spc.abort()
            # Abort only sets a flag. Logout disconnects the Keithley next,
            # so wait for the worker to leave its :READ? and switch the
            # output off first -- as closeEvent does, which runs too late.
            if spc.worker is not None and not spc.worker.wait(15000):
                self._refuse_logout_still_stopping("The SPC hold")
                return

        # Guard running JV queue or Quick JV.
        #
        # `is_busy` is True during an MPP phase as well, and the branch below
        # answers it with `manager.abort()` — which RAISES when no sweep is
        # running. During the tracking phase the queue is long since drained,
        # so logging out hit an unhandled exception in a Qt slot and the
        # logout simply did not happen.
        jv_busy = (
            getattr(self.controller, 'is_busy', False)
            and not getattr(self.controller, 'spo_running', False)
            and not getattr(self.controller, 'mpp_running', False)
            and not getattr(self.controller, 'spc_running', False)
        )
        # Every setpoint card can run a Quick JV (SPO, MPP and SPC), not
        # only SPO's: one missed here was disconnected mid-sweep.
        quick_jv_cards = self._running_quick_jv_cards()
        quick_jv_running = bool(quick_jv_cards)
        if jv_busy or quick_jv_running:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Measurement In Progress",
                "A measurement is currently running.\n\n"
                "Logging out will abort it and may result in partial or "
                "corrupted data. Continue?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return
            # Abort the running measurement before logout
            if jv_busy:
                # A paused queue has no sweep running, and Manager.abort()
                # raises then; a sweep already told to stop (an earlier
                # "Still Stopping") must not be aborted twice.
                sweep = getattr(self.controller.manager, '_worker', None)
                if sweep is not None and not sweep.should_stop():
                    try:
                        self.controller.manager.abort()
                    except Exception as exc:          # noqa: BLE001
                        logger.warning(f"J-V abort at logout failed: {exc}")
                # The sweep is one blocking :READ? that abort cannot cut
                # short (AUDIT C3), so it may take a while to end.
                if not self._wait_for_run(sweep, 30.0):
                    self._refuse_logout_still_stopping("The J-V sweep")
                    return
            # Join each sweep too: logout disconnects the Keithley next.
            for card in quick_jv_cards:
                worker = getattr(card, '_quick_jv_worker', None)
                if worker is not None:
                    worker.abort()
                    # A sweep is one blocking :READ? that abort cannot cut
                    # short (AUDIT C3): it may outlast the wait.
                    if not worker.wait(10000):
                        self._refuse_logout_still_stopping("The Quick JV sweep")
                        return

        reply = QtWidgets.QMessageBox.question(
            self,
            "Confirm Logout",
            "Are you sure you want to log out?\n\n"
            "This will disconnect instruments and return to the login screen.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No
        )
        if reply == QtWidgets.QMessageBox.Yes:
            self.logged_out.emit()

    @staticmethod
    def _wait_for_run(worker, timeout_s: float) -> bool:
        """Wait up to `timeout_s` for an aborted run's worker to end.

        True when it has ended, or there is none. A QThread (SPO, MPP) is
        waited on; pymeasure's J-V Worker is a plain thread, joined as one --
        its own join() returns at once once the stop flag is set.
        """
        if worker is None:
            return True
        if hasattr(worker, 'wait'):
            return bool(worker.wait(int(timeout_s * 1000)))
        threading.Thread.join(worker, timeout_s)
        return not worker.is_alive()

    def _refuse_logout_still_stopping(self, what: str):
        """A run asked to stop has not stopped yet: logging out now would
        close the Keithley under it, so don't."""
        logger.warning(f"Logout postponed: {what} is still stopping.")
        QtWidgets.QMessageBox.warning(
            self, "Still Stopping",
            f"{what} has been aborted but is still finishing its current "
            "reading.\n\nLog out again once it has stopped.")

    def _running_quick_jv_cards(self) -> list:
        """The setpoint cards (SPO, MPP, SPC) with a Quick JV running."""
        cards = []
        for tab_name in ('spo_param_tab', 'mpp_param_tab', 'spc_param_tab'):
            tab = getattr(self, tab_name, None)
            card = getattr(tab, 'vmpp_card', None) if tab is not None else None
            if card is not None and getattr(card, '_quick_jv_running', False):
                cards.append(card)
        return cards

    def closeEvent(self, event):
        """Handle window close (X button): safely abort any running
        measurement, turn off Keithley output, and disconnect instruments
        before the process exits."""
        logger.info("Window close requested - performing safety shutdown.")

        # Get this operator's results onto the store BEFORE anything is torn
        # down. The store folder is named after the signed-in user, so a file
        # left in staging would later be filed under whoever signs in next.
        # The operator can decline, in which case the close is cancelled.
        try:
            from solarjv_analyzer import store
            if not store.flush_before_exit(self):
                logger.info("Close cancelled - files still to be published.")
                event.ignore()
                return
        except Exception as exc:                      # noqa: BLE001
            logger.warning(f"Could not flush the store before closing: {exc}")

        # Hand the hand-made ViewBoxes back, now that the close is certain: a
        # child widget's closeEvent is not called when its parent closes, and
        # a ViewBox left in pyqtgraph's registry crashes the next window
        # build. This sits AFTER the flush check on purpose — `release()` is
        # one-way, so doing it above meant that an operator who declined to
        # publish kept the window but lost the tracked-voltage axis for the
        # rest of the session, with no error to explain it.
        if MPP_AVAILABLE and hasattr(self.mpp_widget, "release"):
            try:
                self.mpp_widget.release()
            except Exception as exc:                  # noqa: BLE001
                logger.debug(f"MPP plot release failed: {exc}")

        # The combined view owns a second one. It is NOT behind MPP_AVAILABLE:
        # the combined tab is part of the main window and is built whether or
        # not the optional mpp/ package is installed.
        try:
            self.combined_mpp_voltage_axis.release()
        except Exception as exc:                      # noqa: BLE001
            logger.debug(f"Combined MPP plot release failed: {exc}")

        # Stop feeding the log page first. A worker thread that logs during the
        # shutdown below would otherwise emit into a half-destroyed widget
        # ("wrapped C/C++ object ... has been deleted").
        for panel in self._log_panels():
            panel.detach()

        # Let the next window (relogin) build its plots against a clean
        # ViewBox registry rather than one full of this window's corpses.
        try:
            from solarjv_analyzer.gui.theme import forget_dead_viewboxes
            forget_dead_viewboxes()
        except Exception:
            pass

        # 1. Abort any running SPO — and JOIN the worker thread before
        # touching the instruments below. Without wait() the thread can still
        # be mid-:READ? when the VISA session is closed underneath it
        # ("QThread: Destroyed while thread is still running" crash).
        if getattr(self.controller, 'spo_running', False):
            logger.info("Aborting SPO run before close...")
            self.controller.abort_spo()
            spo_worker = getattr(self.controller, '_spo_worker', None)
            if spo_worker is not None:
                spo_worker.wait(15000)

        # 2. Abort any running JV queue
        if getattr(self.controller, 'is_busy', False):
            logger.info("Aborting JV queue before close...")
            try:
                self.controller.manager.abort()
            except Exception:
                pass

        # 1b. Abort any running MPP — same join, same reason as SPO above.
        # This was missing: only SPO was handled, so closing during a
        # tracking run left a QThread mid-:READ? while the VISA session was
        # torn down underneath it.
        if getattr(self.controller, 'mpp_running', False):
            logger.info("Aborting MPP run before close...")
            try:
                self.controller.abort_mpp()
            except Exception as exc:                  # noqa: BLE001
                logger.warning(f"MPP abort during close failed: {exc}")
            mpp_worker = getattr(self.controller, '_mpp_worker', None)
            if mpp_worker is not None:
                mpp_worker.wait(15000)

        # 1c. SPC: abort and join, for the same reason.
        spc = getattr(self.controller, 'spc', None)
        if spc is not None and spc.running:
            logger.info("Aborting SPC run before close...")
            spc.abort()
            if spc.worker is not None:
                spc.worker.wait(15000)

        # 3. Abort any running Quick JV — join it too (same teardown race).
        #
        # BOTH cards, not just SPO's. Once MPP got its own Hold Voltage card
        # there were two possible Quick JV workers and only one was being
        # stopped, so a sweep started from the MPP tab survived the close.
        # Reached through the card itself: both tabs own one, and that is
        # where the sweep state actually lives now.
        for tab_name in ('spo_param_tab', 'mpp_param_tab', 'spc_param_tab'):
            tab = getattr(self, tab_name, None)
            card = getattr(tab, 'vmpp_card', None) if tab is not None else None
            if card is None or not getattr(card, '_quick_jv_running', False):
                continue
            logger.info(f"Aborting Quick JV on {tab_name} before close...")
            worker = getattr(card, '_quick_jv_worker', None)
            if worker is not None:
                try:
                    worker.abort()
                    worker.wait(10000)
                except Exception as exc:              # noqa: BLE001
                    logger.warning(f"Quick JV abort failed: {exc}")

        # 3b. Stop the hardware monitor and join its worker — a QThread
        #     destroyed while still running takes the process with it.
        hardware_timer = getattr(self, '_hardware_timer', None)
        if hardware_timer is not None:
            hardware_timer.stop()
        hardware_thread = getattr(self, '_hardware_thread', None)
        if hardware_thread is not None and hardware_thread.isRunning():
            hardware_thread.wait(5000)
        # A Bypass MUX release still switching relays off: let it finish, so
        # the port is not closed under it (six relays take about 3 s).
        release = getattr(self, '_mux_release_thread', None)
        if release is not None and release.isRunning():
            release.wait(10000)

        # 4. Turn off Keithley output and disconnect instruments
        try:
            if self.instrument_manager.is_keithley_alive():
                self.instrument_manager.keithley.write(":OUTP OFF")
                self.instrument_manager.keithley.write(":ABOR")
        except Exception:
            pass
        try:
            self.instrument_manager.disconnect_keithley()
            self.instrument_manager.disconnect_mux()
        except Exception:
            pass

        # 5. End the session
        try:
            from solarjv_analyzer.auth.session import SessionManager
            SessionManager().end_session()
        except Exception:
            pass

        event.accept()

    # -------------------------------------------------------------------------
    # Sidebar Tab Switching (JV + SPO / Advanced)
    # -------------------------------------------------------------------------

    def _set_plot_widget_chrome_visible(self, visible: bool):
        """Show/hide the pymeasure PlotWidget's internal chrome (X/Y axis
        selector row, coordinates label, layout margins). Hidden in the
        combined view so the JV canvas has exactly the same chrome as the
        bare SPO canvas — this is what keeps the two side-by-side graphs
        the same size. Everything is restored for the Advanced view.

        The pymeasure PlotWidget has THREE layers of chrome that all must be
        collapsed for the canvas to truly match the bare SPO PlotWidget:
          1. the axis-selector row (columns_x/columns_y) — hiding its widgets
             leaves the row's 6px top/bottom margins behind (12px gap);
          2. the PlotFrame's QFrame border (StyledPanel/Sunken, 1px each
             side) — a 2px inset that no margin reset removes;
          3. the outer + frame layout margins.
        All three are captured once and zeroed in the combined view."""
        pw = self.plot_widget
        for attr in ("columns_x", "columns_y", "columns_x_label", "columns_y_label"):
            w = getattr(pw, attr, None)
            if w is not None:
                w.setVisible(visible)

        plot_frame = getattr(pw, "plot_frame", None)
        coords = getattr(plot_frame, "coordinates", None)
        if coords is not None:
            coords.setVisible(visible)

        # Capture the original geometry once so it can be restored later.
        if not hasattr(self, "_pw_orig_chrome"):
            self._pw_orig_chrome = {}
            for name, w in (("outer", pw), ("frame", plot_frame)):
                lay = w.layout() if w is not None else None
                if lay is not None:
                    self._pw_orig_chrome[name] = (lay.getContentsMargins(),
                                                  lay.spacing())
            # The selector row is the first item of the outer layout.
            outer_lay = pw.layout()
            selector = (outer_lay.itemAt(0).layout()
                        if outer_lay is not None and outer_lay.count()
                        else None)
            if selector is not None:
                self._pw_orig_chrome["selector_margins"] = selector.getContentsMargins()
            if plot_frame is not None:
                self._pw_orig_chrome["frame_shape"] = plot_frame.frameShape()
                self._pw_orig_chrome["frame_line_width"] = plot_frame.lineWidth()
                self._pw_orig_chrome["frame_mid_width"] = plot_frame.midLineWidth()

        for name, w in (("outer", pw), ("frame", plot_frame)):
            lay = w.layout() if w is not None else None
            if lay is None or name not in self._pw_orig_chrome:
                continue
            if visible:
                margins, spacing = self._pw_orig_chrome[name]
                lay.setContentsMargins(*margins)
                lay.setSpacing(spacing)
            else:
                lay.setContentsMargins(0, 0, 0, 0)
                lay.setSpacing(0)

        # Collapse the selector row's vertical margins and the frame border.
        outer_lay = pw.layout()
        selector = (outer_lay.itemAt(0).layout()
                    if outer_lay is not None and outer_lay.count()
                    else None)
        if selector is not None and "selector_margins" in self._pw_orig_chrome:
            if visible:
                selector.setContentsMargins(*self._pw_orig_chrome["selector_margins"])
            else:
                selector.setContentsMargins(0, 0, 0, 0)

        if plot_frame is not None and "frame_shape" in self._pw_orig_chrome:
            if visible:
                plot_frame.setFrameShape(self._pw_orig_chrome["frame_shape"])
                plot_frame.setLineWidth(self._pw_orig_chrome["frame_line_width"])
                plot_frame.setMidLineWidth(self._pw_orig_chrome["frame_mid_width"])
            else:
                plot_frame.setFrameShape(QtWidgets.QFrame.NoFrame)
                plot_frame.setLineWidth(0)
                plot_frame.setMidLineWidth(0)

    def _on_mode_tab_clicked(self, index: int):
        """The operator clicked JV + MPP (0) or Advanced (1).

        Refused while a measurement is running: the other tab hides that
        run's Abort button with the source on (AUDIT A6). Same rule as the
        Advanced drop-down. Code that switches tabs itself calls
        `_on_mode_button_click` directly.
        """
        current = self.sidebar_mode_tabs.currentIndex()
        if index != current:
            blocked = self._run_blocking("switching tabs")
            if blocked:
                QtWidgets.QMessageBox.warning(self, *blocked)
                # The button group has already moved the check; put it back.
                self._mode_btn_jvspo.setChecked(current == 0)
                self._mode_btn_adv.setChecked(current == 1)
                return
        self._on_mode_button_click(index)

    def _on_mode_button_click(self, index: int):
        """Called when JV+SPO (0) or Advanced (1) mode button is clicked.

        Swaps the sidebar content stack, main display, reparents the shared
        plot_widget, and toggles button checked states. Forces layout
        recalculation so the sidebar tightens to the new page's content."""
        self.sidebar_mode_tabs.setCurrentIndex(index)
        self._mode_btn_jvspo.setChecked(index == 0)
        self._mode_btn_adv.setChecked(index == 1)

        if index == 0:
            self._button_stack.setCurrentIndex(0)
            self._main_display_stack.setCurrentIndex(0)
            self._combined_jv_layout.insertWidget(1, self.plot_widget)
            self.plot_widget.show()
            self._set_plot_widget_chrome_visible(False)
            # Reparent the shared bottom section (queue browser + analysis
            # panel) into the combined view — same pattern as plot_widget.
            self._combined_outer_layout.addWidget(self.bottom_section, stretch=1)
            self.bottom_section.show()
            self.spo_display.hide()
            self._update_save_directory()
            self._set_file_panel_spo_mode(False)
            self._on_filename_changed(self.file_panel.filename_input.text())
        else:
            self._button_stack.setCurrentIndex(1)
            self._main_display_stack.setCurrentIndex(1)
            self._jv_plot_layout.addWidget(self.plot_widget)
            self.jv_graph_tab_bar.setCurrentIndex(0)
            self.jv_graph_stack.setCurrentIndex(0)
            self.plot_widget.show()
            self._set_plot_widget_chrome_visible(True)
            # Reparent the shared bottom section into the Advanced splitter.
            self.vertical_splitter.addWidget(self.bottom_section)
            self.vertical_splitter.setStretchFactor(
                self.vertical_splitter.indexOf(self.bottom_section), 1
            )
            self.bottom_section.show()
            # Restore whichever Advanced mode we were actually in.
            #
            # This used to ask "is JV checked? no? then SPO" -- a two-way
            # question written when there were two modes. With MPP added it
            # sent MPP here to SPO: re-entering the Advanced tab left the MPP
            # button lit while SPO's parameters, Start button, report button
            # and plot were the ones on screen. Ask the mode table instead,
            # so a fourth mode cannot reintroduce this.
            mode = self._active_mode
            if mode not in self.MODE_SPECS:
                mode = "jv"
            self._show_mode(mode)      # also puts the selector on `mode`

        # Force the entire sidebar to recalculate heights based on the
        # newly visible page. Without this, Qt keeps the old page's geometry.
        self._relayout_sidebar()
        # The visible run control just changed — repaint it so a
        # paused queue still shows Resume after switching view.
        if getattr(self, 'controller', None) is not None:
            self.controller._apply_run_control()

    def _relayout_sidebar(self):
        """Force the entire sidebar layout chain to recalculate heights
        after any inner page switch (mode, JV/SPO, or inner tab change).

        Walks up from every Tight*Widget, invalidating layouts so dead
        space is never left behind when switching to shorter content."""
        from_widgets = [self.sidebar_mode_tabs, self.params_stack,
                        self._button_stack, self._main_display_stack]
        for start in from_widgets:
            w = start
            while w is not None and not isinstance(w, QtWidgets.QScrollArea):
                w.updateGeometry()
                if w.layout():
                    w.layout().invalidate()
                w = w.parent()
        sa = self.findChild(QtWidgets.QScrollArea)
        if sa and sa.widget():
            sa.widget().updateGeometry()
            if sa.widget().layout():
                sa.widget().layout().invalidate()
                sa.widget().layout().activate()

    # -------------------------------------------------------------------------
    # Mode Switching (JV Sweep <-> SPO)
    # -------------------------------------------------------------------------

    def _ask_yes_no(self, title: str, message: str) -> bool:
        """A Yes/No question that defaults to No."""
        return QtWidgets.QMessageBox.question(
            self, title, message,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No
        ) == QtWidgets.QMessageBox.Yes

    def _confirm_abort_spo(self, message: str) -> bool:
        """Ask for confirmation, then abort the running SPO test if accepted."""
        if not self._ask_yes_no("SPO Running", message):
            return False
        self.controller.abort_spo()
        return True

    def _confirm_abort_mpp(self, message: str) -> bool:
        """Ask for confirmation, then abort the running MPP run if accepted.

        Routes through `abort_combined` when the tracker is the second phase
        of a combined run: that path waits for the worker and lets the finish
        handler write the report, where `abort_mpp` alone would leave the
        combined state set.
        """
        if not self._ask_yes_no("MPP Running", message):
            return False
        if getattr(self.controller, "_combined_mode", False):
            self.controller.abort_combined()
        else:
            self.controller.abort_mpp()
        return True

    def _jv_is_busy(self) -> bool:
        """True while a J-V sweep is actually RUNNING.

        Deliberately not "is_busy": a PAUSED queue also sets that flag, and
        blocking the mode toggle on it trapped the operator on whichever tab
        they aborted from — the very moment they most want to go somewhere
        else. Nothing is driving the instruments while paused, so switching
        view is safe; the run control repaints itself for the new view.
        """
        if (getattr(self.controller, 'spo_running', False)
                or getattr(self.controller, 'mpp_running', False)
                or getattr(self.controller, 'spc_running', False)):
            return False
        manager = getattr(self.controller, 'manager', None)
        try:
            return bool(manager is not None and manager.is_running())
        except Exception:                         # noqa: BLE001
            return bool(getattr(self.controller, 'is_busy', False))

    def _on_mode_selected(self, target: str):
        """The operator picked `target` in the mode selector.

        Per design: mode switching is simply BLOCKED (with a warning) while
        any measurement is running (SPO, MPP, a Quick JV, or a running J-V
        sweep). The switch is cancelled and the selector goes back to the
        mode we are still in.
        """
        if target not in self.MODE_SPECS or target == self._active_mode:
            self._sync_mode_selector()
            return

        blocked = self._run_blocking("switching modes")
        if blocked:
            QtWidgets.QMessageBox.warning(self, *blocked)
            self._sync_mode_selector()
            return

        self._show_mode(target)

    def refuse_if_running(self, action: str) -> bool:
        """Warn and return True while a measurement is running.

        For the views' own "Open ... Report" buttons, which would replace a
        live plot mid-run (AUDIT A11). Same rule as `_run_blocking`.
        """
        blocked = self._run_blocking(action)
        if blocked:
            QtWidgets.QMessageBox.warning(self, *blocked)
        return bool(blocked)

    def _run_blocking(self, action: str) -> "tuple[str, str] | None":
        """(title, message) for a measurement in progress, else None.

        Anything that changes what is on screen would hide that run's Abort
        button while the source is on, so it is refused while this returns a
        reason. `action` completes the message ("... before `action`.").
        """
        if getattr(self.controller, 'spo_running', False):
            return ("SPO Running",
                    "An SPO measurement is currently running.\n\n"
                    f"Please abort it before {action}.")
        other_run = self._non_jv_run_in_progress()
        if other_run:
            return (f"{other_run} Running",
                    f"{other_run} is currently running.\n\n"
                    f"Please wait for it to finish, or abort it, before {action}.")
        if self._jv_is_busy():
            return ("JV Measurement Active",
                    "A JV measurement is currently queued or running.\n\n"
                    f"Please wait for it to finish, or abort it, before {action}.")
        return None

    def _non_jv_run_in_progress(self) -> "str | None":
        """Name of a running MPP measurement or Quick JV, else None.

        Switching view hides the running mode's Abort button while the source
        is on, so these must block the switch like SPO and J-V do. A Quick JV
        is not a pymeasure sweep, so `_jv_is_busy` never sees it; it is found
        through the card that runs it, whichever mode that card belongs to.
        """
        if getattr(self.controller, 'mpp_running', False):
            return "MPP Tracking"
        if getattr(self.controller, 'spc_running', False):
            return "SPC"
        from solarjv_analyzer.gui.widgets.vmpp_card import VmppCard
        if any(getattr(card, '_quick_jv_running', False)
               for card in self.findChildren(VmppCard)):
            return "Quick JV"
        return None

    def _sync_mode_selector(self):
        """Put the selector on the mode we are actually in.

        Called after a refused switch, and by `_show_mode()` on every switch,
        so the selector can never name a mode other than the one on screen.
        """
        selector = getattr(self, "mode_selector", None)
        if selector is not None:
            selector.set_current_key(getattr(self, "_active_mode", "jv"))

    def _build_mode_specs(self):
        """The Advanced tab's modes, each owning its widgets exactly once."""
        self.MODE_SPECS = {
            "jv": ModeSpec(
                key="jv",
                widgets=(self.vertical_splitter, self.params_tab,
                         self.queue_button, self.abort_button),
                folder="JV",
                on_enter=self._enter_jv_mode,
            ),
        }
        if getattr(self, "mpp_display", None) is not None:
            self.MODE_SPECS["mpp"] = ModeSpec(
                key="mpp",
                widgets=(self.mpp_display, self.mpp_param_tab,
                         self.mpp_start_button, self.mpp_abort_button),
                folder="MPP",
                on_enter=self._enter_mpp_mode,
            )
        if getattr(self, "spo_display", None) is not None:
            self.MODE_SPECS["spo"] = ModeSpec(
                key="spo",
                widgets=(self.spo_display, self.spo_param_tab,
                         self.spo_start_button, self.spo_abort_button),
                folder="SPO",
                on_enter=self._enter_spo_mode,
            )
        self._active_mode = "jv"      # the selector starts on J-V Sweep

    def _show_mode(self, key: str):
        """Put the Advanced tab into `key`."""
        spec = self.MODE_SPECS.get(key)
        if spec is None:
            logger.warning(f"Unknown Advanced mode {key!r}; staying put.")
            return

        # Hide first, then show: a widget two modes shared would otherwise be
        # hidden again right after being shown.
        for other in self.MODE_SPECS.values():
            if other.key == key:
                continue
            for widget in other.widgets:
                widget.hide()
        for widget in spec.widgets:
            widget.show()

        self._active_mode = key
        self._sync_mode_selector()
        if spec.on_enter is not None:
            spec.on_enter()
        self._relayout_sidebar()
        # The visible run control just changed — repaint it so a paused queue
        # still shows Resume after switching view.
        if getattr(self, 'controller', None) is not None:
            self.controller._apply_run_control()

    def _enter_jv_mode(self):
        self._set_file_panel_spo_mode(False)
        self._update_save_directory()
        self._on_filename_changed(self.file_panel.filename_input.text())

    def _enter_mpp_mode(self):
        # Show the plot, whichever page was left selected — the same thing
        # Advanced/JV does on entry.
        self.mpp_graph_tab_bar.setCurrentIndex(0)
        self.mpp_graph_stack.setCurrentIndex(0)
        self._update_mpp_save_directory()
        self._set_file_panel_spo_mode(True)
        if MPP_AVAILABLE:
            self.mpp_widget.set_mode_mpp()
            self.mpp_widget.set_filename(self.file_panel.filename_input.text())

    def _enter_spo_mode(self):
        self._update_spo_save_directory()
        self._set_file_panel_spo_mode(True)
        self.spo_widget.set_mode_spo()
        self.spo_widget.set_filename(self.file_panel.filename_input.text())

    def _show_spo_mode(self):
        """Show the SPO view. Kept: the controller calls this by name."""
        self._show_mode("spo")

    def _show_jv_mode(self):
        """Show the JV plot/browser/analysis views."""
        self._show_mode("jv")

    def _set_file_panel_spo_mode(self, spo_mode: bool):
        """Adapt the File Panel for SPO mode: only the single-file checkbox
        is JV-specific and gets locked.  The filename prefix stays editable
        in both modes so validation remains active."""
        self.file_panel.single_file_checkbox.setEnabled(not spo_mode)

    def _on_mpp_start_voltage_ready(self, ready: bool):
        """Enable Start MPP only when filename + start voltage are set and idle."""
        running = getattr(self.controller, 'mpp_running', False)
        self.mpp_start_button.setEnabled(
            self._filename_valid and ready and not running)
        self.mpp_start_button.style().unpolish(self.mpp_start_button)
        self.mpp_start_button.style().polish(self.mpp_start_button)

    def _on_spo_vmpp_ready(self, ready: bool):
        """Enable Start SPO only when filename + Vmpp are ready and SPO is idle."""
        spo_running = getattr(self.controller, 'spo_running', False)
        self.spo_start_button.setEnabled(
            self._filename_valid and ready and not spo_running
        )
        self.spo_start_button.style().unpolish(self.spo_start_button)
        self.spo_start_button.style().polish(self.spo_start_button)

    def _on_filename_changed(self, _text: str) -> None:
        """Enable / disable execution buttons based on filename validity."""
        self._filename_valid = self.file_panel.has_valid_filename()
        self.file_panel.filename_hint.setVisible(not self._filename_valid)

        # Only enable run buttons when idle — a valid filename during a
        # running measurement must not re-enable buttons mid-run.
        busy = (
            getattr(self.controller, 'is_busy', False)
            or getattr(self.controller, 'spo_running', False)
        )
        self.queue_button.setEnabled(self._filename_valid and not busy)
        # MPP_AVAILABLE is part of the gate, not just a modal at click time:
        # the combined tab is the landing view, and the convention here (see
        # the MPP and SPO mode buttons) is that a control for a module that
        # is not installed is disabled and says why.
        self.combined_run_button.setEnabled(
            self._filename_valid and not busy and MPP_AVAILABLE)
        if not MPP_AVAILABLE:
            self.combined_run_button.setToolTip("MPP module is not installed.")

        # Re-evaluate every mode's own start button.
        #
        # Each one is gated on BOTH a filename and its own voltage, and only
        # the voltage half announces itself with a signal. So a filename
        # typed after the voltage was set has to re-ask here, or the button
        # stays disabled until something touches the voltage again.
        #
        # MPP was missing from this list: running Quick JV first and naming
        # the file second left Start MPP dead until the sweep was re-run.
        if hasattr(self, 'spo_widget') and hasattr(self.spo_widget, 'has_valid_hold_voltage'):
            self._on_spo_vmpp_ready(self.spo_widget.has_valid_hold_voltage())
        if (hasattr(self, 'mpp_param_tab')
                and hasattr(self.mpp_param_tab, 'has_valid_start_voltage')):
            self._on_mpp_start_voltage_ready(
                self.mpp_param_tab.has_valid_start_voltage())

        spc = getattr(getattr(self, 'controller', None), 'spc', None)
        if spc is not None:
            spc.refresh_start()       # repaints its own button

        # Force Qt to repaint buttons so :disabled / :enabled CSS takes effect
        buttons = [self.queue_button, self.spo_start_button,
                   self.combined_run_button]
        if hasattr(self, 'mpp_start_button'):
            buttons.append(self.mpp_start_button)
        for btn in buttons:
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # -------------------------------------------------------------------------
    # Signal Connections
    # -------------------------------------------------------------------------

    def connect_signals(self):
        """Connect UI signals to controller methods."""
        self.queue_button.clicked.connect(self.controller.queue_experiment)
        self.abort_button.clicked.connect(self.controller.abort_experiment)
        self.save_plot_button.clicked.connect(self.save_plot)

        # Combined-mode buttons
        self.combined_run_button.clicked.connect(self.controller.start_combined_run)
        self.combined_abort_button.clicked.connect(self.controller.abort_combined)

        # Manual VISA-address override (both Instrument tabs share one target).
        for tab in (self.instr_tab, self.combined_instr_tab):
            tab.address_edited.connect(self._on_address_edited)
            tab.bypass_mux_toggled.connect(self._on_bypass_mux_toggled)
        self.combined_save_button.clicked.connect(self._save_combined_plots)

        # Mode switching is handled by _on_mode_button_click (wired to L1 buttons)
        self.browser_widget.show_button.clicked.connect(self.show_experiments)
        self.browser_widget.hide_button.clicked.connect(self.hide_experiments)
        self.browser_widget.clear_button.clicked.connect(self.clear_experiments)
        self.browser_widget.open_button.clicked.connect(self.open_experiment)
        self.browser_widget.browser.itemChanged.connect(self.browser_item_changed)
        self.browser_widget.browser.itemSelectionChanged.connect(
            self.controller.on_browser_selection_changed
        )

        # Persistent action bar (visible in both Experiment Queue and
        # Channel Analysis views)
        self.action_show_all.clicked.connect(self.show_experiments)
        self.action_hide_all.clicked.connect(self.hide_experiments)
        self.action_clear_all.clicked.connect(self.clear_experiments)
        self.action_open.clicked.connect(self.open_experiment)

        # SPO mode toggle and Start/Abort buttons
        self._build_mode_specs()
        self.mode_selector.mode_requested.connect(self._on_mode_selected)
        if MPP_AVAILABLE:
            self.mpp_start_button.clicked.connect(self.controller.start_mpp)
            self.mpp_abort_button.clicked.connect(self.controller.abort_mpp)
            self.mpp_param_tab.start_voltage_ready.connect(
                self._on_mpp_start_voltage_ready)
        if SPO_AVAILABLE:
            self.spo_start_button.clicked.connect(self.controller.start_spo)
            self.spo_abort_button.clicked.connect(self.controller.abort_spo)
            self.spo_widget.vmpp_ready.connect(self._on_spo_vmpp_ready)
        if SPC_AVAILABLE:
            spc_install.install(self)

    def _connect_nplc_preview_signals(self):
        """Connect parameter signals for NPLC preview calculation."""
        # JV parameter tab
        self.params_tab.sweep_rate.textChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.sweep_rate_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.start_voltage.textChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.start_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.stop_voltage.textChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.stop_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.step_size.textChanged.connect(self._update_nplc_from_sweep_rate)
        self.params_tab.step_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)

        # Combined tab (embedded ParameterTab)
        ct = self.combined_tab
        ct.sweep_rate.textChanged.connect(self._update_nplc_from_sweep_rate)
        ct.sweep_rate_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)
        ct.start_voltage.textChanged.connect(self._update_nplc_from_sweep_rate)
        ct.start_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)
        ct.stop_voltage.textChanged.connect(self._update_nplc_from_sweep_rate)
        ct.stop_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)
        ct.step_size.textChanged.connect(self._update_nplc_from_sweep_rate)
        ct.step_unit.currentTextChanged.connect(self._update_nplc_from_sweep_rate)

    # -------------------------------------------------------------------------
    # Logging Configuration
    # -------------------------------------------------------------------------

    def _setup_logging(self):
        """Route logging messages to the LogWidget."""
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)

        logging.root.setLevel(logging.INFO)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.WARNING)
        console_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logging.root.addHandler(console_handler)

        # Every view's log page. They share one handler on the root logger
        # (log_panel.install_root_handler) and one history, so whichever view
        # the operator is in shows the same stream from the same moment.
        for panel in self._log_panels():
            panel.attach_to_root()
        logger.info("Log routing configured")

    def toggle_debug_logging(self, enabled: bool):
        """Enable or disable debug logging to the Log tab."""
        if enabled:
            logging.root.setLevel(logging.DEBUG)
            logging.getLogger('pyvisa').setLevel(logging.DEBUG)
            logger.info("Debug logging enabled")
        else:
            logging.root.setLevel(logging.INFO)
            logging.getLogger('pyvisa').setLevel(logging.WARNING)
            logger.info("Debug logging disabled")

    # -------------------------------------------------------------------------
    # NPLC Preview
    # -------------------------------------------------------------------------

    def _update_nplc_from_sweep_rate(self):
        """Calculate NPLC from sweep rate and update instrument tab preview.
        Reads from the active JV parameter source (combined tab or advanced tab)."""
        # Determine which parameter source is active
        if self.sidebar_mode_tabs.currentIndex() == 0:
            pt = self.combined_tab  # reads via CombinedTab properties
        else:
            pt = self.params_tab

        try:
            start_v = float(pt.start_voltage.text() or "0")
            if pt.start_unit.currentText() == "mV":
                start_v /= 1000.0

            stop_v = float(pt.stop_voltage.text() or "0")
            if pt.stop_unit.currentText() == "mV":
                stop_v /= 1000.0

            step_v = float(pt.step_size.text() or "0.01")
            if pt.step_unit.currentText() == "mV":
                step_v /= 1000.0
            step_v = abs(step_v)

            sweep_rate = float(pt.sweep_rate.text() or "0.1")
            if pt.sweep_rate_unit.currentText() == "mV/s":
                sweep_rate /= 1000.0

            if sweep_rate > 0 and step_v > 0 and abs(stop_v - start_v) > 0:
                total_points = int(abs(stop_v - start_v) / step_v) + 1
                total_time = abs(stop_v - start_v) / sweep_rate
                time_per_point = total_time / total_points

                nplc = time_per_point * 50
                nplc = max(0.01, min(10.0, nplc))

                # Both the combined view (default) and the advanced view
                # instantiate their OWN InstrumentTab. Update them together,
                # or the combined-view NPLC readout stays on its "1.0"
                # placeholder forever (the user sees "1" every time).
                self.instr_tab.update_nplc(nplc)
                self.combined_instr_tab.update_nplc(nplc)
        except Exception:
            pass

    # -------------------------------------------------------------------------
    # File and Directory Management
    # -------------------------------------------------------------------------

    def _update_save_directory(self):
        """Update save directory using directory manager."""
        main_dir = self.dir_manager.get_current_directory(create=True)
        self.file_panel.set_directory(main_dir)
        self._pin_folder_buttons("JV")

    def _update_mpp_save_directory(self):
        """Show the MPP output folder in the file panel while MPP is active."""
        previous_mode = self.dir_manager.mode
        try:
            self.dir_manager.set_mode("MPP")
            mpp_dir = self.dir_manager.get_current_directory(create=False)
        finally:
            # ALWAYS restore: the directory manager is a process-wide
            # singleton, and leaving it on MPP files every later J-V run there.
            self.dir_manager.set_mode(previous_mode)
        self.file_panel.set_directory(mpp_dir)
        self._pin_folder_buttons("MPP")

    def _update_spo_save_directory(self):
        """Show the SPO output directory in the file panel while SPO mode
        is active. The directory manager mode is restored to "JV"
        immediately afterward by the shared singleton's own bookkeeping in
        SpoProcedure, so we just need to reflect the right path here."""
        previous_mode = self.dir_manager.mode
        try:
            self.dir_manager.set_mode("SPO")
            spo_dir = self.dir_manager.get_current_directory(create=False)
        finally:
            # ALWAYS restore the process-wide singleton's mode, even if the
            # directory lookup raises (e.g. unreachable network base dir).
            self.dir_manager.set_mode(previous_mode)
        self.file_panel.set_directory(spo_dir)
        self._pin_folder_buttons("SPO")

    def _pin_folder_buttons(self, mode: str) -> None:
        """Point Open Folder and Browse at `mode`'s folder, for good.

        The directory manager is a process-wide singleton, so every lookup
        has to put its mode back afterwards -- otherwise a later J-V run
        files itself under MPP. That restore is exactly why handing the file
        panel a plain `dir_manager.store_destination` reference sends the
        operator to the JV folder while they are looking at MPP: by the time
        they click the button, the mode is back to JV.

        These close over the mode instead, so they are right whenever they
        are called. SPO had this for Open Folder but not for Browse, and MPP
        had it for neither -- hence one helper for all three modes.
        """
        def pinned(call):
            def run():
                previous = self.dir_manager.mode
                try:
                    self.dir_manager.set_mode(mode)
                    return call()
                finally:
                    self.dir_manager.set_mode(previous)
            return run

        self.file_panel.store_destination_getter = pinned(
            self.dir_manager.store_destination)
        self.file_panel.dialog_start_dir_getter = pinned(
            self.dir_manager.dialog_start_dir)

    def _spo_store_destination(self) -> str:
        """The SPO folder on the store, regardless of the singleton's mode.

        Kept because other code may reference it by name.
        """
        previous_mode = self.dir_manager.mode
        try:
            self.dir_manager.set_mode("SPO")
            return self.dir_manager.store_destination()
        finally:
            self.dir_manager.set_mode(previous_mode)

    # -------------------------------------------------------------------------
    # Instrument Status
    # -------------------------------------------------------------------------

    def update_channel_indicators(self, channels):
        """Rebuild the coloured channel badges in the persistent action bar."""
        from solarjv_analyzer.gui.widgets.analysis_panel import AnalysisPanel

        # Remove old indicators
        for lbl in self._channel_indicators:
            self._channel_indicators_layout.removeWidget(lbl)
            lbl.deleteLater()
        self._channel_indicators.clear()

        # Create fresh badges for each loaded channel
        for ch in sorted(channels):
            hex_colour = AnalysisPanel.CHANNEL_COLORS.get(
                ch, AnalysisPanel.CHANNEL_COLOR_FALLBACK)
            lbl = QtWidgets.QLabel(f" Ch {ch} ")
            lbl.setStyleSheet(
                f"background-color: {hex_colour};"
                f" color: white;"
                f" border-radius: 4px;"
                f" padding: 2px 6px;"
                f" font-size: 11px;"
                f" font-weight: bold;"
            )
            self._channel_indicators_layout.addWidget(lbl)
            self._channel_indicators.append(lbl)

    def update_architecture_badge(self, architecture: str) -> None:
        """Show / update the architecture badge in the action bar."""
        if architecture:
            self._architecture_badge.setText(architecture)
            self._architecture_badge.show()
        else:
            self._architecture_badge.hide()

    def update_instrument_lights(self, status: dict = None):
        """Update status indicator colors based on connection state.

        Reports whether the INSTRUMENT IS THERE — that is, whether its USB
        adapter is still enumerated by Windows — not whether the application
        currently holds a session open on it.

        The distinction matters at the end of a run. `_finalize_run()` closes
        the VISA session to free the port, so a light driven by session
        liveness went dark the moment a sweep finished, with the cable still
        plugged in and the instrument still perfectly reachable. To the
        operator that reads as "the Keithley just disconnected", which is both
        alarming and false. Whether a session happens to be open is the
        application's own bookkeeping and no business of the status light.

        `keithley_present` / `mux_present` come from enumerating the serial
        ports — a pure read, safe mid-sweep. The liveness check remains only
        as a fallback for a direct call made before the monitor has ever run.
        """
        if status is None:
            status = getattr(self, '_hardware_status', None)
        if status:
            k_connected = status.get(
                'keithley_present',
                status.get('keithley_connected',
                           self.instrument_manager.is_keithley_alive()))
            m_connected = status.get(
                'mux_present',
                status.get('mux_connected',
                           self.instrument_manager.is_mux_alive()))
        else:
            k_connected = self.instrument_manager.is_keithley_alive()
            m_connected = self.instrument_manager.is_mux_alive()

        k_color = '#10b981' if k_connected else '#ef4444' # Updated to modern success/danger hex colors
        m_color = '#10b981' if m_connected else '#ef4444'
        m_text = "Connected" if m_connected else "Not connected"
        # Bypassed is neither: the MUX is deliberately out of use. Green
        # would claim a connection and red an error, so it is grey.
        if getattr(self.instrument_manager, "mux_bypassed", False) is True:
            from solarjv_analyzer.gui.theme import tokens
            m_color, m_text = tokens.OUTLINE_VARIANT, "Bypassed"

        self.keithley_light.setStyleSheet(f"border-radius:6px; background:{k_color};")
        self.mux_light.setStyleSheet(f"border-radius:6px; background:{m_color};")

        # The colour is the message. The tooltip only spells it out in words,
        # for anyone who cannot rely on red-versus-green.
        self.keithley_light.setToolTip(
            "Keithley: " + ("Connected" if k_connected else "Not connected"))
        self.mux_light.setToolTip("MUX: " + m_text)

    # -------------------------------------------------------------------------
    # Live hardware status
    # -------------------------------------------------------------------------
    HARDWARE_POLL_MS = 3000

    def start_hardware_monitor(self):
        """Keep the status lights telling the truth, continuously.

        The lights answer one question — is each instrument connected and
        usable *right now* — and the operator must be able to trust them before
        pressing anything. Previously they reported the application's own
        laziness: the calibration gate is Keithley-only by design and every
        `connect_mux()` call happened at run start, so the MUX light sat red
        with the hardware plugged in and working, then turned green the moment
        a run began. That is precisely backwards — by then it is too late to be
        useful.

        So: poll. Each tick enumerates the serial ports (a pure read), opens
        the MUX if its adapter is present but not yet open, and repaints the
        lights. A disappearing adapter turns the light red on its own, which
        neither `is_open` nor a VISA session handle would ever tell us.
        """
        if getattr(self, '_hardware_timer', None) is not None:
            return
        self._hardware_timer = QtCore.QTimer(self)
        self._hardware_timer.setInterval(self.HARDWARE_POLL_MS)
        self._hardware_timer.timeout.connect(self.check_hardware_status)
        self._hardware_timer.start()
        self.check_hardware_status()

    def check_hardware_status(self):
        """Run one status check on a worker thread."""
        existing = getattr(self, '_hardware_thread', None)
        if existing is not None and existing.isRunning():
            return
        self._hardware_thread = _HardwareCheckThread(
            self.instrument_manager, may_connect=not self._measurement_running(), parent=self
        )
        self._hardware_thread.checked.connect(self._on_hardware_checked)
        self._hardware_thread.start()

    def _measurement_running(self) -> bool:
        """True while anything is driving the instruments.

        The monitor must never open, close or probe an instrument mid-sweep —
        it only looks. Erring towards "busy" on an unexpected controller state
        is the safe direction.
        """
        controller = getattr(self, 'controller', None)
        if controller is None:
            return False
        try:
            return bool(
                getattr(controller, 'is_busy', False)
                or getattr(controller, 'spo_running', False)
                or getattr(controller, '_combined_mode', False)
            )
        except Exception:
            return True

    def _on_hardware_checked(self, status: dict):
        """Repaint the lights, and record any change of state in the log.

        The operator gets a colour. Everything needed to diagnose a red dot —
        which port, which adapter, why the open failed — goes to the session
        log instead of onto the screen, and only when the state actually
        changes: at one check every few seconds, logging every tick would bury
        the run's own messages.
        """
        self._hardware_status = status
        bypassed = getattr(self.instrument_manager, "mux_bypassed", False) is True
        state = (bool(status.get('keithley_connected')),
                 bool(status.get('mux_connected')), bypassed)
        if state != getattr(self, '_last_hardware_state', None):
            self._last_hardware_state = state
            keithley_ok, mux_ok, _ = state
            logger.info(
                "Hardware status - Keithley: %s (%s%s); MUX: %s (%s%s)%s",
                "connected" if keithley_ok else "NOT connected",
                status.get('keithley_port', '?'),
                f", {status['keithley_description']}" if status.get('keithley_description') else "",
                "bypassed" if bypassed else
                "connected" if mux_ok else "NOT connected",
                status.get('mux_port', '?'),
                f", {status['mux_description']}" if status.get('mux_description') else "",
                f" - {status['mux_error']}" if status.get('mux_error') else "",
            )
        self.update_instrument_lights(status)

    # Kept for the startup call in main.py and for anything that wants an
    # immediate check rather than waiting for the next tick.
    def ensure_mux_connected(self):
        """Start the live status monitor (and check once, straight away)."""
        self.start_hardware_monitor()

    # -------------------------------------------------------------------------
    # Browser and Experiment Management
    # -------------------------------------------------------------------------

    def show_experiments(self):
        """Tick every curve on, leaving the Channel Analysis table in place."""
        self._set_all_experiments_visible(True)

    def hide_experiments(self):
        """Untick every curve, leaving the Channel Analysis table in place.

        These buttons are about what is PLOTTED, not about the table. Hiding
        the analysis panel outright took the metrics away too, so the operator
        lost the numbers they were reading and had no checkbox left to switch
        a single channel back on. Clearing the ticks is what "hide all" should
        mean, and it leaves the way back visible.
        """
        self._set_all_experiments_visible(False)

    def _set_all_experiments_visible(self, visible: bool) -> None:
        """Set every browser tick, which cascades to the curves and the table.

        `browser_item_changed` is connected to the browser's itemChanged, so
        each write here toggles that experiment's curves and mirrors the state
        onto the matching Channel Analysis row — one path, no second
        implementation to drift.
        """
        state = QtCore.Qt.Checked if visible else QtCore.Qt.Unchecked
        root = self.browser_widget.browser.invisibleRootItem()
        for index in range(root.childCount()):
            root.child(index).setCheckState(0, state)
        # The table itself always stays on screen.
        self.analysis_panel.show()

    def clear_experiments(self):
        """Clear all experiments from the browser and analysis panel."""
        self.controller.clear_experiments()
        self.analysis_panel.clear_all()

    def open_experiment(self):
        """Open saved result files.

        Refused while a measurement is running: a report is shown by
        switching to its view, which hides the running mode's Abort button
        (as in AUDIT A6), and loading clears the J-V queue first.
        """
        blocked = self._run_blocking("opening files")
        if blocked:
            QtWidgets.QMessageBox.warning(self, *blocked)
            return
        main_dir = self.dir_manager.dialog_start_dir()

        dialog = QtWidgets.QFileDialog(self, "Open Results File", main_dir)
        dialog.setFileMode(QtWidgets.QFileDialog.ExistingFiles)
        dialog.setNameFilter("CSV Files (*.csv);;All Files (*)")
        if dialog.exec_():
            files = dialog.selectedFiles()
            self.controller.load_files(files)

    def browser_item_changed(self, item, column):
        """Show or hide curve when browser item checkbox toggled."""
        if column == 0:
            experiment = self.controller.manager.experiments.with_browser_item(item)
            if experiment:
                visible = item.checkState(0) != QtCore.Qt.Unchecked
                self._set_experiment_curves_visible(experiment, visible)
                # Keep the analysis panel's tick in step, so the two controls
                # never disagree about what is on screen.
                procedure = getattr(experiment, "procedure", None)
                panel = getattr(self, "analysis_panel", None)
                if procedure is not None and panel is not None:
                    try:
                        panel.set_curve_visible(
                            int(procedure.active_channel),
                            getattr(procedure, "sweep_direction", "Forward"),
                            visible,
                        )
                    except (TypeError, ValueError):
                        pass

    @staticmethod
    def _set_experiment_curves_visible(experiment, visible: bool) -> None:
        """Add or remove every curve of `experiment` from its plot widget."""
        for curve in experiment.curve_list:
            try:
                if visible:
                    curve.wdg.load(curve)
                else:
                    curve.wdg.remove(curve)
            except Exception as exc:                  # noqa: BLE001
                logger.debug(f"Could not toggle a curve: {exc}")

    def active_run_controls(self):
        """The start/run button pair that is ACTUALLY ON SCREEN right now.

        Three views, three pairs, one button stack. `_set_run_control()` used
        to write to `self.abort_button` unconditionally — but that widget lives
        on the Advanced page, so in the JV+SPO view the controller was
        relabelling a button nobody could see. That is why aborting mid-queue
        from the combined tab never showed Resume: the state was right, the
        paint went to the wrong widget.

        Returns:
            (start_button, run_button) — either may be None if the view has no
            such control.
        """
        if self.in_combined_view():
            return self.combined_run_button, self.combined_abort_button
        # Advanced: the JV pair and the SPO pair swap by visibility.
        if self._active_mode == "spo":
            return self.spo_start_button, self.spo_abort_button
        if self._active_mode == "spc":
            return self.spc_start_button, self.spc_abort_button
        return self.queue_button, self.abort_button

    def in_combined_view(self) -> bool:
        """True when the JV+MPP (side-by-side) tab is the one on screen."""
        try:
            return self.sidebar_mode_tabs.currentIndex() == 0
        except Exception:
            return False

    def _show_combined_report_chips(self, metrics, times, start_v, tracked_text):
        """Fill the combined tab's chips from a loaded SPO or MPP report."""
        channel = metrics.get("channel")
        self.combined_mpp_channel.setText(
            str(int(channel)) if isinstance(channel, (int, float))
            else channel if isinstance(channel, str) and channel else "—")
        self.combined_mpp_start.setText(_signed_mv(start_v))
        self.combined_mpp_tracked.setText(tracked_text)
        self.combined_mpp_power.setText(
            f"{metrics.get('mean_power_mw', 0.0):.2f} mW")
        self.combined_mpp_drift.setText(
            f"{metrics.get('drift_percent', 0.0):+.2f} %")
        self.combined_mpp_elapsed.setText(f"{times[-1]:.1f} s")

    def load_spo_report_into_combined(self, path: str) -> bool:
        """Draw a saved SPO report on the combined tab's panel.

        Kept after the tab switched to MPP: combined runs wrote SPO reports
        until this release, and opening one should still show something
        rather than falling through to the J-V parser and failing twice.

        Only the power trace is drawn — an SPO hold has no tracked voltage —
        and the Tracked chip says so. Note the units: `SpoWidget.parse_report`
        returns W where this canvas is mW.
        """
        if not SPO_AVAILABLE:
            return False
        from solarjv_analyzer.spo.spo_widget import SpoWidget

        try:
            times, powers_w, metrics = SpoWidget.parse_report(path)
        except (OSError, ValueError) as exc:
            logger.debug(f"Not a loadable SPO report ({path}): {exc}")
            return False

        self.combined_mpp_curve.setData(times, [p * 1000.0 for p in powers_w])
        self.combined_mpp_voltage_curve.setData([], [])
        self.combined_mpp_plot.autoRange()

        self._show_combined_report_chips(
            metrics, times, metrics.get("hold_voltage_v"),
            tracked_text="held")                        # SPO does not track

        logger.info(f"Loaded SPO report into the combined view: {path}")
        return True

    def load_mpp_report_into_combined(self, path: str) -> bool:
        """Draw a saved MPP report on the JV+MPP tab's own MPP panel.

        The combined tab has its own canvas and its own metric chips, separate
        from the Advanced MPP view. Opening a file from here should fill THAT
        panel — throwing the operator over to Advanced would move them away
        from the tab they were working in.

        Units line up without conversion here: this canvas is labelled mW,
        and `parse_report` already returns mW, sign-corrected to generated
        power. (The SPO loader this replaced DID have to scale, because
        SpoWidget.parse_report returns W — worth knowing if the two are ever
        read side by side.)
        """
        if not MPP_AVAILABLE:
            return False
        from solarjv_analyzer.mpp.mpp_widget import MppWidget

        try:
            times, powers_mw, voltages, metrics = MppWidget.parse_report(path)
        except (OSError, ValueError) as exc:
            logger.debug(f"Not a loadable MPP report ({path}): {exc}")
            return False

        self.combined_mpp_curve.setData(times, powers_mw)
        self.combined_mpp_voltage_curve.setData(times, voltages)
        self.combined_mpp_plot.autoRange()
        self.combined_mpp_voltage_axis.sync()

        # Tracked = the last tracked voltage, not the start one: on a
        # finished report the pair tells you how far the tracker travelled.
        self._show_combined_report_chips(
            metrics, times, metrics.get("start_voltage_v"),
            tracked_text=_signed_mv(voltages[-1] if voltages else None))

        logger.info(
            f"Loaded MPP report into the JV+MPP view: {path} "
            f"({len(times)} points)")
        return True

    def on_analysis_visibility_changed(
        self, channel: int, direction: str, visible: bool
    ) -> None:
        """Show or hide one channel's curve from the Channel Analysis table.

        Matches on the experiment's own procedure rather than on row order:
        the table is rebuilt whenever channels change, so an index would go
        stale the moment a second run is queued.

        Walks the browser's own items and resolves each to its experiment —
        the pattern used everywhere else in this window — rather than
        iterating the manager's queue directly.
        """
        browser = self.browser_widget.browser
        root = browser.invisibleRootItem()
        for index in range(root.childCount()):
            item = root.child(index)
            experiment = self.controller.manager.experiments.with_browser_item(item)
            if experiment is None:
                continue
            procedure = getattr(experiment, "procedure", None)
            if procedure is None:
                continue
            try:
                same_channel = int(procedure.active_channel) == int(channel)
            except (TypeError, ValueError):
                continue
            same_direction = getattr(
                procedure, "sweep_direction", "Forward") == direction
            if not (same_channel and same_direction):
                continue

            self._set_experiment_curves_visible(experiment, visible)

            # Mirror it onto the browser checkbox without re-entering this
            # handler through browser_item_changed.
            try:
                browser.blockSignals(True)
                item.setCheckState(
                    0, QtCore.Qt.Checked if visible else QtCore.Qt.Unchecked)
            finally:
                browser.blockSignals(False)

    # -------------------------------------------------------------------------
    # Plot Export
    # -------------------------------------------------------------------------

    def save_plot(self):
        """Export the current JV plot as a PNG image (legacy view)."""
        self._save_plot_png(self.plot_widget.plot)

    def _save_plot_png(self, plot, mode: str = None):
        """Ask for a filename and export `plot` as a PNG.

        The one routine behind every "Save Plot as PNG" button. `plot` is a
        PlotItem or a PlotWidget: ImageExporter needs the PlotItem (handed a
        widget it raises `AttributeError: views`). The dialog opens in
        `mode`'s folder (None: the current one), on the experiment name.
        """
        try:
            if isinstance(plot, pg.PlotWidget):
                plot = plot.getPlotItem()
            exporter = ImageExporter(plot)
            prefix = self.file_panel.filename_input.text().strip()
            start = self.dir_manager.dialog_start_dir(mode)
            suggestion = os.path.join(start, prefix) if prefix else start
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Plot", suggestion, "PNG Image (*.png)"
            )
            if filename:
                if not filename.lower().endswith(".png"):
                    filename += ".png"
                exporter.export(filename)
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "Export Error", f"Failed to save image: {str(e)}"
            )

    def _save_combined_plots(self):
        """Export BOTH plots, as `<name>_JV.png` and `<name>_SPO.png`."""
        # Offer the experiment filename the operator already typed, in the
        # folder their reports go to, so the PNGs sit beside the data and
        # nobody has to retype the name.
        suggestion = ""
        try:
            prefix = self.file_panel.filename_input.text().strip()
            folder = self.dir_manager.dialog_start_dir()
            if prefix:
                suggestion = os.path.join(folder, prefix) if folder else prefix
        except Exception as exc:                      # noqa: BLE001
            logger.debug(f"Could not suggest a plot filename: {exc}")

        base, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Both Plots (base name)", suggestion, "PNG Image (*.png)"
        )
        if not base:
            return
        if base.lower().endswith(".png"):
            base = base[:-4]
        # Strip a _JV / _SPO carried over from a previous save, so "1Exp_JV"
        # does not become "1Exp_JV_JV.png".
        for suffix in ("_JV", "_SPO"):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
                break

        errors = []
        saved = []
        # ImageExporter needs the PlotItem, NOT the widget containing it:
        # handed a PlotWidget it raises `AttributeError: views` while building
        # its parameters, which is why the SPO half always failed and only the
        # J-V PNG appeared. `plot_widget.plot` is already a PlotItem (pymeasure
        # exposes it that way); the combined SPO canvas is a bare
        # pg.PlotWidget, so it needs getPlotItem().
        for label, item in (
            ("JV", self.plot_widget.plot),
            ("MPP", self.combined_mpp_plot.getPlotItem()),
        ):
            path = f"{base}_{label}.png"
            try:
                ImageExporter(item).export(path)
                saved.append(path)
            except Exception as exc:                  # noqa: BLE001
                errors.append(f"{label} plot: {exc}")

        if saved:
            logger.info(
                "Saved plots: %s",
                ", ".join(os.path.basename(p) for p in saved))
        if errors:
            QtWidgets.QMessageBox.warning(
                self, "Export Error",
                "Failed to save some plots:\n" + "\n".join(errors)
            )

