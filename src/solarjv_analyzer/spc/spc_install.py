"""Adds the SPC mode to the main window.

Everything SPC-specific the window needs is built and wired here, so the
window itself only calls `install()` and asks `controller.spc_running` in
its shared run guards.
"""

from PyQt5 import QtWidgets

from solarjv_analyzer.spc.spc_params import SpcParameterTab
from solarjv_analyzer.spc.spc_runner import SpcRunner
from solarjv_analyzer.spc.spc_widget import SpcWidget

FOLDER = "SPC"


def install(window) -> SpcRunner:
    """Build SPC's tab, view and buttons into `window`; register the mode.

    Call after the window's mode table exists and its controller is made.
    """
    from solarjv_analyzer.gui.jv_analyzer_window import ModeSpec   # no cycle

    tab = SpcParameterTab(window)
    window.params_stack.layout().addWidget(tab)

    widget = SpcWidget(window, tab)
    (display, window.spc_log_panel, window.spc_graph_tab_bar,
     window.spc_graph_stack) = window._wrap_in_plot_log(
        widget, widget.voltage_plot, FOLDER)
    # Beside the SPO and MPP views, in the display they replace.
    window.spo_display.parentWidget().layout().addWidget(display)

    start = QtWidgets.QPushButton("Start SPC")
    start.setObjectName("QueueButton")
    abort = QtWidgets.QPushButton("Abort SPC")
    abort.setObjectName("AbortButton")
    start.setEnabled(False)
    abort.setEnabled(False)
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(12)
    row.addWidget(start)
    row.addWidget(abort)
    window._button_stack.widget(1).layout().addLayout(row)

    for part in (tab, display, start, abort):
        part.hide()
    window.spc_param_tab, window.spc_widget, window.spc_display = tab, widget, display
    window.spc_start_button, window.spc_abort_button = start, abort

    runner = SpcRunner(window.controller, window, tab, widget, start, abort)
    window.controller.spc = runner
    start.clicked.connect(runner.start)
    abort.clicked.connect(runner.abort)
    tab.hold_current_ready.connect(lambda _ok: runner.refresh_start())

    window.MODE_SPECS["spc"] = ModeSpec(
        key="spc", widgets=(display, tab, start, abort), folder=FOLDER,
        on_enter=lambda: _enter(window, runner))
    return runner


def _enter(window, runner):
    """Show the plot page and point the file panel at the SPC folder."""
    window.spc_graph_tab_bar.setCurrentIndex(0)
    window.spc_graph_stack.setCurrentIndex(0)
    manager = window.dir_manager
    previous = manager.mode
    try:
        manager.set_mode(FOLDER)
        folder = manager.get_current_directory(create=False)
    finally:
        manager.set_mode(previous)       # the singleton must not stay on SPC
    window.file_panel.set_directory(folder)
    window._pin_folder_buttons(FOLDER)
    window._set_file_panel_spo_mode(True)
    runner.refresh_start()
