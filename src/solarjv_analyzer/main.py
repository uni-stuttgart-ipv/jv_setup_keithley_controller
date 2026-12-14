"""
SolarJV Analyzer – Application entry point.

Flow:
    Login → Calibration → Main Analyzer Window

Logout from any window returns to the login screen.
"""

import logging
import sys
import os

# Safety: ensure the project root is on sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from PyQt5.QtWidgets import QApplication

from solarjv_analyzer.auth import init_db, show_login_dialog
from solarjv_analyzer.auth.session import SessionManager, logout as auth_logout
from solarjv_analyzer.windows.calibration_window import CalibrationWindow
from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
from solarjv_analyzer.gui.style import DIALOG_STYLESHEET
from solarjv_analyzer.instruments.instrument_manager import InstrumentManager
from solarjv_analyzer import store


def main():
    # 1. Initialise the SQLite user database (once per launch)
    init_db()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Window/taskbar icon. Qt does not pick up the icon Briefcase embeds in the
    # .exe, so every window would otherwise show the default Qt icon in its
    # title bar. Setting it on the QApplication makes it the default for every
    # top-level window and dialog in the process. Shipped inside the package so
    # it survives Briefcase packaging (only `sources` is bundled); the repo-root
    # copy is the development fallback.
    _icon_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "resources", "app_icon.ico"
    )
    if not os.path.exists(_icon_path):
        _icon_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "app_icon.ico",
        )
    if os.path.exists(_icon_path):
        from PyQt5.QtGui import QIcon
        app.setWindowIcon(QIcon(_icon_path))
    else:
        logging.getLogger(__name__).warning(
            "Application icon not found; windows will use the default Qt icon."
        )

    # Register the design-system fonts (Geist/Inter/JetBrains Mono, if
    # bundled in resources/fonts/) and the shared pyqtgraph defaults BEFORE
    # any window or plot is created, so every view renders identically.
    from solarjv_analyzer.gui.theme import load_design_fonts, apply_global_plot_config
    load_design_fonts()
    apply_global_plot_config()

    # Scrolling must never change a drop-down or a number box under the
    # pointer (it flipped Sense Mode and unit selectors). Before any window.
    from solarjv_analyzer.gui.wheel_guard import install_wheel_guard
    install_wheel_guard(app)

    # Apply a shared modern style to ALL popups/dialogs app-wide (QMessageBox,
    # QInputDialog, QDialog, ...) so they match the main/calibration window
    # look regardless of which window spawns them. Windows still set their
    # own full stylesheet on top of this for their own widgets.
    app.setStyleSheet(DIALOG_STYLESHEET)

    # Resolve which COM port each instrument is on, before anything tries to
    # connect. config.py ships inside the packaged app, so a changed COM
    # number would otherwise be unfixable without a rebuild. Never fatal: on
    # failure the resolver falls back to the config values and the usual
    # "Hardware Disconnected — Retry" path still applies.
    try:
        from solarjv_analyzer.instruments import port_resolver
        port_resolver.resolve_at_startup()
    except Exception as exc:
        logging.getLogger(__name__).error(f"Port resolution failed: {exc}")

    # ONE InstrumentManager for the whole process. Every window is handed
    # this same object, so there is exactly one owner of the VISA session and
    # the serial port. (Previously each window built its own manager and the
    # instrument objects were copied between them; the calibration window's
    # closeEvent then closed the very session the main window was still
    # holding, and its connect_*() calls short-circuited on the dead handle.)
    instrument_manager = InstrumentManager()

    # Connect both instruments NOW, as the app opens. The rack is powered on
    # before the app is launched, so there is nothing to wait for — and
    # waiting was visible: the Keithley only connected when the calibration
    # window was built, and the MUX not until the first run, which is why its
    # status light sat red until someone pressed a button.
    #
    # On a background thread so the login dialog appears instantly, and joined
    # before the calibration window is built so nothing races the manager.
    import threading

    def _preconnect(manager):
        for name, connect in (("Keithley", manager.connect_keithley),
                              ("MUX", manager.connect_mux)):
            try:
                connect(simulation=False)
                logging.getLogger(__name__).info(f"{name} connected at startup")
            except Exception as exc:
                # Never fatal: the calibration window's "Hardware Disconnected
                # — Retry" path and the run-start connect both still apply.
                logging.getLogger(__name__).warning(
                    f"{name} not connected at startup: {exc}")

    preconnect = threading.Thread(
        target=_preconnect, args=(instrument_manager,),
        name="startup-connect", daemon=True,
    )
    preconnect.start()

    relogin = True

    while relogin:
        relogin = False

        # 2. Show the login dialog (modal)
        username = show_login_dialog()
        if username is None:
            sys.exit(0)      # user closed the dialog without logging in

        # The store folder name comes from THIS login, not from the Windows
        # account — every machine runs under one shared Windows user, so the
        # OS name is the same for everybody. Set before anything can publish,
        # and cleared on logout, so a second operator in the same process
        # never writes into the first one's folder.
        store.set_app_user(username)

        # Today's folders, created once so they exist before anyone goes
        # looking for them. Existing folders are left untouched.
        try:
            from solarjv_analyzer.utils.directory_manager import ensure_day_folders
            ensure_day_folders(username)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                f"Could not prepare today's folders: {exc}")

        # Let the startup connection finish before any window touches the
        # manager. By now the operator has typed a password, so this is
        # normally instantaneous.
        if preconnect.is_alive():
            preconnect.join(timeout=20)

        # 3. Calibration window — shares the process-wide instrument manager,
        #    so any connection still open from a previous session is reused
        #    as-is rather than copied.
        calib_window = CalibrationWindow(
            username, instrument_manager=instrument_manager
        )
        # Redirect working files to local staging and start publishing finished
        # reports to the protected store. A no-op when disabled; never raises.
        store.attach(calib_window)

        main_window = None

        def launch_main_app(data):
            """Callback: runs when calibration passes or skip is clicked."""
            nonlocal main_window

            # Extract instrument manager and output directory
            instr = data.get('instrument_manager') if isinstance(data, dict) else data
            out_dir = data.get('output_directory') if isinstance(data, dict) else None

            # Hand over the manager ITSELF (normally the same process-wide
            # object the calibration window was given), never a copy of its
            # instrument references — see InstrumentManager's module docstring.
            main_window = JVAnalyzerWindow(
                username,
                instrument_manager=instr if instr is not None else instrument_manager,
            )

            # Configure directory manager
            if hasattr(main_window, 'dir_manager'):
                main_window.dir_manager.set_username(username)
                if out_dir:
                    main_window.dir_manager.set_base_directory(out_dir)
                else:
                    saved = main_window.dir_manager.get_user_selected_base()
                    if saved:
                        main_window.dir_manager.set_base_directory(saved)

            store.attach(main_window)

            # Reflect the inherited connection state in the status lights.
            if hasattr(main_window, 'update_instrument_lights'):
                main_window.update_instrument_lights()

            # Connect logout signal from main window
            main_window.logged_out.connect(lambda: handle_logout(main_window))

            main_window.showMaximized()
            # Start the live hardware monitor so both status lights are
            # honest from the moment the window appears, and stay honest —
            # the calibration gate is Keithley-only, so nothing has opened the
            # MUX yet, and a cable pulled later must turn its light red.
            if hasattr(main_window, 'start_hardware_monitor'):
                main_window.start_hardware_monitor()
            # The main window is attached by now and owns the sweeping from
            # here on, so retire the calibration window's sidecar rather than
            # leaving a second sweeper running against the same staging root.
            # This is the ordinary path — every successful login reaches it —
            # so a leak here would be a leak on every single run.
            try:
                store.detach(calib_window)
            except Exception as exc:                  # noqa: BLE001
                logging.getLogger(__name__).warning(
                    f"Could not detach calibration publishing: {exc}")
            calib_window.close()

        # Connect calibration window signals
        calib_window.calibration_passed.connect(launch_main_app)
        calib_window.logged_out.connect(lambda: handle_logout(calib_window))

        calib_window.showMaximized()
        app.exec_()

        # After the event loop ends, check if we need to relogin
        if SessionManager.current_user is None:
            relogin = True

        # Clean up the main window if it is still around.
        #
        # handle_logout() deliberately deleteLater()s it -- otherwise the
        # window, its plots and its store sidecar outlive every logout and a
        # shift's worth of logins piles them up. Qt destroys the C++ object
        # but Python still holds the wrapper here, and touching a deleted
        # wrapper raises RuntimeError. A window we deleted on purpose is
        # also, by definition, already closed.
        if main_window is not None:
            try:
                if main_window.isVisible():
                    main_window.close()
            except RuntimeError:
                pass                      # already destroyed on logout
            main_window = None

    sys.exit(0)


def handle_logout(window):
    """
    Perform logout from any window:
    1. End session (stops log file, clears user)
    2. Disconnect instruments
    3. Close the window
    4. Return to login loop
    """
    auth_logout(window.instrument_manager if hasattr(window, 'instrument_manager') else None)
    # Publish everything this operator produced BEFORE dropping their name,
    # and WAIT for it. The store folder comes from the login, so a file left
    # in staging would be published later under whoever signs in next — their
    # work, someone else's folder, on a share that refuses deletions. This
    # blocks (with a dialog) until staging is empty, including files still
    # being written.
    try:
        store.flush_before_exit(window)
    except Exception as exc:                          # noqa: BLE001
        logging.getLogger(__name__).warning(
            f"Final publish before logout failed: {exc}")

    try:
        store.set_app_user("")
    except Exception as exc:                          # noqa: BLE001
        logging.getLogger(__name__).warning(
            f"Could not clear the store identity: {exc}")
    # Stop this window's publishing before letting go of it. Without this the
    # sidecar — its 60 s sweep timer and its filesystem watcher — outlives the
    # window for the rest of the process, so a lab PC that sees ten logins in a
    # shift ends up with ten sweepers racing on one staging folder.
    try:
        store.detach(window)
    except Exception as exc:                          # noqa: BLE001
        logging.getLogger(__name__).warning(
            f"Could not detach store publishing: {exc}")
    window.close()
    # Let Qt destroy it. The window is going out of scope here and nothing
    # should deliver it another signal.
    try:
        window.deleteLater()
    except Exception:                                 # noqa: BLE001
        pass
    # Flag for main loop: no current user → relogin
    SessionManager.current_user = None


if __name__ == "__main__":
    main()