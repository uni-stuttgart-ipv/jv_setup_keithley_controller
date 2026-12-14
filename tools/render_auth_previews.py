"""render_auth_previews.py — offscreen renders of the auth flow screens.

Renders every screen of the sign-in window (sign in, create account,
reset password, and the emailed-code steps) to PNGs under tools/previews/, for vision-based UI-consistency review
(the auth dialogs are deliberately excluded from the theme, so they are not
covered by tools/render_preview.py).

Usage:
    python3 tools/render_auth_previews.py

No hardware or display needed. Mirrors main.py's setup order (Fusion style,
design fonts, global plot config, DIALOG_STYLESHEET) so the renders match
production pixel-for-pixel.
"""
import logging
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, REPO_ROOT)

PREVIEW_DIR = os.path.join(REPO_ROOT, "tools", "previews")

from PyQt5 import QtWidgets  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402


def _snapshot_logging():
    root = logging.getLogger()
    return list(root.handlers), root.level


def _restore_logging(saved_handlers, saved_level):
    root = logging.getLogger()
    for h in list(root.handlers):
        if h not in saved_handlers:
            root.removeHandler(h)
    for h in saved_handlers:
        if h not in root.handlers:
            root.addHandler(h)
    root.setLevel(saved_level)


def _build_app():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    app.setStyle("Fusion")

    from solarjv_analyzer.gui.theme import load_design_fonts, apply_global_plot_config
    from solarjv_analyzer.gui.style import DIALOG_STYLESHEET

    load_design_fonts()
    apply_global_plot_config()
    app.setStyleSheet(DIALOG_STYLESHEET)
    return app


def _grab(widget, path):
    widget.show()
    widget.raise_()
    QTest.qWait(160)
    QtWidgets.QApplication.processEvents()
    pix = widget.grab()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return pix.save(path, "PNG")


def main():
    saved = _snapshot_logging()
    app = _build_app()

    from solarjv_analyzer.auth.login_dialog import LoginDialog

    os.makedirs(PREVIEW_DIR, exist_ok=True)
    shots = []
    email = "test.student@example.com"

    def shot(dlg, name):
        _grab(dlg, os.path.join(PREVIEW_DIR, name))
        shots.append(name)

    # Built with animate=False so every screen is in its settled state.
    # Steps that would send email or touch the account database are reached
    # by calling the flow's own step switch directly.

    # 1. Sign in
    dlg = LoginDialog(animate=False)
    shot(dlg, "auth_login.png")

    # 2. Sign in, with the Ctrl+Shift+A links shown
    dlg._toggle_admin_controls()
    shot(dlg, "auth_login_links.png")

    # 3. Sign in, wrong password
    dlg._sign_in.id_field.set_error(True)
    dlg._sign_in.pw_field.set_error(True)
    dlg._sign_in.show_error("That University ID and password don't match. "
                            "Check both and try again.")
    shot(dlg, "auth_login_error.png")
    dlg.close()

    # 4-5. Create account: details, then the code
    dlg = LoginDialog(animate=False)
    dlg._show_registration()
    shot(dlg, "auth_register.png")
    reg = dlg._registration
    reg.code_step.start(email)
    reg._steps.setCurrentIndex(1)
    dlg._after_page_change()
    shot(dlg, "auth_register_code.png")
    reg.code_step._timer.stop()
    dlg.close()

    # 6-8. Reset password: identity, code, new password
    dlg = LoginDialog(animate=False)
    dlg._on_forgot_password()
    shot(dlg, "auth_forgot_1.png")
    flow = dlg._reset
    flow.code_step.start(email)
    flow._go(1)
    shot(dlg, "auth_forgot_2.png")
    flow.code_step._timer.stop()
    flow._go(2)
    shot(dlg, "auth_forgot_3.png")
    dlg.close()

    _restore_logging(*saved)

    print("rendered auth screens:")
    for s in shots:
        print(f"  tools/previews/{s}")
    print("PASS" if shots else "FAIL")


if __name__ == "__main__":
    main()
