"""The sign-in window: one window for sign-in, create account and reset.

Built with animate=False so every step happens at once. The account database
and the email service are replaced, so nothing is written or sent.
"""

import os
import re

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtCore, QtWidgets  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402

import solarjv_analyzer.auth.login_dialog as ld  # noqa: E402
from solarjv_analyzer.auth.login_widgets import OtpBoxes  # noqa: E402

AUTH_DIR = os.path.dirname(ld.__file__)


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def calls(monkeypatch):
    """Replace every outside effect and record what was asked of it."""
    log = {"sessions": [], "cleared": [], "registered": [], "reset": [], "sent": []}
    db = "solarjv_analyzer.auth.database"
    mail = "solarjv_analyzer.auth.email_service"
    monkeypatch.setattr(ld.SessionManager, "start_session",
                        lambda user: log["sessions"].append(user))
    monkeypatch.setattr(ld, "authenticate_user", lambda u, p: (u, p) == ("st1", "secret1"))
    monkeypatch.setattr(ld, "register_user",
                        lambda *a: log["registered"].append(a))
    monkeypatch.setattr(ld, "reset_password", lambda *a: log["reset"].append(a))
    monkeypatch.setattr(db + ".account_matches",
                        lambda u, e: (u, e) == ("st1", "a@b.de"))
    monkeypatch.setattr(db + ".username_exists", lambda u: u == "taken")
    monkeypatch.setattr(db + ".email_exists", lambda e: False)
    monkeypatch.setattr(mail + ".send_otp",
                        lambda e: (log["sent"].append(e), (True, ""))[1])
    monkeypatch.setattr(mail + ".verify_otp",
                        lambda e, c: (True, "") if c == "123456"
                        else (False, "Invalid code. 2 attempts remaining."))
    monkeypatch.setattr(mail + ".clear_otp", lambda e: log["cleared"].append(e))
    monkeypatch.setattr(mail + ".send_registration_confirmation", lambda *a: None)
    monkeypatch.setattr(mail + ".send_password_reset_confirmation", lambda *a: None)
    return log


@pytest.fixture
def dlg(app, calls):
    d = ld.LoginDialog(animate=False)
    d.show()
    QTest.qWait(10)
    yield d
    d.close()
    d.deleteLater()


def _type(field, text):
    field.setText(text)


# -- the names the rest of the app binds to ---------------------------------

def test_window_keeps_its_public_names(dlg):
    assert dlg.windowTitle() == "JV Analyzer"
    assert (dlg.width(), dlg.height()) == (1024, 576)
    assert isinstance(dlg.login_username, QtWidgets.QLineEdit)
    assert isinstance(dlg.login_password, QtWidgets.QLineEdit)
    assert dlg.login_password.echoMode() == QtWidgets.QLineEdit.Password
    for name in ("login_btn", "register_nav_btn", "forgot_pw_btn", "stacked",
                 "get_logged_in_user", "_toggle_admin_controls"):
        assert hasattr(dlg, name)
    assert dlg.stacked.currentIndex() == 0


def test_create_account_and_reset_links_wait_for_the_shortcut(dlg):
    assert dlg.register_nav_btn.isHidden() and dlg.forgot_pw_btn.isHidden()
    dlg._toggle_admin_controls()
    assert dlg.register_nav_btn.isVisible() and dlg.forgot_pw_btn.isVisible()
    dlg._toggle_admin_controls()
    assert dlg.register_nav_btn.isHidden()


# -- signing in -------------------------------------------------------------

def test_right_password_signs_in(dlg, calls):
    _type(dlg.login_username, "st1")
    _type(dlg.login_password, "secret1")
    dlg._on_login()
    assert dlg.result() == QtWidgets.QDialog.Accepted
    assert dlg.get_logged_in_user() == "st1"
    assert calls["sessions"] == ["st1"]


def test_wrong_password_says_so_and_stays(dlg, calls):
    _type(dlg.login_username, "st1")
    _type(dlg.login_password, "nope")
    dlg._on_login()
    assert dlg.result() != QtWidgets.QDialog.Accepted
    assert "don't match" in dlg.login_feedback.text()
    page = dlg._sign_in
    assert page.id_field.has_error() and page.pw_field.has_error()
    assert dlg.login_btn.state == "idle"
    assert calls["sessions"] == []
    # Typing again clears the error.
    dlg.login_password.textEdited.emit("x")
    assert not page.pw_field.has_error()
    assert dlg.login_feedback.text() == ""


def test_empty_fields_are_caught_before_the_database(dlg, monkeypatch):
    monkeypatch.setattr(ld, "authenticate_user",
                        lambda u, p: pytest.fail("database asked with empty fields"))
    dlg._on_login()
    assert "Enter your University ID and password" in dlg.login_feedback.text()


def test_a_database_error_does_not_kill_the_window(dlg, monkeypatch):
    def boom(u, p):
        raise RuntimeError("disk gone")
    monkeypatch.setattr(ld, "authenticate_user", boom)
    _type(dlg.login_username, "st1")
    _type(dlg.login_password, "secret1")
    dlg._on_login()
    assert "disk gone" in dlg.login_feedback.text()
    assert dlg.login_btn.state == "idle"


# -- reset password: three steps, one window ---------------------------------

def _top_level_dialogs():
    return [w for w in QtWidgets.QApplication.topLevelWidgets()
            if isinstance(w, QtWidgets.QDialog) and w.isVisible()]


def test_reset_password_runs_in_the_same_window(dlg, calls):
    before = _top_level_dialogs()
    _type(dlg.login_username, "st1")
    dlg._on_forgot_password()
    flow = dlg._reset
    assert dlg.stacked.currentIndex() == 2 and flow.current_step() == 1
    assert flow.identity.id_field.text() == "st1"      # carried over

    _type(flow.identity.email_field.edit, "a@b.de")
    flow._on_send()
    assert calls["sent"] == ["a@b.de"]
    assert flow.current_step() == 2
    assert "@b.de" in flow.code_step.sent_to.text()

    flow.code_step.boxes.paste("123456")
    assert flow.current_step() == 3

    n = flow.new_password
    _type(n.new_field.edit, "newpass1")
    _type(n.confirm_field.edit, "newpass1")
    assert all(item.ok for item in n.feedback.items)
    flow._on_set_password()
    assert calls["reset"] == [("st1", "a@b.de", "newpass1")]

    assert dlg.stacked.currentIndex() == 0
    assert dlg.login_username.text() == "st1"
    assert "Password updated" in dlg.login_feedback.text()
    assert _top_level_dialogs() == before                # no second window


def test_reset_refuses_an_unknown_account(dlg, calls):
    dlg._on_forgot_password()
    flow = dlg._reset
    _type(flow.identity.id_field.edit, "st1")
    _type(flow.identity.email_field.edit, "other@b.de")
    flow._on_send()
    assert flow.current_step() == 1
    assert calls["sent"] == []
    assert "No account matches" in flow.identity.notice.text()


def test_a_wrong_code_stays_on_the_code_step(dlg, calls):
    dlg._on_forgot_password()
    flow = dlg._reset
    _type(flow.identity.id_field.edit, "st1")
    _type(flow.identity.email_field.edit, "a@b.de")
    flow._on_send()
    flow.code_step.boxes.paste("999999")
    assert flow.current_step() == 2
    assert "Invalid code" in flow.code_step.message.text()
    assert flow.code_step.boxes.code() == ""            # cleared for a retry


def test_new_password_rules_are_enforced(dlg, calls):
    flow = dlg._reset
    flow._username, flow._email = "st1", "a@b.de"
    flow._go(2)
    n = flow.new_password
    _type(n.new_field.edit, "abc")
    _type(n.confirm_field.edit, "abc")
    flow._on_set_password()
    assert "at least 6" in n.feedback.text()
    _type(n.new_field.edit, "abcdef")
    _type(n.confirm_field.edit, "abcdeg")
    flow._on_set_password()
    assert "don't match" in n.feedback.text()
    assert calls["reset"] == []


def test_leaving_the_code_step_voids_the_code(dlg, calls):
    dlg._on_forgot_password()
    flow = dlg._reset
    _type(flow.identity.id_field.edit, "st1")
    _type(flow.identity.email_field.edit, "a@b.de")
    flow._on_send()
    flow.code_step.back_link.click()
    assert dlg.stacked.currentIndex() == 0
    assert calls["cleared"] == ["a@b.de"]


def test_escape_in_a_flow_goes_back_instead_of_closing(dlg, calls):
    dlg._on_forgot_password()
    QTest.keyClick(dlg, QtCore.Qt.Key_Escape)
    assert dlg.stacked.currentIndex() == 0
    assert dlg.isVisible()


# -- create account: two steps, one window -----------------------------------

def _fill_registration(reg, uname="st9", pw="secret9", cpw="secret9"):
    _type(reg.first_name, "Mira")
    _type(reg.last_name, "Becker")
    _type(reg.username, uname)
    _type(reg.email, "m@b.de")
    _type(reg.password, pw)
    _type(reg.confirm_password, cpw)


def test_create_account_runs_in_the_same_window(dlg, calls):
    dlg._toggle_admin_controls()
    dlg.register_nav_btn.click()
    reg = dlg._registration
    assert dlg.stacked.currentIndex() == 1
    # The details step is the wide card.
    assert dlg.card.width() > 428

    _fill_registration(reg)
    reg._on_register()
    assert calls["sent"] == ["m@b.de"]
    assert reg.leaf() is reg.code_step
    assert calls["registered"] == []          # not before the code checks out

    reg.code_step.boxes.paste("123456")
    assert calls["registered"] == [("m@b.de", "Mira", "Becker", "st9",
                                    "secret9", "secret9")]
    assert dlg.stacked.currentIndex() == 0
    assert dlg.login_username.text() == "st9"
    assert "Account created" in dlg.login_feedback.text()


@pytest.mark.parametrize("uname, pw, cpw, message", [
    ("st9", "abc", "abc", "at least 6"),
    ("st9", "secret9", "secret8", "don't match"),
    ("taken", "secret9", "secret9", "already registered"),
])
def test_create_account_checks_the_details_first(dlg, calls, uname, pw, cpw, message):
    dlg._show_registration()
    reg = dlg._registration
    _fill_registration(reg, uname, pw, cpw)
    reg._on_register()
    assert message in reg.feedback.text()
    assert calls["sent"] == []
    assert reg.leaf() is reg.details


def test_university_id_availability_shows_in_the_field(dlg, calls):
    dlg._show_registration()
    reg = dlg._registration
    _type(reg.username, "taken")
    reg._check_username()
    assert reg.details.id_field.status() == ("Already registered", False)
    _type(reg.username, "free1")
    reg._check_username()
    assert reg.details.id_field.status() == ("Available", True)


# -- the code boxes -----------------------------------------------------------

def test_code_boxes_type_backspace_and_paste(app):
    boxes = OtpBoxes()
    boxes.resize(308, 54)
    boxes.show()
    done = []
    boxes.completed.connect(done.append)
    QTest.keyClick(boxes.boxes[0], "1")
    QTest.keyClick(boxes.boxes[1], "2")
    assert boxes.code() == "12"
    QTest.keyClick(boxes.boxes[2], QtCore.Qt.Key_Backspace)
    assert boxes.code() == "1"
    QTest.keyClick(boxes.boxes[1], "x")           # letters are refused
    assert boxes.code() == "1"
    boxes.paste(" 654-321 ")
    assert boxes.code() == "654321"
    assert done == ["654321"]
    boxes.close()


# -- house rules ------------------------------------------------------------

@pytest.mark.parametrize("name", ["login_dialog.py", "login_widgets.py"])
def test_no_hardcoded_colours(name):
    """CLAUDE.md: colours live in gui/theme/tokens.py."""
    with open(os.path.join(AUTH_DIR, name), encoding="utf-8") as fh:
        source = fh.read()
    assert re.findall(r"#[0-9a-fA-F]{6}\b", source) == []


# -- fonts ------------------------------------------------------------------

def test_bundled_fonts_are_found(app):
    from solarjv_analyzer.gui.theme import fonts
    fonts.load_design_fonts()
    assert fonts.login_display_family() == "Bricolage Grotesque"
    assert fonts.login_body_family() == "IBM Plex Sans"


def test_windows_legacy_weight_names_are_asked_for_directly(monkeypatch):
    """Qt 5 on Windows lists 'IBM Plex Sans Medm' as its own family; asking
    for 'IBM Plex Sans' at Medium there would fake the weight."""
    from PyQt5 import QtGui
    from solarjv_analyzer.gui.theme import fonts
    monkeypatch.setattr(fonts, "_available_families",
                        {"IBM Plex Sans", "IBM Plex Sans Medm"})
    assert fonts.weighted_family("IBM Plex Sans", QtGui.QFont.Medium) == \
        ("IBM Plex Sans Medm", QtGui.QFont.Normal)
    # No legacy name listed (macOS): unchanged.
    assert fonts.weighted_family("IBM Plex Sans", QtGui.QFont.DemiBold) == \
        ("IBM Plex Sans", QtGui.QFont.DemiBold)


# -- the card's header ------------------------------------------------------

def test_card_has_no_logo_or_app_name(dlg):
    """The ipv artwork in the photograph already names the app, so the card
    starts with its heading; flow pages add only 'Back to sign in'."""
    pages = [dlg._sign_in, dlg._registration.details, dlg._registration.code_step,
             dlg._reset.identity, dlg._reset.new_password]
    for page in pages:
        labels = page.findChildren(QtWidgets.QLabel)
        assert not any(lbl.pixmap() is not None and not lbl.pixmap().isNull()
                       for lbl in labels)
        assert "JV Analyzer" not in [lbl.text() for lbl in labels]
    first = dlg._sign_in.rows()[0].findChild(QtWidgets.QLabel)
    assert first is dlg._sign_in.title
