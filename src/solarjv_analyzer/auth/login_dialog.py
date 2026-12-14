"""
Sign-in window for SolarJV Analyzer.

One window holds the whole flow: signing in, creating an account and
resetting a password. Each is a page on a frosted card over the lab
photograph. The flows with an emailed code move through their steps inside
the same card ("Step 2 of 3"), so the code never opens a second window.

The painted pieces live in login_widgets.py; this module wires them to the
account database and the email service.
"""

import datetime
import html
import logging
import os

from PyQt5 import QtCore, QtGui, QtWidgets

from ..gui.theme import tokens as T
from .database import register_user, authenticate_user, reset_password
from .session import SessionManager
from .login_widgets import (
    ChecksLine, GlassCard, LinkButton, LoginButton, LoginField,
    LoginScene, NoticeBanner, OtpBoxes, PageStack, StatusChip, StepBar,
    card_of, font, later, rgba, soon, subtitle_label, title_label,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------
# Shipped inside the package under solarjv_analyzer/resources/ so they survive
# Briefcase packaging, which only bundles what lives under `sources`
# (src/solarjv_analyzer). A repo-root copy is kept as a development fallback.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(_THIS_DIR)
_IMAGE_PATH = os.path.join(_PACKAGE_ROOT, "resources", "Login.png")
if not os.path.exists(_IMAGE_PATH):
    # Development checkout: fall back to the repo-root copy.
    _IMAGE_PATH = os.path.join(
        os.path.dirname(os.path.dirname(_PACKAGE_ROOT)), "Login.png"
    )

WINDOW_SIZE = (1024, 576)     # 16:9, the photograph's own shape
CARD_WIDTH = 372
WIDE_CARD_WIDTH = 428         # create-account details: two fields per row


def greeting(now=None):
    hour = (now or datetime.datetime.now()).hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 18:
        return "Good afternoon"
    return "Good evening"


def _masked(email):
    from .email_service import mask_email
    return mask_email(email).replace("*", "•")


# ======================================================================
# A step: one screen inside the card
# ======================================================================

class _Step(QtWidgets.QWidget):
    """A column of rows with set gaps. Each row sits in a holder that owns
    the gap above it, so hiding a row also removes its gap."""

    card_width = CARD_WIDTH

    def __init__(self, parent=None):
        super().__init__(parent)
        self._column = QtWidgets.QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(0)
        self._rows = []
        self.first_focus = None

    def add(self, widget, gap=0):
        holder = QtWidgets.QWidget(self)
        box = QtWidgets.QVBoxLayout(holder)
        box.setContentsMargins(0, gap, 0, 0)
        box.setSpacing(0)
        box.addWidget(widget)
        self._column.addWidget(holder)
        self._rows.append(holder)
        widget._holder = holder
        return widget

    def set_row_visible(self, widget, visible):
        widget._holder.setVisible(visible)
        widget.setVisible(visible)

    def rows(self):
        return [r for r in self._rows if not r.isHidden()]

    def leaf(self):
        return self

    def focus_first(self):
        if self.first_focus is not None:
            self.first_focus.setFocus(QtCore.Qt.OtherFocusReason)

    def refit(self):
        card = card_of(self)
        if card is not None:
            card.refit()

    def busy(self, on):
        card = card_of(self)
        if card is not None:
            card.set_busy(on)


def _pair(left, right):
    """Two fields side by side."""
    row = QtWidgets.QWidget()
    box = QtWidgets.QHBoxLayout(row)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(10)
    box.addWidget(left, 1)
    box.addWidget(right, 1)
    return row


def _top_right(widget):
    """The card's top line on flow pages: just the way back, on the right.
    No logo or name: the ipv artwork in the photograph carries them."""
    row = QtWidgets.QWidget()
    box = QtWidgets.QHBoxLayout(row)
    box.setContentsMargins(0, 0, 0, 0)
    box.addStretch(1)
    box.addWidget(widget)
    return row


def _back_link():
    return LinkButton("Back to sign in", kind="muted", px=12)


# ======================================================================
# Sign in
# ======================================================================

class _SignInPage(_Step):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.title = self.add(title_label(greeting()))
        self.add(subtitle_label("Sign in to start a measurement."), 7)
        self.notice = self.add(NoticeBanner(), 16)
        self.set_row_visible(self.notice, False)
        self.id_field = self.add(LoginField("University ID"), 16)
        self.pw_field = self.add(LoginField("Password", password=True), 10)
        self.button = self.add(LoginButton("Sign in"), 18)

        self.register_link = LinkButton("Create account")
        self.forgot_link = LinkButton("Forgot password?")
        links = QtWidgets.QWidget()
        box = QtWidgets.QHBoxLayout(links)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.register_link)
        box.addStretch(1)
        box.addWidget(self.forgot_link)
        self.links = self.add(links, 14)
        self.set_row_visible(self.links, False)
        # Hidden until Ctrl+Shift+A, which tests the buttons themselves.
        self.register_link.hide()
        self.forgot_link.hide()

    def focus_first(self):
        field = self.pw_field if self.id_field.text() else self.id_field
        field.edit.setFocus(QtCore.Qt.OtherFocusReason)

    def show_error(self, message):
        self.notice.show_error(message)
        self.set_row_visible(self.notice, True)
        self.refit()

    def show_success(self, message):
        self.notice.show_success(message)
        self.set_row_visible(self.notice, True)
        self.refit()

    def clear_notice(self):
        if self.notice.kind is not None:
            self.notice.clear()
            self.set_row_visible(self.notice, False)
            self.refit()


# ======================================================================
# The code step, shared by both flows
# ======================================================================

class CodeStep(_Step):
    """'Check your email': six boxes, Verify, a resend countdown and a way
    back to change the address. Emits ``verified`` when the code is right;
    the flow decides what the button says and where to go next."""

    verified = QtCore.pyqtSignal()
    change_email = QtCore.pyqtSignal()
    back = QtCore.pyqtSignal()

    COOLDOWN = 60   # seconds; matches the email service's resend limit

    def __init__(self, step, total, parent=None):
        super().__init__(parent)
        self.back_link = _back_link()
        self.add(_top_right(self.back_link))
        self.add(StepBar(step, total), 18)
        self.add(title_label("Check your email"), 14)
        self.sent_to = self.add(subtitle_label(""), 7)
        self.sent_to.setTextFormat(QtCore.Qt.RichText)
        self.boxes = self.add(OtpBoxes(), 20)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setFont(font(13))
        self.add(self.message, 12)
        self.set_row_visible(self.message, False)
        self.verify_btn = self.add(LoginButton("Verify"), 20)
        self.verify_btn.setEnabled(False)

        self.resend_link = LinkButton("Resend code")
        self.change_link = LinkButton("Change email")
        foot = QtWidgets.QWidget()
        box = QtWidgets.QHBoxLayout(foot)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.resend_link)
        box.addStretch(1)
        box.addWidget(self.change_link)
        self.add(foot, 14)

        self.email = ""
        self._left = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        self.boxes.changed.connect(self._on_changed)
        self.boxes.completed.connect(self._on_completed)
        self.boxes.submitted.connect(self._verify)
        self.verify_btn.clicked.connect(self._verify)
        self.resend_link.clicked.connect(self._resend)
        self.change_link.clicked.connect(self.change_email.emit)
        self.back_link.clicked.connect(self.back.emit)

    def start(self, email):
        """Show the step for a code that has just been sent to email."""
        self.email = email
        self.sent_to.setText(
            "Enter the 6-digit code sent to<br><span style=\"color:%s\">%s</span>"
            % (T.LOGIN_TEXT, html.escape(_masked(email))))
        self.boxes.clear()
        self.boxes.set_error(False)
        self._hide_message()
        self.verify_btn.reset()
        self.verify_btn.setEnabled(False)
        self._start_cooldown()

    def cancel(self):
        """Leaving the step: stop the countdown and void the code."""
        self._timer.stop()
        if self.email:
            from .email_service import clear_otp
            clear_otp(self.email)

    def focus_first(self):
        self.boxes.focus_box(0)

    def show_error(self, message):
        self._show_message(message, T.LOGIN_ERROR_LABEL)

    # -- countdown ----------------------------------------------------------

    def _start_cooldown(self):
        self._left = self.COOLDOWN
        self._render_resend()
        self._timer.start()

    def _tick(self):
        self._left -= 1
        if self._left <= 0:
            self._timer.stop()
        self._render_resend()

    def _render_resend(self):
        if self._left > 0:
            self.resend_link.setEnabled(False)
            self.resend_link.setText("Resend code in %d:%02d" % divmod(self._left, 60))
        else:
            self.resend_link.setEnabled(True)
            self.resend_link.setText("Resend code")

    # -- checking the code --------------------------------------------------

    def _on_changed(self):
        code = self.boxes.code()
        self.verify_btn.setEnabled(len(code) == 6)
        if code and self.message.isVisible():
            self.boxes.set_error(False)
            self._hide_message()

    def _on_completed(self, _code):
        soon(self, 250, self._verify)

    def _verify(self):
        if self.verify_btn.state != "idle":
            return
        code = self.boxes.code()
        if len(code) != 6:
            self.show_error("Enter all six digits.")
            return
        self.verify_btn.set_busy("Verifying")
        self.busy(True)
        soon(self, 200, lambda: self._check(code))

    def _check(self, code):
        from .email_service import verify_otp
        try:
            ok, message = verify_otp(self.email, code)
        except Exception as exc:   # never let a slot raise: it ends in qFatal
            logger.exception("Code check failed")
            ok, message = False, "Couldn't check the code: %s" % exc
        self.busy(False)
        if ok:
            self._timer.stop()
            self.verified.emit()
            return
        self.verify_btn.reset()
        self.boxes.set_error(True)
        self.boxes.shake()
        self.show_error(message)
        soon(self, 600, self._retry)

    def _retry(self):
        self.boxes.clear()
        self.boxes.focus_box(0)

    def _resend(self):
        from .email_service import send_otp
        try:
            ok, message = send_otp(self.email)
        except Exception as exc:
            logger.exception("Resending the code failed")
            ok, message = False, "Couldn't send a new code: %s" % exc
        if not ok:
            self.show_error(message)
            return
        self.boxes.clear()
        self.boxes.set_error(False)
        self._show_message("We sent a new code.", T.LOGIN_OK)
        self._start_cooldown()
        self.boxes.focus_box(0)

    # -- message line -------------------------------------------------------

    def _show_message(self, message, color):
        self.message.setStyleSheet("color: %s; background: transparent;" % color)
        self.message.setText(message)
        self.set_row_visible(self.message, True)
        self.refit()

    def _hide_message(self):
        if not self.message.isHidden():
            self.message.clear()
            self.set_row_visible(self.message, False)
            self.refit()


# ======================================================================
# Create account: details, then the emailed code
# ======================================================================

class _RegistrationDetails(_Step):

    card_width = WIDE_CARD_WIDTH

    def __init__(self, parent=None):
        super().__init__(parent)
        self.back_link = _back_link()
        self.add(_top_right(self.back_link))
        self.add(StepBar(1, 2), 14)
        self.add(title_label("Create your account"), 14)
        self.add(subtitle_label("Your University ID is written into every report."), 7)
        self.first_field = LoginField("First name")
        self.last_field = LoginField("Last name")
        self.add(_pair(self.first_field, self.last_field), 14)
        self.id_field = self.add(LoginField("University ID"), 10)
        self.email_field = self.add(
            LoginField("University email", placeholder="name@stud.uni-stuttgart.de"), 10)
        self.pw_field = LoginField("Password", password=True, reveal=False)
        self.confirm_field = LoginField("Confirm password", password=True, reveal=False)
        self.add(_pair(self.pw_field, self.confirm_field), 10)
        self.feedback = self.add(ChecksLine(["At least 6 characters", "Passwords match"]), 9)
        self.button = self.add(LoginButton("Continue"), 16)
        self.first_focus = self.first_field
        self.fields = [self.first_field, self.last_field, self.id_field,
                       self.email_field, self.pw_field, self.confirm_field]


class RegistrationForm(QtWidgets.QWidget):
    """Create an account in two steps inside the card: the details, then the
    code emailed to the address given. The account is only written once the
    code checks out."""

    registered = QtCore.pyqtSignal()          # leaving the flow, either way
    account_created = QtCore.pyqtSignal(str)  # University ID of the new account
    step_changed = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self._steps = PageStack()
        box.addWidget(self._steps)
        self.details = _RegistrationDetails()
        self.code_step = CodeStep(2, 2)
        self._steps.addWidget(self.details)
        self._steps.addWidget(self.code_step)
        self._pending = None

        self._username_check_timer = QtCore.QTimer(self)
        self._username_check_timer.setSingleShot(True)
        self._username_check_timer.setInterval(500)
        self._username_check_timer.timeout.connect(self._check_username)

        d = self.details
        d.back_link.clicked.connect(self._leave)
        d.button.clicked.connect(self._on_register)
        chain = d.fields
        for current, following in zip(chain, chain[1:]):
            current.edit.returnPressed.connect(following.edit.setFocus)
        d.confirm_field.edit.returnPressed.connect(self._on_register)
        for field in chain:
            field.edit.textEdited.connect(lambda _t, f=field: self._clear_error(f))
        self.username.textChanged.connect(self._on_username_text_changed)
        self.password.textChanged.connect(self._update_rules)
        self.confirm_password.textChanged.connect(self._update_rules)
        self.code_step.back.connect(self._leave)
        self.code_step.change_email.connect(self._edit_details)
        self.code_step.verified.connect(self._create_account)

    # Field access kept from the old form; callers bind to these names.
    @property
    def email(self):
        return self.details.email_field.edit

    @property
    def first_name(self):
        return self.details.first_field.edit

    @property
    def last_name(self):
        return self.details.last_field.edit

    @property
    def username(self):
        return self.details.id_field.edit

    @property
    def password(self):
        return self.details.pw_field.edit

    @property
    def confirm_password(self):
        return self.details.confirm_field.edit

    @property
    def register_btn(self):
        return self.details.button

    @property
    def feedback(self):
        return self.details.feedback

    @property
    def card_width(self):
        return self.leaf().card_width

    def leaf(self):
        return self._steps.currentWidget()

    def rows(self):
        return self.leaf().rows()

    def focus_first(self):
        self.leaf().focus_first()

    def restart(self):
        for field in self.details.fields:
            field.setText("")
            field.set_error(False)
        self.details.id_field.set_status("")
        self.details.feedback.clear_error()
        self.details.button.reset()
        self._pending = None
        self._steps.setCurrentIndex(0)

    # -- University ID availability (debounced) ------------------------------

    def _on_username_text_changed(self, _text):
        self._username_check_timer.stop()
        if self.username.text().strip():
            self._username_check_timer.start()
        else:
            self.details.id_field.set_status("")

    def _check_username(self):
        from .database import username_exists
        uname = self.username.text().strip()
        if not uname:
            self.details.id_field.set_status("")
            return
        try:
            taken = username_exists(uname)
        except Exception:
            logger.exception("University ID check failed")
            return
        if taken:
            self.details.id_field.set_status("Already registered", False)
        else:
            self.details.id_field.set_status("Available", True)

    def _update_rules(self, *_):
        pw, cpw = self.password.text(), self.confirm_password.text()
        self.details.feedback.set_states([len(pw) >= 6, bool(cpw) and pw == cpw])

    def _clear_error(self, field):
        field.set_error(False)
        if self.details.feedback.text():
            self.details.feedback.clear_error()
            self.details.refit()

    def _fail(self, field, message):
        if field is not None:
            field.set_error(True)
            field.edit.setFocus(QtCore.Qt.OtherFocusReason)
        self.details.feedback.set_error(message)
        self.details.refit()

    # -- step 1: details ----------------------------------------------------

    def _on_register(self):
        d = self.details
        if d.button.state != "idle":
            return
        for field in d.fields:
            field.set_error(False)
        d.feedback.clear_error()

        email = self.email.text().strip()
        first = self.first_name.text().strip()
        last = self.last_name.text().strip()
        uname = self.username.text().strip()
        pw = self.password.text()
        cpw = self.confirm_password.text()

        if not first:
            return self._fail(d.first_field, "Enter your first name.")
        if not last:
            return self._fail(d.last_field, "Enter your last name.")
        if not uname:
            return self._fail(d.id_field, "Enter your University ID.")
        if not email:
            return self._fail(d.email_field, "Enter your university email.")
        if len(pw) < 6:
            return self._fail(d.pw_field, "Use at least 6 characters for the password.")
        if pw != cpw:
            return self._fail(d.confirm_field, "The two passwords don't match.")

        from .database import username_exists, email_exists
        try:
            if username_exists(uname):
                return self._fail(d.id_field, "This University ID is already registered.")
            if email_exists(email):
                return self._fail(d.email_field, "An account with this email already exists.")
        except Exception as exc:
            logger.exception("Account lookup failed")
            return self._fail(None, "Couldn't check the account database: %s" % exc)

        self._pending = (email, first, last, uname, pw, cpw)
        d.button.set_busy("Sending code")
        d.busy(True)
        soon(self, 120, lambda: self._send_code(email))

    def _send_code(self, email):
        from .email_service import send_otp
        try:
            ok, message = send_otp(email)
        except Exception as exc:
            logger.exception("Sending the code failed")
            ok, message = False, "Couldn't send the code: %s" % exc
        d = self.details
        d.busy(False)
        d.button.reset()
        if not ok:
            return self._fail(None, message)
        self.code_step.start(email)
        self._steps.setCurrentIndex(1)
        self.step_changed.emit()

    # -- step 2: the code ---------------------------------------------------

    def _create_account(self):
        email, first, last, uname, pw, cpw = self._pending
        try:
            register_user(email, first, last, uname, pw, cpw)
        except Exception as exc:
            if not isinstance(exc, ValueError):
                logger.exception("Creating the account failed")
            self.code_step.verify_btn.reset()
            self.code_step.show_error(str(exc))
            return
        try:
            from .email_service import send_registration_confirmation
            send_registration_confirmation(email, uname)
        except Exception:
            logger.exception("Welcome email failed")
        self.code_step.verify_btn.set_done("Account created")
        soon(self, 800, lambda: self._finish(uname))

    def _finish(self, uname):
        self._pending = None
        self.account_created.emit(uname)
        self.registered.emit()

    def _edit_details(self):
        self.code_step.cancel()
        self._steps.setCurrentIndex(0)
        self.step_changed.emit()
        self.details.email_field.edit.setFocus(QtCore.Qt.OtherFocusReason)
        self.details.email_field.edit.selectAll()

    def cancel(self):
        if self._steps.currentIndex() == 1:
            self.code_step.cancel()

    def _leave(self):
        self.cancel()
        self.registered.emit()


# ======================================================================
# Reset password: identity, code, new password
# ======================================================================

class _ResetIdentity(_Step):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.back_link = _back_link()
        self.add(_top_right(self.back_link))
        self.add(StepBar(1, 3), 14)
        self.add(title_label("Reset your password"), 14)
        self.add(subtitle_label("Enter your University ID and the email on your "
                                "account. We'll send you a code."), 7)
        self.notice = self.add(NoticeBanner(), 14)
        self.set_row_visible(self.notice, False)
        self.id_field = self.add(LoginField("University ID"), 14)
        self.email_field = self.add(LoginField("Email"), 10)
        self.button = self.add(LoginButton("Send code"), 18)
        self.first_focus = self.id_field

    def focus_first(self):
        field = self.email_field if self.id_field.text() else self.id_field
        field.edit.setFocus(QtCore.Qt.OtherFocusReason)

    def show_error(self, message):
        self.notice.show_error(message)
        self.set_row_visible(self.notice, True)
        self.refit()

    def clear_error(self):
        self.id_field.set_error(False)
        self.email_field.set_error(False)
        if self.notice.kind is not None:
            self.notice.clear()
            self.set_row_visible(self.notice, False)
            self.refit()


class _ResetNewPassword(_Step):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.back_link = _back_link()
        self.add(_top_right(self.back_link))
        self.add(StepBar(3, 3), 14)
        self.add(title_label("Set a new password"), 14)
        self.add(StatusChip("Email verified"), 14)
        self.new_field = self.add(LoginField("New password", password=True), 14)
        self.confirm_field = self.add(LoginField("Confirm new password", password=True), 10)
        self.feedback = self.add(ChecksLine(["At least 6 characters", "Passwords match"]), 9)
        self.button = self.add(LoginButton("Set new password"), 16)
        self.first_focus = self.new_field


class PasswordResetFlow(QtWidgets.QWidget):
    """Reset a password in three steps inside the card."""

    back_requested = QtCore.pyqtSignal()
    password_reset = QtCore.pyqtSignal(str)   # University ID of the account
    step_changed = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self._steps = PageStack()
        box.addWidget(self._steps)
        self.identity = _ResetIdentity()
        self.code_step = CodeStep(2, 3)
        self.new_password = _ResetNewPassword()
        for step in (self.identity, self.code_step, self.new_password):
            self._steps.addWidget(step)
        self._username = ""
        self._email = ""

        i, n = self.identity, self.new_password
        i.back_link.clicked.connect(self._leave)
        i.button.clicked.connect(self._on_send)
        i.id_field.edit.returnPressed.connect(i.email_field.edit.setFocus)
        i.email_field.edit.returnPressed.connect(self._on_send)
        for field in (i.id_field, i.email_field):
            field.edit.textEdited.connect(lambda _t: i.clear_error())
        self.code_step.back.connect(self._leave)
        self.code_step.change_email.connect(self._edit_identity)
        self.code_step.verified.connect(self._on_verified)
        n.back_link.clicked.connect(self._leave)
        n.button.clicked.connect(self._on_set_password)
        n.new_field.edit.returnPressed.connect(n.confirm_field.edit.setFocus)
        n.confirm_field.edit.returnPressed.connect(self._on_set_password)
        for field in (n.new_field, n.confirm_field):
            field.edit.textChanged.connect(self._update_rules)
            field.edit.textEdited.connect(lambda _t, f=field: self._clear_error(f))

    @property
    def card_width(self):
        return self.leaf().card_width

    def leaf(self):
        return self._steps.currentWidget()

    def rows(self):
        return self.leaf().rows()

    def focus_first(self):
        self.leaf().focus_first()

    def current_step(self):
        return self._steps.currentIndex() + 1

    def restart(self, prefill_id=""):
        i, n = self.identity, self.new_password
        i.clear_error()
        i.id_field.setText(prefill_id)
        i.email_field.setText("")
        i.button.reset()
        for field in (n.new_field, n.confirm_field):
            field.setText("")
            field.set_error(False)
        n.feedback.clear_error()
        n.button.reset()
        self._username = self._email = ""
        self._steps.setCurrentIndex(0)

    def _go(self, index):
        self._steps.setCurrentIndex(index)
        self.step_changed.emit()

    # -- step 1 -------------------------------------------------------------

    def _on_send(self):
        i = self.identity
        if i.button.state != "idle":
            return
        i.clear_error()
        uname = i.id_field.text().strip()
        email = i.email_field.text().strip()
        if not uname or not email:
            i.id_field.set_error(not uname)
            i.email_field.set_error(not email)
            i.show_error("Enter your University ID and the email on your account.")
            return
        from .database import account_matches
        try:
            matches = account_matches(uname, email)
        except Exception as exc:
            logger.exception("Account lookup failed")
            i.show_error("Couldn't check the account database: %s" % exc)
            return
        if not matches:
            i.id_field.set_error(True)
            i.email_field.set_error(True)
            i.show_error("No account matches that University ID and email.")
            return
        i.button.set_busy("Sending code")
        i.busy(True)
        soon(self, 120, lambda: self._send_code(uname, email))

    def _send_code(self, uname, email):
        from .email_service import send_otp
        try:
            ok, message = send_otp(email)
        except Exception as exc:
            logger.exception("Sending the code failed")
            ok, message = False, "Couldn't send the code: %s" % exc
        i = self.identity
        i.busy(False)
        i.button.reset()
        if not ok:
            i.show_error(message)
            return
        self._username, self._email = uname, email
        self.code_step.start(email)
        self._go(1)

    # -- step 2 -------------------------------------------------------------

    def _on_verified(self):
        self.code_step.verify_btn.set_done("Verified")
        soon(self, 450, lambda: self._go(2))

    def _edit_identity(self):
        self.code_step.cancel()
        self._go(0)
        self.identity.email_field.edit.setFocus(QtCore.Qt.OtherFocusReason)
        self.identity.email_field.edit.selectAll()

    # -- step 3 -------------------------------------------------------------

    def _update_rules(self, *_):
        n = self.new_password
        pw, cpw = n.new_field.text(), n.confirm_field.text()
        n.feedback.set_states([len(pw) >= 6, bool(cpw) and pw == cpw])

    def _clear_error(self, field):
        n = self.new_password
        field.set_error(False)
        if n.feedback.text():
            n.feedback.clear_error()
            n.refit()

    def _fail(self, field, message):
        n = self.new_password
        if field is not None:
            field.set_error(True)
            field.edit.setFocus(QtCore.Qt.OtherFocusReason)
        n.feedback.set_error(message)
        n.refit()

    def _on_set_password(self):
        n = self.new_password
        if n.button.state != "idle":
            return
        pw, cpw = n.new_field.text(), n.confirm_field.text()
        if len(pw) < 6:
            return self._fail(n.new_field, "Use at least 6 characters for the password.")
        if pw != cpw:
            return self._fail(n.confirm_field, "The two passwords don't match.")
        try:
            reset_password(self._username, self._email, pw)
        except Exception as exc:
            if not isinstance(exc, ValueError):
                logger.exception("Password reset failed")
            return self._fail(None, str(exc))
        try:
            from .email_service import send_password_reset_confirmation
            send_password_reset_confirmation(self._email)
        except Exception:
            logger.exception("Reset confirmation email failed")
        n.button.set_done("Password updated")
        uname = self._username
        soon(self, 800, lambda: self.password_reset.emit(uname))

    # -- leaving ------------------------------------------------------------

    def cancel(self):
        if self._steps.currentIndex() == 1:
            self.code_step.cancel()

    def _leave(self):
        self.cancel()
        self.back_requested.emit()


# ======================================================================
# The window
# ======================================================================

class LoginDialog(QtWidgets.QDialog):
    """Sign-in window: the lab photograph with a glass card in the middle.

    ``animate=False`` builds it without motion (offscreen previews, tests):
    every step then happens at once.
    """

    def __init__(self, parent=None, animate=True):
        super().__init__(parent)
        self.setWindowTitle("JV Analyzer")
        self.setFixedSize(*WINDOW_SIZE)
        self._logged_in_user = None
        self._animate = animate
        self._busy = False
        self._opened = False
        self._build_ui()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.scene = LoginScene(_IMAGE_PATH)
        root.addWidget(self.scene)

        self.card = GlassCard(self.scene, animate=self._animate)
        m = GlassCard.MARGIN
        column = QtWidgets.QVBoxLayout(self.card)
        column.setContentsMargins(32 + m, 28 + m, 32 + m, 22 + m)
        column.setSpacing(0)
        self.stacked = PageStack()
        column.addWidget(self.stacked)

        self._sign_in = _SignInPage()
        self._registration = RegistrationForm()
        self._reset = PasswordResetFlow()
        self.stacked.addWidget(self._sign_in)
        self.stacked.addWidget(self._registration)
        self.stacked.addWidget(self._reset)
        self.card.set_width_source(lambda: self._leaf().card_width)

        # Names the rest of the app (and older tests) bind to.
        page = self._sign_in
        self.login_username = page.id_field.edit
        self.login_password = page.pw_field.edit
        self.login_btn = page.button
        self.login_feedback = page.notice
        self.register_nav_btn = page.register_link
        self.forgot_pw_btn = page.forgot_link

        self.login_btn.clicked.connect(self._on_login)
        self.login_username.returnPressed.connect(self.login_password.setFocus)
        self.login_password.returnPressed.connect(self._on_login)
        self.login_username.textEdited.connect(self._clear_login_error)
        self.login_password.textEdited.connect(self._clear_login_error)
        self.register_nav_btn.clicked.connect(self._show_registration)
        self.forgot_pw_btn.clicked.connect(self._on_forgot_password)
        self._registration.registered.connect(self._show_login)
        self._registration.account_created.connect(self._after_account_created)
        self._registration.step_changed.connect(self._after_page_change)
        self._reset.back_requested.connect(self._show_login)
        self._reset.password_reset.connect(self._after_password_reset)
        self._reset.step_changed.connect(self._after_page_change)

        self.scene.set_corner(self._build_language_box())

        self.admin_shortcut = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+Shift+A"), self
        )
        self.admin_shortcut.activated.connect(self._toggle_admin_controls)

    def _build_language_box(self):
        lang = QtWidgets.QComboBox()
        lang.addItems(["English (UK)", "Deutsch"])
        lang.setFont(font(12))
        lang.setCursor(QtCore.Qt.PointingHandCursor)
        lang.setStyleSheet(
            "QComboBox { color: %s; background: transparent; border: none;"
            " padding: 2px 4px; }"
            "QComboBox:hover { color: %s; }"
            "QComboBox::drop-down { border: none; width: 12px; }"
            "QComboBox QAbstractItemView { background: %s; color: %s;"
            " border: 1px solid %s; selection-background-color: %s;"
            " padding: 4px; }"
            % (rgba(T.LOGIN_TEXT, 0.7), T.LOGIN_TEXT, T.LOGIN_GLASS_TOP,
               T.LOGIN_TEXT, rgba(T.LOGIN_TEXT, 0.12), T.LOGIN_BUTTON_BOTTOM)
        )
        return lang

    # -------------------------------------------------------------------
    # Opening
    # -------------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        if self._opened:
            return
        self._opened = True
        self.card.refit(animate=False)
        if self._animate:
            self.scene.play_intro()
            self.card.play_entrance(self._leaf().rows())
        self._soon(0, self._leaf().focus_first)

    def _leaf(self):
        return self.stacked.currentWidget().leaf()

    def _soon(self, ms, fn):
        # The dialog sits above the card, so soon() cannot find the card's
        # motion setting from here; use the dialog's own.
        if self._animate:
            later(self, ms, fn)
        else:
            fn()

    # -------------------------------------------------------------------
    # Navigation
    # -------------------------------------------------------------------

    def _go(self, index):
        if self.stacked.currentIndex() == index:
            return
        self.stacked.setCurrentIndex(index)
        self._after_page_change()

    def _after_page_change(self):
        """A new page or step is showing: resize the card, bring the rows
        in, and put the cursor in the first field."""
        self.card.refit()
        self.card.stagger(self._leaf().rows())
        self._soon(0, self._leaf().focus_first)

    def _show_registration(self):
        self._registration.restart()
        self._go(1)

    def _show_login(self):
        self._go(0)

    def _on_forgot_password(self):
        self._reset.restart(prefill_id=self.login_username.text().strip())
        self._go(2)

    def _back_to_sign_in(self):
        flow = self.stacked.currentWidget()
        if hasattr(flow, "cancel"):
            flow.cancel()
        self._go(0)

    def _toggle_admin_controls(self):
        hidden = self.register_nav_btn.isHidden()
        self.register_nav_btn.setVisible(hidden)
        self.forgot_pw_btn.setVisible(hidden)
        self._sign_in.set_row_visible(self._sign_in.links, hidden)
        self.card.refit()

    def keyPressEvent(self, event):
        # Esc inside a flow goes back to sign-in; on sign-in it closes the
        # window (and the app), as before.
        if event.key() == QtCore.Qt.Key_Escape and self.stacked.currentIndex() != 0:
            self._back_to_sign_in()
            return
        super().keyPressEvent(event)

    def _after_account_created(self, uname):
        self._return_with(uname, "Account created. Sign in with your new password.")

    def _after_password_reset(self, uname):
        self._return_with(uname, "Password updated. Sign in with your new password.")

    def _return_with(self, uname, message):
        page = self._sign_in
        page.id_field.setText(uname)
        page.pw_field.setText("")
        page.id_field.set_error(False)
        page.pw_field.set_error(False)
        page.notice.show_success(message)
        page.set_row_visible(page.notice, True)
        self._go(0)

    # -------------------------------------------------------------------
    # Signing in
    # -------------------------------------------------------------------

    def _clear_login_error(self, *_):
        page = self._sign_in
        page.id_field.set_error(False)
        page.pw_field.set_error(False)
        if page.notice.kind == "error":
            page.clear_notice()

    def _on_login(self):
        if self._busy:
            return
        page = self._sign_in
        username = self.login_username.text().strip()
        password = self.login_password.text()
        if not username or not password:
            page.id_field.set_error(not username)
            page.pw_field.set_error(not password)
            page.show_error("Enter your University ID and password.")
            (page.pw_field if username else page.id_field).edit.setFocus()
            return
        self._busy = True
        page.clear_notice()
        self.login_btn.set_busy("Signing in")
        self.card.set_busy(True)
        self._soon(120, lambda: self._finish_login(username, password))

    def _finish_login(self, username, password):
        page = self._sign_in
        problem = None
        try:
            ok = authenticate_user(username, password)
        except Exception as exc:   # never let a slot raise: it ends in qFatal
            logger.exception("Sign-in check failed")
            ok, problem = False, "Couldn't check your sign-in: %s" % exc
        self.card.set_busy(False)
        if not ok:
            self._busy = False
            self.login_btn.reset()
            page.id_field.set_error(problem is None)
            page.pw_field.set_error(problem is None)
            page.show_error(problem or "That University ID and password don't match. "
                                       "Check both and try again.")
            self.login_password.setFocus()
            self.login_password.selectAll()
            return
        SessionManager.start_session(username)
        self._logged_in_user = username
        self.login_btn.set_done("Signed in")
        self._soon(650, self._close_signed_in)

    def _close_signed_in(self):
        if not self._animate:
            self.accept()
            return
        fade = QtCore.QPropertyAnimation(self, b"windowOpacity", self)
        fade.setDuration(220)
        fade.setStartValue(1.0)
        fade.setEndValue(0.0)
        fade.setEasingCurve(QtCore.QEasingCurve.InCubic)
        fade.finished.connect(self.accept)
        fade.start()
        self._fade = fade

    def get_logged_in_user(self) -> str:
        return self._logged_in_user


# ======================================================================
# Public entry point
# ======================================================================

def show_login_dialog(parent=None) -> str:
    """Show the login dialog.  Returns the username on success, or None."""
    dialog = LoginDialog(parent)
    if dialog.exec_() == QtWidgets.QDialog.Accepted:
        return dialog.get_logged_in_user()
    return None
