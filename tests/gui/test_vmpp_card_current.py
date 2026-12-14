"""The Quick JV card's CURRENT variant: the hold current for SPC.

SPC holds a cell at a current (docs/plans/spc-mode.md, B1). The operator
gives the SIZE; the n-i-p / p-i-n architecture gives the SIGN:

    n-i-p generates in Q4 (V > 0, I < 0)  ->  held current is negative
    p-i-n generates in Q2 (V < 0, I > 0)  ->  held current is positive

A typed negative number is refused rather than abs()-ed: the sign is the
toggle's job, and silently discarding a minus the operator typed would hide
a misunderstanding that drives the cell the wrong way.

The default (voltage) card is pinned by test_spo_card_contract.py and
test_mpp_tab.py; the last test here checks it did not change.
"""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.gui.widgets import vmpp_card as vc  # noqa: E402
from solarjv_analyzer.gui.widgets.vmpp_card import VmppCard  # noqa: E402

CHANNEL = 2


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeWindow:
    """What the card reads from the main window, and nothing else."""

    def __init__(self, jv_architecture="n-i-p"):
        self.controller = SimpleNamespace(is_busy=False, spo_running=False,
                                          mpp_running=False)
        self.jv = {"device_area": 0.089, "compliance_current": 0.18,
                   "architecture": jv_architecture}
        self.params_tab = SimpleNamespace(get_parameters=lambda: dict(self.jv))
        self.analysis_settings_tab = SimpleNamespace(
            get_parameters=lambda: {"incident_power": 100.0})
        self.instrument_manager = SimpleNamespace(
            disconnect_keithley=lambda: None, disconnect_mux=lambda: None)
        self.update_instrument_lights = lambda: None


@pytest.fixture
def window():
    return FakeWindow()


@pytest.fixture
def card(app, window):
    c = VmppCard(window, title="Hold Current",
                 placeholder="Enter hold current", quantity="current",
                 channel_provider=lambda: CHANNEL)
    yield c
    c.deleteLater()


@pytest.fixture
def no_dialogs(monkeypatch):
    shown = []
    monkeypatch.setattr(vc.QtWidgets.QMessageBox, "warning",
                        lambda *a, **k: shown.append(a))
    return shown


def use_quick_jv(card, pin: bool):
    card.quick_jv_mode_button.click()
    card.architecture_toggle.blockSignals(True)   # no range dialog
    card.architecture_toggle.setChecked(pin)
    card.architecture_toggle.blockSignals(False)
    card._refresh_hold_hint()


def finish_quick_jv(card, **metrics):
    base = {"Voc": 2630.2, "Jsc": 0.018, "FF": 80.0, "EFF": 0.4,
            "Vmpp": 2484.7, "Impp": 1.530394e-06}
    base.update(metrics)
    proc = SimpleNamespace(analysis_results={CHANNEL: {"Forward": base}})
    card._on_quick_jv_finished(proc)


# --- entry and units --------------------------------------------------------

def test_the_current_card_offers_amps_milliamps_and_microamps(card):
    units = [card.vmpp_unit.itemText(i) for i in range(card.vmpp_unit.count())]
    assert units == ["A", "mA", "µA"]
    assert card.vmpp_unit.currentText() == "mA"
    assert card.quantity == "current"
    assert card.vmpp_badge.text() == "No Impp"


def test_n_i_p_holds_a_negative_current(card):
    use_quick_jv(card, pin=False)
    card.vmpp_input.setText("1.5")
    assert card.has_valid_current() is True
    assert card.current() == pytest.approx(-1.5e-3)


def test_p_i_n_holds_a_positive_current(card):
    use_quick_jv(card, pin=True)
    card.vmpp_input.setText("1.5")
    assert card.current() == pytest.approx(+1.5e-3)


def test_in_manual_mode_the_sign_follows_the_jv_tab(card, window):
    """Manual mode reads the cell description from the J-V Parameters tab,
    exactly as device_settings() already does for area and compliance."""
    card.vmpp_input.setText("1.5")
    window.jv["architecture"] = "p-i-n"
    assert card.current() == pytest.approx(+1.5e-3)
    window.jv["architecture"] = "n-i-p"
    assert card.current() == pytest.approx(-1.5e-3)


@pytest.mark.parametrize("text", ["-1.5", "abc", "", "nan", "inf"])
def test_a_typed_sign_or_a_non_number_is_refused(card, text):
    seen = []
    card.voltage_ready.connect(seen.append)
    card.vmpp_input.setText("2")
    card.vmpp_input.setText(text)

    assert card.has_valid_current() is False
    assert seen[-1] is False
    assert card.current(default=None) is None


def test_zero_is_open_circuit_and_valid(card):
    card.vmpp_input.setText("0")
    assert card.has_valid_current() is True
    assert card.current() == 0.0
    assert math.copysign(1.0, card.current()) == 1.0, "no -0.0 sent"
    assert "open circuit" in card.hold_hint.text()


def test_the_hint_shows_the_signed_current_that_will_be_held(card):
    use_quick_jv(card, pin=False)
    card.vmpp_input.setText("1.5")
    assert "-1.5 mA" in card.hold_hint.text()
    assert "n-i-p" in card.hold_hint.text()

    use_quick_jv(card, pin=True)
    assert "+1.5 mA" in card.hold_hint.text()
    assert "p-i-n" in card.hold_hint.text()


def test_changing_the_unit_keeps_the_same_current(card):
    card.vmpp_input.setText("1.5")
    card.vmpp_unit.setCurrentText("µA")
    assert card.vmpp_input.text() == "1500"
    assert abs(card.current()) == pytest.approx(1.5e-3)


def test_set_current_takes_a_size_in_amperes(card):
    card.set_current(2.5e-6)
    assert abs(card.current()) == pytest.approx(2.5e-6, rel=1e-9)
    with pytest.raises(ValueError):
        card.set_current(-2.5e-6)


# --- Quick JV ---------------------------------------------------------------

def test_quick_jv_fills_the_unrounded_impp(card, no_dialogs):
    """1.530394 uA must arrive as 1.530394 uA, not via Jmpp's 0.001 mA/cm2
    rounding (0.017 mA/cm2 would be 1.14 % low), and not cut to 4 decimals
    of mA (0.0015 mA would be 2 % low). The unit follows the size."""
    use_quick_jv(card, pin=False)

    finish_quick_jv(card)

    assert card.vmpp_unit.currentText() == "µA"
    assert abs(card.current()) == pytest.approx(1.530394e-06, rel=1e-6)
    assert card.current() < 0, "n-i-p"
    assert card.vmpp_badge.text() == "Quick JV"
    assert card.quick_jv_result_labels["Impp"].text() == "1.53039 µA"
    assert "Vmpp (V)" not in card.quick_jv_result_labels
    assert no_dialogs == []


def test_quick_jv_on_a_milliamp_cell_picks_milliamps(card, no_dialogs):
    use_quick_jv(card, pin=False)
    finish_quick_jv(card, Vmpp=789.4, Impp=0.019219589767741813)
    assert card.vmpp_unit.currentText() == "mA"
    assert abs(card.current()) == pytest.approx(0.019219589767741813, rel=1e-6)


def test_a_blanked_impp_is_not_filled(card, no_dialogs):
    """Behind the contact gate Impp is NaN. 'nan' parses as a float, so
    without a check it would become the setpoint."""
    use_quick_jv(card, pin=False)
    card.vmpp_input.setText("1.5")

    finish_quick_jv(card, Vmpp=float("nan"), Impp=float("nan"))

    assert card.vmpp_input.text() == "1.5", "the old entry is kept"
    assert card.vmpp_badge.text() == "Manual"
    assert "no maximum power point" in card.quick_jv_status.text().lower()
    assert no_dialogs, "the operator is told"


def test_a_polarity_mismatch_is_reported_not_blocked(card, no_dialogs, caplog):
    """Vmpp < 0 is a Q2 (p-i-n) curve; the card says n-i-p. Plan B1: the
    log says so, nothing is blocked, the toggle still decides the sign."""
    use_quick_jv(card, pin=False)

    with caplog.at_level("WARNING"):
        finish_quick_jv(card, Vmpp=-2484.7)

    assert card.current() < 0, "the toggle decides, not the sweep"
    assert "p-i-n" in card.quick_jv_status.text()
    assert any("quadrant" in r.message.lower() for r in caplog.records)


# --- the default card is untouched -----------------------------------------

def test_the_voltage_card_is_unchanged(app, window, no_dialogs):
    card = VmppCard(window, channel_provider=lambda: CHANNEL)
    try:
        assert card.quantity == "voltage"
        assert [card.vmpp_unit.itemText(i)
                for i in range(card.vmpp_unit.count())] == ["V", "mV"]
        assert card.vmpp_badge.text() == "No Vmpp"
        assert "Vmpp (V)" in card.quick_jv_result_labels
        assert card.hold_hint.isHidden()

        card.vmpp_input.setText("-0.72")
        assert card.voltage() == pytest.approx(-0.72)
        card.vmpp_unit.setCurrentText("mV")
        assert card.vmpp_input.text() == "-720"

        finish_quick_jv(card, Vmpp=-810.0)
        assert card.vmpp_input.text() == "-810"
        assert card.quick_jv_status.text() == "Vmpp found: -0.8100 V"
        assert no_dialogs == []
    finally:
        card.deleteLater()


# --- the voltage card must not hold "nan" ------------------------------------
#
# float("nan") and float("inf") parse, so a field holding either used to
# count as a valid voltage. A Quick JV on a dead contact (Vmpp blanked to NaN
# by the contact gate) filled "nan", showed the Quick JV badge and enabled
# Start; SPO or MPP would then send ":SOUR:VOLT nan".

@pytest.fixture
def vcard(app, window):
    c = VmppCard(window, channel_provider=lambda: CHANNEL)
    yield c
    c.deleteLater()


@pytest.mark.parametrize("text", ["nan", "inf", "-inf", "NaN"])
def test_a_non_finite_voltage_is_invalid(vcard, text):
    seen = []
    vcard.voltage_ready.connect(seen.append)
    vcard.vmpp_input.setText("-0.72")
    vcard.vmpp_input.setText(text)

    assert vcard.has_valid_voltage() is False
    assert seen[-1] is False, "Start must be disabled"
    assert vcard.voltage(default=0.0) == 0.0
    assert vcard.vmpp_badge.text() == "No Vmpp"


def test_a_blanked_vmpp_is_not_filled(vcard, no_dialogs):
    vcard.quick_jv_mode_button.click()
    vcard.vmpp_input.setText("-0.72")

    finish_quick_jv(vcard, Vmpp=float("nan"), Impp=float("nan"))

    assert vcard.vmpp_input.text() == "-0.72", "the old entry is kept"
    assert vcard.vmpp_badge.text() == "Manual"
    assert vcard.quick_jv_result_labels["Vmpp (V)"].text() == "—"
    assert "no maximum power point" in vcard.quick_jv_status.text().lower()
    assert no_dialogs, "the operator is told"


def test_set_voltage_refuses_a_non_finite_value(vcard):
    with pytest.raises(ValueError):
        vcard.set_voltage(float("nan"))
    assert vcard.vmpp_input.text() == ""
