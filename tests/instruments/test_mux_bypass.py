"""
The MUX bypass (GitHub issue 21): a cell wired straight to the Keithley.

The manager is the single place that knows about the bypass. While it is on,
``mux`` reads None, ``connect_mux()`` opens nothing, and the release step
switches every relay off before closing the port - a relay left on would put
a pixel in parallel with the cell clipped onto the Keithley.
"""
import threading

import pytest

from solarjv_analyzer.instruments.instrument_manager import InstrumentManager
from solarjv_analyzer.instruments.mux_controller import MuxController


class _FakeSerial:
    def __init__(self):
        self.is_open = True
        self.port = "COM7"

    def close(self):
        self.is_open = False


class _RelayMux:
    """A MUX double that records which relays were switched off."""

    def __init__(self, fail_on=()):
        self.ser = _FakeSerial()
        self.off = []
        self.fail_on = set(fail_on)
        self.connect_calls = 0

    def connect(self):
        self.connect_calls += 1
        self.ser.is_open = True

    def open_all(self, channels=range(1, 7)):
        return MuxController.open_all(self, channels)

    def deselect_channel(self, channel):
        if channel in self.fail_on:
            raise RuntimeError("write failed")
        self.off.append(channel)

    def close(self):
        self.ser.close()


@pytest.fixture
def no_port_probe(monkeypatch):
    monkeypatch.setattr(
        "solarjv_analyzer.instruments.port_resolver.refresh_if_unconfirmed",
        lambda busy_ports=None: None)


def test_bypass_hides_the_mux_at_once():
    mgr = InstrumentManager()
    held = _RelayMux()
    mgr.mux = held
    mgr.set_mux_bypass(True)
    assert mgr.mux_bypassed
    assert mgr.mux is None, "a run could still switch the MUX"
    assert not mgr.is_mux_alive()
    mgr.set_mux_bypass(False)
    assert mgr.mux is held, "unticking before the release must give it back"


def test_connect_mux_opens_nothing_while_bypassed(monkeypatch, no_port_probe):
    mgr = InstrumentManager()
    mgr.set_mux_bypass(True)

    def _must_not_build(port):
        raise AssertionError("a MUX was opened during a bypass")

    monkeypatch.setattr(
        "solarjv_analyzer.instruments.instrument_manager.MuxController",
        _must_not_build)
    mgr.connect_mux()                       # no exception: a run can start
    assert mgr.mux is None


def test_release_switches_every_relay_off_then_closes():
    mgr = InstrumentManager()
    held = _RelayMux()
    mgr.mux = held
    mgr.set_mux_bypass(True)
    assert mgr.release_mux_for_bypass() == []
    assert held.off == [1, 2, 3, 4, 5, 6]
    assert not held.ser.is_open
    mgr.set_mux_bypass(False)
    assert mgr.mux is None, "the released MUX must not come back"


def test_release_reports_relays_it_could_not_switch_off():
    mgr = InstrumentManager()
    held = _RelayMux(fail_on={3})
    mgr.mux = held
    mgr.set_mux_bypass(True)
    assert mgr.release_mux_for_bypass() == [3]
    assert held.off == [1, 2, 4, 5, 6], "one failure stopped the rest"
    assert not held.ser.is_open


def test_release_does_nothing_once_unticked():
    mgr = InstrumentManager()
    held = _RelayMux()
    mgr.mux = held
    mgr.set_mux_bypass(True)
    mgr.set_mux_bypass(False)
    assert mgr.release_mux_for_bypass() == []
    assert held.off == [] and held.ser.is_open
    assert mgr.mux is held


def test_a_mux_opened_mid_tick_is_released_in_full(monkeypatch, no_port_probe):
    """The monitor thread can be opening the port when the box is ticked.
    Relays latch, so the new MUX gets every relay switched off, not just a
    close."""
    mgr = InstrumentManager()
    fresh = _RelayMux()

    def _build(port):
        mgr.set_mux_bypass(True)            # the tick lands mid-connect
        return fresh

    monkeypatch.setattr(
        "solarjv_analyzer.instruments.instrument_manager.MuxController", _build)
    mgr.connect_mux()
    assert fresh.off == [1, 2, 3, 4, 5, 6]
    assert not fresh.ser.is_open
    mgr.set_mux_bypass(False)
    assert mgr.mux is None


def test_a_port_still_being_released_is_never_probed():
    mgr = InstrumentManager()
    mgr.mux = _RelayMux()
    mgr.set_mux_bypass(True)
    assert "COM7" in mgr._ports_in_use()


def test_quitting_closes_a_hidden_mux():
    mgr = InstrumentManager()
    held = _RelayMux()
    mgr.mux = held
    mgr.set_mux_bypass(True)
    mgr.disconnect_mux()
    assert not held.ser.is_open


def test_effective_channels_is_the_one_cell_when_bypassed():
    mgr = InstrumentManager()
    assert mgr.effective_channels([2, 4, 6]) == [2, 4, 6]
    mgr.set_mux_bypass(True)
    assert mgr.effective_channels([2, 4, 6]) == [1]
    assert mgr.effective_channels([]) == [1]


def test_mux_controller_open_all_sends_every_off_command(monkeypatch):
    mux = MuxController(port="COM99")
    sent = []
    monkeypatch.setattr(mux, "_send_hex", sent.append)
    assert mux.open_all() == []
    assert sent == [f"AA010{p}000100BB" for p in range(6)]


def test_release_and_connect_do_not_interleave(monkeypatch, no_port_probe):
    """A connect on another thread waits for a release in progress."""
    mgr = InstrumentManager()
    held = _RelayMux()
    mgr.mux = held
    mgr.set_mux_bypass(True)
    mgr._mux_lock.acquire()
    done = threading.Event()

    def _connect():
        mgr.set_mux_bypass(False)
        mgr.connect_mux()
        done.set()

    t = threading.Thread(target=_connect)
    t.start()
    assert not done.wait(0.2), "connect ran while the lock was held"
    mgr._mux_lock.release()
    t.join(2)
    assert done.is_set()
