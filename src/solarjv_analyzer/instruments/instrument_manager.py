"""
Instrument manager – live hardware only.

The `simulation` parameter is kept for compatibility with existing calls
but is ignored. All connections are to real instruments.

Session ownership
-----------------
Exactly ONE ``InstrumentManager`` should exist per process: ``main.py``
creates it and passes the same object to the calibration window and the
main window. Copying an instrument *object* from one manager into another
used to leave two owners for one VISA session — whichever disconnected
first invalidated the handle the other was still holding, and the survivor
had no way to notice (see ``visa_session_open`` below).

MUX bypass
----------
A tandem (or any single cell) can be wired straight to the Keithley with no
MUX. ``set_mux_bypass(True)`` makes the manager the one place that knows:
``mux`` reads ``None`` from that moment, ``connect_mux()`` opens nothing (it
only waits for a release still in progress), and
``release_mux_for_bypass()`` (run off the GUI thread) switches every relay
off and closes the port. Every run type already reads ``manager.mux`` and
calls ``connect_mux()``, so none of them needs its own bypass check - and a
run started while the relays are still being released cannot pick the MUX
up either. The flag is never saved: logout clears it.
"""

import logging
import threading

from .mux_controller import MuxController

log = logging.getLogger(__name__)


def visa_session_open(instrument) -> bool:
    """Return True when `instrument`'s VISA session is still usable.

    PyVISA invalidates a resource's ``session`` attribute on ``close()`` —
    reading it afterwards raises ``InvalidSession``. Probing it is free (no
    I/O, no instrument state change), unlike querying ``*IDN?``, so this is
    safe to call from the GUI thread and from status-light refreshes.

    A non-VISA instrument (test double, simulated stub) has no adapter
    connection to probe and is reported as usable.
    """
    if instrument is None:
        return False
    connection = getattr(getattr(instrument, "adapter", None), "connection", None)
    if connection is None:
        return True
    try:
        _ = connection.session
    except Exception:
        return False
    return True


def get_keithley(address: str):
    """
    Connect to a real Keithley 2400.

    Raises:
        Exception: if the connection or initialisation fails.
    """
    from pymeasure.adapters import VISAAdapter
    from pymeasure.instruments.keithley import Keithley2400

    adapter = VISAAdapter(address)
    try:
        instrument = Keithley2400(adapter)
        instrument.reset()
        instrument.apply_voltage(compliance_current=0.1)
        instrument.measure_current()
        _ = instrument.id
    except Exception:
        # Do not leak the VISA session (and, on serial transports, the COM
        # port) when initialisation fails part-way — a leaked session makes
        # the next connection attempt fail with "resource busy".
        try:
            adapter.close()
        except Exception:
            pass
        raise
    log.info(f"Connected real Keithley2400 at {address}")
    return instrument


class InstrumentManager:
    """
    Manages the lifecycle (connection, disconnection) of real instruments only.
    """

    def __init__(self):
        self._mux = None
        self._mux_bypassed = False
        # Held while the MUX is being connected or released, so a connect and
        # a bypass release on different threads cannot interleave.
        self._mux_lock = threading.RLock()
        # Relays a release on another thread could not switch off, kept until
        # the window's own release call collects them (see connect_mux()).
        self._release_failures = []
        self.keithley = None

    # ------------------------------------------------------------------
    # MUX bypass
    # ------------------------------------------------------------------
    @property
    def mux(self):
        """The MUX to switch channels with - ``None`` while bypassed.

        A MUX still held during the bypass (its relays being released) is
        hidden, so no run, procedure ``startup()`` or status check can use it.
        """
        return None if self._mux_bypassed else self._mux

    @mux.setter
    def mux(self, value):
        self._mux = value

    @property
    def mux_bypassed(self) -> bool:
        """True while the cell is wired straight to the Keithley."""
        return self._mux_bypassed

    def set_mux_bypass(self, on: bool) -> None:
        """Turn the bypass on or off. No I/O, so safe on the GUI thread.

        Turning it on hides the MUX at once; call ``release_mux_for_bypass()``
        on a worker thread afterwards to switch the relays off and close the
        port. Turning it off lets the next run connect the MUX as usual.
        """
        if on and not self._mux_bypassed:
            self._release_failures = []
        self._mux_bypassed = bool(on)

    def release_mux_for_bypass(self) -> list:
        """Switch every MUX relay off, then close the port. Worker thread only.

        Returns the channels whose relay could not be switched off (empty when
        all went off, or when there was no MUX). Does nothing if the bypass was
        turned off again before this ran. If another thread already released
        the MUX (see ``connect_mux()``), returns what that release could not
        switch off, so the operator still hears about it.
        """
        with self._mux_lock:
            mux = self._mux
            if not self._mux_bypassed or mux is None:
                failed, self._release_failures = self._release_failures, []
                return failed
            failed = []
            # A MuxController whose connect() failed has `ser` None: no port
            # was ever opened, so no relay can be on and there is nothing to
            # send. Trying would report all six relays as stuck.
            never_opened = hasattr(mux, "ser") and mux.ser is None
            if not never_opened and self._port_open(mux):
                failed = mux.open_all()
            try:
                mux.close()
            except Exception as e:                     # noqa: BLE001
                log.error(f"Error closing MUX for bypass: {e}")
            self._mux = None
            log.info("MUX released for bypass (relays off, port closed).")
            return failed

    # ------------------------------------------------------------------
    # Liveness
    # ------------------------------------------------------------------
    def _ports_in_use(self) -> set:
        """COM ports this manager currently holds open.

        Handed to the resolver so it never probes them: opening a busy port
        fails, which would be read as "not the Keithley" and could move a live
        connection onto a different port.
        """
        from .port_resolver import _visa_to_com

        in_use = set()
        # The held MUX, even while bypassed: its port is still open until the
        # release finishes, and probing a busy port reads as "not the MUX".
        port = getattr(getattr(self._mux, "ser", None), "port", None)
        if port:
            in_use.add(str(port).upper())
        if self.keithley is not None:
            connection = getattr(getattr(self.keithley, "adapter", None),
                                 "connection", None)
            name = getattr(connection, "resource_name", "") or ""
            com = _visa_to_com(name)
            if com:
                in_use.add(com.upper())
        return in_use

    def is_keithley_alive(self) -> bool:
        """True when a Keithley is held AND its VISA session is still open.

        Use this — never ``keithley is not None`` — for status lights and
        readiness gates: a closed session leaves the attribute set, so the
        plain None check reports "connected" for an unusable instrument.
        """
        return visa_session_open(self.keithley)

    @staticmethod
    def _port_open(mux) -> bool:
        """True when `mux`'s serial port is still open (doubles: always)."""
        serial_port = getattr(mux, "ser", None)
        if serial_port is None:
            return True
        return bool(getattr(serial_port, "is_open", True))

    def is_mux_alive(self) -> bool:
        """True when a MUX is held and its serial port is still open.

        False while bypassed: the MUX is not in use, whatever its port says.
        """
        if self.mux is None:
            return False
        return self._port_open(self.mux)

    def _drop_stale_keithley(self) -> None:
        """Forget a Keithley whose session is already closed.

        Deliberately does NOT go through ``disconnect_keithley()``: that
        would attempt ``shutdown()`` writes on the dead session and bury the
        real cause under "Invalid session handle" errors.
        """
        if self.keithley is not None and not visa_session_open(self.keithley):
            log.warning("Keithley handle is stale (VISA session closed) - reconnecting.")
            self.keithley = None

    def _drop_stale_mux(self) -> None:
        """Forget a MUX whose serial port is already closed."""
        if self._mux is not None and not self._port_open(self._mux):
            log.warning("MUX handle is stale (serial port closed) - reconnecting.")
            self._mux = None

    # ------------------------------------------------------------------
    # Connect / disconnect
    # ------------------------------------------------------------------
    def connect_mux(self, simulation=False):
        """
        Connect to the real multiplexer.

        Args:
            simulation: Ignored (kept for compatibility). Always uses real hardware.

        Does nothing while the MUX is bypassed - except wait for a release
        still switching relays off (at most ~3 s), so a run started straight
        after the bypass never sources the Keithley through a relay that is
        still closed. Only a wait on a lock, never serial I/O on this thread.
        """
        if self._mux_bypassed:
            with self._mux_lock:
                return
        with self._mux_lock:
            self._connect_mux_locked()
            if self._mux_bypassed:
                # Ticked while the port was being opened (the monitor and the
                # startup preconnect connect off the GUI thread). Relays can
                # latch on from an earlier session, so release it in full,
                # and keep any relay that stayed on for the window to report.
                failed = self.release_mux_for_bypass()
                if failed:
                    log.error(f"MUX relays {failed} could not be switched off.")
                    self._release_failures = failed

    def _connect_mux_locked(self):
        self._drop_stale_mux()
        if self._mux:
            return
        # The port is resolved at startup, not read from config.py: config.py
        # ships inside the packaged app and COM numbers change on their own.
        # `active_mux_port()` falls back to config when nothing was resolved.
        from .port_resolver import active_mux_port, refresh_if_unconfirmed
        # If startup could only fall back to config.py, try again now — the
        # adapter may simply have been plugged in since. Enumeration only; it
        # never opens a port, so this is safe on the GUI thread.
        refresh_if_unconfirmed(busy_ports=self._ports_in_use())
        # Held only once the port is open. Storing it first left a controller
        # with no port after a failed connect; it read as alive, so the next
        # connect_mux() kept it and every channel switch then failed.
        mux = MuxController(port=active_mux_port())
        mux.connect()
        self._mux = mux

    def connect_keithley(self, simulation=False):
        """
        Connect to the real Keithley 2400.

        Args:
            simulation: Ignored (kept for compatibility). Always uses real hardware.
        """
        self._drop_stale_keithley()
        if self.keithley:
            return
        # Resolved at startup — see connect_mux().
        from .port_resolver import active_keithley_resource, refresh_if_unconfirmed
        refresh_if_unconfirmed(busy_ports=self._ports_in_use())   # see connect_mux()
        self.keithley = get_keithley(address=active_keithley_resource())

    def disconnect_mux(self):
        """Disconnect the multiplexer and release the serial port.

        Closes a MUX hidden by the bypass too, so quitting never leaks a port.
        Waits (on a lock, at most ~3 s) for a bypass release still switching
        relays off: logout disconnects before the window waits for that
        release, and closing the port under it would leave relays on.
        """
        with self._mux_lock:
            if self._mux:
                try:
                    self._mux.close()
                except Exception as e:
                    log.error(f"Error disconnecting MUX: {e}")
                self._mux = None

    def disconnect_keithley(self):
        """Disconnect the Keithley and release the VISA resource."""
        if self.keithley:
            if not visa_session_open(self.keithley):
                # Already closed (e.g. by another teardown path) — dropping
                # the reference is all that is left to do. Attempting
                # shutdown() here only logs a misleading InvalidSession error.
                log.info("Keithley session already closed - releasing handle.")
                self.keithley = None
                return
            try:
                if hasattr(self.keithley, "shutdown"):
                    self.keithley.shutdown()
                # Close the VISA adapter to free the port
                if hasattr(self.keithley, "close"):
                    self.keithley.close()
                elif hasattr(self.keithley, "adapter") and hasattr(self.keithley.adapter, "close"):
                    self.keithley.adapter.close()
            except Exception as e:
                log.error(f"Error disconnecting Keithley: {e}")
            self.keithley = None
