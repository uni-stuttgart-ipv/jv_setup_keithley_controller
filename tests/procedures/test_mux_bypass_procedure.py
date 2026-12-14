"""JVProcedure and the MUX bypass (issue 21).

pymeasure's Worker calls check_parameters() before every J-V run and refuses
any parameter that is None - including the MUX. With the MUX bypassed there
is deliberately none, so the check lets that one through; without the bypass
a missing MUX is still refused.
"""
from unittest import mock

import pytest

from solarjv_analyzer.procedures.jv_procedure import JVProcedure


class _Manager:
    def __init__(self, bypassed):
        self.mux_bypassed = bypassed
        self.mux = None
        self.keithley = None


def test_no_mux_is_accepted_while_bypassed():
    proc = JVProcedure(mux=None, manager=_Manager(True))
    proc.check_parameters()


def test_no_mux_is_still_refused_without_the_bypass():
    proc = JVProcedure(mux=None, manager=_Manager(False))
    with pytest.raises(NameError):
        proc.check_parameters()


def test_other_missing_parameters_are_still_refused_while_bypassed():
    proc = JVProcedure(mux=None, manager=_Manager(True))
    proc.sweep_direction = None
    with pytest.raises(NameError):
        proc.check_parameters()


def test_a_mock_manager_is_not_mistaken_for_a_bypass():
    """A MagicMock's attributes are truthy; only a real True counts."""
    proc = JVProcedure(mux=None, manager=mock.MagicMock())
    assert proc.mux_bypassed is False


def test_report_rows_name_the_direct_cell():
    bypassed = JVProcedure(mux=None, manager=_Manager(True))
    assert bypassed._channel_rows(1) == {
        "Channel": ("Direct", ""), "MUX": ("bypassed (direct)", "")}
    normal = JVProcedure(mux=None, manager=_Manager(False))
    assert normal._channel_rows(4) == {"Channel": ("4", "")}
