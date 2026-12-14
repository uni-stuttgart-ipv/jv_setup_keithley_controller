"""Channel labels in file names and reports, including the MUX bypass."""
import pytest

from solarjv_analyzer.utils.channel_label import (
    DIRECT_CHANNEL, channel_file_tag, channel_label, parse_channel_label,
)


def test_labels_for_a_mux_channel_are_unchanged():
    assert channel_label(3, False) == "3"
    assert channel_file_tag(3, False) == "ch3"


def test_labels_for_a_direct_cell():
    assert channel_label(1, True) == "Direct"
    assert channel_file_tag(1, True) == "direct"


@pytest.mark.parametrize("text, expected",
                         [("4", 4), (" 2 ", 2), ("Direct", DIRECT_CHANNEL),
                          ("direct", DIRECT_CHANNEL)])
def test_parse_reads_back_what_was_written(text, expected):
    assert parse_channel_label(text) == expected


def test_parse_still_rejects_junk():
    with pytest.raises(ValueError):
        parse_channel_label("Forward")
