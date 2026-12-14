"""
How a channel is named in file names and reports, including the MUX bypass.

With "Bypass MUX" ticked the cell is wired straight to the Keithley: there is
no MUX and no pixel number. Internally that cell is still channel 1, so
colours, dictionary keys and the procedures' ``active_channel`` keep working;
only the text changes. File names say ``direct`` instead of ``chN`` and the
report's Channel field says ``Direct``, so the data can never be taken for
pixel 1 of a multi-pixel substrate.

Every place that writes or reads a channel label goes through these helpers,
so a "Direct" report written today loads back as the one cell it is.
"""

#: The internal channel number of the directly wired cell.
DIRECT_CHANNEL = 1

#: The Channel field of a report written with the MUX bypassed.
DIRECT_LABEL = "Direct"

#: The value of the "MUX" line in [[ EXPERIMENTAL PARAMETERS ]].
MUX_BYPASSED_TEXT = "bypassed (direct)"


def channel_label(channel, direct: bool) -> str:
    """The Channel field: ``"Direct"`` when bypassed, else ``"3"``."""
    return DIRECT_LABEL if direct else str(channel)


def channel_file_tag(channel, direct: bool) -> str:
    """The file-name tag: ``"direct"`` when bypassed, else ``"ch3"``."""
    return DIRECT_LABEL.lower() if direct else f"ch{channel}"


def parse_channel_label(text) -> int:
    """The channel number in a report's Channel field.

    ``"Direct"`` (any case) is the directly wired cell; anything else must be
    an integer and raises ``ValueError`` otherwise, as ``int()`` does.
    """
    token = str(text).strip()
    if token.lower() == DIRECT_LABEL.lower():
        return DIRECT_CHANNEL
    return int(token)
