"""
Combined JV + MPP Tab

Provides a single-tab workflow where the user configures JV sweep parameters
and MPP tracker settings together, then clicks one button to run everything:
  1. JV sweeps on selected channels
  2. Auto-select the best channel by Efficiency (Pmpp as tie-breaker)
  3. Auto-start MPP on that channel, seeded with its signed Vmpp

Layout order (top to bottom):
  JV Sweep Parameters (Start V, Stop V, Step, Sweep Rate, Compliance, Area, Arch)
  MPP Settings (the shared MppSettingsGroup -- identical to the standalone tab)
  Channel Selection (moved here from inside ParameterTab)

There is deliberately no Start Voltage card here. The standalone MPP tab needs
one because the operator must supply a start voltage; here the J-V sweep that
runs first supplies it, and a card would offer a second answer to a question
that is already settled.
"""

from PyQt5 import QtWidgets, QtCore

from .mpp_settings_group import MppSettingsGroup
from .parameter_tab import ParameterTab


class CombinedTab(QtWidgets.QWidget):
    """Single-tab widget combining JV sweep parameters + MPP settings.

    Embeds the existing ParameterTab for JV sweep / architecture configuration,
    then adds MPP Settings between the sweep params and channel selection.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    # -------------------------------------------------------------------
    # UI Construction
    # -------------------------------------------------------------------

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # ---- JV Sweep Parameters (embedded, reused wholesale) ----------
        self.jv_params = ParameterTab()

        # Extract Channel Selection and Notes from ParameterTab's internal
        # QFormLayout so we can reorder them:
        #   sweep params → SPO Settings → Channel Selection → Notes
        form = self.jv_params.layout()  # QFormLayout
        channel_card = None
        notes_widget = None
        channel_row = -1
        notes_row = -1
        for i in range(form.rowCount()):
            field_item = form.itemAt(i, QtWidgets.QFormLayout.FieldRole)
            if field_item is None:
                continue
            w = field_item.widget()
            if w is None:
                continue
            if isinstance(w, QtWidgets.QGroupBox) and w.title() == "Channel Selection":
                channel_card = w
                channel_row = i
            elif isinstance(w, QtWidgets.QWidget) and notes_widget is None:
                # The Notes field contains a QTextEdit — find it by child widget
                if w.findChild(QtWidgets.QTextEdit, "notes_field") or \
                   w.findChild(QtWidgets.QTextEdit):
                    notes_widget = w
                    notes_row = i
        # Also try finding notes by label text
        if notes_widget is None:
            for i in range(form.rowCount()):
                label_item = form.itemAt(i, QtWidgets.QFormLayout.LabelRole)
                if label_item is not None and label_item.widget() is not None:
                    lbl = label_item.widget()
                    if isinstance(lbl, QtWidgets.QLabel) and lbl.text() == "Notes:":
                        field_item = form.itemAt(i, QtWidgets.QFormLayout.FieldRole)
                        if field_item is not None:
                            notes_widget = field_item.widget()
                            notes_row = i
                            break

        # Extract rows from bottom to top so indices don't shift
        for row, _name in sorted(
            [(channel_row, "channel"), (notes_row, "notes")],
            key=lambda x: x[0], reverse=True
        ):
            if row < 0:
                continue
            result = form.takeRow(row)
            # Delete empty label spacers
            if result.labelItem is not None:
                lbl_w = result.labelItem.widget()
                if lbl_w is not None:
                    lbl_w.deleteLater()

        layout.addWidget(self.jv_params)

        # ---- MPP Settings -----------------------------------------------
        # The same widget the standalone MPP tab uses, so the fields and the
        # defaults are defined once. Values are this tab's own: editing them
        # for a combined run must not reach into a standalone run's settings.
        mpp_group = QtWidgets.QGroupBox("MPP Settings")
        mpp_layout = QtWidgets.QVBoxLayout(mpp_group)
        mpp_layout.setContentsMargins(12, 10, 12, 10)

        self.mpp_settings = MppSettingsGroup()
        mpp_layout.addWidget(self.mpp_settings)

        layout.addWidget(mpp_group)

        # ---- Channel Selection (reparented from ParameterTab) -----------
        # Kept as attributes: once `form.takeRow()` above lifts these two out
        # of `jv_params`, they are siblings of it rather than children, so
        # `set_config_enabled()` has to reach them by hand.
        self._channel_card = channel_card
        self._notes_widget = notes_widget
        if channel_card is not None:
            layout.addWidget(channel_card)

        # ---- Notes (reparented from ParameterTab, already has heading) -----
        if notes_widget is not None:
            layout.addWidget(notes_widget)

        layout.addStretch()

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    def get_jv_parameters(self) -> dict:
        """Return the full JV sweep parameter dict from the embedded tab."""
        return self.jv_params.get_parameters()

    def get_mpp_parameters(self) -> dict:
        """Return MPP settings as a dict ready for MppProcedure.

        `start_voltage` and `active_channel` are absent on purpose: the J-V
        phase decides both, and the controller fills them in.
        """
        return self.mpp_settings.get_parameters()

    def get_selected_channels(self) -> list:
        """Return the list of currently toggled-on channel numbers (1-indexed)."""
        return self.jv_params.get_selected_channels()

    def set_config_enabled(self, enabled: bool):
        """Enable or disable all inputs (locked during a combined run).

        Channel Selection and Notes are REPARENTED out of `jv_params` in
        `_build_ui`, so `jv_params.setEnabled(False)` never reached them:
        both stayed live for the whole run, and re-ticking a channel
        mid-queue looked as though it had changed something when it had not.
        """
        self.jv_params.setEnabled(enabled)
        self.mpp_settings.set_config_enabled(enabled)
        for widget in (getattr(self, "_channel_card", None),
                       getattr(self, "_notes_widget", None)):
            if widget is not None:
                widget.setEnabled(enabled)

    @property
    def sweep_rate(self):
        """Expose the sweep_rate QLineEdit for NPLC preview connections."""
        return self.jv_params.sweep_rate

    @property
    def sweep_rate_unit(self):
        return self.jv_params.sweep_rate_unit

    @property
    def start_voltage(self):
        return self.jv_params.start_voltage

    @property
    def start_unit(self):
        return self.jv_params.start_unit

    @property
    def stop_voltage(self):
        return self.jv_params.stop_voltage

    @property
    def stop_unit(self):
        return self.jv_params.stop_unit

    @property
    def step_size(self):
        return self.jv_params.step_size

    @property
    def step_unit(self):
        return self.jv_params.step_unit
