"""The Notes section: free text written into the run's report.

One widget for every view that runs a measurement -- the J-V tab, the
combined JV + MPP tab, and standalone SPO, MPP and SPC -- so the box looks
and behaves the same everywhere, and every report gets its notes the same
way.

The run reads `values()` once, when it starts, and its report writes them in
a `[[ NOTES ]]` block. With "Save in file" unticked the text is not passed on
at all, so nothing reaches the file.
"""

from typing import Tuple

from PyQt5 import QtWidgets

from solarjv_analyzer.gui.theme import tokens as T


class NotesSection(QtWidgets.QWidget):
    """Heading, text box, "Save in file" and Clear."""

    def __init__(self, parent=None):
        super().__init__(parent)
        heading = QtWidgets.QLabel("Notes")
        heading.setStyleSheet(
            f"font-weight: 600; font-size: 13px; color: {T.ON_SURFACE};"
            " background: transparent; padding: 8px 0 4px 0;"
        )

        # Object name: the combined tab finds the J-V section by it.
        self.notes_field = QtWidgets.QTextEdit()
        self.notes_field.setObjectName("notes_field")
        self.notes_field.setPlaceholderText("Enter any notes or comments...")
        self.notes_field.setFixedHeight(80)
        self.save_notes_checkbox = QtWidgets.QCheckBox("Save in file")
        self.save_notes_checkbox.setChecked(True)
        self.clear_notes_button = QtWidgets.QPushButton("Clear")
        self.clear_notes_button.clicked.connect(self.notes_field.clear)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(heading)
        layout.addWidget(self.notes_field)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.save_notes_checkbox)
        controls.addStretch(1)
        controls.addWidget(self.clear_notes_button)
        layout.addLayout(controls)

    def values(self) -> Tuple[str, bool]:
        """(notes, save): the stripped text, or "" when not to be saved."""
        save = self.save_notes_checkbox.isChecked()
        text = self.notes_field.toPlainText().strip()
        return (text if save else ""), save
