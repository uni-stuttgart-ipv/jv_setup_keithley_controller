"""The Notes section: one widget, in every view that runs a measurement.

The J-V tests were written before the section was moved out of ParameterTab,
so the move has something to be measured against.
"""

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("tester")
    yield win
    win.close()
    DirectoryManager._instance = None


JV_TABS = {"advanced": lambda w: w.params_tab,
           "combined": lambda w: w.combined_tab.jv_params}


@pytest.mark.parametrize("which", JV_TABS)
def test_the_jv_notes_look(window, which):
    tab = JV_TABS[which](window)
    field = tab.notes_field
    assert field.objectName() == "notes_field"       # combined tab finds it so
    assert field.placeholderText() == "Enter any notes or comments..."
    assert field.maximumHeight() == 80
    assert tab.save_notes_checkbox.text() == "Save in file"
    assert tab.save_notes_checkbox.isChecked(), "saved by default"
    assert tab.clear_notes_button.text() == "Clear"
    headings = [label.text() for label in
                field.parentWidget().findChildren(QtWidgets.QLabel)]
    assert "Notes" in headings


@pytest.mark.parametrize("which", JV_TABS)
def test_the_jv_run_gets_the_notes(window, which):
    tab = JV_TABS[which](window)
    tab.notes_field.setPlainText("  cell 7, after 2 h light soak \n")

    params = tab.get_parameters()
    assert (params["notes_text"], params["save_notes"]) == (
        "cell 7, after 2 h light soak", True)

    tab.save_notes_checkbox.setChecked(False)          # not wanted in the file
    params = tab.get_parameters()
    assert (params["notes_text"], params["save_notes"]) == ("", False)


@pytest.mark.parametrize("which", JV_TABS)
def test_clear_empties_the_notes(window, which):
    tab = JV_TABS[which](window)
    tab.notes_field.setPlainText("something")
    tab.clear_notes_button.click()
    assert tab.notes_field.toPlainText() == ""


def test_the_combined_tab_shows_and_locks_the_notes(window):
    combined = window.combined_tab
    field = combined.jv_params.notes_field
    assert combined.isAncestorOf(field)

    combined.set_config_enabled(False)
    assert not field.isEnabledTo(combined), "notes editable during a run"
    combined.set_config_enabled(True)
    assert field.isEnabledTo(combined)
