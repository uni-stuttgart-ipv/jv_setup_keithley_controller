"""Save Plot as PNG: one export routine behind every plot's button.

The J-V view had the only button; MPP, SPO and SPC get the same one through
the Plot|Log wrapper they share. The dialog is stubbed; the PNG is real.
"""

import os

import pytest

pytest.importorskip("PyQt5")

from PyQt5 import QtWidgets  # noqa: E402

from solarjv_analyzer.utils.directory_manager import DirectoryManager  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.setenv("SOLARJV_STORE_ENABLED", "0")
    from solarjv_analyzer.gui.jv_analyzer_window import JVAnalyzerWindow
    win = JVAnalyzerWindow("tester")
    win.resize(1400, 900)
    win.show()
    win.file_panel.filename_input.setText("cellA")
    app.processEvents()
    yield win
    win.close()
    DirectoryManager._instance = None


@pytest.fixture
def dialog(monkeypatch, tmp_path):
    """Answers every save dialog with tmp_path/<name> (no extension) and
    records where it was asked to start."""
    asked = []

    def answer(parent, title, suggestion, file_filter):
        asked.append(suggestion)
        return str(tmp_path / "out" / "saved"), file_filter
    os.makedirs(tmp_path / "out", exist_ok=True)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", answer)
    return asked


def is_png(path):
    with open(path, "rb") as handle:
        return handle.read(8) == PNG_MAGIC


def test_the_jv_button_saves_a_png_named_after_the_experiment(window, dialog, tmp_path):
    window.save_plot_button.click()

    saved = tmp_path / "out" / "saved.png"
    assert saved.exists() and is_png(saved), ".png is added when it is missing"
    assert os.path.basename(dialog[0]) == "cellA"
