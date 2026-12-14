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


# --- the standalone views: one button each, from the shared wrapper --------

VIEWS = [  # (mode key, display attr, tab bar attr, plot getter, folder)
    ("mpp", "mpp_display", "mpp_graph_tab_bar", lambda w: w.mpp_widget.plot_widget, "MPP"),
    ("spo", "spo_display", "spo_graph_tab_bar", lambda w: w.spo_widget.plot_widget, "SPO"),
    ("spc", "spc_display", "spc_graph_tab_bar", lambda w: w.spc_widget.voltage_plot, "SPC"),
]


def show(window, key):
    window._on_mode_button_click(1)                  # Advanced
    window._show_mode(key)
    QtWidgets.QApplication.processEvents()


def make_mode_folders(window):
    """So the dialog's start folder can be told apart from the fallback."""
    manager = window.dir_manager
    previous = manager.mode
    for _, _, _, _, folder in VIEWS:
        manager.set_mode(folder)
        manager.get_current_directory(create=True)
    manager.set_mode(previous)


@pytest.mark.parametrize("key,display,tabs,plot,folder", VIEWS,
                         ids=[v[0] for v in VIEWS])
def test_each_view_has_the_same_save_button(window, key, display, tabs, plot, folder):
    show(window, key)
    button = getattr(window, display).save_plot_button

    assert button.text() == window.save_plot_button.text()
    assert button.objectName() == window.save_plot_button.objectName(), \
        "styled like the J-V button"
    assert button.isVisible()

    getattr(window, tabs).setCurrentIndex(1)         # Log
    assert not button.isVisible(), "offered while the plot is hidden"
    getattr(window, tabs).setCurrentIndex(0)
    assert button.isVisible()


@pytest.mark.parametrize("key,display,tabs,plot,folder", VIEWS,
                         ids=[v[0] for v in VIEWS])
def test_the_button_sits_just_below_the_plot(window, key, display, tabs, plot, folder):
    """As in the J-V view: plot, then the button, then the next section
    (here Live Metrics) -- not at the bottom of the whole view."""
    show(window, key)
    button = getattr(window, display).save_plot_button
    canvas = plot(window)

    def box(widget):
        top = widget.mapTo(window, widget.rect().topLeft()).y()
        return top, top + widget.height()

    card = canvas.parentWidget()
    view = card.parentWidget()
    below = [w for w in view.findChildren(QtWidgets.QGroupBox)
             if w.parentWidget() is view and w is not card]
    assert below, "expected the Live Metrics card under the plot"
    assert box(card)[1] <= box(button)[0], "button is not below the plot"
    assert all(box(button)[1] <= box(w)[0] for w in below), \
        "something sits between the plot and its button"


@pytest.mark.parametrize("key,display,tabs,plot,folder", VIEWS,
                         ids=[v[0] for v in VIEWS])
def test_each_view_saves_its_own_plot_in_its_own_folder(
        window, dialog, tmp_path, monkeypatch, key, display, tabs, plot, folder):
    make_mode_folders(window)
    show(window, key)
    exported = []
    import solarjv_analyzer.gui.jv_analyzer_window as module
    real = module.ImageExporter

    def spy(item):
        exported.append(item)
        return real(item)
    monkeypatch.setattr(module, "ImageExporter", spy)

    getattr(window, display).save_plot_button.click()

    assert exported == [plot(window).getPlotItem()], "exported another plot"
    saved = tmp_path / "out" / "saved.png"
    assert saved.exists() and is_png(saved)
    start, name = os.path.split(dialog[0])
    assert (os.path.basename(start), name) == (folder, "cellA")
    assert window.dir_manager.mode == "JV", "the shared mode was left changed"


@pytest.mark.parametrize("flag,display", [("MPP_AVAILABLE", "mpp_display"),
                                          ("SPO_AVAILABLE", "spo_display")])
def test_a_missing_package_gets_no_button(app, tmp_path, monkeypatch, flag, display):
    """Without mpp/ or spo/ the view is an empty placeholder: nothing to save."""
    import solarjv_analyzer.gui.jv_analyzer_window as module
    DirectoryManager._instance = None
    monkeypatch.setattr("solarjv_analyzer.config.RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(module, flag, False)
    win = module.JVAnalyzerWindow("tester")
    try:
        assert getattr(win, display).save_plot_button is None
    finally:
        win.close()
        DirectoryManager._instance = None
