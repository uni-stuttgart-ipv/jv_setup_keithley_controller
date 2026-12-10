"""
pyqtgraph theming — one place for every plot's look.

Key trick for side-by-side plots (the JV+MPP combined view): pyqtgraph sizes
the left axis to its tick-label width, so "Current (A)" and "Power (mW)"
plots get DIFFERENT canvas rectangles. style_plot() pins the axis width so
any two styled plots align to the pixel.
"""

import pyqtgraph as pg
from PyQt5 import QtCore

from .fonts import mono_family
from .tokens import (
    OUTLINE_VARIANT, SECONDARY, ON_SURFACE_VARIANT,
    PLOT_AXIS_WIDTH, PLOT_GRID_ALPHA, ERROR,
)


def apply_global_plot_config():
    """Call once before any plot is created."""
    pg.setConfigOption('background', '#ffffff')
    pg.setConfigOption('foreground', ON_SURFACE_VARIANT)


def style_plot(plot_item, lock_axis_width: bool = True):
    """Apply the design-system look to a pyqtgraph PlotItem."""
    plot_item.showGrid(x=True, y=True, alpha=PLOT_GRID_ALPHA)
    for side in ('left', 'bottom'):
        axis = plot_item.getAxis(side)
        axis.setPen(pg.mkPen(color=OUTLINE_VARIANT, width=1))
        axis.setTextPen(pg.mkPen(color=SECONDARY))
        # Pin the axis-label CSS so two side-by-side plots render their
        # bottom axes at identical height. A pymeasure PlotWidget labels its
        # axis via CSS ("font-size: 10pt; font-family: Arial") while a bare
        # pyqtgraph PlotWidget leaves labelStyle empty (default font) — that
        # mismatch makes the two graph areas uneven. Re-applying the label
        # with one consistent style collapses the difference.
        axis.setLabel(
            axis.labelText,
            units=axis.labelUnits,
            **{"font-size": "10pt", "font-family": mono_family(), "color": ON_SURFACE_VARIANT},
        )
    if lock_axis_width:
        plot_item.getAxis('left').setWidth(PLOT_AXIS_WIDTH)
    return plot_item


def dashed_marker_line(angle: float = 0):
    """A dashed error-red marker line (e.g. target-Isc) — design language."""
    line = pg.InfiniteLine(
        angle=angle, movable=False,
        pen=pg.mkPen(ERROR, width=1, style=QtCore.Qt.DashLine),
    )
    line.setOpacity(0.5)
    return line


def forget_dead_viewboxes() -> int:
    """Drop pyqtgraph ViewBoxes whose C++ object has been destroyed.

    `ViewBox.__init__` ends with `updateAllViewLists()`, which walks
    `ViewBox.AllViews` and calls a method on **every** entry. That dictionary
    is weak on the Python wrapper, not on the C++ object, so every ViewBox
    from a closed window stays in it for as long as anything still holds the
    wrapper — a traceback frame, a test fixture, a stale reference. The walk
    then dereferences freed memory, which usually happens to look valid and
    occasionally does not.

    The combined view alone registers several ViewBoxes, and `main.py` builds a new
    window on every trip round the relogin loop. Measured before this existed:
    three open/close cycles left 12 of 12 entries pointing at destroyed
    objects, and the list only grew. With it, the registry stays at four.

    Call before building plots and after tearing them down. Returns how many
    entries were dropped.
    """
    try:
        from pyqtgraph.graphicsItems.ViewBox import ViewBox
    except Exception:                                    # pragma: no cover
        return 0
    try:
        from PyQt5 import sip
    except ImportError:                                  # pragma: no cover
        try:
            import sip
        except Exception:
            return 0

    def _is_dead(view):
        try:
            return sip.isdeleted(view)
        except (TypeError, RuntimeError):
            return True                                  # unusable either way

    removed = 0
    for view in list(getattr(ViewBox, "AllViews", {}).keys()):
        if _is_dead(view):
            ViewBox.AllViews.pop(view, None)
            removed += 1
    for name, view in list(getattr(ViewBox, "NamedViews", {}).items()):
        if _is_dead(view):
            ViewBox.NamedViews.pop(name, None)
    return removed


class SecondYAxis:
    """A right-hand y axis on an existing PlotItem — and the way to give it back.

    pyqtgraph has no second-axis API: you add a ViewBox to the plot's scene by
    hand, link it to the left axis' x range, and re-lay it out on every
    resize. It also keeps every ViewBox in `ViewBox.AllViews`, a dictionary
    weak on the Python wrapper but NOT on the C++ object — so one left behind
    by a closed window is walked, and dereferenced, the next time any plot is
    built (see `forget_dead_viewboxes` above).

    Setup and teardown live together here because they have to agree: whoever
    adds the axis owes a `release()`, and a second hand-rolled copy is how one
    of them ends up missing a step. `release()` is called from the window's
    closeEvent — a child widget's own closeEvent does NOT fire when its parent
    window closes.
    """

    def __init__(self, plot_widget, label, units=None, color=None):
        self._plot_widget = plot_widget
        plot_item = plot_widget.plotItem

        self.view = pg.ViewBox()
        plot_item.showAxis("right")
        plot_item.scene().addItem(self.view)

        axis = plot_item.getAxis("right")
        axis.linkToView(self.view)
        axis.setLabel(label, units=units, color=color)
        if color is not None:
            axis.setPen(pg.mkPen(color))
        self.view.setXLink(plot_item)

        plot_item.vb.sigResized.connect(self.sync)
        self.sync()

    def add_item(self, item):
        """Put a curve (or any graphics item) on this axis."""
        self.view.addItem(item)
        return item

    def sync(self):
        """Keep the second axis' box lined up with the first.

        pyqtgraph does not lay out an added ViewBox for you; without this the
        trace is drawn at the wrong geometry.
        """
        view = self.view
        if view is None:
            return
        try:
            plot_item = self._plot_widget.plotItem
            view.setGeometry(plot_item.vb.sceneBoundingRect())
            view.linkedViewChanged(plot_item.vb, view.XAxis)
        except (RuntimeError, AttributeError):
            pass                      # the C++ side is already gone

    def release(self):
        """Hand the ViewBox back to pyqtgraph. Idempotent."""
        view, self.view = self.view, None
        if view is None:
            return
        plot_item = getattr(self._plot_widget, "plotItem", None)
        # The resize connection goes first: it holds a bound method of this
        # object and would otherwise keep the whole plot alive.
        try:
            plot_item.vb.sigResized.disconnect(self.sync)
        except (TypeError, RuntimeError, AttributeError):
            pass                      # never connected, or already gone
        try:
            view.setXLink(None)
            plot_item.getAxis("right").linkToView(None)
        except (RuntimeError, AttributeError, TypeError):
            pass
        try:
            scene = plot_item.scene()
            if scene is not None:
                scene.removeItem(view)
        except (RuntimeError, AttributeError):
            pass
        try:
            view.close()              # clear() + unregister()
        except (RuntimeError, AttributeError, KeyError):
            # KeyError: `forget_dead_viewboxes` already dropped this entry.
            # RuntimeError from clear() skips the unregister() inside close(),
            # which would leave the dead entry behind — so drop it by hand
            # rather than wait for the next sweep.
            pass
        try:
            from pyqtgraph.graphicsItems.ViewBox import ViewBox
            ViewBox.AllViews.pop(view, None)
        except Exception:             # noqa: BLE001
            pass
