"""
Painted building blocks for the sign-in window.

These draw themselves with QPainter instead of QSS, because the look needs
things QSS cannot express. The glass card shows a blurred copy of the
photograph behind it, and a gold beam runs round its edge. Focus halos sit
outside a field's own rectangle. The button shimmers while it works.

Qt has no live backdrop blur, so the glass is faked once. LoginScene keeps a
blurred copy of its background, and GlassCard paints the part of that copy
that lies under the card. The background never moves, so the copy never goes
stale.

Halos and button glows are painted by the card, not by the widget they
belong to, because a widget cannot paint outside its own rectangle. Any
descendant of the card that has a ``paint_halo(painter, offset, fade)``
method gets one.

Colors come from gui/theme/tokens.py (the LOGIN_* block).
"""

import math
import os
import random

from PyQt5 import QtCore, QtGui, QtWidgets

from ..gui.theme import tokens as T
from ..gui.theme.fonts import login_body_family, login_display_family

NORMAL = QtGui.QFont.Normal
MEDIUM = QtGui.QFont.Medium
DEMI = QtGui.QFont.DemiBold
BOLD = QtGui.QFont.Bold


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def qcolor(hex_value, alpha=1.0):
    color = QtGui.QColor(hex_value)
    color.setAlphaF(max(0.0, min(1.0, alpha)))
    return color


def rgba(hex_value, alpha):
    """A token as a QSS rgba() string."""
    c = QtGui.QColor(hex_value)
    return "rgba(%d, %d, %d, %.3f)" % (c.red(), c.green(), c.blue(), alpha)


def mix(a, b, k):
    """Blend two QColors, alpha included; k=0 gives a, k=1 gives b."""
    k = max(0.0, min(1.0, k))
    return QtGui.QColor.fromRgbF(
        a.redF() + (b.redF() - a.redF()) * k,
        a.greenF() + (b.greenF() - a.greenF()) * k,
        a.blueF() + (b.blueF() - a.blueF()) * k,
        a.alphaF() + (b.alphaF() - a.alphaF()) * k,
    )


def font(px, weight=NORMAL, display=False, spacing=None):
    f = QtGui.QFont(login_display_family() if display else login_body_family())
    f.setPixelSize(px)
    f.setWeight(weight)
    if spacing is not None:
        f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, spacing)
    return f


def rounded(rect, radius):
    path = QtGui.QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path


def later(owner, ms, fn):
    """Call fn once after ms. The timer belongs to owner, so it dies with it
    and never calls into a deleted widget (which would end in qFatal)."""
    timer = QtCore.QTimer(owner)
    timer.setSingleShot(True)
    timer.timeout.connect(fn)
    timer.timeout.connect(timer.deleteLater)
    timer.start(max(0, int(ms)))
    return timer


def card_of(widget):
    w = widget
    while w is not None and not isinstance(w, GlassCard):
        w = w.parentWidget()
    return w


def animated(widget):
    card = card_of(widget)
    return True if card is None else card.animate


def soon(owner, ms, fn):
    """later(), but immediate when the window was built without motion
    (previews and tests), so those stay synchronous."""
    if animated(owner):
        return later(owner, ms, fn)
    fn()
    return None


def tween(owner, ms, on_value, curve=QtCore.QEasingCurve.OutCubic):
    """A reusable 0..1 animation that reports through on_value."""
    anim = QtCore.QVariantAnimation(owner)
    anim.setDuration(ms)
    anim.setEasingCurve(QtCore.QEasingCurve(curve))
    anim.valueChanged.connect(lambda v: on_value(float(v)))
    return anim


def run(anim, start, end, enabled=True):
    """Animate from start to end, or jump straight there."""
    anim.stop()
    if not enabled or abs(end - start) < 1e-4:
        anim.setStartValue(float(end))
        anim.setEndValue(float(end))
        anim.valueChanged.emit(float(end))
        return
    anim.setStartValue(float(start))
    anim.setEndValue(float(end))
    anim.start()


def draw_check(p, rect, color, width=2.2, progress=1.0):
    """A tick inside rect, drawn up to progress (0..1) of its length."""
    pts = [QtCore.QPointF(rect.left() + rect.width() * x, rect.top() + rect.height() * y)
           for x, y in ((0.21, 0.52), (0.40, 0.71), (0.79, 0.31))]
    seg = [math.hypot(pts[i + 1].x() - pts[i].x(), pts[i + 1].y() - pts[i].y())
           for i in range(2)]
    left = (seg[0] + seg[1]) * max(0.0, min(1.0, progress))
    path = QtGui.QPainterPath(pts[0])
    for i in range(2):
        if left <= 0:
            break
        k = min(1.0, left / seg[i])
        path.lineTo(pts[i] + (pts[i + 1] - pts[i]) * k)
        left -= seg[i]
    pen = QtGui.QPen(color, width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap,
                     QtCore.Qt.RoundJoin)
    p.save()
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.restore()


def icon_pixmap(kind, color, size=16):
    """'error' (ring with a bang) or 'check', as a HiDPI pixmap."""
    dpr = 2.0
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    r = QtCore.QRectF(0, 0, size, size)
    if kind == "check":
        draw_check(p, r, color, 2.0)
    else:
        p.setPen(QtGui.QPen(color, 1.6))
        p.drawEllipse(r.adjusted(1.5, 1.5, -1.5, -1.5))
        pen = QtGui.QPen(color, 1.8, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)
        p.setPen(pen)
        c = r.center().x()
        p.drawLine(QtCore.QPointF(c, size * 0.31), QtCore.QPointF(c, size * 0.56))
        p.drawPoint(QtCore.QPointF(c, size * 0.71))
    p.end()
    return pm


def blur_image(image, radius):
    """Gaussian blur through QGraphicsBlurEffect; works offscreen too."""
    scene = QtWidgets.QGraphicsScene()
    item = QtWidgets.QGraphicsPixmapItem(QtGui.QPixmap.fromImage(image))
    effect = QtWidgets.QGraphicsBlurEffect()
    effect.setBlurRadius(radius)
    effect.setBlurHints(QtWidgets.QGraphicsBlurEffect.QualityHint)
    item.setGraphicsEffect(effect)
    scene.addItem(item)
    out = QtGui.QImage(image.size(), QtGui.QImage.Format_ARGB32_Premultiplied)
    out.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(out)
    rect = QtCore.QRectF(0, 0, image.width(), image.height())
    scene.render(p, rect, rect)
    p.end()
    return out


def _grain_tile(size=128, seed=7):
    rnd = random.Random(seed)
    img = QtGui.QImage(size, size, QtGui.QImage.Format_RGB32)
    for y in range(size):
        for x in range(size):
            v = rnd.randint(0, 255)
            img.setPixel(x, y, QtGui.qRgb(v, v, v))
    return img


# ---------------------------------------------------------------------------
# The scene: photograph, vignette, grain, and the card's shadow
# ---------------------------------------------------------------------------

class LoginScene(QtWidgets.QWidget):
    """Full-window background. Holds the card as a free child and keeps it
    centred."""

    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self._image = (QtGui.QImage(image_path)
                       if image_path and os.path.exists(image_path)
                       else QtGui.QImage())
        self._bg = None
        self._glass = None
        self._cached_size = None
        self._dim = 0.0          # extra darkness while the window opens
        self.card = None
        self._corner = None
        self._intro = tween(self, 1400, self._set_dim, QtCore.QEasingCurve.OutExpo)

    def set_card(self, card):
        self.card = card
        card.installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj is self.card and event.type() in (QtCore.QEvent.Move,
                                                 QtCore.QEvent.Resize):
            self.update()
        return False

    def set_corner(self, widget):
        """A small widget pinned to the top-right corner (the language box)."""
        widget.setParent(self)
        self._corner = widget
        self._place_corner()

    def _place_corner(self):
        if self._corner is not None:
            self._corner.adjustSize()
            size = self._corner.sizeHint()
            self._corner.setGeometry(self.width() - 20 - size.width(), 12,
                                     size.width(), size.height())

    def play_intro(self):
        """The photograph brightens as the window opens."""
        self._dim = 0.40
        run(self._intro, 0.40, 0.0)

    def _set_dim(self, v):
        self._dim = v
        self.update()

    def glass(self):
        self._ensure_cache()
        return self._glass

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_corner()
        if self.card is not None:
            self.card.refit(animate=False)

    def _ensure_cache(self):
        dpr = self.devicePixelRatioF()
        key = (self.width(), self.height(), dpr)
        if self._bg is not None and self._cached_size == key:
            return
        self._cached_size = key
        pw, ph = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        bg = QtGui.QImage(pw, ph, QtGui.QImage.Format_ARGB32_Premultiplied)
        bg.fill(QtGui.QColor(T.LOGIN_SCENE))
        p = QtGui.QPainter(bg)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        if not self._image.isNull():
            scaled = self._image.scaled(pw, ph, QtCore.Qt.KeepAspectRatioByExpanding,
                                        QtCore.Qt.SmoothTransformation)
            p.drawImage(QtCore.QPoint((pw - scaled.width()) // 2,
                                      (ph - scaled.height()) // 2), scaled)
        # Darken the photograph a little so white text on the card reads.
        p.fillRect(bg.rect(), qcolor(T.LOGIN_SHADE, 0.16))
        # Vignette, centred a little right of and above the middle.
        vignette = QtGui.QRadialGradient(QtCore.QPointF(pw * 0.55, ph * 0.45), pw * 0.70)
        vignette.setColorAt(0.0, qcolor(T.LOGIN_SHADE, 0.05))
        vignette.setColorAt(1.0, qcolor(T.LOGIN_SHADE, 0.55))
        p.fillRect(bg.rect(), vignette)
        sides = QtGui.QLinearGradient(0, 0, pw, 0)
        sides.setColorAt(0.0, qcolor(T.LOGIN_SHADE, 0.25))
        sides.setColorAt(0.4, qcolor(T.LOGIN_SHADE, 0.0))
        sides.setColorAt(1.0, qcolor(T.LOGIN_SHADE, 0.35))
        p.fillRect(bg.rect(), sides)
        # Film grain, so the dark gradients do not band.
        p.setOpacity(0.07)
        p.setCompositionMode(QtGui.QPainter.CompositionMode_Overlay)
        p.fillRect(bg.rect(), QtGui.QBrush(_grain_tile()))
        p.end()

        self._bg = QtGui.QPixmap.fromImage(bg)
        self._bg.setDevicePixelRatio(dpr)
        small = bg.scaled(max(1, pw // 4), max(1, ph // 4),
                          QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
        glass = blur_image(small, 6).scaled(pw, ph, QtCore.Qt.IgnoreAspectRatio,
                                            QtCore.Qt.SmoothTransformation)
        self._glass = QtGui.QPixmap.fromImage(glass)
        self._glass.setDevicePixelRatio(dpr)

    def paintEvent(self, event):
        self._ensure_cache()
        p = QtGui.QPainter(self)
        p.drawPixmap(0, 0, self._bg)
        if self._dim > 0:
            p.fillRect(self.rect(), qcolor(T.LOGIN_SHADE, self._dim))
        card = self.card
        if card is not None and card.isVisible() and card.presence > 0:
            self._paint_shadow(p, card.visual_rect_in_scene(), card.presence)
        p.end()

    @staticmethod
    def _paint_shadow(p, r, strength):
        """A soft drop shadow under the card, built from stacked rounded
        rectangles: cheap enough to redraw while the card resizes."""
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)
        base = QtCore.QRectF(r).adjusted(20, 60, -20, 20)
        p.setBrush(qcolor(T.LOGIN_SHADE, 0.05 * strength))
        for i in range(12):
            g = i * 6
            p.drawRoundedRect(base.adjusted(-g, -g, g, g), 22 + g, 22 + g)


# ---------------------------------------------------------------------------
# The glass card and its gold beam
# ---------------------------------------------------------------------------

class GlassCard(QtWidgets.QWidget):
    """Frosted card with a slow gold beam running round its edge.

    The widget is MARGIN px larger than the card it draws, so the beam's glow
    can spill outside the edge. Layout margins account for it.
    """

    RADIUS = 22.0
    MARGIN = 8
    IDLE_SPEED = 36.0      # degrees per second: one lap in ten seconds
    BUSY_SPEED = 138.0     # while signing in: one lap in 2.6 s

    def __init__(self, scene, animate=True):
        super().__init__(scene)
        self._scene = scene
        scene.set_card(self)
        self.animate = animate
        self._angle = 200.0
        self._speed = self.IDLE_SPEED
        self._level = 0.8
        self._busy = False
        self.presence = 1.0      # glass strength; 0 before the entrance
        self._beam_in = 1.0
        self._pointer = QtCore.QPointF(-1e4, -1e4)
        self._near = 0.0
        self._width_source = lambda: 372
        self._ring = None
        self._anims = []

        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._clock = QtCore.QElapsedTimer()

        self._geometry_anim = QtCore.QPropertyAnimation(self, b"geometry", self)
        self._geometry_anim.setDuration(300)
        self._geometry_anim.setEasingCurve(QtCore.QEasingCurve.OutCubic)

    # -- geometry -----------------------------------------------------------

    def set_width_source(self, fn):
        """fn() -> the card's content width for the page now showing."""
        self._width_source = fn

    def visual_rect(self):
        m = self.MARGIN
        return QtCore.QRectF(self.rect()).adjusted(m, m, -m, -m)

    def visual_rect_in_scene(self):
        return self.visual_rect().translated(QtCore.QPointF(self.pos()))

    def refit(self, animate=True):
        """Size the card to the page now showing and centre it."""
        layout = self.layout()
        if layout is None:
            return
        layout.invalidate()
        w = int(self._width_source()) + 2 * self.MARGIN
        if layout.hasHeightForWidth():
            h = layout.heightForWidth(w)
        else:
            h = layout.sizeHint().height()
        h = max(h, layout.minimumSize().height())
        sw, sh = self._scene.width(), self._scene.height()
        target = QtCore.QRect((sw - w) // 2, max(0, (sh - h) // 2), w, h)
        self._geometry_anim.stop()
        if animate and self.animate and self.isVisible():
            self._geometry_anim.setStartValue(self.geometry())
            self._geometry_anim.setEndValue(target)
            self._geometry_anim.start()
        else:
            self.setGeometry(target)

    def resizeEvent(self, event):
        self._ring = None
        super().resizeEvent(event)

    def _ring_region(self):
        if self._ring is None:
            outer = QtGui.QRegion(self.rect())
            inner = QtGui.QRegion(self.rect().adjusted(20, 20, -20, -20))
            self._ring = outer.subtracted(inner)
        return self._ring

    # -- motion -------------------------------------------------------------

    def set_busy(self, busy):
        """Speed the beam up while the app is working on the user's behalf."""
        self._busy = bool(busy)

    def showEvent(self, event):
        super().showEvent(event)
        if self.animate:
            self._clock.start()
            self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self):
        dt = min(0.1, self._clock.restart() / 1000.0)
        ease = min(1.0, dt * 4.0)
        target = self.BUSY_SPEED if self._busy else self.IDLE_SPEED
        self._speed += (target - self._speed) * ease
        self._level += ((1.0 if self._busy else 0.8) - self._level) * ease
        self._angle = (self._angle + self._speed * dt) % 360.0

        pos = QtCore.QPointF(self.mapFromGlobal(QtGui.QCursor.pos()))
        r = self.visual_rect()
        dx = max(r.left() - pos.x(), 0.0, pos.x() - r.right())
        dy = max(r.top() - pos.y(), 0.0, pos.y() - r.bottom())
        near = max(0.0, 1.0 - math.hypot(dx, dy) / 120.0)
        if (near > 0 or self._near > 0) and (pos != self._pointer
                                             or abs(near - self._near) > 1e-3):
            self._pointer, self._near = pos, near
            self.update()
        else:
            self.update(self._ring_region())

    def play_entrance(self, rows):
        """Glass fades in, then the content rows rise in turn, then the beam."""
        if not self.animate:
            return
        self.presence = 0.0
        self._beam_in = 0.0
        self._delayed(350, tween(self, 900, self._set_presence,
                                 QtCore.QEasingCurve.OutExpo))
        self._delayed(1000, tween(self, 1200, self._set_beam_in,
                                  QtCore.QEasingCurve.OutExpo))
        self.stagger(rows, start=550, step=60, duration=550)

    def stagger(self, rows, start=0, step=45, duration=380):
        """Fade rows in one after another. The opacity effects are removed
        afterwards: line edits under a graphics effect draw their cursor badly."""
        if not self.animate:
            return
        for i, row in enumerate(rows):
            if row.graphicsEffect() is not None:
                continue
            effect = QtWidgets.QGraphicsOpacityEffect(row)
            effect.setOpacity(0.0)
            row.setGraphicsEffect(effect)
            row._fade = 0.0
            anim = tween(self, duration, self._fader(row, effect))
            anim.finished.connect(self._fade_done(row))
            self._delayed(start + i * step, anim)

    def _fader(self, row, effect):
        def on_value(v):
            try:
                effect.setOpacity(v)
                row._fade = v
                self.update()
            except RuntimeError:
                pass
        return on_value

    def _fade_done(self, row):
        def on_done():
            try:
                row.setGraphicsEffect(None)
                row._fade = 1.0
                self.update()
            except RuntimeError:
                pass
        return on_done

    def _delayed(self, ms, anim):
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        group = QtCore.QSequentialAnimationGroup(self)
        group.addPause(ms)
        group.addAnimation(anim)
        self._anims.append(group)
        group.finished.connect(lambda: self._anims.remove(group)
                               if group in self._anims else None)
        group.start()

    def _set_presence(self, v):
        self.presence = v
        self._scene.update()
        self.update()

    def _set_beam_in(self, v):
        self._beam_in = v
        self.update(self._ring_region())

    # -- painting -----------------------------------------------------------

    def _halo_widgets(self):
        for w in self.findChildren(QtWidgets.QWidget):
            if hasattr(w, "paint_halo") and w.isVisible():
                yield w

    def _fade_of(self, widget):
        fade, w = 1.0, widget
        while w is not None and w is not self:
            fade *= getattr(w, "_fade", 1.0)
            w = w.parentWidget()
        return fade

    def _beam(self, center, level):
        g = QtGui.QConicalGradient(center, 90.0 - self._angle)
        g.setColorAt(0.0, qcolor(T.LOGIN_GOLD, 0.0))
        g.setColorAt(4 / 360, qcolor(T.LOGIN_GOLD_TIP, 1.0 * level))
        g.setColorAt(15 / 360, qcolor(T.LOGIN_GOLD_HEAD, 0.95 * level))
        g.setColorAt(60 / 360, qcolor(T.LOGIN_GOLD, 0.30 * level))
        g.setColorAt(135 / 360, qcolor(T.LOGIN_GOLD, 0.0))
        g.setColorAt(1.0, qcolor(T.LOGIN_GOLD, 0.0))
        return g

    def paintEvent(self, event):
        k = self.presence
        if k <= 0.001:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        r = self.visual_rect()
        path = rounded(r.adjusted(0.5, 0.5, -0.5, -0.5), self.RADIUS)
        p.setOpacity(k)

        # Glass: the blurred photograph under the card, tinted dark.
        p.save()
        p.setClipPath(path)
        glass = self._scene.glass()
        if glass is not None:
            dpr = glass.devicePixelRatioF()
            src = self.visual_rect_in_scene()
            p.drawPixmap(r, glass, QtCore.QRectF(src.x() * dpr, src.y() * dpr,
                                                 src.width() * dpr, src.height() * dpr))
        tint = QtGui.QLinearGradient(0, r.top(), 0, r.bottom())
        tint.setColorAt(0.0, qcolor(T.LOGIN_GLASS_TOP, 0.62))
        tint.setColorAt(1.0, qcolor(T.LOGIN_GLASS_BOTTOM, 0.72))
        p.fillRect(r, tint)
        if self._near > 0:
            spot = QtGui.QRadialGradient(self._pointer, 260)
            spot.setColorAt(0.0, qcolor(T.LOGIN_TEXT, 0.06 * self._near))
            spot.setColorAt(0.7, qcolor(T.LOGIN_TEXT, 0.0))
            p.fillRect(r, spot)
        p.restore()

        for w in self._halo_widgets():
            fade = self._fade_of(w)
            if fade > 0.01:
                w.paint_halo(p, QtCore.QPointF(w.mapTo(self, QtCore.QPoint(0, 0))), fade)

        # Hairline edge and a faint top highlight.
        p.setBrush(QtCore.Qt.NoBrush)
        p.setPen(QtGui.QPen(qcolor(T.LOGIN_TEXT, 0.07), 1))
        p.drawPath(path)
        p.save()
        p.setClipRect(QtCore.QRectF(r.left(), r.top(), r.width(), self.RADIUS))
        top = QtGui.QLinearGradient(0, r.top(), 0, r.top() + self.RADIUS)
        top.setColorAt(0.0, qcolor(T.LOGIN_TEXT, 0.10))
        top.setColorAt(1.0, qcolor(T.LOGIN_TEXT, 0.0))
        p.setPen(QtGui.QPen(QtGui.QBrush(top), 1))
        p.drawPath(rounded(r.adjusted(1, 1, -1, -1), self.RADIUS - 1))
        p.restore()

        # The beam, with wider, fainter strokes standing in for a blur.
        level = self._level * self._beam_in
        if level > 0.01:
            ring = rounded(r.adjusted(0.75, 0.75, -0.75, -0.75), self.RADIUS - 0.75)
            brush = QtGui.QBrush(self._beam(r.center(), level))
            for width, alpha in ((10.0, 0.07), (6.5, 0.12), (3.5, 0.22), (1.5, 1.0)):
                p.setOpacity(k * alpha)
                p.setPen(QtGui.QPen(brush, width))
                p.drawPath(ring)
            p.setOpacity(k)
        if self._near > 0:
            glow = QtGui.QRadialGradient(self._pointer, 160)
            glow.setColorAt(0.0, qcolor(T.LOGIN_GOLD_TIP, 0.55 * self._near))
            glow.setColorAt(0.75, qcolor(T.LOGIN_GOLD_TIP, 0.0))
            p.setPen(QtGui.QPen(QtGui.QBrush(glow), 1.5))
            p.drawPath(rounded(r.adjusted(0.75, 0.75, -0.75, -0.75), self.RADIUS - 0.75))
        p.end()


# ---------------------------------------------------------------------------
# Page stack: only the page showing takes part in the layout
# ---------------------------------------------------------------------------

class PageStack(QtWidgets.QWidget):
    """QStackedWidget-like, but sized by the page showing, not the largest
    page, so the card can shrink and grow between pages."""

    currentChanged = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._pages = []
        self._index = -1

    def addWidget(self, page):
        self._pages.append(page)
        self.layout().addWidget(page)
        if self._index < 0:
            self._index = 0
        else:
            page.hide()
        return len(self._pages) - 1

    def setCurrentIndex(self, index):
        if index == self._index or not 0 <= index < len(self._pages):
            return
        self._pages[self._index].hide()
        self._index = index
        self._pages[index].show()
        self.currentChanged.emit(index)

    def setCurrentWidget(self, page):
        self.setCurrentIndex(self._pages.index(page))

    def currentIndex(self):
        return self._index

    def currentWidget(self):
        return self._pages[self._index] if self._index >= 0 else None

    def widget(self, index):
        return self._pages[index]

    def indexOf(self, page):
        return self._pages.index(page) if page in self._pages else -1

    def count(self):
        return len(self._pages)


# ---------------------------------------------------------------------------
# Text pieces
# ---------------------------------------------------------------------------

def title_label(text):
    label = QtWidgets.QLabel(text)
    label.setFont(font(28, BOLD, display=True, spacing=-0.7))
    label.setStyleSheet("color: %s; background: transparent;" % T.LOGIN_TEXT)
    return label


def subtitle_label(text):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setFont(font(14))
    label.setStyleSheet("color: %s; background: transparent;"
                        % rgba(T.LOGIN_TEXT_MUTED, 0.72))
    return label


class LinkButton(QtWidgets.QPushButton):
    """A text-only button: gold for links, muted for 'Back to sign in'."""

    def __init__(self, text, kind="gold", px=13, parent=None):
        super().__init__(text, parent)
        self.setFlat(True)
        self.setAutoDefault(False)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setFont(font(px, MEDIUM))
        if kind == "gold":
            base, hover = rgba(T.LOGIN_LINK, 0.92), T.LOGIN_GOLD_LABEL
        else:
            base, hover = rgba(T.LOGIN_TEXT_MUTED, 0.65), T.LOGIN_TEXT
        self.setStyleSheet(
            "QPushButton { background: transparent; border: none; padding: 0;"
            " color: %s; }"
            "QPushButton:hover { color: %s; }"
            "QPushButton:focus { text-decoration: underline; }"
            "QPushButton:disabled { color: %s; }"
            % (base, hover, rgba(T.LOGIN_TEXT_MUTED, 0.6))
        )


class BrandRow(QtWidgets.QWidget):
    """App icon and name, with an optional link on the right."""

    def __init__(self, icon_path, trailing=None, parent=None):
        super().__init__(parent)
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        icon = QtWidgets.QLabel()
        icon.setFixedSize(28, 28)
        if icon_path and os.path.exists(icon_path):
            icon.setPixmap(QtGui.QIcon(icon_path).pixmap(28, 28))
            icon.setScaledContents(True)
        row.addWidget(icon)
        name = QtWidgets.QLabel("JV Analyzer")
        name.setFont(font(15, DEMI, display=True))
        name.setStyleSheet("color: %s; background: transparent;" % T.LOGIN_TEXT)
        row.addWidget(name)
        row.addStretch(1)
        if trailing is not None:
            row.addWidget(trailing)


class NoticeBanner(QtWidgets.QFrame):
    """A tinted box with an icon: what went wrong, or what just worked."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("loginNotice")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)
        self._icon = QtWidgets.QLabel()
        self._icon.setFixedSize(16, 16)
        row.addWidget(self._icon, 0, QtCore.Qt.AlignTop)
        self._text = QtWidgets.QLabel()
        self._text.setWordWrap(True)
        self._text.setFont(font(13))
        row.addWidget(self._text, 1)
        self.kind = None
        self.hide()

    def show_error(self, message):
        self._set("error", message)

    def show_success(self, message):
        self._set("success", message)

    def clear(self):
        self.kind = None
        self._text.clear()
        self.hide()

    def text(self):
        return self._text.text() if self.kind else ""

    def _set(self, kind, message):
        self.kind = kind
        if kind == "error":
            tint, fg, icon = T.LOGIN_ERROR, T.LOGIN_ERROR_TEXT, "error"
            fill, edge = 0.10, 0.28
        else:
            tint, fg, icon = T.OK_GREEN, T.LOGIN_OK, "check"
            fill, edge = 0.12, 0.30
        self.setStyleSheet(
            "QFrame#loginNotice { background: %s; border: 1px solid %s;"
            " border-radius: 10px; }"
            "QFrame#loginNotice QLabel { color: %s; background: transparent;"
            " border: none; }" % (rgba(tint, fill), rgba(tint, edge), fg)
        )
        self._icon.setPixmap(icon_pixmap(icon, qcolor(
            T.LOGIN_ERROR if kind == "error" else T.LOGIN_OK)))
        self._text.setText(message)
        self.show()


class StepBar(QtWidgets.QWidget):
    """Gold segments for the steps done so far, and 'Step n of N'. The
    current step's segment fills in when the step appears."""

    def __init__(self, step, total, parent=None):
        super().__init__(parent)
        self.step, self.total = step, total
        self.setFixedHeight(18)
        self._fill = 1.0
        self._fill_anim = tween(self, 450, self._set_fill)

    def _set_fill(self, v):
        self._fill = v
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if animated(self):
            self._fill = 0.0
            later(self, 150, lambda: run(self._fill_anim, 0.0, 1.0))

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        f = font(12)
        p.setFont(f)
        label = "Step %d of %d" % (self.step, self.total)
        tw = QtGui.QFontMetricsF(f).horizontalAdvance(label)
        area = self.width() - tw - 12
        gap = 6.0
        seg = (area - gap * (self.total - 1)) / self.total
        y = (self.height() - 3) / 2.0
        p.setPen(QtCore.Qt.NoPen)
        for i in range(self.total):
            x = i * (seg + gap)
            p.setBrush(qcolor(T.LOGIN_TEXT, 0.14))
            p.drawRoundedRect(QtCore.QRectF(x, y, seg, 3), 1.5, 1.5)
            done = 1.0 if i < self.step - 1 else (self._fill if i == self.step - 1 else 0.0)
            if done > 0:
                p.setBrush(qcolor(T.LOGIN_GOLD))
                p.drawRoundedRect(QtCore.QRectF(x, y, seg * done, 3), 1.5, 1.5)
        p.setPen(qcolor(T.LOGIN_TEXT_MUTED, 0.6))
        p.drawText(QtCore.QRectF(self.width() - tw, 0, tw, self.height()),
                   QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, label)
        p.end()


class StatusChip(QtWidgets.QWidget):
    """A green pill with a tick, e.g. 'Email verified'. Status only."""

    def __init__(self, text, parent=None):
        super().__init__(parent)
        self._text = text
        self._font = font(12, MEDIUM)
        tw = QtGui.QFontMetrics(self._font).horizontalAdvance(text)
        self.setFixedSize(10 + 13 + 6 + tw + 12, 26)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QtGui.QPen(qcolor(T.OK_GREEN, 0.30), 1))
        p.setBrush(qcolor(T.OK_GREEN, 0.12))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        draw_check(p, QtCore.QRectF(10, 6.5, 13, 13), qcolor(T.LOGIN_OK), 2.2)
        p.setFont(self._font)
        p.setPen(qcolor(T.LOGIN_OK))
        p.drawText(QtCore.QRectF(29, 0, self.width() - 29, self.height()),
                   QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, self._text)
        p.end()


class _CheckItem(QtWidgets.QWidget):
    def __init__(self, text, parent=None):
        super().__init__(parent)
        self._text = text
        self.ok = False
        self._font = font(12)
        tw = QtGui.QFontMetrics(self._font).horizontalAdvance(text)
        self.setFixedSize(18 + tw + 2, 18)

    def set_ok(self, ok):
        if bool(ok) != self.ok:
            self.ok = bool(ok)
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        box = QtCore.QRectF(0, 2.5, 13, 13)
        if self.ok:
            draw_check(p, box, qcolor(T.LOGIN_OK), 2.4)
            color = qcolor(T.LOGIN_OK)
        else:
            p.setPen(QtGui.QPen(qcolor(T.LOGIN_TEXT_MUTED, 0.35), 1.2))
            p.drawEllipse(box.adjusted(2.5, 2.5, -2.5, -2.5))
            color = qcolor(T.LOGIN_TEXT_MUTED, 0.6)
        p.setFont(self._font)
        p.setPen(color)
        p.drawText(QtCore.QRectF(18, 0, self.width() - 18, self.height()),
                   QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, self._text)
        p.end()


class ChecksLine(QtWidgets.QWidget):
    """Live password rules under a form, or one error in their place."""

    def __init__(self, rules, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self._row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        self.items = [_CheckItem(text) for text in rules]
        for item in self.items:
            row.addWidget(item)
        row.addStretch(1)
        outer.addWidget(self._row)
        self._error = QtWidgets.QLabel()
        self._error.setWordWrap(True)
        self._error.setFont(font(13))
        self._error.setStyleSheet("color: %s; background: transparent;"
                                  % T.LOGIN_ERROR_LABEL)
        self._error.hide()
        outer.addWidget(self._error)

    def set_states(self, states):
        for item, ok in zip(self.items, states):
            item.set_ok(ok)

    def set_error(self, message):
        self._error.setText(message)
        self._row.hide()
        self._error.show()

    def clear_error(self):
        self._error.clear()
        self._error.hide()
        self._row.show()

    def text(self):
        return self._error.text() if not self._error.isHidden() else ""


# ---------------------------------------------------------------------------
# Text field with a floating label
# ---------------------------------------------------------------------------

class LoginField(QtWidgets.QWidget):
    """A 50 px field whose label sits inside it like a placeholder and floats
    up when the field is focused or filled. Gold when focused, red on error.

    ``edit`` is the real QLineEdit; the field passes focus to it.
    """

    HEIGHT = 50

    def __init__(self, label, password=False, placeholder="", reveal=True,
                 parent=None):
        super().__init__(parent)
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(QtCore.Qt.IBeamCursor)
        self._label = label
        self._sticky = bool(placeholder)
        self._up = 1.0 if self._sticky else 0.0
        self._focus = 0.0
        self._halo = 0.0
        self._error = False
        self._status = ("", None)

        self.edit = QtWidgets.QLineEdit(self)
        self.edit.setFrame(False)
        self.edit.setAttribute(QtCore.Qt.WA_MacShowFocusRect, False)
        self.edit.setFont(font(15, MEDIUM))
        self.edit.setTextMargins(0, 0, 0, 0)
        self.edit.setStyleSheet(
            "QLineEdit { background: transparent; border: none; padding: 0;"
            " color: %s; selection-background-color: %s; selection-color: %s; }"
            % (T.LOGIN_TEXT, rgba(T.LOGIN_GOLD, 0.35), T.LOGIN_TEXT))
        palette = self.edit.palette()
        palette.setColor(QtGui.QPalette.PlaceholderText, qcolor(T.LOGIN_TEXT_MUTED, 0.55))
        self.edit.setPalette(palette)
        if placeholder:
            self.edit.setPlaceholderText(placeholder)
        self.edit.setAccessibleName(label)
        self.setFocusProxy(self.edit)

        self.toggle = None
        if password:
            self.edit.setEchoMode(QtWidgets.QLineEdit.Password)
        if password and reveal:
            self.toggle = LinkButton("Show", px=12, parent=self)
            self.toggle.setFocusPolicy(QtCore.Qt.NoFocus)
            self.toggle.clicked.connect(self._toggle_echo)

        self._up_anim = tween(self, 180, self._set_up)
        self._focus_anim = tween(self, 200, self._set_focus)
        self._halo_anim = tween(self, 420, self._set_halo, QtCore.QEasingCurve.OutBack)

        self.edit.installEventFilter(self)
        self.edit.textChanged.connect(lambda _t: self._sync(self.edit.hasFocus()))

    # -- public -------------------------------------------------------------

    def text(self):
        return self.edit.text()

    def setText(self, text):
        self.edit.setText(text)

    def set_error(self, on):
        if bool(on) != self._error:
            self._error = bool(on)
            self.update()
            self._update_card()

    def has_error(self):
        return self._error

    def set_status(self, text, ok=None):
        """Short note inside the field on the right, e.g. 'Available'."""
        self._status = (text, ok)
        self._place()
        self.update()

    def status(self):
        return self._status

    # -- behaviour ----------------------------------------------------------

    def eventFilter(self, obj, event):
        if obj is self.edit:
            if event.type() == QtCore.QEvent.FocusIn:
                self._sync(True)
            elif event.type() == QtCore.QEvent.FocusOut:
                self._sync(False)
        return False

    def _sync(self, focused):
        motion = animated(self)
        up = 1.0 if (self._sticky or focused or self.edit.text()) else 0.0
        run(self._up_anim, self._up, up, motion)
        run(self._focus_anim, self._focus, 1.0 if focused else 0.0, motion)
        run(self._halo_anim, self._halo, 1.0 if focused else 0.0, motion)

    def _set_up(self, v):
        self._up = v
        self.update()

    def _set_focus(self, v):
        self._focus = v
        self.update()

    def _set_halo(self, v):
        self._halo = v
        self._update_card()

    def _update_card(self):
        card = card_of(self)
        if card is not None:
            r = QtCore.QRect(self.mapTo(card, QtCore.QPoint(0, 0)), self.size())
            card.update(r.adjusted(-20, -20, 20, 20))

    def _toggle_echo(self):
        hidden = self.edit.echoMode() == QtWidgets.QLineEdit.Password
        self.edit.setEchoMode(QtWidgets.QLineEdit.Normal if hidden
                              else QtWidgets.QLineEdit.Password)
        self.toggle.setText("Hide" if hidden else "Show")
        self._place()

    def mousePressEvent(self, event):
        self.edit.setFocus(QtCore.Qt.MouseFocusReason)
        super().mousePressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def _place(self):
        right = 14
        if self.toggle is not None:
            self.toggle.adjustSize()
            tw = self.toggle.sizeHint().width()
            self.toggle.setGeometry(self.width() - 13 - tw, 15, tw, 20)
            right += tw + 10
        text, _ok = self._status
        if text:
            right += QtGui.QFontMetrics(font(12)).horizontalAdvance(text) + 28
        self.edit.setGeometry(14, 21, max(10, self.width() - 14 - right), 22)

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        f = self._focus
        if self._error:
            border = qcolor(T.LOGIN_ERROR, 0.65 + 0.10 * f)
        else:
            border = mix(qcolor(T.LOGIN_TEXT, 0.12), qcolor(T.LOGIN_GOLD, 0.55), f)
        p.setPen(QtGui.QPen(border, 1))
        p.setBrush(qcolor(T.LOGIN_TEXT, 0.06 + 0.03 * f))
        p.drawRoundedRect(r, 12, 12)

        up = self._up
        if self._error:
            color = qcolor(T.LOGIN_ERROR_LABEL, 0.85 + 0.15 * f)
        else:
            color = mix(qcolor(T.LOGIN_TEXT_MUTED, 0.62), qcolor(T.LOGIN_GOLD_LABEL), f)
        label_font = font(15, MEDIUM if up > 0.5 else NORMAL)
        scale = 1.0 - up * (1.0 - 11.5 / 15.0)
        p.save()
        p.translate(14, 15 + (7 - 15) * up)
        p.scale(scale, scale)
        p.setFont(label_font)
        p.setPen(color)
        p.drawText(QtCore.QPointF(0, QtGui.QFontMetricsF(label_font).ascent()), self._label)
        p.restore()

        text, ok = self._status
        if text:
            status_font = font(12, MEDIUM)
            tw = QtGui.QFontMetricsF(status_font).horizontalAdvance(text)
            color = qcolor(T.LOGIN_OK if ok else T.LOGIN_ERROR_LABEL)
            x = self.width() - 14 - tw
            if ok:
                draw_check(p, QtCore.QRectF(x - 17, 18.5, 13, 13), color, 2.2)
            p.setFont(status_font)
            p.setPen(color)
            p.drawText(QtCore.QRectF(x, 0, tw + 1, self.height()),
                       QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)
        p.end()

    def paint_halo(self, p, offset, fade):
        k = self._halo
        if k <= 0.01 and not self._error:
            return
        color = T.LOGIN_ERROR if self._error else T.LOGIN_GOLD
        spread = 3.5 * (1.0 if self._error else k)
        strength = 1.0 if self._error else min(1.0, k)
        r = QtCore.QRectF(offset.x(), offset.y(), self.width(), self.height())
        inner = rounded(r, 12)
        p.save()
        p.setOpacity(p.opacity() * fade)
        p.setPen(QtCore.Qt.NoPen)
        if not self._error:
            for g, a in ((16, 0.020), (10, 0.028), (6, 0.034)):
                outer = rounded(r.adjusted(-g, -g, g, g), 12 + g)
                p.setBrush(qcolor(color, a * strength))
                p.drawPath(outer.subtracted(inner))
        outer = rounded(r.adjusted(-spread, -spread, spread, spread), 12 + spread)
        p.setBrush(qcolor(color, 0.10 * strength))
        p.drawPath(outer.subtracted(inner))
        p.restore()


# ---------------------------------------------------------------------------
# The primary button
# ---------------------------------------------------------------------------

class LoginButton(QtWidgets.QPushButton):
    """Teal button. A sheen crosses it on hover; while the app works the
    label shimmers ('Signing in'); after success it turns green with a tick
    ('Signed in')."""

    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setFixedHeight(48)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setAutoDefault(False)
        self.setDefault(False)
        self.setFocusPolicy(QtCore.Qt.TabFocus)
        self.setFont(font(15, DEMI))
        self.state = "idle"
        self._state_text = ""
        self._hover = 0.0
        self._press = 0.0
        self._sheen = -1.0
        self._check = 0.0
        self._shimmer = 0.0
        self._hover_anim = tween(self, 160, self._setter("_hover"))
        self._press_anim = tween(self, 90, self._setter("_press"))
        self._sheen_anim = tween(self, 700, self._setter("_sheen"))
        self._check_anim = tween(self, 380, self._setter("_check"))
        self._shimmer_timer = QtCore.QTimer(self)
        self._shimmer_timer.setInterval(16)
        self._shimmer_timer.timeout.connect(self._step_shimmer)
        self.pressed.connect(lambda: run(self._press_anim, self._press, 1.0, animated(self)))
        self.released.connect(lambda: run(self._press_anim, self._press, 0.0, animated(self)))

    def _setter(self, name):
        def set_value(v):
            setattr(self, name, v)
            self.update()
        return set_value

    def _step_shimmer(self):
        self._shimmer = (self._shimmer + 0.016 / 0.9) % 1.0
        self.update()

    # -- states -------------------------------------------------------------

    def set_busy(self, text):
        self.state, self._state_text = "busy", text
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        if animated(self):
            self._shimmer_timer.start()
        self.update()

    def set_done(self, text):
        self.state, self._state_text = "done", text
        self._shimmer_timer.stop()
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        run(self._check_anim, 0.0, 1.0, animated(self))
        self.update()
        card = card_of(self)
        if card is not None:
            card.update()

    def reset(self):
        self.state, self._state_text = "idle", ""
        self._shimmer_timer.stop()
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, False)
        self._check = 0.0
        self.update()
        card = card_of(self)
        if card is not None:
            card.update()

    def shown_text(self):
        return self._state_text if self.state != "idle" else self.text()

    # -- events -------------------------------------------------------------

    def enterEvent(self, event):
        motion = animated(self)
        run(self._hover_anim, self._hover, 1.0, motion)
        if motion and self.state == "idle" and self.isEnabled():
            run(self._sheen_anim, -0.3, 1.3)
        super().enterEvent(event)

    def leaveEvent(self, event):
        run(self._hover_anim, self._hover, 0.0, animated(self))
        super().leaveEvent(event)

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if not self.isEnabled():
            p.setOpacity(0.55)
        s = 1.0 - 0.015 * self._press
        c = r.center()
        p.translate(c)
        p.scale(s, s)
        p.translate(-c)
        path = rounded(r, 12)
        done = self.state == "done"
        top = T.LOGIN_SUCCESS_TOP if done else T.LOGIN_BUTTON_TOP
        bottom = T.LOGIN_SUCCESS_BOTTOM if done else T.LOGIN_BUTTON_BOTTOM
        fill = QtGui.QLinearGradient(0, r.top(), 0, r.bottom())
        fill.setColorAt(0.0, QtGui.QColor(top))
        fill.setColorAt(1.0, QtGui.QColor(bottom))
        p.fillPath(path, fill)
        if self._hover > 0 and self.state == "idle" and self.isEnabled():
            p.fillPath(path, qcolor(T.LOGIN_TEXT, 0.07 * self._hover))

        p.save()
        p.setClipPath(path)
        if -0.3 < self._sheen < 1.3:
            x = r.left() + self._sheen * r.width()
            sheen = QtGui.QLinearGradient(x - 45, r.top(), x + 45, r.bottom())
            sheen.setColorAt(0.0, qcolor(T.LOGIN_TEXT, 0.0))
            sheen.setColorAt(0.5, qcolor(T.LOGIN_TEXT, 0.20))
            sheen.setColorAt(1.0, qcolor(T.LOGIN_TEXT, 0.0))
            p.fillRect(r, sheen)
        p.setPen(QtGui.QPen(qcolor(T.LOGIN_TEXT, 0.18), 1))
        p.drawLine(QtCore.QPointF(r.left() + 10, r.top() + 1),
                   QtCore.QPointF(r.right() - 10, r.top() + 1))
        p.restore()

        if self.hasFocus():
            p.setPen(QtGui.QPen(qcolor(T.LOGIN_GOLD_LABEL, 0.75), 1.5))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawPath(rounded(r.adjusted(1.5, 1.5, -1.5, -1.5), 10.5))

        f = self.font()
        p.setFont(f)
        fm = QtGui.QFontMetricsF(f)
        if self.state == "busy":
            text = self._state_text
            tw = fm.horizontalAdvance(text)
            left = c.x() - tw / 2
            x0 = left + (self._shimmer * 1.4 - 0.4) * tw
            shimmer = QtGui.QLinearGradient(x0, 0, x0 + 0.4 * tw, 0)
            shimmer.setColorAt(0.0, qcolor(T.LOGIN_TEXT, 0.55))
            shimmer.setColorAt(0.5, qcolor(T.LOGIN_TEXT, 1.0))
            shimmer.setColorAt(1.0, qcolor(T.LOGIN_TEXT, 0.55))
            p.setPen(QtGui.QPen(QtGui.QBrush(shimmer), 1))
            p.drawText(r, QtCore.Qt.AlignCenter, text)
        elif done:
            text = self._state_text
            tw = fm.horizontalAdvance(text)
            left = c.x() - (18 + 8 + tw) / 2
            draw_check(p, QtCore.QRectF(left, c.y() - 9, 18, 18),
                       qcolor(T.LOGIN_TEXT), 2.4, self._check)
            p.setPen(qcolor(T.LOGIN_TEXT, min(1.0, self._check * 1.5)))
            p.drawText(QtCore.QRectF(left + 26, r.top(), tw + 2, r.height()),
                       QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, text)
        else:
            p.setPen(qcolor(T.LOGIN_TEXT))
            p.drawText(r, QtCore.Qt.AlignCenter, self.text())
        p.end()

    def paint_halo(self, p, offset, fade):
        if not self.isEnabled():
            return
        color = T.LOGIN_SUCCESS_TOP if self.state == "done" else T.LOGIN_BUTTON_GLOW
        r = QtCore.QRectF(offset.x(), offset.y(), self.width(), self.height())
        base = r.adjusted(8, 16, -8, 0)
        p.save()
        p.setOpacity(p.opacity() * fade)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcolor(color, 0.07))
        for i in range(8):
            g = i * 3
            p.drawRoundedRect(base.adjusted(-g, -g, g, g), 12 + g, 12 + g)
        p.restore()


# ---------------------------------------------------------------------------
# Six boxes for the emailed code
# ---------------------------------------------------------------------------

class _DigitBox(QtWidgets.QLineEdit):
    def __init__(self, owner, index):
        super().__init__(owner)
        self._owner, self._index = owner, index
        self.setMaxLength(1)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setValidator(QtGui.QRegExpValidator(QtCore.QRegExp("[0-9]?"), self))
        self.setFont(font(22, DEMI))
        self.setAttribute(QtCore.Qt.WA_MacShowFocusRect, False)
        self.setAccessibleName("Digit %d of 6" % (index + 1))
        self.setProperty("bad", False)
        self._halo = 0.0
        self._halo_anim = tween(self, 420, self._set_halo, QtCore.QEasingCurve.OutBack)

    def _set_halo(self, v):
        self._halo = v
        card = card_of(self)
        if card is not None:
            r = QtCore.QRect(self.mapTo(card, QtCore.QPoint(0, 0)), self.size())
            card.update(r.adjusted(-8, -8, 8, 8))

    def focusInEvent(self, event):
        super().focusInEvent(event)
        later(self, 0, self.selectAll)
        run(self._halo_anim, self._halo, 1.0, animated(self))

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        run(self._halo_anim, self._halo, 0.0, animated(self))

    def keyPressEvent(self, event):
        if event.matches(QtGui.QKeySequence.Paste):
            self._owner.paste(QtWidgets.QApplication.clipboard().text())
            return
        key, text = event.key(), event.text()
        if text and text.isdigit():
            self.setText(text)
            self._owner.focus_box(self._index + 1)
            return
        if key == QtCore.Qt.Key_Backspace:
            if self.text():
                self.clear()
            else:
                self._owner.focus_box(self._index - 1, clear=True)
            return
        if key == QtCore.Qt.Key_Left:
            self._owner.focus_box(self._index - 1)
            return
        if key == QtCore.Qt.Key_Right:
            self._owner.focus_box(self._index + 1)
            return
        if key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self._owner.submitted.emit()
            return
        super().keyPressEvent(event)

    def paint_halo(self, p, offset, fade):
        k = self._halo
        bad = bool(self.property("bad"))
        if k <= 0.01 and not bad:
            return
        color = T.LOGIN_ERROR if bad else T.LOGIN_GOLD
        spread = 3.5 if bad else 3.5 * k
        r = QtCore.QRectF(offset.x(), offset.y(), self.width(), self.height())
        ring = rounded(r.adjusted(-spread, -spread, spread, spread), 12 + spread)
        p.save()
        p.setOpacity(p.opacity() * fade)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcolor(color, 0.10 * (1.0 if bad else min(1.0, k))))
        p.drawPath(ring.subtracted(rounded(r, 12)))
        p.restore()


class OtpBoxes(QtWidgets.QWidget):
    """Six one-digit boxes. Typing moves on, backspace moves back, pasting
    six digits fills them all. Emits ``completed`` when all six are filled."""

    completed = QtCore.pyqtSignal(str)
    changed = QtCore.pyqtSignal()
    submitted = QtCore.pyqtSignal()

    GAP = 8
    HEIGHT = 54

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(self.HEIGHT)
        self._dx = 0.0
        self.boxes = [_DigitBox(self, i) for i in range(6)]
        for box in self.boxes:
            box.textChanged.connect(self._on_changed)
        self._apply_style()
        self._shake_anim = tween(self, 460, self._set_shake, QtCore.QEasingCurve.Linear)

    def _apply_style(self):
        self.setStyleSheet(
            "QLineEdit { background: %s; border: 1px solid %s; border-radius: 12px;"
            " color: %s; padding: 0; selection-background-color: %s; }"
            "QLineEdit:focus { border: 1px solid %s; background: %s; }"
            "QLineEdit[bad=\"true\"] { border: 1px solid %s; }"
            % (rgba(T.LOGIN_TEXT, 0.06), rgba(T.LOGIN_TEXT, 0.12), T.LOGIN_TEXT,
               rgba(T.LOGIN_GOLD, 0.35), rgba(T.LOGIN_GOLD, 0.60),
               rgba(T.LOGIN_TEXT, 0.09), rgba(T.LOGIN_ERROR, 0.75)))

    def code(self):
        return "".join(box.text() for box in self.boxes)

    def clear(self):
        for box in self.boxes:
            box.blockSignals(True)
            box.clear()
            box.blockSignals(False)
        self.changed.emit()

    def focus_box(self, index, clear=False):
        if 0 <= index < 6:
            box = self.boxes[index]
            if clear:
                box.clear()
            box.setFocus(QtCore.Qt.OtherFocusReason)

    def paste(self, text):
        digits = [ch for ch in (text or "") if ch.isdigit()][:6]
        if not digits:
            return
        for box in self.boxes:
            box.blockSignals(True)
            box.clear()
            box.blockSignals(False)
        for box, digit in zip(self.boxes, digits):
            box.blockSignals(True)
            box.setText(digit)
            box.blockSignals(False)
        self.focus_box(min(len(digits), 5))
        self._on_changed()

    def set_error(self, on):
        for box in self.boxes:
            box.setProperty("bad", bool(on))
            box.style().unpolish(box)
            box.style().polish(box)
            box.update()
        card = card_of(self)
        if card is not None:
            card.update()

    def shake(self):
        run(self._shake_anim, 0.0, 1.0, animated(self))

    def _set_shake(self, t):
        self._dx = 7.0 * math.sin(t * math.pi * 6) * (1.0 - t)
        self._place()
        card = card_of(self)
        if card is not None:
            card.update()

    def _on_changed(self, *_):
        self.changed.emit()
        code = self.code()
        if len(code) == 6:
            self.completed.emit(code)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def _place(self):
        w = (self.width() - self.GAP * 5) / 6.0
        for i, box in enumerate(self.boxes):
            x = i * (w + self.GAP) + self._dx
            box.setGeometry(int(round(x)), 0, int(round(w)), self.HEIGHT)
