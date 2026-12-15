# UI & theme — read before touching `gui/`, `windows/` or `spo/spo_widget.py`

## The design system lives in `gui/theme/`

`gui/theme/` is the single source of truth ("Precision Instrument Interface",
see DESIGN.md):

- `tokens.py` — colors, spacing, radii. Primary is slate teal `#053a46`, **not**
  blue. New colors go here, never inline.
- `fonts.py` — Geist/Inter/JetBrains Mono loader plus `label_font()` /
  `data_font()` factories. **QSS has no letter-spacing property** — use the
  factories when you need tracking.
- `stylesheet.py` — the base/dialog QSS builders.
- `plots.py` — pyqtgraph styling. `style_plot()` pins the left-axis width so
  side-by-side plots align.

`gui/style.py` and `gui/calibration_style.py` are **legacy shims** that
re-export theme values under the old names (`BASE_STYLESHEET`,
`COLOR_ACCENT_BLUE`, …). Never edit colors there — edit `theme/tokens.py`.

`DIALOG_STYLESHEET` is applied at the `QApplication` level so every popup
matches. `main.py` calls `load_design_fonts()` + `apply_global_plot_config()`
before any window is built.

Layout spacing uses the `SPACING_XS/SM/MD/LG` tokens, not hardcoded pixels.

## Color semantics

- **All interactive controls are teal** — buttons, toggles, checkboxes (plain
  fill, no glyph, checked = `#053a46`).
- **Green (`#10b981`) is reserved strictly for status**: instrument-connected
  dots, PASS states. Do not reintroduce green controls.
- **Red** is for errors, abort and logout.
- Named object selectors (`#QueueButton`, `#AbortButton`,
  `#SavePlotButton`, `#BottomTabBar`) hold per-button overrides in
  `jv_analyzer_window.py`.
- **Advanced mode selector** (`gui/widgets/mode_selector.py`, `#ModeSelector`):
  a drop-down, not one button per mode (the row was full at three). It is
  painted in code from the tokens: a teal-gradient header with a "MEASUREMENT
  MODE" caption, and two-line rows (code badge, name, description) in the
  list. It only *requests* a mode (`mode_requested`); the window decides and
  `_show_mode()` moves the selector, so a refused switch never shows the wrong
  mode. A new mode is one `add_mode()` call plus its `ModeSpec`. The mouse
  wheel is ignored so scrolling the sidebar cannot switch views.
- The **sign-in window (`auth/`) has its own dark palette**: the `LOGIN_*`
  block in `tokens.py`, because it sits on a dark photograph. It still keeps
  the rules: buttons teal, green only for a status, red only for a problem.
  Gold (the app icon's) marks the card's edge, the focused field and the step bar.

## The sign-in window — one window, every step inside the card

`auth/login_dialog.py` wires the flow and `auth/login_widgets.py` draws it.
- Sign in, create account and reset password are pages of one frosted card
  (`stacked`). The steps with an emailed code ("Step 2 of 3") change *inside*
  the card. There is no second dialog: an earlier version opened the code
  entry as a pop-up, and the reset flow lost its place.
- Qt has no live backdrop blur. `LoginScene` blurs the background once and
  `GlassCard` paints the part under itself. The background must therefore
  never move, so there is no parallax.
- Halos and button glows sit outside their widget's rectangle, so the card
  paints them: any descendant with `paint_halo(painter, offset, fade)` gets one.
- The beam timer repaints only the card's edge band, about 2 ms a frame. The
  whole card is repainted only when the pointer moves near it.
- `LoginDialog(animate=False)` does every step at once and synchronously.
  `tools/render_auth_previews.py` and `tests/auth/test_login_dialog.py` use it.
- Esc inside a flow goes back to sign-in. Only Esc on the sign-in page closes
  the window, which exits the app.
- Fonts: Bricolage Grotesque for headings and IBM Plex Sans for text, bundled
  in `resources/fonts/` as static weights (Qt 5 cannot pick weights from a
  variable font). Windows lists each weight under a legacy family name;
  `fonts.weighted_family()` asks for that name, or the weight would be faked.

## Bypass MUX — one switch, two tabs, every channel card

"Bypass MUX" is a `ToggleSwitch` on both Instrument tabs (Combined, and the
Advanced one every mode shares). `_on_bypass_mux_toggled` checks
`_bypass_change_refused()` first, then applies the change and mirrors it to
the other tab with `set_bypass_mux()` (signals blocked, then
`sync_visual_state()`), as the address override does. Switching it on starts
the relay release and then asks for confirmation; the question is the
operator's reading time while the ~3 s release runs. Cancel puts everything
back. A relay warning that arrives while the question is open waits for it to
close, so two dialogs never stack. While it is on:

- every "Channel Selection" card is hidden and a `DirectChannelCard` is
  shown beside it (`gui/widgets/direct_channel_card.py`). The window finds the
  cards by that title, so a new channel card needs that title to be covered;
- the MUX light is `OUTLINE_VARIANT` grey with the tooltip "MUX: Bypassed",
  neither green (connected) nor red (error).

## Shared-widget rule

The bottom section (Experiment Queue browser + Channel Analysis panel) and
`plot_widget` are **single instances** shared between the combined and Advanced
views, reparented in `_on_mode_button_click`. Never instantiate a second copy
per view: the Manager and controller bind to
`self.browser_widget`/`self.analysis_panel`, and a duplicate leaves one view
permanently blank. Regression test:
`tests/gui/test_shared_bottom_section.py`.

## The Log page — one design in every view

Every graph area carries the same centred **Plot | Log** pill bar, built by
`_make_plot_log_switch()`: the JV+MPP graphs, the Advanced JV plot and the
Advanced MPP, SPO and SPC views (those three through `_wrap_in_plot_log()`).
Switching view never moves the log or changes how it looks. The log replaces
only the graph it sits above — the Experiment Queue below stays visible — and
the view's Save-plot button hides on the Log page.

**Save Plot as PNG — one routine, one placement rule.** Every button calls
`_save_plot_png(plot, mode)` (PlotItem or PlotWidget; the dialog opens in the
mode's folder on the experiment name). For MPP, SPO and SPC the button is made
by `_wrap_in_plot_log(graph, plot, folder)` and inserted **directly below the
plot's card**, before Live Metrics — the J‑V layout: plot, button, next
section. A view gets it by passing its plot; never build a second button or a
second export path. A placeholder view (package not installed) passes no plot
and gets no button. `tests/gui/test_save_plot_png.py`.

**Notes — one widget, last in every sidebar.** `gui/widgets/notes_section.py`
(`NotesSection`) is the box in the J‑V, combined, SPO, MPP and SPC tabs,
added as the form's last row, under Channel Selection. Each tab locks it in
`set_config_enabled`. Start reads `notes_section.values()` once into
`controller.current_notes_text / current_save_notes`, which the run's report
writes as `[[ NOTES ]]`; "Save in file" unticked passes `""`. A new view adds
the widget and that one read; never build a second notes box.
`tests/gui/test_notes_section.py`.

pymeasure's `LogWidget` is **gone**, along with its handler and the
`_create_fallback_handler` path. It could not be used in more than one place:
`_blinking_start()` does `self.parent().parent()` and calls `tabBar()` on the
result, so it only survives inside a `QTabWidget`, and its blink state
(`_blink_qtimer`, `_blink_color`, `tab_index`) lives in **class** attributes,
so two instances fight over one timer. That parentless class-level QTimer is one
known dangling-pointer source (hence the `_revive_pymeasure_blink_timer`
workaround in `tests/conftest.py`), but removing the widget did **not** stop
the intermittent segfault — see G1 in AUDIT.md.

`gui/widgets/log_panel.py` replaces it:

- **Three `LogPanel` widgets, one handler.** Each view owns a panel, but
  `install_root_handler()` puts a single `QtLogHandler` on the root logger and
  every panel connects to its signal. A handler per panel would mean three
  formatting passes per record and three handlers left on the process-wide root
  logger each time `main.py`'s relogin loop builds a new window.
- **Shared history.** `_history` keeps the last `MAX_LINES` records, so a panel
  shown for the first time mid-session is not blank.
- **Records arrive on the measurement worker threads.** The handler is a
  `QObject` that emits a signal; the queued connection is what makes touching
  the widget legal. `_on_record` also catches `RuntimeError` and unsubscribes,
  because PyQt only auto-disconnects when the *Python* wrapper is collected,
  which can be long after the C++ object is gone.
- The emitter is a parentless QObject held by a module global, so
  `install_root_handler()` touches it and rebuilds if SIP collected it — the
  same failure mode the conftest works around for pymeasure's timer.

Severity is carried by colour **and** a fixed-width tag (`WARN`, `ERR `),
because colour alone does not survive a screenshot pasted into a bug report.
INFO gets a blank tag so the message column still lines up. A warning or error
arriving while the plots are showing marks that view's Log tab (`Log  •`, red)
until the operator opens it. Regression tests: `tests/gui/test_log_panel.py`.

## Two controls that lied about their state

- **Device architecture** (`ParameterTab`): n-i-p and p-i-n were two shades of
  the same teal, so the selected architecture was unreadable — and it flips the
  sign convention of every metric. p-i-n is now `tokens.ARCH_PIN_RED`, a
  *desaturated* red, deliberately not `ERROR_BRIGHT`: functional red means
  something is wrong, and an architecture choice never is. The active side's
  label carries the colour and the weight.
- **Hold-voltage source** (Advanced→SPO): Manual/Quick JV shared the generic
  `ModeButton` object name, whose inner-tab style paints the unselected button
  pale grey on transparent — indistinguishable from disabled, so operators did
  not realise Quick JV was a choice. They are now `#HoldModeButton`: outlined
  teal when unselected, solid teal when selected.

Both are pinned by pixel-reading tests in
`tests/gui/test_control_affordances.py`, not by asserting on QSS text.

## pyqtgraph's ViewBox registry must be pruned

`ViewBox.__init__` ends with `updateAllViewLists()`, which walks
`ViewBox.AllViews` and calls a method on **every** entry. That dictionary is
weak on the Python *wrapper*, not on the C++ object, so every ViewBox from a
closed window stays in it while anything still holds the wrapper. The JV+SPO
view registers four, and `main.py` builds a new window on each trip round the
relogin loop: measured, three open/close cycles left 12 of 12 entries pointing
at destroyed objects and the list only grew.

`theme.forget_dead_viewboxes()` drops them. `JVAnalyzerWindow` calls it at the
top of `_layout()` (before any plot exists) and in `closeEvent`, which holds
the registry at four. Regression test in
`tests/gui/test_control_affordances.py`.

## Combined-view plot symmetry

The JV and MPP plots must line up as a pair: same frame size, same height of
data area. The MPP plot's tracked-voltage axis sits on its right, inside the
frame, so its data area is narrower by that axis (about 57 px). That is
intended: padding the JV plot to match leaves a blank strip beside it, which
was tried and looks worse. `tools/render_preview.py` adds the axis back
before comparing widths.
The MPP heading's six readouts live in a `TitledReadouts`
(`gui/widgets/readout_strip.py`). They fold into aligned columns rather than
clip: one line on a 1920 px screen, two or three beside the title, and under
the title in a narrow window. Whenever the heading grows, the J-V heading
grows with it, so the plots keep the same height. Don't go back to labels
that shrink to zero width: Qt clips them mid-word.
`_set_plot_widget_chrome_visible(False)` hides the pymeasure `PlotWidget`'s
internal chrome (axis selectors, coordinates label, margins) in the combined
view and restores it for Advanced; both plots get `theme.style_plot()` (fixed
axis width). Do not add per-panel chrome that breaks the symmetry. A pymeasure
`PlotWidget` composite = selector row + PlotFrame (+ coordinates label) +
margins; hide/restore only via `_set_plot_widget_chrome_visible`.

## Qt/QSS traps (each cost real debugging time)

- QSS has **no letter-spacing**. Use the font factories.
- A **per-widget stylesheet drops inherited box-model properties** — always
  restate padding and border.
- `QPushButton.sizeHint()` **ignores child layouts** — use
  `setSizeConstraint(SetMinimumSize)`.
- A `QLabel` without word wrap forces its full text width as its minimum and can
  clip a whole panel.
- A `QLabel` holding a pixmap reports `heightForWidth`: a squeezed width also
  shrinks its layout height while the pixmap stays full size and clips on all
  four sides. Set `label.setMinimumSize(scaled.size())` and crop wide white
  margins before scaling.
- **Unhandled exceptions in Qt slots abort the whole process** (qFatal) —
  validate inputs *before* mutating state like `is_busy`.
- **The mouse wheel changes any QComboBox / QSpinBox under the pointer**,
  clicked or not: scrolling the sidebar flipped Sense Mode and unit
  selectors. `gui/wheel_guard.py` (installed once in `main.py`) ignores the
  wheel on all of them so the panel scrolls instead — don't add per-widget
  `wheelEvent` overrides. Offscreen tests can't see the panel scroll (Qt
  only passes real mouse events up); they check the field leaves the event
  unaccepted. `tests/gui/test_wheel_guard.py`.

## Verifying a UI change

```bash
QT_QPA_PLATFORM=offscreen python3 tools/render_preview.py
```

Renders every window offscreen, writes PNGs to `tools/previews/`, and prints
numeric PASS/FAIL geometry checks (plot alignment, widget existence) — no vision
needed. This is sufficient for layout and clipping bugs.

The Gemini vision pass is for **deliberate visual redesigns only** — a
color-token or layout overhaul a bounding-box check cannot judge. Never to
answer a question that's readable from the code. It needs `GEMINI_API_KEY` (or
`GOOGLE_API_KEY`):

```bash
python3 tools/vision_inspector.py tools/previews/<window>.png --scenario style-check
```

`--verify` adds an adversarial second pass; `--scenario layout-check` and
`match-reference` also exist. See the `ui-preview` skill.
