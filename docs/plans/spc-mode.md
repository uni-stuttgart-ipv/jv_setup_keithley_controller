# Spec — SPC (constant-current hold) and the Advanced mode drop-down

Status: **built, awaiting the rig check.** Agreed 2026-12-14; tracks GitHub issue #25. All seven steps are done; the SPC package is `src/solarjv_analyzer/spc/`. What only the rig can confirm is below and in [`docs/lab-checklist-2026-12-14.md`](../lab-checklist-2026-12-14.md).

Two changes, done in this order:

- **Part A — mode drop-down.** The Advanced tab's JV / SPO / MPP buttons become
  one drop-down, because a fourth button would crowd the row (professor's
  suggestion). No other behaviour changes.
- **Part B — SPC.** A fourth Advanced mode: SPO with the roles swapped. The
  Keithley holds a **current** and logs the **voltage** over time.

| | SPO (existing) | SPC (new) |
|---|---|---|
| Held | voltage = Vmpp | current = Impp |
| Measured | current over time | voltage over time |
| Limit | compliance current | compliance voltage |

Holding **0 A** keeps the cell at open circuit, which is the "Voc tracking"
test the old IPV LabVIEW software offered (its "DC" tab, *Source I, Measure V*).

---

## Part A — the drop-down

- One drop-down replaces the button row in the same place, object name
  `ModeSelector`. Design chosen 2026-12-14: **Option B, "header"** (the plain
  base-style QComboBox was rejected as too basic).
  - **Closed:** a filled bar, rounded 12 px, with a horizontal gradient from
    `PRIMARY` to `PRIMARY_CONTAINER`, about 58 px tall.
    - A small letter-spaced caption **"MEASUREMENT MODE"** in
      `PRIMARY_FIXED_DIM`, with the mode name below it in white, heading font,
      16 px semi-bold.
    - On the right: a translucent white chip with the mode code (JV / MPP /
      SPO / SPC), a thin divider, and a white chevron.
  - **Open:** one 56 px row per mode.
    - Each row has a dark-teal badge with the code, the name (heading font)
      and a one-line description (body font, `ON_SURFACE_VARIANT`).
    - The active mode is tinted `SECONDARY_CONTAINER` and has a teal check
      mark. The row under the pointer is tinted `SURFACE_LOW`.
    - A module that isn't installed shows a `SURFACE_HIGH` badge and `OUTLINE`
      text.
  - It is painted in code: a `QComboBox` subclass with a custom `paintEvent`,
    plus a `QStyledItemDelegate` for the rows. Every colour comes from
    `gui/theme/tokens.py`, none inline.
  - Descriptions:
    - J-V Sweep: "Forward and reverse current-voltage sweep"
    - MPP Tracking: "Follows the maximum power point over time"
    - SPO: "Holds Vmpp, logs current and power"
    - SPC: "Holds Impp, logs voltage and power"
- Entries: **J-V Sweep, MPP Tracking, SPO, SPC.**
- A mode whose module is not installed is greyed out, with the same tooltip
  the buttons show today.
- A refused switch snaps back to the running mode, as the buttons do now.
- The attributes `jv_mode_button`, `mpp_mode_button`, `spo_mode_button` and
  `mode_button_group` are **removed**. `ModeSpec` stores the drop-down entry
  instead. The test lines that used the buttons are updated. Grep the whole
  repo for the names first: nothing in the controller or `render_preview.py`
  binds to them today.
- **Before the drop-down, as its own fix:** switching views is refused while
  **any** run is active. Today only J-V and SPO block it, so an MPP run or a
  Quick JV can be hidden along with its Abort button while the source is on.

---

## Part B — SPC

### B1. Setpoint

- **Hold current** comes from a **Quick JV** (filled with |Impp|) or is typed
  in by hand (Manual), like the SPO card's Manual / Quick JV.
- The operator enters the **size**. The **n-i-p / p-i-n toggle sets the sign**:
  - n-i-p: the held current is **negative** (the cell generating);
  - p-i-n: the held current is **positive**.
- If the sign the Quick JV measured disagrees with the toggle, the log says
  so. Nothing is blocked.
- **0 A** = open circuit = Voc tracking. A hint under the field says so.

### B2. Instrument settings (like the LabVIEW DC tab)

- `:SOUR:FUNC CURR`, `:SENS:FUNC 'VOLT'`. No code sources current today, so
  this setup is new.
- **Compliance Voltage**: an editable field, default **21 V** (the 2400's
  maximum). No auto-stop, no limit derived from Voc. Restrictions are added
  only if lab feedback asks for them.
  - Known consequence, accepted: if a cell cannot supply the held current, the
    Keithley drives it as far as the compliance limit into reverse bias.
- Source and measure **Range** with an **Auto** checkbox.
- 2-wire / 4-wire from the Instrument tab; NPLC 1.

### B3. Run settings

- One channel per run (same as SPO and MPP).
- Sampling interval: default 1 s. Averages per sample: default 1.
- A set duration. Abort keeps everything measured so far in a report.
- Optional pre-conditioning delay before logging starts, default 0 s.
- On abort or error: `:OUTP OFF` then `:ABOR`, as every other mode does.

### B4. Compliance hits

A sample at the compliance limit is the Keithley's ceiling, not the cell's
voltage. Such samples are **marked** in a `Status` column and counted in the
log. They are never removed and never stop the run (J-V tags clipped points
the same way).

### B5. Report

- Same block tags as SPO: `[[ EXPERIMENTAL PARAMETERS ]]`,
  `[[ ANALYSIS SUMMARY ]]`, `[[ NOTES ]]`, `[[ TIME SERIES DATA ]]`.
- Time series: `Time (s), Voltage (V), Current (A), Power (mW), Status`.
- Summary: initial, final and mean voltage; voltage drift % relative to the signed
  initial voltage (a decline is negative, even through 0 V into reverse bias); SPO's power metrics from `P_gen = −(V·I)`.
- A `Hold Current (A)` parameter marks the file as SPC. The SPO loader refuses
  files that have it, and **Open** routes them to the SPC view (the same class
  of bug as the MPP loader opening SPO reports, fixed 2026-12-08).
- Results go to a new **`SPC`** folder, locally (`utils/directory_manager.py`
  `MODE_FOLDERS`) and on the S: drive store (`store/paths.py` `MODES`).

### B6. Live view

The plot shows voltage against time only (in the same graph/log wrapper as
SPO and MPP). There is no power plot (decided 2026-12-14): with the current
held constant, power is the voltage curve times a constant, so it has the
same shape and the same drift %, and at 0 A it is flat zero. Power stays in
the readouts and in the report, which keeps SPO's layout. Readouts: current
V, initial V, drift %, held current, power.

### B7. Scope

Standalone only. A combined "JV + SPC" run can come later.

---

## Reuse

- **Unrounded Impp** (decided 2026-12-14): `compute_jv_metrics` already
  computes the current at the MPP (`i_pmax`) but never outputs it. `Jmpp` is
  rounded to 0.001 mA/cm2, so Jmpp x area would be off by up to ~3 % on a
  low-current cell (a 3 eV cell at ~0.015 mA/cm2). Add `Impp`: the
  **unrounded magnitude in amperes**, from the same MPP as Vmpp and Pmpp,
  test-first under the `physics-change` workflow, for n-i-p and p-i-n. It is a
  magnitude like every metric except Vmpp: the held current's direction comes
  from the n-i-p / p-i-n toggle (B1), not from the analysis. It is **not**
  added to J-V reports in this change.
- **SPO hooks**: add small hook methods to SPO ("configure source", "take a
  sample") as a pure refactor, with every SPO test passing unchanged. SPC is
  then built from subclasses that override only those hooks: `SpcProcedure`
  (`SpoProcedure`) and `SpcReport` (`SpoReport`).
  The loop, timing, pre-conditioning, journaling, abort and report writing
  are reused as they are. `SpoWorker` is already generic (Quick JV runs on
  it), so SPC uses it directly instead of a `SpcWorker`. **No widget hooks
  were needed** (step 6): the SPC tab and view are built from the shared
  pieces (`VmppCard`, `SingleChannelSelector`, `UnitField`) instead of
  subclassing `SpoWidget`, so SPO's widget is untouched apart from refusing
  SPC reports.
- **Package** (`src/solarjv_analyzer/spc/`): `spc_analysis` (metrics),
  `spc_report` (report + reader), `spc_procedure` (instrument), `spc_params`
  (sidebar tab), `spc_widget` (live view), `spc_runner` (run lifecycle),
  `spc_install` (adds the mode to the window). Optional like `spo/` and
  `mpp/`: without it the drop-down entry is greyed out and every guard reads
  `controller.spc_running` as False.
- **Quick JV card** (`gui/widgets/vmpp_card.py`): add a "current" variant with
  A / mA / µA units, Impp auto-fill and a "Hold Current" title. The default
  stays voltage, so SPO and MPP are unchanged; the existing characterisation
  test guards this.

---

## Order of work

Each step is its own commit with its own tests.

1. **Fix:** refuse view switching during any run.
2. **UI:** the drop-down (Part A). No behaviour change.
3. **Analysis:** unrounded `Impp` magnitude in A (test-first).
4. **Refactor:** SPO hook methods (SPO tests unchanged).
5. **Card:** the current variant of the Quick JV card.
6. **Feature:** SPC (Part B): package, drop-down entry, folder, loader
   routing, tests.
7. **Docs:**
   - README and `docs/metrics.md`
   - `docs/ui.md` and `docs/architecture.md`
   - a CLAUDE.md hard rule (SPC's current sign comes from the architecture
     toggle, never from an `abs()`)
   - `AUDIT.md`
   - a lab checklist

## What only the rig can confirm

- The source-current setup holds the set current and reads voltage correctly,
  in both 2-wire and 4-wire.
- Compliance and Auto range behave as expected, including the `Status` mark
  at the limit.
- 0 A gives the same Voc as a J-V sweep on the same cell.
- Abort and the end of a run turn the output off.
- The n-i-p and p-i-n signs: the cell is generating during the hold, not being
  driven.
