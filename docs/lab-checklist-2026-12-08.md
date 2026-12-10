# Lab check — 2026-12-08

What the offline end-to-end check (2026-12-07) could **not** prove, and what to
look at on the rig. Each step says what you should see; if you see something
else, write down the time, the log line and keep the file.

## 0. Before anything

- [ ] **Copy `%LOCALAPPDATA%\SolarJV\staging\*_temp.csv` somewhere safe** (today's
      aborted sweeps may still be there).
- [ ] Put the current working tree on the lab PC. The PC runs old code until you do.
      You have the right build when **Analysis → Contact Threshold shows `0.1 µA`**
      (old build: `0.001 A`) and a report header says **`Isc (mA)`**.

## 1. Known-good cell, dual sweep, one file (baseline)

- [ ] 1.2 → −0.2 V, step −10 mV, 2 channels, "Save all channels in one file".
- [ ] One report, 4 rows (ch × Forward/Reverse). EFF/Voc/Jsc match what this cell
      usually gives.
- [ ] MUX clicks in channel order; each curve belongs to the pixel you expect
      (cover one pixel — its curve should change, not the other's).

## 2. p-i-n cell

- [ ] Toggle p-i-n, sweep mirrored (−1.2 → 0.2 V). **Vmpp is negative**, Quadrant `Q2`.

## 3. 3 eV cell (the "shunted" report)

- [ ] EFF, FF, Vmpp are **numbers**, not blank. Rsh is present.
- [ ] Expect coarse values: Isc shows as `0.002` mA, EFF as `0.04` (rounding, AUDIT D2 —
      the curve itself is fine).
- [ ] **Save that report + a screenshot of the Parameters/Analysis tabs** — needed to
      close the open investigation.

## 4. Empty holder next to a good cell

- [ ] Report is still written. Empty channel: EFF/FF/Vmpp/Voc blank, Rs `inf`,
      Rsh very large (GΩ range). Good channel unaffected.

## 5. Abort (the fix from today + the open C3)

- [ ] Single channel, press **Abort a few seconds into the sweep**.
- [ ] Expected, because C3 is still open: the Keithley **OUTPUT stays on until the
      sweep finishes** (~13 s for 141 points). Note the time of the press and when
      the OUTPUT light goes off.
- [ ] Log then says `Abort arrived after the sweep had finished — keeping the complete
      measurement`, and **the report exists** (yesterday it was deleted).
- [ ] Start another run straight away — it must start.

## 6. Combined JV + MPP with one empty channel

- [ ] A J-V report is written even though no channel passes; the run ends and the
      Run button comes back.

## 7. Standalone SPO in 4-wire

- [ ] Instrument tab → 4-wire, start an SPO hold. Keithley front panel shows
      remote sense (4W). (Before the fix it was always 2-wire.)

## 8. Calibration

- [ ] Report row `Isc` is in **mA**; a FAIL dialog shows mA values, not ×1000.

## 9. Forgot password with capitals in the email

- [ ] An account registered as `Name@Uni.de` gets its OTP when typed `name@uni.de`.

## Avoid until fixed

- **Stop voltage off the step grid** (e.g. −0.205 V with 10 mV): the report's data
  block gets split into a wrong-direction 2-point branch (AUDIT S5).

## Data column (D1, fixed 2026-12-07 in the working tree)

- [ ] A new report's third header row reads `value,V,J (mA/cm2)`, and the size of
      the value at V ≈ 0 matches Jsc in the summary.
- [ ] Open an **old** single-sweep report with the Open button: the curve sits at
      the same scale as a new one (it used to be 1000× too large).
- Old files in scripts: their plain `J` column is **A** (dual sweep, calibration)
  or **mA** (single sweep). Any analysis script must handle both the new label and
  the old one.

## Result (rig, 2026-12-10)

All steps above passed on the rig with the working-tree build, plus the combined
JV + MPP run, abort during the MPP phase, reduced light (#24), and opening an old
JV + SPO report on the JV + MPP tab. **Not done yet:** the Si reference
2-wire/4-wire comparison (#23) and the tandem 2T/4T question (#21).
