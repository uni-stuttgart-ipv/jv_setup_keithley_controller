# Lab check — SPC (constant-current hold), 2026-12-14

What the offline tests could **not** prove about SPC (GitHub #25), and what
to look at on the rig. Each step says what you should see; if you see
something else, write down the time, the log line and keep the report.

Use a known-good cell for steps 1–6. Keep the Log page open in a second look:
SPC writes its hold (`hold=… A`, compliance) when it starts.

## 0. Before anything

- [ ] Put the current working tree on the lab PC. You have the right build
      when **Advanced → Measurement Mode** is a drop-down that lists **SPC**.

## 1. J-V first, for reference

- [ ] Full J-V sweep on the cell (n-i-p). Note **Voc** and **Impp**
      (Impp = Jmpp × area; the Quick JV in step 2 shows it unrounded).

## 2. Quick JV fills the hold current

- [ ] SPC → Hold Current → **Quick JV**. The field fills with the **size** of
      Impp, in mA or µA, and the hint says **"Holds -… (n-i-p)"** (e.g. `Holds -1.5 mA (n-i-p)`).
- [ ] It matches step 1's Impp to the shown digits.

## 3. Hold at Impp, n-i-p, 2-wire then 4-wire

- [ ] Hold 60 s, interval 1 s, Auto ranges, compliance 21 V.
- [ ] The voltage settles **close to step 1's Vmpp** (positive for n-i-p) and
      the Power readout is **positive** and close to Pmpp. If the voltage runs
      off towards ±21 V, press **Abort** — the cell is being driven, not
      generating; keep the log.
- [ ] Repeat in 4-wire (Instrument tab). Same picture; the voltage is closer
      to Vmpp if the leads drop anything.

## 4. 0 A = Voc tracking

- [ ] Type `0` (A). Hold 60 s.
- [ ] The voltage reads **step 1's Voc** within noise. Power is 0.

## 5. Abort and the end of a run

- [ ] Start a 300 s hold, press **Abort** after ~20 s. The output turns off
      (the Keithley's OUTPUT light goes out) within about a second.
- [ ] A report is written in the **SPC** folder with the ~20 samples.
- [ ] A hold that runs to the end also turns the output off.

## 6. Compliance

- [ ] Set Compliance Voltage to **2 V** and type a hold current about
      **twice Impp**. The voltage hits the limit: those rows are marked
      `COMPLIANCE` in the report, Compliance Hits counts them, the run keeps
      going. Abort after a few samples.
- [ ] Measure Range: untick Auto, set 2 V, compliance 21 V, same hold. Rows at
      ~2 V are marked `COMPLIANCE` too.
- [ ] Source Range: untick Auto, set a range **smaller** than the hold
      current. Start refuses with "Source Range Too Small" and the instrument
      is not touched.

## 7. p-i-n cell

- [ ] Toggle **p-i-n**, Quick JV. The hint says **"Holds +… (p-i-n)"**.
- [ ] Hold 60 s. The voltage is **negative**, near this cell's Vmpp, and the
      Power readout is **positive**. Anything else: Abort, keep the log.

## 8. Reports and the other views

- [ ] **Open** an SPC report from the file panel: it shows in the SPC view.
      Opening it from the SPO view's "Open SPO Report…" is refused.
- [ ] **Save Plot as PNG** under the plot in SPC, SPO and MPP: the dialog
      opens in that mode's folder with the experiment name; the PNG opens.
- [ ] The SPC report reaches the S: drive SPC folder.
- [ ] Type a note in the SPC sidebar's **Notes** before Start: the report has
      it in a `[[ NOTES ]]` block. Untick "Save in file" on a second run: no
      block. One short SPO and MPP run each show the same.

## 9. Scrolling never changes a field

- [ ] With the mouse wheel (and the trackpad, if the lab PC has one), scroll
      the sidebar with the pointer passing over Sense Mode, a unit selector
      and Averages per Sample. **None of them changes, and the sidebar
      scrolls.** (Offscreen tests cannot check the scrolling part.)

## 10. Nothing hides a running hold

- [ ] During a hold, click **JV + MPP**, pick another mode in the drop-down,
      press **Open**, and press **Open SPC Report…**: each is refused with a
      warning, and the live curve and the Abort button stay on screen.
