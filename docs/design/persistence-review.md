# Review guide: persistence correction (branch `claude/persistence-correction-6784f8`)

Based on `claude/ap2d-release` (the 2D stage stack on daily), which merges first. Review this PR's diff against that branch.

The method, the fits and all the validation are in [persistence.md](persistence.md) (section 7.2, items 12–17).
This page is the order to read the code in, and the decisions to make at review.

## 1. What it does

Persistence is charge that bright light leaves in the detector's traps, released in later exposures.
The 2015 IDL correction was a scaled image of the last bright exposure. It is replaced by a trap model:
- each pixel has trapped charge in 7 families (release times 30 s to 3×10⁴ s);
- the traps fill while the pixel is lit and empty with time, slower (×0.1) while the detector is idle between exposures;
- the model parameters per chip are in a calibration file, `apPersistModel-<chip>-<id>.fits`.

In the pipeline:
1. **New daily step `hist`** (`makehist`, after `master` and before `3d`). It walks through the night's exposures in time order, starting from the previous night's end state. It writes:
   - `apHist-<chip>-<mjd>.fits`: the night's light history and its end state;
   - one `apTrapState-<chip>-<num>.fits` per exposure: the traps at its start.
2. **ap3d** reads an exposure's apTrapState and subtracts the predicted released charge from each read, before the slope fit.
3. Nothing else changes downstream. The persistence mask (apPersist) and its flags stay as they were.

## 2. The switch (no code change needed to turn it off)

| level | where | off |
|---|---|---|
| telescope + MJD range | `persistmodel` lines in `data/cal/apogee-n.par` / `apogee-s.par` | ID 0 |
| chip | whether `cal/<instrument>/persist/apPersistModel-<chip>-<id>.fits` exists | no file → the chip is skipped by makehist and ap3d |
| the step | `apogeedrp --steps` without `hist` | then ap3d **fails** for a chip with a model and no apTrapState (see decision 3) |
| dark builds | `makecal --darkpersist` | off by default (the apDark does not need it, item 15) |

Models, as in this branch:

| telescope / era | chip a | chip b | chip c |
|---|---|---|---|
| APO, APOGEE-1 (55600–56860) | none | none | **56804** |
| APO, APOGEE-2N (56861–59144) | none | none (par 0: not tested in this era) | none |
| APO, SDSS-V (59145–) | none | **60840** | none |
| LCO (all) | none | none | none |

- **Chip a (APO):** its persistence is local (a column at x ≈ 1024, the left edge), ~100 ADU after the internal flats. The plan is no correction, only the existing apPersist mask flags. A model can be fit the same way as chip b's if those pixels matter.
- **Chip c, SDSS-V:** only a small rectangle (x 1350–2000, y 1550–1850, ~45 ADU). Flags only.
- **LCO:** the internal flats barely light it (~23 ADU), and quartz and dome flats leave nothing above a few ADU. No correction.

## 3. Decisions at review

1. **APO chip b, SDSS-V: ON (recommended).**
   - On night 60700 the darks after the bright cals match the model (measured/predicted slope 0.99–1.10). The three darks after the dome flats give 1.19 / 0.87 / 0.75.
   - In ap3d, the residual in the darks is −1.1 to +0.2 ADU. Without the correction it is +0.9 to +2.8 in the strongly persistent pixels.
   - Known gap: after a shutdown of several days the model holds ~2× too much slow charge. It over-subtracts ~5–15 ADU per 100 reads in the most persistent 1% of pixels, for the first few hours.
2. **Old APO chip c (APOGEE-1): ON (recommended) for reruns.**
   - It is ~15% low on average, but much better than no correction (per-dark rms ~28 vs ~85 ADU on held-out nights).
   - It doesn't affect the daily run.
3. **makehist missing or failed for a night.** ap3d then stops for that chip (with `continue_on_error`, the exposure is recorded as failed). The other choice is to warn and skip the correction. I chose strict, so a silent no-correction can't happen. Say if you'd rather have the fallback.
4. **Cost.**
   - makehist on Tempest: ~45 min per night for chip b, one core equivalent, 10 GB of memory.
   - Disk: apHist is ~400 MB per night per chip. The apTrapState files are 0.3–25 MB each.
   - ap3d is 25–30% slower for chip b.
   - The hist step adds ~45 min before ap3d in the daily run.

## 4. Production install (the user's to do)

1. Copy the two model files into the production reduction's `cal/apogee-n/persist/`. On Tempest they're in `/home/group/davidnidever/apogee_tempest/persist/models/cal/apogee-n/persist/`:
   - `apPersistModel-b-60840.fits` (52.7 MB, md5 fbc8f949…);
   - `apPersistModel-c-56804.fits` (24.7 MB).

   Don't copy `apPersistModel-b-60840.withoffset.fits` (the superseded fit).
2. apTrapState isn't in the sdss tree yet. ApLoad has a local template (`utils/apload.py`, `_LOCAL_TEMPLATES`): `exposures/<instrument>/<mjd>/apTrapState-<chip>-<num>.fits`. A tree entry, once added, takes over. apHist and apPersistModel are already in the tree.
3. IDL `ap3d.pro` can't read the trap format. The par file's old IDL-format model 57184 is replaced.

## 5. Reading order

Read closely first:
1. `python/apogee_drp/apred/cal/persisttrap.py` (new, ~300 lines): the trap model. `read_model` gives the charge per read: P_j = Σ A_k q_k (1 − q_k^(j−1)). Read 1 comes one read time after the reset.
2. `python/apogee_drp/apred/ap3d.py`:
   - `_trap_files` decides per chip whether the correction applies;
   - `read_persistence_trap`;
   - the subtraction in `process_array`;
   - the missing-file handling in `process_exposures`.
3. `python/apogee_drp/apred/cal/history.py` (new, ~330 lines): makehist's night walk.
   - It seeds from the last apHist within 14 nights; with none, the traps start empty.
   - It measures each lit exposure's rate.
   - It handles idle gaps.
4. `python/apogee_drp/plan/apogeedrp.py`: `runhist`, `'hist'` in `ALLSTEPS`, and the `hist` block in `run()` (it must stay between `master` and `3d`). `plan/runapogee.py`: `run_daily` calls `runhist` right before `runap3d`.
5. `data/cal/apogee-n.par`: the `persistmodel` lines (the switch).

Then:
6. The datamodel: `datamodel/calibration.py` (PersistModel, PersistHist, TrapState), `layouts.py`, and `fitsio.py`.
   - `fitsio.py` gets tile compression, and a repeated HDU now starts after a missing optional one.
7. `bin/makehist`, `apred/legacy/makehist.py` (the command wrapper), `utils/apload.py` (the apTrapState template).
8. `apred/cal/dark.py` + `apred/makecal.py` + `bin/makecal`: the opt-in `--darkpersist`. It's off, and the off path is unchanged: the rebuilt apDark-b-39860002 matches the original exactly.

Mechanical: `bin/apogeedrp` (the help string), `datamodel/__init__.py` (exports).
Not pipeline code: `prototypes/persistence/` (the fitting and the tests on Tempest), `docs/`.

## 6. Tests

- `tests/test_persisttrap.py` (new): the model, the history, round trips of every file, and the dark option.
- `tests/test_ap3d.py`: the trap correction in ap3d.
- `tests/calibration/test_workflows.py`: the makehist command.
- On Tempest: a full pipeline run of night 60700 chip b (makehist + ap3d on 16 exposures, against an uncorrected run), and 59536–59548 for the dark test (docs items 14–16).
