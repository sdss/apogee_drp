# Design: a separate 2D stage (recipes, extraction, 1D calibration)

Status: design only, nothing implemented. Third version (2026-12-24), after the user's review; section 10 lists the decisions. The analysis of current behaviour is of `origin/daily` at `ea700436`, and line numbers are from that commit. The new code uses the `datamodel` layer (`dm.read`/`dm.write`, [datamodel.md](datamodel.md)).

## 1. Goal and summary

Today an exposure is extracted inside `ap2d.ap2d()`, once per *plan file*. Each kind of plan (visit, sky, cal, extra) takes a different branch, `ap2d` builds missing calibrations on the fly, and the wavelength shift is done afterwards for the whole plan. The calibration builders (`makecal`) extract their own exposures again, to the same ap1D paths and with other settings. An ap1D may or may not have wavelengths, and nothing in the file says which.

The goal: every exposure with light in the fibers is extracted once, right after its PSF exists, and the calibration products are built from those extractions. Then every exposure is fully calibrated in a separate, cheap, per-exposure step. What each exposure uses is decided once per night, in one place, and recorded.

**The night:**

```
3d → psf → 2d → cal → calib1d → visit
```

| Step | Does | Reads | Writes | Parallel |
|---|---|---|---|---|
| `3d` | ap3d on every exposure, then that exposure's QA check (section 4.12) | apR, master cals | ap2D with QA header cards; QA in the DB through the streaming gather | per exposure |
| `psf` | apPSF/apEPSF from the night's quartz/dome flats | ap2D | apPSF, apEPSF | per flat |
| `2d` | the driver first resolves the extraction part of the recipes (section 4.2); then each task extracts one exposure with light (all but darks and internal flats), PSF and model PSF only, unfluxed, no wavelengths | DB exposure list and QA, master cal file, apPSFs; ap2D, model PSF | `exposure_recipe` rows, the night's cal build list; **ap1X** | recipes: in the driver (seconds per night); extraction: per exposure |
| `cal` | apFlux → apWave → DailyWave → apWaveFPI → DailyLSF → telluric, the driver chooses the build list with the same rules | ap1X, DB exposures and QA | cal products | per product |
| `calib1d` (new) | the driver resolves the calibration part from the products that were built; each task divides by apFlux, attaches wavelengths, FPI or sky shift | ap1X, cal products, `calib_status`, recipe | **ap1D** | per exposure |
| `visit` (renamed from `apred`; takes over `plan`) | the driver groups the exposures into visits, writes the visit plan files as a record, and fetches the targeting in bulk (section 4.10); each task runs ap1dvisit | ap1D, `exposure_recipe`, catalogdb/targetdb | apPlan, apPlateData; apCframe, apPlate, apVisit | plans and targeting: in the driver; ap1dvisit: per visit |

The 2D stage is the `ap2d` program with two sub-steps, `2d` and `calib1d`. They are separate driver steps because `cal` runs between them. Resolving recipes takes seconds per night once the QA is in the DB (section 4.2), so it is part of the `2d` driver rather than a step of its own.

**Properties:**
- Each step depends only on earlier steps, and nothing waits partway through a step.
- Nothing is extracted twice, except the two special calibration extractions (section 4.4).
- No step except `master`, `psf` and `cal` builds a calibration product.
- **Reruns:**
  - A new or fixed apFlux or wavelength solution needs `calib1d` and `visit` (seconds per exposure for `calib1d`): the `calib1d` driver re-resolves the calibration part.
  - A new PSF needs `2d` (which re-resolves the recipes), `cal`, `calib1d` and `visit`.
- **An ap1D exists only when it is fully calibrated.**

**Out of scope:**
- Darks and internal flats: ap2D only, as today.
- The wavelength zero point, which the arcs set with Gaussian line centres. It is never changed.
- The LSF model (option A, Gaussian-fit centre zero), which this design only passes through.
- The planned physical FPI wavelength model and per-era PCA (`wavepca`). These enter later as new kinds of wavelength calibration in `cal` and `calib1d`.

## 2. How it works today

### 2.1 Which exposure goes where

`mkplan.make_mjd5_yaml` sorts the night's exposures into plans (`mkplan.py:1064-1112`):

| EXPTYPE | Plan | Extracted by | Flux-divided | Wavelengths in ap1D | Shift |
|---|---|---|---|---|---|
| OBJECT (nread>13) | visit `apPlan` | `ap2d` (`bin/apred` bit 2) | yes, plan `fluxid` | yes, via `ap1dwavecal` | FPI if plan has `fpi` and FPI fibers lit, else sky |
| sky (SKYFLAT, design -999, plate-era 10<nread<15) | `apPlan…sky` | `ap2d` | yes | yes | sky (all 300 rows) |
| QUARTZFLAT | `apCalPlan` | `ap2d`; also `makecal --psf` for the apPSF | yes (`calfluxid`) | no (`waveid` forced 0 for `cal`, `ap2d.py:1125`) | none |
| ARCLAMP | `apCalPlan` | `makecal --wave` (`cal/wavecal.py:232`, no flux), **then `ap2d` again with `--clobber`** | in the `ap2d` pass, yes | no | none |
| DOMEFLAT | none ("dealt with above", `mkplan.py:1104`) | `makecal --flux` only (`cal/fluxcal.py:491`, no flux, `nocr`, `nfs=1`) | no | no | none |
| FPI | none (`mkplan.py:1107`) | `makecal --fpi` (`cal/fpi.py:90`), `cal/lsf.py:1285` | no | no (lsf: yes, with `waveid`) | none |
| unknown or leftover OBJECT | `apExtraPlan` | `ap2d` | yes | no (`waveid` forced 0 for `extra`) | none |
| DARK, INTERNALFLAT | `apDarkPlan` | not extracted (`ap2d.py:1074-1078`) | – | – | – |

So the same ap1D path is written by more than one code path, with different settings. Whichever runs last wins. The arc case is real: `rundailycals` builds apWave from unfluxed arc ap1Ds, and then `runapred` runs the cal plan's `ap2d --clobber` (`bin/apred:96`), which overwrites those ap1Ds with flux-divided ones. `dailylsf` (`cal/dailylsf.py:197`) reads arc ap1Ds, so its inputs depend on whether it ran before or after `apred`.

### 2.2 What `ap2d.ap2d()` does per plan (`ap2d.py:938-1400`)

1. Loads the plan and sets per-exposure `psfid`, from the plan or from `psflibrary` (`:1014-1072`).
2. Runs `makecal` as a subprocess for any missing sparse, fiber, PSF, wave/dailywave/multiwave, flux, response or model-PSF product (`:1085-1221`).
3. Decides `skywave` from `platetype` and loads the plugmap if needed (`:1224-1264`).
4. Extracts each frame with `ap2dproc` (`:1274-1337`): trace PSF and, if `modelpsf` is set, the model PSF (exttype 5). If `fluxid` is set, the flux is divided by apFlux (`:751-773`). `wavefile` is always None (`:993`), so **ap2dproc never attaches wavelengths here**.
5. Once per plan, if `waveid>0` or `fpiid>0`, it checks the FPI-fiber flux and runs `ap1dwavecal` on the plan file (`:1341-1375`). That calls `wave.skycal` (sky) or `fpi.fpi1dwavecal` (FPI). Both loop over all the plan's frames, read the ap1D, and rewrite it with WAVELENGTH, WAVEPARS (and FPITABLE) using raw `fits` calls, not `dm` (`wave.py:2284-2311`, `fpi.py:901-924`).
6. Compresses the ap2Dmodel files (`:1377-1389`).

Pure extraction needs only the ap2D, the trace PSF and the model PSF. The flux cal is needed only for the division, and the wave/FPI cals only in step 5.

### 2.3 Where it is driven

- `plan/apogeedrp.py`: `run()` (`:4481`) calls `loadsteps` (`:66`; steps `setup, master, 3d, cal, plan, apred, rv, summary, unified, qa`), `runap3d` (`:2953`, one Slurm task per exposure), `rundailycals` (`:3117`; caltypes `psf, flux, arcs, dailywave, fpi, dailylsf, telluric`, one task per product), `makeplanfiles` (`:3643`), `runapred` (`:3743`, one `apred <planfile>` task per plan) and `check_apred` (`:793`).
- `plan/runapogee.py:run_daily` makes the same calls (`:335-447`).
- `bin/apred` runs `ap3d` → `ap2d --clobber` → `ap1dvisit` by flag bits (`bin/apred:89-102`).

### 2.4 Status tracking today

`check_apred` writes one `exposure_status` row per exposure and proctype (AP3D, AP2D, APCFRAME) and one `visit_status` row per plan (`apogeedrp.py:855-1056`). The AP2D row is `success` when the three ap1D files exist and open (`:902-916`). It does not say whether wavelengths were attached or which calibrations were used.

### 2.5 Silent fallbacks downstream

- `wave.skycal` skips a frame with too few sky lines (`continue`, `wave.py:2241-2242`), and that ap1D gets no wavelengths.
- `visit/read.attach_calibration` then fills in missing wavelengths from the plan's `waveid` (`visit/read.py:276-281`). The visit silently uses unshifted daily wavelengths for that exposure. The log is the only record.

## 3. Bugs in today's `ap2d()` (verified on `ea700436`)

| # | Bug | Lines | Effect | How the design removes it |
|---|---|---|---|---|
| B1 | The FPI-flux check after the frame loop reads only `framenum`, i.e. the **last** frame of the loop, and sets `fpiid=0` for the whole plan. | `ap2d.py:1347-1366` (`outfile1 = load.filename('1D',num=framenum,chip='b')`) | If the FPI lamp was off for part of a visit, every frame gets the last frame's choice: some get an FPI "shift" from unlit fibers, or all get sky lines when most could have used FPI. | The FPI-vs-sky decision is made per exposure, from that exposure's own FPI-fiber flux (section 4.7). |
| B2 | Inside the `j` frame loop, the PSF is looked up as `planstr['APEXP']['psfid'][i]`, where `i` is the **plan** index. | `ap2d.py:1276-1284` | `ap2d` is called with one plan, so `i=0`, and every frame is extracted with frame 0's PSF. That is harmless when all psfids are equal. It is wrong when the PSF library gives each frame its own PSF (`:1068-1069`), which is exactly the case it exists for. With several plans and fewer frames than `i`, it is an IndexError. The modelpsf fallback also writes to element `i`. | The recipe holds one `psfid` per exposure, and extraction takes only the recipe; the PSF library is gone. |
| B3 | The missing-model-PSF branch runs `makecal --modelpsf str(planstr['responseid'])`. | `ap2d.py:1204` | `responseid` is 0 by default (`:1179`), so it asks for model PSF 0 instead of `planstr['modelpsf']`. The check that follows then halts. | No calibration building in ap2d or ap3d (section 4.9); a missing input is a `missing_input` status. |
| B4 | `fixfiberid` and `badfiberid` are only assigned if their keys are in the plan. Otherwise the next line reads an unbound name. | `ap2d.py:1247-1256` | NameError for a sky-wave plan without those keys. | The plugmap source is in the recipe; there are no plan-key lookups. |
| B5 | `file_mkdir,outdir` (IDL leftover) is a no-op tuple. | `ap2d.py:1325` | The output directory is not created; `ap2dproc` happens to work only because `outdir` normally exists. | Use `os.makedirs(..., exist_ok=True)`. |
| B6 | The PSF-library per-exposure psfids are never built: the `makecal --psf` check uses only `planstr['psfid']`. | `ap2d.py:1097-1117` vs `:1068` | If one of those PSFs is missing, extraction halts. | PSFs are made in the `psf` step; no PSF library. |
| B7 | The log line uses the total time `t0`, not the plan's `t1`. | `ap2d.py:1391` | Wrong timing in apDiag. | Fixed in M0; the code is then replaced. |

Two inherited behaviours that are not clearly bugs; both go away in the new design:

- **The `flavor=='flux'` test never matches.** `ap2d.py:1326` skips flux division for `flavor=='flux'` exposures, but `mkplan` writes only `object` and `psf` (`mkplan.py:808-819`). So arcs and quartz flats in the cal plan are flux-divided. The IDL code does the same (`ap2d.pro:278`). In the new design every exposure is flux-calibrated in its ap1D, and the builders read the unfluxed ap1X.
- **ARCLAMP ap1Ds are overwritten** by the cal plan after apWave was built from them (section 2.1). In the new design the builders read ap1X, which nothing overwrites.

Found in passing, outside `ap2d`: `check_ap3d` sets the whole `exposure_pk` column on each loop pass, so every row gets the last exposure's pk (`apogeedrp.py:496`; fixed in M0b). Also, `run()` logs the steps as 5), 6), 7) while the comments number them 4), 5), 6) (`:4717`). The latter is fixed when `apogeedrp.py` is changed (M6).

Found in M1, in `mkplan.make_mjd5_yaml`. `plan/recipe.py` reproduces all three for now, so the visit plans don't change; each fix is a rule change to review on its own:
- **The extra plan crashes without a cal plan.** The extra plan uses `calfluxid` (`mkplan.py:1308`), which is assigned only in the cal-plan block. A night with extra exposures and no good quartz flat raises `UnboundLocalError`, and no plans are made for it. It goes away with the extra plan (decision 19).
- **The plugging group goes up at most once a night.** On an FPS → Podium change the loop doesn't update the current state (`:935`), so a later return to the FPS is not a new group. An FPS → Podium → FPS night is all group 0.
- **Every visit uses the night's first plugging group for its apFlux.** `exppluggroup` is never reset between visits (`:1102`), and the apFlux choice uses `exppluggroup[0]` (`:1153`). The recipe records the visit's own group next to it, so the difference is visible.

Found in M3, in `skycal` and `fpi1dwavecal`. M3 keeps all of them, so the ap1Ds don't change; `calib1d` (M4) decides each:
- **Every chip's FPITABLE holds chip c's lines.** `fpi1dwavecal` writes the FPITABLE after the chip loop, from the last chip's line table (`fpi.py:919` on `ea700436`). The per-chip tables are now returned by `fpishift`, so `calib1d` can write each chip's own.
- **A failed sky-line solve keeps the previous frame's shift.** When the least-squares solve raises, `skycal` prints "fit failed" and goes on with `w` from the frame before (`wave.py:2269-2273`); on the first frame that is a NameError. `skyshift` returns `w=None` for it, and `calib1d` makes it rule 2 (unshifted, `WSHIFTOK = F`).
- **The "delta from the existing ap1D" path of `skycal` can't run.** With `waveid <= 0` it fills `waves`, which was never created (`wave.py:2211`). `calib1d` doesn't use that path (section 4.5, step 4).

Decided in M4, in `calib1d`. Each changes the ap1D on purpose; the M4 check lists them as expected differences:
- **Each chip's FPITABLE holds its own lines** (was chip c's in all three).
- **A failed or too-short sky-line fit follows rule 2**: unshifted wavelengths, `WSHIFTOK = F`. Before, the frame kept the previous frame's shift, or (first frame) the ap1D was left without wavelengths.
- **Each chip has its own primary header.** `ap2dproc` wrote chip c's header into all three chips (`header=head` after the chip loop), so today's production ap1Ds have `CHIP='c'` and chip c's CHISQ, RCHISQ, NGOODPIX, PSFFILE, TOFFPAR*, LITTROW and calibration-file cards in chips a and b. The ap1X and ap1D now carry each chip's own.
- **One `APRED` comment.** Cal-plan frames (no wavelengths) had "APOGEE Reduction version" from `ap2dproc`; frames that went through `ap1dwavecal` had "APOGEE reduction version". `calib1d` writes the second for all.
- **The sky-line shift is sensitive to the last bit of the flux.** The ap1X is float32, so `calib1d` divides a rounded extraction, where the old code rounded after the division. That changes FLUX/ERROR by at most 1 ulp (1.2e-7) and the sky-line shift by up to 2.3e-4 Å (about 4 m/s at 16000 Å); FPI and plate-era shifts change by under 1e-8 Å. The old code with the extraction rounded to float32 first gives the new ap1Ds bit for bit, so this is the whole difference; the fit's sensitivity is in the old code too.

Decided in M5, in the cal builders (`cal/extraction.py`):
- **The builders read ap1X, extracted with the settings `process()` chose**: the given PSF, else the complete apPSF of the same day nearest the first exposure (one PSF for the whole list, as before), else the model PSF's dense PSF; exttype 5 with a model PSF, else 4. If the stage ap1X is missing or has that R2DXKEY, the builder makes or reuses it in the exposures directory (`ap2d.extract`, which deletes the ap1D, rule 3). If the stage ap1X has another key, the builder extracts into `cal/<instrument>/<product>/work/<name>/` and deletes that directory when it is done (decision 1). The 3D step is unchanged (`process(doap3dproc=True)`); its settings move in M5c.
- **LSF and Littrow always use their work directories**: the LSF builder's extraction (wavelengths and the sky-line shift; `skycal` reads and writes the ap1D there) and its FPI extraction, and the Littrow chip-b extraction. Littrow's `_move_auxiliary_files` no longer globs the exposures directory, where it could take the stage's own ap1D away; it moves the work-directory files beside the mask, `ap2Dmodel-b` included (before, that stayed in the exposures directory).
- **Readers fall back to the ap1D** when a night has no ap1X (nights reduced before M4): `wave.wavecal`, `fpi.dailyfpiwave`, `dailylsf`.
- **Each apFlux chip has its own chip's header**, without the ap1X cards (FILETYPE, R2DXKEY, R2DPSF, R2DMPSF, R2DEXTT). Before, all three took chip a's ap1D header, which was chip c's (section 3, M4), so apFlux headers had `CHIP='c'`; the arrays are unchanged.
- **Side effects until M6/M5b.** In today's order (cal before apred) the cal-plan shim may later re-extract the arcs with the plan's PSF and overwrite the builder's ap1X; harmless, as the products are already made. A master multiwave rebuild through `build_wave` can make a stage ap1X for an old night's arcs and so delete their ap1D; M5b moves master builds to work directories.

Decided in M5b, in the master builders:
- **Master builds run their 3D afresh in their work directory** (`BuilderSpectra.ap3d` / `.process3d`: `ap3d.process_exposures(outdir=)` or `process(outdir=)` with clobber), read the ap2D from there and delete it: flat, fiber, sparse (its darks too; an exposure in both lists keeps its first ap2D, as the old skip did), persistence, LSF (and its FPIs), Littrow (`build_psf(work=)`), and the multiwave's line measurements (`build_wave(private=True)`: 3D and extraction in `wave/work/`, the arc checks on that ap2D). The exposures directory is not read or written, so the products no longer depend on whether the nightly `3d` ran first. `build_flat(process_clobber=)` is now ignored.
- **The nightly PSF, flux, wave and FPI builders keep today's 3D** (the exposures directory, skipped if the ap2D exists): moving them would change the nightly products, which take the `3d` step's ap2D when it ran first. M5c aligns their settings with the `3d` step instead.
- **`build_wave` does not recurse.** Its `wave.wavecal(..., dependencies=True)` only tells a combined fit not to skip arcs without apLines; with `name` = the first arc (every caller) it has no effect, so it stays. The multiwave's line measurements are done by the `multiwave` builder (as `mkmultiwave` did), not by the graph.
- **QA check of the rows** (`plan/masterqa.py`): before building, `mkmastercals` looks up the QA of every exposure named by the rows it will build (`exposure_status` QA_MASK, latest AP3D row; else the chip-b ap2D's QAMASK; else unknown) and logs the rows that name a failed exposure. It does not stop the build. Needs the M0b columns (`sql/alter_exposure_status_qa.sql`) for the database part.
- **3D settings (found while scoping M5c, 2026-12-27).** Builders and the nightly `3d` step do not process an exposure the same way:
  - *Reference correction.* The nightly step (plan-driven `ap3d()`, IDL `ap3d.pro`: `usereference=1`) subtracts the collapsed reference-output residual after sampling (crosstalk); every builder leaves it off (IDL `approcess`/`mkflat`/`apmkfluxcal` did). A new reference correction, `reference_correct(method="fitted")` with the per-amp coupling table (`etc/refcorr_coupling.yml`, then in apDetector), is on the local branch `mastercal-improve` (29eba654, c88ddf12, f91ea5ea; not in `daily`, opt-in, default still `"idl"`). M5c's settings object carries `refcorr_method` as a setting, so the switch to it is one default for every caller. **Plan (user, 2026-12-27): once `mastercal-improve` is pushed, use the fitted method with the coupling table for every exposure** (nightly `3d` and all builders). Open: whether `use_reference` should stay on with the fitted method (its `refout` is the reference output itself, which the fitted correction has already subtracted with its coupling, so the post-collapse step may double-correct).
  - *Sampling.* The nightly `3d` step (`ap3d --num`, one-exposure plans from `mkplan(ap3d=True)`, `mkplan.py:808`) gives every exposure the 'object' flavor (up-the-ramp, cosmic rays) except dome flats ('psf': CDS, `nfowler=1`). The lamp/wave/flux flavors of `ap3d.pro` come only from full plan files. The builders differ: the flat, fiber, sparse and dense-PSF builders and the flux domes use CDS without cosmic-ray detection; the `process()` builders (wave, LSF, FPI arcs) use up-the-ramp with cosmic rays (as nightly); persistence frames CDS with cosmic rays. **Decided 2026-12-27: the builders keep CDS for now; to reconsider, mainly for the arcs.** M5c keeps each caller's values; putting them all on one setting per type is a separate, measured change.
- **`ap2dproc` reads the ap2D from the directory it is given.** It used `load.ap2D`, which always reads the exposures directory, so a builder extracting in its work directory read (or failed on) the wrong file. It now opens the input directory's files, and `load.ap2D` only when that directory is the exposures directory (unchanged there).


Done in M5c (branch `claude/ap2d-m5c-settings`, local commit 8f8947ba, 2026-12-27):
- **`ap3d.Settings3D`**, one frozen dataclass for the 3D settings (cosmic rays, up-the-ramp, Fowler number, reference output, linearity, saturation fixes, q3fix); field defaults are `process_array`'s. `ap3d.default_settings(flavor)` gives the nightly step's per-flavor settings (IDL `ap3d.pro`), `ap3d.nightly_flavor(exptype)` the flavor `ap3d --num` gives an exposure. The settings used are written to every ap2D as `AP3DSET` (e.g. `crd=1 crf=1 utr=1 nfs=0 ref=1 lin=idl ...`).
- **Builders name their settings** (`cal/extraction.py`: `LAMP_3D`, `DARK_UTR_3D`, `ARC_UTR_3D`, `PERSIST_3D`, `FLUX_3D`, today's values) and all go through `ap3d.process_exposures(settings=, mjd=)`.
- **Deleted:** `apred/process.py` (its nearest-night PSF choice moved to `cal/extraction.py`; its callers kept its BPM-by-dark-ID), the 16 unused `cal/mk*.py`, `cal/apmkfluxcal.py` (imported only `mkflux`), the `apred/mkcal.py` stubs, and their tests.
- **Check (Tempest):** one raw arc through each of the five builder settings groups, old (M5b) vs new code: all 15 ap2D files identical apart from AP3DTIME/AP3DSEC and the new AP3DSET. Table test `tests/test_settings3d.py`.
- **Left for M6:** `bin/ap3d --num` still goes through the one-exposure 3D plan and the plan-driven `ap3d()` (now on `default_settings`); calling `process_exposures` directly needs the per-exposure calibration resolver that M6's driver brings. (Still open after M6.)

Decided in M6, in the driver (`plan/stage2d.py`; branch `claude/ap2d-m6-driver`, local commits ad71df5f and 4d6ac7d9, 2026-12-28):
- **Steps** `3d → psf → 2d → cal → calib1d → visit` in `apogeedrp.run` and `runapogee.run_daily`; the old names (`plan`, `apred`, `3d-apred`) map onto them (`loadsteps`). The `2d` step runs one `ap2d --num N --recipefile apRecipe-<mjd>.yaml --substeps 2d` task per exposure whose ap1X is missing or has another R2DXKEY; `calib1d` groups exposures by calibration part (at most 50 per task) and skips an ap1D whose CALBKEY is current; `visit` runs `apred --flag 100` (ap1dvisit only) on the `apPlan-*` files. The recipes of the night are kept in `apRecipe-<mjd>.yaml` and loaded into `exposure_recipe` when that table exists (skipped with a log line until then).
- **The cal step honours the DailyLSF switch** (`dailylsf_enabled()`), as `rundailycals` does.
- **Every FPI exposure takes the FPI builder's PSF**: `build_fpi` extracts all the night's FPI exposures with the one PSF nearest the first; the recipe now does the same, so the 2d step's ap1X of a late FPI is the one the builder uses.
- **`wavecal` keeps the arc header in apLines** (LAMPUNE, LAMPTHAR, DITHPIX, EXPTYPE, MJD-OBS, DATE-OBS, NREAD) and uses it when the private arc extraction of a multiwave build has been deleted (found in the M5b check).
- **Not done:** `.fits.fz` for ap1D (only ap1X and ap2Dmodel are compressed; a decision for the user); `exposure_recipe` rows in a test DB (the SQL is ready to apply).


## 4. Design

### 4.1 Two files per exposure: ap1X and ap1D

| | **ap1X** (new): the extraction | **ap1D**: the calibrated spectrum |
|---|---|---|
| File | `ap1X-[abc]-NNNNNNNN.fits.fz` | `ap1D-[abc]-NNNNNNNN.fits.fz` |
| Written by | `2d` | `calib1d` |
| Read by | `cal` builders, `calib1d`, QA of calibration exposures | `visit`, QA, monitor, everything downstream today |
| HDU 0 | header: `FILETYPE = 'APOGEE 1D extraction, uncalibrated'`, `PSFFILE`, model PSF, `EXTRTYPE`, χ² of the 2D model, the extraction part of the recipe | header: `RAWFILE` (its ap1X), `FLUXFILE`, `WAVEFILE`, `FPIFILE`, shift method and result, the full recipe |
| HDUs 1–3 | FLUX, ERROR, MASK: unfluxed, no wavelengths | FLUX, ERROR, MASK: divided by apFlux (as today) |
| HDUs 4–6 | – | WAVELENGTH, WAVECOEF, FPITABLE (as today; FPITABLE empty when sky lines were used) |
| HDU 7 | – | **FLUXCAL**: the apFlux array that was divided in |
| Size, uncompressed | ~18 MB per exposure | ~36 MB per exposure (ap2D: ~126 MB) |
| Size, compressed (measured) | ~12 MB per exposure | ~24 MB per exposure (ap2D: ~84 MB) |

The ap1D keeps today's HDUs 0–6 in the same order. FLUXCAL is added at the end, so readers that go by HDU number still work. The name `ap1X` doesn't begin with `ap1D`, so a pattern like `ap1D*` or `*1D*` can't pick up an uncalibrated extraction. There was one such pattern in the pipeline (`cal/mklittrow.py:121`, an unused module now deleted), and users' scripts will have more.

**Rules for ap1D:**
1. **An ap1D exists only when it is fully calibrated**, i.e. flux-calibrated and with wavelengths. An exposure that can't be calibrated has only its ap1X, and its status row says why. The `calib1d` driver picks among the products that were actually built, with today's `mkplan` fallbacks (the nearest apFlux of another plug group, the nearest night's wavelength solution), so this happens only when no usable calibration exists.
2. **A failed shift is still calibrated, but flagged.** If the FPI or sky shift fails, `calib1d` writes the ap1D with the unshifted wavelengths and `WSHIFTOK = F`. The visit summary and the e-mail count these exposures.
3. **Re-extraction removes the ap1D.** When `2d` re-extracts an exposure (for a new PSF), it deletes that exposure's ap1D. The ap1D would otherwise disagree with its own ap1X. `calib1d` remakes it.
4. **A failed rerun keeps the old ap1D.** If a `calib1d` rerun fails for an exposure (a broken new calibration, say), the previous ap1D stays and is marked `stale` in the DB. Its header still says which calibrations it used. On a new night there is no old ap1D.
5. **Every type gets an ap1D**: objects, sky, extras, quartz flats, dome flats, arcs and FPIs. A dome flat divided by its own apFlux is close to 1, which makes a useful QA check.
6. **Legacy files.** ap1Ds from earlier reductions (`.fits`, no `RAWFILE` card, sometimes without wavelengths) are still read as today. Readers look for `.fits.fz` first, then `.fits`.
7. **Atomic writes.** Each file is written to a temporary name and then moved into place with `os.replace`, so a crash never leaves a half-written file.

**Compression.** Both files are tile-compressed with fpack's scheme, losslessly:
- float images (FLUX, ERROR, WAVELENGTH, FLUXCAL) with `GZIP_2` (byte-shuffled gzip) and no quantization;
- integer masks with `RICE_1`;
- the FPITABLE binary table uncompressed (it is small).

The files are written in-process by the datamodel writer, as astropy `CompImageHDU`s; no `fpack` program is needed. The data come back bit for bit, headers stay uncompressed (fast header reads), and single HDUs can be read without decompressing the rest. astropy and fitsio read these files directly. Command-line and IDL users need `funpack` (from cfitsio). The `.fits.fz` name follows the ap2Dmodel precedent (`ap2d.py:1385`; ApLoad adds the suffix, `apload.py:1225`).

Lossy quantization would save more, but it changes every pixel by a fraction of the noise, and on arc and FPI ap1X spectra that could move the line centres that set the wavelength zero point. **Measured** (2026-12-25, read-only at Utah, compressed copies in scratch; astropy `CompImageHDU`, GZIP_2 with `quantize_level=0` for floats, RICE_1 for masks). Every image HDU read back bit for bit, on ap1D, apCframe and ap2D from three eras:

| File | Ratio |
|---|---|
| ap1D, FPS APO (61381; chips a, b, c of 58190020, and arc 58190004) | 1.49–1.56 |
| ap1D, plate era (59218) | 1.55 |
| as1D, LCO (60000) | 1.56 |
| apCframe (61381, 59218; binary table not compressed) | 1.43–1.44 |
| ap2D (61381, science and arc) | 1.48–1.51 |

Per HDU of an ap1D chip: FLUX 1.26, ERROR 1.29, MASK 5.4, WAVELENGTH (float64) 1.54, WAVECOEF 1.9. So it is about 1.5×, not the 2× estimated: the noisy FLUX and ERROR dominate. ap1X (FLUX, ERROR, MASK) is also about 1.5×. Together the compressed ap1X and ap1D (~36 MB) take about what today's uncompressed ap1D does. Writing one chip takes ~0.5 s; reading one HDU ~0.05 s more than uncompressed. (The test's copy of the apCframe binary table changed only the trailing-space padding of string columns; the datamodel writer, which writes these tables today, keeps them as they are.) WAVELENGTH stays float64. float32 spacing at 16000 Å is ~0.002 Å, ~0.04 km/s, too coarse for RVs.

### 4.2 Recipes: resolved in the `2d` driver

One module, `plan/recipe.py` (next to `mkplan.py`), holds one rule table in code and the visit-grouping function (which `mkplan` also imports). It replaces the extraction and calibration choices now spread across `mkplan` (`:711-800`, `:1118-1340`), `ap2d`'s branches (`:1014-1264`) and `rundailycals`' per-type product selection (`apogeedrp.py:3295-3541`).

**Each driver resolves the part of the recipe it needs, once per night, before it submits any task.** All three use the same module and the same DB, so they can't disagree:

| Driver | Resolves | When |
|---|---|---|
| `2d` | the extraction part: psfid, modelpsf, exttype | after `psf`; the PSFs exist, so this is final |
| `cal` | the night's build list: which dome flat becomes the apFlux for each plug group, which arcs go into apWave/DailyWave, which FPI exposure becomes the apWaveFPI, plus DailyLSF and telluric (`rundailycals` makes this choice today) | before submitting the builders |
| `calib1d` | the calibration part: fluxid, waveid, fpiid, lsfid, the shift method and plugmap source, chosen among the products whose `calib_status` says success, with today's fallback order | after all of `cal` has finished, so the set of good products is fixed |

Resolution happens in the drivers, centrally, for three reasons. The rules need the whole night ("nearest apPSF", "apFlux of the same plug group", "FPI nearest the visit"). Per-exposure tasks running in parallel could each see a different set of finished products, so two exposures of a visit could end up with different calibrations. And it is cheap (below), so it needs no step of its own: a step pays for itself only when the work is slow enough to parallelise. The tasks only read their exposure's record; a task with no record stops with an error.

The calibration choice is made after the products exist, as today's late `plan` does, so it uses the calibrations that actually finished. If a product failed, the next one in the fallback order is used, and the record says so (`reason = 'fallback: apFlux NNNNNNNN failed'`).

Each record gives the rule that chose each value, and keys over the extraction and calibration parts.

**Inputs:**
- the night's exposures from the DB (exptype, nread, configid/plate, design, field, gang state / plug group);
- the QA result for each exposure, from the DB (section 4.12), so no image is read;
- the master calibration file (`data/cal/apogee-n.par`: model PSF, LSF, ...);
- the apPSFs that exist after `psf` (for `2d`), and the `calib_status` rows of the products (for `calib1d`).

**Cost.** With the QA in the DB, resolving a night is DB queries, file-existence checks and the rules: about 1–2 s per night.
- **Nightly:** a couple of seconds, serially in the driver.
- **Full rerun** (all APO data since 2011 and LCO since 2017, roughly 6,000 nights and 600,000 exposures): the driver queries the DB once for the whole MJD range (exposures, QA, existing products), then resolves the nights in memory, in parallel across a node's cores. Minutes, against tens of thousands of CPU-hours for the extraction.
- For comparison: computing the QA check here instead, as `mkplan` does today, would read each object's chip-b ap2D (~16 MB, 0.5–1 s each, `check.py:217-226`), about 5–6 TB and 50–100 CPU-hours for a full rerun. Today `makeplanfiles` also runs `mkplan` only 2 at a time "so we don't overload the database" (`apogeedrp.py:3690-3691`), which makes planning a full rerun take days. The bulk query avoids that.

**Rule table.** The first version reproduces today's choices; every change after that is reviewed on its own. Lists in brackets are in fallback order, best first; `calib1d` uses the first that was built.

| Type | psfid | modelpsf | fluxid | waveid | fpiid | shift | sky fibers |
|---|---|---|---|---|---|---|---|
| OBJECT | FPS: nearest existing quartz apPSF, else dome (`mkplan.py:1129-1148`). Plates: the plate's own dome flat | from the master cal file (`mkplan.py:775-779`) | FPS: [its plug group's dome flats, nearest first; then the other plug groups', nearest first] (`:1149-1179`). Plates: [the plate's own dome flats, nearest first; then as FPS] | [the night's DailyWave; then the nearest nights', nearest first, within 30 nights] (decision 21) | FPS, MJD ≥ 59604: [the night's FPI exposures, nearest the visit's mean exposure number first (`:1188-1194`); then none, i.e. sky] | FPI if its fibers are lit, else sky (section 4.7) | plugmap: confSummary (FPS) / plPlugMap (plates) |
| SKY | as its visit | same | same | same | none | sky | all 300 rows |
| EXTRA | as OBJECT, from the exposure itself | same | as OBJECT, from the exposure itself and its own plug group | as OBJECT | none | sky if the plugmap has sky fibers, else none | plugmap |
| QUARTZFLAT | as OBJECT, from the exposure itself (normally its own apPSF) | same | as EXTRA | as OBJECT | none | none | – |
| DOMEFLAT | as `makecal --flux` today | same | its plug group's apFlux (often itself) | as OBJECT | none | none | – |
| ARCLAMP | as `makecal --wave` today: the nearest apPSF of the day, else the model PSF's dense PSF (`process._nearest_night_psf`) | same | as EXTRA | as OBJECT | none | none | – |
| FPI | as `makecal --fpi` today, the same rule | same | as EXTRA | as OBJECT | none | none | – |
| DARK, INTERNALFLAT | – not extracted – | | | | | | |

**DailyWave for every night, plate era included** (decision 21). Today, with no DailyWave for the night, `mkplan.mkplan` takes the first `apWave-a-*` file a directory listing returns (`mkplan.py:731-738`), which is arbitrary. The existing plate-era `daily` plans have the era's multiwave (31380000, whose row is now commented out in `apogee-n.par:136`). Both go: reprocessing makes a DailyWave for every night, and a night without arcs takes the nearest night's.

**Plate era: the plate's own dome flat** (decision 20). Each time a plate's fibers are plugged into the gang connector, the fiber throughput changes, and the apFlux measures it, so a visit's apFlux has to come from a dome flat of the same plate. The traces drift during the night, so the PSF comes from the same flat, the nearest in time. The model PSF supplies only the profile shape; the trace positions still come from `psfid` (`ap2d.py:713-723`), and there are no plate-era model PSFs yet. This is the DR17 rule (IDL `apmkplan`), and the existing `daily` plate-era plans follow it (59218, 59278). Today's Python `mkplan` doesn't: it takes the nearest quartz apPSF and the nearest dome flat of the night, which on those nights is often another plate's. A plate with no good dome flat falls back to that rule, and the recipe says so.

EXTRA and QUARTZFLAT used to follow the cal and extra plans: every quartz flat got the night's last good quartz flat as its PSF (`calpsfid`, `mkplan.py:1083`), and every extra exposure the night's first existing quartz apPSF (`:1314`), both with the cal plan's apFlux. With no cal or extra plans (decision 19) they take the visit rule from the exposure itself. Arcs, dome flats and FPIs take the PSF their builders use, since that is what their products are built from; today's cal-plan pass re-extracts the arcs with `calpsfid` (section 2.1).

There is no PSF library any more (`psflibrary`, `ap2d.py:1036-1072`): the model PSF covers every case. It is meant for all data, but model PSFs exist today only for the FPS era (`data/cal/apogee-n.par:70-71` from MJD 59549, `apogee-s.par:19` from 59810). Until per-era model PSFs are built for the plate era, which is a separate project (they are yearly master cals), the plate-era rule stays as today: trace PSF only, exttype 4.

**Reruns.** Each driver re-resolves its part and compares it with the stored record. `2d` re-extracts only where the extraction key changed, and `calib1d` recalibrates only where the calibration key changed. After a calibration product is remade or fixed, only `calib1d` (and `visit`) need to run.

**No override file.** Manual overrides aren't used in practice, so there is none. A one-off case can still be handled by editing the table rows before `2d`/`calib1d`.

### 4.3 The `2d` step

`ap2d.extract(num, load, recipe, outdir=None, clobber=False)` (section 4.14) runs as one task per exposure:

1. Reads the exposure's recipe from the table (the driver resolved it before submitting).
2. Checks the inputs exist: ap2D, apPSF/apEPSF, model PSF. If one is missing, the status is `missing_input` with the file name. It **never** builds a calibration (B3, B6). The trace count is printed, not required: production apPSFs have 297–298 traces, and today's "not 300 traces" check only prints (found in M4).
3. If the ap1X exists and its `R2DXKEY` matches the recipe, the exposure is skipped (unless `clobber`).
4. Calls `ap2dproc(inpfile, psffile, exttype, modelpsffile=..., fluxcalfile=None, wavefile=None, ...)`. `ap2dproc` stays the extraction kernel; its flux-division and wavelength code moves to `calib1d`. It writes the ap1X through `dm.write` (new `1X` layout).
5. Deletes the exposure's ap1D if one exists (rule 3).
6. Compresses the ap2Dmodel (today `ap2d.py:1377-1389`).

It uses the existing per-file lock (`utils.lock`, `ap2d.py:309-340`).

### 4.4 The `cal` step

The `cal` step runs the nightly builders in today's order (`rundailycals`, `apogeedrp.py:3295`): flux → arcs (apWave) → DailyWave → FPI (apWaveFPI) → DailyLSF → telluric. Its driver chooses the night's build list with the shared rules (section 4.2) and builds it through the same Slurm submission and `check_calib` as today. Apart from PSF, which has moved to its own step before `2d`, all the calibration products are made here. The model PSF is a yearly master cal and stays in `master`.

**The builders read ap1X instead of extracting:**

| Builder | Today | New |
|---|---|---|
| `makecal --flux` (`cal/fluxcal.py:487-500`) | deletes the dome ap1D and re-extracts it through `process()` (with `nocr`, `nfs=1`, which are ap3d options and have no effect on an existing ap2D) | reads the dome's ap1X |
| `makecal --wave` (`cal/wavecal.py:232`) | extracts the arcs (no flux) into the exposures directory | reads the arcs' ap1X |
| `makecal --fpi` (`cal/fpi.py:90`, frame reads `:233`) | extracts the FPIs (no flux) | reads the FPIs' ap1X |
| `dailylsf` (`cal/dailylsf.py:187-207`) | reads the night's arc and FPI ap1Ds (`_triplet(load, "1D", ...)`) | reads ap1X (`"1X"`) |
| `cal/lsf.py` (`:1263`, `:1285`) | extracts arcs with `waveid` and `skywave=True`, and FPIs with `waveid`, into the exposures directory | settings differ: extracts into `cal/<instrument>/lsf/work/<id>/` and deletes the files afterwards. It could later read ap1X plus DailyWave instead. |
| Littrow (`cal/littrow.py:186-200`) | chip b only, with its own empirical PSF | the same pattern, in `cal/<instrument>/littrow/work/`, deleted afterwards |

The rule (decision 1): the exposures directory holds only the stage's own ap1X and ap1D. Any extraction with other settings is a builder's private file in its own work directory under `cal/`, and is deleted after use. The builders then no longer extract through `process()`. `process()` is still used for ap3d by the master-cal builders.

These cal products are built from the same unfluxed spectra as today, so they don't change (checked in M5). The arc line centres, and so the wavelength zero point, come from the same data as today.

### 4.5 The `calib1d` step

`calib1d.run(num, load)` (new module `apred/calib1d.py`) runs as one task per exposure; it takes seconds:

1. Reads the recipe and the ap1X (`dm.read("1X", ...)`).
2. Uses the calibrations its driver chose (section 4.2). If there was none for a calibration, the exposure gets no ap1D and its status says which calibration is missing (rule 1).
3. Divides FLUX and ERROR by the chosen apFlux, with today's arithmetic (`ap2d.py:751-773`: bad errors kept at BADERR, non-finite flux set to 0 with mask 1). Keeps the apFlux array for FLUXCAL.
4. Computes the wavelengths **from the base calibration only** (DailyWave or apWave, or apWaveFPI for FPI), never from an earlier ap1D. A rerun therefore gives exactly what a fresh run would. Today's code already does this when `waveid>0` (`wave.py:2172-2188`, `fpi.py:771-778`); the "delta from the existing ap1D" path of `skycal` (`wave.py:2208-2212`) is not used.
5. Fits the shift (section 4.7) on the flux-divided spectra in memory, as today, since `skycal` and `fpi1dwavecal` read the flux-divided ap1D now.
6. Writes the ap1D through `dm.write` (`1D` layout plus FLUXCAL), atomically, with the header cards of section 4.1, and writes the DB status row.

To do this, `wave.skycal` and `fpi.fpi1dwavecal` are split into two parts:
- per-exposure functions that compute and return the solution, `skyshift(...)` and `fpishift(...)`;
- the plan-level loops and plots that call them.

The plan-level QA moves to a per-visit QA function, since it needs the whole visit: the shift of each frame relative to the first (`skydithershift-*.png`, `wave.py:2353-2390`) and `html/skywavecal.html`. The silent skip of a frame with too few sky lines (`wave.py:2242`) becomes rule 2.

**Precision.** Today the division happens in memory, in float64, before the float32 write (`ap2d.py:892-894`). `calib1d` divides the stored float32 extraction, so science ap1D flux and errors differ from today's by about 1e-7 relative. The cutover is checked against a 1e-6 relative tolerance on FLUX and ERROR; everything else must be identical. Storing ap1X in float64 would make it bit-identical, at about 33 MB instead of 18 MB per exposure. Decided: float32, like the other APOGEE files, with the tolerance check.

### 4.6 What each exposure ends up with

`ap1dvisit` reads only ap1D. The fallback in `visit/read.attach_calibration` (`visit/read.py:276-281`), which silently fills missing wavelengths from the plan's `waveid`, goes away: an ap1D always has wavelengths. A visit with a missing ap1D is reduced from its other exposures, and the missing one is listed in the visit summary (`ap1dvisit` already tracks failed frames).

### 4.7 FPI or sky, per exposure

For an OBJECT recipe with an fpiid, `calib1d` measures that exposure's own FPI-fiber flux on chip b with today's test (`ap2d.py:1352-1366`): fibers 75 and 225 (apo25m) or 87 and 218 (lco25m), 13-pixel means over the first 157×13 pixels, and `median/nread < 20` means unlit.

- **FPI lit: the FPI shift is used.** FPI is the better reference, so one dark frame doesn't take it away from the others. This fixes B1, where the last frame decides for the whole visit.
- **FPI unlit: sky lines are used.**
- **For every FPI exposure the sky shift is fitted too, as a check.** Object exposures always have sky fibers. The difference FPI − sky goes in the header (`FPISKY`) and the recipe row.
- **A visit that mixes FPI and sky exposures** is flagged in the visit summary when the FPI − sky difference exceeds a threshold, to be set from real data (open question 1). Both methods tie back to the same arc zero point, so mixing should be fine if the differences are small. If they turn out to be systematically large, mixed visits can be switched to "all sky" later; that is a one-line rule change.

The measured flux and the decision go in the header (`FPIFLUX`, `WSHIFT`).

### 4.8 Status and DB

**New table `exposure_recipe`:** one row per exposure per reduction version (unique on `num`, `telescope`, `apred_vers`). Columns: `exposure_pk`, `num`, `mjd`, `telescope`, `apred_vers`, `v_apred`, `exptype`, `psfid`, `modelpsf`, `exttype`, `fluxid`, `waveid`, `fpiid`, `shift_method` (planned: fpi/sky/none), `shift_used` (actual), `shift_ok`, `fpiflux`, `fpisky`, `lsfid`, `extraction_key`, `calibration_key`, `rule`, `reason`, `resolved_time`, `calibrated_time`, `stale`.
- The `2d` driver writes the extraction part.
- The `calib1d` driver writes the calibration part with its reasons; the tasks then add what happened (`shift_used`, `shift_ok`, `fpiflux`, `fpisky`). It writes them into the ap1D header; the streaming gather (section 4.12) loads them into the table.

This turns questions like "which exposures used DailyWave 61381?" or "how many used sky lines last month?" into queries. It needs a schema change on the DB server and an `apogeedb` ingest. The SQL is in [sql/](sql/): `apogee_drp_exposure_recipe.sql` and `_indexes.sql` (new table, in the layout of `sdssdb/schema/sdss5db/apogee_drp/<table>/`), and `alter_exposure_status_qa.sql` (the QA columns). The user applies them by hand. A table is used rather than new columns in `exposure_status` because that table has one row per exposure *per processing step*, so the recipe would repeat on every row.

**`exposure_status`** (unchanged columns, `apogeedrp.py:857-861`):
- proctype `AP3D` rows fill new columns `QA_MASK`, `QA_FLUX` (the type's flux metric per read) and `QA_OKAY` (section 4.12; `sql/alter_exposure_status_qa.sql`);
- proctype `AP2D` now means "ap1X written with the recipe's extraction key";
- new proctype `CALIB1D` means "ap1D written".

`visit_status` is unchanged; its `ap2d_success` now uses `CALIB1D`. The e-mail (`summary_email`) gets a 2D section: extracted, missing input, calibrated, no shift, FPI vs sky counts, flagged mixed visits.

### 4.9 No calibration building in ap2d or ap3d

- `ap2d` today runs `makecal` as a subprocess for any missing product (`ap2d.py:1085-1221`).
- The Python `ap3d` can too, but only with `make_calibrations=True` (`ap3d.py:1975`, `:2037`). The default is off, and nothing in the code base turns it on.

Both are removed (decision): all calibrations are made ahead of time in `master`, `psf` and `cal`, where they run in parallel and are easy to trace. A missing calibration is a `missing_input` status for that exposure.

### 4.10 No `plan` step: the `visit` driver writes the plans

Today `plan` (`makeplanfiles`, `apogeedrp.py:3643`) runs `mkplan` per night. Its own work is fast: grouping the exposures into visits, choosing the calibration IDs (now the shared recipe module), writing the plan YAML, creating the field directories and the `plan-*.lis` file. It also calls `platedata.getdata` (`mkplan.py:682`), which queries catalogdb/targetdb for each visit (`platedata.py:499`, `:526`, `:565`) and caches the result in an apPlateData file next to the plan (`:238`, `:1109`). `makeplanfiles` runs only 2 nights at a time "so we don't overload the database" (`apogeedrp.py:3690-3691`). `visit/read.py:129` calls `platedata.getdata` again and normally just reads the cached file.

**The `plan` step goes away.** Its work is split between the `visit` driver and the visit tasks:
1. **The `visit` driver groups the night's exposures into visits** with the shared grouping function, from what `calib1d` recorded. Exposures without an ap1D are left out and listed in the visit summary.
2. **The driver writes each visit's plan file**, as a record and for backwards compatibility. The waveid, lsfid, fluxid, field, platetype, ... are what `Visit.from_planfile` reads (`visit/visit.py:149-176`), taken from what the exposures actually used, so plan and files can't disagree. `fpi`, `psfid` and `modelpsf` are kept as a record. Steps 1–2 take milliseconds per night and need no DB lookup.
3. **Each visit task makes its own apPlateData, with all the metadata, as today,** and then runs ap1dvisit. It reads the visit's confSummary or plugmap once, fetches the catalog and targeting data for its stars over one DB session, and writes the apPlateData. If the apPlateData already exists and `--clobber` isn't set, it just reads it, as `visit/read.py:129` does today. The apVisit, allVisit, apStar and allStar contents don't change.

`--steps plan` stays as an alias that does only steps 1–2, for manual use. The per-exposure detail lives in `exposure_recipe` and the ap1D headers.

**Only visit plans (with their sky plans) are written; the cal, extra and dark plans stop (decision 19).** Today they drive work that the new steps do by exposure:

| Reads them today | What for | In the new design |
|---|---|---|
| `runapred` → `bin/apred` (`bin/apred:17`, `PLANPREFIXES`) | Runs each plan: the cal plan re-extracts quartz flats and arcs with `ap2d --clobber` (flux-divided, overwriting the arc ap1Ds apWave was built from); the extra plan extracts leftover exposures without wavelengths; the dark plan runs ap3d only | `2d` and `calib1d` process every exposure by its recipe; the `3d` step has done the darks |
| `check_apred` (`apogeedrp.py:832-1006`) | `exposure_status` and `visit_status` rows per plan, cal and dark plans included | Per-exposure rows from each step's gather; `visit_status` for visits only |
| `qa.apqaMJD` (`qa.py:190-226`) | The exposure lists for `makeCalFits` and `makeDarkFits` | The same lists from the `exposure` table or `exposure_recipe` |

Until M8, production keeps writing and running them as today.

**Why in the visit tasks.**
- **The DB load is like the `rv` step's.** Every rv task already opens the DB at its start (`rv.py:80-85`, a `visit` query) and at its end (`rv.py:1290-1339`, ingests into `star` and `rv_visit`). With 5 nodes by default (`run(nodes=5)`, `apogeedrp.py:4482`), that is hundreds of tasks, without problems. Each task runs for minutes and holds a connection only briefly. A night has ~40 visit tasks, a full rerun ~100,000, fewer than rv's one per star.
- **The cost is small next to ap1dvisit.** Today's full per-design catalog call takes ~1 s (measured below), even with its ~6 separate connections, against minutes of ap1dvisit.
- **It is parallel for free.** On a full rerun the per-visit work spreads over all the visit tasks, instead of 2 nights at a time in `mkplan`.
- **The slow parts of today's `plan` were not the queries** (section 4.10.1). The confSummary parsed twice, the QA check recomputed and the repeated `ApLoad`s go away: the confSummary is read once, and the QA comes from the DB.

**Fixes inside `platedata`/`catalogdb`** (they also speed up today's code):
- one DB session per visit, passed to every `catalogdb` function, instead of a new connection per sub-query (~6 per call today);
- the confSummary parsed once; the field ID from its header lines (as `platedata.py:229-232` does), not a second full yanny parse in `apload.apfield`;
- the bright-neighbour check (`catalogdb.py:321-328`, one query per flagged star) and the star-by-star fallback loop in `platedata.getdata` (`platedata.py:955-972`) batched within the visit.

**Measured (read-only, at Utah, MJD 61381 APO, 2026-12-24):** 44 object exposures in 15 configurations, 2,567 APOGEE catalogids.

| What | Time |
|---|---|
| Today's full `catalogdb.getdata(designid=...)` (catalog, sdss_id, targeting, 2MASS, Gaia, bright neighbours), per design | 0.76–1.43 s, mean ~1.0 s over 4 designs |
| The catalogid → sdss_id → 2MASS name, J/H/K, Gaia DR3 ID lookup as one join, whole night, one connection | 0.46 s cold, 0.20 s warm |
| Today's three ID queries, batched for the whole night | ~3 s |
| Reading the 15 confSummary files with `yanny` | 7.9 s (~0.5 s per file) |

2,219 of the 2,569 sdss_ids (86%) have a 2MASS designation; the rest get names made from their coordinates, as today. In passing: the DB `exposure` table has `designid = -999` for these exposures, so design IDs come from the confSummary headers.

**Considered and not chosen:** a visit stage using only the config files, with the catalog and targeting metadata fetched later by `rv`. It is workable: the spectral processing needs only the fibre layout and H, which the confSummary has (it has `h_mag`, `catalogid`, `firstcarton`, target bits, Gaia G/BP/RP; not J/K, sdss_id or a 2MASS ID). The APOGEE_ID would still need a per-night ID lookup (the join above), because the confSummary coordinates are Gaia epoch 2016 and would change the 2MASS-style names. Fetching everything in the visit tasks is simpler and leaves every product as today.

### 4.10.1 Why `plan` is slow today

Profiled with cProfile at Utah (2026-12-24) on MJD 61394 APO: 42 plans, `make_mjd5_yaml` + `run_mjd5_yaml` as `makeplanfiles` runs them, with `clobber=True`. Outputs went to a scratch tree with a guard that blocked any write into production `APOGEE_REDUX` or `apogeereduceplan` and any DB ingest. Two runs took 176 s and 156 s. The daily logs show 2–4 minutes per night for `plan` (with outliers of 13 and 31 minutes on 61382 and 61370), so the profile matches production.

| Where the time goes (156–176 s run) | Time | Why |
|---|---|---|
| Parsing each visit's confSummary **twice** with the pure-Python `utils/yanny.py` | ~61 s (35–40%) | 0.75 s per parse. Once in `apload.apfield` (only for the field ID) and once in `plugmap.load`; 6 million `convert` calls. |
| The QA check, `check.check` | ~45 s (25%) | It recomputes `info.expinfo` for every exposure, twice (once in `check()`, once in the `check_*` function). The whole night's `expinfo` was already computed in 1.2 s (`mkplan.py:886`). Plus the object flux check: `medfilt2d` on each ap2D, 10 s. |
| Creating `ApLoad` objects | ~31 s, spread over the rows above | 915 `ApLoad`s at 34 ms each: every one makes an `sdss_access` Path, which re-reads the `tree` config files (`configparser`, 3,988 reads). |
| catalogdb queries | ~28 s (16–18%) | ~0.7 s per design; 407 queries over 287 separate connections. |
| Writing the apPlateData FITS files | ~11 s | 0.28 s each. |

So the catalog queries are a minor part. Most of the time is parsing the same files repeatedly and recomputing what is already known. The 2-at-a-time limit makes it slow for reruns: at ~2.5–3 minutes per night, ~6,000 nights take 5–6 days.

**What removes it:**
- In this design, the QA comes from the DB, `ApLoad` and `expinfo` are made once per night, and each visit task reads its confSummary once and makes its own catalog queries over one session, in parallel.
- The confSummary reader. The field ID needs only the header line (as `platedata.py:229-232` already does with `readlines`), not a full yanny parse. The FIBERMAP table could use a faster reader (vectorised, or cached per configuration).
- These fixes would also speed up today's `mkplan` without the redesign: parse once, reuse `expinfo` in `check`, reuse one `ApLoad`. That is probably from ~2.5 minutes to well under a minute per night, but not measured.

### 4.11 Parallelism and command line

- `2d` and `calib1d` submit one Slurm task per exposure, like `runap3d` (`apogeedrp.py:3083-3105`: `slrm.submit`, `numpy_num_threads=2`, `queue_wait`). `calib1d` is fast, so for one night it can run as a few tasks covering many exposures each (a setting).
- Recipes are resolved in the `2d`, `cal` and `calib1d` drivers, serially for a night, in parallel across nights for long reruns. `cal` keeps one submission per product type.
- Command line: `ap2d --mjd M --substeps recipe|2d|calib1d [--num N ...] [--types OBJECT,...] [--clobber]`. M4 has the per-exposure form, `ap2d --num N [N ...] --psfid ... --modelpsf ... --fluxid ... --waveid ... --fpiid ... --shift auto|fpi|sky|none --substeps 2d,calib1d`, with the recipe given on the command line; `--mjd` (recipes from the table) comes with the driver in M6. `recipe` here only resolves and stores the recipes (for checks and the harness); the `2d` and `calib1d` drivers resolve their parts themselves. `ap2d --planfile P` stays during migration as a shim.

### 4.12 QA at the end of ap3d, and the streaming gather

**Today.** The exposure QA check (`plan/check.py:663`, `check()`) is not stored anywhere. It returns a per-exposure bitmask that is used in memory and logged, and it is recomputed in four places: `rundailycals` (`apogeedrp.py:3275`), `mkplan` (`mkplan.py:918`), `run_daily` (`runapogee.py:343`, only to log it) and `wave.py` (`check_arclamp`, `:441`). The object check reads the chip-b ap2D again for its sky-line flux (`check.py:217-226`). The DB `exposure` table has raw-header information only.

**New: each ap3d task runs the QA check for its exposure's type** (dark, object, dome, quartz, arc, FPI, internal flat, sky flat) at its end, while the image is still in memory. It writes the result into the ap2D header: `QAMASK`, and the measured values behind it (`QAFLUX`, the sky-line peak flux per read, and so on). The measured values matter because the thresholds change: the object flux threshold went from 200 to 100 in August 2022 (`check.py:224`). With the values stored, a new threshold is a query, not a rerun. The task touches no DB and no shared file.

**The streaming gather.** The driver loads the results into the DB while the tasks run:
- `slrm.queue_wait` (`utils/slurm.py:154`) gets two optional arguments, `on_progress` (a function) and `progress_interval` (seconds). It already finds the completed tasks on each poll (`taskstatus`, `:79`, from the "Completed" lines of the job's `.out` logs). It keeps a set of the task IDs already passed on. When the interval has passed, it calls `on_progress(new_task_ids)` with the ones completed since the last call. After the loop it calls it once more with every task not yet passed on, including tasks that never logged "Completed" (node killed, timed out, out of memory). If the callback raises an error, `queue_wait` logs it and carries on. Callers that don't pass a function get today's behaviour, and `queue_wait` knows nothing about exposures or the DB.
- **The ap3d driver's callback** maps the task IDs to exposures through the task table it gave `slrm.submit`. It reads those ap2D headers with a thread pool (`concurrent.futures.ThreadPoolExecutor`, ~32 threads, `fitsio.read_header`). It writes a `success` or `failed` row for each exposure into `exposure_status` (proctype AP3D) in **one batch insert per call**, over one connection: `db.ingest` already sends all rows in one statement with `execute_values` (`apogeedb.py:583`). `exposure_status` has no UNIQUE constraint today, so `ingest` appends; it stays append-only, and readers take the latest row (`CHECKTIME`) per exposure, version and proctype. `exposure_recipe` has one UNIQUE constraint, so its rows are updated in place.
- **"Completed" means the task ended, not that it succeeded,** so the callback checks each output. An exposure with no ap2D, or without the QA cards, gets a `failed` row. Handling an exposure twice only adds a newer row, so it is harmless.
- **The same hook serves the other per-exposure steps.** The `2d` callback writes AP2D rows from the ap1X headers. The `calib1d` callback writes CALIB1D rows and the used columns of `exposure_recipe` from the ap1D headers. The cal builders and `visit` can use it too.
- **This replaces `check_ap3d`'s loop** over every exposure's headers (`apogeedrp.py:495-524`). That loop also has the `exposure_pk` bug (`:496`), which goes away with it.

**Why this way.**
- **Per-task DB writes** would open one connection per task. 500 tasks starting together can exhaust the server's connection limit. The DB is shared with BOSS and targeting, so that would block them too.
- **A shared nightly file** is unsafe: appends from several nodes are not atomic on NFS, and file locks on network filesystems are unreliable.
- **A SQLite file per night** is unsafe for the same reason (SQLite's documentation advises against network filesystems; WAL mode doesn't work there) and allows only one writer at a time.
- **The pattern used here** is the standard scatter-gather of workflow tools: each task writes its own output atomically (the ap2D, written and renamed into place), and one gatherer loads the outputs in batches.

**Cost.** Reading a header is a file open plus parsing, about 10–50 ms on the shared filesystem. With 32 threads:
- **A night:** about 100 headers, a second or so.
- **A full rerun:** 600,000 headers, roughly 6–20 minutes in total, spread over the hours the tasks run.

Sidecar files (small JSON per exposure) would cost about the same to read, so the header is used. It needs no extra files and keeps the result with the ap2D.

**Older reductions** whose ap2Ds have no QA cards get the check computed once, by the gatherer or by the first `2d` driver that needs it, and stored.

### 4.13 Master calibrations

**Their recipe already exists, and stays.** The master calibration file (`data/cal/apogee-n.par`, `apogee-s.par`) is hand-curated and versioned in git. Each row is one product with an MJD validity range and the exact exposures to use, for example `flat 56861 57960 13360054 13360054-13360083`. The types:
- `det`, `dark`, `flat`, `bpm`;
- `fiber`, `sparse`, `littrow`, `response`;
- `modelpsf`, `multiwave`, `lsf`, `persist`;
- plus `wave` rows and small tables (`badfiber`, `fixfiber`, `rn`, `q3fix`).

`apred/cal/dependencies.py` computes the full graph up front (`calibration_dependency_tree`):
- flat needs a dark;
- bpm needs a dark and a flat;
- sparse and fiber need the dark, flat, bpm and fiber products valid at their MJD;
- PSF and Littrow need the dark, flat, sparse and fiber products;
- modelpsf needs the sparse and PSF products;
- multiwave needs its wave solutions, which need a PSF;
- lsf needs the multiwave and a PSF;
- response needs a PSF, the wave solution, fiber and Littrow.

`mkmastercals` (`apogeedrp.py:1698`) builds the graph, then submits one Slurm job per type in a fixed order, waiting for each. Master cals are chosen once per era by a person, reviewed and rarely rebuilt, so an explicit table is the right recipe for them. The per-exposure resolver is for nightly data only.

**What changes:**
1. **No builder-specific files in the exposures directory** (the same rule as section 4.4). Several master builders run ap3d or extraction with their own settings and write to the normal ap2D/ap1D paths:
   - The master flat runs `ap3d.process_exposures` with no cosmic-ray detection, no up-the-ramp fit, Fowler 1 and the dark only (`cal/flat.py:459-468`). It writes `load.filename("2D")` and **skips an exposure whose ap2D already exists** (`ap3d.py:1822-1826`). If the nightly `3d` step has already processed that exposure with the full settings, the master flat is built from the wrong ap2D. Otherwise, its own ap2D replaces the nightly one. Which happens depends on the run order, as with the arcs (section 2.1).
   - Wave and multiwave (`cal/wavecal.py:232`), LSF (`cal/lsf.py:1263`, `:1285`) and flux/response (`cal/fluxcal.py:491`) call `process()`, which writes ap2D and ap1D into the exposures directory.
   - Darks already do it right: `cal/dark.py:599` works in a temporary directory and deletes it afterwards.

   Every such build processes into `cal/<instrument>/<product>/work/<id>/` and deletes it afterwards, through the two entry points of section 4.14 with `outdir`. A builder whose settings match the nightly stage's exactly may read the stage's ap1X instead, but only where that is checked and recorded in the product header.
2. **QA check of the rows.** With the QA in the DB (section 4.12), `mkmastercals` checks before building that each row's exposures passed QA, and reports the rows that name a bad exposure.
3. **No recursion inside builders.** The graph decides the dependencies, not the builders. `build_wave` still calls `wave.wavecal(..., dependencies=True)` (`cal/wavecal.py:248`); that becomes `False`, with the graph supplying the prerequisites.
4. **Graph scheduling (optional, low priority).** `mkmastercals` could start each product as soon as its prerequisites finish, using the `queue_wait` callback (section 4.12), instead of waiting for each whole type.
5. **Plate-era model PSFs** are new `modelpsf` rows (today only from MJD 59549 at APO and 59810 at LCO), a separate project (section 4.2).

### 4.14 One entry point per stage, one place for the settings

The algorithms already exist once each: `ap3d.process_file` (3D, one exposure and chip) and `ap2d.ap2dproc` (extraction). The code around them, which chooses settings, calibrations and paths, exists four times:
1. `ap3d.ap3d(planfile)`, used by the nightly `3d` step: `runap3d` submits `ap3d --num N`, which first writes a one-exposure plan through `mkplan(ap3d=True)` (`bin/ap3d:57`) and then picks per-flavor options.
2. `ap3d.process_exposures(...)` (`ap3d.py:1754`), used by the flat, PSF, sparse and FPI builders with their own options (`cal/flat.py:459`, `cal/psfcal.py:837`, `:953`, `:1102`, `cal/fpi.py:226`).
3. `process.process(...)` (`process.py:89`, 3D and 2D together), used by the wave, LSF, flux, FPI and persistence builders, with its own PSF choice (`_nearest_night_psf`) and old argument names.
4. `ap2d.ap2d(planfile)`, the plan-driven extraction.

So the 3D options for one exposure can be set in three places, depending on who processes it, which is how the master flat problem (section 4.13) arises.

**New:**
- **3D: `ap3d.process_exposures(nums, load, settings, outdir=None)` is the only way anything runs ap3d.** The nightly `3d` tasks call it with the default settings; builders call it with their overrides and their work directory.
- **2D: `ap2d.extract(num, load, recipe, outdir=None)`**, a thin layer over `ap2dproc`. The `2d` tasks call it with the recipe; builders (LSF, Littrow, wave) call it with their own settings and work directory.
- **The settings are one explicit object** (a small dataclass: cosmic-ray detection, up-the-ramp, Fowler number, dark/flat/BPM/detector IDs, ...). One function gives the defaults for each exposure type. Builders state only what they change. The settings used are written to the file header (`AP3DSET`, and the extraction settings in the ap1X header), so reusing a stage file in a builder (section 4.13) is a header comparison.
- **Deleted:**
  - `process.py`, the plan-driven `ap3d()` with the one-exposure 3D plans, and `ap2d()`;
  - the 16 `apred/cal/mk*.py` modules that nothing imports any more (`makecal` uses only the `build_*` functions, `cal/makecal.py:44-55`), and the `mkflux`/`mklinearity` stubs in `apred/mkcal.py`.

**Module layout: no new subpackage.** The 2D stage lives in the existing layout:
- `apred/ap2d.py`: `ap2dproc` and `extract`. The file gets smaller, since `ap2d()` (~460 lines) goes.
- `apred/calib1d.py` (new): the `calib1d` task.
- `plan/recipe.py` (new): the rules, resolver and visit grouping, next to `mkplan.py`.
- The gather callbacks: in `plan/apogeedrp.py`, next to today's `check_*` functions.

## 5. Every place that changes

From a grep of `origin/daily` (`ap2d`, `ap2dproc`, `ap1dwavecal`, `skycal`, `fpi1dwavecal`, `process(`, `'1D'`, `makecal`, `exposure_status`, the step lists).

| File | Change |
|---|---|
| **New** `python/apogee_drp/plan/recipe.py` | The rule table, resolver and visit grouping (used by the `2d`, `cal`, `calib1d` and `visit` drivers and by `mkplan`). |
| **New** `python/apogee_drp/apred/calib1d.py` | The `calib1d` task: flux division, wavelengths, FPI or sky shift, the ap1D write. |
| `python/apogee_drp/apred/ap2d.py` | New `extract()`, the one 2D entry point (section 4.14). `ap2d()` (`:938-1400`): a shim over `extract`/`calib1d` during migration, then deleted; this also removes its `makecal` calls and the PSF-library path. `ap2dproc` stays the extraction kernel and writes ap1X; its flux and wavelength code (`:751-811`, `:856-925`) moves to `calib1d`; B5 fixed. |
| `python/apogee_drp/apred/ap3d.py` | Remove `make_calibrations` and the builder hook (`:1975`, `:2037-2040`, `:2074`). At the end, run the exposure's QA check on the in-memory image and write `QAMASK` and the measured values to the ap2D header. |
| `python/apogee_drp/plan/check.py` | Split each check into "measure" (from an image already in memory, or from a file) and "threshold" (from the measured values), so ap3d and the gatherer can both use it. |
| `python/apogee_drp/utils/slurm.py` | `queue_wait` (`:154`): optional `on_progress` and `progress_interval`, with the set of tasks already passed on and the final call. |
| `python/apogee_drp/apred/wave.py` | Split `skycal` (`:2091`) into a per-exposure `skyshift` and the plan loop; `getskywave` (`:2394`) uses it; the ap1D write (`:2284-2311`) goes, since `calib1d` writes; the dithershift plots move to QA. |
| `python/apogee_drp/apred/fpi.py` | Split `fpi1dwavecal` (`:725`) the same way; the ap1D write (`:901-924`) goes; frame reads (`:90`, `:233`) use ap1X. |
| `python/apogee_drp/apred/process.py` | Deleted (section 4.14); its callers use `ap3d.process_exposures` and `ap2d.extract`; its nearest-night PSF choice (`_nearest_night_psf`) moves to `plan/recipe.py`. |
| `python/apogee_drp/apred/cal/{mkflux,mkwave,mklsf,mkfpi,mkdark,mkflat,mkbpm,mkdet,mkpersist,mkmultiwave,mklittrow,mkmodelpsf,mktelluric,mkdailywave,mkfpipeaks,mklinearity}.py`, the `mkflux`/`mklinearity` stubs in `apred/mkcal.py` | Deleted: nothing imports them; `makecal` uses the `build_*` functions (`cal/makecal.py:44-55`). `mkcal.readcal`/`getcal`/`getnums` stay. |
| `bin/ap3d`, `python/apogee_drp/apred/ap3d.py` (`ap3d()`, `:1967`) | `ap3d --num` calls `process_exposures` with the default settings for the exposure type; the plan-driven `ap3d()` and the one-exposure 3D plans (`mkplan(ap3d=True)`, `bin/ap3d:57`) go. |
| `python/apogee_drp/apred/cal/{fluxcal,wavecal,fpi,dailylsf}.py` | Read ap1X instead of extracting (section 4.4). `fluxcal` stops deleting the dome ap1D (`:486-489`). |
| `python/apogee_drp/apred/cal/{flat,psfcal,wavecal,fluxcal,persistence}.py` (master builds) | Process into `cal/<instrument>/<product>/work/<id>/` through `ap3d.process_exposures` and `ap2d.extract` with `outdir` and delete afterwards; `build_wave` stops recursing (`wavecal.py:248`). |
| `python/apogee_drp/plan/apogeedrp.py` (`mkmastercals`, `:1698`) | Check the rows' exposures against the QA in the DB before building; optionally schedule by the dependency graph. |
| `python/apogee_drp/apred/cal/{lsf,littrow}.py` | Extract into their work directories (`ap2d.extract` with `outdir`) and delete afterwards. |
| `python/apogee_drp/apred/ap1dvisit.py`, `apred/visit/read.py` | Read ap1D `.fits.fz` (legacy `.fits` too). Remove the wavelength fallback (`read.py:276-281`). List missing exposures in the visit summary. |
| `python/apogee_drp/apred/qa.py` | `apqaMJD` (`:190-226`) takes its calibration and dark exposure lists from the DB, not from the cal and dark plans. Dome-flat QA (`:1465`, `load.ap1D(fluxid)`) reads ap1X. Host the per-visit sky-dithershift plots and `skywavecal.html`. Optional: show `WSHIFT`/`WSHIFTOK`/`FPISKY`. |
| `python/apogee_drp/apred/monitor.py` | Optional: a 2D panel (FPI vs sky, no-shift counts, FPI − sky). |
| `python/apogee_drp/plan/apogeedrp.py` | `loadsteps` (`:70`): `['setup','master','3d','psf','2d','cal','calib1d','visit','rv','summary','unified','qa']`, with `plan` kept as an alias that only writes plans and apPlateData; `cal` keeps working as a name for the old all-in-one daily cals for manual use, and `apred` is accepted as an alias of `visit` for a while. `run()` (`:4481`): the new blocks, log numbering and docstring. New `runpsf`, `run2d` (resolves the recipes, then submits), `runcalib1d` (modelled on `runap3d`, `:2953`). `rundailycals` (`:3117`) takes the build list from `recipe`; psf goes to `runpsf`. `makeplanfiles` (`:3643`) becomes part of `runvisit`: plans from what the exposures used, plus the bulk targeting fetch. `runapred` (`:3743`) → `runvisit`, submitting `apred <plan> --flag 100` (ap1dvisit only). `check_ap3d` (`:459`) becomes the ap3d gather callback; `check_apred` (`:793`): AP2D rows from ap1X and the recipe; new CALIB1D rows; `ap2d_success` from CALIB1D. The `2d` and `calib1d` gather callbacks. `rundailycals` and the QA calls in it (`:3275`) read the QA from the DB. `summary_email` (`:4388`): psf, recipe, 2d, calib1d sections. Fix `check_ap3d`'s `exposure_pk` (`:496`) while there. |
| `python/apogee_drp/plan/runapogee.py` | `run_daily` (`:335-447`): the same sequence; its QA call (`:343`) reads the DB; `summary_email` (`:95`). |
| `python/apogee_drp/plan/mkplan.py` | The visit grouping and the calibration choices (`:1064-1340`) move to `plan/recipe.py`; its QA call (`:918`) reads the DB. `make_mjd5_yaml` and `mkplan()` write visit and sky plans from the recipes, and no cal, extra or dark plans (decision 19). The `ap2d=True` single-exposure 2DPlan mode (`:485-488`) is removed. |
| `python/apogee_drp/utils/plan.py` | Tolerate plans without the removed keys. |
| `python/apogee_drp/utils/platedata.py`, `database/catalogdb.py`, `utils/apload.py` | One DB session per visit passed to every `catalogdb` function; the confSummary parsed once (`apfield` reads the field ID from the header lines); the bright-neighbour check and the fallback loop (`platedata.py:955-972`) batched within the visit. |
| `python/apogee_drp/apred/ap1dvisit.py`, `apred/visit/read.py` | The visit task makes its apPlateData (`platedata.getdata`) before ap1dvisit, or reads it if it exists. |
| `python/apogee_drp/utils/apload.py` | Done in M2: `1X` named as `1D` with `1X` for `1D`; for 1D and 1X (`FZ_ROOTS`) `filename()` gives the `.fits.fz` file if it exists, else the `.fits` one, else the new name: `.fits.fz` for the roots in `ApLoad.fz_write` (1X now; 1D added in M6). `fz=True/False` chooses. `ap1X()` reader. |
| SDSS `tree` (external repo) | Not needed by the pipeline: ApLoad derives the ap1X name and adds `.fz` itself (as for `2Dmodel`). A `tree` entry for `ap1X` is only for `sdss_access` downloads, after a data release. |
| `python/apogee_drp/datamodel/{layouts,fitsio}.py`, `__init__.py` | Done in M2: new `1X` layout; `1D` gains optional FLUXCAL (HDU 7); a name ending in `.fz` is written compressed (`compressed_hdu`; `compress=` overrides); `dm.write` names 1D/1X by `fz_write`; compressed images are never matched as tables (in astropy 5, at Utah, `CompImageHDU` is a `BinTableHDU` subclass). `products.py` stays the `makecal` products only. |
| `python/apogee_drp/database/apogeedb.py` + DB server | `exposure_recipe` table; QA columns on `exposure_status` (schema on the server); ingest. |
| `python/apogee_drp/astra/` (whole subpackage) | Deleted. Nothing imports it; `astra/ap2d.py` runs IDL on yanny plans. Can be its own small PR at any time. |
| `bin/ap2d` | New command line (section 4.11); `--planfile` shim; `--num` no longer makes a 2DPlan through `mkplan` (`bin/ap2d:68-109`). |
| `bin/ap1dwavecal`, `bin/apskywavecal` | Wrappers over `calib1d.run` for manual use, or removed. |
| `bin/apred` | Kept as the per-plan driver (`--flag 100` from `runvisit`); the ap2d bit runs the 2D stage on the plan's exposures (`2d`, `calib1d`). `PLANPREFIXES` (`:17`) drops the cal, dark and extra plans. |
| `bin/psflibrary`, `python/apogee_drp/apred/psfFlatTrace.py` (the PSF library) | Removed once nothing calls them. |
| `bin/apogeedrp` | `--steps` help (`:20`). |
| `bin/makecal`, `apred/cal/makecal.py` | No CLI change; the builders change as above. |
| `bin/runapogee*` | None (they call `run_daily`). |
| `pro/apogeereduce/*` (IDL) | None. The IDL path (`bin/apred --idl`) can't read `.fits.fz` ap1Ds; it is legacy. |
| `docs/fpi.rst`, `docs/fluxcal.rst`, `docs/design/datamodel.md` | Update the flow; document ap1X, the FLUXCAL HDU, the header cards and compression. |
| `tests/` | Keep the `ap2dproc` tests. New tests (`tests/plan/test_recipe.py`, `tests/apred/test_calib1d.py`, `test_extract.py`): the rule table per type; resolver vs stored real plan files; keys and the rerun diff; a fallback after a failed build; `calib1d` run twice gives the same result; the per-exposure FPI decision (lit, unlit, mixed visit); the no-shift flag; ap1D-only-when-calibrated; a compressed round trip in `tests/datamodel/`; `calib1d`'s driver falls back when a product failed; `queue_wait`'s callback gets each task once, including tasks that never completed; the QA measure/threshold split gives today's masks. |
| Validation harness (`pyidl_test/apogee_drp_validation`) | `stages.py`: stages `psf`, `recipe` (resolve only), `2d`, `cal` (from the build list), `calib1d`, `visit`; `ORDER` (`:422`); comparisons read `.fits.fz` and compare ap1X as well as ap1D; a relative-tolerance check for FLUX/ERROR at the cutover. Cases in `night61381-apo`: `night-recipe-61381` (vs the plan files), `visit-2d-28742`, `visit-calib1d-28742`, `night-2d-61381` (whole night), `rerun-calib1d-61381` (after DailyWave is remade: identical to a fresh run). |

Not touched: `ap3d` processing itself, `rv`, `apStar`, the summary files, `unified`.

## 6. Products

| Product | Change |
|---|---|
| ap1X (new) | Per exposure and chip, `.fits.fz`. |
| ap1D | `.fits.fz`; HDUs 0–6 as today plus FLUXCAL; new header cards; exists only when calibrated; now also for arcs, FPIs, dome and quartz flats, and extras with wavelengths. Science FLUX/ERROR differ from today's by ≤ ~1e-7 relative. |
| apFlux, apWave, DailyWave, apWaveFPI, DailyLSF, apTelluric | Unchanged (built from the same unfluxed spectra). |
| Builder work directories (new) | `cal/<instrument>/<product>/work/<id>/`, deleted after each build. |
| `exposure_recipe` (new DB table) | One row per exposure: what was used and why. |
| `exposure_status` | AP3D rows gain QA columns; AP2D now means ap1X; new CALIB1D. |
| Plan files | Built from what the exposures used; visit-level record. |
| ap2D | New QA header cards. |
| apCframe, apPlate, apVisit | Differ only through the ~1e-7 flux change, and for visits changed by the FPI rule. |

## 7. Migration, in small steps

Each step merges on its own after a check. Comparisons are HDU by HDU, including card comments and order, as in [datamodel.md section 9](datamodel.md#9-step-3-results-2026-12-15). New header cards are excluded. Old and new run in **the same Slurm job**, because the model-PSF extraction isn't bit-reproducible between nodes and runs. Everything runs in scratch; nothing writes to production `APOGEE_REDUX`.

| Step | What | Check |
|---|---|---|
| M0 | Fix B2, B3, B4, B5, B7 in today's `ap2d()` (it is what production runs until M6). | `visit-ap2d-28742`, `visit-apred-28742` identical. Unit test with per-frame psfids. |
| M0b | QA in ap3d headers; `check.py` measure/threshold split; `queue_wait`'s `on_progress`; the ap3d gather callback replaces `check_ap3d`'s loop; QA columns in `exposure_status` (test DB first). Independent of the rest. | QA masks from the headers equal `check.check()` on the same exposures for 61381; ap2D data identical (only new cards); gather test with killed tasks. |
| M1 | `plan/recipe.py`: rule table, resolver, build list; `mkplan` imports the grouping. Nothing calls it yet. | No compute: resolve MJD 61381 and a sample of nights (plate era, FPS before/after 59604, LCO, a night without dome flats) and compare to those nights' plan files, to `rundailycals`' selections, and to the settings in the existing apFlux/apWave/apWaveFPI headers. Every difference gets a reason or a rule fix. |
| M2 | Datamodel: `1X` layout, FLUXCAL, compressed read/write, ApLoad `.fz` and `1X`. (Compression measured, section 4.1.) | Round-trip tests (compressed and back, bit-identical) on the newest production ap1D of each era. **Done** (2026-12-25, branch `claude/ap2d-m2-datamodel`): at Utah (astropy 5.0) the newest production ap2D, ap1D, apCframe, apPlate, apVisit, apFlux, apWave and apLSF were written compressed, read back bit for bit, and written uncompressed again identical to the original (1.26–3.1×); `tests/datamodel/test_compression.py` passes under astropy 5.0 and 7.2. Nothing writes `.fits.fz` in production yet. |
| M3 | `skyshift`/`fpishift` split out of `skycal`/`fpi1dwavecal`. | `visit-ap2d-28742`, a sky plan (28529/61370) and an FPI plan: ap1D identical. **Done** (2026-12-25, branch `claude/ap2d-m3-shift`): new per-exposure functions `wave.skyshift`, `wave.sky_rows`, `wave.load_wave_solution`, `wave.group_waves`, `wave.shift_wave_pars`, `fpi.fpishift`, `fpi.load_fpi_wave`; `skycal` and `fpi1dwavecal` are now loops over them. At Utah, old and new code on copies of the production ap1Ds in scratch (writes outside scratch blocked): FPI on 28742/61381, sky lines on 28742/61381 (confSummary sky fibers), the sky plan 28529/61370sky and the plate-era 15009/59218 (multiwave 31380000): all 54 ap1Ds identical (only the scratch root in WAVEFILE differs). `tests/test_shift.py`. |
| M4 | `2d` and `calib1d` as functions (`ap2d --substeps`), with `ap2d --planfile` as a shim over them; the FPI decision in "plan-compatible" mode (last frame decides). | `visit-ap2d-28742` through the shim vs old: ap1D WAVELENGTH, WAVECOEF, FPITABLE and MASK identical, FLUX/ERROR within 1e-6 relative; ap2Dmodel identical. `rerun-calib1d` case added. **Done** (2026-12-26, branch `claude/ap2d-m4-stages`): `ap2d.extract` (the `2d` step: ap1X with R2DXKEY, ap1D deleted, ap2Dmodel compressed), `calib1d.run` (ap1X ÷ apFlux, FPI or sky shift, ap1D with FLUXCAL, WSHIFT/WSHIFTOK/FPIFLUX/CALBKEY; atomic write), `ap2d()` as the shim over them, `bin/ap2d --substeps`, `wave.SkyShiftPlots`. Run on Tempest (inputs from SAS, a Python 3.8 environment with Utah's package versions), old vs new `ap2d(planfile)` on the FPI plan 28742/61381, the sky plan 28529/61370sky, the plate plan 15009/59218 and the cal plan 61381: MASK, the HDU list (plus FLUXCAL; an empty FPITABLE for sky frames) and the extension headers identical; FLUX/ERROR within 1.2e-7 (1 ulp); WAVELENGTH within 4e-9 Å (FPI), 2e-8 Å (plate) and 2.3e-4 Å (sky lines). All of it is the float32 ap1X (section 3, "Decided in M4"): the old code with the extraction rounded to float32 first gives the new FLUX, ERROR, WAVELENGTH and WAVEPARS bit for bit on all four plans. ap2Dmodel within one quantization step (fpack dithers with a clock seed, as before). Primary headers: each chip's own (section 3). `rerun-calib1d`: a second `ap2d` without clobber skips the extraction and rewrites identical ap1Ds. `tests/test_calib1d.py`. |
| M5 | Cal builders read ap1X; `cal/lsf.py` and Littrow use work directories. | `cal-flux-58190013`, `cal-wave-58190004`, `cal-dailywave-61381`, `cal-fpi-58190009`, `cal-lsf-53780015`, `cal-littrow-13400052`: products identical; no extra files left in the exposures directory. **Done** (2026-12-27, branch `claude/ap2d-m5-cal`): `cal/extraction.py` (`BuilderSpectra`: the stage ap1X when missing or up to date, else a work-directory extraction, deleted after use; readers with the ap1D fallback); flux, wave, FPI read ap1X; LSF and Littrow extract into their work directories (section 3, "Decided in M5"). Run on Tempest as M4 (inputs from SAS; raw frames as header-only stand-ins where only the headers are read), old vs new `makecal` in the same job: apWave, apWave-61381 (dailywave), apWaveFPI/apFPILines (all four FPIs of 61381), the Littrow mask and its PSF files identical; apLSF arrays identical (diagnostics differ only in fit times and temporary paths; run with multiwave 39880000, as the row's 53640000 is not in production); apFlux arrays identical, headers per chip (section 3). Exposures directory: new leaves only the stage ap1X and compressed ap2Dmodel (flux, wave, FPI) and nothing for LSF or Littrow, where the old code left unfluxed ap1Ds and uncompressed ap2Dmodels; no work directories left. The FPI database query was stubbed (no database on Tempest), so `dailyfpiwave` used its raw-header fallback, for both. `tests/calibration/test_extraction.py`. |
| M6 | The driver: `psf`, `2d` (with recipes), `cal`, `calib1d`, `visit` (with plans) steps in `apogeedrp.run` and `run_daily`; `exposure_recipe` table (test DB first); `.fits.fz` output on. | Whole night 61381 (apo) in scratch, old vs new driver: all cal products identical; science ap1D as in M4; apCframe/apPlate/apVisit within tolerance (propagated ~1e-7); ap1Ds of the other types reviewed (new content). DB rows in a test DB. **Done** (2026-12-28, branch `claude/ap2d-m6-driver`, local commits): run on Tempest with a file-backed stand-in for the database, a local stand-in for Slurm and the production plans staged in place of `mkplan`; both drivers from the 240 production ap2D of 61381 and the master cals. Cal products identical (apPSF/EPSF/ETrace, apWave, DailyWave, apWaveFPI, apFPILines, apLines, apTelluric; apFlux only the order of HISTORY lines); apPlan, apPlateData, apTellstar identical; science ap1D data identical, only CALBKEY differs; apCframe and apPlate only CALBKEY; apVisit and apVisitSum only the URI column (the run's own path). Old: 17 plans (161 exposures); new: 15 visits (128): the cal and dark plans are gone (decision 19). Arcs and quartz flats: old ap1D from the cal-plan pass (its PSF, no wavelengths), new fully calibrated with the builder's PSF, as designed. New only: ap1D of the dome flats and FPIs, ap1X, apRecipe. The run found the two fixes above (DailyLSF switch, FPI PSF). Not done: DB rows in a test DB (SQL ready), `.fits.fz` for ap1D. |
| M7 | The FPI decision per exposure (section 4.7), with the FPI − sky check. | Done, uncommitted (2026-12-28). Night 61381: every science product identical to the M5c driver apart from the new header cards (FPISKY, FPISKYA/B/C on ap1D and apCframe; NSHFTFPI, NSHFTSKY, FPISKYMX, MIXSHIFT on apPlate); FPISKYMX 0.036–0.145 km/s; no FPISKY for the 4 configurations with no APOGEE sky fibers. Survey of 10 FPS nights (5 APO, 5 LCO; 498 science exposures): our FPI shift reproduces production within 0.0016 km/s; FPI − sky median +0.11 (APO) / −0.13 (LCO) km/s, 95% within 0.20, max 0.30; every FPI exposure lit (FPIFLUX 26–200 per read), so no visit changes method. Threshold FPISKY_MIXED_MAX = 0.3 km/s, provisional, for review. |
| M8 | Plan files from what the exposures used, written by the `visit` driver; bulk targeting fetch; the cal, extra and dark plans no longer written, and their readers (`runapred`, `check_apred`, `qa.apqaMJD`, `bin/apred`) switched. | Visit and sky plans for 61381 match the old ones except removed or reworded keys; the QA pages for 61381 list the same cal and dark exposures; apPlateData identical to today's for every visit of 61381 and a plate-era night; `visit-ap1dvisit-28742` identical; time the targeting fetch old vs new. **Partly done, uncommitted (2026-12-28).** Night 61381 on Tempest: the visit step writes the 14 visit plans and the sky plan through `mkplan --visits`, each identical to production key by key except `apogee_drp_ver` (the test environment's); no cal, dark or extra plans; all 15 visits run, and every visit product matches the M7 run apart from run-to-run HISTORY order, the fpack dither seed and the URI paths; the QA cal (12) and dark (9) exposure lists from the recipe record equal the production apCalPlan and apDarkPlan. Fixed on the way: `mkplan` checked whether a sky plan existed before giving it its `sky` suffix (without clobber the sky plan was taken for the visit plan and never written; a production bug too); `dln.writelines` added newlines to the plan list in place, so the plans reached the plan table as not found; `makeplanfiles` crashed when no plans were made. Not done (need the database): apPlateData built in the visit tasks with a bulk targeting fetch, a plate-era night, the fetch timing; this check used the production apPlateData. |
| M5b | Master builders process into work directories; `build_wave` without recursion; QA check of the master cal rows. | Rebuild one master flat, one multiwave and one LSF in scratch, old vs new code in the same job: products identical when the old code ran on fresh ap2Ds; no files left in the exposures directory.  **Done** (2026-12-28, branch `claude/ap2d-m5b-master`, local commit 8ac3a497; fix ad71df5f on the M6 branch): on Tempest, old vs new code in the same job: master flat 53550017, Littrow 13400052 and LSF 53780015 products identical; multiwave 53640000 (81 arcs): apWave-a/b/c, .dat, .multidat and _lines identical, apLines differ only in the arc header cards the fix adds; new leaves nothing in the exposures directory (old: 243 files); no work directories left. |
| M5c | `ap3d.process_exposures` and `ap2d.extract` with the settings object; builders and the `3d` tasks switched to them; `process.py` and the unused `cal/mk*.py` deleted. | `3d` on 61381 bit-identical to today; the cal and master builds of M5 and M5b identical; the defaults per exposure type equal today's per-flavor options (a table test).  **Done** (2026-12-27, local commit 8f8947ba): see "Done in M5c" in section 3. |
| M9 | Remove: the recomputed QA calls (`rundailycals`, `mkplan`, `run_daily`, `wave.py`), `ap2d()`'s old body and the shim, the PSF library, `ap3d`'s `make_calibrations`, `mkplan(ap2d=True)`, the `visit/read.py` wavelength fallback, `astra/` (if not done earlier). | Unit tests; the harness suite against its baselines. **Done, local branch `claude/ap2d-m9-removals` (2026-12-28, 6 commits).** Recomputed QA → `masterqa.stored_check` (stored QA; `check.check` only for ap2Ds without it); `ap3d` `make_calibrations`; `astra/`; the `attach_calibration` wavelength fallback (a frame without wavelengths is an error); `ap2d()` and the shim, `mkplan(ap2d=True)`; the PSF library (`bin/psflibrary`, `getpsfcal`, `--librarypsf`; `psfFlatTrace.makeLookupTable` kept, it makes the monitor's trace tables). Decided: the night's apRecipe record is the 2D stage's plan: `ap2d --num … --recipefile` replays it and `apred --flag 010` runs a plan's exposures through it. Night 61381: no product change against M8 (run noise only); `apred --flag 010` on visit 28742 reproduces the driver's ap1X and ap1D exactly. Unit tests 1206 passed (failures as before). |

## 8. Risks

| Risk | Mitigation |
|---|---|
| The resolver differs from `mkplan`/`rundailycals` on an edge case (no dome flats, plug groups at LCO, where the gang-state logic is known not to work, `mkplan.py:938`; apo1m; plate-era sky frames). | M1's no-compute comparison over many nights; `mkplan` imports the same grouping code. |
| The model-PSF extraction isn't bit-reproducible, so identical-output checks are noisy. | Old and new in one Slurm job; the harness's existing tolerance for ap2Dmodel. |
| The ~1e-7 flux change hides a real difference. | The tolerance check applies to FLUX/ERROR only; everything else must be identical; the ratio new/old is checked to be ~1 per pixel, not just within tolerance. |
| The `tree` release lags the code. | Not a dependency: ApLoad names ap1X and `.fz` itself. |
| Disk: two 1D files per exposure. | Both compressed (measured ~1.5×): together about today's uncompressed ap1D. ap1X (~15% of the ap2D's size) can be deleted once a night is final. |
| External readers of `.fits` ap1D paths (`sdss_access` users, scripts) and IDL. | Few users of ap1D outside the pipeline; old reductions unchanged; IDL users can `funpack`. |
| `calib1d` must wait for all of `cal`; one failed product could hold back the night. | The `calib1d` driver falls back to the next product (section 4.2); exposures with no usable calibration are reported, not blocking. |
| The gather misses or double-counts an exposure. | `queue_wait` passes each task on once and makes a final call with everything left; rows are appended and the latest wins (`exposure_status`) or updated in place (`exposure_recipe`); tested with killed tasks (M0b). |
| ap3d's QA differs from today's `check.check()` (in-memory image vs file). | M0b compares the masks on a whole night. |
| The per-exposure FPI decision changes some visits' wavelengths. | M7 lists them for review; the FPI − sky check flags large differences. |
| The `daily` branch moves while this is built (the LSF work, `visit-refactor`). | Small steps; `cal/lsf.py` changes wait for `joint-fpi-lsf`, as in the datamodel plan. |

## 9. What this design does not change

- The wavelength zero point: the arcs set it with Gaussian line centres, from the same unfluxed spectra as today.
- The LSF model (option A); `lsfid` is passed through to `visit`.
- ap3d processing, the ap2D files, and which exposures are extracted (darks and internal flats are not).

## 10. Decisions and open questions

### Decided (2026-12-24; 19–21 on 2026-12-25)

1. **Order of the night:** `3d → psf → 2d → cal → calib1d → visit`. Every exposure with light is extracted right after its PSF exists; the cal products are built from those extractions; every exposure is then calibrated.
2. **Two files:** `ap1X` (extraction) and `ap1D` (calibrated, today's format plus FLUXCAL). An ap1D exists only when fully calibrated. A failed shift is still calibrated, but flagged. Re-extraction removes the ap1D. A failed rerun keeps the old ap1D, marked stale.
3. **Flux calibration is always applied**, to every exposure type, and the applied apFlux is stored in the ap1D.
4. **Wavelengths stay in the ap1D**, as they always have.
5. **Compression:** lossless fpack-style tile compression, `.fits.fz` names.
6. **Calibration extractions with special settings** go in the builder's own `cal/` work directory and are deleted after use; the exposures directory holds only the stage's files. `cal/lsf.py` uses `cal/<instrument>/lsf/work/`.
7. **Recipes are resolved by the drivers, not in a step of their own** (seconds per night): `2d` the extraction part, `cal` the build list, `calib1d` the calibration part from the products that were built, all with one shared module. Tasks only read them. Stored in a new `exposure_recipe` DB table and in the file headers; no recipe file, no override file. Full reruns use one bulk DB query.
8. **No calibration building in ap2d or ap3d.**
9. **No PSF library.** The model PSF for all data; the plate era needs per-era model PSFs first. The model PSF is a yearly master cal.
10. **FPI wherever its fibers are lit,** sky otherwise, with the FPI − sky check and flag.
11. **Names:** steps `2d`, `calib1d`; `apred` renamed `visit`. `astra/` deleted.
12. **QA at the end of each ap3d task**, written to the ap2D header, measured values included.
13. **The streaming gather:** `slrm.queue_wait` calls an optional callback with newly completed tasks; the driver reads their headers with a thread pool and does one batch insert per call. Tasks never touch the DB. Used for every per-exposure step.
14. **No `plan` step.** The `visit` driver groups the exposures and writes the plan files (a record). Each visit task makes its own apPlateData with all the metadata, as today, over one DB session, then runs ap1dvisit. `--steps plan` stays as an alias.
15. **Master calibrations keep their hand-curated table and dependency graph.** Their builders process into work directories under `cal/`, not the exposures directory, and no longer recurse. The rows are checked against the QA.
16. **One entry point per stage** (`ap3d.process_exposures`, `ap2d.extract`) with one settings object and defaults in one place. `process.py`, the plan-driven `ap3d()`/`ap2d()` and the 16 unused `cal/mk*.py` modules are deleted. No new subpackage: `ap2d.py`, a new `calib1d.py` and `plan/recipe.py`.
17. **ap1X is float32**, like the other APOGEE files; the cutover uses a 1e-6 relative tolerance on science FLUX/ERROR.
18. **Implementation branches off `origin/daily`** (`visit-refactor` and `joint-fpi-lsf` are merged into it). **The DB changes** are applied by hand by the user from the SQL in [sql/](sql/); `exposure_status` stays append-only.
19. **Only visit plans, with their sky plans** (2026-12-25). The cal, extra and dark plans stop in M8: the `2d` and `calib1d` steps process every exposure by its recipe, and the status rows and QA lists come from the DB (section 4.10). In the rule table, quartz flats and extra exposures take the visit rule from the exposure itself instead of the cal plan's PSF and apFlux.
20. **Plate era: each visit's apFlux and PSF come from the plate's own dome flat** (2026-12-25), as in DR17 and the existing plate-era plans: the throughput changes with each plugging, and the traces drift during the night (section 4.2). The nearest of the plate's dome flats whose product exists; with none, today's rule, with the reason recorded. Plate-era model PSFs are planned as master cals; when they are added to the master cal file, the resolver uses them, with the plate's dome flat still giving the traces.
21. **DailyWave for all data** (2026-12-25), plate era included: the night's, else the nearest night's within 30 nights. No multiwave or directory-listing fallback.

### Still open

1. **The FPI − sky threshold** for flagging mixed visits, to be set from M7's data.
2. **Compressing ap2D** (~126 MB per exposure, uncompressed today) with the same mechanism, as a follow-up. Measured 1.48–1.51× (section 4.1): ~42 MB saved per exposure.
3. **Quick fixes to today's `mkplan`** (section 4.10.1, and the three bugs found in M1, section 3): worth doing before the redesign, given full reruns take days?
