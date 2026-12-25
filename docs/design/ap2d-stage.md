# Design: a separate 2D stage (extraction, spectral calibration, wavelengths)

Status: design only, nothing implemented (2026-12-24). The user's answers to the first round of questions are in section 10. The analysis of current behaviour is of `origin/daily` at `ea700436`. Line numbers below are from that commit. The new stage uses the `datamodel` layer (`dm.read`/`dm.write`, [datamodel.md](datamodel.md)).

## 1. Goal and scope

Today an exposure is extracted inside `ap2d.ap2d()`, once per *plan file*. Each kind of plan (visit, sky, cal, extra) takes a different branch, and the wavelength shift is done afterwards for the whole plan. The calibration builders (`makecal`) extract their own exposures again, through `process()`, to the same ap1D paths. The goal is one per-exposure stage that is generic (one rule table says how each exposure is processed), reliable (each exposure's processing is recorded and checked), and restartable at the sub-step level.

**The user's decision (2026-12-24).** The night runs in this order:

| # | Step | Where |
|---|---|---|
| 1 | ap3d | `3d` step (unchanged) |
| 2 | PSF calibrations (apPSF; model PSF from the library) | `cal` step, narrowed to PSF |
| 3 | extraction of all relevant exposures | **new `2d` stage, sub-step `extract`** |
| 4 | wavelength, flux and LSF calibrations, reusing step 3's arc/FPI/dome extractions where the settings match | **`2d`, sub-step `calib`** |
| 5 | wavelength attach + FPI/sky shift, per exposure | **`2d`, sub-step `wave`** |
| 6 | ap1dvisit | `visit` step (renamed from `apred`) |

Steps 3, 4 and 5 are one stage with internal sub-steps.

**Out of scope:** darks and internal flats (3D only, as today); the Littrow, wavecal `process`, `cal/lsf.py` and flux-cal special extractions, which keep their own paths at first (section 4.9); any change to the wavelength zero point, which the arcs set with the Gaussian line centres; the LSF (option A, Gaussian-fit centre zero), which this stage only passes through.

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
| B1 | The FPI-flux check after the frame loop reads only `framenum`, i.e. the **last** frame of the loop, and sets `fpiid=0` for the whole plan. | `ap2d.py:1347-1366` (`outfile1 = load.filename('1D',num=framenum,chip='b')`) | If the FPI lamp was off for part of a visit, every frame gets the last frame's choice: some get an FPI "shift" from unlit fibers, or all get sky lines when most could have used FPI. | The FPI-vs-sky decision is made per exposure, from that exposure's own FPI-fiber flux (section 4.6). |
| B2 | Inside the `j` frame loop, the PSF is looked up as `planstr['APEXP']['psfid'][i]`, where `i` is the **plan** index. | `ap2d.py:1276-1284` | `ap2d` is called with one plan, so `i=0`, and every frame is extracted with frame 0's PSF. That is harmless when all psfids are equal. It is wrong when the PSF library gives each frame its own PSF (`:1068-1069`), which is exactly the case it exists for. With several plans and fewer frames than `i`, it is an IndexError. The modelpsf fallback also writes to element `i`. | The recipe holds one `psfid` per exposure, and extraction takes only the recipe. |
| B3 | The missing-model-PSF branch runs `makecal --modelpsf str(planstr['responseid'])`. | `ap2d.py:1204` | `responseid` is 0 by default (`:1179`), so it asks for model PSF 0 instead of `planstr['modelpsf']`. The check that follows then halts. | The stage never builds calibrations as a side effect; a missing input fails that exposure's recipe (section 4.3). |
| B4 | `fixfiberid` and `badfiberid` are only assigned if their keys are in the plan. Otherwise the next line reads an unbound name. | `ap2d.py:1247-1256` | NameError for a sky-wave plan without those keys. | The plugmap source is in the recipe; there are no plan-key lookups. |
| B5 | `file_mkdir,outdir` (IDL leftover) is a no-op tuple. | `ap2d.py:1325` | The output directory is not created; `ap2dproc` happens to work only because `outdir` normally exists. | Use `os.makedirs(..., exist_ok=True)`. |
| B6 | The PSF-library per-exposure psfids are never built: the `makecal --psf` check uses only `planstr['psfid']`. | `ap2d.py:1097-1117` vs `:1068` | If one of those PSFs is missing, extraction halts. | PSFs are made in step 2. The recipe check fails that exposure only. |
| B7 | The log line uses the total time `t0`, not the plan's `t1`. | `ap2d.py:1391` | Wrong timing in apDiag. | – |

Two inherited behaviours that are not clearly bugs (open questions, section 10):

- **The `flavor=='flux'` test never matches.** `ap2d.py:1326` skips flux division for `flavor=='flux'` exposures, but `mkplan` writes only `object` and `psf` (`mkplan.py:808-819`). So arcs and quartz flats in the cal plan are flux-divided. The IDL code does the same (`ap2d.pro:278`).
- **ARCLAMP ap1Ds are overwritten** by the cal plan after apWave was built from them (section 2.1).

Found in passing, outside `ap2d` (follow-ups, not part of this design): `check_ap3d` sets the whole `exposure_pk` column on each loop pass, so every row gets the last exposure's pk (`apogeedrp.py:496`). Also, `run()` logs the steps as 5), 6), 7) while the comments number them 4), 5), 6) (`:4717`).

## 4. Design

### 4.1 Sub-steps

```
2d stage, for one night (or a list of MJDs)
  recipe   resolve one Recipe per exposure (serial, seconds)
  extract  ap2D -> ap1D, per exposure (Slurm, parallel)        [user step 3]
  calib    apWave, DailyWave, apWaveFPI, apFlux, DailyLSF       [user step 4]
           (per product, parallel within a type, as rundailycals)
  wave     wavelengths + FPI/sky shift into the ap1D,            [user step 5]
           per exposure (Slurm, parallel)
  check    status rows into the DB, summary for the e-mail
```

**Dependencies.** Each exposure's tasks depend only on what its recipe names. The stage schedules in waves:

1. `recipe` for all exposures.
2. `extract` for the **calibration-type** exposures (DOMEFLAT, ARCLAMP, FPI, QUARTZFLAT). Their recipes need only the PSF and model PSF.
3. `calib`: apFlux (from the dome extractions); apWave per arc, then DailyWave; apWaveFPI (needs DailyWave); DailyLSF (needs DailyWave and the arc/FPI ap1Ds). Telluric (needs DailyWave and LSF) is proposed as the last item here (open question 2).
4. `extract` for the **science-type** exposures (OBJECT, sky, extra). These recipes name an apFlux, so they wait for wave 3's flux products but not for wave or LSF. In practice they can be submitted as soon as apFlux is done.
5. `wave` for every exposure whose recipe has a waveid or fpiid.

**Why science extraction waits for apFlux.** The flux division happens in memory inside `ap2dproc` (float64 arrays, divided, then cast to float32 when written: `ap2d.py:751-773`, `:892-894`). If the division moved to a later pass over the float32 file, the ap1D flux could differ from today's by an ulp. That would break the identical-output checks (section 7), and it would need a second, unfluxed copy of every science ap1D. Ordering the extraction after apFlux keeps a single write and today's arithmetic. The cost is a short wait: a dome flat's apFlux takes minutes, while the night's extraction takes hours. This is the one place where the stage interleaves the user's steps 3 and 4. For every other exposure the order is exactly 3 → 4 → 5.

### 4.2 The per-exposure recipe

One module, `apred/stage2d/recipe.py`, with one rule table in code, replaces the extraction settings now spread across `mkplan` (`:711-800`, `:1118-1340`) and `ap2d`'s branches (`:1014-1264`).

```python
@dataclass(frozen=True)
class Recipe:
    num: int
    exptype: str              # OBJECT, SKY, ARCLAMP, FPI, DOMEFLAT, QUARTZFLAT, EXTRA
    psfid: int                # trace PSF (apPSF/apEPSF)
    modelpsf: str | None      # "sparseid-psfid", or None -> exttype 4
    exttype: int              # 4 or 5
    fluxid: int | None        # apFlux used in extraction, None = no division
    waveid: int | None        # dailywave MJD or apWave id, None = no wavelengths
    fpiid: int | None         # apWaveFPI exposure, None = no FPI
    shift: str                # "fpi_or_sky", "sky", "none"
    skyrows: str              # "plugmap", "all", "none"   (sky-line fibers)
    plugmap: str | None       # confSummary-<configid>.par / plPlugMapM-... / None
    lsfid: int | None         # recorded only; for ap1dvisit and the LSF cal
    reason: dict              # rule name and inputs, for the log and header
    def extraction_key(self) -> str: ...   # hash of (psfid, modelpsf, exttype, fluxid, code version)
    def wave_key(self) -> str: ...         # hash of (waveid, fpiid, shift, skyrows)
```

**Rule table.** These rules reproduce today's choices exactly; changing a rule is a separate, reviewed step (section 7).

| Exposure type | psfid | modelpsf | fluxid | waveid | fpiid | shift | plugmap |
|---|---|---|---|---|---|---|---|
| OBJECT | nearest existing quartz apPSF, else dome, else nearest quartz/dome exposure (`mkplan.py:1129-1148`) | FPS: library `caldata['modelpsf']` (`mkplan.py:775-779`); plate era: none | dome apFlux of the same plug group, else nearest (`:1149-1179`) | DailyWave of the MJD if it exists, else none (`:1053-1060`) | FPS and MJD≥59604: apWaveFPI nearest the **visit's mean exposure number** (`:1188-1194`) | `fpi_or_sky` if fpiid, else `sky` | confSummary (FPS) / plPlugMap (plates) |
| SKY | as the visit it belongs to | same | same | same | none | `sky` | `all` rows |
| ARCLAMP | as `makecal --wave` uses (`cal/wavecal.py:232`): the night's PSF/modelpsf | same | **none** (so `makecal --wave` can reuse it; section 4.9) | none | none | none | none |
| FPI | as `makecal --fpi` (`cal/fpi.py:90`) | same | none | none | none | none | none |
| DOMEFLAT | as `makecal --flux` (`cal/fluxcal.py:491`) | same | none | none | none | none | none |
| QUARTZFLAT | `calpsfid` (last quartz of the night, `mkplan.py:1083`) | library | `calfluxid` (`:1280-1287`) | none | none | none | none |
| EXTRA | as the extra plan (`:1304-1337`) | library | `calfluxid` | none | none | none | none |
| DARK, INTERNALFLAT | – no recipe, not extracted – | | | | | | |

**Inputs to the resolver:** the night's `expinfo` (exptype, nread, configid, designid, plug group, QA `check.check` mask), the calibration inventory (`mkcal.getcal` plus which products exist), and the visit grouping. The grouping (consecutive OBJECT exposures of one plate/config, `mkplan.py:1115-1118`) moves into a small function that `mkplan` also calls, so both always agree. It is needed for the "nearest FPI to the visit mean" rule and for SKY. The PSF-library path (`psflibrary`, `ap2d.py:1036-1072`) is dropped (decision 4): the model PSF covers every case. It is meant for all data, but model PSFs exist today only for the FPS era (`data/cal/apogee-n.par:70-71` from MJD 59549, `apogee-s.par:19` from 59810). Until plate-era model PSFs are built (yearly master cals, a separate project), the plate-era rule stays as today: trace PSF only, exttype 4.

**Where the recipe is recorded:**
- in the ap1D primary header, new cards `R2DVERS` (rule-table version), `R2DPSF`, `R2DMPSF`, `R2DFLUX`, `R2DWAVE`, `R2DFPI`, `R2DSHIFT`, `R2DXKEY` and `R2DWKEY`, beside the existing `PSFFILE`, `FLUXFILE`, `WAVEFILE` and `FPIFILE`;
- in a per-night recipe file `apRecipe-<mjd>.yaml` (open question 3, section 10): one block per exposure listing the calibrations chosen for it, the per-exposure counterpart of today's plan files, for review, reruns and the harness;
- in the DB status rows (section 4.7).

The rule table is the only place that says "an arc is extracted without flux". Visit plan files keep only what `Visit.from_planfile` reads (`visit/visit.py:149-176`: mjd, plateid, APEXP, waveid, lsfid, fluxid, field, platetype, force, designid, ...). `psfid`, `modelpsf`, `psflibrary`, `fpi`, `sparseid`, `fiberid` and `responseid` leave the visit plans once the stage is live (section 7, step M7).

### 4.3 Extraction (`extract`)

`stage2d.extract.run(recipe, load, clobber=False)`:

1. Checks the inputs the recipe names exist (ap2D, apPSF/apEPSF with 300 traces, model PSF, apFlux). If one is missing, the status is `missing_input` with the file name. It **never** runs `makecal` (B3, B6).
2. If the ap1D exists and its header `R2DXKEY` equals `recipe.extraction_key()`, skips the extraction (status `reused`) unless `clobber`. This is how step 4 reuses step 3's work, and how a rerun skips finished exposures.
3. Otherwise it calls `ap2dproc(inpfile, psffile, recipe.exttype, modelpsffile=..., fluxcalfile=..., wavefile=None, ...)`. `ap2dproc` stays the extraction kernel. The `skywave`/`plugmap`/`wavefile` arguments and the response branch become unused by the stage (kept for the cal code), and the write stays the `dm` "1D" layout.
4. Writes the recipe cards and `AP2DSTAT = 'EXTRACTED'`.
5. Compresses the ap2Dmodel (today `ap2d.py:1377-1389`), per exposure.

Uses the existing per-file lock (`utils.lock`, `ap2d.py:309-340`).

### 4.4 Calibration (`calib`)

The stage calls the existing builders, `makecal --flux/--wave/--dailywave/--fpi/--dailylsf`, through the same Slurm submission and `check_calib` that `rundailycals` uses today (`apogeedrp.py:3295-3640`). Those blocks move into `run2d`. Two changes:

- **Reuse.** `process()` (`apred/process.py`), which every builder calls to get its ap1Ds, checks `R2DXKEY` against the builder's own extraction key. If they match, it reads the stage's ap1D (status `reused`). If not, it extracts with its own settings **into the builder's work directory** (section 4.9), never into the exposures directory. The rule table copies the builders' settings for arcs, FPIs and domes, so their keys match; M3 checks that.
- **Order.** flux → arcs (apWave) → dailywave → fpi → dailylsf, as in `rundailycals` today (`:3295`).

The wavelength zero point is unchanged: apWave and DailyWave still come from the arc Gaussian centres. The FPI model and per-era `wavepca` (tentative) are future inputs here. Each enters as a new `waveid` kind that the `wave` sub-step understands; the rest of the stage is untouched.

### 4.5 Wavelength attach and shift (`wave`)

`stage2d.wave.run(recipe, load)` works on one exposure:

1. Reads the ap1D through `dm.read("1D", ...)`.
2. Decides the shift method (section 4.6).
3. Computes the wavelengths **from the base calibration only** (DailyWave/apWave for sky, apWaveFPI for FPI), never from the wavelengths already in the ap1D. The result then doesn't depend on how often `wave` has run, so it can be rerun safely. Today's code already does this when `waveid>0` (`wave.py:2172-2188`, `fpi.py:771-778`). The `waveid==0` "delta from existing ap1D" path of `skycal` (`wave.py:2208-2212`) is not used by the stage.
4. Writes WAVELENGTH, WAVECOEF, FPITABLE (FPI) and the header cards (`WAVEFILE`, `FPIFILE`, `FPIPAR*`, sky shift parameters, `R2DWKEY`, `AP2DSTAT='WAVECAL'`, `WSHIFT` = fpi/sky/none, `WSHIFTOK`) through `dm.write`, keeping FLUX/ERROR/MASK as read.
5. If the shift fails (too few sky lines, FPI fit fails), it writes the unshifted base wavelengths, sets `WSHIFTOK=F` and records status `wave_noshift`. This replaces today's silent skip (`wave.py:2242`) with a recorded, visible result.

To get there, `wave.skycal` and `fpi.fpi1dwavecal` are each split into a per-exposure function that computes and returns the solution (`skyshift(frame, waves, skyrows, skylines)` and `fpishift(frame, fpiwave, fpirows)`) and the plan-level loops and plots that call it. The plan-level QA (`skydithershift-*.png`, the shift of each frame relative to the first, `wave.py:2353-2390`, and `html/skywavecal.html`) moves to a per-visit QA function. It needs the whole visit, not one exposure.

**Rerun after a new wavelength cal:** `ap2d --mjd M --substeps wave --clobber` (or automatically: `wave` redoes any exposure whose `R2DWKEY` differs from the new recipe's). Extraction and flux are not touched. Then ap1dvisit is rerun for the affected visits.

### 4.6 FPI or sky, per exposure

For a recipe with `shift == 'fpi_or_sky'`, `wave` measures that exposure's own FPI-fiber flux on chip b, with today's test (`ap2d.py:1352-1366`): fibers 75,225 (apo25m) or 87,218 (lco25m), 13-pixel means over the first 157×13 pixels, `median/nread < 20` means "no FPI". It uses FPI if lit, else sky lines on the plugmap sky fibers. The measured value and decision go in the header (`FPIFLUX`, `WSHIFT`). This fixes B1.

For identical output during migration (M5), the stage can run in a "plan-compatible" mode that applies the last-frame decision to the whole visit. That mode is used only to show the per-exposure code reproduces today's output, then removed. Only visits where the FPI was lit for some frames and not others change.

### 4.7 Restart, rerun and status

- **Granularity:** per exposure × sub-step, plus per product for `calib`.
- **Idempotence:** `extract` is keyed by `R2DXKEY`, `wave` by `R2DWKEY`. A sub-step skips when its key matches and the status is good, unless `--clobber`. A changed recipe (a new apFlux, a new DailyWave) changes the key, so only the dependent sub-steps rerun.
- **CLI:** `ap2d --mjd M [--num N ...] [--substeps recipe,extract,calib,wave] [--types OBJECT,SKY,...] [--clobber]`, and `ap2d --planfile P` as a compatibility shim until M8 (it resolves recipes for the plan's exposures and runs `extract,wave`).
- **DB.** `exposure_status` (existing table, same columns: `apogeedrp.py:857-861`) gets proctypes `AP2D` (extract, success = files written with the expected `R2DXKEY`; the name is kept so `visit_status.ap2d_success` and existing queries keep their meaning) and `AP2DWAVE` (success = `AP2DSTAT=='WAVECAL'`). The `planfile` column holds the recipe file. The calibrations keep `calib_status` (`check_calib`, `:652`). Exposures with `WSHIFTOK=F` are `success=True` but counted separately in the summary. No schema change is needed. A recipe table (`exposure_recipe`: num, mjd, telescope, apred_vers, psfid, modelpsf, fluxid, waveid, fpiid, shift, keys) is optional (open question 1).

### 4.8 Wavelengths: keep them in the ap1D

**Decision: the wavelengths stay in the ap1D**, updated in place by `wave`.

- **No downstream reader changes.** `ap1dvisit` (`visit/read.py`), `qa.makePlateSum`, `dailylsf`, `fpi`, `cal/lsf.py`, `ApLoad.ap1D/spectrum` and `astra` all read the wavelengths from the ap1D (HDUs 4-6). A separate product would need each of them changed, and every old ap1D in every release would still need the old path.
- **Reruns don't need a separate file.** Because `wave` starts from the base cal (4.5, point 3), rewriting HDUs 4-6 can be repeated. Flux and extraction are kept as they are.
- **The ap1D says what it is.** `AP2DSTAT`, `R2DWKEY`, `WSHIFT` and `WSHIFTOK` say whether the wavelengths are final and how they were made. That is what a separate product would have added.
- **Against:** an update rewrites a ~30 MB file per exposure, and a crash in the middle of a write could leave an ap1D that is half updated. The mitigation is to write to a temporary file and `os.replace` it, which is atomic on one filesystem.

The alternative, `apWave1D-<num>` (WAVELENGTH, WAVECOEF, FPITABLE per exposure) with the ap1D holding only the extraction, is cleaner, but it would change seven readers and the data model of a released product. It could come later, once readers go through `ApLoad.read`.

`ap1dvisit` changes in one way: `attach_calibration`'s fallback (`visit/read.py:276-281`) logs a warning and records the exposure in the visit summary when it uses it. Once the stage is live, it refuses an ap1D with `AP2DSTAT != 'WAVECAL'` unless asked (`--allow-nowave`). That ends the silent fallback (section 2.5).

### 4.9 Calibration code with special extractions

**Rule (decision 1):** the exposures directory holds only the 2D stage's ap1D of each exposure, made from its recipe. A calibration builder that needs an extraction with other settings writes it to its own work directory, `cal/<instrument>/<product>/work/<id>/` (e.g. `cal/apogee-n/lsf/work/53780015/`), and deletes it when the product is written (kept with `--keep-work` for debugging). Two builders can then no longer overwrite each other's files or the science ones, and the arc case of section 2.1 disappears.

How each builder fits:

| Builder | Today | New |
|---|---|---|
| `makecal --wave` (`cal/wavecal.py:232`), `mkwave`, `mkmultiwave` | Extracts arcs (no flux) into the exposures directory | Same settings as the ARCLAMP recipe, so it reuses the stage's ap1D. |
| `makecal --fpi` (`cal/fpi.py:90`), `mkfpi` | Extracts FPIs (no flux) into the exposures directory | Same settings as the FPI recipe: reuse. |
| `makecal --flux` (`cal/fluxcal.py:487-491`), `mkflux` | Deletes the dome ap1D and re-extracts it (`nocr`, `nfs=1`) | `nocr`/`nfs` are ap3d options and `process()` doesn't redo an existing ap2D, so the extraction matches the DOMEFLAT recipe: reuse, no delete. |
| `cal/lsf.py` (`:1263`, `:1285`), `mklsf` | Extracts arcs with `waveid` and `skywave=True`, and FPIs with `waveid`, into the exposures directory | Settings differ: extracts into `cal/<instrument>/lsf/work/`, deleted afterwards (decision 3). |
| Littrow (`cal/littrow.py:186-200`, `cal/mklittrow.py:78-128`) | Chip b only, own empirical PSF; `mklittrow` already moves its files to the Littrow directory | Same pattern, in the work directory. |
| `dailylsf` (`cal/dailylsf.py:187-207`) | Reads the night's arc and FPI ap1Ds | Reads the stage's ap1Ds, which now always have the recipe settings. |

Today only the Littrow code keeps its special files apart (and `cal/lsf.py` uses a temporary directory, `:1303-1307`, but only for copies). The flux, wave, FPI and LSF builders all write through `process()` into the exposures directory.

Later, the builders call `stage2d.extract` with their own recipe and output directory, so there is one extraction entry point.

### 4.10 Parallelism

- `extract` and `wave` each submit one Slurm task per exposure, like `runap3d` (`apogeedrp.py:3083-3105`: `slrm.submit`, `numpy_num_threads=2`, `queue_wait`). The command is `ap2d --num N --mjd M --substeps extract` (or `wave`). The calibration-type wave and the science-type wave are two submissions.
- `calib` keeps `rundailycals`' one submission per product type.
- `wave` is cheap (seconds per exposure). For a single night it can run as one task over all exposures, to avoid queue overhead; this is a setting.

## 5. Every place that changes

From a grep of `origin/daily` (`ap2d`, `ap2dproc`, `ap1dwavecal`, `skycal`, `fpi1dwavecal`, `process(`, `'1D'`, `exposure_status`, steps lists).

| File | Change |
|---|---|
| **New** `python/apogee_drp/apred/stage2d/{__init__,recipe,extract,wave,calib,status}.py` | The stage: rule table and resolver, per-exposure extract and wave, calib orchestration (moved from `rundailycals`), status and DB rows. |
| `python/apogee_drp/apred/ap2d.py` | `ap2d()` (`:938-1400`) becomes a shim over `stage2d` (plan → recipes → extract, wave), deleted in M8. `ap2dproc` stays the kernel: write the recipe cards; fix B5. The `skywave` path (`:920-925`) and response branch stay for the cal code. |
| `python/apogee_drp/apred/wave.py` | Split `skycal` (`:2091`) into a per-exposure `skyshift` and the plan loop. Write the ap1D through `dm` (`:2284-2311`). Recorded result instead of `continue` on too few lines (`:2242`). Move the plan-level dithershift plots to QA. `getskywave` (`:2394`) calls the per-exposure function. |
| `python/apogee_drp/apred/fpi.py` | Same split for `fpi1dwavecal` (`:725`), with the ap1D write through `dm` (`:901-924`). |
| `python/apogee_drp/apred/process.py` | Skip-if-exists becomes skip-if-`R2DXKEY`-matches (for the 2d stage of `process`). Expose an `extraction_key` for the builders. |
| `python/apogee_drp/apred/cal/{fluxcal,wavecal,fpi,lsf,mkflux,mkwave,mkfpi,mklsf,littrow,mklittrow}.py` | Use the `process()` reuse. `fluxcal` stops deleting a matching ap1D (`:486-489`). Extractions with other settings (`lsf`, Littrow) go to the builder's work directory and are deleted afterwards (section 4.9). `process()` gains an output-directory argument for this. |
| `python/apogee_drp/apred/cal/dailylsf.py` | No code change; its inputs become deterministic (section 2.1). Check in M3. |
| `python/apogee_drp/apred/ap1dvisit.py`, `apred/visit/read.py` | Warn and record on the wavelength fallback (`read.py:276`); later require `AP2DSTAT=='WAVECAL'`. The `ap1dwavecal`/`newwave` options (`ap1dvisit.py:351-415`) stay. |
| `python/apogee_drp/apred/qa.py` | Host the per-visit sky-dithershift plots and `skywavecal.html` moved from `skycal`. `makePlateSum` (`:485-500`, `:660-672`) is unchanged. Optional: show `WSHIFT`/`WSHIFTOK` per exposure. |
| `python/apogee_drp/apred/monitor.py` | Optional: a 2D-stage panel (FPI vs sky counts, no-shift exposures). Not required. |
| `python/apogee_drp/plan/apogeedrp.py` | `loadsteps` (`:70`): `['setup','master','3d','cal','2d','plan','visit','rv','summary','unified','qa']`, with `apred` accepted as an alias of `visit` for a while. `run()` (`:4481`): new `2d` block calling `run2d`; `cal` runs only `psf` by default (the model PSF is a yearly master cal, not nightly); docstring and log numbering. **New** `run2d(load, mjds, slurmpars, substeps=None, clobber=False, ...)` modelled on `runap3d` (`:2953`). `rundailycals` (`:3117`): the flux/arcs/dailywave/fpi/dailylsf blocks move into `stage2d.calib`; `rundailycals` keeps psf; telluric moves to the end of `stage2d.calib` (open question 2); it stays callable with any caltypes for manual use. `makeplanfiles` (`:3643`): unchanged call; may run before `2d` (plans don't depend on it). `runapred` (`:3743`) becomes `runvisit`: submits `apred <plan> --flag 100` (ap1dvisit only: the `3d` step did ap3d and the `2d` step did ap2d); `dorun` unchanged. `check_apred` (`:793`): AP2D rows come from `stage2d.status` (recipe and keys), not file existence (`:902-916`); add AP2DWAVE. **New** `check_2d`. `summary_email` (`:4388`): a `2d` section (extracted / reused / missing input / wave ok / no shift / FPI vs sky counts). `getexpinfo`, `getplanfiles`: unchanged. |
| `python/apogee_drp/plan/runapogee.py` | `run_daily` (`:335-409`): insert `run2d` between `rundailycals` and `makeplanfiles`; `rundailycals` with psf only; `runapred` → `runvisit`. `summary_email` (`:95`): 2d counts. |
| `python/apogee_drp/plan/mkplan.py` | The visit grouping and the cal choices (`:1112-1340`) move to `stage2d.recipe` and are imported back, so plans and recipes agree. `mkplan()` stops writing `psfid`, `modelpsf`, `psflibrary`, `fpi`, `sparseid`, `fiberid` and `responseid` into visit/sky/cal/extra plans (M7). The `ap2d=True` single-exposure 2DPlan mode (`:485-488`) goes away (M8). |
| `python/apogee_drp/utils/plan.py` | Tolerate plans without the removed keys. |
| `python/apogee_drp/plan/check.py` | None. Its QA mask is a resolver input. |
| `python/apogee_drp/datamodel/layouts.py` | 1D layout: the new header cards are written by the stage, so no layout change is needed for the HDUs. Document the cards. |
| `python/apogee_drp/utils/apload.py` | None, if the recipe file lives in the cal plan directory under an existing template. Otherwise one `filename` entry (open question 3). |
| `python/apogee_drp/database/apogeedb.py` | None for the new proctypes. A new table only if open question 1 says yes (DB schema change on the server). |
| `python/apogee_drp/astra/` (whole subpackage) | Deleted (decision 8). Nothing in the repo imports it; `astra/ap2d.py` runs IDL `ap2d` on yanny `.par` plans. Can be its own small PR at any time. |
| `bin/ap2d` | New CLI (section 4.7); `--planfile` as a shim; the `--num` path stops making a 2DPlan through `mkplan` (`bin/ap2d:68-109`) and resolves a recipe. |
| `bin/ap1dwavecal`, `bin/apskywavecal` | Thin wrappers over `stage2d.wave` for `--frameid`; the planfile mode loops over the plan's exposures. Kept for manual use. |
| `bin/apred` | Script name kept (it is the per-plan driver). Default flag `'11111'` keeps running ap2d for manual single-plan reprocessing (now through the shim). `runvisit` passes `--flag 100`. Docstring. |
| `bin/makecal`, `apred/cal/makecal.py` | No CLI change. |
| `bin/apogeedrp` | `--steps` help text (`:20`): `2d`, and `visit` in place of `apred`. |
| `bin/runapogee`, `bin/runapogeeapo/lco/currentapo/currentlco` | None: they call `runapogee.run_daily`. |
| `pro/apogeereduce/*` (IDL) | None. The IDL path (`bin/apred --idl`) is legacy. |
| `docs/fpi.rst`, `docs/fluxcal.rst` | Update: they describe the IDL `ap2dproc.pro`/`ap1dwavecal` flow. |
| `docs/design/datamodel.md` | Note the ap1D header cards; link this doc. |
| `tests/test_ap2d.py`, `tests/test_process.py` | Keep the `ap2dproc` tests; add the reuse test. **New** `tests/stage2d/`: rule-table tests (each exptype → recipe), "resolver equals plan" on stored real plan files, key changes, the per-exposure FPI decision (lit/unlit/mixed visit), `wave` run twice gives the same result, no-shift status. |
| Validation harness (`pyidl_test/apogee_drp_validation`) | `stages.py`: new stages `ap2d-extract`, `ap2d-calib`, `ap2d-wave` (and `ap2d` running all three), `ORDER` (`:422`) updated; the `ap2d` stage (`:213-220`) keeps `--planfile` for the shim comparison. New cases in `night61381-apo`: `visit-2d-extract-28742`, `visit-2d-wave-28742`, `night-2d-61381` (whole night), `rerun-wave-61381` (wave only after DailyWave remade: ap1D flux bit-identical, wavelengths equal to a fresh run). `23-visit-apred-28742` with `--flag 100` after the 2d stage. |

Not touched: `ap3d`, `rv`, `apStar`, summary files, `unified`.

## 6. Products

| Product | Change |
|---|---|
| ap1D | Same HDUs and data. New primary-header cards: `AP2DSTAT`, `R2DVERS`, `R2DPSF`, `R2DMPSF`, `R2DFLUX`, `R2DWAVE`, `R2DFPI`, `R2DSHIFT`, `R2DXKEY`, `R2DWKEY`, `FPIFLUX`, `WSHIFT`, `WSHIFTOK`. Written with an atomic replace. |
| `apRecipe-<mjd>.yaml` (new) | One block per exposure: the recipe and the rule that made it. |
| ARCLAMP ap1D | Unfluxed (the ARCLAMP recipe), i.e. the file apWave is built from, instead of the flux-divided copy the cal plan leaves today. One of the two planned data changes (M6b); the other is the B1 fix (M5). |
| Builder work directories (new) | `cal/<instrument>/<product>/work/<id>/`, deleted after each build. |
| apDiag log, `skywavecal.html` | Per-exposure lines; the plan-level plots move to QA. |
| `exposure_status` | New proctype `AP2DWAVE`; AP2D rows now carry the recipe file. |

## 7. Migration, in small steps

Each step merges on its own after a check. Every comparison is HDU by HDU, including card comments and order, as in [datamodel.md section 9](datamodel.md#9-step-3-results-2026-12-15). The new header cards are excluded from the comparison. Old and new runs go in **the same Slurm job**, because the model-PSF extraction differs at ~1e-9 between nodes and isn't bit-reproducible between runs (DRP_TODO). Everything runs in scratch; nothing writes to production `APOGEE_REDUX`.

| Step | What | Check (old = `daily` before the step) |
|---|---|---|
| M0 | Fix B2, B3, B4, B5, B7 in today's `ap2d()`. B1 is left for M5. | Harness `visit-ap2d-28742` and `visit-apred-28742`: identical (28742 has one PSF and a model PSF, so B2 doesn't fire). Unit test with per-frame psfids. |
| M1 | `stage2d.recipe` with the rule table; `mkplan` imports the grouping from it. No pipeline change. | Pure, no compute: resolve recipes for MJD 61381 (apo) and a sample of nights (plate era, FPS before and after 59604, LCO, a night without dome flats) and compare to the values in those nights' existing plan files and to the settings each `makecal` builder used (from the apWave/apFlux/apWaveFPI headers). All must agree; every difference gets a reason or a rule fix. |
| M2 | Per-exposure `skyshift`/`fpishift` split out of `skycal`/`fpi1dwavecal`; ap1D write through `dm`. The plan loops call them. | `visit-ap2d-28742`: ap1D identical. One sky plan (28529/61370) and one FPI plan. |
| M3 | Reuse in `process()` (key match) and the recipe cards in `ap2dproc`. | The `cal-flux-58190013`, `cal-wave-58190004`, `cal-fpi-58190009`, `cal-dailywave-61381` and `cal-lsf-53780015` cases: products identical; the log shows `reused` where expected. |
| M4 | `stage2d.extract` and `ap2d --num --substeps extract`; `ap2d --planfile` becomes a shim over it (still calling `ap1dwavecal` per plan). | `visit-ap2d-28742` through the shim vs old: 6 ap1D + 6 ap2Dmodel identical. Same for the cal plan of 61381 (arcs still flux-divided here). |
| M5 | `stage2d.wave` in plan-compatible mode (last-frame FPI decision). | `visit-ap2d-28742` and `visit-apred-28742`: identical. Then switch to per-exposure mode: identical for 28742 (FPI lit throughout); list the visits that change on a few nights, each with its FPIFLUX. |
| M6 | `run2d` and the `2d` step in `apogeedrp.run` and `run_daily`; `rundailycals` narrowed; `apred` step renamed `visit` (alias kept), submitting `--flag 100`. | Whole night 61381 (apo) in scratch, old driver vs new driver: every ap1D, apWave, DailyWave, apWaveFPI, apFlux, DailyLSF, apCframe, apPlate, apVisit and apVisitSum identical, except the arc ap1Ds (M6 still writes the flux-divided arc ap1Ds, matching the old final state). DB rows into a test DB. |
| M6b | ARCLAMP recipe without flux; builders' work directories (`cal/lsf.py`, Littrow). An intended data change. | Arc ap1Ds now equal the ones apWave was built from (compare to a `makecal --wave` run); apWave, DailyWave, DailyLSF and everything downstream identical to M6 (in production DailyLSF already ran before the cal plan overwrote the arcs); LSF and Littrow products identical, with no extra files left in the exposures directory. |
| M7 | Visit plans without the extraction keys. | `mkplan` on 61381: plan files differ only in the removed keys; `visit-ap1dvisit-28742` identical. |
| M8 | Remove `ap2d()`'s old body, `mkplan(ap2d=True)` and the `psflibrary` path (`ap2d.py:1036-1072`, `bin/psflibrary`); `ap1dvisit` requires `AP2DSTAT`. | Unit tests; the harness suite passes against its baselines. |

The `rerun-wave` harness case (section 5) is added in M5 and kept.

## 8. Risks

| Risk | Mitigation |
|---|---|
| The resolver silently differs from `mkplan` on an edge case (no dome flats, plug-group logic that "does not work for LCO", `mkplan.py:938`, apo1m, plate-era sky frames). | M1's no-compute comparison over many nights before any run; `mkplan` imports the same grouping code. |
| Model-PSF extraction isn't bit-reproducible, so "identical" checks are noisy. | Old and new in one Slurm job, as already done for the datamodel; tolerance only where the harness already allows it (`ap2dmodel-psfmodel-image-rel-p99`). |
| Shared ap1D paths: until M6b, `cal/lsf.py` re-extracts into the exposures directory with different settings (`waveid`, `skywave`). | Work directories (M6b); until then, `run2d` runs the LSF build before the stage's ARCLAMP/FPI extraction, so the stage's version is the one left on disk. |
| Science extraction waits for apFlux; a dome flat failing blocks the night's science. | Same as today, since `ap2d` halts too (`ap2d.py:1171`). The rule falls back to the nearest apFlux of another plug group, as `mkplan` does. If none exists: `missing_input` for those exposures, reported in the e-mail. |
| A crash during `wave`'s in-place rewrite. | Write to a temp file and `os.replace`; `AP2DSTAT` is only set after the write. |
| Per-exposure FPI decisions change some visits' wavelengths (B1 fix). | Planned; the affected visits are listed in M5 with their FPI flux; the user approves. |
| Slurm overhead of many small `wave` tasks. | One task per night for `wave` (setting). |
| The `daily` branch moves while this is built (another session on LSF, `visit-refactor`). | Steps M0-M3 touch few files; `cal/lsf.py` changes wait for `joint-fpi-lsf` as in the datamodel plan. |
| The DB has no recipe columns; status queries assume AP2D = files exist. | AP2D keeps its name and meaning (stronger: right recipe); AP2DWAVE is new and ignored by old queries. |

## 9. What this design does not change

- The wavelength zero point: the arcs set it, with Gaussian line centres; `wave` only applies apWave/DailyWave/apWaveFPI and the FPI/sky shift, as today.
- The LSF model (option A); `lsfid` is passed through to ap1dvisit.
- ap3d, the ap2D files, and which exposures are extracted (darks and internal flats are not).

## 10. Decisions and open questions

### Decided (2026-12-24)

1. **Special calibration extractions** go in the builder's own directory under `cal/`, not the exposures directory, and are deleted after use (section 4.9). The exposures-directory ap1D is always the stage's recipe version.
2. **Wavelengths stay in the ap1D**, as they always have been, for backwards compatibility (section 4.8).
3. **`cal/lsf.py`** writes its extractions to `cal/<instrument>/lsf/work/` and deletes them afterwards.
4. **No PSF library.** The model PSF is used for all data, historical included. For the plate era that needs model PSFs built per era first (section 4.2).
5. The **model PSF is a yearly master cal**, not nightly, so it stays in `master`.
6. **`astra/`** is deleted (nothing imports it).
7. The **`apred` step is renamed `visit`**.

### Still open

1. **DB.** New proctypes in `exposure_status` (`AP2D`, `AP2DWAVE`) need no schema change. They say whether each sub-step succeeded. An `exposure_recipe` table would add which calibrations each exposure used (psfid, modelpsf, fluxid, waveid, fpiid, FPI or sky). That makes questions like "which exposures used DailyWave 61381?" or "how many used sky lines last month?" DB queries instead of header reads. Proposal: proctypes now, and the table later only if that kind of query is wanted.
2. **Telluric.** The telluric build (apTelluric, `rundailycals` caltype `telluric`) needs that night's DailyWave and LSF. Both are now made inside `2d`, so telluric can no longer run in `cal`, which comes before `2d`. Proposal: make it the last item of the `2d` stage's `calib`. It isn't used by the 2D stage itself, only by `visit`. The alternative is its own small step between `2d` and `visit`.
3. **Recipe file.** Proposal: `apRecipe-<mjd>.yaml`, a per-night YAML file next to `apCalPlan` in `cal/<instrument>/plan/<mjd>/`. It has one block per exposure, giving the calibrations chosen for it and the rule that chose them, like a plan file but per exposure. Its uses: to see at a glance how each exposure of a night was processed, to rerun one exposure exactly, and to give the harness something to compare. The same information is in each ap1D header, so the file is optional. Keep it, or rely on the headers (and the DB)?
4. **FPI-vs-sky fix (B1).** Today the choice between FPI lines and sky lines for the wavelength shift is made once per visit, from the last exposure's FPI flux. The new stage makes it per exposure. For most visits nothing changes, because the FPI is lit for all or none of the frames. Visits where it was lit for only some frames get different (better) wavelengths for those frames. Options: (a) per-exposure from the day the stage goes live, after M5 lists the affected visits; or (b) a setting that keeps the old whole-visit choice until you've looked at the affected visits. Proposal: (a).
