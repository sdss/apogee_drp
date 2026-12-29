# Design: persistence correction

Status: **draft 2** (2026-12-26). The old APO chip c superpersistence is the first target, with option C. Nothing is implemented. Section 7.1 is the proposed first prototype step, and section 8 lists the open questions. The code analysis is of `origin/daily` at `ea700436`, and line numbers are from that commit.

## 1. Summary

- **What runs today** (DR17, DR21/1.6 and `daily` are the same): persistence is **flagged**, not corrected, for every exposure taken since the blue detector was replaced (MJD > 56860), and **nothing at all is done at LCO**.
- **The only correction** ever applied is the 2015 single-stimulus model (`apPersistModel-57184`). It is used on APO chip c only, for MJD ≤ 56860, which is the old blue detector.
- **The open problem:** the response to an exposure *history* (several stimuli of different brightness and timing) was never characterized. The 2015 model just adds the predictions from the last OBJECT and the last DOMEFLAT.
- **Proposal to discuss:** a per-pixel trap-occupancy state model. It is a small set of trap families whose filled fraction is carried from read to read and from exposure to exposure. It reduces to the old double-exponential for one stimulus, and it answers "do two stimuli add?" with a model that can be tested, instead of an assumption.

## 2. What exists

### 2.1 Calibration products

| Product | Made by | Contents | Used |
|---|---|---|---|
| `apPersist-[abc]-<id>` (mask) | IDL `mkpersist.pro`; Python `apred/cal/persistence.py:build_persist` (matches IDL: 3 of 12.6M pixels differ, `pyidl_makecal_REPORT.md`) | `r = zap(dark/flat, 11×11)` from **one** dark taken right after **one** flat. Severity 1/2/4 for r > t, t/2, t/4, with t = 0.03 | all 3 chips, every exposure type, as PERSIST_HIGH/MED/LOW pixel bits (`ap3dproc.pro:1582`, `ap3d.py:1011`). Static: one map per detector era |
| `apPersistModel-[bc]-57184` (model) | **no code in the repo.** `makecal.pro:419` calls `MKPERSISTMODEL`, which does not exist; the Python `makecal` says so (`cal/makecal.py:817`). Made by D. Nguyen in 2015 | 15 HDUs: mask + per-pixel coefficients of a double exponential whose amplitudes depend on fluence | APO chip c, OBJECT frames, MJD 55600–56860 only |
| `apHist-[abc]-<mjd>` | `makehist` → `legacy/mjdcube.py` | one CDS image per exposure of the night (dark-subtracted if `darkid` is given), with the headers | input history for the model |

Master cal file (`data/cal/apogee-n.par:98-104`, the same in the DR17 and 1.6 checkouts):
```
persist      55600 56860 04680019 4680019 4680018 0.03
persist      56861 99999 13400061 13400061 13400060 0.03
persistmodel 55600 56860 57184
persistmodel 56861 99999 0
```
`apogee-s.par` has no `persist` and no `persistmodel` rows, only commented lines. There was a persistence test on 2017-04-28 (MJD 57871), which was never turned into a product.

### 2.2 The 2015 model (`pro/apogeereduce/persist/`)

Per pixel, with t in reads (10.6 s each):
- cumulative persistence after one stimulus with fluence F: P(t) = c0 + c1·e^(c2·t) + c3·e^(c4·t);
- c0, c1 and c3 are functions of F of the form a + b·e^(cF)·F^d; the timescales c2 and c4 are constants per pixel (`apcalcpersist_coeffs.pro`).

`appersistmodel.pro` then does the following:
1. Reads the night's apHist and finds, within the 3 h before the target, the **last OBJECT from a different plate**, the **last DOMEFLAT** and the last DARK after them.
2. Predicts the persistence charge during the target exposure as P(t_end) − P(t_start) for each of the two stimuli.
3. With `/correction` (which ap3d never sets), fits scale factors to the pre-dark, giving model = a·P_obj + b·P_dome + c.
4. Subtracts the sum from the 2D image after the ramp fit (`ap3dproc.pro:2147`), adds it to the Poisson variance, and writes it to the ap2D `PERSIST CORRECTION` HDU 4.

So the two stimuli are **assumed to add**. Earlier exposures, quartz flats and arcs, and the traps already filled by an earlier stimulus are all ignored.

Holtzman et al. 2018 (§III.1) adds context:
- DR13 applied the model to chips b and c, scaled by the two short pre-darks before each sequence.
- The correction was computed without subtracting the true dark current first, so it over-subtracted the green chip's high-dark regions.
- The green correction was therefore turned off in DR14. This is the commented-out condition at `ap3d.pro:426`.

### 2.3 Python

- `ap3d.py` applies the mask.
- `ap3d.py` accepts a `persistence_model` image (`:1159`), but nothing passes one in.
- No Python code computes a model.

### 2.4 Downstream: flags and weights only

| Where | What |
|---|---|
| visit output (`visit/output.py:604`, `apvisit_output.pro:552`) | STARFLAG PERSIST_HIGH/MED/LOW if > 20% of a fiber's pixels carry the bit. PERSIST_JUMP_POS/NEG if median(blue) > 1.5 or < 0.667 × median(green) × (1.55/1.62)^-4. With JUMP_POS, Python marks all persistence pixels BADPIX. IDL never did this, because of an operator-precedence bug; Python keeps the difference on purpose |
| visit combine (`rv.py:958`, `apvisitcomb.pro:609`) | errors ×√5 / √4 / √3 for HIGH / MED / LOW; visits with a PERSIST star flag are left out of the average continuum if unflagged visits exist |
| sky subtraction (`apskysub.pro:255`, `:768`) | counts persistence fibers; the "superpersistence" lines in chip c are dropped for sky fibers > 200 |
| wavelength and dither shift (`wave.py:2244`, `visit/shift.py:315,452`, `apdithershift.pro:262`, `ap1dwavecal.pro:305`) | lines in chip c, fibers > 200 dropped. Some of this applies only before MJD 56860, some always: `shift.py:449` is unconditional |

### 2.5 Which chips, fibers and stimuli

**APO before 2014-07** (Nidever 2015 §IV.8; Wilson 2019 §V.4.6):
- "superpersistence" over the top ~1/3 of the blue detector (fibers ≳ 200) and the perimeter of the green detector;
- 10–20% of the stimulus is still there at 1800 s, against ~60 ADU after a 25k-ADU stimulus in normal regions;
- timescales ~120 s and ~1700 s;
- the stimulus was dominated by the dome flat before each plate; stars matter for faint targets after bright ones (parity at ΔH ≈ 0).

**APO after 2014-07:** the blue detector was replaced with one with "normal" persistence. The **green detector, with its high-persistence perimeter, is still in use**, and `apPersist-13400061` still flags pixels on all chips. *How much it flags per chip and fiber is not yet measured* (section 8, question 2).

**LCO:** no mask or model; nothing measured in the pipeline.

**From the user (2026-12-26):**
- **Today:** at APO the persistence is mostly on the **green chip (b)**: a "thumbprint" pattern plus its periphery. The other chips and LCO show little.
- **Historically:** the main target has always been the **old APO blue chip's superpersistence** (about 1/3 of chip c, MJD ≤ 56860). It was so bad that for a long time the region was simply masked.

So there are two targets:
1. **Old chip c, MJD ≤ 56860**, i.e. APOGEE-1 data. The 2015 model is applied there today; the region is strongly saturated, which is the regime where additivity is most doubtful.
2. **Chip b's thumbprint and periphery**, for all APO data (the same detector since 2011). Its correction was turned off in DR14 because of the dark-current problem.

The persistence-test nights (section 6) are on exactly these two detectors.

**Stimuli in the SDSS-V/FPS era:** the code does not say. The possible stimuli are quartz and dome flats, arcs, the FPI (continuous in science frames, in its own fibers), and bright stars in the same fiber of the previous configuration. The fiber-to-row mapping is fixed, so star persistence lands on the next star in the same fiber.

### 2.6 Interactions

- **Ramp fit:** the UTR slope is an unweighted least-squares fit times (n−1) (`ap3d.py:810-883`). A decaying persistence signal is curved, so it biases the slope, which is not the same as its integral. CR detection runs on read differences, so it sees the decaying term too.
- **Linearity:** off by decision. Persistence charge sits in the same well, so a model calibrated now absorbs some nonlinearity, and its coefficients must be refit if linearity correction is ever turned on.
- **Dark current:** the DR13 failure (section 2.2) shows that the model must be fit to dark-subtracted data, or fit the dark jointly.

## 3. Literature

| Source | Model | History handling |
|---|---|---|
| Smith et al. 2008 (SPIE 7021) | traps in the volume uncovered as the depletion region shrinks with signal; they fill while uncovered and release after reset | physical picture: the *signal level reached* (depletion depth) decides which traps fill, not the total photon count |
| Tulloch & George 2019 (JATIS 5, 036004; arXiv:1908.06469) | 5 trap bins, τ = 1–10⁴ s; trapping ∝ charge present, detrapping ∝ filled traps; one IIR filter per bin per frame | arbitrary histories, by linear superposition; saturates above full well |
| WFC3/IR (Long et al. 2012, 2015; WFC3 ISR 2015-15) | "A-γ" power law in time; A and γ depend on fluence and exposure time | runs in production; looks back 16 h (extended to 96 h in later work); removes ~90% |
| JWST pipeline (current) | no correction: it flags the pixels after a saturated group for a set time, carried across exposures in a file | flag only |

Two things to take from this. First, superposition holds in the regime where few traps are filled and the signal stays below full well; dome and quartz flats are near or above full well, which is exactly where APOGEE's stimuli sit. Second, nobody publishes a test with a two-level stimulus (bright then faint, or faint then bright). That is the experiment that answers the question.

## 4. Options

| | Model | Where | Pros | Cons |
|---|---|---|---|---|
| **A** | flags only, but **dynamic**: predict the persistence level for each exposure and set the PERSIST bits from it, instead of from the static 2014 map | ap3d mask | cheap, robust, needs no exact model, and works at LCO once calibrated | removes nothing; downstream still only down-weights |
| **B** | revive the 2015 model and sum it over **all** earlier exposures in a window (WFC3-like), scaled per exposure by pre-darks and unlit or sky fibers | 2D, after the ramp fit | close to existing code and data | superposition is known to fail near full well; no answer to the history question |
| **C** | **trap-occupancy state model**: per pixel (or per region and level), K trap families with fixed τ_k. While illuminated, occupancy relaxes toward an equilibrium set by the signal level S(t), with capture time τ_c. After reset, occupancy decays with τ_k and the released charge adds to the reads. The state carries across exposures | 3D, per read, **before** the ramp fit | one model for any history. Linear limit (τ_c ≫ exposure) gives B, and a single stimulus gives the 2015 double exponential. The "max-like" limit (fast capture) gives "a fainter exposure does not refill deep traps". Which limit holds is a fit parameter we can measure | needs an exposure-history service and calibration sequences, and per-pixel fits are expensive |
| **D** | empirical 1D correction per fiber: scale a persistence template (from the predicted 2D model or the preceding flat) to unlit, sky and inter-order pixels | after extraction | fits every exposure's actual amplitude, which takes up model error | sky fibers do not see star-on-star persistence; it needs a template anyway |

**Draft recommendation:** C, with D as the per-exposure check and A as the fallback for pixels the model cannot fit.
- C is the only option that answers the question you raised, and the linear B is just a special case of its parameters, so we lose nothing by building it.
- Correcting in 3D before the ramp fit removes the slope bias and the effect on CR detection (section 2.6).
- The input C needs per earlier exposure is small: its rate, saturation read and timing. That comes from the ap2D and the DB, not from a new apHist cube.

## 5. Design: old APO chip c (MJD ≤ 56860) first

Target chosen 2026-12-26. Option C, built so that it can also be fit to chip b.

### 5.1 Can we map the traps with the data we have?

**Largely yes, for an effective model; no for a full physical map.**
- A full 3D trap map, with each trap's depth in the diode, needs the detector bias to be changed between tests, which moves the edge of the depletion region. Anderson et al. 2014 did exactly that. We have no such data.
- What we need is the **effective** model: per pixel, how much charge comes back, on which timescales, as a function of how full the well got, and how that changes when a new exposure arrives while traps are still full. The archive holds a remarkably complete set of test sequences for this on the old detectors (2011–2012). All the raw data is public in DR17 (`data.sdss.org/sas/dr17/apogee/spectro/data/<mjd>/`).
- The exposure lists below come from reading the headers on 2026-12-26. Every exposure is chip-wide: INTERNALFLAT is the internal LED, which lights every pixel, not just the fiber traces. 1 read = 10.6 s.

| MJD | Sequence | Constrains |
|---|---|---|
| 56038 | internal flats of 10, 10, 30, 30, 60 and 60 reads, **each followed by a 180-read dark (32 min)** | single-stimulus decay from 10 s to 1900 s, read by read, at 3 fluences. Wilson 2019: 60 reads ≈ 175% of full well in the superpersistence region, so 10/30/60 reads span below to above full well |
| 56040 | 20-read flat → **4 × 180-read darks (2.1 h of continuous decay)**; then a **60-read flat → 10-read dark → 20-read flat → 180-read dark**; then a 4.9 h gap → darks | the long-τ tail (to ~10⁴ s), and a **fainter stimulus 2 min after a brighter one**, which is your two-stimulus case directly |
| 56030 | **trains of 10 × 30-read flats** (5 min cadence), separated by 10, 5, 2 and 10 × 30-read darks (53, 27, 11 and 53 min) | build-up under repeated stimuli (do they add or saturate?) and recovery after gaps of different lengths |
| 56037 | **20 × 60-read flats back to back (3.4 h)** → a 60-read dark, then a 4.4 h gap → 10-read darks | soak to equilibrium (are the traps full?), and the slowest decay |
| 55802, 55815, 55834, 56041 (and the other nights' cal blocks) | dome flat (5 reads) → darks of 10, 10, 60, 60 and 60 reads; quartz flats ×3 → arcs → darks | the stimuli that actually occur in survey operations: the 5-read dome flat and the 10-read quartz flat |
| every APOGEE-1 science night | dome flat → 47-read OBJECTs, with sky fibers in rows > 200 | held-out validation (section 7) |

**Data volume:**
- chips b and c for those 8 nights total **119 GB**: 56030 28 GB, 56037 20 GB, 56038 19 GB, 56040 17 GB, the other four 35 GB;
- chip c alone is about half of that;
- a 180-read dark is 0.75 GB.

**What these data cannot give us:**
- trap depth (that needs bias changes);
- timescales shorter than one read (~10 s), which are folded into the first read;
- a clean per-pixel separation of capture speed from fluence dependence. The LED rate is fixed, so fluence is varied only through duration. Some leverage comes from the spatial gradient of the LED illumination and from dome/quartz/LED having different rates, so those parameters are fit **per region**, not per pixel;
- for the slowest family, a fit that is not partly degenerate with dark current, because the dark rate must be known. The 4–5 h-later darks constrain it.

### 5.2 Model

Per pixel p, K trap families with fixed timescales τ_k on a log grid (first guess: 30, 100, 300, 1000, 3000 and 10⁴ s, refined from the data). n_k(t) is the charge held in family k.

- **While integrating** (well level S(t), known read by read from the ramp):
  `dn_k/dt = (N_k·g(S) − n_k)/τ_c`  when n_k < N_k·g(S) (capture toward the occupancy that level allows);
  `dn_k/dt = −n_k/τ_k`  otherwise (emission).
- **After reset** S = 0, so g = 0 and there is only emission.
- **Persistence signal** = Σ n_k/τ_k, added to every read while the pixel integrates.
- **Parameters:**
  - N_k, per pixel: the trap density of each family;
  - g(S), per region: a monotonic curve with g(0) = 0 that flattens near and above full well, with a few knots;
  - τ_c, per region: the capture time.

**Limits it contains:**
- One stimulus followed by darks gives a sum of exponentials, the 2015 model.
- Slow capture (τ_c ≫ exposure) gives Tulloch & George's linear model, **where stimuli add**.
- Fast capture (τ_c → 0) gives n_k = max(n_k, N_k·g(S)). Here a fainter exposure cannot refill deeper traps, and those keep emitting, so **stimuli do not add**.

**The data decide which limit applies:** 56030's trains and 56040's bright→faint pair separate them. This answers the question the 2015 work left open.

**Fitting:**
- With τ_k, g and τ_c fixed, the signal is linear in N_k. So the per-pixel fit is a non-negative least-squares fit over all the read differences of all the darks, cheap and vectorized over 4M pixels.
- g and τ_c are then fit by an outer loop on region-binned data.

### 5.3 Pipeline

- **Where:** in ap3d, on the reads **before the ramp fit**. The predicted persistence charge is subtracted from each read, so the slope is not biased by a curved signal and CR detection does not see the decaying term. This is the `3d` step of `ap2d-stage.md`: still per exposure, but it needs the state from earlier exposures.
- **History (agreed 2026-12-27: a nightly calibration step, run before ap3d).**
  - **Step 1, `apHist-<chip>-<mjd>`:** one per chip and night, built after the master cals (dark, BPM, `apPersistTrap`) exist and before any exposure goes through ap3d. Per lit exposure it holds the rate image (float32, compressed), the saturation read (uint8), and the start time, NREAD and read time; darks need only their times. It comes from the average read difference stored in the raw .apz files, minus the dark (no reference correction or ramp fit; section 7.2 item 14). Estimated size, about 60 lit exposures × ~6–8 MB compressed: ~0.4–0.5 GB per chip per night.
  - **Step 2, trap-state snapshots:** in the same step, one pass forward through the night simulates the traps (θ and N_k from `apPersistTrap`). Before each exposure it writes what ap3d needs: the emission amplitude of each lifetime family, A_k = Σ_pop N_k f_k (7 families, float16), only for the pixels that `apPersistTrap` covers. ap3d then predicts the charge added up to read j of that exposure as Σ_k A_k q_k(1 − q_k^(j−1)) (read 1 is one read time after the reset, as in the prototype fits) and subtracts it before the ramp fit. Light captured during the exposure itself (stars in science frames) is a second-order term that ap3d can add from its own reads.
  - **File names (agreed 2026-12-27).** The trap calibration reuses the old IDL name `apPersistModel-<chip>-<mjd>.fits` in `cal/<instrument>/persist/` (already in the sdss tree, and the plans already carry `persistmodelid`); its header has PMODEL = 'TRAP'. `apHist-<chip>-<mjd>.fits` keeps its tree entry. `apTrapState` is not in the tree yet: `apload` builds its name from a local template until a tree entry is added (a tree change for the user to push). Layouts: `datamodel/layouts.py` (PersistModel, Hist, TrapState); the rate and amplitude images are tile-compressed (RICE, quantized to 0.1 and 0.01 ADU).
  - **Snapshot file: one per exposure, `apTrapState-<chip>-<num>.fits`** (name agreed 2026-12-27). It goes in the exposures directory, `$APOGEE_REDUX/<apred>/exposures/<instrument>/<mjd>/`, beside `apHist-<chip>-<mjd>.fits` and the ap2D files (LCO: `asTrapState`, following the `as` prefix). This suits the per-exposure, parallel ap3d runs better than one big nightly cube. Size: 7 × 2 bytes per covered pixel. Chip b covers ~50% of the chip: ~29 MB raw, ~10–15 MB compressed, ~1 GB per night for ~80 exposures. Old chip c's region is ~25% of the chip, so about half that. Chips a and c today need none (flags only). Writing snapshots only where the predicted persistence is significant (not for darks long after any light), or keeping 4 families instead of 7, cuts this further.
  - **Ends of nights:** the step also writes the state at the end of the night, which seeds the next night (traps still emit 4–5 h later). Without it a night starts from zero, which is close enough after a long day except for the slowest family.
  - **Cost:** one serial pass per chip and night, about the same as reducing the night's reads once. Computing the state inside ap3d instead would repeat the pass for every exposure (O(N²) over the night).
  - **Code to add:** the 'Hist' file type (and the new snapshot type) is not defined in Python `apload`/`apogee_filename`, so the tree paths need adding. A new `apred/cal/history.py` replaces `legacy/mjdcube.py`, and `bin/makehist` gets fixed or replaced. This replaces the `PERSIST_STATE` HDU in the ap2D proposed earlier: chaining state from ap2D to ap2D would force the night to be reduced in order.
- **Nightly history file (apHist), revised.**
  - **What exists:** IDL `ap3d.pro:156-172` ran `makehist` before reducing any exposure of a night that had a persistence model (MJD 55600–56860). `makehist.pro` spawns `bin/makehist`, which calls `mjdcube()`. That writes `apHist-{a,b,c}-<mjd>.fits`: one HDU per exposure, last read minus read 2, minus the same reads of the dark. `appersistmodel.pro` reads the previous object, dome flat and pre-dark from it.
  - **In Python** the builder survives only as `apred/legacy/mjdcube.py`, with wrappers in `apred/calplots.py:275` and `apred/cal/makehist.py` (its docstring wrongly says "dark-current histograms"). Nothing in the pipeline calls them, and `ap3d.py` never reads an apHist. `bin/makehist` still imports `apogee.apred.mjdcube`, which no longer exists, so the command fails on import.
  - **The approach is right for per-exposure processing:** each exposure can look back at the night without the night being reduced in order. It becomes the main history input, not only the fallback.
  - **What the trap model needs that the old file lacks:**
    1. Rebuild the reads in a wider integer type. `mjdcube` uses `np.add(..., dtype=np.int16)`, which looks like it can overflow above 32767 ADU, i.e. in the bright pixels that cause persistence (not tested).
    2. Store per exposure the rate image (or the fluence before saturation), the read at which each pixel saturated, the start time, NREAD and the read time. Last minus read 2 stops growing at saturation and undercounts the light.
    3. Float32 and compressed; images only for lit exposures (darks need only their times). The old float64 file is ~2.5 GB per chip for an 80-exposure night.
    4. Carry the end of the previous night (or its final trap state), since traps are still emitting 4–5 h after a stimulus.
    5. Optionally, the trap state at the start of each exposure, computed once when the file is built, so that ap3d needs one snapshot plus its own reads and exposures can still be reduced in any order.
- **New master cal `apPersistTrap-c-<id>`:** τ_k, N_k maps, g knots and τ_c by region, plus a validity mask for pixels the model cannot fit, which keep the static PERSIST_* flags.
- **Error and mask:**
  - The ap2D `PERSIST` HDU holds the subtracted model.
  - Its uncertainty, from the fit covariance plus a fractional model error measured in validation, is added to the variance.
  - The PERSIST_HIGH/MED/LOW pixel bits become **per-exposure** levels of *residual* uncertainty, not a static map.
  - The √3–√5 inflation in the visit combine is then dropped for corrected pixels.
- **Linearity:** off by decision. The fit absorbs whatever nonlinearity there is, so the N_k maps must be refit if linearity correction is ever turned on.

## 6. Calibration data

- **Old chip c:** existing data only (section 5.1); nothing new is needed.
- **Chip b, the same detector today:** the same test nights cover it. Whether its parameters have drifted since 2012 would be checked against a modern dome-flat → dark sequence.
- **New-data request** (single-stimulus ladder; bright→faint and faint→bright pairs): only if the chip b fit needs it, or for LCO.

## 7. Validation

1. **Internal:** leave one sequence out. For example, fit 56038 and 56040's single stimuli, then predict 56030's trains and 56040's bright→faint pair. Compare the residual against both limits (stimuli add, stimuli do not add).
2. **Operational:** the dome flat → dark sequences on 55802/55815/55834/56041, not used in the fit.
3. **Science:**
   - residual counts in sky fibers (rows > 200) through APOGEE-1 visits, which is Nidever 2015 Fig. 7 redone with and without the correction;
   - the blue/green continuum-jump statistic that PERSIST_JUMP_POS uses;
   - for repeat-visit faint stars in fibers > 200, RV and abundance residuals against predicted persistence fraction, before and after.
4. **Against today:** the 2015 apPersistModel-57184 on the same exposures.

### 7.1 First prototype step (approved and run 2026-12-26; results in 7.2)

1. Copy chips b and c for 56038, 56040 and 56030 (64 GB) from public DR17 SAS to the Tempest group directory (2.9 TB free on 12-08), at ~160 MB/s, so ~7 min. Also copy the era's DR17 apDark and apBPM.
2. With a script that uses `ap3d.py`'s functions, compute per-read increment images for chip c (reference correction and dark subtraction; no linearity, no ramp fit).
3. Plot the decay curves for the superpersistence region and a normal region, binned 16×16.
4. Fit the τ spectrum and g(S) on binned data from 56038 and 56040's single stimuli. Then predict 56030 and 56040's bright→faint pair under both limits, which is **the additivity answer**.
- **Compute:** Tempest `unsafe` partition (account `group-davidnidever`, preemptible, so jobs are restartable), roughly **2–4 node-hours** in total. Nothing at Utah, nothing written to `APOGEE_REDUX`.
- **Output:** plots and a short note in the shared notes folder. No pipeline code yet.

### 7.2 Prototype results (2026-12-26, chip c, superpersistence region, 8×8 bins)

Scripts are in `prototypes/persistence/`; data and results are on Tempest in `/home/group/davidnidever/apogee_tempest/persist/`. The full note is `persistence-prototype.md` in the shared notes folder. Every figure below is a median over superpersistence bins of the charge in a dark's increments 3..nread, in ADU.

1. **Fluence saturates.** In the 32-min dark after each 56038 flat: the 10-read flat (2.3k ADU) gives 243 and 342; the 30-read flat (8.1k) gives 689 and 756; the 60-read flat (17.5k) gives 729 and 744.
2. **Long tail.** After a lone 20-read flat, 2.1 h of darks still collect 84 ADU in their last 32 min, about 0.05 ADU/s.
3. **Stimuli do not simply add.** We checked the 2015 apPersistModel-57184, summed over the previous 3 h of lit exposures:
   - It is good for one stimulus (243 vs 235).
   - It is close for two (56040's bright→faint pair: measured 866, model 915).
   - It is 1.8–2.4× too high after trains of 10 flats, and 4–5× too high late in their recovery. After every 56030 train the first dark is **345 ± 10 ADU, whatever the gap before the train**.
4. **Trap-state model.** We fit 56038 and 56040 jointly with τ_k = 30…3×10⁴ s, then predicted 56030 with N_k held fixed. Per-exposure sums, rms over 39 darks:

   | variant | what it means | first dark after a train (data 335–345) | late train recovery (data 49–52) | rms |
   |---|---|---|---|---|
   | fast | traps fill at once to g(S); saturating | 255 | 41 | 40 |
   | slow | capture ∝ exposure, additive | 408–416 | 38–39 | 35 |
   | **two** | fast saturating (S0 4.2k, p 1.9) plus slow additive (S0 1.2k) | **349–355** | 39–40 | **14** |

   **The additivity answer:** persistence is a mix. One part saturates and is refreshed (not added) by each new bright exposure. The other part keeps accumulating over a train of exposures. A single population cannot fit both 56038's fluence saturation and 56030's trains.

   **How robust is it?** We refit with the previous nights' exposures included in the history (56037 before 56038, 56039 before 56040; `results/fit6_c`). The rms of the per-exposure sums:

   | fit | fit nights: fast / slow / two | 56030 predicted: fast / slow / two |
   |---|---|---|
   | fit5 (no previous-night history) | 58 / 58 / **48** | 41 / 37 / **14** |
   | fit6 (with previous-night history) | 47 / 64 / **38** | 35 / **18** / 24 |

   The fast-only (saturating, non-additive) model is never best. The split between the saturating and additive parts is not well constrained yet: in fit6 the fast population's g(S) became a step (p ≈ 11). **The robust statement: a large additive part is needed; pure "refresh to a fluence-set level" is ruled out.**
5. **Not yet explained.**
   - The lone 20-read flat on 56040 (4.9k ADU, after a quiet afternoon): every model is too high in-sample (two: 459, data 353). The same stimulus level on 56038, coming after other flats, behaves differently. Adding the previous night's history (fit6) does not fix it: the two-population model gives 272, the slow model 380. The previous night's history is ruled out as the cause; a different night state (e.g. temperature) or a history dependence that g(S) cannot represent remain. The same models also miss 56038's second 10-read flat: its dark collects 347 against 242 after the first, and they predict about 210–275 for both.
   - The slowest recovery (>1 h) is under-predicted by ~20%.
6. **Per-pixel trap amounts** (`persist_pixfit.py`, results in `results/pix_c`).
   - Method: θ from the fit6 "two" variant held fixed, N_k fit for each of the 1.05M superpersistence pixels from full-resolution dark block sums of 56037–56040. Each exposure's own per-pixel fluence is the stimulus. Run time 39 min on one core.
   - Results, as the scatter over pixels of each dark's charge (data minus model):

     | night (none in the fit) | dark | no correction | bin model | per-pixel model | noise floor |
     |---|---|---|---|---|---|
     | 56030 | first dark after each train | 80–92 | 38–46 | 25–36 | ~20 |
     | 56041 (dome-flat era) | dark after 3 internal flats | 93 | 40 | 24 | ~20 |
     | 56041 | 10-read darks after the dome flat | 19–21 | 15–16 | 14.5–15 | ~13.5 |
     | 55802 (quartz flats, Sept 2011) | 180-read darks after 5/15/50-read quartz | 313–693 | 249–375 | 280–377 | ~25 |

   - **The quartz flats fail, and show why.** Their persistence sits on the fibre traces (~3200 ADU summed over the night's darks) and is ~0 between traces. The model predicts ~1450 on the traces and ~350 between them: the pixels between traces received 90–1200 ADU, and the model's slow population fills even at that level (S0 ≈ 780, p ≈ 1).
   - So g(S) needs a threshold of at least ~1k ADU, consistent with Smith 2008's picture that traps are uncovered only as the depletion region shrinks. The internal flats light every pixel to the same level, so they cannot constrain the shape of g(S). Quartz and dome flats sweep a range of fluence across each trace profile, which can.
   - **Fit bug found.** p ≈ 1.000 was partly an artifact: Nelder-Mead's first simplex steps a zero log p by only 0.00025, so p was effectively frozen in the slow population of every "two" fit (fits 4–6). Fixed. The fit7 bin fit, with p free and previous-night history, gives the same ranking as fit6. The rms of the per-exposure sums:

     | | free | fast | slow | two |
     |---|---|---|---|---|
     | fit nights | 37 | 47 | 64 | **35** |
     | 56030 | 25 | 35 | **18** | 22 |

   - **θ searched at pixel level, with the 55802 quartz flats in the fit** (`results/psearch_c`, 1049 pixels, 4–11 min per variant):

     | variant | θ found | summed residual |
     |---|---|---|
     | free | τ_c 330 s, S0 1.4k, p 1.8 | 1.195e8 |
     | two | fast S0 4.4k, p 2.2, plus slow S0 220, p 2.1 | 1.230e8 |
     | fast | | 1.264e8 |
     | slow | | 1.381e8 |

   - **Full per-pixel fits with those θ** (`results/pix2_c_{two,free}`). The fit uses 55802 and 56037–56040; every night below is held out. Scatter over pixels for each dark, no correction → per-pixel "two" model:

     | night | dark | data | "two" model | scatter: none → "two" |
     |---|---|---|---|---|
     | **55834** (held-out quartz, Oct 2011) | first dark, 25 min after | 53 | 38 | 76 → 31 |
     | 55834 | darks at 35–75 min | 30–46 | 5–18 | 41–61 → 23–25 |
     | 56030 | first dark after each train | 358–369 | 328–344 | 84–92 → 26–28 |
     | 56041 | after the quartz flats and arcs | 41 | 34 | 55 → 20 |
     | 56041 | after 3 internal flats | 371 | 324 | 94 → 30 |
     | 56041 | 10-read dark after the dome flat | 12 | 10 | 21 → 16 |

     "free" scatters about as much, but its levels are worse (the 56041 dome-flat dark: 4 against 12 measured). **"two" at per-pixel resolution is the working model.** Across the fibre traces of 55834 it reproduces the trace pattern; peaks are ~20% low.
   - **What is left:**
     - first darks are under-predicted by ~10%;
     - darks more than ~30 min after a stimulus are under-predicted when the history before the first exposure is unknown (55834 is morning cals; the night before is not loaded);
     - 56040's lone flat is over-predicted;
     - the quartz failure seen when 55802 was held out may be partly a change in the detector over time (Sept 2011 vs April 2012). Tested in item 8: it is not (the traps are stable to ~5–10%).
7. **Chip b first look** (`results/decay_b_*`). The flagged-high pixels (3% of the chip) decay from ~1 ADU/s at 50 s to ~0.1 ADU/s at 1000 s, about a third of chip c's superpersistence. The 4.7k and 9.8k ADU flats give the same curve, so chip b saturates at lower fluence.
8. **Persistence over time** (`persist_time.py`, `results/time_c`, figure `prototypes/persistence/figures/time_amplitude_c.png`).
   - **Data:** a header scan of every 8th night in MJD 55700–56860 (6646 chip-c exposures). Nearly every APOGEE-1 afternoon opens the same way: one 10-read quartz flat, 4 arcs, then a 60-read dark (and 10- or 60-read darks), with no earlier light that day. Some nights use 3 quartz flats and a 30-read dark. 41 nights (every third pick, MJD 55812–56828, plus 56500 with a train of 20 quartz flats), 534 files, all from public DR17.
   - **Method:** the per-pixel "two" model (θ from `psearch_c`, N_k from `pix2_c_two`, both fixed) predicts each night's darks from that night's own lit exposures. Per pixel, an offset per increment is projected out over all of the night's darks. The amplitude A = Σ D′M′ / Σ M′² is fitted over every 4th HIGH pixel in rows 1280–2048 (262k pixels).
   - **Results:**

     | sequence | nights | A (median) | trend | scatter |
     |---|---|---|---|---|
     | 1 quartz flat → arcs → 60-read dark | 34 | 0.73 | −0.03 per year | 0.05 |
     | 3 quartz flats (or 20) → arcs → 30-read dark | 7 | 1.02 | none seen | 0.06 |
     | fit nights 55802, 56037–56040 | 5 | 0.89–1.24 | | |

   - **The traps barely change over 2011–2014.** Within one kind of sequence, A is constant to ±5%, with at most a ~10% drop over three years. One trap map can serve the whole old-chip-c era. The 55802 failure when held out was not the detector changing.
   - **A lone stimulus is over-predicted by ~35%; a short train is right.** Dark length is not the cause: limited to the first 33 increments, A is still 0.75 against 1.0. This is the same effect as 56040's lone 20-read flat (A = 0.38 for its dark) and 56038's second flat collecting more than its first. In the data, the first flat after hours of rest fills fewer traps than the model says; the flats after it fill more. Two possible mechanisms are a capture rate that depends on recent history (traps "primed" by the previous stimulus) and a slow population whose capture is not simply additive. The model needs a term for it before a lone dome flat (the most common SDSS-V stimulus) is predicted to better than ~30%.
   - **Per-dark scatter:** with A fitted, the model brings the first dark after the quartz to the noise (e.g. 56252: 30 → 20 ADU rms; noise ~19).
9. **Chip b (green) in SDSS-V, first look** (`persist_bmap.py`, `results/bmap_b5`, figure `prototypes/persistence/figures/chipb_maps_sdss5.png`).
   - **Calibration routine:** a header scan of every 20th APO night in MJD 59600–61020 (3696 chip-b exposures) shows the same blocks every night.
     - Evening: 60-read dark → 10-read quartz → 4 arcs → 60-read dark.
     - During the night: 3 × 5-read dome flats per field, then 35–46-read science exposures.
     - Morning: 3 × 60-read darks (10–40 min after the last dome flat) → 3 quartz flats → 4 arcs → 30-read dark → 3 × 30-read internal flats → 30-read dark.
   - **Data:** 10 nights, MJD 59620–60840 (one dark-calibration era, `39860002`), each with its evening and morning blocks plus the lit exposures of the 3 h before the morning block (428 files, sdsswork).
     - Per dark, the per-pixel charge has the per-amplifier median of unflagged pixels removed.
   - **Results.** Median charge per region of `apPersist-b-13400061` (HIGH 0.4% of the chip, MED 19%, LOW 17%):

     | dark | HIGH | MED | LOW | unflagged, 90th percentile |
     |---|---|---|---|---|
     | 30-read dark after 3 internal flats (~24k ADU each) | 315–330 | 213–222 | 144–149 | 185 |
     | 30-read dark after 3 quartz flats and arcs | 3–9 | 1–4 | 2–4 | 27 (noise) |
     | first morning 60-read dark, 2–20 min after the last dome flat | 13–25 | 7–13 | 5–10 | 40 (noise) |
     | same, 41 min after (60300) | 2.5 | 2.7 | 2.5 | 39 |
     | evening 60-read dark after the quartz, minus the one before | 4–16 | 2–9 | 2–6 | 49 (noise) |

   - **Stable over 2022–2025.** After the internal flats, MED and LOW repeat to ±2% on all 10 nights; HIGH rises ~5% over the three years.
   - **The map is a property of the detector, not of the light.** After the internal flats the map shows:
     - a "thumbprint": a teardrop at about x 500–1050, y 1350–2000, at 300–400 ADU, about 1.5–2.5% of the flat level;
     - the periphery, strongest at upper left;
     - a deep low-persistence lobe at bottom center.

     The internal flat is brightest at bottom center, and persistence divided by flat level looks the same as persistence alone.
   - **The current mask does not follow the data.** Of the pixels with > 100 ADU after the internal flats (40% of the chip), 30% are unflagged; of those > 200 ADU (21% of the chip), 25% are unflagged. The mask's HIGH patch (left edge, y ≈ 1100–1300) is not the thumbprint.
   - **Size in science operations:** the 5-read dome flats leave ~10–25 ADU per 60 reads in the thumbprint 10 min later, and ~3 ADU after 40 min. A pipeline correction for chip b can be one data-derived map (scaled per stimulus by the trap model) in place of the three-level mask.
10. **All chips, SDSS-V: an initial check** (`persist_bmap.py`; `results/bmap_{a,c}5`, `results/bmap_lco_{a,b,c}`; figures `chips_ac_maps_sdss5.png`, `allchips_quartz_dome_sdss5.png`, `lco_maps_sdss5.png`).
    - **Data:** APO chips a and c for 3 of the chip-b nights (59740, 60300, 60840). LCO chips a, b and c for 3 nights (60150, 60450, 60900), which run the same morning block. The LCO darks are `22620001`. LCO has no apPersist file, so an all-zero mask is used.
    - **Measure:** to remove any dark-current residual, the dark right after the 3 internal flats minus the dark just before them. Values are ADU in a 30-read dark, with the per-amplifier median removed. The operational stimuli use 8×8-binned medians:
      - quartz: the evening 60-read dark after the quartz minus the one before;
      - dome flat: the first morning 60-read dark (~10 min after the last dome flat) minus the third (~40 min after).

      | chip | internal flat level | after internal flats: percentiles 50 / 90 / 99 | > 50 ADU | quartz, 8×8 bins: 50 / 90 / 99 | dome flat, 8×8 bins: 50 / 90 / 99 |
      |---|---|---|---|---|---|
      | APO a | 7.9k | 0.1 / 34 / 91 | 4% | 0.0 / 12 / 23 | 0.0 / 13 / 24 |
      | APO b | 23.7k | 56 / 263 / 401 | 50% | 1.7 / 10 / 18 | 3.4 / 13 / 23 |
      | APO c | 14.0k | 0.2 / 43 / 93 | 7% | 0.2 / 12 / 20 | 0.5 / 13 / 23 |
      | LCO a | 23 (LED barely lit) | (no stimulus) | | 0.1 / 5 / 10 | 0.5 / 11 / 25 |
      | LCO b | 24 | (no stimulus) | | 0.2 / 6 / 10 | 1.2 / 12 / 21 |
      | LCO c | 21 | (no stimulus) | | 0.4 / 6 / 10 | 1.6 / 13 / 23 |

      The 90th and 99th percentiles of the binned quartz and dome-flat differences are mostly row-correlated noise (horizontal banding). Only APO b shows a spatial persistence pattern there.
    - **APO a:** persistence is localized.
      - A bright column at the amplifier 2/3 boundary (x ≈ 1024) reaches ~100 ADU after the internal flats (1–2% of the flat) and is visible after the dome flats.
      - A weaker area on amplifier 4 and at the left edge.
      - The apPersist-a mask flags none of this (0.2% LOW).
    - **APO c (the 2014 replacement detector):** persistence is localized.
      - A sharp-edged rectangle at x ≈ 1350–2000, y ≈ 1550–1850 holds ~45 ADU after the internal flats (0.3% of the flat), with nothing in the dark before.
      - The left edge (the mask's MED strip) holds 50–130 ADU.
      - Elsewhere it is near zero. Of the pixels > 60 ADU, 88% are unflagged.
    - **LCO:** the internal flats are barely lit, so the strong test is not possible. After the quartz and dome flats, no chip shows persistence above a few ADU; LCO b has a faint structure, at the noise level.
    - **Verdict:** only APO chip b needs a real correction. APO a and c need only their localized features flagged: chip a's column x ≈ 1020–1030, chip c's rectangle and left edge. Their persistence is ~5–10× weaker than chip b's, which puts it below the noise after a dome flat. Each could later be built into its own data-derived map. LCO needs nothing now; a strong-stimulus check (dome flat → dark) would settle LCO b.
11. **Chip b per-pixel trap model** (`persist_pixfit.py --rows 0,2048 --select ... --cmmask ...`; `results/psearch_b`, `results/pix_b_{free,two}`).
    - **Setup:**
      - pixels: those with > 30 ADU in the dark after the internal flats; θ is searched on 2115 of them and N_k fitted on every 8th (~290k);
      - fit nights: 59620, 59840, 60120, 60460, 60760, 60840; held out: 59740, 59980, 60300, 60620;
      - stimuli: the night's own dome flats, science exposures, quartz flats, arcs and internal flats.
      - The dark common mode comes from bins with |persistence| < 15 ADU (`cal/apNormal-b-sdss5.fits`), because chip b has no clean reference area in rows 320–1280 on amplifiers 1 and 4.
    - **Two bugs fixed on the way** (both blanked whole amplifiers on chip b):
      - the mask-based common mode found no normal bins on two amplifiers;
      - `load()` read the per-amplifier common mode from a single corner bin, which is NaN on chip b; it now takes the NaN-median over the amplifier.

      The common mode is constant within an amplifier, so the old-chip-c results are unchanged by construction unless that bin was NaN. They have not been rerun.
    - **θ:** the four variants differ by < 0.6% in summed residual. Best:
      - "two": fast S0 ≈ 190, p ≈ 1.75; slow additive S0 ≈ 1540, p ≈ 2.4;
      - "free": S0 ≈ 1200, p ≈ 2.1, τc ≈ 89 s.
    - **Held-out nights.** Median over pixels: data / model. Robust scatter over pixels: no correction → per-pixel model.

      | dark | "two" | "free" | scatter |
      |---|---|---|---|
      | 30-read dark after the 3 internal flats (4 nights) | 52–55 / 56–57 | 52–55 / 55 | 52–54 → 22–23 (noise ≈ 20) |
      | first morning 60-read dark, ~10 min after the last dome flat (3 nights) | 6–12 / 1–8 | 3–9 / 0–1 | 30–34 → 28–29 (noise ≈ 28) |
      | evening 60-read dark before the quartz (no stimulus) | 5–7 / 0 | | 28 → 28 |
      | whole night, every dark summed | | | 91–103 → 76–78 |

    - **The strong stimulus is predicted to the noise.** After the internal flats, the per-pixel model removes the thumbprint and periphery structure (2.3× less scatter), with the level right to ~5%.
    - **Dome-flat persistence is small and under-predicted.** The first morning dark holds a median of 6–12 ADU (summed over its blocks). "two" predicts 1–8 and "free" 0–1, so "two" is the better variant for operations. This is the reverse of the lone-quartz problem on chip c: a stimulus unlike those that set θ is mispredicted. Both are of order the noise in one 60-read dark.
    - **What this means for science frames:** a 5-read dome flat leaves ~10 ADU per 60 reads in the thumbprint 10 min later. That is comparable to the sky continuum of a faint star's spectrum, so it is worth correcting or flagging in the first science exposure after each field's flats. A map-based correction with a dome-flat amplitude fitted from the morning darks is the simplest robust option; the trap model adds the time dependence.
12. **Chip b dome-flat response: diagnosis** (`persist_domediag.py`, `persist_domecmp.py`; `results/domediag_b5`, `results/pix_b_two_{d,f,fn}`).
    - **Model-free, strong-persistence pixels.** P = first minus third morning 60-read dark, against the summed fluence of the dome flats just before (10 nights):

      | dome-flat fluence (ADU) | 300–1000 | 1000–2000 | 2000–4000 | 4000–8000 | 8000–16000 |
      |---|---|---|---|---|---|
      | P (ADU) | 0.8 | 1.4 | 8.0 | 28.7 | 38.2 |

      - The response is steep at 2–6k ADU and not saturated at 9k. For comparison, the internal flats (31–68k ADU) leave 207–233 ADU in the dark taken right after.
      - Pixels with < 300 ADU of dome light still hold 4–6 ADU. That is a slower component from earlier in the night, not from these dome flats.
    - **The per-pixel model misses by time since the dome flats, not by fluence.** Strong pixels with 4–8k ADU of dome light, first morning dark, data / model:

      | night | minutes after the dome flats | data / model (ADU) |
      |---|---|---|
      | 59740 | 7 | 38 / 32 |
      | 59980 | 7 | 39 / 27 |
      | 60620 | 19 | 27 / 15 |
      | 60300 | 41 | 18 / 5 |

      In the same pixels the dark after the internal flats is right to ~3%.
    - **Ruled out:**
      - θ: refitting with the dome-flat darks weighted ×5 moves it little (slow S0 1860, fast S0 280);
      - the night history: loading every exposure of the night instead of the last 3 h changes nothing (60300: 5.6 instead of 4.6);
      - the per-pixel offset: without it the low-fluence pixels go negative (−4 to −10 ADU, a real dark offset) and the miss stays (60300: 14 / 5).
    - **Also ruled out: the capture law.** Variant "twof" (a fast population plus a second one with a free capture time; search gives τc ≈ 880 s) is no better: 60300's first morning dark is 6.5 predicted against 18 measured, and the scatter is unchanged.
    - **Also ruled out: unconstrained long-lived families.** Adding 4 nights with 23 min – 3 h gaps to the fit (pix_b_two_g) changes nothing: 59760 (141 min gap) still has 20 ADU in its first morning dark against 1 predicted, and the excess falls 20 → 7 → 3 ADU over the next three darks.
    - **Best explanation so far: traps drain much more slowly while the detector is idle between exposures than while it is being read.** `persist_pixfit.py --idle r` scales the emission rate in idle gaps by r (every 64th pixel, 10 fit + 7 held-out nights). Strong pixels (dome fluence 4–8k ADU), first morning dark, data/model:

      | Night (gap) | r = 1 | r = 0.3 | r = 0.1 | r = 0.03 | r = 0 |
      |---|---|---|---|---|---|
      | 59740 (7 min) | 36/26 | 36/35 | 36/42 | 36/49 | 43/49 |
      | 60620 (19 min) | 25/13 | 26/19 | 25/26 | 25/34 | 32/43 |
      | 60220 (24 min) | 23/9 | 23/15 | 23/22 | 23/30 | 29/43 |
      | 60700 (36 min) | 16/7 | 16/12 | 16/18 | 16/26 | 22/40 |
      | 60300 (41 min) | 15/6 | 16/12 | 16/18 | 16/26 | 22/41 |
      | 59760 (141 min) | 19/1 | 19/4 | 19/8 | 19/15 | 25/41 |

      r ≈ 0.1 matches the 19–41 min gaps and the decay over the next two darks; it over-predicts the 7 min gap by ~15% and under-predicts the 141 min gap 2×, so the true behavior is between a constant slowdown and a frozen state (perhaps a slowdown that grows with idle time, or differs by family). Fully frozen (r = 0) and "drain normally for the first 2–8 min, then freeze" (`--grace`) both fit worse. The whole-night rms barely changes (69–76 for r = 0.03–1), because dome-flat persistence is a small part of it.
      - **Free idle law tested (2026-12-27).** `--idle r --idle-alpha α`: effective drain time min(gap, r × 10 min × (gap/10 min)^α), grid r = 0.15, 0.25, 0.4 and α = 0, 0.25, 0.5. Score: rms over the 7 held-out nights × 3 morning darks of the median data − model in the strong dome-lit pixels; and the mean whole-night robust rms.

        | Law | Dark offset rms (ADU) | Night rms |
        |---|---|---|
        | constant r = 1 (old) | 7.5 | 72.7 |
        | constant r = 0.3 | 4.7 | 72.6 |
        | **constant r = 0.1** | **3.1** | **72.6** |
        | constant r = 0.03 | 5.5 | 72.7 |
        | α = 0.5, r = 0.25 | 3.4 | 74.3 |
        | α = 0.5, r = 0.4 | 4.2 | 73.4 |
        | α = 0.25 (best r) | 5.9 | 76.2 |
        | α = 0 (best r) | 8.2 | 76.7 |

        A constant slowdown of ~0.1 is best on both scores. The saturating laws (α < 1) keep charge from the evening cals trapped across the long gaps of the night; the fitted per-pixel offset then soaks it up (the "data" medians, which are net of that offset, move from 36 to 47 ADU), and the night rms gets worse. The apparent mismatch at 7 and 141 min with r = 0.1 is within what that offset coupling shifts, so it does not call for a different law. **Adopted for the prototype: idle drain rate 0.1 of the in-read rate.** Caveat: the dark-offset score is net of a fitted offset, so it is not fully model-independent.
      - **To check with the instrument team:** whether the detector is reset or read while idle between exposures. If the pixels sit unreset (debiased), slow draining while idle is physically expected.
      - **For the pipeline:** the apHist step must record idle intervals (they follow from the exposure start times and lengths), and the trap simulation uses the idle rate there.
    - **Earlier hypothesis (superseded above): the model's structure.** In "two" the slow population is additive: it fills in proportion to how long a pixel is lit, so a 15-read set of dome flats fills 6× less than the 90 reads of internal flats. The data say the dome flats fill the long-lived traps faster than that. Also, every fit night has ≤ 12 min between its dome flats and the morning darks, so nothing in the fit constrains the 20–40 min tail. Being tested: variant "twof" (a fast population plus a second one with a free capture time).
13. **Old chip c refit, and the first apPersistModel files** (2026-12-27; `chain_c3.sh`, `results/{psearch_c3,pix3_c,time3_c}_*`, `time/asplit.py`).
    - **Fit.** θ searched, then per-pixel N_k on all 1.04M HIGH pixels of rows 1280–2048, on the 5 persistence-test nights plus 6 single-quartz and 2 three-quartz routine nights (`time/fit_c3.txt`). Night amplitudes A (1 = model right) on all 41 routine nights, split by afternoon routine:

        | variant | θ | single-quartz A | three-quartz A | ratio | held out (single / three) |
        |---|---|---|---|---|---|
        | two (fast + additive slow) | S0 3991 / 328, τc 1 / 10⁶ s | 0.79 ± 0.06 | 1.08 ± 0.03 | 0.73 | 0.79 / 1.08 |
        | **free** (one population, slow capture) | S0 1547, p 2.0, τc 310 s | **1.15 ± 0.11** | **1.20 ± 0.03** | **0.96** | 1.15 / 1.20 |
        | twof (fast + slow capture) | S0 165 / 2174, τc 1 / 282 s | 0.86 ± 0.07 | 0.97 ± 0.07 | 0.89 | 0.86 / 0.98 |

      The lone-flat problem (item 8) is the capture rate: a population that fills over ~5 min of light, not instantly, treats a single quartz flat and a train alike. **Adopted: "free"**, the simplest model with the same response to both routines. It is ~15% low on every routine type (also the median over the test nights, 1.14); the file keeps the fit unscaled. Per dark on the held-out test night 56030, free leaves an rms of ~28 ADU where no correction leaves ~85 (the nightly summary rms there is dominated by the fitted per-pixel offset summed over the night, not by persistence).
    - **Files** (`persist_tomodel.py`, on Tempest in `models/cal/apogee-n/persist/`): **apPersistModel-c-56804** (ID = the last fit night): 1 population × 7 families × 1,027,166 pixels (pixels with N > 0), idle rate 1 (as fitted), TRAPS HDU lossless GZIP, 24.7 MB. Listed in `data/cal/apogee-n.par` for MJD 55600–56860 (it replaces the IDL-format 57184, which IDL `ap3d.pro` still expects).
    - **Check** (`persist_modelcheck.py`): the file read through the datamodel and run through `persisttrap` reproduces the prototype's dark-block predictions on 56030 and 56041 to 3×10⁻³ ADU (max model 294 ADU). This check found a timing difference, now fixed in `persisttrap.read_model`: read 1 comes one read time after the reset, so the charge released before it never reaches the ramp, P_j = Σ_k A_k q_k (1 − q_k^(j−1)). The N_k were fit with that timing.
    - **Chip b file** (`pix_b_full.sh`: the "two" model of item 11 with idle rate 0.1, on every selected pixel, 16 row bands, ~15 core-h): **apPersistModel-b-60840** (ID = the last fit night): 2 populations × 7 families × 2,283,127 pixels, 54.5 MB. Held-out rms (median over bands) matches the 1-in-64 run, e.g. 60700: none 87.7, model 68.0. The same check reproduces the prototype on 60700 and 59740 to 1×10⁻³ ADU (two row bands). The slow population's N are large (median 3.5×10⁵ ADU in the 30 s family) because its capture time is 10⁶ s: only N·f matters, and it is self-limiting (a saturated pixel holds at most ~12 + 6 ADU in the 30 s and 100 s families). Listed for MJD 59145–99999 (SDSS-V); APOGEE-2N (56861–59144) stays off until tested.
    - **Not yet done:** copying the files into a reduction's `cal/apogee-n/persist/` (they are only on Tempest).
14. **First pipeline run on a real night** (2026-12-27, Tempest; `prototypes/persistence/pipetest/`, test reductions in `persist/devtest/redux/{persiston,persistoff}`). Branch code with real sdss-access/sdss-tree, night 60700 chip b, apPersistModel-b-60840, dark/BPM 39860002.
    - **makehist** on all 93 exposures: ran without error in 49 min (1 core-equivalent; 10 GB). apHist-b-60700 is 399 MB; apTrapState files are 0.3–25 MB each. (51380002, a 3-read dark, is a corrupt raw file and failed in ap3d too.)
    - **makehist made faster** (2026-12-29). Most of the 49 min was uncompressing the cubes and reference-correcting every read. The rate now comes from the average read difference already stored in the .apz (HDU1), with read 1 taken out using HDU3 (read 1 is always corrupted at APO), and no reference-pixel correction. Checked on the whole night against rates from the full cubes (last - read 2, reference-corrected, dark-subtracted), 1 in 8 pixels: the predicted persistence in science exposures changes by 0.002 ADU on average (mean 3.90), median |difference| 0.02, 99th percentile 1.9. The dark subtraction is kept: without it hot pixels gain up to ~300 ADU of false persistence. The old code divided (last - read 2) by nread - 1, and left the fixed pattern of read 2 in the rate. `read_lit` does the same calculation as before about 3.5x faster (agrees to 2x10^-6 in the fill fractions).
    - **ap3d** on 16 exposures with the correction on and off: runs 25–30% slower with it on. Persistence removed (off − on, ADU in the ap2D flux image): median over the covered pixels 1.5–4 for science exposures and morning darks, 90th percentile of the strongly persistent pixels 11–26 (32 after the quartz flats, 101 after the internal flats).
    - **Darks: strongly persistent pixels minus uncovered pixels**:

        | dark | after | off | on |
        |---|---|---|---|
        | 08 (60 reads) | evening arcs | 1.3 | −2.8 |
        | 77 / 78 / 79 (60) | dome flats, 37–60 min | 1.4 / 0.3 / 0.4 | −4.9 / −3.9 / −2.9 |
        | 87 (30) | quartz flats + arcs | 2.0 | −1.0 |
        | 91 (30) | internal flats | 78.3 | 12.1 |

    - **The correction over-subtracts in the darks.** In the strongly persistent pixels, apDark-b-39860002 itself rises 1, 2 and 4 ADU more than the uncovered pixels by reads 10, 30 and 59 (`darkcheck.py`). The first guess was that the apDark carries persistence, so the correction removes it twice. **Item 15 shows that guess was wrong:** the excess is dark current, and the over-subtraction is the model's own.
15. **Persistence-free darks? The apDark test** (2026-12-28, Tempest; `pipetest/{darkframes,darkslow,dk60700,dkpair,stackdark}.py`, `dkchain.sh`). apDark-b-39860002 is the median of 30 100-read darks, 39860002–031, taken over 9 h on night 59548. makehist was run on 59536–59541 and 59548 to give each frame its apTrapState. The detector took no exposures from 59541 (one 3-read dark) to 59548: a 6-day gap.
    - **Code** (commit 89acc610 and later): `build_dark(persistmodelid=...)` subtracts each frame's trap-model charge before the median, exactly as ap3d does (a missing apTrapState is an error). `makecal --darkpersist` turns it on. **It is off by default**, for the reasons below. makehist now seeds from the last apHist within 14 nights (nights with no data have none). It also measures a night without dark subtraction when that night's own dark does not exist yet. And an apHist with no lit exposures (no RATE HDUs) reads back.
    - **The apDark's excess is dark current, not persistence.** Strong pixels minus uncovered, (read r − read 1), per frame: reads 10/30/60/99 are 3/8/11/18 ADU in the first frame, ~1/5/8/12 at 0.5–1.5 h, then a constant **~1/3.5/6/9 ADU from ~2 h to 9 h**. The model predicts ~0 here. The median of the 30 frames sits on that floor. The small excess that fades in the first ~2 h starts 30 min after the first exposure in six days, and the model has none of it: probably a start-up effect, not light. **So the apDark is already essentially persistence-free in these pixels.**
    - **The model's slowest family holds charge the darks do not show.** After the 6-day gap (idle drain 0.1), the trap states keep only the 3×10⁴ s family: p99 amplitude ~840 ADU. In the 1% of pixels where it predicts the most, the per-frame charge by read 99 is:

        | frame | 1 (00:00) | 2 (00:18) | 6 (01:29) | 10 (02:40) | 20 (05:37) | 30 (08:34) |
        |---|---|---|---|---|---|---|
        | measured | 9.8 | 6.4 | 6.3 | 5.0 | 4.5 | 3.8 |
        | model | 35.9 | 34.7 | 30.1 | 26.1 | 18.4 | 12.9 |

        The measured values are flat at ~4 (the dark-current floor) after ~1.5 h. Subtracting the model from these frames would make the apDark ~20 ADU too low in those pixels, so `stackdark.py on` is a test only.
    - **On 60700 the model is right after the bright flats and too high after the dome flats.** Measured (raw ramp minus the apDark, relative to the uncovered pixels) against predicted, in deciles of predicted charge: meas = a + b·pred.

        | dark | after | b | a |
        |---|---|---|---|
        | 91 (30 reads) | internal flats | 1.09 | (zero shifted: the uncovered pixels hold 74 ADU too) |
        | 87 (30) | quartz flats + arcs | 0.92 | −1.1 |
        | 08 (60) | evening arcs | 0.66 | −0.8 |
        | 77 / 78 / 79 (60/55/60) | dome flats, 1st/2nd/3rd dark | 0.58 / 0.29 / 0.22 | −1.5 / −0.5 / −0.2 |

        The difference 77 − 79 (it does not depend on the dark floor): b = 0.65, and the top 1% of pixels give 36 predicted against 18 measured. Covered pixels with no predicted charge sit 1–3 ADU below the uncovered ones.
    - **Cause: the per-pixel offset of the fits.** It is one rate per pixel, shared by all fit nights. Each night's routine cals refill a long-lived tail that looks almost the same every night, so that tail and the offset are degenerate. The fit could grow the slow families' N and cancel them with a negative offset. The pipeline has no offset, so the inflated tail is subtracted. (The prototype's 60700 first dark matched, 16 measured against 18 predicted, but that was net of the offset.)
    - **Conclusion:** persistence-free darks are not needed (the apDark is fine). The fix belongs in the model: refit without the free offset (item 16).
16. **Chip b refit without the per-pixel offset** (2026-12-28, Tempest; `persist_pixfit.py --no-offset`, `pix_b_full_noff.sh`, `pipetest/noffchain.sh`, test reduction `redux/persistnoff`; scores from `persist_noffscore.py`).
    - **Idle rate, refit on every 64th pixel, θ unchanged** (held-out nights, residual ADU per dark block; "dome darks" = the 3 darks after the dome flats):

        | fit | dome darks rms / bias | other darks rms / bias | per-pixel rms (none) |
        |---|---|---|---|
        | with offset, idle 0.1 (the current file) | 2.71 / +2.29 | 2.75 / +1.56 | 23.84 (28.38) |
        | no offset, idle 0.03 | 1.21 / −0.24 | 1.41 | 23.75 |
        | **no offset, idle 0.1** | **1.07 / +0.19** | 1.39 / +0.53 | **23.68** (28.19) |
        | no offset, idle 0.3 | 1.29 | 1.38 | 23.68 |
        | no offset, idle 1 | 1.59 | 1.40 | 23.71 |

        Dropping the offset halves the block residuals; idle 0.1 stays best.
    - **Full-chip N, θ unchanged (models_noff/apPersistModel-b-60840):** 2,265,680 pixels with charge. Through the pipeline on 60700 (meas = a + b·pred, as in item 15):

        | dark | with offset b | no offset b (a) |
        |---|---|---|
        | 08 | 0.66 | **1.04** (−1.4) |
        | 87 | 0.92 | **1.15** (−1.0) |
        | 91 | 1.09 | 1.09 |
        | 77 / 78 / 79 | 0.58 / 0.29 / 0.22 | 0.80 / 0.59 / 0.50 |
        | 77 − 79 | 0.65 | 0.74 (top 1%: 35 pred / 20 meas) |

        The darks right after bright cals are now right, but the model still decays too slowly through the three dome-flat darks. On 59548 the slow tail is still there: in the top 1% of predicted pixels, read 99 of the first frame predicts 32 against 9 measured. ap3d strong − uncovered in the darks: off 0.2–2.0, on −1.4 to −3.8 (before, −1.0 to −4.9).
    - **θ refit without the offset** (`psearch_bnoff`, 10 fit nights, idle 0.1): the fast population S0 152 → **5895** (p 1.88 → 2.08), the slow (τc 10⁶ s) S0 1825 → **136** (p 2.33 → 2.13). With the offset, the search had put the charge in the slow population, where the offset could cancel it.
    - **Full-chip N with the new θ (models_noff2/apPersistModel-b-60840; `pix_b_full_noff2.sh`, `pipetest/noff2chain.sh`, `redux/persistnoff2`):** 2,263,975 pixels, ~3.3 core-h. The pipeline reproduces the prototype to 1.5×10⁻³ ADU (max 60 ADU on 60700).

        | 60700 | with offset | no offset, old θ | **no offset, new θ** |
        |---|---|---|---|
        | b, dark 08 | 0.66 | 1.04 | **0.99** |
        | b, dark 87 | 0.92 | 1.15 | **1.10** |
        | b, dark 91 | 1.09 | 1.09 | **1.08** |
        | b, darks 77 / 78 / 79 | 0.58 / 0.29 / 0.22 | 0.80 / 0.59 / 0.50 | **1.19 / 0.87 / 0.75** |
        | b, 77 − 79 (top 1% pred/meas) | 0.65 (36/18) | 0.74 (35/20) | **1.15 (26/20)** |
        | ap3d darks strong − uncovered, on (off) | −1.0 to −4.9 | −1.4 to −3.8 | **−1.1 to +0.2** (0.9 to 2.8) |

        The prototype's own held-out scores (3 row bands) barely separate the two no-offset fits (dome-dark rms 2.2/3.3/3.2 old θ, 2.2/3.2/3.2 new θ, against 3.0/4.3/3.8 with the offset), so the pipeline darks are what decide it. **Adopted: the new-θ fit** (2026-12-28, user's OK). It is now `models/cal/apogee-n/persist/apPersistModel-b-60840.fits` on Tempest (52.7 MB, md5 fbc8f949). The with-offset file is kept beside it as `apPersistModel-b-60840.withoffset.fits`.
    - **Still left: the slow tail after a long idle gap.** On 59548 (6 days idle), the top 1% of predicted pixels at read 99: frame 1 9.8 measured / 19.5 predicted, 8 h later 4.2 / 7.5 (measured includes the ~4 ADU dark-current floor). That is half what the old fit gave, but still too high. The idle drain of 0.1 was set from gaps within a night. Over days the slowest family seems to drain faster, or the detector is reset while idle. Possible fixes: a faster idle rate for gaps longer than a few hours, or clearing the state after a gap of more than a day. Scale: the excess over the floor in frame 1 is ~5.6 against 19.5 predicted. Matching it over the 6-day gap takes an idle rate of ~0.17 instead of 0.1 (the 3×10⁴ s family, exp(−r·5.2×10⁵ s/3×10⁴ s)), so the two rules are not far apart. But the measured excess is gone in ~1.5 h, faster than that family drains even at the full rate, so the charge after a long gap may sit in faster traps than the model puts it. This is one gap on one night; more shutdown nights are needed before adding a rule. It matters for the first exposures after a shutdown, not for normal nights.
    - **Regression check of the `build_dark` change:** the 30-frame stack rebuilt with the branch code and the correction off (`stackdark.py off`, 80 GB peak, 1.7 h) equals apDark-b-39860002 exactly (max |diff| 0).
    - **Old chip c without the offset** (`chain_c3noff.sh VARIANT IDLE`, ~1 h × 8 cores each; `persist_time.py` now takes `--idle`). Night amplitudes A (1 = model right), single-quartz / three-quartz routine nights:

        | fit | θ | single A | three A |
        |---|---|---|---|
        | free, with offset (the current file) | S0 1547, τc 310 s | 1.15 ± 0.11 | 1.20 ± 0.03 |
        | free, no offset, idle 1 | S0 1400, p 2.01, τc 318 s | 1.11 ± 0.11 | 1.15 ± 0.01 |
        | free, no offset, idle 0.1 | S0 2216, p 1.94, τc 215 s | 1.16 ± 0.11 | 1.19 ± 0.05 |
        | twof, no offset, idle 1 | S0 164 / 2039, τc 1 / 308 s | 0.86 ± 0.08 | 0.97 ± 0.06 |
        | twof, no offset, idle 0.1 | S0 192 / 2634, τc 1 / 233 s | 0.91 ± 0.08 | 0.97 ± 0.09 |

        On chip c the offset was not the problem: θ barely moves and the ~15% under-prediction of "free" stays. The idle rate makes no difference there either. (persist_time still projects out a per-night offset when it measures A; that is the same for every row.) The current chip c file stays.
17. **Next steps:**
    - chip b: an idle rule for long gaps (more shutdown nights first); check APOGEE-2N (56861–59144) with it;
    - old chip c: the ~15% under-prediction is not the offset (item 16). Next: scale N by 1/A, or a pipeline-dark check like chip b's (needs APOGEE-1 raw data on Tempest);
    - chip b: measure the persistence in sky fibers of the first science exposure after each field's dome flats;
    - copying the model files into a real reduction, and the sdss tree entry for apTrapState (user's to do).

## 8. Open questions

1. ~~Which option?~~ C, old chip c first (2026-12-26).
2. ~~Where is persistence a problem?~~ Answered (section 2.5): the old chip c superpersistence, then the chip b thumbprint and periphery; little elsewhere. Still open: how large the chip b effect is in SDSS-V science frames. Section 7.2 item 9 measures it in the calibration darks: 1.5–2.5% of a bright flat in the thumbprint, and ~10–25 ADU per 60 reads 10 min after the 5-read dome flats.
3. ~~What are the bright stimuli in an FPS-era night?~~ Answered in section 7.2 item 9: 3 × 5-read dome flats per field, plus the evening and morning quartz flats, internal flats and arcs. Still open: the FPI, and bright stars carried over into the next field.
4. Is a new calibration sequence (section 6) possible at both sites? Not needed for old chip c.
7. Does the night history need to start from the previous night's state? On 56037/56040 persistence is still measurable 4–5 h after the last stimulus, so it may need to for APOGEE-1 nights that started soon after afternoon cals.
8. Are 10⁴ s families and per-pixel N_k well constrained for chip c (6 × 4M parameters), or do we need regional shapes with per-pixel scaling only?
5. Should the history window cross nights (morning cals, the previous night's last field)? τ ~ 10⁴ s implies yes for the slowest family.
6. Should the model be per pixel, or per region and level? Per pixel is 4M × (K≈4 × 3) parameters per chip.
