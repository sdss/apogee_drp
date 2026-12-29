# APOGEE sky subtraction: test bed, current method, and an LSF-corrected hybrid

Branch `skysub-lsf` (from `visit-refactor`). Code: `python/apogee_drp/apred/visit/skymodel.py`
(line model, LSF profiles, hybrid pieces), `skyeval.py` (test bed and methods), `skyeval_plots.py`.
Runs and products at Utah: `/scratch/general/nfs1/u0914350/skysub/` (`runs/`, `plots2/`).

## 1. The current method (`apred/visit/sky.py`, `suboption=1`, IDL `apskysub`)

For every fiber: take sky fibers within ±75 fiber numbers whose neighbours are fainter than H=9.5,
choose the 5 nearest on the sky, cubic-spline them onto the fiber's wavelengths and average them
(inverse variance). Split that sky into a 251-pixel median continuum plus lines, and scale the lines
by the median fiber/sky ratio at the strongest line pixels (ratios within 0.5–1.5). Subtract.

Shortcomings found:
- **Line shapes.** Sky fibers carry their own LSF; the spline resampling of undersampled lines adds
  its own error. Only partly mitigated by the ±75-fiber window.
- **Noise.** 5 sky fibers per target.
- **Line scaling.** The median ratio at peak pixels is biased by a target's own spectrum (star test
  below); the continuum is never scaled.
- **Edges of the slit.** The ±75 window runs out of nearby sky fibers near rows 250–300 (chip b
  residuals rise to 5%).
- No outlier rejection among sky fibers beyond the bright-neighbour rule.

## 2. Test bed

FPS all-sky configurations: every APOGEE fiber is unassigned and sees sky. Fields 112359/112360/
112361 (APO) and 112362/112380 (LCO), about 1,500 configurations. Used:

| frame | site, MJD | config | notes |
|---|---|---|---|
| 58190030, 58190033 | APO 61381 | 28747 | FPI 58190010, LSF 53780015 |
| 46690029 | APO 60231 (2023) | 11026 | run with LSF 53780015 |
| 58140029 | LCO 61376 | 10024384 | FPI 58140009, LSF 49060033 |

A subset of fibers is declared "sky" and all other clean fibers are targets, whose true sky is
their own spectrum. Sky layouts: the `sky_apogee` fibers of real science configurations (34–35
per config, 8 configs per site), plus random sets of 15, 35 and 70 fibers. Metrics per target and
chip: RMS residual over ±3 px windows around every line / RMS line flux (`line_frac`, the headline
number), the same in units of the noise (`line_chi`), off-line continuum residual (`cont_chi`,
`cont_frac`), per-line integrated residual. Clean targets: fibers not FPI, with valid wavelengths,
and no continuum excess (stars).

## 3. Findings on the sky

1. **Fiber throughput.** Sky-line levels differ by ±4% rms between fibers, the same in all three
   chips and not spatial → flux-calibration (throughput) error. Each target must be scaled to its own
   sky lines; nothing else fixes this.
2. **Spatial structure is weak** (on these high-latitude frames). After the throughput scale, a
   per-line plane across the field removes little (2.0→1.8% chip a, 2.4→2.1% b, none in c).
3. **LSF.** With `airglow.txt` doublets modeled as two equal lines (as in the IDL and Python LSF
   code), science-frame lines are 1.6/1.8/2.6% (a/b/c) broader than apLSF 53780015 — the same ~2%
   offset seen in the FPI study. Per-fiber deviations from apLSF (1–1.5% in width) and wavelength
   offsets (~0.016 px) are stable between exposures (correlation 0.93–0.98), so they can be
   calibrated. (An earlier "20% too narrow" result came from fitting doublets as single lines and
   is withdrawn.)
4. **Line-shape accuracy.** Line fits with the GH apLSF reach χ²/dof ≈ 4 / 6 / 15 in chips a/b/c.
   Chip c shapes are still wrong at the ~1% level.

## 4. Methods compared

- `production`: the current code (`sky.sky_subtract`).
- `empirical_*`: clipped mean of all sky fibers, or the 5/10/20 nearest in detector row, resampled
  onto the target; whole sky scaled by a weighted least-squares fit to the target's own sky lines
  (outlier rejection).
- `emp10_resampcorr`: 10 nearest rows plus a model correction for the spline-resampling error only.
- **`emp10_lsfcorr` (hybrid)**: 10 nearest rows plus a model correction for resampling and LSF:
  sky = mean(resampled sky fibers) + [lines drawn with the target's LSF − mean(resampled lines drawn
  with each sky fiber's LSF)], same line fluxes in both model terms; then the least-squares scale.
  The model only supplies the reshaping from the sky fibers' line shapes to the target's, so model
  errors common to both cancel.
- `lsf_*`: pure line model (fluxes fitted in the sky fibers, drawn with the target's LSF) plus the
  averaged non-line remainder.

## 5. Results (real sky layouts; median `line_frac`, % of line flux, chips a / b / c)

| method | APO 61381 exp 30 | APO 61381 exp 33 | APO 60231 |
|---|---|---|---|
| production | 2.44 / 2.08 / 2.14 | 2.36 / 2.02 / 2.17 | 2.42 / 2.76 / 2.60 |
| mean of all skies, LSQ scale | 2.36 / 2.76 / 2.49 | 2.39 / 2.65 / 2.52 | 2.39 / 3.40 / 3.26 |
| 10 nearest rows, LSQ scale | 1.61 / 1.84 / 2.03 | 1.61 / 1.91 / 2.06 | 1.84 / 2.57 / 2.82 |
| 10 rows + resampling corr. | 1.58 / 1.78 / 1.42 | 1.57 / 1.83 / 1.50 | 1.81 / 2.47 / 2.22 |
| **hybrid (10 rows + LSF corr.)** | **1.49 / 1.78 / 1.56** | **1.44 / 1.82 / 1.69** | **1.64 / 2.38 / 2.35** |
| pure line model | 1.64 / 1.88 / 1.48 | 1.47 / 1.94 / 1.43 | 1.70 / 2.36 / 1.87 |

LCO 61376 (frame 58140029, 286 targets, rerun with the corrected clean-fiber cut):

| method | real layouts | random 70 |
|---|---|---|
| production | 4.07 / 3.34 / 2.73 | 3.99 / 3.12 / 2.51 |
| 10 nearest rows, LSQ scale | **3.28 / 2.73 / 2.43** | **2.96 / 2.58 / 2.16** |
| 10 rows + resampling corr. | 3.48 / 2.70 / 2.25 | 3.14 / 2.58 / 2.08 |
| hybrid (10 rows + LSF corr.) | 4.63 / 2.79 / 2.34 | 4.51 / 2.77 / 2.13 |
| pure line model | 4.12 / 2.77 / 2.41 | 4.34 / 2.62 / 2.37 |

At LCO the row-neighbour choice and the least-squares scale give the gain (19–20% in a and b,
11% in c), but the apLSF correction does not help in b and c and hurts in chip a. LSF 49060033 was
built from the daily as1D of its LSF frame, which the FPI study found are not valid LSF inputs
(flux scale and broken wavelengths), so its fiber-to-fiber differences are probably wrong. APO
exposure 33 rerun with all 287 targets agrees with the first run (hybrid 1.53/1.89/1.55 vs
production 2.46/2.20/2.15).

- The hybrid is 32–39% better than production in chip a, 10–14% in b, 10–27% in c on APO
  (`compare_summary.png`). In chip c the pure model and the resampling-only correction are as good
  or better, i.e. apLSF's fiber-to-fiber differences in chip c are not quite right.
- **Number of sky fibers** (random layouts, APO exp 30): with 15 sky fibers the hybrid gives
  1.53/1.95/1.55%, already better than production with 70 (2.30/2.19/2.10%) (`nsky_*.png`).
- **Star injection** (`star_apo_star.png`): with a real star added to the targets at 1×, 5×, 20×
  the sky continuum, production's chip-a residual grows 2.6→3.7%; all least-squares-scaled methods
  stay flat.
- **Along the slit** (`vsrow_*.png`): production degrades at rows 250–300 (chip b up to 5%); the
  hybrid is better or equal everywhere.
- **Continuum.** All methods are near the noise off the lines (`cont_chi` 1.0–1.5); production is
  worst (fewer fibers). These frames have a faint continuum; see the caveats.
- **The brightest lines** (50,000–150,000 counts) still leave 1–3% residuals with every method
  (`compare_spectra.png`): the remaining error is line-shape mismatch at the 1% level.

## 5b. The 30-fiber blocks

The fibers come in 10 blocks of 30 on the slit. Pairing each all-sky fiber with one other fiber 1–4
rows away and subtracting it (with the least-squares scale): across a block boundary the residual
is about twice as large (APO chip c 3.2% vs 1.5% within a block; LCO chip a 12% vs 4.6%). But
restricting the sky fibers to the target's own block (3–4 fibers in a real layout) is worse than
the 10 nearest rows (e.g. APO exp 30 hybrid 1.62/1.90/1.63 block-only vs 1.58/1.84/1.54), because
noise and the per-fiber throughput/shape errors of so few fibers outweigh the block jump. Keep the 10
nearest rows; a per-block calibration of the line-shape jumps from all-sky frames is the way to get
the remaining gain.

## 5c. Continuum and the Galactic midplane

There are no all-sky configurations below |b| = 10°. Instead the test bed used the sky and
unassigned fibers of two APO science configurations in the midplane (`--sky-and-unassigned`):
config 12712 (MJD 60342, frame 47800013, l = 122°, b = +1.9°, 137 clean fibers) and 10798
(MJD 60219, frame 46570013, l = 118°, b = −2.6°, 117 fibers). Both are outer disk; the inner Galaxy
is untested.

What the midplane sky continuum looks like (`cont_study.py`, `cont_rows.py`):
- Level: 11–31% of the continuum of an H = 12.5 star (chip a lowest).
- Fiber-to-fiber scatter: 2–4% of an H = 12.5 star, well above the noise.
- That scatter follows detector row and block, not position on the sky: in chip b of 12712
  adjacent rows differ by 3%, random pairs by 9%, and block medians drift 0.91 → 1.21 along the
  slit. The same pattern is in the high-latitude all-sky frame. It is instrumental (background /
  scattered light), not structure in the diffuse starlight.
- `sky_apogee` fibers and randomly placed unassigned fibers have the same continuum within 1.3% of an
  H = 12.5 star, so sky-fiber placement does not bias the continuum noticeably here.

Continuum variants (lines always from the hybrid; the line-free remainder smoothed over 101 px and
taken from the given fibers; RMS of the binned off-line residual in counts, chips a / b / c):

| method | 12712 real layout | 10798 real layout | APO all-sky exp 30 (real) |
|---|---|---|---|
| production | 57.8 / 13.6 / 25.9 | 35.2 / 16.9 / 29.0 | 24.9 / 33.4 / 28.0 |
| **row neighbours (hybrid as is)** | **55.9 / 12.4 / 26.9** | **34.7 / 16.4 / 27.9** | **22.5 / 32.3 / 24.3** |
| 10 nearest on the sky | 57.9 / 18.2 / 29.8 | 34.8 / 18.1 / 30.4 | 24.8 / 33.7 / 25.4 |
| 5 nearest on the sky | 61.3 / 19.3 / 30.9 | 35.5 / 18.4 / 31.1 | 27.1 / 37.1 / 29.3 |
| mean of all sky fibers | 55.8 / 19.9 / 27.5 | 34.2 / 20.4 / 27.9 | 22.7 / 35.4 / 22.3 |

(The planar-fit variant is not usable as implemented and is left out.) Taking the continuum from
the nearest fibers on the sky does **not** help in these fields; row neighbours are as good or
better, as expected if the fiber-to-fiber continuum differences are instrumental. The line
residuals in the midplane frames repeat the high-latitude result: production 2.0–2.3 / 1.8–2.1 /
1.9–2.1%, hybrid 1.45–1.51 / 1.48–1.61 / 1.29–1.36%.

The binned metric above only measures the continuum *level*. The continuum also carries narrow
absorption features (moonlight is solar; midplane diffuse light is unresolved stars), so the rest of
this section measures those directly at full resolution.

The level error that remains is about the same for every method. It is a floor set by the
fiber-to-fiber instrumental continuum, not by the sky model: roughly 2.5–3% of an H = 12.5 star in
chips b and c and up to ~10% in chip a (RMS over 128-px bins, including the worst bins). That floor
should be chased in the background/scattered-light subtraction, not in the sky subtraction.

## 5d. Absorption features in the sky continuum

**Do the sky fibers show stellar or solar absorption lines?** (`mixfit.py`, `runs/mix/`)
For each frame the sky fibers' fit remainders (flux − airglow line model) were stacked with all
emission masked, high-passed (41 px) and divided by the continuum level. The result was fitted with
a non-negative mix of high-passed templates (Sun, K giant, M giant, M dwarf from the Doppler Cannon
models) plus a featureless constant: data = Σ f_j T_j(v_j), with 1 − Σf the featureless part. One
variant lets each stellar template spread over −200…+200 km/s, as a line-of-sight mix of stars would.

The fit works when features are there: on a dark all-sky frame with a solar continuum of 2500
counts added, it returns the Sun at v = 0 with f = 0.85 (true 0.95); with 500 counts of M giant, the
M giant at v = 0 with f = 0.71 (true 0.83). The ~12% shortfall is the Gaussian LSF approximation.

On real sky it finds nothing:

| frame | moon | continuum (counts/px, a/b/c) | structure explained by best mix |
|---|---|---|---|
| APO dark all-sky (61381/58190030) | dark | 92/61/121 | 0.7% |
| APO 61370/58080054 | 96%, 36° away | 66/65/137 | 2.1% |
| APO 61369/58070028 | 99%, 57° away | 122/74/148 | 0.5% |
| LCO 61369/58070045 | 99%, 29° away | 38/37/42 | 1.3% |
| APO midplane 12712, 10798 (l ≈ 120°) | dark | 53–290 | 0.7–0.9% |
| APO inner disk l = 18°, 20°, 27° (b 0…−2°) | dark | 74–185 | 0.6–0.7% |
| LCO inner Galaxy l = 331°, 355° (b ≈ −1.3…−2.9°) | dark | 11–23 | 0.5–1.1% |
| LCO l = 12°, b = −1.3° | full, 68° up | 28/26/34 | 4.0% |

- The best-fit velocities are erratic (−100…+250 km/s), and the same "M dwarf" appears in the dark
  high-latitude frame, so the fits chase leftover airglow, not starlight. The stacks have χ²/N of
  7–250, dominated by airglow remainders (unlisted lines, line wings), worst in chip c.
- Moonlight: at v = 0 the moonlit LCO frame gives a solar fraction of −0.005 ± 0.019 (2σ upper
  limit 3%). At APO the solar fraction is significantly *negative* (−0.14 to −0.20), in the dark frame
  too: the Sun's and cool stars' H-band OH absorption lines sit on the sky's OH emission lines, so
  airglow remainders look like negative starlight. The moonlit APO continuum is only ~10–30% above
  the dark frame's; in the H band even a full moon adds little continuum.
- Inner Galaxy: the LCO sky fibers toward the centre see very faint continuum (11–33 counts/px,
  below a dark high-latitude APO frame), because sky fibers are placed on dark, heavily extincted
  spots. That is 2–5% of an H = 12.5 star's continuum. Within each site the midplane continuum is
  still higher than at high latitude (LCO by ~10–25 counts/px; APO 1.2–2.4× in chips b and c), most
  likely unresolved starlight. Its absorption lines would be only a few counts deep, comparable to
  the stack noise and below the airglow remainder, so the non-detection is a weak limit there; the
  injection test below is what shows such features are removed.
- Velocity smearing: a line-of-sight mix of stars spans tens to ~100 km/s, which smears and
  weakens narrow lines. The velocity-distribution fit allows for this and still finds ≤ 3%. Smearing
  also shrinks the problem itself: features much broader than the LSF (≈ 13 km/s) barely change
  between fibers.

**Does the sky subtraction leave continuum features behind?** (injection test, `runs/cont/`)
A continuum of `level × (1 + template features)` was added to every fiber, each drawn with that
fiber's own LSF, with no noise added, and the frames re-run. The table gives the feature
residual that the injection adds on top of the uninjected frame: RMS of the target-averaged
high-passed residual, in counts (chips a/b/c), median over layouts.

| frame / injection | production | row10 + LSQ | hybrid (apLSF) | hybrid (resampling) | hybrid + template |
|---|---|---|---|---|---|
| APO, Sun 2500 | 129/154/167 | 7/0/24 | 0/0/29 | 0/0/30 | 0/0/30 |
| APO, M giant 2500 | 132/152/116 | 0/0/0 | 0/0/0 | 0/0/6 | 0/0/20 |
| LCO, Sun 2500 | 139/55/109 | 166/0/0 | 187/0/0 | 188/0/0 | 190/0/0 |
| LCO, M giant 2500 | 0/58/104 | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 |
| midplane 12712, Sun 2500 | 21/201/341 | 0/0/12 | 0/0/24 | 0/0/0 | 0/0/24 |
| midplane 12712, M giant 2500 | 37/205/336 | 0/0/0 | 0/4/21 | 0/5/0 | 0/0/21 |

- Production leaves large residual features (50–340 counts), because the absorption lines are
  split between its smoothed continuum and its scaled "line" part.
- Every row-neighbour method passes the features through almost untouched: the residual is zero
  within the noise, except ~1% of the injected continuum in chip c (12–30 counts of 2500) and LCO chip
  a with the solar continuum (the already suspect LCO chip a).
- The template correction (`hyb_tmpl`) is no better than the hybrid without it.
- 2500 counts per pixel is 5–20× the brightest sky continuum seen in any of the frames above, so
  at realistic levels the leftover is well under 1% of an H = 12.5 star.

**Conclusion.** Because the hybrid subtracts the real neighbour-fiber spectrum at full resolution,
continuum features are removed along with it. No detectable stellar or solar features are present
in the sky continuum, even toward the Galactic centre or under a full moon. Even strong injected
features are removed to ~1% by the row-neighbour methods. The template correction is not needed and
is not recommended. The work left is the airglow remainder.

## 6. Recommendation

1. Replace the production method: sky fibers nearest in detector row (about 10, clipped mean) and a
   least-squares scale of the whole sky to the target's own sky lines. This alone wins at both sites.
   Add the model correction from the `airglow.txt` line model (doublets as equal pairs): the full
   LSF correction where the apLSF is validated (APO), otherwise the resampling-only correction, until
   the LCO LSF is rebuilt from properly processed inputs. A per-frame check (does the correction lower
   the residual on the sky fibers themselves, leave-one-out) can choose automatically.
2. Continuum: take it, unsmoothed and at full resolution, from the same row neighbours as the
   lines (as the hybrid does). Its absorption features are then removed along with it (injection
   test, 5d). Do not smooth or split it, and do not add a stellar-template correction: no stellar or
   solar features are detectable in the sky continuum, even toward the Galactic centre or under a
   full moon. Sky-position neighbours, the all-fiber mean and a split continuum were no better in the
   midplane, because the fiber-to-fiber continuum differences are instrumental and follow detector row.
3. Do not restrict sky fibers to the target's 30-fiber block; calibrate the block-to-block line
   shape jumps instead (point 4).
4. Calibrate per-fiber LSF width and wavelength offsets from the all-sky configurations (they are
   stable) and fit a per-frame global width scale; this targets the remaining ~1% line-shape errors,
   especially in chip c and across block boundaries.
5. Trace the ±4% per-fiber throughput error in the flux calibration; it is independent of sky
   subtraction.

## 7. Caveats and open items

- The all-sky frames are high-latitude, dark-sky configurations. The continuum checks add science
  configurations: two outer-disk and eight inner-Galaxy midplane fields (six fitted; l = 360° had too little usable continuum and one l = 355° visit failed in the fit), plus four with a 96–100% moon
  above the horizon. Twilight is untested.
- The largest structure left in the sky-fiber stacks is airglow remainder (unlisted lines, line
  wings), worst in chip c. It is the next target, e.g. by extending `airglow.txt` from the stacks.
- An instrumental fiber-to-fiber continuum floor (2.5–10% of an H = 12.5 star by chip) remains with
  every method; it belongs to background/scattered-light subtraction.
- One night per site, plus one older APO night run with the 2025 LSF.
- LCO chip a has fiber-dependent continuum offsets (the median continuum is negative), which limit
  its continuum metric; worth a separate look at the LCO chip-a background subtraction. LCO chip a
  is also the one place where injected solar features survive every row-neighbour method.
- The test-bed targets are pure sky, so self-scaling is easier than in science fibers; the star
  injection test covers the main risk.
- Not addressed: time variation of the sky within an exposure.

## 8. In the pipeline (2026-12-28)

`sky_subtract(method=...)` (`apred/visit/sky.py`) now has `rows` and `hybrid`
(`apred/visit/skyhybrid.py`) besides `nearest` (production) and `airglow`. `ap1dvisit` uses
`apogee_drp.skysub_method()`: config `skysub` (shipped `nearest`), env `APOGEE_DRP_SKYSUB`, or an
apPlan `skysub` keyword. The pipeline code reproduces the test bed exactly on the same layouts
(`pipe_rows` = `empirical_row10_all`, `pipe_hybrid` = `emp10_lsfcorr` / `emp10_resampcorr`),
apart from one change: resampled sky pixels next to a bad pixel are now dropped instead of
splined across.

`correction="auto"` picks per chip, from the tables above (chip c at APO and chip a at LCO
are better without the full LSF correction):

| site | a | b | c |
|---|---|---|---|
| APO | LSF | LSF | resampling |
| LCO | none | resampling | resampling |

Held-out sky fibers with the final `auto` (real layouts, median `line_frac` %, a / b / c):

| frame | production | hybrid | change |
|---|---|---|---|
| APO 61381 exp 30 | 2.41 / 2.33 / 2.17 | 1.53 / 1.84 / 1.42 | −37 / −21 / −35% |
| APO 61381 exp 33 | 2.35 / 2.22 / 2.20 | 1.52 / 1.82 / 1.46 | −35 / −18 / −34% |
| LCO 61376 | 4.12 / 3.33 / 2.80 | 3.25 / 2.67 / 2.34 | −21 / −20 / −16% |
| APO 60342 midplane | 2.01 / 1.79 / 1.89 | 1.46 / 1.50 / 1.24 | −27 / −16 / −34% |

Off-line continuum χ also falls (e.g. APO exp 30 chip b 1.74 → 1.55; midplane chip c
1.74 → 1.39). Cost in `ap1dvisit` on night 61381 (Tempest, 2 CPUs): 76 s per exposure with
`nearest`, 86 s with `hybrid`.
