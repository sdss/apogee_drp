# Spectroperfectionism for the APOGEE DRP — investigation

Status: **draft / plan** (2026-12-25). Nothing has been run yet.

This document asks whether 2D "spectroperfectionism" extraction (Bolton & Schlegel 2010,
PASP 122, 248) is worth adopting in the APOGEE DRP, and how it would fit. If adopted, it would
be the `extract` sub-step of the per-exposure 2D stage (`docs/design/ap2d-stage.md`, branch
`claude/ap2d-stage-design-375673`).

Steps:
1. The method, and how DESI and others run it in practice.
2. What APOGEE already has, mapped to what the method needs, and the gaps.
3. Expected gains and costs.
4. A minimal prototype: its plan, then its results.
5. Recommendation and open questions.

---

## 1. The method

*To be written: the forward model p = A f + n; the deconvolved solution and why it is noisy;
the resolution matrix R = Q-weighted reconvolution with uncorrelated errors; outputs (flux,
ivar, R); DESI practice (specter `ex2d`, patches with overlap, GaussHermite PSF from specex,
gpu_specter); other users. Sources cited.*

## 2. Mapping to APOGEE

### 2.1 What exists today (from the code on `daily`)

- **Extraction** (`apred/ap2d.py` `ap2dproc`, `apred/psf.py`):
  - `extract_type=4`: `psf.extract()` works column by column. In each detector column it does a
    weighted least-squares fit of the fibers' cross-dispersion profiles (from the apEPSF),
    assuming each pixel sees at most two neighbouring traces, so a tridiagonal system per column.
  - `extract_type=5`: `psf.extractwing()`. It builds a per-exposure EPSF from the model PSF
    (apPSFModel) shifted onto the night's traces (2D linear offset, `getoffset`). It then extracts
    twice: first with fiber + 2 neighbours, then with the first pass's wing model of all
    other fibers subtracted (`guess=`).
- **Cross-dispersion PSF** (`apred/psf.py` `PSF`, `makeprofilegrid`, `cal/psfcal.py`): a grid
  of profiles in (column bin of 200, fiber bin of 5), built from a dense quartz apEPSF and a
  sparse pack (every 6th fiber lit) for the far wings. It is a 1D profile in the spatial (row)
  direction at each column.
- **Dispersion-direction LSF** (`apred/cal/lsf.py`, `utils/lsf*.py`): a Gauss-Hermite LSF,
  pixel-integrated (`_gausshermitebin`), per fiber and as a polynomial in column. It is
  measured on the *extracted 1D* arc/FPI/sky spectra, so it includes whatever the extraction does
  in the dispersion direction (today: nothing, each column is independent).

### 2.2 Existing prototype code: `prismatic/specperfect.py` (Oct 2023)

The user's own earlier attempt. It is in `~/projects/prismatic/python/prismatic/specperfect.py`
(commit dabfd15), with an identical copy in this repo at `apred/legacy/ap2dprofile.py`,
imported by nothing. Pydra's `extract(kind='perfectionism')` is only a stub that runs Horne
optimal extraction.

**What it does.** The `PSF` class holds a pixel-integrated 2D Gaussian (σx, σy, θ), with
`osamp` sub-pixel sampling. `PSF.fit(im, xtrace, ytrace, err)` is B&S for one trace:
- the unknowns are point sources at (xtrace, ytrace), one per column;
- it builds a dense A [Npix, Ntrace] and solves f = (AᵀN⁻¹A)⁻¹AᵀN⁻¹p;
- it forms Q = (AᵀN⁻¹A)^½ by eigen-decomposition, then s, R, R·f and C̃.

**Checked on a toy problem** (scratchpad `spcheck/check.py`: one trace, 60 unknowns, PSF from
the apgtest values below, photon + read noise). The algebra is right except for one bug:
- **R is normalised along the wrong axis.** `R = Q * 1/s` divides column m by s_m. B&S need
  `R = Q / s[:, None]`, i.e. row l divided by s_l. Since Q is symmetric, the code returns Rᵀ.
  - Rows of R sum to 0.98–1.03 instead of 1.
  - C̃ = R C Rᵀ is not diagonal (off-diagonal up to 10% of the diagonal), so the errors are not
    decorrelated.
  - R·f is off by up to 1.3σ, largest at the line, where s varies.
  - With a flat continuum, s is nearly constant and the bug hides. That may be why it seemed
    to work.

Other issues, none of them hard:
- the weight matrix is a dense `identity(npix)*wt`, which needs O(Npix²) memory;
- it uses `np.linalg.eig` rather than `eigh`, so it can return complex values from round-off;
- it does not return R;
- a module-level `from prometheus.models import gaussian2d` after `test()` replaces the
  module's own `gaussian2d` on import;
- in `apgtest`, χ² divides by err, not err².

**Most useful piece: `apgtest()`, a direct measurement of PSF tilt.** It fits 2D Gaussians to
bright isolated spots in LCO `as2D-b-46340008` (MJD 60196, rows 434–489, columns 293–489;
probably an arc or FPI frame, not checked). Medians:
- σ = 1.21 px (major axis) and 0.90 px;
- θ = 0.24 rad (14°).

That gives a cross-covariance of about 0.15 px² and a correlation ρ ≈ 0.14 between the
dispersion and spatial directions. The spot's centroid moves about 0.18 px in x per px in y.
So the PSF is not separable, but only mildly so in the core. This is the amplitude to use in
the §3.4 simulation. It must be re-measured per chip and across the detector before relying on it.

### 2.3 What spectroperfectionism needs, and the gaps

*To be written. Main points to work through:*
- *A 2D PSF P(Δx, Δy; fiber, λ). Today the two halves are measured separately: spatial profile
  from flats and dispersion LSF from lines. A separable first model is
  P ≈ LSF_x(Δx) · profile_y(Δy). Is that good enough? Trace tilt and curvature in the 2D
  line images, and non-separable terms, decide.*
- *Undersampling: APOGEE's LSF is ~2 px FWHM. A single exposure cannot constrain f on a grid
  finer than the pixels. The dither pair (half-pixel offset) can, if both exposures go into
  one A. This would merge extraction and dither combination.*
- *Error model: up-the-ramp variance, read noise, persistence, and the masks (bad pixels,
  CRs, saturation) must enter as the pixel inverse variance N⁻¹.*
- *The sky/scattered-light background term.*

## 3. Gains and costs

First pass (2026-12-25), in answer to "would it be worth it, and can it be fast enough?".
These are estimates; nothing here has been measured yet.

### 3.1 Why the "wrong" separable assumption may cost little

Today the LSF is measured on spectra extracted by the same column-by-column method. Tilt and
other non-separable PSF terms in the dispersion direction are therefore built into the LSF we
use. For a single isolated fiber, the "wrong" extraction plus the measured LSF is nearly
self-consistent. The leftover errors are second-order:
- crosstalk that carries spectral structure. The wing of a bright neighbour's line lands at a
  slightly different column because of tilt, and it is subtracted with the wrong shape;
- an LSF that depends on the spectrum. The effective LSF of column-wise extraction depends a
  little on the local spectrum, since a tilted PSF mixes columns;
- undersampling and dither combination, which are done outside the extraction model.

In S/N, B&S 2010 show that row-by-row optimal extraction is already close to optimal. The
gain from spectroperfectionism is in resolution, systematics and error bookkeeping.

### 3.2 Where APOGEE could gain

1. **Undersampling and dithers (likely the largest gain).** The LSF is about 2 px FWHM. If
   both dither positions go into one A, solved on a grid about 2× finer, the result is a
   properly sampled spectrum with a known R. That would replace the sinc dither combination
   and its correlated errors. It needs the dither pattern in SDSS-V to be confirmed.
2. **Known R per spectrum.** Combining spectra and running Doppler/ASPCAP would use R
   directly, with no LSF lookup to keep in step with the extraction.
3. **Uncorrelated errors.** This makes χ² values in Doppler and ASPCAP honest. Today's
   resampling correlates neighbouring pixels.
4. **Crosstalk.** A small gain over `extract_type=5`, which already removes the wings of
   all fibers in a second pass. The gain is in the tilt-dependent part, near bright/faint pairs.
5. **Chip-a RV offset: probably no help.** The RV test bed traced it to the template (Cannon
   strong lines, and Al I with ASPCAP), not to the LSF or extraction.

### 3.2a Does it improve the resolution? Barely (measured on toys, 2026-12-25)

B&S reconvolve with R, so the output resolution is about the instrument's native resolution,
not better. Toy test: one trace, PSF σ = 1.21/0.90 px at θ = 0.24, high S/N, using the
second moment of the central R row (scratchpad `spcheck/reswidth.py`, `resdither.py`):

| case | σ(R) | σ(column-wise extraction LSF) |
|---|---|---|
| tilted PSF, one sample per pixel | 1.218 px | 1.223 px (0.4% wider) |
| untilted PSF | 1.243 | 1.243 |
| half-pixel dither pair, half-pixel grid | 1.218 | — |

- The tilt is the only real resolution gain, and it is 0.4%.
- With a single exposure, a half-pixel grid is singular: undersampling.
- A dither pair makes it solvable, and the output becomes properly sampled (Nyquist), but
  R is no narrower. High-frequency modes are suppressed by the PSF (about e⁻²⁸ at 1 cycle/px)
  and carry no information.
- Narrower output is possible only by trading noise for resolution (partial deconvolution).
  Doppler and ASPCAP forward-model with the LSF and already use that information.
- What spectroperfectionism changes is not the width but **knowing R exactly** per
  spectrum and pixel, and keeping sampling and resampling losses out of the chain. A check
  is still needed: whether today's dither combination and apStar resampling (sinc?) broaden
  the LSF measurably.

### 3.3 Can it be fast? Yes, if it uses APOGEE's compact PSF

DESI's `specter` cuts the frame into dense patches and eigen-decomposes each one. Run that way
in Python, it is slow. APOGEE's geometry is much more favourable:
- fibers are about 6.8 px apart, and the core profile is 2–3 px FWHM;
- the LSF footprint is about ±7 px.

So AᵀN⁻¹A is **banded**: each unknown (fiber, λ) couples only to about ±2 fibers × ±7
wavelengths. Rough cost per chip, with 300 × 2048 = 614k unknowns (one core, numba/scipy):

| step | size | estimate |
|---|---|---|
| build sparse A (11×9 px footprint per unknown) | ≈ 6×10⁷ nonzeros | seconds |
| form AᵀN⁻¹A | ≈ 2×10⁹ flops | seconds |
| sparse Cholesky solve for f (whole chip, no patch seams) | bandwidth ≈ 75 | ≈ 1–10 s |
| R: local eigen-decomposition per fiber, in overlapping windows of about 96 | ≈ 10⁴ small matrices | ≈ 10 s |
| each extra iteration (masks, background) | | as above |

For comparison, production ap2d takes about 200 s per exposure for all three chips: one
core, two numpy threads, including I/O and flux calibration (production logs, in
TEMPEST_DAILY_FEASIBILITY.md). The "176 s" comment in `extractwing` is stale: the EPSF grid
build has since been moved to numba (`build_epsf_grid`). The solve is not the bottleneck. **The cost is the 2D PSF model**: measuring and
validating P(Δx, Δy; fiber, λ), including its tilt, well enough that its errors stay below the
noise.

### 3.4 Proposed "is it worth it" test, before building an extractor

Forward-simulate frames with a realistic non-separable 2D PSF. Its tilt comes from 2D
FPI/arc line images, and its spatial profile from apPSFModel. Run today's `ap2dproc` on them,
measure the LSF from the simulated lines the way production does, and score:
- flux bias;
- crosstalk at bright/faint pairs;
- the LSF and RV bias.

If all three stay well below photon noise and the RV floor, stop. This needs no new extractor,
only the forward model, which the prototype needs anyway.

## 4. Prototype

### 4.1 The extractor: `apred/specperfect.py` (2026-12-25, uncommitted)

This is a fixed, sparse, multi-fiber rewrite of the 2023 prismatic code, with tests in
`tests/test_specperfect.py` (5 pass). Nothing in the pipeline calls it.

- **PSF.** `TiltedGaussianPSF(σ1, σ2, θ)` is pixel-integrated (sub-sampled), with the same
  angle convention as prismatic/apgtest. Parameters can be per-unknown arrays or callables,
  so the PSF can vary with fiber and column. The interface is just `footprint()`, so a
  Gauss-Hermite × model-profile PSF can replace it.
- **A.** A sparse matrix with a footprint of ±5 columns × ±4 rows, built from the traces
  (`ytrace[fiber, column]`). Dither: one A per exposure with an x offset, stacked.
- **Solve for f, over the whole frame.** Conjugate gradients, preconditioned by an exact
  banded Cholesky of each fiber's block. It converges in **3 iterations**, because fibers
  couple only weakly. Sparse LU (`solve_global`) gives the same answer but fills in badly.
- **R, flux, ivar, in patches.** DESI "signal" decorrelation (B&S eq. 17–19), per fiber. A
  patch is the core fiber(s) ± 1 fiber and the core wavelengths ± 12. Only the core fibers'
  columns of the patch inverse are computed (Cholesky solve). R is stored as 11 diagonals,
  as in DESI's Resolution format.
- **ivar from the true covariance.** A small ridge (10⁻⁸ of the mean diagonal) is needed
  where data do not constrain f (undersampling, masks). With it, B&S's ivar = s² overstates
  the errors: by 25% on a half-pixel dither grid, 3% on a one-pixel grid. ivar is now computed
  from R (M+λ)⁻¹M(M+λ)⁻¹Rᵀ. The leftover noise correlation between pixels is ≤ 1×10⁻⁴.

**Accuracy (toys: 3–6 fibers, 80–120 columns, bright/faint neighbours 200–20000, lines):**
- **Against exact dense B&S:** flux within 0.003σ (0.04σ on a half-pixel dither grid). ivar
  within 5×10⁻⁸.
- **R rows** sum to 1. The stored band misses ≤ 3×10⁻⁵ of each row.
- **The DESI-style alternative** (solving f inside each patch) is off by up to **1.25σ**,
  because a patch ignores flux from unknowns outside it. The global solve avoids this.
- **Monte Carlo, 60 noise draws:**
  - mean bias ≤ 0.016σ;
  - scatter / predicted error = 0.97 (0.986 is expected from the estimator), so about 1.5%
    is still unexplained;
  - this holds for one exposure, a dither pair on a one-pixel grid, and on a half-pixel grid.

**Speed (Mac, numpy/scipy, BLAS threads on; full chip extrapolated, not run):**

| step | 60 fibers × 2048 | full chip (300 × 2048), estimated |
|---|---|---|
| build A (numpy footprints) | 6.7 s | ≈ 35 s (numba would cut this) |
| normal equations | 0.8 s | ≈ 4 s |
| PCG solve | 0.3 s | ≈ 2 s |
| R / flux / ivar patches | 12 s | ≈ 60 s (independent patches, so it parallelises) |
| **total** | ≈ 20 s | **≈ 100 s per chip, ≈ 5 min per exposure** on one machine |

That is **slower than today**. Production ap2d takes about 200 s per exposure for all three
chips (one core, two threads, everything included), so under about 65 s per chip. The
prototype's about 100 s per chip used all the Mac's BLAS threads, so in equal core-time it is
roughly 2–4× slower than today's extraction. Within reach:
- run the patches in parallel;
- move the footprint and A build to numba;
- reuse A and the patch factorisations between exposures with the same traces (A depends
  only on the PSF and traces, not on the data; but M changes with ivar).

A full-chip benchmark on Tempest, timed against `ap2dproc` on the same core count, should
settle it. The "176 s" comment in `extractwing` is stale: the EPSF grid build is now numba.

Not yet in the extractor:
- a background / scattered-light term;
- iterative masking of outliers (CRs);
- a PSF from real calibrations (the Gaussian is a stand-in);
- reading ap2D files.

### 4.2 Next: the "is it worth it" simulation, then real data

*Plan to be agreed with the user before anything runs. Compute on Tempest (Slurm, priority
account, doppler env, `PYTHONNOUSERSITE=1`); inputs copied from SAS.*

## 5. Recommendation and open questions

**Decision (user, 2026-12-26): parked. Not adopted, not run on real data.**

Reasons:
- **Resolution:** essentially no gain. Reconvolving with R returns the native resolution,
  0.4% sharper from the tilt (§3.2a). The dither pair improves sampling, not width.
- **Speed:** roughly 2–4× slower than production ap2d in equal core-time (§4.1), before
  background, CR masking and a real PSF are added.
- **The PSF is the real cost.** A full 2D PSF (spatial profile × LSF, plus tilt) would have to
  be measured and validated across fibers and columns, for every era.
- **The remaining gains are real but modest and unmeasured:**
  - an exact R per spectrum;
  - uncorrelated errors;
  - proper sampling of dither pairs;
  - tilt-aware crosstalk.
  None is known to limit science today.
- **No help with the chip-a RV offset.** It traces to the templates (RV test bed).

What stays on the branch (`claude/spectroperfectionism-995799`):
- the working sparse extractor `apred/specperfect.py`, with tests;
- the review of the 2023 prismatic code, with its R-normalisation bug;
- the measured PSF tilt (ρ ≈ 0.14, LCO chip b).

Revisit if any of these happens:
1. The §3.4 simulation (today's `ap2dproc` on frames with a tilted 2D PSF) shows flux, LSF
   or RV biases above the noise or the RV floor.
2. Doppler or ASPCAP need an exact per-spectrum, per-pixel R, or honest uncorrelated errors,
   for a science goal.
3. Today's dither combination or apStar resampling turns out to broaden the LSF measurably.
4. A cheap way appears to measure the full 2D PSF from FPI/arc frames, so the PSF cost
   drops.

Open questions, unanswered when parked:
- Is the PSF tilt the same on every chip and across the detector? Only one LCO chip-b frame
  was measured.
- How does SDSS-V dither today? This decides whether a joint dither solve is possible.
- A full-chip benchmark against `ap2dproc` on the same core count was not run.
- About 1.5% of the Monte Carlo error scatter is unexplained (§4.1).
- DESI timings and citations (`specter`, `gpu_specter`, the DESI pipeline paper) were not
  checked.

## References

- Bolton, A. S. & Schlegel, D. J. 2010, PASP, 122, 248, "Spectro-Perfectionism: An Algorithmic
  Framework for Photon Noise-Limited Extraction of Optical Fiber Spectroscopy".
- *Others to be checked and added: DESI pipeline paper, specter, specex, gpu_specter.*
