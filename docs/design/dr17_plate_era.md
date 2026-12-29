# DR17 (plate-era) data on the daily pipeline: test results and prerequisites

2026-12-29. Test nights: APO 58770 (4 plates) and LCO 58769 (3 plates), run on Tempest with inputs from SAS. Run trees and scripts are on Tempest (MSU) at `/home/group/davidnidever/apogee_tempest/dr17/`.

## Summary

- **No new code is needed for DR17 support.** All four `dr17-support` commits (57d84dd8, 53c65018, a4db8ed5, 29502771) are already on `origin/daily`:
  - LCO barycentric correction: via #8.
  - `_next_trace_index` and the sky rule for frames with 10<nread<15: via #15.
  - The rest via #27: the IDL centroid in the trace march, zeroing bad rows, the nearest-PSF fallback, the modelpsf dependency, the plate-era modelpsf rows in `apogee-n.par`/`apogee-s.par`, and `sparse_column_profile`.
  - Rebasing them onto ea65c70c leaves an empty branch (`dr17-plate-era`).
- **Run plate-era data on the ap2d-release code, not on today's daily.**
  - daily ea65c70c reduces the nights end to end. But its mkplan gives each plate visit the dome flat taken *before* it, which is usually the previous plate's.
  - `claude/ap2d-release` (2982eb84, with the plugid fix) uses each plate's own dome flat (decision 20), and matches DR17 about 5× better fiber to fiber.
- **SDSS-V is unchanged by this work**, since it adds no code.
  - The daily unit tests on Tempest: 1188 passed, 29 skipped, 2 failed. Both failures are NFS tmpdir cleanup errors (`OSError: Directory not empty`), not code.
  - The SDSS-V checks for the ap2d-release branch are the 2D stage session's (night 61381 harness).

## What works on DR17 data

| Stage | daily ea65c70c | ap2d-release 2982eb84 |
|---|---|---|
| ap3d | 174/174 | (reused from the daily run) |
| PSF (dome/quartz) | 16/16 | 8/8 per site |
| ap2d extraction (model PSF, exttype 5) | ok | 40/40 APO, 36/36 LCO |
| apFlux | 8/8 | 4/4 per site |
| wave (arcs, incl. ±3 nights) | 52 APO + 56 LCO | 8/8 per site (night's arcs) |
| dailywave, telluric | ok | ok |
| calib1d | n/a | all ok (failed before the plugid fix) |
| mkplan / plan files | 4 + 3 | 4 + 3 (`--visits`, driver-written) |
| ap1dvisit → apVisit | 1016 + 791 | 1016 + 791 |
| rv, summary, unified, qa | not run | not run |

Not tested:
- RVs (rv step).
- The summary, unified and QA steps.
- The exposure DB tables: the DB was faked and there is no catalogdb on Tempest, so apPlateData came from the Utah run.

## Agreement with the public DR17 apVisits

Every 3rd fiber was compared.

| | daily: S/N vs DR17 | branch: S/N vs DR17 | Per-fiber S/N scatter, daily → branch | Wavelength offset (a/b/c) |
|---|---|---|---|---|
| APO 10303 | 1.002 | 1.005 | 5.4% → 0.9% | |
| APO 11214 | 1.007 | 1.007 | 4.0% → 0.7% | |
| APO 11233 | 1.004 | 1.006 | 4.3% → 0.6% | |
| APO 11463 | 1.006 | 1.006 | 0.4% → 0.4% (same flux frame) | APO all: −0.04/−0.05/−0.07 km/s |
| LCO 10573 | 1.018 | 1.021 | 3.8% → 3.2% | |
| LCO 11819 | 1.041 | 1.041 | 2.9% → 2.9% | |
| LCO 11899 | 1.034 | 1.034 | 2.4% → 2.4% | LCO all: +0.09/−0.03/−0.01 km/s |

- Chip-a flux is about 5% below DR17 at both sites. This is expected, because the 5th-order flux response was kept by decision.
- LCO S/N runs 2–4% above DR17 on both code versions. That is small and not investigated.

## Before production runs plate-era data

1. **Install the plate-era model PSFs.**
   - The `modelpsf` rows on daily point to `apPSFmodel 27440003-27390003` (APO) and `asPSFmodel 22600009-22600030` (LCO), plus their dense-flat apPSF/apEPSF/apETrace/apSparse inputs.
   - These exist only in Utah scratch: `/scratch/general/nfs1/u0914350/modelpsf_build/redux/daily/cal`. They are not in production.
2. **Inputs the plate era needs:**
   - plPlugMapM files in MAPPER_DATA_N/S for every plugmap that a night's cal frames refer to. The wavecal QA looks up plugmaps of other nights.
   - plateHolesSorted files in PLATELIST_DIR.
   - catalogdb, or pre-made apPlateData.
3. **Master cal gap:** APO wave 13400053 (valid at 58770) is not present anywhere. Both runs worked without it.

## Latent bugs found (not fixed; not hit with production's library versions)

- **`wave.py` medfilt** (daily 1389, branch 1444): fails on big-endian FITS data with scipy ≥ 1.14 ("dtype >f4 not supported"). Production's scipy is 1.5.3. Fix: `.astype(float)` before medfilt.
- **`mpl_toolkits.axes_grid1.colorbar`**: imported by qa.py, monitor.py and psfFlatTrace.py, but removed in matplotlib ≥ 3.6. Production's matplotlib is 3.3.3.
- **daily wavecal QA** calls `check.check_arclamp` → `info.expinfo`, which raises if any plugmap named in a cal frame header is missing. That is fragile when only one night has been staged.
