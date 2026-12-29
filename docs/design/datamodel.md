# Design: a common data model for APOGEE pipeline files

Status: steps 1-5 and Phase 3 done (2026-12-12 to 12-18), the LSF writers included (section 14).

## 1. Goal

One place in the pipeline that knows what each APOGEE file looks like, so that:

- every file type is read and written by the same small engine, from a declared layout;
- the pipeline passes the same few in-memory classes between steps;
- a file format change is made in one table, not in several reader and writer functions.

What a file *is called* and *where it lives* stays in `ApLoad` (sdss-tree) and `datamodel/products.py`. This design is about what is *inside* the files.

## 2. Where things stand

**Readers and writers are spread out.** 41 modules in `apred/` and `utils/` open FITS files directly (`monitor` 57 calls, `ApLoad` 27, `qa` 26, `ap2d` 13, `psf` 11, ...). The same format is often handled in more than one place:

| Format | Written by | Read by |
|---|---|---|
| ap2D | `ap3d.write_ap2d` (and IDL `ap3d`) | `ApLoad.ap2D`, `ApLoad.frame`, `ap2d` |
| ap1D | `ap2d.ap2dproc` (inline, HDUs built one by one) | `ApLoad.ap1D`, `ApLoad.spectrum`, `visit/read.read_1d` |
| apCframe | `visit/io.write_cframes` (and IDL) | `visit/io.read_cframes`, `ApLoad.apCframe`, `ApLoad.cframe` |
| apPlate | `visit/output.write_plate_products` (and IDL) | `visit/read.read_plate`, `ApLoad.apPlate` |
| apVisit | `visit/output.build_visit_hdul` (and IDL) | `ApLoad.apVisit` (which returns a `utils/apspec.ApSpec`, used by `rv`) |

`ApLoad`'s older methods (`ap1D`, `apCframe`, ...) return raw `HDUList`s or dicts of arrays; the newer ones (`frame`, `spectrum`, `cframe`) return dicts with lower-case keys. Each caller then knows the HDU numbers itself.

**`datamodel/` today.** `products.py` (which files make up a product) is finished and used by `ApLoad` and the calibration code. The other modules are an unfinished first attempt and are not used anywhere:

- `frame.py` (`Frame`, ap2D): `copy()` uses `copy` without importing it.
- `ap1d.py`: a second class also named `Frame`; `__getitem__` and `__repr__` use `self.norder`, which is never set; `write` uses `outlong`, `errout` and `self.wave`, none of which are defined.
- `base.py`: `mainheader` uses an undefined `plan`.
- `bpm.py`, `detector.py`, `star.py`: each repeats the same `flux`/`err`/`mask` property code.

Outside `datamodel/`, `utils/apspec.ApSpec` is another single-star spectrum class, used by `ApLoad.apVisit`/`apStar` and by `rv`.

**The new visit code** (Phase 2) already has the in-memory shape this design generalizes: `ChipFrame` (one chip's arrays + header) and `VisitFrame` (three chips + frame-level tables), in `apred/visit/models.py`.

## 3. The files, as they are on disk

From production `daily` files (MJD 61376). Shapes are numpy order (NAXIS2, NAXIS1).

| Type | Per chip? | HDUs |
|---|---|---|
| ap2D | yes | 0 header; 1 FLUX (2048,2048) f32; 2 ERROR f32; 3 MASK i16 |
| ap1D | yes | 0; 1 FLUX (300,2048) f32; 2 ERROR f32; 3 MASK i16; 4 WAVELENGTH f64; 5 WAVEPARS (14,300) f64; 6 FPITABLE table |
| apCframe | yes | 0; 1-4 as ap1D; 5 SKY FLUX; 6 SKY ERROR; 7 TELLURIC; 8 TELLURIC ERROR (all f32); 9 WAVE COEFFICIENTS (14,300) f64; 10 LSF COEFFICIENTS (26,300) f64; 11 plugmap table (300 rows); 12 plugmap header table; 13 telluric-star table; 14 shift table |
| apPlate | yes | as apCframe but (300,4096); 11 plugmap; 12 plugmap header; 13 SHIFT (one row per exposure); 14 PAIR; 15 flux conversion (300,) |
| apVisit | no (one per star) | 0; 1-8 (3,4096), one row per chip; 9 WAVE COEFFICIENTS (3,14); 10 LSF COEFFICIENTS (3,26); 11 visit row (80 columns) |
| apFlux | yes | 0; 1 RELATIVE FLUX (300,2048); 2 THROUGHPUT (300,); 3 REFERENCE SPECTRUM (2048,); 4 MEDIUM REFERENCE SPECTRUM |
| apWave | yes | 0; 1 WAVEPARS (14,300); 2 WAVELENGTH (300,2048); 3 WAVE PARS (7,300); 4 MEDIAN RMS; 5 MEDIAN SIG; 6 WAVE ORIGINAL ALLPARS; 7 GROUPS TABLE |
| apLSF | yes | 0; 1 LSFPARS (26,300) f32; 2 LSF ARRAY (25,300,2048) |
| apFlat | yes | 0; 1 FLAT; 2 SPECTRAL FLAT; 3 MASK u8 |
| apDark | yes | 0; 1 DARK (100,2048,2048); 2 CHI-SQUARED; 3 MASK u8 |
| apBPM | yes | 0 BPM (2048,2048) i16 (data in the primary HDU) |
| apPSF / apEPSF | yes | trace table + images; apEPSF is ~300 one-row tables |
| apTelluric | yes | 0 WAVELENGTH; 1-7 model grids (4,3,300,4176), no EXTNAMEs |

Things any common reader has to cope with, all seen in real files:

1. **Coefficient arrays are stored transposed.** Per-fiber coefficients are (ncoef, nfiber) on disk but used as (nfiber, ncoef) in Python.
2. **Same content, different names.** The wavelength coefficients are `WAVEPARS` in ap1D and `WAVE COEFFICIENTS` in apCframe. `ApLoad.spectrum` looks only for the second name and then falls back to HDU 9, which an ap1D file doesn't have, so it silently returns no `wcoef` for ap1D files. `visit/read.read_1d` has its own `WAVEPARS` fallback to work around this. The same positional fallback also fills `sky` with the WAVEPARS array (HDU 5) and `skyerr` with the FPI table (HDU 6) for ap1D files. This is harmless today, because sky subtraction resets both before using them. It shows why a fallback by position should only be used when the layout says what is at that position.
3. **Some HDUs have no EXTNAME.** Production apCframe and apPlate files written by IDL have no EXTNAME on HDUs 11-15. The new Python writer gives them names (PLUGMAP, PLUGMAP HEADER, TELLURIC, SHIFT, PAIR, FLUX CONVERSION). Readers must accept both.
4. **Duplicate names.** apCframe has an image `TELLURIC` (HDU 7) and a table `TELLURIC` (HDU 13).
5. **IDL table conventions.** Columns are upper case, and some array columns are transposed (CHIPSHIFT is (2,3) on disk, (3,2) in Python). The shift table spells one column `SHFITERR` in apCframe but `SHIFTERR` in apPlate.
6. **Type details.** The mask is int16 in IDL-written ap2D files, but `ap3d.write_ap2d` writes uint16 (stored as int16 with BZERO=32768). Bad-pixel errors are written as 1e10 and non-finite fluxes as 0.

## 4. Design

### 4.1 Package layout (as built in step 1)

```
datamodel/
    __init__.py      read(), write(), read_files(), write_files(), filenames(), exists()
    products.py      which files make up a product (unchanged)
    layouts.py       the HDU layout of every file type: LAYOUTS
    fitsio.py        HDU, Layout, IOInfo; read_layout() and write_layout()
    frame.py         ChipFrame, Frame, ChipSet (moved from apred/visit/models.py)
    spectrum.py      StarSpectrum (apVisit)
    calibration.py   one container per calibration file type
```

The unused first attempt (`ap1d.py`, `bpm.py`, `detector.py`, `base.py`, the old `frame.py` and `star.py`) is removed. `apred/visit/models.py` only re-exported `ChipFrame` and `Frame` (as `VisitFrame`) during step 1; step 2 removed it. The planned `tables.py` and `headers.py` weren't needed for step 1: the engine reuses each table's column definitions and each HDU's header, which covers the IDL conventions exactly. They come with step 2, for building new tables and provenance headers.

### 4.2 Layouts

Each file type is declared once in `layouts.py`. An `HDU` spec has the container field, the EXTNAME for new data and other names accepted when reading, image or table, the on-disk dtype for new data, whether it is stored transposed, whether it is optional, whether it repeats (one HDU per fiber or per airmass), a fill value for non-finite numbers, and header cards and HISTORY lines for new data. `hdus[0]` is the primary HDU, so files with data in the primary HDU (apBPM, apTelluric, ...) need no special case.

26 file types have layouts:

| Group | Types (container) |
|---|---|
| Exposures and visits | 2D, 1D, Cframe, Plate (`ChipFrame`; three chips make a `Frame`); Visit (`StarSpectrum`) |
| Detector | BPM, Dark, DarkRate, Detector, Flat, Littrow, Persist |
| Traces and PSFs | PSF (`PSFCal`), EPSF (one table per fiber), ETrace and Fiber (`Trace`), PSFModel, Sparse |
| Spectral | Flux, LSF, Wave, DailyWave (`WaveCal`), WaveFPI, Telluric (`TelluricGrid`, one HDU per airmass), Lines and FPILines (`LineList`), LSFMon (`LSFMonitor`, the DailyLSF per-night measurement) |

Not yet covered: ap2Dmodel, apPersistModel, apResponse and apLSF diagnostics files (none were found in production to check against), apStar, and the old 3-chip apWaveFPI format (`apWaveFPI-<mjd>-<num>`).

### 4.3 The engine (`fitsio.py`)

**Reading** finds each HDU in this order:

1. By exact EXTNAME or alias. `WAVEPARS` and `WAVE PARS` are different HDUs of an apWave file.
2. By the same names, ignoring spaces.
3. By position.
4. By the next unused HDU of the right kind. A missing optional HDU shifts all later positions (e.g. an IDL apVisit without FLUX CONVERSION).

An HDU that has an EXTNAME is only taken by a spec that knows that name. When two HDUs share a name (apCframe's image and table TELLURIC), image or table decides.

Other cases the reader handles:

- **Data in the "wrong" HDU.** A file whose first data array is in the primary HDU while the layout has an empty primary (old apLSF) is detected, the reverse too, and written back the same way.
- **Empty placeholder HDUs.** IDL writes an empty image for an empty structure (the PAIR table of an undithered apPlate). That field reads as None and the empty HDU is written back in its place.
- **HDUs the layout doesn't list** are kept and written back at the end.

**What is remembered** is stored in `container.io`: each HDU's header, the on-disk dtypes, the table column definitions (names, formats, TDIM, units), and placeholders. Writing uses it, so a file read and written back is the same file. A container built from scratch is written with the layout's names, dtypes and cards. Unsigned masks (stored as int16 with BZERO) come back as uint16.

**In memory**, per-fiber coefficients are (nfiber, ncoef), spectra are (nfiber, npix), and table columns are lower case.

### 4.4 Containers

**`ChipFrame` / `Frame`** (`frame.py`) are the Phase 2 classes, moved, with `VisitFrame` renamed to `Frame`. `ChipFrame` gained `extra: dict` for the HDUs only one type has: the apCframe/apPlate tables (`plugmap`, `plugmap_header`, `tellstar`, `shift`, `pair`), `fluxcorr`, ap2D's `persist`, and ap1D's `fpitable`. Every table is stored per chip, so a file is always written back exactly. `Frame.table(name)` reads a table from chip a, and `Frame.set_table(name, value)` sets it on all three.

**`ChipSet`** holds the three chip files of a calibration product.

**`StarSpectrum`** (`spectrum.py`) is one star's apVisit, with the chips as rows. `utils/apspec.ApSpec` stays until `rv` is moved over.

**Calibration containers** (`calibration.py`): `BPM`, `DarkCal`, `DarkRate`, `Detector`, `FlatCal`, `Littrow`, `Persist`, `PSFCal`, `EPSF`, `Trace`, `PSFModel`, `Sparse`, `FluxCal`, `LSFCal`, `WaveCal`, `WaveFPI`, `TelluricGrid`, `LineList` and `LSFMonitor`. Their field names say what each array is; the docstrings give shapes and, where the files have no EXTNAMEs, which IDL routine wrote them.

### 4.5 Public API

```python
from apogee_drp import datamodel as dm

frame = dm.read("Cframe", load, num=58140013, plate=28708, mjd=61376, field="104571")
flux = dm.read("apFlux", load, num=58140051)        # ChipSet of FluxCal
psf = dm.read_files("PSF", "/path/apPSF-a-58220101.fits")
dm.write_files(flux, "Flux", ["a.fits", "b.fits", "c.fits"])
dm.write(frame, "Cframe", load, num=..., plate=..., mjd=..., field=...)
dm.exists("Flux", load, num=58140051)
```

File names come from `ApLoad.filename`; DailyWave and Telluric use the resolvers in `products.py`. `ApLoad.read()` comes in step 5, and ApLoad's existing methods keep their return types.

### 4.6 What stays as it is

- File paths: `ApLoad` / sdss-tree and `products.py`.
- `apred/visit/visit.py` (`Visit`): the settings of one plan, not a file format.
- Summary tables (apVisitSum, allVisit, allStar, apPlateData) stay plain astropy Tables read where they are used.
- `monitor`, `qa`, `apzip`: they mostly read summary tables and are left alone.

## 5. Rollout

Each step is merged on its own after a check against real data. All runs write to scratch only.

1. **Engine, layouts, containers and round-trip tests: done.** Layouts cover every file type in section 4.2, calibrations included.
2. **Visit code: done (section 8).** `visit/read.py`'s readers and `visit/io.py`'s apCframe reader/writer become `dm.read`/`dm.write` calls. `visit/output.py` keeps only what isn't layout: the apVisit header contents and the plugmap/visit-row building. `apred/visit/models.py` goes away. Check: rerun the three-plan comparison from Phase 2; old and new products must be identical.
3. **ap2d and ap3d: done (section 9).** The ap1D and ap2D writers use the layouts. Check: rerun one exposure through ap3d and ap2d in scratch and compare with the current output.
4. **Calibration code**, one product at a time, reads and writes through `dm`. Detector calibrations (BPM, Dark, DarkRate, Detector, Flat, Littrow, Persist) and the apTelluric grid read: done (section 10). PSF/EPSF/ETrace/Fiber/Sparse/PSFModel, Flux, Wave/DailyWave, WaveFPI and the Telluric writer: done (section 11). LSF and DailyLSF: done with the `joint-fpi-lsf` merge (section 14).
5. **`ApLoad.read()`: done (section 12).**

This replaces Phase 3's planned merge of `io.py` and `output.py` into `write.py` (step 2 does it). The other Phase 3 items, splitting the sinc math out of `combine.py` and merging the two dither modules, are independent.

## 6. Decisions (2026-12-11)

1. **Orientation in memory:** (nfiber, npix) for spectra and (nfiber, ncoef) for coefficients.
2. **Table columns in memory:** lower case. They are written back with the file's own names, or upper case for a new IDL-style table.
3. **Names IDL didn't write:** new data gets the layout's EXTNAMEs. Data read from a file keeps exactly what the file had, including no EXTNAME, `SHFITERR`, and the mask dtype.
4. **Calibration containers:** one small typed class per product.
5. **ApLoad:** add `read()` only.
6. **Names:** `Frame` and `ChipFrame` in `datamodel`; `VisitFrame` was an alias until step 2, which removed it.
7. **Scope:** every calibration file type, including apPSF, apEPSF and apTelluric.

## 7. Step 1 results

- **Production round trip.** Every file type was read, written back to scratch, and compared HDU by HDU: header cards, dtypes, shapes, values, and table column names, formats and dims. This covered 238 production files: oldest, middle and newest of each type, both telescopes, plus visits and exposures from six eras (MJD 59317 to 61376, plate and FPS). All 238 are identical, apart from the three accepted differences below. `tests/datamodel/test_roundtrip_production.py` repeats this for the newest file of each type when `APOGEE_DATAMODEL_ROUNDTRIP=1`.
- **Accepted differences,** none of which affects data or any reader:
  - Astropy always writes BITPIX = 8 on a primary HDU without data; IDL writes 16.
  - The stray `SIMPLE = T` that IDL MWRFITS leaves inside some extension headers (apDark, apLSF) is not written back. It is invalid there, and astropy won't write it without disabling verification.
  - Strings in IDL tables are padded with spaces, in astropy with NULs. Both are stripped on reading.
- **Unit tests.** `tests/datamodel/test_datamodel.py` covers each reading rule above on small synthetic files.

## 8. Step 2 results (2026-12-14)

**What changed.** `visit/read.py` reads ap1D, apCframe, apPlate, apFlux, apLSF and apWave with `dm.read_files` (apLSF and apWave cached per file, keyed by name, size and mtime, so each is read once per visit). `visit/io.py` is merged into `visit/output.py`; the apCframe, apPlate and apVisit writers build `ChipFrame`/`StarSpectrum` containers and call `dm.write_files`, and `summary.py` adds the visit row to each apVisit file through `dm`. `apred/visit/models.py` and `VisitFrame` are gone; the visit code uses `datamodel.Frame`. `build_visit_hdul` became `build_visit_spectrum`. The Cframe, Plate and Visit layouts now carry exactly the header cards the Python writers wrote (the three differ in units, CTYPE2 and history lines).

**Still read directly:** the apTelluric model grids in `visit/telluric.py` (only the two airmass HDUs bracketing the exposure are read; `dm` read whole files, ~840 MB per chip, so this waited for the partial read added in step 4, section 10), and two header-only peeks (`check_files`, the apVisit VISITFLG lookup in `summary.py`).

**Check.** Old (4ee658f5) and new code run on four daily plans in scratch: the three Phase 2 plans (28708/61376 normal, 28724/61376, 28529/61370 sky) and 28742/61381 (the harness plan). 28724/61376 fails identically in both (not enough good telluric fits) and the sky plan writes no frame products, so 28708 and 28742 are the ones that exercise the writers. 304 product files (18 apCframe, 6 apPlate, 276 apVisit, 2 apTellstar, 2 apVisitSum) are identical HDU by HDU (header cards, HISTORY apart from time stamps, dtypes, data, table columns), except the URI column of the visit rows, which holds the scratch tree path (`redux_old` vs `redux_new`) and agrees once that is swapped. Memory and run time are unchanged. Unit tests: the same 67 failures (and 2 collection errors) before and after.

**Correction (2026-12-15).** That comparison checked header card values but not comments or card order, and missed two header changes in the step 2 commit (d93d239e): new HDUs lost the EXTNAME comment ("extension name"), and in new table HDUs EXTNAME moved from right after TFIELDS to the end. No values or data changed. Both are fixed in the engine (`new_header`, `_table_hdu`), and the check is now comment- and order-aware (section 9).

## 9. Step 3 results (2026-12-15)

**What changed.** `ap3d.write_ap2d` and the ap1D output of `ap2d.ap2dproc` build a `ChipFrame` and call `dm.write_files`. The 2D and 1D layouts carry exactly the cards these writers wrote (2D: BUNIT comments and the mask HISTORY; 1D: EXTNAME after the other cards, and the wavelength coefficients as `WAVECOEF` with `WAVEPARS` accepted as an alias). An HDU spec can now place EXTNAME among its cards. The writers set the variants the layout can't hold themselves: integer output (dtypes), a flux unit other than ADU, and the extract_type != 1 mask header. ap2Dmodel files are still written directly (no layout yet).

**Engine fixes** (step 2 regressions above): new HDUs get EXTNAME with the comment astropy gives it, and a table's EXTNAME stays where its header had it (right after TFIELDS for new tables).

**Check.** All comparisons are HDU by HDU and include card comments and order:

- *ap3d/ap2d:* the harness cases `visit-ap3d-28742` and `visit-ap2d-28742` (plate 28742, MJD 61381, 2 exposures), run with the step 2 code and the new code. The 6 ap2D, 6 ap1D and 6 ap2Dmodel files have identical data; headers differ only by run paths and timings. Running two ap3d jobs at once fails on `Stale file handle` (both decompress raw files to the same scratch path), so the ap3d runs were made one after the other.
- *Visit products:* the pre-step-2 code (4ee658f5), twice, and the new code, in one Slurm job on the four plans of section 8. The 304 products of the new code are identical to the old ones apart from the URI path (and so the URI column width); the two old runs differ from each other only in the same way. A run of the same code on a different node differs at ~1e-9 relative in the telluric fits, so old and new must be run in the same job.
- *Unit tests:* the same 67 failures and 2 collection errors as before step 2; the production round-trip tests (`APOGEE_DATAMODEL_ROUNDTRIP=1`) pass.

## 10. Step 4 results, part 1 (2026-12-16)

**Partial reads.** `dm.read`, `dm.read_files` and `read_layout` take `fields=`: only those fields' data is read (the primary header always is). `"models[3]"` reads one item of a repeated HDU (the list has None for the others), and `fields=()` reads the primary header only. HDUs are still matched as in a full read, so a missing required HDU is still an error. A container read in part has `io.partial` set and `write_files` refuses it.

**What changed.**
- `build_bpm`, `build_dark` (apDark and apDarkRate), `build_flat`, `build_detector`, `build_littrow` and `build_persist` build their containers and call `dm.write_files`. Each container is given the header the old writer produced. That includes `EXTEND`, which astropy writes for a bare `PrimaryHDU`. It also includes the primary EXTNAME without a comment in apBPM, apLittrow and apPersist. apDarkRate stays without an EXTNAME.
- The layouts now name new HDUs as the Python writers do: `LINEARITY CORRECTION` (apDetector), `LITTROW MASK` (apLittrow) and `PERSIST_RATE` (apPersist). The old names are kept as aliases. IDL files have no EXTNAMEs in these products, so they are still read by position.
- `build_bpm` reads only the MASK of the dark and the flat (`fields=["mask"]`) instead of `fits.getdata(ext=3)`. The full read would load the ~1 GB dark cube.
- `visit/telluric.load_preconvolved_telluric` reads the apTelluric header first and then only the wavelength and the two airmass models that bracket the exposure. It no longer opens the file directly.

The DARKLOG and FLATLOG summary tables are not file types in the layouts and are still written directly. So is the read of the ap2Dmodel in `build_littrow`, since ap2Dmodel has no layout.

**Check.**
- The harness cases `cal-detector-13390003`, `cal-bpm-53540002`, `cal-dark-53540002`, `cal-flat-53550017`, `cal-littrow-13400052` and `cal-persist-13400061` were run in one Slurm job, first with the step 3 code (749d4baa) and then with the new code.
- The comparison covers every FITS file of each run, the intermediates (ap2D, apPSF, ...) included, and includes card comments and order. The products are identical. The only differences are the AP3D timing cards and paths that contain the run directory (DARKFILE, BPMFILE, and HISTORY lines).
- The `visit-ap1dvisit-28742` case (plate 28742, 256 products) was run the same way, to check the telluric read. The products are identical. The only differences are the run-directory paths in the visit-row tables (apVisit HDU 11 and apVisitSum), as in step 3.
- The first run of the new code had a bug: the end of the telluric loop was indented into the `else:` of the single-model branch, so no models were loaded. The new loader tests now cover this case.
- Unit tests: 1070 passed and 29 skipped, including new tests for partial reads and for the telluric grid loader (one model, interpolation between two models, and an airmass past the last model).

## 11. Step 4 results, part 2 (2026-12-16)

**What changed.**
- `build_fiber`, `build_sparse`, `build_psf` and `build_modelpsf` (`apred/cal/psfcal.py`) write apFiber, apETrace, apPSF, apSparse and apPSFModel through `dm.write_files`, and `apred/psf.saveepsf` writes apEPSF. The Fiber calibration read in `_reference_positions` goes through `dm`.
- `build_flux` writes apFlux through `dm`, and `build_response` reads only the reference spectrum (`fields=["refspec"]`). apResponse has no layout and is still written directly.
- `wave.save_apWave` (apWave, which also writes the daily wave solution), `fpi.save_fpiwave` (apWaveFPI) and `cal/telluric._write_telluric` (apTelluric) write through `dm`. `cal/telluric._load_wave_grid` reads the apWave wavelengths through `dm`.
- New `dm.from_hdus(kind, hdus, values)`: a container from the HDUs a writer built, with the data from `values` and the headers from the HDUs. `save_apWave` and `save_fpiwave` set EXTNAME after the data, without a comment, and write empty images for missing data. `skycal` reuses the apWave HDUs. With `from_hdus` these writers keep their HDU-building code and only the file write moves to the layout.
- Layout changes, so new files are written as the Python writers write them, with the old names kept as aliases:
  - the apPSF image is `PSF` (alias `PSF IMAGE`);
  - the apFlux median spectrum is `MEDIAN REFERENCE SPECTRUM` (alias `MEDIUM REFERENCE SPECTRUM`);
  - the apFlux RELATIVE FLUX and THROUGHPUT HDUs get their BUNIT cards;
  - the apPSFModel LABELS and X are float32;
  - the apEPSF and apPSF trace tables keep lowercase column names.
- Single-HDU files: astropy's `fits.writeto` drops EXTEND even when the header has it (apETrace, apFiber), but a bare `PrimaryHDU` adds it (apSparse). Each writer gives `dm` a header that matches what it wrote before.

**Not done.**
- **LSF.** The default (native, joint) LSF writer is in `utils/native_lsf.py`, which the `joint-fpi-lsf` branch rewrites. That branch also adds DailyLSF. Converting the LSF writers now would conflict with it, so they go through `dm` after that branch is rebased onto the merged refactor. The LSF reads in `cal/telluric.py` wait with them.
- **Lines.** The `_lines.fits` table from `save_apWave` is still written with `Table.write`.

**Check.**
- Two Slurm jobs ran the step 4 part 1 code (b00d2ced) and then the new code in each job:
  - `cal-fiber-53920003`, `cal-sparse-53550048`, `cal-psf-58190003` and `cal-modelpsf-53550048-53570003`;
  - `cal-flux-58190013`, `cal-wave-58190004`, `cal-dailywave-61381`, `cal-fpi-58190009` and `cal-telluric-61381-53780015`.
- Every FITS file of each run was compared HDU by HDU, including card comments and order. apSparse, apPSFModel, apWave, the daily apWave files (245 files, 0 differences) and apWaveFPI are identical. apPSF, apEPSF, apETrace, apFiber and apFlux differ only in the cards copied from the ap2D header: the AP3D timing cards and the run-directory paths (DARKFILE, BPMFILE, HISTORY).
- The first run found one real difference: apTelluric models were written as float64 instead of float32. For a repeated HDU, `from_hdus` recorded the on-disk dtype under the field name, but the writer looks it up per item (`models[k]`). This is fixed, and the `from_hdus` test now uses float32 models. The rerun of the telluric case (old and new code in one job) gives 47 files with 0 differences.
- Unit tests on Utah: 1076 passed, 29 skipped. Four response and flux tests had built a four-HDU apFlux fixture, which the layout correctly rejects; the fixtures now write a complete apFlux. New tests cover `from_hdus` (apWave with empty images and a table; apTelluric with data in the primary and repeated HDUs) and reading the IDL flux name.

## 12. Step 5 results (2026-12-16)

`ApLoad.read(kind, num=None, chip=None, *, fields=None, download=False, **kwargs)` reads any file type of the layouts into its container:
- With no `chip`, it reads every chip: a `Frame` for frame types, a `ChipSet` for calibrations.
- With `chip`, it reads one container. A file type without chips also gives one container.
- `fields=` reads only some fields, as `dm.read_files` does.
- `download=True` gets the files through `allfile` (sdss_access). DailyWave and Telluric get their names from `products.py` and don't support download.

It is a thin wrapper over `dm.filenames` and `dm.read_files`. As decided (section 6, item 5), ApLoad's existing methods (`frame`, `spectrum`, `cframe`, `wave`, `ap1D`, ...) are unchanged and keep their return types. Moving their callers to `read()` is left for when each caller is next touched. That also fixes the `spectrum()` ap1D fallbacks noted in section 3.

**Check.**
- Unit tests on Utah: 1081 passed, 29 skipped. Five new tests cover a Frame of three chips, one chip with `fields`, a chip the type lacks, a calibration ChipSet, and `download` through `allfile`.
- Read-only check on production files (apo25m, daily). `read("2D", 58190013)` matches `ApLoad.frame` (flux and mask, all chips), `read("1D", ..., chip="b")` matches `ApLoad.spectrum`, and `read("Wave", 58190004, fields=["wavelength"])` matches `ApLoad.wave`. Flux, Wave, DailyWave (61381), PSF and EPSF also read.
- No writer changed, so there are no products to compare.


## 13. Phase 3 results (2026-12-17)

- **Sinc math.** `_safe_sinc`, `sinc_interlaced` and `interlace_pair` moved unchanged from `visit/combine.py` to the new `visit/sinc.py`. `combine.py` imports them from there, and `apogee_drp.apred.visit` still exports them.
- **Dither modules.** The apPlate dither-history script (`apred/dither_history.py`) is now `visit.dither.dither_history(pattern, output, *, plot, verbose)`. It reads RELSHIFT from the PAIR table through `dm` and returns the JD and shift arrays. `apred/dither_history.py` is kept as an alias, so `python -m apogee_drp.apred.dither_history` still works.
- New and changed functions in steps 4 and 5 now have NumPy-style docstrings (numpydoc validation: no problems).

**Check.**
- Unit tests on Utah: 1082 passed, 29 skipped. A new test reads a synthetic apPlate with a PAIR table and an unreadable file.
- ap1dvisit on plan apPlan-28742-61381, with old and new code in the same job: 353 files. The only differences are the run-directory paths in the URI column of the apVisit and apVisitSum files.
- `dither.dat` from the old `main()`, the new `dither_history` and the alias are byte-identical on the run's real apPlate file. The unreadable file is skipped by all three.

## 14. Step 4 results, LSF (2026-12-18)

Done on `joint-fpi-lsf` after merging `daily` into it.

- **Writers.** Both apLSF writers go through `dm.from_hdus("LSF", ...)` and `dm.write_files`: `cal/lsf.py:_write_chip` and the native writer in `utils/native_lsf.py`. The native writer builds the reference LSFs and DailyLSF and still writes to a temporary file and renames it.
- **`from_hdus`** now handles two more cases:
  - The writer puts the first data array in the primary HDU, but the layout's primary is empty. The Python apLSF files have LSFPARS there. The container then gets `io.primary_offset = -1`, as on reading.
  - The writer adds HDUs after the layout's own: GLOBAL_LSF, FIBER_STATUS, PROJECTION_QA and DAILY_LSF. They are kept unchanged in `io.extra_hdus`, deep-copied so that their card order and data stay as built.
- **Reads.** `cal/telluric._load_lsf` reads both forms through `dm`: the Python form (LSFPARS in the primary) and IDL's (empty primary, LSFPARS, LSF ARRAY). The unused `_load_lsf_array` is removed; for an IDL file it read LSFPARS instead of LSF ARRAY.
- **Not changed.** The per-night LSF_MONITOR table and the global-model file still write FITS directly, because they are not apLSF files.

**Check.**
- Local byte comparison of each writer's HDUs written directly against through `dm`: identical, checksums included. Reads of the Python and IDL forms match the raw arrays.
- Unit tests on Utah: 1129 passed, 29 skipped, against 1087 for `daily` 36fc9994. A new test covers `from_hdus` with primary data and extra tables.
- Known gap: reading an apLSF that has extra tables and writing it back is not byte-identical. The reader rebuilds those tables. No pipeline step rewrites an apLSF it has read.
