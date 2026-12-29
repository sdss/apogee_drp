"""DailyLSF: a night's LSF, the reference LSF with each fiber's width updated.

The reference LSF (apLSF-<chip>-<frame>, from the calibration list) sets the
shape of every fiber's line profile. A DailyLSF (apLSF-<chip>-<MJD>) keeps that
shape and adds a constant a_k to sigma on each chip k (the wing sigma follows
by the same fraction; see :func:`apogee_drp.utils.joint_lsf.adjusted_width_lsf`).
The polynomial orders are unchanged, so the files have the standard apLSF
layout and every reader works unchanged.

How a_k is found, as for the daily wavelength solution (DailyWave):

1. **Measure each night** (:func:`measure_lsf_night`): fit a_k per fiber from
   the night's FPI exposures, or, if there are none, from its arcs (ThArNe and
   UNe, all species). Results go to a small per-night table,
   apLSFMon-<FPI|ARC>-<refid>-<MJD>.fits, next to the reference apLSF.
2. **Relative to the reference night.** Each measurement has the same
   measurement on the reference LSF's own night subtracted (FPI from FPI, arcs
   from arcs). Constant biases of each source (etalon width, arc line widths)
   cancel, and on the reference night the DailyLSF equals the reference.
3. **Combine nearby nights** (:func:`build_dailylsf`): the 7 nights nearest the
   MJD within +-10 days that use the same reference and have a usable
   measurement (as DailyWave uses the 7 nearest nights with arcs), never
   across a confirmed jump in the width. Per fiber and chip, the weighted
   median of the relative a_k (arc nights count less than FPI nights).
4. **Write** apLSF-<chip>-<MJD>: the reference models with the combined
   a_k (fibers no night measured get their chip's median fractional
   change), and a DAILY_LSF table of the offsets, nights and sources.

DailyLSF is switched off by default (:func:`apogee_drp.dailylsf_enabled`);
when it is on, ``makecal --dailylsf <mjd>`` builds it with the reference
LSF valid on that night.

Example
-------
>>> from apogee_drp.apred.cal.dailylsf import build_dailylsf
>>> build_dailylsf(61398, 53780015, load=load,   # doctest: +SKIP
...                reference_of=lambda night: 53780015)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from ... import datamodel as dm
from ...utils import numerics

__all__ = [
    "measure_lsf_night", "read_monitor", "monitor_path", "select_window",
    "combine_window", "build_dailylsf",
    "WINDOW_NIGHTS", "SEARCH_DAYS", "JUMP_FRACTION",
]

WINDOW_NIGHTS = 7          # nights combined, as DailyWave
SEARCH_DAYS = 10           # how far from the MJD to look, as DailyWave
JUMP_FRACTION = 0.005      # chip-median width change that counts as a jump
SOURCE_WEIGHTS = {"FPI": 1.0, "ARC": 1.0 / 2.5**2}  # arcs are ~2.5x noisier
MIN_FIBER_FRACTION = 0.5   # fibers measured, for a night to count
MIN_LINE_FRACTION = 0.8    # night's median line count vs the reference night's
DEFAULT_ETALON_FWHM_KMS = 1.3
MAX_FPI_PER_NIGHT = 4      # FPI exposures fit per night, spread over the night
MAX_ARC_PER_NIGHT = 4      # arcs fit together per night, both lamps
CHIPS = ("a", "b", "c")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _triplet(load, root, num, mjd=None):
    """The a/b/c files of an exposure-numbered product."""
    return [str(load.filename(root, num=int(num), mjd=mjd, chip=c)) for c in CHIPS]


def _spectrum_files(load, num, mjd=None):
    """An exposure's unfluxed spectra: its ap1X, else its ap1D (older
    nights).  If it has neither, the ap1D names (which do not exist)."""
    from .extraction import uncalibrated_files
    files = uncalibrated_files(load, num, mjd=mjd)
    return files if files is not None else _triplet(load, "1D", num, mjd)


def monitor_path(load, refid, mjd, source):
    """Path of the per-night measurement table (next to the reference apLSF)."""
    lsfdir = Path(load.filename("LSF", num=int(refid), chip="a")).parent
    return lsfdir / f"{load.prefix}LSFMon-{source}-{int(refid)}-{int(mjd)}.fits"


def _spread(items, n):
    """Up to n items spread evenly over the list (first and last kept)."""
    if len(items) <= n:
        return list(items)
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))]


def _night_exposures(load, mjd):
    """FPI and arc exposures of a night: list of (num, exptype, arctype)."""
    from ...utils import info
    try:
        expinfo = info.expinfo(observatory=load.observatory, mjd5=int(mjd), fieldinfo=False)
    except Exception:
        return []
    if expinfo is None or len(expinfo) == 0:
        return []
    out = []
    for row in expinfo:
        exptype = str(row["exptype"]).strip().upper()
        arctype = str(row["arctype"]).strip().upper() if "arctype" in row.dtype.names else ""
        out.append((int(row["num"]), exptype, arctype))
    return out


# ---------------------------------------------------------------------------
# Per-night measurement
# ---------------------------------------------------------------------------

_WORK = {}


def _fit_fiber(fiber):
    """Measure a_k of one fiber on one night (run in a worker process)."""
    from ...utils.joint_lsf import fit_fpi_width_update
    from ...utils.arc_lsf import fit_arc_width_update

    work = _WORK
    model = work["reference"].models.get(fiber)
    if model is None:
        return fiber, "NO_REFERENCE", None
    if model.diagnostics.get("filled", False):
        return fiber, "FILLED_REFERENCE", None
    results = []
    errors = []
    try:
        if work["source"] == "FPI":
            etalon = model.diagnostics.get("joint_fpi", {}).get(
                "fwhm_kms_at_reference", work["etalon"])
            if etalon is None or not np.isfinite(etalon):
                etalon = work["etalon"]
            for files in work["groups"]:
                try:
                    updated, _ = fit_fpi_width_update(
                        model, files, etalon_fwhm_kms=float(etalon), fiber=fiber,
                        observatory=work["observatory"])
                    info = updated.diagnostics["fpi_width_update"]
                    results.append(info)
                except Exception as exc:  # one bad exposure should not lose the night
                    errors.append(repr(exc)[:80])
        else:
            updated, _ = fit_arc_width_update(
                model, work["groups"], fiber=fiber,
                wavelength_files=work["wavelengths"])
            results.append(updated.diagnostics["arc_width_update"])
    except Exception as exc:
        errors.append(repr(exc)[:80])
    if not results:
        return fiber, ("FAILED: " + "; ".join(errors))[:120], None
    a = np.median([np.asarray(r["scale_coefficients"], float)[:, 0] for r in results], axis=0)
    scale = np.median([r["chip_scales"] for r in results], axis=0)
    return fiber, "OK", dict(
        a=a, scale=scale,
        nlines=int(np.median([r["training_lines"] for r in results])),
        chi2=float(np.median([r["train_reduced_chisq"] for r in results])),
        nexp=len(results),
    )


def measure_lsf_night(mjd, *, load, refid, source, reference=None, nproc=1,
                      clobber=False, verbose=False):
    """Measure every fiber's per-chip sigma offset a_k on one night.

    Parameters
    ----------
    mjd : int
        The night.
    load : ApLoad
    refid : int
        Reference LSF ID (the apLSF frame number).
    source : {"FPI", "ARC"}
        Up to MAX_FPI_PER_NIGHT FPI exposures spread over the night (each fit
        separately, then the median), or up to MAX_ARC_PER_NIGHT ThArNe and
        UNe arcs fit together, with the night's DailyWave wavelengths.
    reference : NativeLSFCalibration, optional
        The reference, if already read.
    nproc : int, optional
        Worker processes.
    clobber : bool, optional
        Remeasure even if the table exists.

    Returns
    -------
    monitor : dict
        See :func:`read_monitor`; ``None`` if the night has no usable
        exposures of this source (nothing is written then).
    """
    from ...utils.native_lsf import NativeLSFCalibration

    source = source.upper()
    if source not in SOURCE_WEIGHTS:
        raise ValueError("source must be 'FPI' or 'ARC'")
    path = monitor_path(load, refid, mjd, source)
    if path.exists() and not clobber:
        return read_monitor(path)
    exposures = _night_exposures(load, mjd)
    if source == "FPI":
        nums = [n for n, e, _ in exposures if e == "FPI"]
        groups = [_spectrum_files(load, n, mjd) for n in nums]
        keep = [all(os.path.exists(f) for f in g) for g in groups]
        nums = _spread([n for n, k in zip(nums, keep) if k], MAX_FPI_PER_NIGHT)
        groups = [_spectrum_files(load, n, mjd) for n in nums]
        wavelengths = None
    else:
        # Wavelengths: the night's DailyWave, valid for every fiber (a single
        # arc's own apWave is often valid for only a few fibers). Its small
        # dither offset from each arc is absorbed by each line's free center.
        wavelengths = [str(f) for f in load.product_files("dailywave", int(mjd))]
        nums = [n for n, e, arc in exposures if e == "ARCLAMP" and arc in ("UNE", "THAR")]
        if not all(os.path.exists(f) for f in wavelengths):
            nums = []
        groups = [_spectrum_files(load, n, mjd) for n in nums]
        keep = [all(os.path.exists(f) for f in g) for g in groups]
        lamps = {n: arc for n, e, arc in exposures}
        usable = [n for n, k in zip(nums, keep) if k]
        thar = _spread([n for n in usable if lamps[n] == "THAR"], MAX_ARC_PER_NIGHT // 2)
        une = _spread([n for n in usable if lamps[n] == "UNE"], MAX_ARC_PER_NIGHT // 2)
        nums = sorted(thar + une)
        groups = [_spectrum_files(load, n, mjd) for n in nums]
    if not groups:
        if verbose:
            print(f"{mjd}: no usable {source} exposures")
        return None
    if reference is None:
        reference = NativeLSFCalibration.read(_triplet(load, "LSF", refid)[0])
    _WORK.clear()
    _WORK.update(reference=reference, source=source, groups=groups,
                 wavelengths=wavelengths, etalon=DEFAULT_ETALON_FWHM_KMS,
                 observatory="lco" if load.telescope.startswith("lco") else "apo")
    fibers = list(range(1, 301))
    if nproc > 1:
        from multiprocessing import get_context
        with get_context("fork").Pool(int(nproc)) as pool:
            results = pool.map(_fit_fiber, fibers)
    else:
        results = [_fit_fiber(f) for f in fibers]
    _WORK.clear()
    ok = write_monitor(path, results, mjd=mjd, refid=refid, source=source, frames=nums)
    if verbose:
        print(f"{mjd}: {source} measured {ok} fibers -> {path}")
    return read_monitor(path)


def write_monitor(path, results, *, mjd, refid, source, frames):
    """Write a per-night measurement table (apLSFMon) through the datamodel.

    Parameters
    ----------
    path : Path
    results : list of (fiber, status, result)
        result is None for an unmeasured fiber, else a dict with a (3,),
        scale (3,), nlines, chi2 and nexp.
    mjd, refid : int
    source : {"FPI", "ARC"}
    frames : list of int
        The exposures measured.

    Returns
    -------
    nfibok : int
        Fibers with status OK.
    """
    rows = []
    for fiber, status, r in results:
        if r is None:
            rows.append((fiber, status, np.full(3, np.nan), np.full(3, np.nan), 0, np.nan, 0))
        else:
            rows.append((fiber, status, r["a"], r["scale"], r["nlines"], r["chi2"], r["nexp"]))
    table = Table(rows=rows, names=["FIBER", "STATUS", "SIGMA_OFFSET", "SCALE",
                                    "NLINES", "CHI2", "NEXP"])
    table["SIGMA_OFFSET"].unit = "pixel"
    ok = table["STATUS"] == "OK"
    header = fits.Header()
    header["MJD"] = int(mjd)
    header["REFLSF"] = int(refid)
    header["SOURCE"] = source
    header["FRAMES"] = ",".join(str(n) for n in frames)
    header["NFIBOK"] = int(ok.sum())
    header["MEDLINES"] = float(np.median(table["NLINES"][ok])) if ok.any() else 0.0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    dm.write_files(dm.LSFMonitor(monitor=table, header=header), "LSFMon", str(path),
                   overwrite=True, checksum=True)
    return int(ok.sum())


def read_monitor(path):
    """Read a per-night measurement table.

    Returns
    -------
    monitor : dict
        mjd, refid, source, frames, nfibok, medlines, and per fiber row
        (fiber ID 1-300 at index fiber - 1): offset (300, 3) in native
        pixels (NaN where not measured), status (300,).
    """
    mon = dm.read_files("LSFMon", str(path))
    head, t = mon.header, mon.monitor
    offset = np.full((300, 3), np.nan)
    status = np.full(300, "NOT_MEASURED", dtype=object)
    for r in t:
        offset[int(r["fiber"]) - 1] = r["sigma_offset"]
        status[int(r["fiber"]) - 1] = str(r["status"]).strip()
    return dict(
        mjd=int(head["MJD"]), refid=int(head["REFLSF"]), source=str(head["SOURCE"]),
        frames=str(head["FRAMES"]), nfibok=int(head["NFIBOK"]),
        medlines=float(head["MEDLINES"]), offset=offset, status=status,
    )


# ---------------------------------------------------------------------------
# Combining nights
# ---------------------------------------------------------------------------

def _usable(monitor, baseline, nfibers):
    """A night counts if enough fibers were measured and it saw enough lines."""
    return (
        monitor is not None and baseline is not None
        and monitor["nfibok"] >= MIN_FIBER_FRACTION * nfibers
        and monitor["medlines"] >= MIN_LINE_FRACTION * baseline["medlines"]
    )


def select_window(target, nights, fractions, *, nwindow=WINDOW_NIGHTS,
                  jump=JUMP_FRACTION):
    """Choose the nights to combine for ``target``.

    Parameters
    ----------
    target : int
        MJD of the DailyLSF.
    nights : sequence of int
        Candidate nights with a usable measurement (any order).
    fractions : sequence of array (3,)
        Chip-median fractional width change of each night (relative to the
        reference), used to find jumps.
    nwindow : int
        Nights to keep.
    jump : float
        Fractional change between consecutive nights that, if the next night
        confirms it, splits the nights.

    Returns
    -------
    chosen : list of int
        The nights used, sorted.
    cuts : list of int
        MJDs at which a jump was found (first night after the jump).
    """
    nights = np.asarray(nights, int)
    if len(nights) == 0:
        return [], []
    order = np.argsort(nights)
    nights = nights[order]
    f = np.asarray(fractions, float)[order]
    cuts = []
    segment = np.zeros(len(nights), int)
    for i in range(len(nights) - 2):
        # A jump between nights i and i+1: nights i+1 and i+2 agree with each
        # other and both differ from night i (and from i-1, if there is one) by
        # more than ``jump`` in the same chip. A one-night outlier is not a
        # jump, and the newest night alone cannot start one (it needs the
        # next night to confirm it).
        before = [f[i]] + ([f[i - 1]] if i > 0 else [])
        after = [f[i + 1], f[i + 2]]
        differs = np.all([np.abs(x - y) > jump for x in after for y in before], axis=0)
        agree = np.abs(f[i + 1] - f[i + 2]) <= jump
        if np.any(differs & agree):
            cuts.append(int(nights[i + 1]))
            segment[i + 1:] += 1
    # Segment of the target: its own night, else the nearest night.
    nearest = int(np.argmin(np.abs(nights - target) + 1e-3 * (nights > target)))
    same = segment == segment[nearest]
    pool = nights[same]
    pick = pool[np.argsort(np.abs(pool - target) + 1e-3 * (pool > target), kind="stable")][:nwindow]
    return sorted(int(m) for m in pick), cuts


def combine_window(relative, sources):
    """Per fiber and chip, the weighted median of the nights' relative offsets.

    Parameters
    ----------
    relative : array (nnight, 300, 3)
        Relative a_k of each night (NaN where not measured).
    sources : sequence of str
        "FPI" or "ARC" for each night.

    Returns
    -------
    offset : array (300, 3)
        NaN where no night measured the fiber.
    nnight : array (300,)
        Nights that measured each fiber.
    """
    relative = np.asarray(relative, float)
    weights = [SOURCE_WEIGHTS[s] for s in sources]
    offset = numerics.weighted_median(relative, weights)
    nnight = np.sum(np.all(np.isfinite(relative), axis=2), axis=0)
    return offset, nnight


# ---------------------------------------------------------------------------
# The product
# ---------------------------------------------------------------------------

def _sigma_centers(model):
    """Reference sigma at each chip center (native pixels)."""
    from numpy.polynomial import chebyshev as cheb
    centers = np.asarray(model.chip_offsets, float) + (model.npix - 1) / 2
    return cheb.chebval((centers - model.origin) / model.scale, model.coefficients[0])


def build_dailylsf(mjd, refid, *, load, reference_of, nproc=1, clobber=False,
                   remeasure=False, verbose=False):
    """Build the DailyLSF (apLSF-<chip>-<MJD>) of one night.

    Parameters
    ----------
    mjd : int
        The night.
    refid : int
        Reference LSF of the night (calibration list ``lsf`` row).
    load : ApLoad
    reference_of : callable
        reference_of(mjd) -> reference LSF ID of any night; nights with a
        different reference are not combined.
    nproc : int, optional
        Worker processes for the measurements.
    clobber : bool, optional
        Rewrite the DailyLSF if it exists.
    remeasure : bool, optional
        Remeasure the per-night tables even if they exist.

    Returns
    -------
    files : list of str
        The three apLSF files written.
    """
    from ...utils.native_lsf import NativeLSFCalibration
    from ...utils.joint_lsf import ChipAdjustedLSF

    # Nothing to do if it exists (unless clobber); the night's DailyWave
    #  gives the wavelength grid and must exist
    mjd, refid = int(mjd), int(refid)
    outputs = [str(f) for f in load.product_files("dailylsf", mjd)]
    if all(os.path.exists(f) for f in outputs) and not clobber:
        if verbose:
            print("DailyLSF", mjd, "already made")
        return outputs
    wavefiles = [str(f) for f in load.product_files("dailywave", mjd)]
    if not all(os.path.exists(f) for f in wavefiles):
        raise FileNotFoundError(f"DailyWave {mjd} is needed for the DailyLSF wavelength grid")
    reference = NativeLSFCalibration.read(_triplet(load, "LSF", refid)[0])
    nfibers = len(reference.models)
    refmjd = int(load.cmjd(refid))

    def measure(night, source):
        return measure_lsf_night(night, load=load, refid=refid, source=source,
                                 reference=reference, nproc=nproc,
                                 clobber=remeasure, verbose=verbose)

    # 2. The baselines: the measurements on the reference LSF's own night
    baselines = {s: measure(refmjd, s) for s in ("FPI", "ARC")}
    for s, b in baselines.items():
        if b is not None and b["nfibok"] < MIN_FIBER_FRACTION * nfibers:
            baselines[s] = None
    if all(b is None for b in baselines.values()):
        raise RuntimeError(f"No usable FPI or arc measurement on the reference night {refmjd}")

    # The reference sigma of each fiber and chip, for fractional changes
    sigma = np.full((300, 3), np.nan)
    for f, m in reference.models.items():
        sigma[f - 1] = _sigma_centers(m)

    # 1-2. Measure the nearby nights with the same reference, relative to
    #  the baseline.  Candidate nights, nearest first; FPI preferred, arcs
    #  otherwise.
    candidates = sorted(
        (m for m in range(mjd - SEARCH_DAYS, mjd + SEARCH_DAYS + 1)
         if reference_of(m) == refid),
        key=lambda m: (abs(m - mjd), m > mjd))
    nights, sources, relative, fractions = [], [], [], []
    for night in candidates:
        if len(nights) >= WINDOW_NIGHTS + 2:  # a little extra to find jumps
            break
        for source in ("FPI", "ARC"):
            base = baselines[source]
            if base is None:
                continue
            monitor = measure(night, source)
            if not _usable(monitor, base, nfibers):
                continue
            rel = monitor["offset"] - base["offset"]
            nights.append(night)
            sources.append(source)
            relative.append(rel)
            fractions.append(np.nanmedian(rel / sigma, axis=0))
            break
    # 3. Choose the nights (not across a jump) and combine them
    chosen, cuts = select_window(mjd, nights, fractions)
    if not chosen:
        raise RuntimeError(f"No usable FPI or arc measurements within {SEARCH_DAYS} days of {mjd}")
    use = [nights.index(m) for m in chosen]
    offset, nnight = combine_window([relative[i] for i in use], [sources[i] for i in use])

    # Fibers no night measured (e.g. filled reference models) get the median
    # fractional change of the measured fibers on each chip.
    measured = np.all(np.isfinite(offset), axis=1)
    chip_median = (np.nanmedian(offset[measured] / sigma[measured], axis=0)
                   if measured.any() else np.zeros(3))
    # 4. Each fiber's reference model with its offset added
    models, status, flags = {}, {}, []
    for fiber in range(1, 301):
        model = reference.models.get(fiber)
        if model is None:
            flags.append("NO_REFERENCE")
            continue
        a = offset[fiber - 1]
        if np.all(np.isfinite(a)):
            flag = "OK"
        else:
            a = chip_median * sigma[fiber - 1]
            offset[fiber - 1] = a
            flag = "CHIP_MEDIAN"
        updated = ChipAdjustedLSF(model, a[:, None], True)
        updated.diagnostics = dict(model.diagnostics, dailylsf=dict(
            mjd=mjd, reference=refid, sigma_offset=a.tolist(), status=flag))
        models[fiber] = updated
        status[fiber] = reference.status.get(fiber, "OK")
        flags.append(flag)

    calibration = NativeLSFCalibration(models, status, dict(
        reference.provenance, dailylsf=dict(
            mjd=mjd, reference=refid, nights=chosen,
            sources=[sources[i] for i in use], cuts=cuts)))
    # The DAILY_LSF table, then write the three chip files
    table = Table()
    table["FIBER"] = np.arange(1, 301)
    table["SIGMA_OFFSET"] = np.where(np.isfinite(offset), offset, 0.0)
    table["SIGMA_OFFSET"].unit = "pixel"
    table["FRAC_CHANGE"] = np.where(np.isfinite(offset), offset / sigma, 0.0)
    table["NNIGHT"] = nnight
    table["STATUS"] = flags
    daily = fits.BinTableHDU(table, name="DAILY_LSF")
    daily.header["REFLSF"] = refid
    daily.header["REFMJD"] = refmjd
    daily.header["NIGHTS"] = ",".join(map(str, chosen))
    daily.header["SOURCES"] = ",".join(sources[i] for i in use)
    daily.header["JUMPCUTS"] = ",".join(map(str, cuts))
    daily.header["NWINDOW"] = WINDOW_NIGHTS
    calibration.write(
        wavefiles, outputs, overwrite=True, extra_hdus=[daily],
        header_cards={"LSFTYPE": ("DAILY", "DailyLSF: reference with daily width"),
                      "REFLSF": (refid, "Reference LSF ID"),
                      "LSFMJD": (mjd, "MJD of this DailyLSF")})
    if verbose:
        frac = np.nanmedian(table["FRAC_CHANGE"], axis=0)
        print(f"DailyLSF {mjd}: nights {chosen} ({','.join(sources[i] for i in use)}), "
              f"median width change a/b/c " + " ".join(f"{100 * x:+.2f}%" for x in frac))
    return outputs
