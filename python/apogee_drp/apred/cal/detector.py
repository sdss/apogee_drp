"""Build the APOGEE detector calibration (apDetector): the Python version of IDL ``mkdet.pro``.

The detector calibration holds, for each chip and each of its four
512-column readout channels, the gain (e-/DN), the read noise (e-) and the
linearity correction.  ap3d uses it to compute the variance and to correct
the ramps for non-linearity (``ap3d._apply_linearity``).  ``makecal --det <id>``
calls :func:`build_detector` with the ``linid`` column of the detector's
row in the master calibration file.

What :func:`build_detector` does
--------------------------------
1. The linearity: with a ``linid`` (a flat-lamp exposure with many reads),
   measures it with :func:`measure_linearity`:

   a. reads and reference-corrects the raw ramp of each chip;
   b. samples rate against counts in 64 boxes per chip
      (:func:`sample_linearity`) and writes them to
      apLinearity-<linid>.dat (as mklinearity.pro, the fit reads the
      rounded values back);
   c. fits the relative rate as a quadratic in counts
      (:func:`fit_linearity`).

   Without one, the correction is 1 (no correction).
2. The gain and read noise: by default (``gain="fixed"``) fixed values per
   observatory and chip (``DETECTOR_CONSTANTS``), as in mkdet.pro.  With
   ``gain="measured"`` the gain is the measured per-amplifier value from
   ``data/cal/detector_gain.yml`` (:func:`load_measured_gain`; built by
   ``bin/mkgaintable`` with :mod:`.gain`).
3. Writes apDetector-<chip>-<id> (same values for all four channels with
   the fixed gain; per-channel gains with the measured one).

The module also has the detector tools that are not part of the build:
:func:`aplincorr` (the IDL ``aplincorr`` linearity correction of one row),
:func:`getrn` and :func:`rnhtml` (read noise from pairs of darks) and
:func:`noise` (photon-transfer analysis).  The linearity correction is
switched off in production; this only builds the product.

Example
-------
>>> from apogee_drp.apred.cal.detector import build_detector
>>> build_detector(13390003, linid=0, apred="daily",   # doctest: +SKIP
...                telescope="apo25m")
"""

from __future__ import annotations

import os
import time
import numpy as np
from astropy.io import fits
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence
from ... import datamodel as dm
from ...datamodel.calibration import Detector
from ...utils import apload, apzip, lock, numerics, utils
from .utils import file_build_lock, product_build_lock

__all__ = ["LINEARITY_DTYPE", "aplincorr", "build_detector", "load_measured_gain",
           "measure_gain", "measure_ramp_linearity", "measure_reference_coupling",
           "fit_linearity", "fowler_sample", "getrn", "measure_linearity",
           "noise", "rnhtml", "sample_linearity"]

CHIPS = ("a", "b", "c")

LINEARITY_DTYPE = np.dtype([
    ("read", np.int32), ("chip", np.int16), ("ix", np.int16),
    ("iy", np.int16), ("counts", np.float64), ("rate", np.float64),
    ("instantaneous_rate", np.float64),
])


# The fixed gain (e-/DN) and read noise (DN) of each chip, by observatory,
#  as in mkdet.pro
DETECTOR_CONSTANTS = {"apo": (1.9, {"a":13.0, "b":11.0, "c":10.0}),
                      "lco": (3.0, {"a":7.0, "b":8.0, "c":4.0})}

DETECTOR_GAIN_FILE = Path(__file__).resolve().parents[4] / "data" / "cal" / "detector_gain.yml"


def frame_mjd(frameid: int) -> int:
    """MJD of an APOGEE exposure number (its first digits count days from MJD 55562)."""
    return int(frameid) // 10000 + 55562


def load_measured_gain(observatory: str, chip: str, mjd: int,
                       path: str | Path | None = None) -> dict:
    """Measured per-amplifier conversion gain of one chip at one MJD.

    The table (``data/cal/detector_gain.yml``) holds, per observatory, epochs
    bounded by hardware changes (MJD ranges, inclusive) and, per chip, the
    conversion gain of amps 1-4 in electrons/ADU (IPC-free: from the variance
    plus the neighbour covariances of second differences of internal-flat
    ramps, linearity-corrected), the IPC factor ``ipc`` (variance gain /
    conversion gain - 1), the night-to-night ``spread`` and the epoch's
    ``systematic`` uncertainty (fractional).

    Returns a dict with ``gain``, ``ipc``, ``spread`` (float arrays of 4),
    ``systematic``, ``mjd`` ([start, end]), ``note`` and ``nights``.
    Raises ``ValueError`` if no epoch covers ``mjd``.
    """
    import yaml
    obs = {"apo": "apo", "lco": "lco"}[observatory[:3].lower()]
    with open(path or DETECTOR_GAIN_FILE) as fh:
        table = yaml.safe_load(fh)
    for epoch in table["sites"][obs]:
        lo, hi = epoch["mjd"]
        if lo <= int(mjd) <= hi:
            c = epoch[chip]
            return {"gain": np.asarray(c["gain"], float), "ipc": np.asarray(c["ipc"], float),
                    "spread": np.asarray(c.get("spread", [0.0] * 4), float),
                    "systematic": float(epoch.get("systematic", 0.0)), "mjd": [lo, hi],
                    "note": str(epoch.get("note", "")), "nights": list(epoch.get("nights", []))}
    raise ValueError(f"no measured gain for {obs} at MJD {mjd}")

def sample_linearity(cube: np.ndarray, chip: int, *, nskip: int = 4,
                     reference_counts: float = 3000.0) -> np.ndarray:
    """Measure how the count rate changes with counts in one flat ramp.

    Python version of the measurement loop in IDL ``mklinearity.pro``.  A
    non-linear detector collects fewer counts per read as the pixel fills,
    so the measured rate drops as the counts rise.  This samples that
    curve at 64 places on the chip:

    1. Take 11x11-pixel boxes on an 8x8 grid, at x and y = 24, 274, 524,
       ..., 1774 (``ix``, ``iy`` = 0, 5, ..., 35).
    2. For reads 2, 2+nskip, 2+2*nskip, ..., get the median counts in the
       box relative to read 1, and the mean rate since read 1, (counts) /
       (read - 1).  The counts are then scaled by (read+1)/(read-1) to
       estimate the counts since the (unseen) reset, i.e. as if read 0
       were zero.  Also record the instantaneous rate, read minus
       previous read.
    3. Fit rate against counts with a quadratic, using reads with counts
       within 2000 of ``reference_counts``, and divide all rates by the
       fitted rate at ``reference_counts``.  So a perfectly linear
       detector gives 1 everywhere.  Boxes with 2 or fewer such reads, or
       whose reads do not bracket ``reference_counts``, are skipped.

    Parameters
    ----------
    cube : ndarray, shape (nread, ny, nx)
        Reference-corrected ramp of a bright internal flat, in counts
        (ny and nx at least 1984).  At least 4 reads.
    chip : int
        Chip index (0, 1, 2 for a, b, c).  Only stored in the output.
    nskip : int, optional, keyword-only
        Use every ``nskip``-th read, starting at read 2.  Default 4.
    reference_counts : float, optional, keyword-only
        Counts at which the rate is normalized to 1.  Default 3000.

    Returns
    -------
    measurements : structured ndarray of LINEARITY_DTYPE
        One row per (box, read) used: ``read``, ``chip``, ``ix``, ``iy``,
        ``counts`` (estimated counts since reset), ``rate`` (mean rate
        relative to the reference rate) and ``instantaneous_rate`` (also
        relative).  Empty if no box qualifies.

    Raises
    ------
    ValueError
        If ``cube`` is too small or has fewer than 4 reads, or
        ``nskip`` < 1.
    """
    data = np.asarray(cube)
    if data.ndim != 3 or data.shape[1] < 1984 or data.shape[2] < 1984:
        raise ValueError("cube must have shape (nread, >=1984, >=1984)")
    if data.shape[0] < 4:
        raise ValueError("at least four reads are required")
    if nskip < 1:
        raise ValueError("nskip must be positive")

    records = []
    reads = np.arange(2, data.shape[0], nskip, dtype=int)
    reference_counts = np.float32(reference_counts)
    for ix in range(0, 40, 5):
        x1 = 24 + ix * 50
        for iy in range(0, 40, 5):
            y1 = 24 + iy * 50
            # IDL ix1:ix2 and iy1:iy2 are inclusive: 11 × 11 pixels.
            region = np.asarray(data[:, y1:y1 + 11, x1:x1 + 11],
                                dtype=np.float32)
            counts = np.zeros(len(reads), dtype=np.float32)
            rates = np.zeros(len(reads), dtype=np.float32)
            instantaneous_rates = np.zeros(len(reads),dtype=np.float32)

            for index, read in enumerate(reads):
                counts[index] = np.median( region[read] - region[1] )
                rates[index] = counts[index] / np.float32(read - 1)
                # Correct to the nominal zero read after calculating rate.
                counts[index] *= ( np.float32(read + 1) /
                                   np.float32(read - 1) )
                instantaneous_rates[index] = np.median(region[read] -
                                                       region[read - 1] )
            use = ( (counts > reference_counts - np.float32(2000.0)) &
                    (counts < reference_counts + np.float32(2000.0)) )
            if np.count_nonzero(use) <= 2:
                continue
            # mklinearity.pro requires measurements to bracket cref.
            if ( np.min(counts[use]) > reference_counts or
                 np.max(counts[use]) < reference_counts ):
                continue
            local = np.polynomial.polynomial.polyfit(counts[use], rates[use], 2)
            reference_rate = np.polynomial.polynomial.polyval(reference_counts, local)
            if not np.isfinite(reference_rate) or reference_rate == 0:
                continue
            for read, count, rate, instantaneous in zip(reads, counts,
                                                        rates, instantaneous_rates):
                records.append((read, chip, ix, iy, count, rate /
                                reference_rate, instantaneous / reference_rate) )
    return np.asarray(records, dtype=LINEARITY_DTYPE)


def fit_linearity(measurements: np.ndarray, *, telescope: str = "apo25m",
                  minread: int = 2, order: int = 2) -> np.ndarray:
    """Fit the linearity curve: relative rate as a polynomial in counts.

    The result is the correction used by :func:`aplincorr`, which divides
    the counts by ``c0 + c1*counts + c2*counts**2``.  As in IDL
    ``mklinearity.pro``, only some boxes are used: those with ``iy`` < 50
    (all of them) for every chip, except at APO where chip b uses none
    (``iy`` < 0) and chip c only ``iy`` < 18.  Of those, rows with
    ``read`` >= ``minread``, counts < 50000 and finite counts and rate are
    fit.

    Parameters
    ----------
    measurements : structured ndarray
        Output of :func:`sample_linearity` (or the measurement file
        written by :func:`measure_linearity`).  Must have the
        LINEARITY_DTYPE fields.
    telescope : str, optional, keyword-only
        Telescope, used for the APO box selection above.  Default
        ``"apo25m"``.
    minread : int, optional, keyword-only
        Smallest read number used.  Default 2.
    order : int, optional, keyword-only
        Polynomial order.  Default 2.

    Returns
    -------
    coefficients : ndarray of float, shape (order+1,)
        Polynomial coefficients, constant term first: rate/rate_ref =
        c0 + c1*counts + c2*counts**2.

    Raises
    ------
    ValueError
        If fields are missing or there are not more than ``order``
        usable measurements.
    """
    data = np.asarray(measurements)
    required = set(LINEARITY_DTYPE.names)
    if data.dtype.names is None or not required.issubset(data.dtype.names):
        raise ValueError(f"measurements must contain fields {sorted(required)}")
    selected = np.zeros(len(data), dtype=bool)
    for chip in range(3):
        ymax = 50
        if telescope.startswith("apo") and chip == 1:
            ymax = 0
        elif telescope.startswith("apo") and chip == 2:
            ymax = 18
        selected |= (data["chip"] == chip) & (data["iy"] < ymax)
    selected &= ((data["read"] >= minread) & (data["counts"] < 50_000)
                 & np.isfinite(data["counts"]) & np.isfinite(data["rate"]))
    if selected.sum() <= order:
        raise ValueError("not enough valid linearity measurements for the fit")
    return np.polynomial.polynomial.polyfit(
        data["counts"][selected], data["rate"][selected], order)


def _read_and_correct_ramp( filename, *, apred, nread, unlock=False, ):
    """Load and reference-correct a raw ramp for linearity measurement."""
    from ..ap3d import load_raw_ramp, reference_correct
    temporary_directory = Path(utils.localdir()) / apred
    cube, header = load_raw_ramp(filename, max_read=nread,
                                 temporary_directory=temporary_directory, unlock=unlock)
    corrected, _, _, _ = reference_correct(cube, header, indiv=0, cds=True)
    return corrected


def measure_linearity(frameid: int, *, apred: str = "daily",
                      telescope: str = "apo25m", chip: int | None = None,
                      nread: int | None = None, minread: int = 2,
                      order: int = 2, nskip: int = 4,
                      clobber: bool = False, unlock: bool = False,
                      verbose: bool = False,
                      ramp_reader: Callable[..., np.ndarray] | None = None,
                      ) -> np.ndarray:
    """Measure the detector linearity from one raw internal-flat exposure.

    Python version of IDL ``mklinearity.pro``.  For each chip it reads the
    raw ramp (apR), applies the reference-pixel correction, samples the
    rate-vs-counts curve with :func:`sample_linearity` and writes all
    measurements to a text file.  It then reads that file back (as IDL
    does, so the fit uses the rounded values) and fits the curve with
    :func:`fit_linearity`.  The measurement file is reused if it exists,
    unless ``clobber``.

    Parameters
    ----------
    frameid : int
        Exposure number of a long, bright internal flat whose reads span
        the counts range of interest.  This is the ``linid`` in the
        ``det`` row of the master calibration file.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    chip : int, optional, keyword-only
        Measure only this chip (0, 1 or 2).  Default None: all three.
    nread : int, optional, keyword-only
        Read only the first ``nread`` reads of the ramp.  Default None:
        all reads.
    minread : int, optional, keyword-only
        Passed to :func:`fit_linearity`.  Default 2.
    order : int, optional, keyword-only
        Passed to :func:`fit_linearity`.  Default 2.
    nskip : int, optional, keyword-only
        Passed to :func:`sample_linearity`.  Default 4.
    clobber : bool, optional, keyword-only
        Remeasure even if the measurement file exists.  Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file first.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    ramp_reader : callable, optional, keyword-only
        ``ramp_reader(filename, apred=, nread=, unlock=) -> cube`` used to
        read and correct a ramp, for tests.  Default: read the apR file
        and apply ``ap3d.reference_correct``.

    Returns
    -------
    coefficients : ndarray of float, shape (order+1,)
        Linearity coefficients from :func:`fit_linearity`.

    Raises
    ------
    ValueError
        If ``chip`` is not 0, 1 or 2, or the fit has too few points.

    Notes
    -----
    Writes ``<p>Linearity-<frameid>.dat`` in the detector calibration
    directory: one line per measurement with read, chip, ix, iy, counts,
    rate and instantaneous rate.
    """
    load = apload.ApLoad(apred=apred, telescope=telescope)
    directory = load.filename("Detector", num=frameid, directory=True)
    filename = os.path.join(directory, f"{load.prefix}Linearity-{int(frameid):08d}.dat")

    # Measure the linearity into apLinearity-<id>.dat, unless it exists
    with file_build_lock(filename, clobber=clobber, unlock=unlock,
                         verbose=verbose) as build:
        if build:
            if verbose:
                print(f"Measuring linearity from exposure {frameid}")
            reader = ramp_reader or _read_and_correct_ramp
            chip_indices = [chip] if chip is not None else [0, 1, 2]
            pieces = []
            for index in chip_indices:
                if index not in (0, 1, 2):
                    raise ValueError("chip must be 0, 1, or 2")
                raw = load.filename("R", num=frameid, chip=CHIPS[index])
                cube = reader(raw, apred=apred, nread=nread, unlock=unlock)
                pieces.append(sample_linearity(cube, index, nskip=nskip))
            measurements = (np.concatenate(pieces) if pieces
                            else np.empty(0, dtype=LINEARITY_DTYPE))
            # Writing measurements
            values = np.column_stack(
                [measurements[field] for field in LINEARITY_DTYPE.names]
            )
            np.savetxt(
                filename,
                values,
                fmt="%3d %3d %5d %5d %12.4f %12.4f %12.4f",
            )

    # mklinearity.pro writes its measurements and then reads the rounded
    # values back from disk before performing the final polynomial fit.
    measurements = np.atleast_1d(
        np.genfromtxt(filename, dtype=LINEARITY_DTYPE)
    )

    return fit_linearity(measurements, telescope=telescope,
                         minread=minread, order=order)


def _load_dark_ramp(filename, *, apred, unlock=False):
    from ..ap3d import load_raw_ramp
    temporary_directory = Path(utils.localdir()) / apred
    cube, header = load_raw_ramp(filename, temporary_directory=temporary_directory, unlock=unlock)
    return np.asarray(cube), header


def measure_reference_coupling(darks: Sequence[int], chip: str, *, apred: str = "daily",
                               telescope: str = "apo25m", bpmid: int | None = None,
                               nslope: int = 45, unlock: bool = False, verbose: bool = False,
                               ramp_loader: Callable | None = None) -> dict:
    """Reference-correction coupling and per-amplifier read noise of one chip.

    Trains the fixed weights of ``ap3d.reference_correct(method="fitted")``
    from the raw dark ramps ``darks`` (see :mod:`.refcoupling`), then applies
    that correction to the same darks and measures the read noise from
    consecutive pairs.  The darks should share the number of reads and be
    taken at least ~30 minutes after any illumination (no persistence).

    Returns a dict with ``coupling`` (``ap3d.load_reference_coupling``
    format), ``rn_utr`` and ``rn_cds`` (DN per read, one per amplifier; see
    :func:`.refcoupling.measure_read_noise`) and ``nslope`` (reads used for
    ``rn_utr``).
    """
    from ..ap3d import reference_correct
    from .refcoupling import CouplingSums, coupling_sums, measure_read_noise, solve_coupling

    if len(darks) < 2:
        raise ValueError("measure_reference_coupling needs at least two darks")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    loader = ramp_loader or (lambda f: _load_dark_ramp(f, apred=apred, unlock=unlock))
    good = None
    if bpmid:
        good = fits.getdata(load.filename("BPM", num=int(bpmid), chip=chip)) == 0
    files = [load.filename("R", num=int(n), chip=chip) for n in darks]
    sums = CouplingSums()
    for f in files:
        cube, _ = loader(f)
        sums += coupling_sums(cube, good)
        if verbose:
            print(f"  coupling sums: {Path(str(f)).name}")
    coupling = solve_coupling(sums)

    def corrected():
        for f in files:
            cube, header = loader(f)
            out, *_ = reference_correct(cube, fits.Header(header), method="fitted", coupling=coupling)
            yield out[:, :, :2048]

    rn_utr, rn_cds, n = measure_read_noise(corrected(), good, nslope=nslope)
    return {"coupling": coupling, "rn_utr": rn_utr, "rn_cds": rn_cds, "nslope": n}


def _corrected_ramp_loader(load, chip, *, apred, unlock, ramp_loader=None, maxread=None):
    """Loader returning a raw ramp reference-corrected with the fitted coupling table."""
    from ..ap3d import load_reference_coupling, reference_correct
    loader = ramp_loader or (lambda f: _load_dark_ramp(f, apred=apred, unlock=unlock))
    coupling = load_reference_coupling(load.telescope[:3], chip)

    def get(num):
        cube, header = loader(load.filename("R", num=int(num), chip=chip))
        if maxread is not None:
            cube = cube[:maxread]
        out, *_ = reference_correct(np.asarray(cube), fits.Header(header), method="fitted",
                                    coupling=coupling)
        return out
    return get


def _bpm_good(load, chip, bpmid):
    if not bpmid:
        return np.ones((2048, 2048), bool)
    return fits.getdata(load.filename("BPM", num=int(bpmid), chip=chip)) == 0


def measure_ramp_linearity(flats: Sequence[int], chip: str, *, apred: str = "daily",
                           telescope: str = "apo25m", bpmid: int | None = None,
                           unlock: bool = False, ramp_loader: Callable | None = None) -> dict:
    """Per-amp nonlinearity ``b, c`` (``S = Q (1 + bQ + cQ^2)``) of one chip from internal-flat
    ramps, with the lamp drift fitted per frame and read (see :mod:`.gain`).

    Returns ``{amp (0-3): {"b": ..., "c": ...}}``."""
    from .gain import fit_ramp_linearity, linearity_rows
    load = apload.ApLoad(apred=apred, telescope=telescope)
    get = _corrected_ramp_loader(load, chip, apred=apred, unlock=unlock, ramp_loader=ramp_loader)
    good = _bpm_good(load, chip, bpmid)
    rows = np.concatenate([linearity_rows(get(n), good, frame=i) for i, n in enumerate(flats)])
    return fit_ramp_linearity(rows)


def measure_gain(flats: Sequence[int], darks: Sequence[int], chip: str, *, apred: str = "daily",
                 telescope: str = "apo25m", bpmid: int | None = None, kmin: int = 10,
                 linearity: dict | None = None, qmax: float = 16000.0, unlock: bool = False,
                 verbose: bool = False, ramp_loader: Callable | None = None) -> dict:
    """Per-amp conversion gain, variance gain and IPC factor of one chip from one night.

    ``flats``: internal-flat exposures (not the first of a sequence); ``darks``: dark ramps
    with at least as many reads, same night.  ``linearity``: output of
    :func:`measure_ramp_linearity` (None: no correction).  Reads from ``kmin`` on are used.
    See :mod:`.gain` for the method.

    Returns ``{"amps": [dict(g_conv, g_var, ipc, icpt_conv, n) x 4],
    "per_flat": {frame: [g_conv x 4]}, "nread": int, "kmin": int}``.
    """
    from .gain import amp_points, fit_gain, second_difference_sums
    load = apload.ApLoad(apred=apred, telescope=telescope)
    good = _bpm_good(load, chip, bpmid)
    get = _corrected_ramp_loader(load, chip, apred=apred, unlock=unlock, ramp_loader=ramp_loader)
    rows, nread, mmax = [], None, 9
    for n in flats:
        cube = get(n)
        nread = cube.shape[0] if nread is None else min(nread, cube.shape[0])
        mmax = min(9, (nread - kmin - 1) // 2)
        rows += second_difference_sums(cube, good, flat=True, kmin=kmin, mmax=mmax, label=int(n))
        if verbose:
            print(f"  gain sums: flat {n}, chip {chip}")
        del cube
    getd = _corrected_ramp_loader(load, chip, apred=apred, unlock=unlock, ramp_loader=ramp_loader,
                                  maxread=nread)
    drows = []
    for n in darks:
        drows += second_difference_sums(getd(n), good, flat=False, kmin=kmin, mmax=mmax, label=int(n))
    lin = linearity or {}
    amps, per_flat = [], {int(n): [] for n in flats}
    for a in range(4):
        la = (lin[a]["b"], lin[a]["c"]) if a in lin else None
        amps.append(fit_gain(*amp_points(rows, drows, a, qmax=qmax), linearity=la))
        for n in flats:
            sel = [r for r in rows if r["frame"] == int(n)]
            per_flat[int(n)].append(fit_gain(*amp_points(sel, drows, a, qmax=qmax), linearity=la)["g_conv"])
    return {"amps": amps, "per_flat": per_flat, "nread": int(nread), "kmin": int(kmin)}


def build_detector(detid: int, *, linid: int | None = None,
                   apred: str = "daily", telescope: str = "apo25m",
                   unlock: bool = False, clobber: bool = False,
                   verbose: bool = True,
                   linearity_function: Callable[..., np.ndarray] = measure_linearity,
                   coupling_darks: Sequence[int] | None = None,
                   bpmid: int | None = None,
                   coupling_function: Callable[..., dict] = measure_reference_coupling,
                   gain: str = "fixed",
                   mjd: int | None = None,
                   ) -> None:
    """Build the APOGEE detector calibration (apDetector) files.

    Python version of IDL ``mkdet.pro``.  ``makecal("detector", detid)``
    and the command line ``makecal --det <detid>`` call it with the
    ``linid`` from the ``det`` row of the master calibration file.

    The apDetector file gives ap3d the gain, read noise and linearity
    correction of each of the 4 readout channels (512 columns each) of a
    chip.  By default gain and read noise are fixed values, not measured:

    ======  =========  ==================================
    Site    Gain       Read noise (counts), chips a/b/c
    ======  =========  ==================================
    APO     1.9 e-/DN  13, 11, 10
    LCO     3.0 e-/DN  7, 8, 4
    ======  =========  ==================================

    With ``gain="measured"`` the gain is instead the measured per-amplifier
    conversion gain for the detector's epoch, from ``data/cal/detector_gain.yml``
    (:func:`load_measured_gain`).  It is the IPC-free gain, right for turning
    counts into electrons and for the noise of extracted spectra; the IPC
    factor is recorded in the header (``GAINIPC1``-``4``), so the variance gain
    of a single pixel is ``GAIN * (1 + GAINIPCn)``.

    With ``coupling_darks`` the read noise is instead measured, per channel,
    from those dark ramps after the fitted reference correction, and the
    correction's weights are stored in a ``REFCOUPLING`` extension (see
    :func:`measure_reference_coupling`); ``ap3d`` uses them with
    ``refcorr_method="fitted"``.  The stored read noise is the per-read value
    that reproduces the up-the-ramp slope noise over 45 reads, so it includes
    the correlated (1/f) part as it affects a science ramp; the white
    single-read value is recorded in the header (``RNCDS1``-``4``).

    The read noise is stored in electrons (counts x gain, with the gain in use).  The linearity
    coefficients are measured from exposure ``linid`` with
    :func:`measure_linearity` if it is given, and are otherwise
    [1, 0, 0] (no correction).  The same values are used for all 4
    channels and all chips.

    Nothing is built if the product already exists, unless ``clobber``.

    Parameters
    ----------
    detid : int
        Detector calibration ID.  Names the output files.
    linid : int, optional, keyword-only
        Exposure number of the internal flat to measure linearity from.
        Default None or 0: no linearity correction.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  The first three
        letters pick the gain and read noise.  Default ``"apo25m"``.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    clobber : bool, optional, keyword-only
        Rebuild even if the files exist.  Also remeasures the linearity.
        Default False.
    verbose : bool, optional, keyword-only
        Print start/end times and the files written.  Default True.
    linearity_function : callable, optional, keyword-only
        Function used to get the linearity coefficients, with the
        signature of :func:`measure_linearity`.  For tests.
    coupling_darks : sequence of int, optional, keyword-only
        Exposure numbers of persistence-free dark ramps (same number of
        reads, at least 2) to measure the reference coupling and read noise
        from.  Default None: fixed read noise, no ``REFCOUPLING``.
    bpmid : int, optional, keyword-only
        BPM calibration ID used to mask bad pixels in those measurements.
    coupling_function : callable, optional, keyword-only
        Signature of :func:`measure_reference_coupling`.  For tests.
    gain : {"fixed", "measured"}, optional, keyword-only
        ``"fixed"`` (default): one gain per site (above).  ``"measured"``:
        per-amplifier gains from the measured-gain table.
    mjd : int, optional, keyword-only
        MJD that picks the measured-gain epoch.  Default: the MJD of exposure
        ``detid``.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Notes
    -----
    Writes ``<p>Detector-<chip>-<detid>.fits`` for each chip, with an
    empty primary HDU and three image extensions:

    ``READNOISE``
        float32, 4 values: read noise in electrons per channel.
    ``GAIN``
        float32, 4 values: gain in electrons/DN per channel.
    ``LINEARITY CORRECTION``
        float32, 3x4 (numpy shape (3, 4)): coefficients c0, c1, c2 for
        each of the 4 channels.
    ``REFCOUPLING`` (only with ``coupling_darks``)
        binary table, one row per channel: ``hp``, ``mid``, ``lo_ro``,
        ``lo_left``, ``lo_right``, ``band_edges_hz``, ``row_time_s``,
        ``width``.

    Examples
    --------
    >>> from apogee_drp.apred.cal.detector import build_detector
    >>> build_detector(11870003, linid=11870003, apred="daily",   # doctest: +SKIP
    ...                telescope="apo25m")
    """
    now = datetime.now()
    start = time.time()
    if verbose:
        print("Start: "+now.strftime("%Y-%m-%d %H:%M:%S"))
    
    load = apload.ApLoad(apred=apred, telescope=telescope)

    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "detector", detid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, output_files):
        if not build:
            return

        outputs = dict(zip(CHIPS, output_files))

        # 1. The linearity coefficients: no correction ([1, 0, 0]) unless
        #  a linearity exposure is given; the same for all four channels
        coefficients = np.array([1.0, 0.0, 0.0])
        if linid is not None and int(linid) > 0:
            coefficients = np.asarray(linearity_function(
                int(linid), apred=apred, telescope=telescope, unlock=unlock,
                clobber=clobber, verbose=verbose), dtype=float)
        linearity = np.tile(coefficients[:, np.newaxis], (1, 4)).astype(np.float32)
        
        # 2. The gain and read noise of this observatory (fixed constants,
        #    or the measured per-amplifier gains with gain="measured")
        if gain not in ("fixed", "measured"):
            raise ValueError(f"gain must be 'fixed' or 'measured', not {gain!r}")
        gain_value, read_noise_dn = DETECTOR_CONSTANTS[telescope[:3]]
        gain_value = np.float32(gain_value)
        gain_mjd = frame_mjd(detid) if mjd is None else int(mjd)
        # 3. Write each chip: read noise in electrons, for all 4 channels
        for chip_name, output in outputs.items():
            header = fits.Header()
            header["EXTEND"] = True
            if gain == "measured":
                mg = load_measured_gain(telescope, chip_name, gain_mjd)
                gains = mg["gain"].astype(np.float32)
                header["GAINMETH"] = ("measured", "per-amp conversion gain, detector_gain.yml")
                header["GAINMJD"] = (gain_mjd, "MJD used to pick the gain epoch")
                header["GAINEPOC"] = (f"{mg['mjd'][0]}-{mg['mjd'][1]}", "MJD range of the gain epoch")
                header["GAINSYS"] = (mg["systematic"], "fractional systematic uncertainty of GAIN")
                for a in range(4):
                    header[f"GAINIPC{a + 1}"] = (float(round(mg["ipc"][a], 4)),
                                                 f"IPC factor (var gain/GAIN - 1), output {a + 1}")
            else:
                gains = np.full(4, gain_value, dtype=np.float32)
                header["GAINMETH"] = ("fixed", "one gain per site")
            refcoupling = None
            if coupling_darks:
                from .refcoupling import coupling_table
                if verbose:
                    print(f"Measuring reference coupling and read noise, chip {chip_name}")
                meas = coupling_function(list(coupling_darks), chip_name, apred=apred,
                                         telescope=telescope, bpmid=bpmid, unlock=unlock,
                                         verbose=verbose)
                read_noise = (np.asarray(meas["rn_utr"], np.float32) * gains).astype(np.float32)
                refcoupling = coupling_table(meas["coupling"])
                header["RNMETH"] = ("measured", "read noise measured from darks, fitted refcorr")
                header["RNNREAD"] = (int(meas["nslope"]), "reads of the UTR slope defining READNOISE")
                for a in range(4):
                    header[f"RNCDS{a + 1}"] = (float(round(meas["rn_cds"][a], 3)),
                                               f"single-read noise (DN), output {a + 1}")
                    header[f"RNUTR{a + 1}"] = (float(round(meas["rn_utr"][a], 3)),
                                               f"UTR-equivalent read noise (DN), output {a + 1}")
                header["REFCDRK"] = (",".join(str(int(d)) for d in coupling_darks)[:68],
                                     "darks used for REFCOUPLING")
            else:
                read_noise = (np.float32(read_noise_dn[chip_name]) * gains).astype(np.float32)
                header["RNMETH"] = ("fixed", "read noise from fixed per-chip constants")

            dm.write_files(Detector(readnoise=read_noise, gain=gains,
                                    linearity=linearity, refcoupling=refcoupling,
                                    header=header),
                           "Detector", output)
            if verbose:
                print('Writing '+output)
                
        if verbose:
            now = datetime.now()
            print("End: "+now.strftime("%Y-%m-%d %H:%M:%S"))
            print("elapsed: %0.1f sec." % (time.time()-start))

        return


# ----------------------------------------------------------------------
# Linearity correction (IDL aplincorr), formerly aplincorr.py
# ----------------------------------------------------------------------

def aplincorr(slice_in, lindata, *, legacy=False):
    """Correct one row of a ramp for detector non-linearity (IDL ``aplincorr``).

    For each of the 4 readout channels (512 columns each), the counts
    since reset are estimated for every read r >= 2 as
    (read r - read 1) x (r+1)/(r-1), the same estimate used to measure
    the linearity (:func:`~.detector.sample_linearity`).  The correction
    factor is c0 + c1*counts + c2*counts**2 + ..., using that channel's
    coefficients; reads 0 and 1 use the factor of read 2.  Every read is
    divided by its factor.

    Parameters
    ----------
    slice_in : array-like, shape (2048, nreads)
        One detector row (2048 columns) of the raw ramp, reads along the
        second axis.  At least 3 reads.
    lindata : array-like, shape (4, ncoeff)
        Linearity coefficients for each channel, constant first (the
        LINEARITY CORRECTION extension of an apDetector file, transposed).
    legacy : bool, optional, keyword-only
        Reproduce the IDL bug that only corrects read 0 (``slice_out
        [0:2047]`` addresses the first column in IDL).  Default False:
        correct every read.

    Returns
    -------
    corrected : ndarray of float, shape (2048, nreads)
        The corrected row.

    Raises
    ------
    ValueError
        If the shapes are wrong or there are fewer than 3 reads.

    Examples
    --------
    >>> import numpy as np
    >>> ramp = np.tile(np.arange(5.0) * 1000, (2048, 1))
    >>> lin = np.tile([1.0, 0.0, 0.0], (4, 1))       # no correction
    >>> np.allclose(aplincorr(ramp, lin), ramp)
    True
    """
    data = np.asarray(slice_in)
    coef = np.asarray(lindata)
    if data.ndim != 2 or data.shape[0] != 2048:
        raise ValueError("slice_in must have shape (2048, nreads)")
    if data.shape[1] < 3:
        raise ValueError("aplincorr requires at least three reads")
    if coef.ndim != 2 or coef.shape[0] != 4:
        raise ValueError("lindata must have shape (4, ncoeff)")

    work = data.astype(np.result_type(data, coef, np.float32), copy=False)
    corr = np.empty_like(work)
    nreads = work.shape[1]

    for quadrant in range(4):
        slc = slice(512 * quadrant, 512 * (quadrant + 1))
        level = work[slc].copy()
        reads = np.arange(2, nreads)
        level[:, reads] = (
            (level[:, reads] - level[:, [1]])
            * (reads + 1.0)[None, :]
            / (reads - 1.0)[None, :]
        )
        level[~np.isfinite(level)] = 0.0

        qcorr = np.full_like(level, coef[quadrant, 0])
        term = level.copy()
        for power in range(1, coef.shape[1]):
            qcorr += coef[quadrant, power] * term
            term *= level
        qcorr[:, :2] = qcorr[:, [2]]
        corr[slc] = qcorr

    out = work.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        if legacy:
            out[:, 0] = work[:, 0] / corr[:, 0]
        else:
            out = work / corr
    return out


# ----------------------------------------------------------------------
# Read noise from pairs of darks (IDL getrn, rnhtml), formerly getrn.py
# ----------------------------------------------------------------------

def fowler_sample(cube, nfowler):
    """Turn a ramp into one image of total counts.

    Parameters
    ----------
    cube : array-like, shape (ny, nx, nread)
        The ramp, reads along the last axis.
    nfowler : int
        0: up-the-ramp, the least-squares slope through all reads times
        (nread - 1).  m >= 1: Fowler sampling, the mean of the last m
        reads minus the mean of the first m reads.

    Returns
    -------
    image : ndarray of float, shape (ny, nx)
        Total counts over the ramp.

    Raises
    ------
    ValueError
        If ``cube`` is not 3-D or ``2*nfowler > nread``.

    Examples
    --------
    >>> import numpy as np
    >>> cube = np.broadcast_to(np.arange(10.0), (2, 2, 10))
    >>> fowler_sample(cube, 0)[0, 0], fowler_sample(cube, 2)[0, 0]
    (9.0, 8.0)
    """
    cube = np.asarray(cube, dtype=float)
    if cube.ndim != 3:
        raise ValueError("cube must have shape (ny, nx, nread)")
    nread = cube.shape[-1]
    if nfowler == 0:
        # Equally spaced up-the-ramp least-squares slope, scaled to total counts.
        x = np.arange(nread, dtype=float)
        weights = x - x.mean()
        return np.tensordot(cube, weights, axes=(-1, 0)) / np.sum(
            weights**2
        ) * (nread - 1)
    m = int(nfowler)
    if m < 1 or 2 * m > nread:
        raise ValueError("invalid Fowler sample count")
    return np.mean(cube[..., -m:], axis=-1) - np.mean(cube[..., :m], axis=-1)


def getrn(cubes1, cubes2, *, max_reads=47):
    """Measure the read noise of each chip and readout channel from two darks.

    Python version of IDL ``getrn.pro``.  For each chip, each of 6
    sampling modes (up-the-ramp, then Fowler 1-5) and each of the 4
    readout channels (512 columns, using columns 5-507 of the channel and
    rows 10-2040), it measures:

    - rn1: robust scatter (MAD-based) of the second exposure's image.
    - rn2: robust scatter of the difference of the two images / sqrt(2),
      which removes fixed patterns.  This is the usual read noise.
    - rn1corr, rn2corr: rn1 and rn2 times sqrt(m*n*(n+1) / (12*(n-1))),
      the factor that converts the noise of the sampled image to the
      single-read noise for m samples at each of n points.
    - rn3 (Fowler 1 only): robust scatter of read-to-read differences
      / sqrt(2).

    Parameters
    ----------
    cubes1, cubes2 : sequence of 3 array-like
        Two dark exposures, each chips a, b, c, as ramps of shape
        (ny, nx, nread).
    max_reads : int, optional, keyword-only
        Use only the first ``max_reads`` reads, as IDL does.  Default 47.

    Returns
    -------
    rnlog : structured ndarray, 3 rows (one per chip)
        Fields ``n`` and ``m`` (6,): the sampling points and samples per
        point of each mode; ``rn1``, ``rn1corr``, ``rn2``, ``rn2corr``,
        ``rn3``, ``rn4`` (4, 6): noise in DN per channel and mode.
        ``rn4`` is not filled (0), as in IDL.

    Raises
    ------
    ValueError
        If there are not three chips per exposure or a pair of cubes does
        not have the same 3-D shape.
    """
    if len(cubes1) != 3 or len(cubes2) != 3:
        raise ValueError("cubes1 and cubes2 must each contain three chips")
    dtype = [
        ("n", "i2", (6,)),
        ("m", "i2", (6,)),
        ("rn1", "f4", (4, 6)),
        ("rn1corr", "f4", (4, 6)),
        ("rn2", "f4", (4, 6)),
        ("rn2corr", "f4", (4, 6)),
        ("rn3", "f4", (4, 6)),
        ("rn4", "f4", (4, 6)),
    ]
    result = np.zeros(3, dtype=dtype)

    for ichip, (first, second) in enumerate(zip(cubes1, cubes2)):
        first = np.asarray(first, dtype=float)[..., :max_reads]
        second = np.asarray(second, dtype=float)[..., :max_reads]
        if first.shape != second.shape or first.ndim != 3:
            raise ValueError("paired cubes must have identical 3-D shapes")
        nreads = first.shape[-1]
        for sampling in range(6):
            m = 1 if sampling == 0 else sampling
            n = nreads if sampling == 0 else 2
            result["m"][ichip, sampling] = m
            result["n"][ichip, sampling] = n
            image1 = fowler_sample(first, sampling)
            image2 = fowler_sample(second, sampling)
            correction = np.sqrt(m * n * (n + 1.0) / (12.0 * (n - 1.0)))

            for quadrant in range(4):
                x0 = quadrant * 512 + 5
                x1 = min((quadrant + 1) * 512 - 4, first.shape[1])
                y0, y1 = 10, min(2041, first.shape[0])
                if x0 >= x1 or y0 >= y1:
                    continue
                section2 = image2[y0:y1, x0:x1]
                difference = image1[y0:y1, x0:x1] - section2
                rn1 = numerics.mad(section2)
                rn2 = numerics.mad(difference) / np.sqrt(2.0)
                result["rn1"][ichip, quadrant, sampling] = rn1
                result["rn1corr"][ichip, quadrant, sampling] = rn1 * correction
                result["rn2"][ichip, quadrant, sampling] = rn2
                result["rn2corr"][ichip, quadrant, sampling] = rn2 * correction
                if sampling == 1:
                    reads = first[y0:y1, x0:x1]
                    result["rn3"][ichip, quadrant, sampling] = (
                        numerics.mad(np.diff(reads, axis=-1)) / np.sqrt(2.0)
                    )
    return result


def rnhtml(rn_tables, outfile):
    """Write a web page table of read-noise measurements (IDL ``rnhtml``).

    Parameters
    ----------
    rn_tables : iterable of (str, structured ndarray)
        Pairs of a label (e.g. the exposure pair) and the :func:`getrn`
        result.  One table row per label and chip, with the ``rn2`` value
        of every sampling mode and channel.
    outfile : str or Path
        HTML file to write.  Its directory is created if needed.

    Returns
    -------
    outfile : Path
        The file written.
    """
    from pathlib import Path

    rows = [
        "<html><body>",
        "Readout noise is given in DN (as measured)",
        "<table border='2'><tr><th>File</th><th>Chip</th>",
    ]
    rows.extend(
        f"<th>FS {fs}, Q{quad}</th>"
        for fs in range(6)
        for quad in range(4)
    )
    rows.append("</tr>")
    for name, table in rn_tables:
        for chip in range(3):
            rows.append(f"<tr><td>{name}</td><td>{chip}</td>")
            rows.extend(
                f"<td>{table['rn2'][chip, quad, fs]:.2f}</td>"
                for fs in range(6)
                for quad in range(4)
            )
            rows.append("</tr>")
    rows.append("</table></body></html>")
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    outfile.write_text("".join(rows), encoding="utf-8")
    return outfile


# ----------------------------------------------------------------------
# Photon-transfer analysis (IDL noise.pro), formerly noise.py
# ----------------------------------------------------------------------

def noise(stack, error=None, *, bad=None, bins=40):
    """Measure the pixel variance as a function of signal (photon transfer).

    From repeated exposures of the same scene (e.g. flats), the mean and
    variance of each pixel are computed across exposures.  Pixels are
    then binned by mean signal and the median variance in each bin is
    found.  For a Poisson-limited detector, variance = signal / gain +
    read noise**2, so the slope gives the gain.  Optionally the pipeline
    errors are binned the same way, to check them.

    Parameters
    ----------
    stack : array-like, shape (nimage, ny, nx)
        Repeated images, at least 2.
    error : array-like, shape (nimage, ny, nx), optional
        Pipeline 1-sigma errors of the images.  Default None.
    bad : array-like of bool, shape (ny, nx), optional, keyword-only
        True for pixels to leave out.  Default None.
    bins : int or array-like, optional, keyword-only
        Number of logarithmic bins between the 1st and 99th percentile of
        the mean signal, or the bin edges.  Default 40.

    Returns
    -------
    result : dict
        Arrays with one value per bin: ``"signal"`` (median mean signal),
        ``"variance"`` (median variance across images),
        ``"difference_variance"`` (median of (image0 - image1)**2 / 2,
        which is insensitive to fixed patterns), ``"npix"`` (pixels in
        the bin) and, if ``error`` is given, ``"model_variance"``
        (median of the pipeline error**2).  Also ``"edges"``, the bin
        edges.  Empty bins are NaN.

    Raises
    ------
    ValueError
        If ``stack`` is not 3-D with at least 2 images, or ``error`` has a
        different shape.
    """
    data = np.asarray(stack, dtype=float)
    if data.ndim != 3 or data.shape[0] < 2:
        raise ValueError("stack must be (nimage, ny, nx) with nimage >= 2")
    mean = np.nanmean(data, axis=0)
    variance = np.nanvar(data, axis=0, ddof=1)
    diff_variance = (data[0] - data[1]) ** 2 / 2.0
    good = np.isfinite(mean) & np.isfinite(variance) & (mean > 0)
    if bad is not None:
        good &= ~np.asarray(bad, dtype=bool)
    if np.isscalar(bins):
        lo, hi = np.nanpercentile(mean[good], [1, 99])
        edges = np.geomspace(max(lo, np.finfo(float).tiny), hi, int(bins) + 1)
    else:
        edges = np.asarray(bins, dtype=float)
    index = np.digitize(mean, edges) - 1
    output = {name: np.full(len(edges) - 1, np.nan) for name in
              ("signal", "variance", "difference_variance")}
    output["npix"] = np.zeros(len(edges) - 1, dtype=int)
    if error is not None:
        errors = np.asarray(error, dtype=float)
        if errors.shape != data.shape:
            raise ValueError("error must have the same shape as stack")
        model_variance = np.nanmedian(errors**2, axis=0)
        output["model_variance"] = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        selected = good & (index == i)
        output["npix"][i] = selected.sum()
        if selected.any():
            output["signal"][i] = np.nanmedian(mean[selected])
            output["variance"][i] = np.nanmedian(variance[selected])
            output["difference_variance"][i] = np.nanmedian(
                diff_variance[selected]
            )
            if error is not None:
                output["model_variance"][i] = np.nanmedian(
                    model_variance[selected]
                )
    output["edges"] = edges
    return output
