"""Detector characterization and calibration-product construction.

This module owns the complete detector-calibration workflow. A linearity
exposure is characterized directly from its raw ramp; that result is stored
with the fixed gain and read-noise values in the Detector products. Linearity
measurement therefore has no Dark, BPM, or Detector prerequisites.
"""

from __future__ import annotations

import os
import time
import numpy as np
from astropy.io import fits
from datetime import datetime
from pathlib import Path
from typing import Callable
from .aplincorr import aplincorr
from .getrn import fowler_sample, getrn, rnhtml
from .noise import noise
from ... import datamodel as dm
from ...datamodel.calibration import Detector
from ...utils import apload, apzip, lock, utils
from .utils import file_build_lock, product_build_lock

__all__ = ["LINEARITY_DTYPE", "aplincorr", "build_detector",
           "fit_linearity", "fowler_sample", "getrn", "measure_linearity",
           "noise", "rnhtml", "sample_linearity"]

CHIPS = ("a", "b", "c")

LINEARITY_DTYPE = np.dtype([
    ("read", np.int32), ("chip", np.int16), ("ix", np.int16),
    ("iy", np.int16), ("counts", np.float64), ("rate", np.float64),
    ("instantaneous_rate", np.float64),
])


DETECTOR_CONSTANTS = {"apo": (1.9, {"a":13.0, "b":11.0, "c":10.0}),
                      "lco": (3.0, {"a":7.0, "b":8.0, "c":4.0})}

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


def build_detector(detid: int, *, linid: int | None = None,
                   apred: str = "daily", telescope: str = "apo25m",
                   unlock: bool = False, clobber: bool = False,
                   verbose: bool = True,
                   linearity_function: Callable[..., np.ndarray] = measure_linearity,
                   ) -> None:
    """Build the APOGEE detector calibration (apDetector) files.

    Python version of IDL ``mkdet.pro``.  ``makecal("detector", detid)``
    and the command line ``makecal --det <detid>`` call it with the
    ``linid`` from the ``det`` row of the master calibration file.

    The apDetector file gives ap3d the gain, read noise and linearity
    correction of each of the 4 readout channels (512 columns each) of a
    chip.  Gain and read noise are fixed values, not measured:

    ======  =========  ==================================
    Site    Gain       Read noise (counts), chips a/b/c
    ======  =========  ==================================
    APO     1.9 e-/DN  13, 11, 10
    LCO     3.0 e-/DN  7, 8, 4
    ======  =========  ==================================

    The read noise is stored in electrons (counts x gain).  The linearity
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

    with product_build_lock(load, "detector", detid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, output_files):
        if not build:
            return

        outputs = dict(zip(CHIPS, output_files))

        # linearity
        coefficients = np.array([1.0, 0.0, 0.0])
        if linid is not None and int(linid) > 0:
            coefficients = np.asarray(linearity_function(
                int(linid), apred=apred, telescope=telescope, unlock=unlock,
                clobber=clobber, verbose=verbose), dtype=float)
        linearity = np.tile(coefficients[:, np.newaxis], (1, 4)).astype(np.float32)
        
        gain_value, read_noise_dn = DETECTOR_CONSTANTS[telescope[:3]]
        gain_value = np.float32(gain_value)
        # chip loop
        for chip_name, output in outputs.items():
            gain = np.full(4, gain_value, dtype=np.float32)
            read_noise_value = ( np.float32(read_noise_dn[chip_name]) * gain_value)
            read_noise = np.full(4, read_noise_value,dtype=np.float32)
            
            header = fits.Header()
            header["EXTEND"] = True
            dm.write_files(Detector(readnoise=read_noise, gain=gain,
                                    linearity=linearity, header=header),
                           "Detector", output)
            if verbose:
                print('Writing '+output)
                
        if verbose:
            now = datetime.now()
            print("End: "+now.strftime("%Y-%m-%d %H:%M:%S"))
            print("elapsed: %0.1f sec." % (time.time()-start))

        return
