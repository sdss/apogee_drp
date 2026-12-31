"""Build the APOGEE fiber trace, sparse, PSF and model PSF calibrations.

Python version of IDL ``mkfiber.pro``, ``mkepsf.pro``/``apmkpsf_epsf.pro``
and ``mkmodelpsf.pro``.  ap2d needs to know where each of the 300 fibers
falls on the detector (the traces) and the shape of its light across the
rows (the PSF) to extract spectra.  Four products are made here:

=============  ==============================================  ==================
Product        What it is                                      Builder
=============  ==============================================  ==================
fiber          The row of every fiber on each chip: the        :func:`build_fiber`
               reference that tells which trace is which
               fiber (master; from one flat).
sparse         Profiles from exposures where only every few    :func:`build_sparse`
               fibers are lit, so neighbours do not overlap
               (apSparse, apEPSF; master).
psf            The traces and empirical PSF of one flat        :func:`build_psf`
               (apPSF, apEPSF, apETrace; daily).  Extraction
               uses it.
modelpsf       A grid of PSF profiles by fiber and column,     :func:`build_modelpsf`
               from a sparse and a PSF (apPSFModel; master).
=============  ==============================================  ==================

How the builders work
---------------------
All of them first reduce the exposures to 2D with ap3d (no cosmic-ray
detection, Fowler-1 sampling), then for each chip:

1. Find the traces (:func:`find_traces`): smooth each row over
   ``average`` columns, find the peaks in the middle columns, and match
   each to the nearest reference fiber position (from the fiber
   calibration, or the default positions in
   ``$APOGEE_DRP_DIR/data/cal``), then follow it across the chip.
2. Measure the PSF profiles (:func:`build_empirical_psf_idl`): for each
   trace, the light in each column between it and its neighbours.  The
   sparse build separates neighbours with a Gaussian model; the PSF build
   uses the sparse profiles to separate them.
3. Write the products.

The fiber build stops after step 1 (it adds any fibers it did not find,
from the reference).  The model PSF build reduces nothing: it bins the
profiles of an existing PSF and sparse into a grid.

Arrays are NumPy ``(y, x)``; trace arrays are ``(fiber, x)``.

Example
-------
>>> from apogee_drp.apred.cal.psfcal import build_psf
>>> build_psf(58190003, apred="daily", telescope="apo25m",   # doctest: +SKIP
...           darkid=..., flatid=..., bpmid=..., sparseid=..., fiberid=...)
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from astropy.io import fits
from scipy.ndimage import uniform_filter1d

from ... import datamodel as dm
from ...datamodel.calibration import PSFCal, PSFModel, Sparse, Trace
from .. import ap3d
from ..psf import loadepsf, makeprofilegrid, saveepsf
from .. import psffile
from ...utils import apload
from ...utils.bitmask import PixelBitMask
from ...utils import numerics
from .utils import average_calibration_frames, product_build_lock
from .extraction import BuilderSpectra, DARK_UTR_3D, LAMP_3D

CHIPS = ("a", "b", "c")

__all__ = [
    "CHIPS", "TraceSolution", "build_empirical_psf", "build_empirical_psf_idl",
    "build_fiber",
    "build_modelpsf", "build_psf", "build_sparse", "find_traces",
]


@dataclass(frozen=True)
class TraceSolution:
    """Fiber traces found on one chip, as returned by :func:`find_traces`.

    Attributes
    ----------
    fibers : ndarray of int, shape (ntrace,)
        Fiber row index of each trace: its index in the reference
        positions, 0-299 from the bottom of the chip.  The APOGEE fiber
        ID is 300 - row.  Sorted in increasing order.
    trace : ndarray of float, shape (ntrace, nx)
        Fitted row (y) position of each trace at every column, from the
        quadratic in ``coefficients``.
    coefficients : ndarray of float, shape (ntrace, 3)
        Quadratic trace coefficients, constant first:
        y(x) = c0 + c1*x + c2*x**2.
    peak_positions : ndarray of float, shape (ntrace,)
        Measured row of each trace at the middle column.
    mean_distance : float
        Mean distance in pixels between the measured peaks and their
        reference positions, a check of how well the traces matched.
    """

    fibers: np.ndarray
    trace: np.ndarray
    coefficients: np.ndarray
    peak_positions: np.ndarray
    mean_distance: float


def _match_peaks(peaks, reference, tolerance=2.0):
    """Match detected peaks to unique reference fibers, as IDL
    ``apmkpsf_epsf`` does.

    1. Each peak goes to the nearest reference position, if it is closer
       than ``tolerance`` pixels.
    2. When several peaks go to the same fiber, the one kept is the one
       whose signed offset (peak - reference) is closest to the mean
       offset of all matched peaks, i.e. the closest after allowing for
       a shift of the whole frame.  IDL only does this when it finds more
       than 300 peaks (and otherwise keeps every duplicate); here it is
       always done, since each fiber can only have one trace.
    """
    reference = np.asarray(reference, float)
    candidates = []
    for peak in np.asarray(peaks, float):
        fiber = int(np.argmin(np.abs(reference - peak)))
        offset = float(peak - reference[fiber])
        if abs(offset) < tolerance:
            candidates.append((fiber, peak, offset))
    if not candidates:
        empty = np.array([], dtype=float)
        return np.array([], dtype=int), empty, empty
    # IDL: offset1 = offset[ind]-mean(offset), keep the smallest |offset1|
    mean_offset = float(np.mean([offset for _, _, offset in candidates]))
    best = {}
    for fiber, peak, offset in candidates:
        if (fiber not in best
                or abs(offset - mean_offset) < abs(best[fiber][1] - mean_offset)):
            best[fiber] = (peak, offset)
    fibers = np.array(sorted(best), dtype=int)
    positions = np.array([best[fiber][0] for fiber in fibers], dtype=float)
    distances = np.array([abs(best[fiber][1]) for fiber in fibers], dtype=float)
    return fibers, positions, distances


def _robust_mean_rows(values, maxiter=20):
    """IDL ``robust_mean`` (no ``sig``) of each row of a 2-D array.

    Starts from the median and the MAD sigma, then iterates: keep the
    values within 2.5 sigma of the mean (3, then 4 sigma if none are left),
    and take their mean and standard deviation, until the mean, the sigma
    and the number kept stop changing.  NaNs are ignored.

    Parameters
    ----------
    values : ndarray, shape (nrow, ncol)
    maxiter : int, optional
        Most iterations, as IDL (20).

    Returns
    -------
    mean : ndarray, shape (nrow,)
        NaN for a row with no finite values.
    """
    data = np.asarray(values, float)
    finite = np.isfinite(data)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmedian(data, axis=1)
        sigma = numerics.mad(data, axis=1)
        nkeep = finite.sum(axis=1)
        for _ in range(maxiter + 1):
            dev = np.abs(data - mean[:, None])
            keep = finite & (dev <= 2.5 * sigma[:, None])
            for nsig in (3.0, 4.0):
                empty = keep.sum(axis=1) == 0
                keep[empty] = (finite & (dev <= nsig * sigma[:, None]))[empty]
            nosigma = ~(sigma > 0)
            keep[nosigma] = finite[nosigma]
            n = keep.sum(axis=1)
            new_mean = np.where(n > 0, np.nansum(np.where(keep, data, 0.0), axis=1)
                                / np.maximum(n, 1), np.nan)
            resid = np.where(keep, data - new_mean[:, None], 0.0)
            new_sigma = np.where(n > 1, np.sqrt(np.sum(resid**2, axis=1)
                                                / np.maximum(n - 1, 1)), 0.0)
            done = (np.abs(new_mean - mean) < 1e-24) & \
                (np.abs(new_sigma - sigma) < 1e-24) & (n == nkeep)
            mean, sigma, nkeep = new_mean, new_sigma, n
            if np.all(done | ~np.isfinite(mean)):
                break
    return mean


def _idl_smooth_nan(values, width):
    """IDL ``SMOOTH(values, width, /NAN)`` in 1-D.

    A boxcar mean of the finite values in a window of ``width`` (one more
    if ``width`` is even, as IDL); the first and last ``width // 2``
    values are left as they are (IDL with no ``/EDGE_*`` keyword).
    """
    data = np.asarray(values, float)
    width = int(width) + (1 - int(width) % 2)
    half = width // 2
    good = np.isfinite(data)
    total = uniform_filter1d(np.where(good, data, 0.0), width, mode="constant") * width
    count = uniform_filter1d(good.astype(float), width, mode="constant") * width
    out = data.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        inner = slice(half, len(data) - half)
        out[inner] = np.where(count[inner] > 0.5, total[inner] / count[inner], np.nan)
    return out


def _findpeak(y, level):
    """IDL ``findpeak(y, level=level)``: indices higher than both neighbours.

    Where a neighbour difference is not finite the next-but-one neighbour
    is used.  Neighbours wrap around at the ends (IDL ``SHIFT``).  Only
    peaks above ``level`` are kept.
    """
    y = np.asarray(y, float)
    with np.errstate(invalid="ignore"):
        d0 = y - np.roll(y, 1)
        bad = ~np.isfinite(d0)
        d0[bad] = (y - np.roll(y, 2))[bad]
        d1 = y - np.roll(y, -1)
        bad = ~np.isfinite(d1)
        d1[bad] = (y - np.roll(y, -2))[bad]
        peaks = np.flatnonzero((d0 > 0) & (d1 > 0))
        return peaks[y[peaks] > level]


def _refine_peak(profile, index):
    """IDL 3-point quadratic refinement of a peak, as ``apmkpsf_epsf``.

    The vertex of the parabola through ``profile[index-1:index+2]``; the
    integer index when the vertex falls outside that window (or the peak is
    at an edge).
    """
    if index < 1 or index > len(profile) - 2:
        return float(index)
    ym, y0, yp = profile[index - 1:index + 2]
    b = 0.5 * (yp - ym)
    c = 0.5 * (yp + ym) - y0
    if c == 0 or not np.isfinite(b / c):
        return float(index)
    center = index - b / (2 * c)
    return float(center) if abs(center - index) <= 1 else float(index)


def _follow_traces(flux, mask, centers, *, average=50, wind=2, smooth=None):
    """Follow traces across the chip from the middle column, as IDL does.

    Port of the trace-following loops of IDL ``apmkpsf_epsf.pro``.

    1. Smooth each row with a running median over ``average`` columns
       (IDL ``zap``), skipping NaN (bad) pixels.  Rows that are entirely
       bad (mask bit 0), except the first and last 4, are set to 0 so they
       do not stop the traces next to them.
    2. Step from the middle column to column ``nx - 1 - average``, and from
       the column left of the middle to column ``average``.  In each
       column the centroid of a trace is the flux-weighted mean row of the
       rows within ``wind`` of the previous position, rounded (IDL
       ``TOTAL(y*psf)/TOTAL(psf)``: all pixels count, negative ones too).
    3. A NaN in the window makes the centroid NaN: the column is left
       out of the fit and the trace keeps its previous position.  (The
       old port skipped NaN and negative pixels instead, so part-masked
       windows biased the centroid and the trace walked onto a
       neighbour.)

    Parameters
    ----------
    flux : ndarray, shape (ny, nx)
        Image with bad pixels already set to NaN.
    mask : ndarray, shape (ny, nx)
        Pixel mask (bit 0 marks an entirely bad row).
    centers : ndarray, shape (ntrace,)
        Row of each trace at the middle column.
    average : int, optional, keyword-only
        Running-median width, and the number of edge columns not
        followed.  Default 50.
    wind : int, optional, keyword-only
        Half width in rows of the centroid window.  Default 2.
    smooth : ndarray, shape (ny, nx), optional, keyword-only
        The running-median image, if already made (``find_traces`` makes
        it once for both the peak search and the trace following).

    Returns
    -------
    trace : ndarray, shape (ntrace, nx)
        Centroid of each trace in each column; NaN where not measured.
    """
    ny, nx = flux.shape
    if smooth is None:
        smooth = numerics.zap(flux, (2 * (int(average) // 2), 1))
    smooth = np.array(smooth, float, copy=True)
    rowbad = np.all((mask.astype(np.int64) & 1) != 0, axis=1)
    rowbad[:4] = rowbad[ny - 4:] = False
    smooth[rowbad] = 0.0

    ntrace = len(centers)
    trace = np.full((ntrace, nx), np.nan, dtype=float)
    offsets = np.arange(-wind, wind + 1)
    for columns in (range(nx // 2, nx - average),
                    range(nx // 2 - 1, average - 1, -1)):
        position = np.asarray(centers, float).copy()
        for column in columns:
            # IDL nint (round half away from zero) on rows >= 0, clipped
            middle = np.clip(np.floor(position + 0.5).astype(int), 0, ny - 1)
            rows = middle[:, None] + offsets[None, :]
            inside = (rows >= 0) & (rows <= ny - 1)
            rows = np.clip(rows, 0, ny - 1)
            values = np.where(inside, smooth[rows, column], 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                measured = (np.sum(values * rows, axis=1)
                            / np.sum(values, axis=1))
            trace[:, column] = measured
            good = np.isfinite(measured)
            position[good] = measured[good]
    return trace


def find_traces(frame, reference_positions, *, average=50, threshold=0.05,
                match_tolerance=2.0, bad_pixel_bits=None):
    """Find the fiber traces on one chip of a flat-field exposure.

    1. Masked pixels are set to NaN and each row is smoothed with a running
       median over ``average`` columns (IDL ``zap``), which also rejects
       cosmic-ray remnants and hot pixels.
    2. As IDL ``apmkpsf_epsf``: a vertical profile is the robust
       (2.5-sigma clipped) mean of columns 900-1100 of each row, times 201,
       smoothed over 5 rows (IDL ``smooth(p,4,/nan)``).  Peaks higher than
       both neighbours and above ``threshold`` x the highest peak (and at
       least 5000) are found (IDL ``findpeak``) and refined with a
       3-point parabola.
    3. Each peak is matched to the nearest reference position within
       ``match_tolerance`` pixels; this gives the fiber row of the trace.
       When two peaks match the same fiber, the one kept is the one
       closest once the mean offset of all peaks (a shift of the whole
       frame) is allowed for, as IDL does.
       Unmatched peaks are dropped, and fibers with no peak (e.g. dead
       fibers) are left out.
    4. Each trace is followed column by column outward from the middle,
       as IDL ``apmkpsf_epsf`` does (see :func:`_follow_traces`): on a
       running median of each row over ``average`` columns (IDL ``zap``),
       a flux-weighted centroid of the 5 rows around the previous
       column's position.  A column whose window has a masked pixel gives
       no centroid, and the trace keeps its last position, so masked
       regions can not pull a trace onto its neighbour.  Columns within
       ``average`` of the edges are not followed.
    5. A quadratic in x is fit to each trace's centroids between columns
       ``average`` and ``nx - 1 - average`` (exclusive).

    Parameters
    ----------
    frame : dict
        One chip of an ap2D frame (as from ``load.frame(num)[chip]``):
        ``"flux"`` (ny, nx) and optionally ``"mask"`` (ny, nx) pixel mask.
    reference_positions : array-like of float, shape (nfiber,)
        Expected row of every fiber at the middle column, in fiber row
        order (usually 300 values).  From the Fiber calibration or the
        default fiber positions file.
    average : int, optional, keyword-only
        Width in columns of the running median.  Default 50.
    threshold : float, optional, keyword-only
        Smallest peak to keep, as a fraction of the highest peak.
        Default 0.05.
    match_tolerance : float, optional, keyword-only
        Largest distance in pixels between a peak and its reference
        position.  Default 2.0.
    bad_pixel_bits : int, optional, keyword-only
        Mask bits that mark a pixel bad.  Default
        ``PixelBitMask().badval()``.

    Returns
    -------
    solution : TraceSolution
        The matched fibers and their fitted traces.

    Raises
    ------
    ValueError
        If the arrays are not matching 2-D arrays, the reference is
        empty, ``average`` is out of range, no peaks match the reference,
        or a trace has fewer than 3 good centroids.
    """
    flux = np.asarray(frame["flux"], float).copy()
    mask = np.asarray(frame.get("mask", np.zeros_like(flux)))
    if flux.ndim != 2 or mask.shape != flux.shape:
        raise ValueError("frame flux and mask must be matching 2-D arrays")
    reference = np.asarray(reference_positions, float)
    if reference.ndim != 1 or reference.size == 0:
        raise ValueError("reference_positions must be a nonempty 1-D array")
    if average < 1 or average * 2 >= flux.shape[1]:
        raise ValueError("average is incompatible with the detector width")
    bits = PixelBitMask().badval() if bad_pixel_bits is None else bad_pixel_bits
    flux[(mask.astype(np.uint64) & int(bits)) != 0] = np.nan
    # IDL: psf = zap(red,[average,1]), a running median along each row
    smooth = numerics.zap(flux, (2 * (int(average) // 2), 1))

    # IDL: p[i] = robust_mean(psf[900:1100,i])*201; ps = smooth(p,4,/nan);
    # ploc = findpeak(ps,level=max([thresh*high,5000.]))
    nx = flux.shape[1]
    center = nx // 2
    lo, hi = max(center - 124, 0), min(center + 77, nx)    # columns 900-1100
    profile = _robust_mean_rows(smooth[:, lo:hi]) * (hi - lo)
    profile = _idl_smooth_nan(profile, 4)
    high = float(np.nanmax(profile))
    minimum = max(threshold * high, 5000.0)
    peak_indices = _findpeak(profile, minimum)
    refined = np.array([_refine_peak(profile, index) for index in peak_indices])
    fibers, centers, distances = _match_peaks(
        refined, reference, tolerance=match_tolerance)
    if fibers.size == 0:
        raise ValueError("No detected traces matched the reference fibers")
    if fibers.size > reference.size:
        raise ValueError("More traces were matched than reference fibers")

    trace = _follow_traces(flux, mask, centers, average=average, smooth=smooth)

    x = np.arange(nx, dtype=float)
    coefficients = np.zeros((fibers.size, 3), dtype=float)
    fitted = np.empty_like(trace)
    for index in range(fibers.size):
        # IDL: gd = where(y gt average and y lt 2047-average and finite(trace))
        good = (np.isfinite(trace[index]) & (x > average)
                & (x < nx - 1 - average))
        if good.sum() < 3:
            raise ValueError(f"Insufficient valid centroids for fiber {fibers[index]}")
        coefficients[index] = np.polynomial.polynomial.polyfit(
            x[good], trace[index, good], 2)
        fitted[index] = np.polynomial.polynomial.polyval(
            x, coefficients[index])
    return TraceSolution(
        fibers=fibers, trace=fitted, coefficients=coefficients,
        peak_positions=centers,
        mean_distance=float(np.mean(distances)),
    )


def build_empirical_psf(frame, solution, *, half_width=7,
                        smooth_columns=50):
    """Make a simple empirical PSF: each fiber's own light, per column.

    A quick alternative to :func:`build_empirical_psf_idl` that does not
    deblend neighboring fibers.  The flux is boxcar smoothed along rows
    over ``smooth_columns``, and for each fiber and column the pixels
    within ``half_width`` rows of the trace are normalized to sum to 1.
    Masked and nonfinite pixels count as 0.  Not used by the pipeline
    builders.

    Parameters
    ----------
    frame : dict
        One chip of an ap2D frame: ``"flux"`` (ny, nx) and optionally
        ``"mask"`` (any nonzero value is bad).
    solution : TraceSolution
        Traces from :func:`find_traces`.
    half_width : int, optional, keyword-only
        Rows on each side of the trace included in the profile.
        Default 7.
    smooth_columns : int, optional, keyword-only
        Boxcar width along rows.  Default 50.

    Returns
    -------
    profiles : list of dict
        One per trace, in the apEPSF layout used by ``loadepsf`` and
        ``saveepsf``: ``"fiber"`` (fiber row), ``"cent"`` (trace row at
        each column, float32), ``"lo"`` and ``"hi"`` (first and last
        detector row of the image) and ``"img"`` (float32 array of shape
        (hi-lo+1, nx), each column summing to 1 or 0).
    """
    flux = np.asarray(frame["flux"], float).copy()
    mask = np.asarray(frame.get("mask", np.zeros_like(flux)))
    flux[(mask != 0) | ~np.isfinite(flux)] = 0.0
    flux = uniform_filter1d(flux, smooth_columns, axis=1, mode="nearest")
    ny, nx = flux.shape
    output = []
    for fiber, trace in zip(solution.fibers, solution.trace):
        row_min = max(int(np.floor(np.min(trace))) - half_width, 0)
        row_max = min(int(np.ceil(np.max(trace))) + half_width, ny - 1)
        image = np.zeros((row_max - row_min + 1, nx), dtype=np.float32)
        for column, center in enumerate(trace):
            rows = np.arange(row_min, row_max + 1)
            use = np.abs(rows - center) <= half_width
            values = np.maximum(flux[rows, column], 0.0) * use
            total = values.sum()
            if total > 0:
                image[:, column] = values / total
        output.append({
            "fiber": int(fiber), "cent": trace.astype(np.float32),
            "lo": row_min, "hi": row_max, "img": image,
        })
    return output



def _idl_fill_bad_x(image, widths=(10, 50, 100, 200, 300)):
    """IDL mkepsf ``/filter``: fill non-finite pixels with running medians.

    For each width, every non-finite pixel gets ``zap(tmp, [width, 1])`` at
    that pixel: the upper median of the finite values in columns
    x-width/2..x+width/2 of its row (truncated at the edges).
    """
    from numpy.lib.stride_tricks import as_strided
    tmp = np.asarray(image, dtype=np.float32).copy()
    nx = tmp.shape[1]
    for width in widths:
        half = int(width) // 2
        bad = ~np.isfinite(tmp)
        if not bad.any():
            break
        snapshot = tmp.copy()
        size = 2 * half + 1
        for row in np.flatnonzero(bad.any(axis=1)):
            columns = np.flatnonzero(bad[row])
            padded = np.full(nx + 2 * half, np.nan)
            padded[half:half + nx] = snapshot[row]
            windows = as_strided(padded, shape=(nx, size),
                                 strides=(padded.strides[0],) * 2,
                                 writeable=False)[columns]
            ordered = np.sort(windows, axis=1)
            count = np.isfinite(ordered).sum(axis=1)
            value = ordered[np.arange(columns.size), np.minimum(count // 2, size - 1)]
            tmp[row, columns] = np.where(count > 0, value, np.nan)
    return tmp


def _idl_mean_frames(frames, bits):
    """IDL mkepsf average: bad pixels (mask AND badmask) become NaN and the
    plain float32 mean propagates them."""
    total = None
    for frame in frames:
        flux = np.asarray(frame["flux"], dtype=np.float32).copy()
        flux[(np.asarray(frame["mask"]).astype(np.int64) & int(bits)) != 0] = np.nan
        total = flux if total is None else total + flux
    return total / np.float32(len(frames))


def _next_trace_index(centers, rows):
    """For each row, the index of the trace at or above it, as IDL's scan
    ``while trace[i,k2] lt j and k2 lt ntrace-1 do k2+=1`` finds it.

    The scan only moves forward, so it also works when two fitted traces
    cross near the chip edge.  For sorted traces it equals
    ``searchsorted(centers, rows)`` clipped to ``ntrace-1``.
    """
    ntrace = len(centers)
    if not np.any(np.diff(centers) < 0):
        return np.minimum(np.searchsorted(centers, rows, side="left"), ntrace - 1)
    k2 = np.zeros(len(rows), int)
    k = 0
    for n, row in enumerate(rows):
        while centers[k] < row and k < ntrace - 1:
            k += 1
        k2[n] = k
    return k2


def build_empirical_psf_idl(frame, solution, *, sparse_profiles=None, dmax=7,
                            average=50, scat=1, bad_pixel_bits=None):
    """Make the empirical PSF (apEPSF profiles) of one chip, deblending fibers.

    Python port of the profile part of IDL ``apmkpsf_epsf.pro``.  This is
    what :func:`build_psf` and :func:`build_sparse` use.

    1. Subtract scattered light (see ``scat``) and set bad pixels to NaN.
    2. Smooth each row with a running median over ``average`` columns
       (IDL ``zap``).  Rows that are entirely bad (mask bit 0), except the
       first and last 4, are set to 0.
    3. In each column, split the light of every row (from row 4 to
       ny-5) between the two traces above and below it.  Each trace's
       weight is its PSF value at that distance: the sparse-PSF profile of
       the nearest sparse trace if ``sparse_profiles`` is given, otherwise
       a Gaussian with sigma = 2 pixels.  Traces more than ``dmax`` rows
       away get no weight.  This deblends neighboring fibers whose wings
       overlap.
    4. Normalize each trace's share so it sums to 1 in each column.
    5. Trim each image to the rows with signal.  Traces with no signal
       are dropped, as in IDL.

    Parameters
    ----------
    frame : dict
        One chip of an ap2D frame (or of the combined sparse image):
        ``"flux"`` (ny, nx) and optionally ``"mask"`` (ny, nx).
    solution : TraceSolution
        Traces from :func:`find_traces`.  ``solution.trace`` must be
        sorted by row in every column.
    sparse_profiles : list of dict, optional, keyword-only
        apEPSF profiles of a sparse-pack exposure (``loadepsf`` output),
        where only every few fibers are lit so the full wings of the PSF
        are seen.  Default None: use a Gaussian.
    dmax : int, optional, keyword-only
        Largest distance in rows from a trace that gets light.  Default 7
        (21 for the sparse calibration).
    average : int, optional, keyword-only
        Running-median width in columns.  Default 50.
    scat : {0, 1, 2}, optional, keyword-only
        Scattered light removal.  0: none.  1: subtract one level for the
        whole chip.  2: subtract a smooth 2-D model made from a grid of
        51x51-pixel boxes.  Default 1.
    bad_pixel_bits : int, optional, keyword-only
        Mask bits that mark a pixel bad.  Default
        ``PixelBitMask().badval()``.

    Returns
    -------
    profiles : list of dict
        One per trace with signal, in the apEPSF layout: ``"fiber"``
        (fiber row), ``"cent"`` (trace row at each column), ``"lo"``,
        ``"hi"`` (first and last detector row) and ``"img"`` (float32,
        shape (hi-lo+1, nx)).

    Notes
    -----
    Traces whose fits cross near the chip edge are handled as IDL does
    (see :func:`_next_trace_index`).
    """
    red = np.asarray(frame["flux"], dtype=float).copy()
    mask = np.asarray(frame.get("mask", np.zeros(red.shape, int)))
    ny, nx = red.shape
    if scat == 2:
        red -= numerics.scat_remove_surface(red)
    elif scat:
        red -= numerics.scat_remove_level(red)
    bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
    red[(mask.astype(np.uint64) & bits) != 0] = np.nan
    psf = numerics.zap(red, (2 * (int(average) // 2), 1))
    # IDL: where(mask[*,j] and badmask() gt 0) -- precedence makes this
    # bit 0 only; rows that are entirely bad are zeroed.
    rowbad = np.all((mask.astype(np.int64) & 1) != 0, axis=1)
    rowbad[:4] = rowbad[ny - 4:] = False
    psf[rowbad] = 0.0

    trace = np.asarray(solution.trace, dtype=float)
    ntrace = trace.shape[0]
    lo = np.zeros(ntrace, int)
    hi = np.zeros(ntrace, int)
    for k in range(ntrace):
        good = np.isfinite(trace[k])
        if good.any():
            lo[k] = max(int(np.floor(trace[k, good].min() - dmax)), 0)
            hi[k] = min(int(np.ceil(trace[k, good].max() + dmax)), ny - 1)
    height = int((hi - lo).max()) + 1
    images = np.zeros((ntrace, height, nx), dtype=np.float32)

    if sparse_profiles:
        scent = np.array([np.asarray(p["cent"], float) for p in sparse_profiles])
        slo = np.array([int(p["lo"]) for p in sparse_profiles])
        sheight = np.array([np.asarray(p["img"]).shape[0] for p in sparse_profiles])
        simg = np.zeros((len(sparse_profiles), int(sheight.max()), nx))
        for index, profile in enumerate(sparse_profiles):
            simg[index, :sheight[index]] = profile["img"]

    rows = np.arange(4, ny - 4)
    sig2 = 2 * 2.0 ** 2
    for i in range(nx):
        column = psf[:, i]
        if not np.isfinite(column).any():
            continue
        centers = trace[:, i]
        k2 = _next_trace_index(centers, rows)
        k1 = np.maximum(k2 - 1, 0)
        d2 = rows - centers[k2]
        d1 = np.where(k1 != k2, rows - centers[k1], dmax + 1.0)
        if sparse_profiles:
            nearest = np.argmin(np.abs(scent[:, i][None, :] - rows[:, None]), axis=1)
            base = scent[nearest, i] - slo[nearest]
            weights = []
            for d in (d1, d2):
                sd = base + d
                floor_ = np.trunc(sd).astype(int)            # IDL fix()
                use = ((np.abs(d) < dmax) & (sd > -0.5)      # nint(sd) >= 0
                       & (floor_ + 1 < sheight[nearest]))
                f0 = np.clip(floor_, 0, simg.shape[1] - 2)
                wlo = simg[nearest, f0, i]
                whi = simg[nearest, f0 + 1, i]
                weights.append(np.where(use, wlo + (sd - floor_) * (whi - wlo), 0.0))
            w1, w2 = weights
        else:
            w1 = np.where(np.abs(d1) < dmax, np.exp(-d1 ** 2 / sig2), 0.0)
            w2 = np.where(np.abs(d2) < dmax, np.exp(-d2 ** 2 / sig2), 0.0)
        wtot = w1 + w2
        assign = wtot > 0
        value = column[rows]
        with np.errstate(invalid="ignore", divide="ignore"):
            c1 = np.where(assign, value * w1 / wtot, 0.0)
            c2 = np.where(assign, value * w2 / wtot, 0.0)
        c1 = np.where(k1 == k2, 0.0, c1)   # tmp[j,k2] overwrites tmp[j,k1]
        norm = (np.bincount(k1, weights=c1, minlength=ntrace)
                + np.bincount(k2, weights=c2, minlength=ntrace))
        with np.errstate(invalid="ignore"):
            usable = norm > 0
        for contribution, k in ((c1, k1), (c2, k2)):
            with np.errstate(invalid="ignore"):
                select = (contribution > 0) & usable[k]
            kk = k[select]
            yy = rows[select] - lo[kk]
            inside = (yy >= 0) & (yy <= hi[kk] - lo[kk])
            kk, yy = kk[inside], yy[inside]
            images[kk, yy, i] = contribution[select][inside] / norm[kk]

    output = []
    for k in range(ntrace):
        image = images[k, :hi[k] - lo[k] + 1]
        total = np.nansum(image, axis=1)
        index = np.flatnonzero(np.isfinite(total) & (total != 0))
        if index.size == 0:
            continue
        i1, i2 = int(index.min()), int(index.max())
        output.append({
            "fiber": int(solution.fibers[k]),
            "cent": trace[k].astype(np.float32),
            "lo": int(lo[k] + i1), "hi": int(lo[k] + i2),
            "img": image[i1:i2 + 1].copy(),
        })
    return output

def _reference_positions(load, chip_index, *, fiberid=None, yshift=0.0):
    """Reference trace positions of one chip.

    Parameters
    ----------
    load : ApLoad
    chip_index : int
        0, 1 or 2 for chips a, b, c.
    fiberid : int, optional, keyword-only
        Fiber calibration (apFiber) to take the positions from, at column
        1000.  Default (None or <= 0): the default positions in
        ``$APOGEE_DRP_DIR/data/cal/<instrument>_fiber_positions.fits``.
    yshift : float, optional, keyword-only
        Shift added to the default positions.  Default 0.

    Returns
    -------
    numpy.ndarray
        Row of each of the 300 fiber rows, shape (300,).

    Raises
    ------
    ValueError
        If the Fiber calibration doesn't have 300 traces.
    RuntimeError
        If ``APOGEE_DRP_DIR`` is not set (default positions).
    """
    if fiberid is not None and int(fiberid) > 0:
        trace = dm.read_files("Fiber", load.filename(
            "Fiber", num=fiberid, chip=CHIPS[chip_index])).trace
        trace = np.asarray(trace)
        # The index of the reference is used as the fiber row, so a Fiber
        # calibration missing dead fibers would shift every later label.
        if trace.shape[0] != 300:
            raise ValueError(f"Fiber calibration {fiberid} has {trace.shape[0]} "
                             "traces; 300 (one per fiber row) are required")
        return trace[:, 1000]   # IDL apmkpsf_epsf: fibers = ref[1000,*]
    root = os.environ.get("APOGEE_DRP_DIR")
    if root is None:
        raise RuntimeError("APOGEE_DRP_DIR is required for reference fiber positions")
    filename = Path(root) / "data" / "cal" / f"{load.instrument}_fiber_positions.fits"
    positions = np.asarray(fits.getdata(filename), float)
    # The file is (nfiber, nchip) in numpy order (IDL reads it as [chip, fiber]).
    if positions.shape[0] != 300 and positions.shape[-1] == 300:
        positions = positions.T
    return positions[:, chip_index] + float(yshift)


def _fill_missing_fibers(solution, nfibers=300):
    """Return a solution with one trace per fiber row, in row order.

    Fiber calibrations are used as references whose row index is the fiber
    row (fiberid = 300 - row).  Fibers without light in the flat are filled
    by interpolating the measured traces in row index.
    """
    fibers = np.asarray(solution.fibers, int)
    if fibers.size == nfibers and np.array_equal(fibers, np.arange(nfibers)):
        return solution
    rows = np.arange(nfibers)
    trace = np.empty((nfibers, solution.trace.shape[1]), float)
    for column in range(trace.shape[1]):
        trace[:, column] = np.interp(rows, fibers, solution.trace[:, column])
    trace[fibers] = solution.trace
    coefficients = np.empty((nfibers, 3), float)
    for row in range(3):
        coefficients[:, row] = np.interp(rows, fibers, solution.coefficients[:, row])
    coefficients[fibers] = solution.coefficients
    peaks = np.interp(rows, fibers, solution.peak_positions)
    peaks[fibers] = solution.peak_positions
    return TraceSolution(fibers=rows, trace=trace, coefficients=coefficients,
                         peak_positions=peaks,
                         mean_distance=solution.mean_distance)


def _write_trace(filename, solution, header, kind="ETrace"):
    """Write an apETrace or apFiber file through the datamodel.

    Parameters
    ----------
    filename : str or Path
    solution : TraceSolution
        ``trace`` (ntrace, 2048) is written as float32; ``fibers`` and
        ``mean_distance`` give the NTRACE and AVGDIST cards.
    header : astropy.io.fits.Header
        Header of the frame; copied, with EXTNAME = ETRACE added and EXTEND
        removed (astropy never wrote EXTEND in these single-HDU files).
    kind : {"ETrace", "Fiber"}, optional
        File type.  Default "ETrace".

    Returns
    -------
    None
    """
    hdr = header.copy()
    hdr["NTRACE"] = len(solution.fibers)
    hdr["AVGDIST"] = solution.mean_distance
    hdr["EXTNAME"] = "ETRACE"
    # A single-HDU file: astropy has always written it without EXTEND.
    hdr.remove("EXTEND", ignore_missing=True)
    dm.write_files(Trace(trace=solution.trace.astype(np.float32), header=hdr),
                   kind, filename)


def _combine_profiles(dense_profiles, sparse_profiles):
    """Use dense cores and sparse wings on a common absolute-pixel grid."""
    sparse_by_fiber = {int(profile["fiber"]): profile
                       for profile in sparse_profiles}
    combined = []
    for dense in dense_profiles:
        sparse = sparse_by_fiber.get(int(dense["fiber"]))
        if sparse is None:
            combined.append(dense)
            continue
        lo = min(int(dense["lo"]), int(sparse["lo"]))
        hi = max(int(dense["hi"]), int(sparse["hi"]))
        nx = dense["img"].shape[1]
        image = np.zeros((hi - lo + 1, nx), dtype=np.float32)
        sparse_slice = slice(int(sparse["lo"]) - lo, int(sparse["hi"]) - lo + 1)
        dense_slice = slice(int(dense["lo"]) - lo, int(dense["hi"]) - lo + 1)
        image[sparse_slice] = sparse["img"]
        image[dense_slice] = dense["img"]
        centers = np.asarray(dense["cent"], float)[None, :]
        rows = np.arange(lo, hi + 1, dtype=float)[:, None]
        core = np.abs(rows - centers) <= 5.0
        sparse_image = np.zeros_like(image)
        sparse_image[sparse_slice] = sparse["img"]
        image[~core] = sparse_image[~core]
        totals = image.sum(axis=0, keepdims=True)
        np.divide(image, totals, out=image, where=totals > 0)
        combined.append({**dense, "lo": lo, "hi": hi, "img": image})
    return combined


def _fix_bad_row(frame, chip_index):
    """Replace chip c's bad row 1842 by the mean of rows 1841 and 1843.

    IDL ``apmkpsf`` does this to the flat before finding the traces and
    making the profiles, for the fiber (``/etraceonly``) and PSF builds.
    Only the flux is changed.  Returns the frame (a copy for chip c).
    """
    if chip_index != 2 or frame["flux"].shape[0] <= 1843:
        return frame
    frame = dict(frame)
    flux = np.array(frame["flux"], copy=True)
    flux[1842] = (flux[1841] + flux[1843]) * 0.5
    frame["flux"] = flux
    return frame


def _write_psf(filename, frame, solution, profiles, *, frameid=None,
               chip_index=None, merged=False):
    """Write an apPSF file through the datamodel, or the merged PSF file.

    The file has, as IDL ``apmkpsf`` writes it:

    - the TRACE table: fiber, centre coefficients (the quadratic in pixel
      x), FWHM and GAUSSY from a Gaussian fit at the middle column
      (:func:`.psfwidth.trace_fwhm`), and flux coefficients (a quartic fit
      of a 5-row sum along the trace);
    - the PSF image: all empirical profiles summed;
    - TRACESET: the trace polynomials in x scaled to [-1, 1]
      (:func:`.psfwidth.trace_traceset`; cards FUNC, XMIN, XMAX);
    - WIDTHSET: legendre fits of the proftype-3 profile width along each
      trace (:func:`.psfwidth.flat_width_set`; cards FUNC, XMIN, XMAX,
      PROFTYPE, MEDWID1-4 and MEDWIDTH).

    The widths are what extraction types 1-3 use; types 4 and 5 use the
    apEPSF profiles.

    Parameters
    ----------
    filename : str or Path
    frame : dict
        The 2D frame: ``flux``, ``err`` and ``mask`` (2048, 2048) and
        ``header``.
    solution : TraceSolution
        Traces found in the frame.
    profiles : list of dict
        Empirical profile of each trace (``lo``, ``hi``, ``img``).
    frameid : int, optional, keyword-only
        Exposure number, for :func:`.psfwidth.idl_width_patches`.
    chip_index : int, optional, keyword-only
        0, 1 or 2, for :func:`.psfwidth.idl_width_patches`.
    merged : bool, optional, keyword-only
        Write the merged file (:func:`.psffile.write_psf_file`: the same
        TRACE table, TRACESET and WIDTHSET, plus the profiles and AVGDIST,
        without the summed image) instead of the apPSF.  Default False.

    Returns
    -------
    None
    """
    from . import psfwidth
    from .. import traceextract
    nx = frame["flux"].shape[1]
    # 1. TRACE table
    trace_dtype = np.dtype([
        ("fiber", np.int16), ("coef", np.float64, (3,)),
        ("fwhm", np.float32), ("fluxcoef", np.float64, (5,)),
        ("gaussy", np.float32),
    ])
    table = np.zeros(len(solution.fibers), dtype=trace_dtype)
    table["fiber"] = solution.fibers
    table["coef"] = solution.coefficients
    fwhm, gaussy = psfwidth.trace_fwhm(frame["flux"], solution.trace)
    # A failed fit takes the median FWHM and the trace row
    good = np.isfinite(fwhm)
    table["fwhm"] = np.where(good, fwhm, np.median(fwhm[good]) if good.any() else 2.355)
    table["gaussy"] = np.where(np.isfinite(gaussy), gaussy, solution.trace[:, nx // 2])
    x = np.arange(nx, dtype=float)
    psf_image = np.zeros_like(frame["flux"], dtype=np.float32)
    for index, (trace, profile) in enumerate(zip(solution.trace, profiles)):
        spectrum = np.array([
            np.sum(frame["flux"][max(int(round(y))-2, 0):int(round(y))+3, col])
            for col, y in enumerate(trace)
        ])
        table["fluxcoef"][index] = np.polynomial.polynomial.polyfit(
            x, np.nan_to_num(spectrum, nan=np.nanmedian(spectrum)), 4)
        lo, hi = profile["lo"], profile["hi"]
        psf_image[lo:hi + 1] += profile["img"]
    # 2. TRACESET and WIDTHSET
    traceset = psfwidth.trace_traceset(solution.coefficients, nx=nx)
    widthset, medwidth = psfwidth.flat_width_set(frame, traceextract.traceset2xy(traceset))
    if frameid is not None and chip_index is not None:
        # The night from the exposure number (its first four digits count
        # nights from MJD 55562)
        mjd = int(frameid) // 10000 + 55562
        psfwidth.idl_width_patches(widthset, frameid, mjd, chip_index)
    header = frame["header"].copy()
    header["NTRACES"] = len(solution.fibers)
    # 3. Write: the merged file, or the apPSF
    if merged:
        from .. import psffile
        header["AVGDIST"] = solution.mean_distance
        wset = dict(widthset)
        wset["medwidth"] = np.asarray(medwidth, dtype=float)
        psffile.write_psf_file(filename, epsf=profiles, coef=solution.coefficients,
                               fwhm=table["fwhm"], gaussy=table["gaussy"],
                               fluxcoef=table["fluxcoef"], traceset=traceset,
                               widthset=wset, header=header, nx=nx)
        return
    psf = PSFCal(traces=table, image=psf_image,
                 traceset=traceset["coeff"], widthset=widthset["coeff"], header=header)
    # The trace table is written from the record array, as it always was.
    psf.io.headers["traces"] = fits.BinTableHDU(table, name="TRACE").header
    tset_head = fits.Header()
    tset_head["EXTNAME"] = "TRACESET"
    for key in ("func", "xmin", "xmax"):
        tset_head[key.upper()] = traceset[key]
    wset_head = fits.Header()
    wset_head["EXTNAME"] = "WIDTHSET"
    for key in ("func", "xmin", "xmax", "proftype"):
        wset_head[key.upper()] = widthset[key]
    # IDL writes MEDWIDTH1-4, which sxaddpar cuts to one 8-character
    # MEDWIDTH card holding the last (UR) value; keep that card and add
    # the four quadrants as MEDWID1-4.
    wset_head["MEDWIDTH"] = (float(medwidth[3]), "median width, upper right (IDL)")
    for i, value in enumerate(medwidth):
        wset_head["MEDWID%d" % (i + 1)] = (float(value), "median width, %s" % ("LL", "LR", "UL", "UR")[i])
    psf.io.headers["traceset"] = tset_head
    psf.io.headers["widthset"] = wset_head
    dm.write_files(psf, "PSF", filename)


def build_fiber(frameid, *, apred="daily", telescope="apo25m", darkid=None,
                flatid=None, bpmid=None, yshift=None, average=50,
                clobber=False, unlock=False, verbose=False,
                reference_positions: Mapping[str, np.ndarray] | None = None):
    """Build a fiber trace calibration (apFiber) from one flat exposure.

    The Fiber calibration gives the row of all 300 fibers on each chip,
    and is used as the reference for identifying fibers in later PSF,
    sparse and wavelength calibrations.  ``makecal("fiber", frameid)``
    and ``makecal --fiber <frameid>`` call it with the calibrations valid
    at that MJD and the ``yshift`` from the fiber row of the master
    calibration file.

    1. Processes the exposure to ap2D (dark, flat and BPM, no cosmic-ray
       detection, Fowler sampling with 1 read).
    2. For each chip, finds the traces with :func:`find_traces`, using
       the default fiber positions (``data/cal/<instrument>_fiber_
       positions.fits``) shifted by ``yshift`` as the reference.
    3. Fills in fibers with no light (dead or unplugged) by interpolating
       the neighboring traces, so all 300 rows are present, and writes the
       traces.

    Parameters
    ----------
    frameid : int
        Exposure number of a dome or quartz flat with all fibers lit.
        Also the Fiber calibration ID.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid, flatid, bpmid : int, optional, keyword-only
        Dark, flat and BPM calibrations used to process the exposure.
        Default None (not applied).
    yshift : float or sequence of 3 float, optional, keyword-only
        Shift in rows added to the default fiber positions, one value or
        one per chip (a, b, c), for when the traces have moved on the
        detector.  Default None (0).
    average : int, optional, keyword-only
        Smoothing width in columns for :func:`find_traces`.  Default 50.
    clobber : bool, optional, keyword-only
        Rebuild even if it exists.  Default False.  The exposure is
        always processed afresh, in ``fiber/work/<frameid>/``.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    reference_positions : dict of str to ndarray, optional, keyword-only
        Reference fiber rows per chip (``{"a": ..., "b": ..., "c": ...}``)
        to use instead of the default positions.  For tests.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If no traces match the reference positions.
    RuntimeError
        If ``APOGEE_DRP_DIR`` is not set (needed for the default positions).

    Notes
    -----
    Writes ``<p>Fiber-<chip>-<frameid>.fits`` per chip: a float32 image
    of shape (300, 2048) with the row of each fiber row at every column,
    and NTRACE, AVGDIST (mean peak offset from the reference) and EXTNAME
    = ETRACE in the header.

    Examples
    --------
    >>> from apogee_drp.apred.cal.psfcal import build_fiber
    >>> build_fiber(53920003, yshift=[1.6, 2.4, 2.4], darkid=15640003,   # doctest: +SKIP
    ...             flatid=2410013, bpmid=15640003)
    """
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "fiber", frameid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        # The y shift of the reference positions, per chip
        shifts = np.broadcast_to(0.0 if yshift is None else yshift, (3,))
        # Reduce the flat to 2D: its own 3D settings, in fiber/work/<frameid>/
        #  (deleted after)
        with BuilderSpectra(load, "fiber", frameid, verbose=verbose) as work:
            work.ap3d([frameid], darkid=darkid, flatid=flatid, bpmid=bpmid,
                      settings=LAMP_3D)
            frames = work.frame(frameid)
        # Find the traces of each chip, add the fibers not found from the
        #  reference, and write them
        for index, chip in enumerate(CHIPS):
            # Chip c row 1842 is bad (IDL apmkpsf, also with /etraceonly)
            frame = _fix_bad_row(frames[chip], index)
            reference = (reference_positions[chip] if reference_positions
                         is not None else _reference_positions(
                             load, index, yshift=shifts[index]))
            solution = find_traces(frame, reference, average=average)
            solution = _fill_missing_fibers(solution, reference.size)
            _write_trace(outputs[index], solution, frame["header"], "Fiber")


def build_sparse(frames, *, apred="daily", telescope="apo25m", darkid=None,
                 flatid=None, bpmid=None, fiberid=None, darkframes=None,
                 maxread=None, dmax=21, average=50, threshold=0.2,
                 filter_bad=True, scat=2,
                 clobber=False, unlock=False, verbose=False):
    """Build a sparse-pack PSF calibration (apSparse) from sparse flats.

    Python version of the sparse part of IDL ``mkepsf.pro``.  In sparse
    flats only every few fibers are lit, so the full PSF of each lit fiber,
    including its wings, can be measured without overlap from its
    neighbors.  These profiles are later used to deblend the dense PSF
    (:func:`build_psf`) and to make the model PSF.
    ``makecal("sparse", sparseid)`` and ``makecal --sparse <sparseid>``
    call it with the ``frames``, ``darkframes``, ``dmax`` and ``maxread``
    of the sparse row in the master calibration file.

    1. Processes the sparse frames to ap2D (Fowler sampling, 1 read), and
       the dark frames up the ramp, all without cosmic-ray detection and
       using only the first ``maxread`` reads.
    2. For each chip, averages the sparse frames, subtracts the average of
       the dark frames (taken with the same lamps off, to remove thermal
       glow) and fills bad pixels along rows if ``filter_bad``.
    3. Finds the traces of the lit fibers (:func:`find_traces`, using the
       Fiber calibration as reference) and makes their empirical PSF with
       :func:`build_empirical_psf_idl` (Gaussian deblending, ``dmax``,
       2-D scattered light removal).

    Parameters
    ----------
    frames : int or array-like of int
        Exposure numbers of the sparse flats.  The first is the sparse ID.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid, flatid, bpmid : int, optional, keyword-only
        Dark, flat and BPM calibrations used for processing.
    fiberid : int, optional, keyword-only
        Fiber calibration used as the trace reference.  Default None: the
        default fiber positions.
    darkframes : int or array-like of int, optional, keyword-only
        Exposure numbers of dark frames to subtract.  Values <= 0 are
        ignored.  Default None.
    maxread : sequence of 3 int, optional, keyword-only
        Last read to use for chips a, b and c, to avoid saturation.
        Default None: all reads.
    dmax : int, optional, keyword-only
        Largest distance in rows from a trace included in its profile.
        Default 21.
    average : int, optional, keyword-only
        Smoothing width in columns.  Default 50.
    threshold : float, optional, keyword-only
        Peak threshold for :func:`find_traces`.  Default 0.2.
    filter_bad : bool, optional, keyword-only
        Fill bad pixels by interpolating along rows (IDL /filter).
        Default True.
    scat : {0, 1, 2}, optional, keyword-only
        Scattered light removal, see :func:`build_empirical_psf_idl`.
        Default 2.
    clobber : bool, optional, keyword-only
        Rebuild even if it exists.  Default False.  The exposures are
        always processed afresh, in ``sparse/work/<id>/``.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``frames`` is empty or no traces are found.

    Notes
    -----
    Writes ``<p>Sparse-<id>.fits``, the dark-subtracted sparse image of
    all three chips (float32, shape (3, 2048, 2048)), and
    ``<p>EPSF-<chip>-<id>.fits`` per chip with the empirical PSF profiles
    (read with ``apogee_drp.apred.psf.loadepsf``).

    Examples
    --------
    >>> from apogee_drp.apred.cal.psfcal import build_sparse
    >>> build_sparse(range(2410059, 2410069), darkframes=[2410058, 2410069],   # doctest: +SKIP
    ...              maxread=[30, 30, 20], dmax=21, darkid=15640003,
    ...              flatid=2410013, bpmid=15640003, fiberid=53920003)
    """
    exposures = np.atleast_1d(frames).astype(int).tolist()
    if not exposures:
        raise ValueError("frames must contain at least one exposure")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    outid = exposures[0]
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "sparse", outid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        dark_exposures = ([] if darkframes is None else [
            value for value in np.atleast_1d(darkframes).astype(int).tolist()
            if value > 0
        ])
        # Its own 3D settings, in sparse/work/<outid>/ (deleted after)
        with BuilderSpectra(load, "sparse", outid, verbose=verbose) as work:
            work.ap3d(exposures, darkid=darkid, flatid=flatid, bpmid=bpmid,
                      maxread=maxread, settings=LAMP_3D)
            darks_only = [value for value in dark_exposures
                          if value not in exposures]
            if darks_only:
                # IDL mkepsf: approcess(darkims,darkid=,/nocr,maxread=) -- no
                # nfs=1, so the darks are up-the-ramp (unlike the sparse
                # frames).  An exposure in both lists keeps its first ap2D,
                # as when the old code skipped an existing ap2D.
                work.ap3d(darks_only, darkid=darkid, bpmid=bpmid,
                          maxread=maxread, settings=DARK_UTR_3D)
            frames_by_exposure = {
                exposure: work.frame(exposure) for exposure in exposures
            }
            dark_frames_by_exposure = {
                exposure: work.frame(exposure) for exposure in dark_exposures
            }
        chip_images = []
        bits = PixelBitMask().badval()
        for index, chip in enumerate(CHIPS):
            # IDL mkepsf: NaN-propagating means, dark subtraction, then
            # /filter (makecal passes /filter, thresh=0.2, scat=2).
            # The mean of the sparse frames, minus the mean of the darks,
            #  with bad pixels filled along x
            red = _idl_mean_frames(
                [frames_by_exposure[exposure][chip] for exposure in exposures],
                bits)
            if dark_exposures:
                red = red - _idl_mean_frames(
                    [dark_frames_by_exposure[exposure][chip]
                     for exposure in dark_exposures], bits)
            if filter_bad:
                red = _idl_fill_bad_x(red)
            chip_images.append(red.astype(np.float32))
            frame = {
                "flux": red.astype(float),
                "err": np.ones(red.shape),
                "mask": (~np.isfinite(red)).astype(np.int64),
                "header": frames_by_exposure[exposures[0]][chip]["header"].copy(),
            }
            # 1. The traces, matched to the fiber calibration
            reference = _reference_positions(load, index, fiberid=fiberid)
            solution = find_traces(
                frame, reference, average=average, threshold=threshold)
            # IDL mkepsf -> apmkpsf_epsf without sparseid: Gaussian
            # (sigma=2) deblending of neighbouring traces.
            profiles = build_empirical_psf_idl(
                frame, solution, sparse_profiles=None, dmax=int(dmax),
                average=average, scat=scat)
            # 3. Write apEPSF-<chip>-<id>, then the combined images (apSparse)
            saveepsf(outputs[index + 1], profiles, header=frame["header"],
                     compress=False)
        dm.write_files(Sparse(images=np.stack(chip_images),
                              header=fits.Header({"EXTEND": True})),
                       "Sparse", outputs[0])


def build_psf(frameid, *, apred="daily", telescope="apo25m", darkid=None,
              flatid=None, bpmid=None, sparseid=None, fiberid=None,
              littrowid=None, average=50, clobber=False, unlock=False,
              verbose=False, work=None):
    """Build the PSF calibration (apPSF, apEPSF, apETrace) of a flat exposure.

    Python version of IDL ``mkpsf.pro``/``mkepsf.pro``.  The empirical
    PSF gives, for every fiber and column, the shape of the fiber's light
    across rows.  The extraction (ap2d) uses it to fit the flux of each
    fiber.  ``makecal("psf", frameid)`` and ``makecal --psf <frameid>``
    call it with the calibrations valid at the exposure's MJD.

    1. Processes the exposure to ap2D (dark, flat, BPM and Littrow
       calibrations; Fowler sampling with 1 read; no cosmic-ray
       detection).
    2. For each chip, finds the traces with :func:`find_traces` using the
       Fiber calibration as the reference.
    3. Makes the empirical PSF with :func:`build_empirical_psf_idl`,
       deblending neighboring fibers with the sparse-pack profiles and
       subtracting one scattered-light level.
    4. Writes the three products.

    Parameters
    ----------
    frameid : int
        Exposure number of a dome or quartz flat.  Also the PSF ID.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid, flatid, bpmid, littrowid : int, optional, keyword-only
        Calibrations used to process the exposure.  Default None (not
        applied).
    sparseid : int, keyword-only
        Sparse calibration (see :func:`build_sparse`) whose profiles are
        used for deblending.  Required.
    fiberid : int, optional, keyword-only
        Fiber calibration used as the trace reference.  Default None: the
        default fiber positions.
    average : int, optional, keyword-only
        Smoothing width in columns.  Default 50.
    clobber : bool, optional, keyword-only
        Rebuild even if it exists (and remake the ap2D file, unless
        ``work`` is given).  Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    work : BuilderSpectra, optional, keyword-only
        Process the exposure afresh into this builder's work directory and
        read it from there (the Littrow builder).  Default None: the
        exposures directory, reusing an existing ap2D unless ``clobber``,
        as the nightly PSF always has.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``sparseid`` is missing, or no traces match the reference.

    Notes
    -----
    Writes, per chip:

    ``<p>EPSF-<chip>-<id>.fits``
        Empirical PSF profiles (read with ``psf.loadepsf``).  This is
        what the extraction uses.
    ``<p>PSF-<chip>-<id>.fits``
        IDL-style PSF: a ``TRACE`` table (fiber, trace coefficients,
        FWHM, flux coefficients), a ``PSF`` image of all profiles, and
        ``TRACESET``/``WIDTHSET`` images.
    ``<p>ETrace-<chip>-<id>.fits``
        Trace rows, shape (ntrace, 2048), as for :func:`build_fiber`.

    With the environment variable ``APOGEE_PSF_MERGED`` set (see
    :mod:`apogee_drp.apred.psffile`), only ``<p>PSF-<chip>-<id>.fits`` is
    written per chip, as the merged file: the same TRACE table, TRACESET
    and WIDTHSET plus the profiles (lossless compressed), in place of the
    three files.  Every reader takes either layout.

    Examples
    --------
    >>> from apogee_drp.apred.cal.psfcal import build_psf
    >>> build_psf(61000008, sparseid=2410059, fiberid=53920003,   # doctest: +SKIP
    ...           darkid=15640003, flatid=2410013, bpmid=15640003,
    ...           littrowid=13400052)
    """
    if sparseid is None or int(sparseid) <= 0:
        raise ValueError("sparseid is required to build a full PSF calibration")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "psf", frameid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        # The product files, for chips a, b, c: one merged apPSF if the
        # APOGEE_PSF_MERGED switch is set (psffile), else apPSF, apEPSF and
        # apETrace
        merged = psffile.merged_enabled()
        psf_files = outputs[0:3]
        epsf_files = [load.filename("EPSF", num=frameid, chip=c) for c in CHIPS]
        trace_files = [load.filename("ETrace", num=frameid, chip=c) for c in CHIPS]
        # Reduce the flat to 2D (in the work directory, if given)
        settings = dict(darkid=darkid, flatid=flatid, bpmid=bpmid,
                        littrowid=littrowid, settings=LAMP_3D)
        if work is not None:
            work.ap3d([frameid], **settings)
            frames = work.frame(frameid)
        else:
            ap3d.process_exposures([frameid], load=load, overwrite=clobber,
                                   verbose=verbose, **settings)
            frames = load.frame(frameid)
        for index, chip in enumerate(CHIPS):
            # Chip c row 1842 is bad (IDL apmkpsf)
            frame = _fix_bad_row(frames[chip], index)
            # 1. The traces, matched to the fiber calibration
            reference = _reference_positions(load, index, fiberid=fiberid)
            solution = find_traces(frame, reference, average=average)
            # 2. The profiles.  IDL apmkpsf_epsf: deblend rows between neighbouring traces
            # using the sparse-PSF profiles (/scat level removal).
            sparse_profiles = loadepsf(
                load.filename("EPSF", num=sparseid, chip=chip))
            profiles = build_empirical_psf_idl(
                frame, solution, sparse_profiles=sparse_profiles, dmax=7,
                average=average, scat=1)
            # 3. Write the file(s) of this chip
            _write_psf(psf_files[index], frame, solution, profiles,
                       frameid=frameid, chip_index=index, merged=merged)
            if not merged:
                saveepsf(epsf_files[index], profiles, header=frame["header"],
                         compress=False)
                _write_trace(trace_files[index], solution, frame["header"])


def _validate_model_grid(profiles, labels, offsets):
    """Check that the model-PSF profile grid, its X/Y labels and the offsets
    agree; return them as float arrays.
    """
    profiles = np.asarray(profiles, dtype=float)
    labels = np.asarray(labels, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    if profiles.ndim != 3 or profiles.shape[:2] != labels.shape[1:]:
        raise ValueError("profiles and labels have incompatible grid dimensions")
    if labels.shape[0] != 2 or offsets.ndim != 1:
        raise ValueError("labels must contain X/Y grids and offsets must be 1-D")
    if profiles.shape[2] != offsets.size:
        raise ValueError("profile length must match the offset grid")
    if not np.all(np.isfinite(profiles)) or not np.all(np.isfinite(labels)):
        raise ValueError("ModelPSF grid contains nonfinite values")
    if np.any(profiles < 0):
        raise ValueError("ModelPSF profiles cannot be negative")
    # np.trapezoid was added in NumPy 2.0, which removed np.trapz; the
    # production DRP environment still uses an older NumPy with np.trapz only.
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    normalization = trapezoid(profiles, offsets, axis=2)
    if np.any(normalization <= 0):
        raise ValueError("ModelPSF contains an empty profile")
    normalized = profiles / normalization[:, :, None]
    # PSF.gridinterp() converts query coordinates to float64.  Keeping the
    # profile grid float64 ensures that its direct-corner and interpolated
    # branches return the same dtype, which is required by older Numba.
    return (normalized.astype(np.float64), labels.astype(np.float32),
            offsets.astype(np.float32))


def _write_model_grid(filename, profiles, labels, offsets, *, apred,
                      sparseid, psfid, nfbin, ncbin, halo=None,
                      halo_sigma=None, halo_amp=None):
    """Write an apPSFModel file through the datamodel.

    Parameters
    ----------
    filename : str or Path
    profiles : array_like
        Profile grid, (nybin, nxbin, noffset), written as float64.
    labels : array_like
        Mean x and y of each grid cell, (2, nybin, nxbin), written as
        float32.
    offsets : array_like
        Row offsets of the profile samples, (noffset,), float32.
    apred : str, keyword-only
    sparseid, psfid : int or str, keyword-only
        The calibrations the grid was made from.
    nfbin, ncbin : int, keyword-only
        Number of fiber and column bins.
    halo : astropy Table, optional, keyword-only
        The smooth-halo table (``psf.halo_table``), written as the HALO
        extension.  None writes none.
    halo_sigma, halo_amp : float, optional, keyword-only
        The halo's blur along wavelength (columns) and scale, written as the
        HALOSIG and HALOAMP cards.  Defaults ``psf.HALO_SIGMA`` and
        ``psf.HALO_AMP``.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the profiles, labels and offsets don't agree in shape, or the
        halo table has nonfinite values.
    """
    from .. import psf as psfmod
    profiles, labels, offsets = _validate_model_grid(
        profiles, labels, offsets)
    header = fits.Header({"EXTEND": True})
    header["TYPE"] = "grid"
    header["LOG"] = False
    header["EXTNAME"] = "DATA"
    header["APRED"] = str(apred)
    header["SPARSEID"] = str(sparseid)
    header["PSFID"] = str(psfid)
    header["NFBIN"] = int(nfbin)
    header["NCBIN"] = int(ncbin)
    if halo is not None:
        if not all(np.all(np.isfinite(np.asarray(halo[c], float)))
                   for c in ("column", "knots", "wing")):
            raise ValueError("ModelPSF halo table contains nonfinite values")
        header["HALOSIG"] = (float(psfmod.HALO_SIGMA if halo_sigma is None else halo_sigma),
                             "halo blur along wavelength (columns)")
        header["HALOAMP"] = (float(psfmod.HALO_AMP if halo_amp is None else halo_amp),
                             "halo scale of the sparse wing")
    dm.write_files(PSFModel(profiles=profiles, labels=labels, offsets=offsets,
                            halo=halo, header=header), "PSFModel", filename)


def build_modelpsf(name, *, sparseid, psfid, apred="daily",
                   telescope="apo25m", nfbin=5, ncbin=200,
                   clobber=False, unlock=False, verbose=False):
    """Build a model PSF (apPSFModel): average PSF profiles on an x, y grid.

    The model PSF smooths the empirical PSF of a dense flat over the
    detector, so that a stable PSF can be used for extracting exposures on
    other nights, with the wings taken from the sparse pack.
    ``makecal("modelpsf", name)`` and ``makecal --modelpsf <name>`` call
    it with the ``sparse`` and ``psf`` IDs of the modelpsf row in the
    master calibration file (making them first if they are missing).

    For each chip, ``apogee_drp.apred.psf.makeprofilegrid`` averages the
    profiles of the apEPSF file of ``psfid`` in bins of ``nfbin`` fibers
    by ``ncbin`` columns, combined with the sparse-pack data.  The
    profiles are checked (finite, non-negative), normalized to unit area
    and written.

    Parameters
    ----------
    name : int or str
        Model PSF ID.  Names the output files.
    sparseid : int, keyword-only
        Sparse calibration ID (its apSparse file is used).  Required.
    psfid : int, keyword-only
        PSF calibration ID (its apEPSF files are used).  Required.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    nfbin : int, optional, keyword-only
        Number of fibers averaged in each grid cell.  Default 5.
    ncbin : int, optional, keyword-only
        Number of columns averaged in each grid cell.  Default 200.
    clobber : bool, optional, keyword-only
        Rebuild even if the files exist.  Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``sparseid`` or ``psfid`` is missing, ``nfbin`` or ``ncbin`` is
        not positive, or a profile is empty, negative or nonfinite.
    FileNotFoundError
        If the apSparse or apEPSF input files are missing or empty.
    RuntimeError
        If not all three chip files were written.

    Notes
    -----
    Writes ``<p>PSFModel-<chip>-<name>.fits`` per chip.  The primary HDU
    (EXTNAME = DATA) holds the profiles, float64, numpy shape (nybin,
    nxbin, noffset), each normalized to unit area; header cards TYPE,
    LOG, APRED, SPARSEID, PSFID, NFBIN and NCBIN.  ``LABELS`` holds the
    mean x and y of each grid cell, shape (2, nybin, nxbin), and ``X`` the
    row offsets of the profile samples.  ``HALO`` is a table of the smooth
    halo (see ``psf.HALO_SUBTRACT``): the deblended sparse wing of each
    column bin (columns ``column``, ``knots``, ``wing``), with its blur and
    scale in the HALOSIG and HALOAMP cards of the primary header.

    Examples
    --------
    >>> from apogee_drp.apred.cal.psfcal import build_modelpsf
    >>> build_modelpsf(39870034, sparseid=39870034, psfid=39870034)   # doctest: +SKIP
    """
    if sparseid is None or int(sparseid) <= 0:
        raise ValueError("sparseid is required")
    if psfid is None or int(psfid) <= 0:
        raise ValueError("psfid is required")
    if int(nfbin) <= 0 or int(ncbin) <= 0:
        raise ValueError("nfbin and ncbin must be positive")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "modelpsf", name, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        # The inputs: the sparse images and the PSF's apEPSF files
        sparse_file = load.filename("Sparse", num=sparseid)
        # The profiles: the apEPSF, or the apPSF if it is a merged file
        epsf_files = [psffile.epsf_filename(load, psfid, chip)
                      for chip in CHIPS]
        missing = [
            filename for filename in [sparse_file, *epsf_files]
            if (not Path(filename).is_file()
                or Path(filename).stat().st_size == 0)
        ]
        if missing:
            raise FileNotFoundError(
                "Missing ModelPSF inputs: " + ", ".join(missing))

        # Average the profiles in bins of nfbin fibers by ncbin columns
        for chip, epsf_file, output in zip(CHIPS, epsf_files, outputs):
            _, mean_x, mean_y, profiles, offsets, _, halo = makeprofilegrid(
                epsf_file, sparse_file, nfbin=nfbin, ncbin=ncbin,
                verbose=verbose, return_halo=True)
            labels = np.stack((mean_x, mean_y))
            _write_model_grid(
                output, profiles, labels, offsets, apred=apred,
                sparseid=sparseid, psfid=psfid, nfbin=nfbin, ncbin=ncbin,
                halo=halo)
            if verbose:
                print(f" writing ModelPSF chip {chip}: {output}")
        if not all(Path(filename).is_file() and Path(filename).stat().st_size > 0
                   for filename in outputs):
            raise RuntimeError(f"ModelPSF {name} did not create all chip files")
