"""Build APOGEE Fiber, Sparse, PSF, and ModelPSF calibration products.

The four products share tracing and empirical-PSF algorithms but expose
separate builders and product contracts. Arrays use NumPy/FITS ``(y, x)``
ordering; trace images use ``(fiber, x)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from astropy.io import fits
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .. import ap3d
from ..psf import loadepsf, makeprofilegrid, saveepsf
from ...utils import apload
from ...utils.bitmask import PixelBitMask
from .utils import average_calibration_frames, product_build_lock

CHIPS = ("a", "b", "c")

__all__ = [
    "CHIPS", "TraceSolution", "build_empirical_psf", "build_empirical_psf_idl",
    "build_fiber",
    "build_modelpsf", "build_psf", "build_sparse", "find_traces",
]


@dataclass(frozen=True)
class TraceSolution:
    """Fiber identities and fitted detector positions for one chip."""

    fibers: np.ndarray
    trace: np.ndarray
    coefficients: np.ndarray
    peak_positions: np.ndarray
    mean_distance: float


def _quadratic_peak(profile, index):
    if index <= 0 or index >= len(profile) - 1:
        return float(index)
    values = np.asarray(profile[index - 1:index + 2], float)
    if not np.all(np.isfinite(values)):
        return float(index)
    curvature = values[0] - 2 * values[1] + values[2]
    if curvature == 0:
        return float(index)
    offset = 0.5 * (values[0] - values[2]) / curvature
    return float(index + np.clip(offset, -1, 1))


def _match_peaks(peaks, reference, tolerance=2.0):
    """Match detected peaks to unique reference fibers."""
    candidates = []
    for peak in np.asarray(peaks, float):
        fiber = int(np.argmin(np.abs(reference - peak)))
        distance = float(abs(reference[fiber] - peak))
        if distance < tolerance:
            candidates.append((distance, fiber, peak))
    best = {}
    for distance, fiber, peak in sorted(candidates):
        best.setdefault(fiber, (distance, peak))
    fibers = np.array(sorted(best), dtype=int)
    positions = np.array([best[fiber][1] for fiber in fibers], dtype=float)
    distances = np.array([best[fiber][0] for fiber in fibers], dtype=float)
    return fibers, positions, distances


def _centroid(profile, center, half_width=2):
    lo = max(int(round(center)) - half_width, 0)
    hi = min(int(round(center)) + half_width + 1, profile.size)
    values = np.asarray(profile[lo:hi], float)
    coordinates = np.arange(lo, hi, dtype=float)
    good = np.isfinite(values) & (values > 0)
    total = np.sum(values[good])
    if total <= 0:
        return np.nan
    return float(np.sum(coordinates[good] * values[good]) / total)


def find_traces(frame, reference_positions, *, average=50, threshold=0.05,
                match_tolerance=2.0, bad_pixel_bits=None):
    """Find, identify, follow, and quadratically fit fiber traces."""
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
    values = np.where(np.isfinite(flux), flux, 0.0)
    weights = np.isfinite(flux).astype(float)
    smooth_values = uniform_filter1d(values, average, axis=1, mode="nearest")
    smooth_weights = uniform_filter1d(weights, average, axis=1, mode="nearest")
    smooth = np.full_like(flux, np.nan)
    np.divide(smooth_values, smooth_weights, out=smooth,
              where=smooth_weights > 0)

    nx = flux.shape[1]
    center = nx // 2
    lo, hi = max(center - 100, 0), min(center + 101, nx)
    profile = np.nansum(smooth[:, lo:hi], axis=1)
    high = float(np.nanmax(profile))
    minimum = max(threshold * high, 5000.0)
    peak_indices, _ = find_peaks(profile, height=minimum, distance=3)
    refined = np.array([_quadratic_peak(profile, index)
                        for index in peak_indices])
    fibers, centers, distances = _match_peaks(
        refined, reference, tolerance=match_tolerance)
    if fibers.size == 0:
        raise ValueError("No detected traces matched the reference fibers")
    if fibers.size > reference.size:
        raise ValueError("More traces were matched than reference fibers")

    trace = np.full((fibers.size, nx), np.nan, dtype=float)
    trace[:, center] = centers
    previous = centers.copy()
    for column in range(center + 1, nx):
        for index in range(fibers.size):
            measured = _centroid(smooth[:, column], previous[index])
            if np.isfinite(measured):
                trace[index, column] = measured
                previous[index] = measured
    previous = centers.copy()
    for column in range(center - 1, -1, -1):
        for index in range(fibers.size):
            measured = _centroid(smooth[:, column], previous[index])
            if np.isfinite(measured):
                trace[index, column] = measured
                previous[index] = measured

    x = np.arange(nx, dtype=float)
    coefficients = np.zeros((fibers.size, 3), dtype=float)
    fitted = np.empty_like(trace)
    edge = min(average, max(nx // 4, 1))
    for index in range(fibers.size):
        good = np.isfinite(trace[index]) & (x > edge) & (x < nx - edge)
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
    """Construct compact, column-normalized empirical profiles.

    Each ``img`` is (nrow, ncol) in numpy order, the layout of apEPSF files
    (IDL [ncol, nrow]) that ``loadepsf``/``saveepsf`` and the extraction use.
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



def _idl_upper_median(values):
    """IDL MEDIAN of an array (no /EVEN): NaNs skipped, upper middle value."""
    data = np.sort(np.asarray(values, dtype=float), axis=None)
    data = data[np.isfinite(data)]
    return data[data.size // 2] if data.size else np.nan


def _idl_scat_level(flux):
    """Level subtracted by IDL ``scat_remove, a, scat=1`` (no mask)."""
    flux = np.asarray(flux, dtype=float)
    bottom = _idl_upper_median(flux[5:11, 100:1948])
    top = _idl_upper_median(flux[2038:2043, 100:1948])
    return 0.5 * (bottom + top)


def _idl_round(value):
    """IDL ROUND: halves away from zero."""
    return int(np.sign(value) * np.floor(abs(value) + 0.5))


def _idl_mmm(sky_vector, highbad=None, minsky=20, maxiter=50):
    """Port of Goddard ``MMM`` (DAOPHOT sky mode) for float32 input.

    The arithmetic follows IDL's types (float32 scalars, double sums,
    single-precision TOTAL for the median window), because MMM can be
    numerically unstable in pathological boxes. Returns ``(skymod, sigma)``;
    ``sigma`` is -1 when MMM fails.
    """
    f4 = np.float32
    sky = np.sort(np.asarray(sky_vector, dtype=np.float32).ravel())
    nsky = sky.size
    if nsky < minsky:
        return np.nan, -1.0
    nlast = nsky - 1
    skymid = f4(0.5) * sky[(nsky - 1) // 2] + f4(0.5) * sky[nsky // 2]
    cut1 = min(skymid - sky[0], sky[nlast] - skymid)
    if highbad is not None:
        cut1 = min(cut1, f4(highbad) - skymid)
    cut2 = skymid + cut1
    cut1 = skymid - cut1
    good = np.flatnonzero((sky <= cut2) & (sky >= cut1))
    if good.size == 0:
        return np.nan, -1.0
    delta = (sky[good] - skymid).astype(np.float64)
    total = delta.sum()
    totalsq = (delta ** 2).sum()
    maximm = int(good.max())
    minimm = int(good.min()) - 1
    skymed = f4(0.5) * sky[(minimm + maximm + 1) // 2] + f4(0.5) * sky[(minimm + maximm) // 2 + 1]
    skymn = f4(total / (maximm - minimm))
    sigma = np.sqrt(totalsq / (maximm - minimm) - np.float64(skymn) ** 2)
    skymn = skymn + skymid
    skymod = f4(3.0) * skymed - f4(2.0) * skymn if skymed < skymn else skymn
    niter, clamp, old = 0, 1.0, f4(0.0)
    while True:
        niter += 1
        if niter > maxiter or maximm - minimm < minsky:
            return np.nan, -1.0
        r = np.log10(f4(maximm - minimm))
        r = max(f4(2.0), (f4(-0.1042) * r + f4(1.1695)) * r + f4(0.8895))
        cut = r * sigma + 0.5 * abs(skymn - skymod)
        if not isinstance(sigma, np.float64):
            cut = f4(cut)
        cut1, cut2 = skymod - cut, skymod + cut
        redo = False
        newmin = minimm
        tst_min = sky[newmin + 1] >= cut1
        done = (newmin == -1) and tst_min
        if not done:
            done = (sky[max(newmin, 0)] < cut1) and tst_min
        if not done:
            istep = 1 - 2 * int(tst_min)
            while True:
                newmin += istep
                done = newmin == -1 or newmin == nlast
                if not done:
                    done = sky[newmin] <= cut1 and sky[newmin + 1] >= cut1
                if done:
                    break
            if tst_min:
                delta = sky[newmin + 1:minimm + 1] - skymid
            else:
                delta = sky[minimm + 1:newmin + 1] - skymid
            delta = delta.astype(np.float64)
            total -= istep * delta.sum()
            totalsq -= istep * (delta ** 2).sum()
            redo = True
            minimm = newmin
        newmax = maximm
        tst_max = sky[maximm] <= cut2
        done = (maximm == nlast) and tst_max
        if not done:
            done = tst_max and sky[min(maximm + 1, nlast)] > cut2
        if not done:
            istep = -1 + 2 * int(tst_max)
            while True:
                newmax += istep
                done = newmax == nlast or newmax == -1
                if not done:
                    done = sky[newmax] <= cut2 and sky[newmax + 1] >= cut2
                if done:
                    break
            if tst_max:
                delta = sky[maximm + 1:newmax + 1] - skymid
            else:
                delta = sky[newmax + 1:maximm + 1] - skymid
            delta = delta.astype(np.float64)
            total += istep * delta.sum()
            totalsq += istep * (delta ** 2).sum()
            redo = True
            maximm = newmax
        count = maximm - minimm
        if count < minsky:
            return np.nan, -1.0
        skymn = f4(total / count)
        sigma = f4(np.sqrt(max(totalsq / count - np.float64(skymn) ** 2, 0.0)))
        skymn = skymn + skymid
        center = f4((minimm + 1 + maximm) / 2.0)
        side = f4(_idl_round(f4(0.2) * f4(maximm - minimm)) / 2.0 + 0.25)
        j = _idl_round(center - side)
        k = _idl_round(center + side)
        window = np.cumsum(sky[j:k + 1], dtype=np.float32)[-1]   # IDL TOTAL
        skymed = f4(window / f4(k - j + 1))
        dmod = (f4(3.0) * skymed - f4(2.0) * skymn - skymod if skymed < skymn
                else skymn - skymod)
        if dmod * old < 0:
            clamp *= 0.5
        skymod = f4(skymod + f4(clamp) * dmod)
        old = dmod
        if not redo:
            return float(skymod), float(sigma)


def _idl_scat_grid(flux, nbox=51):
    """Scattered-light surface of IDL ``scat_remove, a, scat=2``.

    MMM sky values of nbox x nbox boxes on a 41x41 grid, bilinearly
    interpolated; pixels within 4 of the edges get 0.
    """
    t = np.asarray(flux, dtype=float).copy()
    t[~np.isfinite(t) | (t < -10)] = 1e10
    half = nbox // 2
    centers = list(range(4, 2045, nbox))
    grid = np.zeros((len(centers), len(centers)))      # [ix, iy] as in IDL
    for ii, i in enumerate(centers):
        i1, i2 = max(4, i - half), min(2044, i + half)
        for jj, j in enumerate(centers):
            j1, j2 = max(4, j - half), min(2044, j + half)
            value, sigma = _idl_mmm(t[j1:j2 + 1, i1:i2 + 1], highbad=1e5)
            if sigma > 0:
                grid[ii, jj] = value
    ramp = np.arange(nbox, dtype=float)
    yramp, xramp = np.meshgrid(ramp, ramp, indexing="ij")   # numpy [y, x]
    w1 = (nbox - xramp) / nbox * (nbox - yramp) / nbox
    w2 = xramp / nbox * (nbox - yramp) / nbox
    w3 = (nbox - xramp) / nbox * yramp / nbox
    w4 = xramp / nbox * yramp / nbox
    out = np.zeros_like(t)
    starts = list(range(4 + half, 2044 - half + 1, nbox))
    for ii, i in enumerate(starts):
        for jj, j in enumerate(starts):
            v1, v2 = grid[ii, jj], grid[ii + 1, jj]
            v3, v4 = grid[ii, jj + 1], grid[ii + 1, jj + 1]
            if v1 > 1e9:
                v1 = v2
            if v2 > 1e9:
                v2 = v1
            out[j - half:j + half + 1, i - half:i + half + 1] = (
                v1 * w1 + v2 * w2 + v3 * w3 + v4 * w4)
    return out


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

def _idl_running_median_x(image, half):
    """IDL ``zap(image, [2*half, 1])``: running median along x.

    The window is columns x-half..x+half, truncated at the edges; NaNs are
    skipped and an even count takes the upper middle value (IDL MEDIAN).
    """
    from numpy.lib.stride_tricks import as_strided
    data = np.asarray(image, dtype=float)
    ny, nx = data.shape
    width = 2 * int(half) + 1
    padded = np.full((ny, nx + 2 * int(half)), np.nan)
    padded[:, half:half + nx] = data
    result = np.empty_like(data)
    step = max(1, 2_000_000 // (nx * width))
    for y0 in range(0, ny, step):
        block = np.ascontiguousarray(padded[y0:y0 + step])
        windows = as_strided(block, shape=(block.shape[0], nx, width),
                             strides=(block.strides[0], block.strides[1],
                                      block.strides[1]), writeable=False)
        ordered = np.sort(windows, axis=2)  # NaNs last
        count = np.isfinite(ordered).sum(axis=2)
        index = np.minimum(count // 2, width - 1)
        value = np.take_along_axis(ordered, index[..., None], axis=2)[..., 0]
        result[y0:y0 + step] = np.where(count > 0, value, np.nan)
    return result


def build_empirical_psf_idl(frame, solution, *, sparse_profiles=None, dmax=7,
                            average=50, scat=1, bad_pixel_bits=None):
    """Port of the profile part of IDL ``apmkpsf_epsf.pro``.

    The light in every detector row is split between the two traces that
    bracket it, in proportion to the sparse-PSF profile of the nearest
    sparse trace at those distances (a Gaussian with sigma=2 without a
    sparse PSF), and each trace's share is normalised per column. This
    deblends neighbouring fibers, unlike :func:`build_empirical_psf`.

    ``solution.trace`` (ntrace, ncol) must be sorted by row. Images are
    (nrow, ncol) in numpy order, as in apEPSF files. Traces whose profile is
    empty are dropped, as in IDL.
    """
    red = np.asarray(frame["flux"], dtype=float).copy()
    mask = np.asarray(frame.get("mask", np.zeros(red.shape, int)))
    ny, nx = red.shape
    if scat == 2:
        red -= _idl_scat_grid(red)
    elif scat:
        red -= _idl_scat_level(red)
    bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
    red[(mask.astype(np.uint64) & bits) != 0] = np.nan
    psf = _idl_running_median_x(red, int(average) // 2)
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
        if np.any(np.diff(centers) < 0):
            raise ValueError(f"traces are not sorted by row in column {i}")
        k2 = np.minimum(np.searchsorted(centers, rows, side="left"), ntrace - 1)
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
    if fiberid is not None and int(fiberid) > 0:
        trace = fits.getdata(load.filename(
            "Fiber", num=fiberid, chip=CHIPS[chip_index]))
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


def _write_trace(filename, solution, header):
    hdr = header.copy()
    hdr["NTRACE"] = len(solution.fibers)
    hdr["AVGDIST"] = solution.mean_distance
    hdr["EXTNAME"] = "ETRACE"
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(filename, solution.trace.astype(np.float32), hdr,
                 overwrite=True)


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


def _write_psf(filename, frame, solution, profiles):
    nx = frame["flux"].shape[1]
    trace_dtype = np.dtype([
        ("fiber", np.int16), ("coef", np.float64, (3,)),
        ("fwhm", np.float32), ("fluxcoef", np.float64, (5,)),
        ("gaussy", np.float32),
    ])
    table = np.zeros(len(solution.fibers), dtype=trace_dtype)
    table["fiber"] = solution.fibers
    table["coef"] = solution.coefficients
    table["fwhm"] = 2.355
    table["gaussy"] = solution.trace[:, nx // 2]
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
    header = frame["header"].copy()
    header["NTRACES"] = len(solution.fibers)
    fits.HDUList([
        fits.PrimaryHDU(header=header),
        fits.BinTableHDU(table, name="TRACE"),
        fits.ImageHDU(psf_image, name="PSF"),
        fits.ImageHDU(solution.coefficients.T, name="TRACESET"),
        fits.ImageHDU(np.ones_like(solution.coefficients.T), name="WIDTHSET"),
    ]).writeto(filename, overwrite=True)


def build_fiber(frameid, *, apred="daily", telescope="apo25m", darkid=None,
                flatid=None, bpmid=None, yshift=None, average=50,
                clobber=False, unlock=False, verbose=False,
                reference_positions: Mapping[str, np.ndarray] | None = None):
    """Build the three trace-only Fiber calibration files."""
    load = apload.ApLoad(apred=apred, telescope=telescope)
    with product_build_lock(load, "fiber", frameid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        shifts = np.broadcast_to(0.0 if yshift is None else yshift, (3,))
        ap3d.process_exposures(
            [frameid], load=load, darkid=darkid, flatid=flatid,
            bpmid=bpmid, overwrite=clobber, verbose=verbose,
            detect_cosmic_rays=False, up_the_ramp=False, nfowler=1)
        frames = load.frame(frameid)
        for index, chip in enumerate(CHIPS):
            frame = frames[chip]
            reference = (reference_positions[chip] if reference_positions
                         is not None else _reference_positions(
                             load, index, yshift=shifts[index]))
            solution = find_traces(frame, reference, average=average)
            solution = _fill_missing_fibers(solution, reference.size)
            _write_trace(outputs[index], solution, frame["header"])


def build_sparse(frames, *, apred="daily", telescope="apo25m", darkid=None,
                 flatid=None, bpmid=None, fiberid=None, darkframes=None,
                 maxread=None, dmax=21, average=50, threshold=0.2,
                 filter_bad=True, scat=2,
                 clobber=False, unlock=False, verbose=False):
    """Build the combined Sparse image and its three empirical PSFs."""
    exposures = np.atleast_1d(frames).astype(int).tolist()
    if not exposures:
        raise ValueError("frames must contain at least one exposure")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    outid = exposures[0]
    with product_build_lock(load, "sparse", outid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        ap3d.process_exposures(
            exposures, load=load, darkid=darkid, flatid=flatid,
            bpmid=bpmid, maxread=maxread, overwrite=clobber,
            verbose=verbose, detect_cosmic_rays=False,
            up_the_ramp=False, nfowler=1)
        dark_exposures = ([] if darkframes is None else [
            value for value in np.atleast_1d(darkframes).astype(int).tolist()
            if value > 0
        ])
        if dark_exposures:
            # IDL mkepsf: approcess(darkims,darkid=,/nocr,maxread=) -- no
            # nfs=1, so the darks are up-the-ramp (unlike the sparse frames).
            ap3d.process_exposures(
                dark_exposures, load=load, darkid=darkid, bpmid=bpmid,
                maxread=maxread, overwrite=clobber, verbose=verbose,
                detect_cosmic_rays=False, up_the_ramp=True)
        frames_by_exposure = {
            exposure: load.frame(exposure) for exposure in exposures
        }
        dark_frames_by_exposure = {
            exposure: load.frame(exposure) for exposure in dark_exposures
        }
        chip_images = []
        bits = PixelBitMask().badval()
        for index, chip in enumerate(CHIPS):
            # IDL mkepsf: NaN-propagating means, dark subtraction, then
            # /filter (makecal passes /filter, thresh=0.2, scat=2).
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
            reference = _reference_positions(load, index, fiberid=fiberid)
            solution = find_traces(
                frame, reference, average=average, threshold=threshold)
            # IDL mkepsf -> apmkpsf_epsf without sparseid: Gaussian
            # (sigma=2) deblending of neighbouring traces.
            profiles = build_empirical_psf_idl(
                frame, solution, sparse_profiles=None, dmax=int(dmax),
                average=average, scat=scat)
            saveepsf(outputs[index + 1], profiles, header=frame["header"],
                     compress=False)
        fits.writeto(outputs[0], np.stack(chip_images), overwrite=True)


def build_psf(frameid, *, apred="daily", telescope="apo25m", darkid=None,
              flatid=None, bpmid=None, sparseid=None, fiberid=None,
              littrowid=None, average=50, clobber=False, unlock=False,
              verbose=False):
    """Build complete PSF, EPSF, and ETrace products for three chips."""
    if sparseid is None or int(sparseid) <= 0:
        raise ValueError("sparseid is required to build a full PSF calibration")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    with product_build_lock(load, "psf", frameid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        psf_files = outputs[0:3]
        epsf_files = outputs[3:6]
        trace_files = outputs[6:9]
        ap3d.process_exposures(
            [frameid], load=load, darkid=darkid, flatid=flatid,
            bpmid=bpmid, littrowid=littrowid, overwrite=clobber,
            verbose=verbose, detect_cosmic_rays=False,
            up_the_ramp=False, nfowler=1)
        frames = load.frame(frameid)
        for index, chip in enumerate(CHIPS):
            frame = frames[chip]
            reference = _reference_positions(load, index, fiberid=fiberid)
            solution = find_traces(frame, reference, average=average)
            # IDL apmkpsf_epsf: deblend rows between neighbouring traces
            # using the sparse-PSF profiles (/scat level removal).
            sparse_profiles = loadepsf(
                load.filename("EPSF", num=sparseid, chip=chip))
            profiles = build_empirical_psf_idl(
                frame, solution, sparse_profiles=sparse_profiles, dmax=7,
                average=average, scat=1)
            _write_psf(psf_files[index], frame, solution, profiles)
            saveepsf(epsf_files[index], profiles, header=frame["header"],
                     compress=False)
            _write_trace(trace_files[index], solution, frame["header"])


def _validate_model_grid(profiles, labels, offsets):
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
    # np.trapezoid was added in NumPy 2.0; the production DRP environment
    # still uses an older NumPy where np.trapz is the compatible spelling.
    normalization = np.trapz(profiles, offsets, axis=2)
    if np.any(normalization <= 0):
        raise ValueError("ModelPSF contains an empty profile")
    normalized = profiles / normalization[:, :, None]
    # PSF.gridinterp() converts query coordinates to float64.  Keeping the
    # profile grid float64 ensures that its direct-corner and interpolated
    # branches return the same dtype, which is required by older Numba.
    return (normalized.astype(np.float64), labels.astype(np.float32),
            offsets.astype(np.float32))


def _write_model_grid(filename, profiles, labels, offsets, *, apred,
                      sparseid, psfid, nfbin, ncbin):
    profiles, labels, offsets = _validate_model_grid(
        profiles, labels, offsets)
    primary = fits.PrimaryHDU(profiles)
    primary.header["TYPE"] = "grid"
    primary.header["LOG"] = False
    primary.header["EXTNAME"] = "DATA"
    primary.header["APRED"] = str(apred)
    primary.header["SPARSEID"] = str(sparseid)
    primary.header["PSFID"] = str(psfid)
    primary.header["NFBIN"] = int(nfbin)
    primary.header["NCBIN"] = int(ncbin)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([
        primary, fits.ImageHDU(labels, name="LABELS"),
        fits.ImageHDU(offsets, name="X"),
    ]).writeto(filename, overwrite=True)


def build_modelpsf(name, *, sparseid, psfid, apred="daily",
                   telescope="apo25m", nfbin=5, ncbin=200,
                   clobber=False, unlock=False, verbose=False):
    """Build three detector-wide ModelPSF profile grids synchronously."""
    if sparseid is None or int(sparseid) <= 0:
        raise ValueError("sparseid is required")
    if psfid is None or int(psfid) <= 0:
        raise ValueError("psfid is required")
    if int(nfbin) <= 0 or int(ncbin) <= 0:
        raise ValueError("nfbin and ncbin must be positive")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    with product_build_lock(load, "modelpsf", name, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        sparse_file = load.filename("Sparse", num=sparseid)
        epsf_files = [load.filename("EPSF", num=psfid, chip=chip)
                      for chip in CHIPS]
        missing = [
            filename for filename in [sparse_file, *epsf_files]
            if (not Path(filename).is_file()
                or Path(filename).stat().st_size == 0)
        ]
        if missing:
            raise FileNotFoundError(
                "Missing ModelPSF inputs: " + ", ".join(missing))

        for chip, epsf_file, output in zip(CHIPS, epsf_files, outputs):
            _, mean_x, mean_y, profiles, offsets, _ = makeprofilegrid(
                epsf_file, sparse_file, nfbin=nfbin, ncbin=ncbin,
                verbose=verbose)
            labels = np.stack((mean_x, mean_y))
            _write_model_grid(
                output, profiles, labels, offsets, apred=apred,
                sparseid=sparseid, psfid=psfid, nfbin=nfbin, ncbin=ncbin)
            if verbose:
                print(f" writing ModelPSF chip {chip}: {output}")
        if not all(Path(filename).is_file() and Path(filename).stat().st_size > 0
                   for filename in outputs):
            raise RuntimeError(f"ModelPSF {name} did not create all chip files")
