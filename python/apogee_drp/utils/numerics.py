"""Numerical helpers shared across the APOGEE reduction stages.

Many of these reproduce routines the IDL pipeline relied on (IDL built-ins
``MEDIAN``, ``MEDFILT1D``, ``SMOOTH``, ``CONVOL``, ``SPLINE``, ``ROUND``,
and library routines ``mad.pro``, ``zap.pro``, Goddard ``MMM`` and
``ROBUST_POLY_FIT``), whose edge handling, NaN handling, even-count
conventions and numeric types differ from the obvious numpy/scipy calls.
Matching the IDL products closely needs those details, so every stage that
ports an IDL routine should use these functions rather than writing its own
approximation.

Conventions
-----------
* Arrays are numpy arrays in numpy (row-major) order: an IDL ``[x, y]``
  image is ``[y, x]`` here.
* NaNs are missing data, as for IDL ``MEDIAN``.
* "Upper median": for an even number of values IDL ``MEDIAN`` without
  ``/EVEN`` returns the upper of the two middle values, not their mean.
* Floating-point inputs keep their dtype where IDL would (a FLOAT median is
  a FLOAT), because single- against double-precision arithmetic downstream
  can matter when comparing with IDL products.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy.ndimage import (distance_transform_edt, median_filter,
                           uniform_filter, uniform_filter1d)

try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised in no-Numba environments
    njit = None

# NumPy 2 moved AxisError to numpy.exceptions (there since NumPy 1.25)
_AxisError = getattr(getattr(np, "exceptions", None), "AxisError", None) or np.AxisError


# Factor that turns a median absolute deviation into a Gaussian sigma, as
# used by IDL mad.pro.
MAD_TO_SIGMA = 1.4826


def _float_array(values: Any, dtype: Any = None) -> np.ndarray:
    """``values`` as a floating array: ``dtype`` if given, else keep a float
    dtype and promote anything else (integers, booleans) to float64."""
    data = np.asarray(values)
    if dtype is not None:
        return data.astype(dtype, copy=False)
    if not np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float64)
    return data


def median(values: Any, axis: int | None = None, even: bool = False,
           dtype: Any = None) -> Any:
    """IDL ``MEDIAN(values [, dim], /EVEN)`` of the finite values.

    Parameters
    ----------
    values : array_like
        Input data.  NaNs are ignored.
    axis : int, optional
        Axis to take the median along (in numpy order).  ``None`` uses all
        values.
    even : bool, optional
        IDL ``/EVEN``: average the two middle values of an even count.  The
        default, like IDL, returns the upper middle value.
    dtype : numpy dtype, optional
        Work in this type.  By default a floating input keeps its type.

    Returns
    -------
    numpy scalar or numpy.ndarray
        The median; NaN where there are no finite values.
    """
    data = _float_array(values, dtype)
    if even:
        with np.errstate(all="ignore"):
            return np.nanmedian(data, axis=axis)
    ordered = np.sort(data, axis=axis)              # NaNs sort last
    if axis is None:
        ordered, axis = ordered.ravel(), 0
    count = np.sum(np.isfinite(ordered), axis=axis, keepdims=True)
    index = np.minimum(count // 2, max(ordered.shape[axis] - 1, 0))
    if ordered.shape[axis] == 0:
        return data.dtype.type(np.nan)
    result = np.take_along_axis(ordered, index, axis=axis)
    result = np.where(count > 0, result, data.dtype.type(np.nan))
    return np.squeeze(result, axis=axis)[()]


def mad(values: Any, zero: bool = False, axis: int | None = None) -> Any:
    """IDL ``mad.pro``: median absolute deviation scaled to a Gaussian sigma.

    ``1.4826 * MEDIAN(ABS(x - MEDIAN(x, /EVEN)), /EVEN)``; with ``zero=True``
    the deviations are taken about zero instead of the median.  NaNs are
    ignored.  A single value returns 0, as in IDL.

    Note the 1.4826 factor: a plain ``median(|x - median(x)|)`` is about 0.67
    of this, so thresholds such as ``2.5 * mad`` come out much tighter.

    Parameters
    ----------
    values : array-like
        Data.
    zero : bool, optional
        Deviations about zero instead of the median.  Default False.
    axis : int, optional
        Axis along which to compute.  Default None (all values).

    Returns
    -------
    sigma : float or ndarray
        Float for ``axis=None``, else an array.

    Examples
    --------
    >>> mad([1.0, 2.0, 3.0, 4.0, 100.0])
    1.4826
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 1:
        return 0.0
    with np.errstate(all="ignore"):
        if zero:
            result = MAD_TO_SIGMA * np.nanmedian(np.abs(data), axis=axis)
        else:
            center = np.nanmedian(data, axis=axis, keepdims=axis is not None)
            result = MAD_TO_SIGMA * np.nanmedian(np.abs(data - center), axis=axis)
    return float(result) if np.ndim(result) == 0 else result


def _running_median(data: np.ndarray, width: int,
                    even: bool = False) -> np.ndarray:
    """NaN-ignoring running median along axis 0 of a 2-D array.

    The one running-median kernel behind :func:`idl_medfilt1d` and
    :func:`idl_medfilt2d`.  Returns the ``n - width + 1`` complete-window
    medians (row ``k`` is the median of ``data[k:k + width]``) in the dtype of
    ``data``; the caller places them and decides what happens at the edges.
    An even count of finite values gives the upper middle value, or with
    ``even`` (IDL ``/EVEN``) the mean of the two middle values.  Without NaNs
    and with an odd width every window has an odd count, so scipy's fast
    filter gives the identical result.
    """
    n = data.shape[0]
    half = width // 2
    nout = n - width + 1
    if width % 2 == 1 and np.all(np.isfinite(data)):
        return median_filter(data, size=(width, 1), mode="nearest")[half:half + nout]
    result = np.empty((nout, data.shape[1]), dtype=data.dtype)
    # Bound the window memory to about 4M values per block.
    step = max(16, (1 << 22) // max(nout * width, 1))
    for start in range(0, data.shape[1], step):
        block = np.ascontiguousarray(data[:, start:start + step])
        windows = as_strided(block, shape=(nout, block.shape[1], width),
                             strides=(block.strides[0], block.strides[1],
                                      block.strides[0]),
                             writeable=False)       # (nout, ncol, width)
        result[:, start:start + step] = median(windows, axis=-1, even=even)
    return result


def _filter_axis_view(data: np.ndarray, axis: int) -> tuple[np.ndarray, Any]:
    """``data`` with ``axis`` moved first and the rest flattened (n, m), and
    a function that restores the original layout."""
    moved = np.moveaxis(data, axis, 0)
    shape = moved.shape
    flat = np.ascontiguousarray(moved).reshape(shape[0], -1)

    def restore(result: np.ndarray) -> np.ndarray:
        return np.moveaxis(result.reshape(shape), 0, axis)

    return flat, restore


@functools.lru_cache(maxsize=8)
def _edge2_index(n: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Index windows that MEDFILT1D ``EDGE_COPY=2`` uses for the edge pixels.

    Left edge, pixel i < width/2: ``values[0:ngood+1]`` plus ``values[0:nleft]``
    with ngood = i + width/2 + 1 and nleft = width - ngood (IDL inclusive
    subscripts, so each window is width+1 long).  Right edge, pixel
    i >= n - (width - width/2): ``values[i-width/2:n]`` plus the last nleft
    values.  Each side has a fixed window length, so the windows stack.
    """
    half = width // 2
    tail = width - half
    left = np.asarray([
        np.concatenate((np.arange(i + half + 2), np.arange(width - (i + half + 1))))
        for i in range(half)])
    right = []
    for i in range(n - tail, n):
        start = i - half
        nleft = width - (n - start)
        right.append(np.concatenate((np.arange(start, n), np.arange(n - nleft, n))))
    return left, np.asarray(right)


def idl_medfilt1d(values: Any, width: int, edge_copy: int = 0, *,
                  axis: int = 0, even: bool = False,
                  dtype: Any = np.float64) -> np.ndarray:
    """IDL ``MEDFILT1D(values, width, EDGE_COPY=edge_copy, /EVEN)``.

    Filters along ``axis`` (each 1-D slice separately).  Pixels whose
    window fits get the NaN-ignoring running median (upper middle value of
    an even count, or with ``even`` the mean of the middle two); these are
    the pixels IDL ``MEDIAN(values, width)`` filters.  The ``width/2``
    pixels at each end follow IDL:

    * ``edge_copy=0``: left unchanged (the input values), as IDL ``MEDIAN``.
    * ``edge_copy=1`` (``/EDGE``): copy the nearest interior median.  IDL
      fills ``width - width/2`` pixels at the end of an odd-length array.
    * ``edge_copy=2``: the window is filled by reusing the first (last)
      pixels, so a run of bad values at the edge cannot take over the median.

    Parameters
    ----------
    values : array_like
        Input array.
    width : int
        Window width, at most the filtered length; odd in all IDL calls.
    edge_copy : {0, 1, 2}
        Edge treatment, as above.
    axis : int, optional
        Axis to filter along (default 0).
    even : bool, optional
        IDL ``/EVEN``.
    dtype : numpy dtype, optional
        Type to compute and return in (default float64).

    Returns
    -------
    numpy.ndarray
        Filtered array, same shape as ``values``.

    See Also
    --------
    idl_medfilt2d : IDL ``MEDFILT2D``, whose edges differ by one pixel.
    """
    data = np.asarray(values, dtype=dtype)
    if data.ndim == 0:
        raise ValueError("idl_medfilt1d takes an array")
    work, restore = _filter_axis_view(data, axis)
    n = work.shape[0]
    width = int(width)
    if width > n:
        raise ValueError("width must be <= the number of elements")
    half = width // 2
    result = work.copy()
    if width >= 2:
        interior = _running_median(work, width, even)
        result[half:half + interior.shape[0]] = interior
        if edge_copy == 1:
            tail = half if n % 2 == 0 else width - half
            result[:half] = result[half]
            result[n - tail:] = result[n - 1 - tail]
        elif edge_copy == 2:
            left, right = _edge2_index(n, width)
            for column in range(work.shape[1]):
                result[:half, column] = median(work[left, column], axis=1,
                                               even=even)
                result[n - (width - half):, column] = median(
                    work[right, column], axis=1, even=even)
    return restore(result)


def idl_smooth(values: Any, width: int) -> np.ndarray:
    """IDL ``SMOOTH(values, width)`` for a 1-D array (no ``/EDGE``, ``/NAN``).

    A boxcar of odd width (an even width is increased by one, as in IDL); the
    first and last ``width/2`` points are returned unchanged.  A floating
    input keeps its dtype.

    Parameters
    ----------
    values : array-like, shape (n,)
        Data.
    width : int
        Boxcar width.  Widths < 3 or longer than the data return a copy.

    Returns
    -------
    smoothed : ndarray, shape (n,)

    Examples
    --------
    >>> idl_smooth([0.0, 0.0, 3.0, 0.0, 0.0], 3)
    array([0., 1., 1., 1., 0.])
    """
    data = _float_array(values)
    width = int(width)
    width = width + 1 if width % 2 == 0 else width
    n = data.size
    if width < 3 or n < width:
        return data.copy()
    half = width // 2
    result = data.copy()
    result[half:n - half] = uniform_filter1d(data, size=width)[half:n - half]
    return result


def _zap_general(data: np.ndarray, hx: int, hy: int,
                 rows: Sequence[int], cols: np.ndarray | None = None) -> np.ndarray:
    """Truncated-window upper median of ``data`` at the given rows (and
    columns), ignoring non-finite values; returns ``(len(rows), ncols)``."""
    ny, nx = data.shape
    wx, wy = 2 * hx + 1, 2 * hy + 1
    padded = np.full((ny + 2 * hy, nx + 2 * hx), np.inf, dtype=data.dtype)
    padded[hy:hy + ny, hx:hx + nx] = np.where(np.isfinite(data), data, np.inf)
    columns = np.arange(nx) if cols is None else np.asarray(cols)
    out = np.empty((len(rows), columns.size), dtype=data.dtype)
    for k, y in enumerate(rows):
        block = padded[y:y + wy]
        windows = as_strided(block, shape=(nx, wy, wx),
                             strides=(block.strides[1], block.strides[0],
                                      block.strides[1]), writeable=False)
        windows = windows[columns].reshape(columns.size, wy * wx)
        count = np.isfinite(windows).sum(axis=1)
        kth = np.minimum(count // 2, wy * wx - 1)
        part = np.partition(windows, np.unique(kth), axis=1)
        value = part[np.arange(columns.size), kth]
        out[k] = np.where(count > 0, value, np.nan)
    return out


def zap(image: Any, width: Sequence[int] | int, dtype: Any = np.float64) -> np.ndarray:
    """IDL ``zap(image, [xwidth, ywidth])`` without ``sig``: a running median.

    For pixel (y, x) of the numpy ``[y, x]`` image the window is rows
    ``y-ywidth/2 .. y+ywidth/2`` and columns ``x-xwidth/2 .. x+xwidth/2``
    (integer division, so a width of 10 gives an 11-pixel window), truncated
    at the image edges.  Non-finite values are skipped and an even count
    takes the upper middle value (IDL ``MEDIAN``).  A scalar width is used
    for both axes.

    Parameters
    ----------
    image : array_like
        2-D image, numpy order ``[y, x]``.
    width : int or (int, int)
        ``[xwidth, ywidth]`` as in the IDL call.
    dtype : numpy dtype
        Working and output type (``np.float32`` reproduces an IDL FLOAT image).
    """
    data = np.asarray(image, dtype=dtype)
    xwidth, ywidth = (width, width) if np.isscalar(width) else width
    ny, nx = data.shape
    hx, hy = int(xwidth) // 2, int(ywidth) // 2
    if not np.all(np.isfinite(data)) or ny <= 2 * hy or nx <= 2 * hx:
        return _zap_general(data, hx, hy, range(ny))
    # All finite: full windows have an odd count, so scipy's median is exact
    # there; only the truncated windows near the edges need the general code.
    result = median_filter(data, size=(2 * hy + 1, 2 * hx + 1), mode="nearest")
    edge_rows = list(range(hy)) + list(range(ny - hy, ny))
    if edge_rows:
        result[edge_rows] = _zap_general(data, hx, hy, edge_rows)
    if hx > 0:
        cols = np.r_[0:hx, nx - hx:nx]
        inner = list(range(hy, ny - hy))
        result[np.ix_(inner, cols)] = _zap_general(data, hx, hy, inner, cols)
    return result


def convol(
    values: np.ndarray, kernel: np.ndarray, *, ignore_nan: bool = True
) -> np.ndarray:
    """IDL ``CONVOL(values, kernel, /CENTER, /EDGE_TRUNCATE, /NAN)`` in 1-D.

    Note this is the unnormalized sum IDL returns: near the edges and around
    NaNs the kernel is truncated, not renormalized.  With ``ignore_nan=False``
    NaNs propagate (no ``/NAN``).

    Parameters
    ----------
    values : ndarray, shape (n,)
        Data.
    kernel : ndarray, shape (k,)
        Kernel, centered on element ``k // 2``.  It is not flipped (IDL
        CONVOL is a correlation).
    ignore_nan : bool, optional, keyword-only
        Skip NaN values.  Default True.

    Returns
    -------
    result : ndarray of float64, shape (n,)

    Examples
    --------
    >>> convol([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    array([3., 6., 5.])
    """

    values = np.asarray(values, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    half = len(kernel) // 2
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    # A truncated kernel is the same as zero padding; with /NAN the
    # non-finite samples also contribute zero.  One vectorized correlation
    # replaces the per-pixel loop (it was ~60% of an ap1dvisit run).
    if ignore_nan:
        values = np.where(np.isfinite(values), values, 0.0)
    padded = np.concatenate([np.zeros(half), values,
                             np.zeros(len(kernel) - 1 - half)])
    return np.correlate(padded, kernel, mode="valid")


def spline(x: Any, y: Any, t: Any, sigma: float = 1.0) -> np.ndarray:
    """IDL ``SPLINE(X, Y, T [, SIGMA])``: interpolating spline under tension.

    The Cline (1974) tension spline of IDL's ``spline.pro``.  The end
    slopes come from the quadratic through the first (last) three points,
    and the tension is ``sigma * (n - 1) / (x[-1] - x[0])``.  ``sigma``
    near 0 gives a cubic spline, a large ``sigma`` linear interpolation;
    IDL's default is 1.

    Parameters
    ----------
    x, y : array_like
        Knots, ``x`` strictly increasing, at least 3 points.
    t : array_like
        Where to evaluate.
    sigma : float, optional
        Tension, at least 0.001.  Default 1.0.

    Returns
    -------
    numpy.ndarray
        Spline values at ``t`` (float64).
    """
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    tt = np.atleast_1d(np.asarray(t, dtype=np.float64))
    n = min(xx.size, yy.size)
    if n < 3:
        raise ValueError("spline needs at least 3 points")
    xx, yy = xx[:n], yy[:n]
    sigma = max(float(sigma), 0.001)
    nm1 = n - 1
    # End slopes from the quadratic through three points.
    delx1 = xx[1] - xx[0]
    delx2 = xx[2] - xx[1]
    delx12 = xx[2] - xx[0]
    c1 = -(delx12 + delx1) / delx12 / delx1
    c2 = delx12 / delx1 / delx2
    c3 = -delx1 / delx12 / delx2
    slpp1 = c1 * yy[0] + c2 * yy[1] + c3 * yy[2]
    deln = xx[nm1] - xx[nm1 - 1]
    delnm1 = xx[nm1 - 1] - xx[nm1 - 2]
    delnn = xx[nm1] - xx[nm1 - 2]
    c1 = (delnn + deln) / delnn / deln
    c2 = -delnn / deln / delnm1
    c3 = deln / delnn / delnm1
    slppn = c3 * yy[nm1 - 2] + c2 * yy[nm1 - 1] + c1 * yy[nm1]
    sigmap = sigma * nm1 / (xx[nm1] - xx[0])
    # Tridiagonal solve for the second-derivative-like coefficients yp.
    yp = np.zeros(2 * n)
    dx1 = (yy[1] - yy[0]) / delx1
    dels = sigmap * delx1
    exps = np.exp(dels)
    sinhs = 0.5 * (exps - 1.0 / exps)
    sinhin = 1.0 / (delx1 * sinhs)
    diag1 = sinhin * (dels * 0.5 * (exps + 1.0 / exps) - sinhs)
    diagin = 1.0 / diag1
    yp[0] = diagin * (dx1 - slpp1)
    spdiag = sinhin * (sinhs - dels)
    yp[n] = diagin * spdiag
    dx2 = dx1
    for i in range(1, nm1):
        delx2 = xx[i + 1] - xx[i]
        dx2 = (yy[i + 1] - yy[i]) / delx2
        dels = sigmap * delx2
        exps = np.exp(dels)
        sinhs = 0.5 * (exps - 1.0 / exps)
        sinhin = 1.0 / (delx2 * sinhs)
        diag2 = sinhin * (dels * (0.5 * (exps + 1.0 / exps)) - sinhs)
        diagin = 1.0 / (diag1 + diag2 - spdiag * yp[n + i - 1])
        yp[i] = diagin * (dx2 - dx1 - spdiag * yp[i - 1])
        spdiag = sinhin * (sinhs - dels)
        yp[i + n] = diagin * spdiag
        dx1 = dx2
        diag1 = diag2
    diagin = 1.0 / (diag1 - spdiag * yp[n + nm1 - 1])
    yp[nm1] = diagin * (slppn - dx2 - spdiag * yp[nm1 - 1])
    for i in range(n - 2, -1, -1):
        yp[i] = yp[i] - yp[i + n] * yp[i + 1]
    # Evaluate: interval [x[j-1], x[j]] holding each t.
    subs = np.clip(np.searchsorted(xx, tt, side="left"), 1, nm1)
    subs1 = subs - 1
    del1 = tt - xx[subs1]
    del2 = xx[subs] - tt
    dels = xx[subs] - xx[subs1]
    exps1 = np.exp(sigmap * del1)
    sinhd1 = 0.5 * (exps1 - 1.0 / exps1)
    exps = np.exp(sigmap * del2)
    sinhd2 = 0.5 * (exps - 1.0 / exps)
    exps = exps1 * exps
    sinhs = 0.5 * (exps - 1.0 / exps)
    return (yp[subs] * sinhd1 + yp[subs1] * sinhd2) / sinhs + (
        (yy[subs] - yp[subs]) * del1 + (yy[subs1] - yp[subs1]) * del2
    ) / dels


def round_half_away(value: float) -> int:
    """Round a number as IDL ``ROUND``: halves away from zero.

    Python's ``round`` and ``np.round`` round halves to even.

    Parameters
    ----------
    value : float

    Returns
    -------
    rounded : int

    Examples
    --------
    >>> round_half_away(2.5), round_half_away(-2.5), round(2.5)
    (3, -3, 2)
    """
    return int(np.sign(value) * np.floor(abs(value) + 0.5))


def idl_mmm(sky_vector, highbad=None, minsky=20, maxiter=50):
    """Port of Goddard ``MMM`` (DAOPHOT sky mode) for float32 input.

    The arithmetic follows IDL's types (float32 scalars, double sums,
    single-precision TOTAL for the median window), because MMM can be
    numerically unstable in pathological boxes.

    MMM estimates the mode of a sky distribution with bright outliers
    (stars): it iteratively clips the values about the median and
    estimates the mode as 3 x median - 2 x mean.

    Parameters
    ----------
    sky_vector : array-like
        Sky values (any shape; flattened).
    highbad : float, optional
        Values at or above this are bad.  Default None.
    minsky : int, optional
        Fewest values needed.  Default 20.
    maxiter : int, optional
        Most iterations.  Default 50.

    Returns
    -------
    skymod : float
        Sky mode, NaN on failure.
    sigma : float
        Standard deviation of the sky, -1 on failure.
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
        side = f4(round_half_away(f4(0.2) * f4(maximm - minimm)) / 2.0 + 0.25)
        j = round_half_away(center - side)
        k = round_half_away(center + side)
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


def median_absolute_deviation(values):
    """Median absolute deviation of the finite values, without scaling.

    Unlike :func:`mad`, this is not multiplied by
    1.4826 (multiply it to get a Gaussian sigma).

    Parameters
    ----------
    values : array-like
        Data; nonfinite values are ignored.

    Returns
    -------
    mad : float
        NaN if there are no finite values.

    Examples
    --------
    >>> median_absolute_deviation([1.0, 2.0, 3.0, 4.0, 100.0])
    1.0
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    center = np.median(values)
    return float(np.median(np.abs(values - center)))


def robust_polyfit(x, y, degree, maxiter=5, clip=5.0):
    """Fit a polynomial, rejecting outliers by MAD clipping.

    Fits, then drops points whose residual is more than ``clip`` times
    the (unscaled) median absolute deviation of the residuals from their
    median, and refits; stops after ``maxiter`` fits or when nothing
    changes.

    Parameters
    ----------
    x, y : array-like
        Data, same shape (flattened).  Nonfinite pairs are ignored.
    degree : int
        Polynomial degree, >= 0.
    maxiter : int, optional
        Most clipping iterations.  Default 5.
    clip : float, optional
        Rejection threshold in MADs.  Default 5.

    Returns
    -------
    coefficients : ndarray, shape (degree + 1,)
        Constant term first (``numpy.polynomial.polynomial`` order).

    Raises
    ------
    ValueError
        If the shapes differ, an argument is invalid, or there are too
        few finite points.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.arange(10.0)
    >>> y = 1 + 2 * x
    >>> y[3] = 50.0
    >>> np.round(robust_polyfit(x, y, 1), 6)
    array([1., 2.])
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if isinstance(degree, (bool, np.bool_)) or int(degree) != degree or degree < 0:
        raise ValueError("degree must be a non-negative integer")
    if isinstance(maxiter, (bool, np.bool_)) or int(maxiter) != maxiter or maxiter < 0:
        raise ValueError("maxiter must be a non-negative integer")
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be positive and finite")
    degree, maxiter = int(degree), int(maxiter)
    good = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(good) <= degree:
        raise ValueError("too few finite points for polynomial fit")
    for _ in range(maxiter):
        coefficients = np.polynomial.polynomial.polyfit(x[good], y[good], degree)
        residual = y - np.polynomial.polynomial.polyval(x, coefficients)
        center = np.nanmedian(residual[good])
        scatter = np.nanmedian(np.abs(residual[good] - center))
        if not np.isfinite(scatter) or scatter == 0:
            break
        keep = good & (np.abs(residual - center) <= clip * scatter)
        if np.count_nonzero(keep) <= degree or np.array_equal(keep, good):
            break
        good = keep
    return np.polynomial.polynomial.polyfit(x[good], y[good], degree)


def _idl_robust_sigma(values):
    """Biweight sigma about zero (IDL ROBUST_SIGMA with /ZERO)."""
    eps = 1.0e-20
    y = np.asarray(values, dtype=float)
    mad = np.median(np.abs(y)) / 0.6745
    if mad < eps:
        mad = np.mean(np.abs(y)) / 0.80
    if mad < eps:
        return 0.0
    u2 = (y / (6.0 * mad)) ** 2
    q = u2 <= 1.0
    if np.count_nonzero(q) < 3:
        return -1.0
    n = np.count_nonzero(np.isfinite(y))
    numerator = np.sum(y[q] ** 2 * (1 - u2[q]) ** 4)
    den = np.sum((1.0 - u2[q]) * (1.0 - 5.0 * u2[q]))
    sigma = n * numerator / (den * (den - 1.0))
    return float(np.sqrt(sigma)) if sigma > 0 else 0.0


def _idl_rob_checkfit(y, yfit, eps, delta):
    """IDL ROB_CHECKFIT: (status, sigma, ngood, weights)."""
    dev = y - yfit
    sigma = _idl_robust_sigma(dev)
    if sigma < eps:
        return 0, sigma, y.size, None
    if delta > 0:
        q = np.abs(yfit) > eps
        fracdev = 0.0 if q.sum() < 3 else np.median(np.abs(dev[q] / yfit[q]))
        if fracdev < delta:
            return 0, sigma, y.size, None
    b = np.minimum(np.abs(dev) / (6.0 * sigma), 1.0)
    ngood = y.size - np.count_nonzero(np.abs(dev) / (6.0 * sigma) > 1.0)
    w = 1.0 - b ** 2
    return 1, sigma, ngood, w / np.sum(w)


def idl_robust_poly_fit(x, y, degree, maxiter=25):
    """Port of the Goddard IDL ROBUST_POLY_FIT (bisquare-weighted fit).

    Used where the IDL pipeline calls ROBUST_POLY_FIT so the Python results
    match it. Note IDL passes ``MEASURE_ERRORS=1/W^2``, so the effective
    least-squares weights are ``W^4``; this is reproduced. Only the
    NPTS < 10000 branch (initial plain least squares) and degree < 6
    centring are implemented.

    Parameters
    ----------
    x, y : array-like
        Data, same size, fewer than 10000 points.
    degree : int
        Polynomial degree, < 6.
    maxiter : int, optional
        Most reweighting iterations.  Default 25.

    Returns
    -------
    coefficients : ndarray, shape (degree + 1,)
        Constant term first.

    Raises
    ------
    NotImplementedError
        For 10000 or more points or degree >= 6.
    ValueError
        If too few points have weight for a fit.
    """
    eps, delta = 1.0e-20, 5.0e-7
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    npts, degree = x.size, int(degree)
    if npts >= 10000 or degree >= 6:
        raise NotImplementedError("only the NPTS<10000, degree<6 branch is ported")
    x0, y0 = x.mean(), y.mean()
    u, v = x - x0, y - y0
    cc = np.polynomial.polynomial.polyfit(u, v, degree)
    yfit = np.polynomial.polynomial.polyval(u, cc)
    status, sigma, ngood, w = _idl_rob_checkfit(v, yfit, eps, delta)
    if status != 0:
        if ngood < degree + 1:
            raise ValueError("ROBUST_POLY_FIT: no fit possible")
        close_enough = max(0.03 * np.sqrt(0.5 / (npts - 1)), delta)
        diff, sig1, nit = 1.0e10, min(100.0 * sigma, 1.0e20), 0
        while diff > close_enough and nit < maxiter:
            nit += 1
            sig2, sig1 = sig1, sigma
            keep = w > 0
            u, v, w = u[keep], v[keep], w[keep]
            # MEASURE_ERRORS = 1/W^2 -> weights 1/err^2 = W^4; polyfit takes sqrt.
            cc = np.polynomial.polynomial.polyfit(u, v, degree, w=w ** 2)
            yfit = np.polynomial.polynomial.polyval(u, cc)
            status, sigma, ngood, w = _idl_rob_checkfit(v, yfit, eps, delta)
            if status == 0 or ngood < degree + 1:
                break
            diff = min(abs(sig1 - sigma) / sigma, abs(sig2 - sigma) / sigma)
    shifted = np.polynomial.Polynomial(cc)(np.polynomial.Polynomial([-x0, 1.0]))
    coefficients = np.zeros(degree + 1)
    coefficients[:shifted.coef.size] = shifted.coef
    coefficients[0] += y0
    return coefficients


def robust_slope(x, y):
    """Estimate the slope of y vs. x, insensitive to outliers.

    Python version of IDL ``robust_slope.pro`` (kept as is, rather than
    swapped for another robust estimator).  The points are sorted by x and
    the medians (x1, y1) of the lowest quarter and (x4, y4) of the highest
    quarter are found.  The slope is the median of the slopes from (x1, y1)
    to every point in the upper half and from (x4, y4) to every point in
    the lower half.

    Parameters
    ----------
    x, y : array-like
        Data, same number of values (any shape; flattened).  Nonfinite
        pairs are ignored.  At least 4 finite pairs are needed.

    Returns
    -------
    slope : float
        The slope, or NaN if no finite slope could be formed.

    Raises
    ------
    ValueError
        If ``x`` and ``y`` differ in size or have fewer than 4 finite
        pairs.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.arange(20.0)
    >>> y = 2 * x + 1
    >>> y[5] = 100.0                  # one outlier
    >>> robust_slope(x, y)
    2.0
    """
    xx = np.asarray(x, dtype=float).ravel()
    yy = np.asarray(y, dtype=float).ravel()
    if xx.size != yy.size:
        raise ValueError("x and y must contain the same number of values")
    good = np.isfinite(xx) & np.isfinite(yy)
    xx, yy = xx[good], yy[good]
    if xx.size < 4:
        raise ValueError("robust_slope requires at least four finite points")

    order = np.argsort(xx, kind="stable")
    n = xx.size
    half, quarter = n // 2, n // 4
    first = order[:quarter]
    fourth = order[n - quarter - 1 :]
    x1, y1 = np.median(xx[first]), np.median(yy[first])
    x4, y4 = np.median(xx[fourth]), np.median(yy[fourth])

    with np.errstate(divide="ignore", invalid="ignore"):
        slope34 = (yy[order[half:]] - y1) / (xx[order[half:]] - x1)
        slope12 = (yy[order[:half]] - y4) / (xx[order[:half]] - x4)
    slopes = np.concatenate((slope12, slope34))
    slopes = slopes[np.isfinite(slopes)]
    return float(np.median(slopes)) if slopes.size else np.nan


def nan_uniform_filter(array, size):
    """Boxcar-smooth an array, ignoring nonfinite values.

    Each output value is the mean of the finite values in the box around
    it (edges use the nearest value).  Where the box has no finite values
    the result is NaN.

    Parameters
    ----------
    array : array-like
        Input array, any number of dimensions.
    size : int or sequence of int
        Box size, for all axes or per axis.

    Returns
    -------
    smoothed : ndarray of float
        Same shape as ``array``.

    Examples
    --------
    >>> import numpy as np
    >>> nan_uniform_filter(np.array([1.0, np.nan, 3.0]), 3)
    array([1., 2., 3.])
    """
    array = np.asarray(array, dtype=float)
    finite = np.isfinite(array)

    values = uniform_filter(
        np.where(finite, array, 0.0),
        size=size,
        mode="nearest",
    )
    weights = uniform_filter(
        finite.astype(float),
        size=size,
        mode="nearest",
    )

    output = np.full(array.shape, np.nan, dtype=float)
    np.divide(values, weights, out=output, where=weights > 0)
    return output


def safe_divide(numerator, denominator):
    """Divide two arrays, giving NaN where the division is not valid.

    Parameters
    ----------
    numerator, denominator : array-like
        Broadcast against each other.

    Returns
    -------
    ratio : ndarray of float
        numerator / denominator, NaN where either is nonfinite or the
        denominator is 0.  No warnings are raised.

    Examples
    --------
    >>> safe_divide([1.0, 2.0, 3.0], [2.0, 0.0, np.nan])
    array([0.5, nan, nan])
    """
    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, dtype=float),
        np.asarray(denominator, dtype=float),
    )

    output = np.full(numerator.shape, np.nan, dtype=float)
    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (denominator != 0)
    )
    np.divide(numerator, denominator, out=output, where=valid)
    return output


def running_nanmedian(values, width, axis=0):
    """Calculate a running NaN-aware median along one axis.

    The array is padded by replicating its edge values, so the returned
    array has the same shape as the input.

    Parameters
    ----------
    values : array-like
        Input data.
    width : int
        Width of the running window.
    axis : int, optional
        Axis along which to calculate the median.

    Returns
    -------
    result : numpy.ndarray
        Running median with the same shape as the input.
    """
    data = np.asarray(values, dtype=float)

    if data.ndim == 0:
        raise ValueError("values must have at least one dimension")

    if isinstance(width, (bool, np.bool_)) or int(width) != width:
        raise ValueError("width must be a positive integer")
    width = int(width)

    if width <= 0:
        raise ValueError("width must be a positive integer")

    axis = np.core.numeric.normalize_axis_index(axis, data.ndim)
    moved = np.moveaxis(data, axis, 0)

    before = width // 2
    after = width - 1 - before

    pad_width = [(0, 0)] * moved.ndim
    pad_width[0] = (before, after)
    padded = np.pad(moved, pad_width, mode="edge")

    shape = (moved.shape[0],) + moved.shape[1:] + (width,)
    strides = padded.strides + (padded.strides[0],)

    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=shape,
        strides=strides,
        writeable=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = np.nanmedian(windows, axis=-1)

    return np.moveaxis(result, 0, axis)


def interpolate_nonfinite(values, axis=0):
    """Linearly interpolate nonfinite values along one axis.

    Finite edge values are extended outward. A vector containing no finite
    values is left unchanged.

    Parameters
    ----------
    values : array-like
        Input data.
    axis : int, optional
        Axis along which to interpolate.

    Returns
    -------
    result : numpy.ndarray
        A floating-point copy with nonfinite values interpolated.
    """
    result = np.asarray(values, dtype=float).copy()

    if result.ndim == 0:
        raise ValueError("values must have at least one dimension")

    axis = np.core.numeric.normalize_axis_index(axis, result.ndim)
    moved = np.moveaxis(result, axis, 0)

    original_shape = moved.shape
    columns = moved.reshape(original_shape[0], -1)
    coordinates = np.arange(original_shape[0])

    for column_index in range(columns.shape[1]):
        column = columns[:, column_index]
        good = np.isfinite(column)

        if good.any() and not good.all():
            column[~good] = np.interp(
                coordinates[~good],
                coordinates[good],
                column[good],
            )

    moved = columns.reshape(original_shape)
    return np.moveaxis(moved, 0, axis)


def weighted_median(values, weights):
    """Weighted median along axis 0, ignoring NaN values."""
    out = np.full(values.shape[1:], np.nan)
    flat_v = values.reshape(values.shape[0], -1)
    flat_o = out.reshape(-1)
    for j in range(flat_v.shape[1]):
        v = flat_v[:, j]
        good = np.isfinite(v)
        if not good.any():
            continue
        v, w = v[good], np.asarray(weights, float)[good]
        order = np.argsort(v)
        v, w = v[order], w[order]
        c = np.cumsum(w)
        flat_o[j] = v[np.searchsorted(c, 0.5 * c[-1])]
    return out


def fill_nonfinite_nearest(values):
    """Replace non-finite pixels by the nearest finite one."""
    array = np.asarray(values, dtype=float)
    bad = ~np.isfinite(array)
    if not np.any(bad):
        return array
    if np.all(bad):
        raise ValueError("array contains no finite values")
    indices = distance_transform_edt(bad, return_distances=False,
                                     return_indices=True)
    return array[tuple(indices)]


def scat_remove_level(flux):
    """Level subtracted by IDL ``scat_remove, a, scat=1`` (no mask).

    The mean of the median of rows 5-10 and of rows 2038-2042 (columns
    100-1947) of a 2048x2048 APOGEE chip image.
    """
    flux = np.asarray(flux, dtype=float)
    bottom = median(flux[5:11, 100:1948], dtype=np.float64)
    top = median(flux[2038:2043, 100:1948], dtype=np.float64)
    return 0.5 * (bottom + top)


def scat_remove_surface(flux, nbox=51):
    """Scattered-light surface of IDL ``scat_remove, a, scat=2``.

    MMM sky values of nbox x nbox boxes on a 41x41 grid, bilinearly
    interpolated; pixels within 4 of the edges get 0.  Assumes a 2048x2048
    APOGEE chip image.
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
            value, sigma = idl_mmm(t[j1:j2 + 1, i1:i2 + 1], highbad=1e5)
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


if njit is not None:

    @njit(cache=True)
    def _medfilt2d_edge_even_float32(values: np.ndarray, width: int) -> np.ndarray:
        """Numba form of ``idl_medfilt2d(values, width, axis=-1,
        edge_copy=True, even=True)`` for a 2-D float32 array, about 10x
        faster than numpy for the ap3d cosmic-ray windows (width 11)."""
        nrow, nvalue = values.shape
        result = values.copy()
        if width <= 1:
            return result
        left = width // 2
        right = width - left
        scratch = np.empty(width, dtype=np.float32)
        for row in range(nrow):
            for index in range(left, nvalue - right):
                count = 0
                start = index - left
                for offset in range(width):
                    value = values[row, start + offset]
                    if np.isfinite(value):
                        # insertion sort: no allocation for small windows
                        position = count
                        while position > 0 and scratch[position - 1] > value:
                            scratch[position] = scratch[position - 1]
                            position -= 1
                        scratch[position] = value
                        count += 1
                if count == 0:
                    result[row, index] = np.nan
                elif count % 2 == 1:
                    result[row, index] = scratch[count // 2]
                else:
                    result[row, index] = (scratch[count // 2 - 1]
                                          + scratch[count // 2]) / np.float32(2.0)
            for index in range(left):
                result[row, index] = result[row, left]
            last = nvalue - right - 1
            for index in range(nvalue - right, nvalue):
                result[row, index] = result[row, last]
        return result

else:
    _medfilt2d_edge_even_float32 = None


def idl_medfilt2d(values: Any, width: int, *, axis: int = -1,
                  edge_copy: bool = False, even: bool = False,
                  dtype: Any = None) -> np.ndarray:
    """IDL ``MEDFILT2D(values, width, DIM=..., EDGE_COPY=..., /EVEN)``.

    Filters along ``axis`` (default the last numpy axis).  The median is the
    same as
    :func:`idl_medfilt1d`; only the edges differ: MEDFILT2D filters pixels
    ``width/2 .. n - 1 - (width - width/2)``, one fewer at the end than IDL
    ``MEDIAN`` for an odd width.  The rest keep their input values, or with
    ``edge_copy`` copy the nearest filtered value.

    Parameters
    ----------
    values : array_like
        Input array.
    width : int
        Window width, at most the filtered length.
    axis : int, optional
        Axis to filter along (default the last).
    edge_copy : bool, optional
        IDL ``/EDGE_COPY``.
    even : bool, optional
        IDL ``/EVEN``: mean of the two middle values of an even count.
    dtype : numpy dtype, optional
        Result type; by default the input type promoted to at least float32.

    Returns
    -------
    numpy.ndarray
        Filtered array, same shape as ``values``.

    See Also
    --------
    idl_medfilt1d : IDL ``MEDFILT1D`` / ``MEDIAN`` edge placement.
    """
    data = np.asarray(values)
    out_type = np.result_type(data.dtype, np.float32) if dtype is None else dtype
    width = max(1, int(width))
    if width == 1:
        return data.astype(out_type, copy=True)
    n = data.shape[axis]
    if width > n:
        raise ValueError("width must not exceed the length of the filtered axis")
    if width == n:
        if edge_copy:
            whole = np.expand_dims(median(data.astype(out_type), axis=axis,
                                          even=even), axis)
            return np.broadcast_to(whole, data.shape).astype(out_type)
        return data.astype(out_type, copy=True)
    if (_medfilt2d_edge_even_float32 is not None and edge_copy and even
            and data.ndim == 2 and data.dtype == np.float32
            and np.dtype(out_type) == np.float32
            and axis in (-1, data.ndim - 1)):
        return _medfilt2d_edge_even_float32(data, width)

    work, restore = _filter_axis_view(data.astype(out_type), axis)
    left = width // 2
    right = width - left
    result = work.copy()
    result[left:n - right] = _running_median(work, width, even)[:n - width]
    if edge_copy:
        result[:left] = result[left]
        result[n - right:] = result[n - right - 1]
    return restore(result)


def idl_mean_float(
    a: np.ndarray,
    *,
    axis: int | None = None,
    ignore_nonfinite: bool = False,
) -> np.ndarray:
    """
    Reproduce IDL ``MEAN`` without its ``/DOUBLE`` keyword.

    IDL performs these calculations in single precision for non-double
    inputs. NumPy promotes integer input to float64 in ``mean``/``nanmean``;
    casting that final result to float32 is not equivalent because the
    accumulation has already occurred at higher precision. This helper uses
    ordered float32 additions, matching the reference-pixel means in
    ``aprefcorr.pro``.
    """

    values = np.asarray(a, dtype=np.float32)
    if axis is None:
        values = values.ravel(order="C")
        axis = 0
    else:
        axis = int(axis)
        if axis < 0:
            axis += values.ndim
        if axis < 0 or axis >= values.ndim:
            raise _AxisError(axis, ndim=values.ndim)
        values = np.moveaxis(values, axis, -1)
        axis = values.ndim - 1

    total = np.zeros(values.shape[:-1], dtype=np.float32)
    count = np.zeros(values.shape[:-1], dtype=np.int32)
    for index in range(values.shape[-1]):
        sample = values[..., index]
        if ignore_nonfinite:
            good = np.isfinite(sample)
            total += np.where(good, sample, np.float32(0.0))
            count += np.asarray(good, dtype=np.int32)
        else:
            total += sample
            count += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        result = total / count.astype(np.float32)
    return np.asarray(result, dtype=np.float32)


def idl_median_filter_2d(a: np.ndarray, size: int) -> np.ndarray:
    """
    Apply IDL's 2-D median filter, preserving unsupported edge pixels.

    IDL evaluates complete ``size`` by ``size`` neighborhoods in the image
    interior and leaves the input values unchanged where a complete
    neighborhood does not fit.  ``scipy.ndimage.median_filter`` supplies the
    interior values; the explicit edge copies reproduce IDL's boundary
    behavior.
    """

    result = median_filter(a, size=(size, size), mode="nearest")
    edge = size // 2
    if edge:
        result[:edge, :] = a[:edge, :]
        result[-edge:, :] = a[-edge:, :]
        result[:, :edge] = a[:, :edge]
        result[:, -edge:] = a[:, -edge:]
    return result


__all__ = [
    "MAD_TO_SIGMA",
    "median",
    "mad",
    "idl_medfilt1d",
    "idl_smooth",
    "zap",
    "convol",
    "spline",
    "round_half_away",
    "idl_mmm",
    "median_absolute_deviation",
    "robust_polyfit",
    "idl_robust_poly_fit",
    "robust_slope",
    "nan_uniform_filter",
    "safe_divide",
    "running_nanmedian",
    "interpolate_nonfinite",
    "weighted_median",
    "fill_nonfinite_nearest",
    "scat_remove_level",
    "scat_remove_surface",
    "idl_medfilt2d",
    "idl_median_filter_2d",
    "idl_mean_float",
]
