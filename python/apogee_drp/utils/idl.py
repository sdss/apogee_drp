"""Python equivalents of the IDL routines the APOGEE reduction relies on.

The IDL pipeline leans on IDL built-ins and small library routines
(``MEDIAN``, ``mad.pro``, ``MEDFILT1D``, ``SMOOTH``, ``zap.pro``, ``CONVOL``,
``ROUND``, Goddard ``MMM``) whose edge handling, NaN handling, even-count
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
from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import as_strided
from scipy.ndimage import median_filter, uniform_filter1d

__all__ = [
    "MAD_TO_SIGMA",
    "median",
    "mad",
    "medfilt1d",
    "smooth",
    "zap",
    "convol",
    "round_half_away",
    "mmm",
]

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


def _running_median(data: np.ndarray, width: int) -> np.ndarray:
    """Upper-median, NaN-ignoring running median along axis 0 of a 2-D array.

    Returns the ``n - width + 1`` rows of complete-window medians; the caller
    places them and decides what happens at the edges.  Without NaNs and with
    an odd width the upper median is the ordinary median, so scipy's fast
    filter gives the identical result.
    """
    n = data.shape[0]
    half = width // 2
    nout = n - width + 1
    if width % 2 == 1 and np.all(np.isfinite(data)):
        return median_filter(data, size=(width, 1), mode="nearest")[half:half + nout]
    result = np.empty((nout, data.shape[1]), dtype=data.dtype)
    for start in range(0, data.shape[1], 16):       # bound the window memory
        block = np.ascontiguousarray(data[:, start:start + 16])
        windows = as_strided(block, shape=(nout, block.shape[1], width),
                             strides=(block.strides[0], block.strides[1],
                                      block.strides[0]),
                             writeable=False)       # (nout, ncol, width)
        result[:, start:start + 16] = median(windows, axis=-1)
    return result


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


def medfilt1d(values: Any, width: int, edge_copy: int = 0) -> np.ndarray:
    """IDL ``MEDFILT1D(values, width, EDGE_COPY=edge_copy)``.

    A 1-D array is filtered along its length; a 2-D array along axis 0 (each
    column separately, as IDL ``MEDFILT2D(..., dim=1)``).  Interior pixels get
    the NaN-ignoring running median (upper middle for an even count).  The
    ``width/2`` pixels at each end follow IDL:

    * ``edge_copy=0``: left unchanged (the input values), as IDL ``MEDIAN``.
    * ``edge_copy=1`` (``/EDGE``): copy the nearest interior median.  IDL
      fills ``width - width/2`` pixels at the end of an odd-length array.
    * ``edge_copy=2``: the window is filled by reusing the first (last)
      pixels, so a run of bad values at the edge cannot take over the median.

    Parameters
    ----------
    values : array_like
        1-D or 2-D input; computed in float64.
    width : int
        Window width, at most the filtered length; odd in all IDL calls.
    edge_copy : {0, 1, 2}
        Edge treatment, as above.

    Returns
    -------
    numpy.ndarray
        Filtered array, same shape as ``values``.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim not in (1, 2):
        raise ValueError("medfilt1d takes a 1-D or 2-D array")
    one_d = data.ndim == 1
    if one_d:
        data = data[:, None]
    n = data.shape[0]
    width = int(width)
    if width > n:
        raise ValueError("width must be <= the number of elements")
    half = width // 2
    result = data.copy()
    if width >= 2:
        interior = _running_median(data, width)
        result[half:half + interior.shape[0]] = interior
        if edge_copy == 1:
            tail = half if n % 2 == 0 else width - half
            result[:half] = result[half]
            result[n - tail:] = result[n - 1 - tail]
        elif edge_copy == 2:
            left, right = _edge2_index(n, width)
            for column in range(data.shape[1]):
                result[:half, column] = median(data[left, column], axis=1)
                result[n - (width - half):, column] = median(data[right, column], axis=1)
    return result[:, 0] if one_d else result


def smooth(values: Any, width: int) -> np.ndarray:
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
    >>> smooth([0.0, 0.0, 3.0, 0.0, 0.0], 3)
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


def mmm(sky_vector, highbad=None, minsky=20, maxiter=50):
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
