"""Robust slope estimator (IDL ``robust_slope.pro``)."""

from __future__ import annotations

import numpy as np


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

