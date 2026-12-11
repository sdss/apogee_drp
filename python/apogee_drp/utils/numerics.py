"""Numerical helpers shared across APOGEE reduction stages."""

import numpy as np


def median_absolute_deviation(values):
    """Median absolute deviation of the finite values, without scaling.

    Unlike :func:`apogee_drp.utils.idl.mad`, this is not multiplied by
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


__all__ = ["median_absolute_deviation", "robust_polyfit", "idl_robust_poly_fit"]
