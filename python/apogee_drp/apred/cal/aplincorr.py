"""Linearity correction for raw APOGEE detector slices.

This is a direct translation of ``aplincorr.pro``.  The historical IDL
routine only writes the first read because ``slice_out[0:2047]`` addresses the
first column in IDL.  That behavior is available as ``legacy=True`` for exact
regression work; the default applies the calculated correction to every read.
"""

from __future__ import annotations

import numpy as np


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

