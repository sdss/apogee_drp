"""Photon-transfer (noise vs. signal) analysis (IDL ``noise.pro``)."""

from __future__ import annotations

import numpy as np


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

