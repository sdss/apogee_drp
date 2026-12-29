"""Trace widths and trace sets for the apPSF file, as IDL ``apmkpsf`` makes them.

The empirical PSF (apEPSF) is what extraction types 4 and 5 use.  The apPSF
file also carries the trace widths that extraction types 1-3 use; IDL
``apmkpsf.pro`` measures them, and the Python builder used to write
placeholders (FWHM 2.355, WIDTHSET all ones).  This module ports the IDL
measurements, so :func:`~apogee_drp.apred.cal.psfcal.build_psf` writes real
values:

1. :func:`trace_fwhm` -- FWHM and centre (``FWHM``, ``GAUSSY`` in the TRACE
   table) from a Gaussian fit to each trace in the median of the 51 middle
   columns (IDL ``apfindtrace``).
2. :func:`trace_traceset` -- the TRACESET: each trace polynomial refit in x
   scaled to [-1, 1] (``FUNC='poly'``, ``XMIN=0``, ``XMAX=nx-1``).
3. :func:`flat_width_set` -- the WIDTHSET: a proftype-3 profile fit of the
   flat (``ap_extract_image``, ported as
   :func:`~apogee_drp.apred.traceextract.gaussfit_extract`) and a legendre
   fit of the width along each trace (IDL ``apfitflatwidth`` and
   ``apxy2traceset``).
4. :func:`idl_width_patches` -- the hand fixes ``apmkpsf`` applies to the
   widths of a few early frames.

Array conventions as in :mod:`apogee_drp.apred.traceextract`: images are
``[row, column]``; per-trace arrays along the dispersion are ``[column,
trace]``; trace-set coefficients are ``[ntrace, ncoeff]`` (the transpose
of IDL's ``coeff``).

Examples
--------
>>> fwhm, gaussy = trace_fwhm(frame["flux"], solution.trace)
>>> tset = trace_traceset(solution.coefficients, nx=2048)
>>> wset, medwidth = flat_width_set(frame, traceextract.traceset2xy(tset))
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from ...utils import numerics
from .. import traceextract

__all__ = ["trace_fwhm", "trace_traceset", "flat_width_set",
           "fit_flat_width", "xy2traceset", "idl_width_patches"]

FWHM_PER_SIGMA = 2.35482


# ---------------------------------------------------------------------------
# 1. FWHM and GAUSSY (IDL apfindtrace)
# ---------------------------------------------------------------------------

def _gauss(x, height, centre, sigma):
    return height * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def trace_fwhm(flux, trace, *, bin=51, halfwid=3, sigkern=1.2):
    """FWHM and centre row of each trace at the middle column.

    IDL ``apfindtrace``: the median of the ``bin`` middle columns is
    smoothed with a Gaussian kernel (sigma ``sigkern``; ``apmkpsf`` passes
    1.2) to find the peak rows, and a Gaussian (height, centre, sigma) is
    fit to the unsmoothed median in rows ``peak-halfwid .. peak+halfwid``,
    with the height limited to 0.5-1.5 times the peak value, the centre to
    within 0.5 rows of the peak and sigma to 0.2-5, weighted by
    ``1/sqrt(max(value, 1))``.

    IDL finds its own peaks; here each trace's peak is the local maximum of
    the smoothed median nearest the trace row at the middle column, so the
    widths belong to the same traces as the empirical PSF.

    Parameters
    ----------
    flux : ndarray, shape (ny, nx)
        The flat image.
    trace : ndarray, shape (ntrace, nx)
        Row of each trace at every column.
    bin, halfwid, sigkern : optional
        As IDL (51 columns, 3 rows, 1.2 pixels).

    Returns
    -------
    fwhm : ndarray of float32, shape (ntrace,)
        2.35482 times the fitted sigma.  NaN where the fit failed.
    gaussy : ndarray of float32, shape (ntrace,)
        Fitted centre row.  NaN where the fit failed.
    """
    flux = np.asarray(flux, dtype=np.float64)
    ny, nx = flux.shape
    # 1. Median of the middle columns, and its smoothed version
    peakcol = nx // 2
    lo, hi = max(peakcol - bin // 2, 0), min(peakcol + bin // 2, nx - 1)
    mid = np.nanmedian(flux[:, lo:hi + 1], axis=1)
    mid = np.where(np.isfinite(mid), mid, 0.0)
    xx = np.arange(21) - 10.0
    kernel = np.exp(-0.5 * xx ** 2 / sigkern ** 2)
    # IDL CONVOL(/CENTER, /NORMALIZE) without /EDGE: the edges are 0
    half = len(kernel) // 2
    mid2 = np.zeros_like(mid)
    mid2[half:ny - half] = np.correlate(mid, kernel / kernel.sum(), mode="valid")
    left = np.concatenate(([0.0], mid2[:-1]))
    right = np.concatenate((mid2[1:], [0.0]))
    peaks = np.where((mid2 > left) & (mid2 > right))[0]
    trace = np.asarray(trace, dtype=np.float64)
    ntrace = trace.shape[0]
    fwhm = np.full(ntrace, np.nan, np.float32)
    gaussy = np.full(ntrace, np.nan, np.float32)
    if len(peaks) == 0:
        return fwhm, gaussy
    # 2. Gaussian fit to each trace
    for i in range(ntrace):
        ymid = trace[i, peakcol]
        peak = int(peaks[np.argmin(np.abs(peaks - ymid))])
        if abs(peak - ymid) > 2:
            continue
        ylo, yhi = peak - halfwid, peak + halfwid
        if ylo < 0 or yhi > ny - 1 or mid[peak] <= 0:
            continue
        y = np.arange(ylo, yhi + 1, dtype=np.float64)
        data = mid[ylo:yhi + 1]
        error = np.sqrt(np.maximum(data, 1.0))
        bounds = ([0.5 * mid[peak], peak - 0.5, 0.2], [1.5 * mid[peak], peak + 0.5, 5.0])
        try:
            par, _ = curve_fit(_gauss, y, data, p0=[mid[peak], peak, 1.0], sigma=error,
                               absolute_sigma=True, bounds=bounds)
        except (RuntimeError, ValueError):
            continue
        gaussy[i] = par[1]
        fwhm[i] = par[2] * FWHM_PER_SIGMA
    return fwhm, gaussy


# ---------------------------------------------------------------------------
# 2. TRACESET (IDL apmkpsf: poly refit in x scaled to [-1, 1])
# ---------------------------------------------------------------------------

def trace_traceset(coefficients, nx=2048):
    """The TRACESET of the traces: the trace polynomials in scaled x.

    IDL ``apmkpsf`` evaluates each trace polynomial at every column and
    refits it (``poly_fit``, same degree) in ``xvec = 2 (x - xmid) /
    xrange``, ``xmin = 0``, ``xmax = nx - 1``.  For a polynomial the refit
    is exact, so the coefficients are computed directly by substitution.

    Parameters
    ----------
    coefficients : ndarray, shape (ntrace, ncoeff)
        Trace polynomial in pixel x, constant first.
    nx : int, optional
        Number of columns.  Default 2048.

    Returns
    -------
    dict
        ``func`` 'poly', ``xmin`` 0.0, ``xmax`` nx-1, ``coeff`` (ntrace,
        ncoeff) float64, for :func:`~apogee_drp.apred.traceextract.
        traceset2xy`.
    """
    coefficients = np.atleast_2d(np.asarray(coefficients, dtype=np.float64))
    xmin, xmax = 0.0, float(nx - 1)
    xmid, half = 0.5 * (xmin + xmax), 0.5 * (xmax - xmin)
    # x = xmid + half * xvec: compose each polynomial with that line
    line = np.polynomial.Polynomial([xmid, half])
    coeff = np.zeros_like(coefficients)
    for i, c in enumerate(coefficients):
        p = np.polynomial.Polynomial(c)(line)
        coeff[i, :len(p.coef)] = p.coef
    return {"func": "poly", "xmin": xmin, "xmax": xmax, "coeff": coeff}


# ---------------------------------------------------------------------------
# 3. WIDTHSET (IDL ap_extract_image + apfitflatwidth + apxy2traceset)
# ---------------------------------------------------------------------------

def xy2traceset(ypos, *, ncoeff=5, xmin=None, xmax=None, maxiter=10):
    """Legendre fit of each column of ``ypos`` (IDL ``apxy2traceset``).

    As ``apfitflatwidth`` calls it: ``xpos`` is the pixel index, no inverse
    variance (all weights 1) and no rejection limits, so the first stage
    is one unweighted least-squares fit (and the ``mpfitfun`` refit gives
    the same).  Then, up to 11 times, points with ``|y - fit| > median(y) +
    4 sigma`` are dropped and the fit is redone, where ``sigma =
    max(min(mad(y), mad(y - fit)), 0.001)`` over the kept points.

    Parameters
    ----------
    ypos : ndarray, shape (nx, ntrace)
    ncoeff : int, optional
        Number of legendre terms.  Default 5.
    xmin, xmax : float, optional
        Default 0 and nx - 1.

    Returns
    -------
    tset : dict
        ``func`` 'legendre', ``xmin``, ``xmax``, ``coeff`` (ntrace, ncoeff).
    outmask : ndarray of bool, shape (nx, ntrace)
        Points kept in the final fit.
    """
    ypos = np.asarray(ypos, dtype=np.float64)
    nx, ntrace = ypos.shape
    x = np.arange(nx, dtype=np.float64)
    xmin = float(x.min()) if xmin is None else float(xmin)
    xmax = float(x.max()) if xmax is None else float(xmax)
    xnorm = 2.0 * (x - 0.5 * (xmin + xmax)) / (xmax - xmin)
    basis = np.polynomial.legendre.legvander(xnorm, ncoeff - 1)
    coeff = np.zeros((ntrace, ncoeff))
    outmask = np.ones((nx, ntrace), bool)
    for itrace in range(ntrace):
        y = ypos[:, itrace]
        keep = np.isfinite(y)
        fpar = np.linalg.lstsq(basis[keep], y[keep], rcond=None)[0]
        yfit = basis @ fpar
        # Clipping loop (apxy2traceset after the mpfitfun refit)
        for _ in range(11):
            if not keep.any():
                break
            med = np.median(y[keep])
            sig = max(min(numerics.mad(y[keep]), numerics.mad(y[keep] - yfit[keep])), 0.001)
            bad = keep & (np.abs(y - yfit) > med + 4 * sig)
            if not bad.any():
                break
            keep &= ~bad
            fpar = np.linalg.lstsq(basis[keep], y[keep], rcond=None)[0]
            yfit = basis @ fpar
        coeff[itrace] = fpar
        outmask[:, itrace] = keep
    return {"func": "legendre", "xmin": xmin, "xmax": xmax, "coeff": coeff}, outmask


def fit_flat_width(flux, fluxivar, ansimage, *, ncoeff=5, sigma=1.0, fibermask=None):
    """Fit the profile width along each trace (IDL ``apfitflatwidth``).

    The width is ``sigma * (1 + widthterm / flux)`` from the proftype-3
    fit, where the flux and inverse variance are positive (0 elsewhere,
    including the reference-pixel columns, as IDL).  A fiber whose
    21-column running median goes to 0 or below has its bad points
    replaced by a quadratic fit of its good points (or, after the first
    such fiber, if fewer than half are good, by the previous bad fiber's
    values).  Then each fiber's width is fit with ``ncoeff`` legendre
    terms (:func:`xy2traceset`), and fibers whose fit goes to 0 or below
    get coefficients from an 11-fiber running median.

    Parameters
    ----------
    flux, fluxivar : ndarray, shape (nx, ntrace)
        Extracted flux and inverse variance.
    ansimage : ndarray, shape (2*ntrace + npoly, nx)
        Fit coefficients of every column; trace ``i``'s width term is row
        ``2*i + 1``.
    ncoeff : int, optional
        Legendre terms.  Default 5.
    sigma : float, optional
        The width the profiles were fit with.  Default 1.
    fibermask : ndarray, optional
        Nonzero for fibers to ignore (IDL ``fibermask``).

    Returns
    -------
    widthset : dict
        ``func`` 'legendre', ``xmin``, ``xmax``, ``coeff`` (ntrace, ncoeff).
    medwidth : ndarray, shape (4,)
        Median width in the four quadrants (LL, LR, UL, UR): first and
        second half of the columns, lower and upper half of the traces.
    """
    flux = np.asarray(flux, dtype=np.float64)
    fluxivar = np.asarray(fluxivar, dtype=np.float64)
    nrow, ntrace = flux.shape
    # 1. Width from the width term
    mask = (flux > 0) & (fluxivar > 0)
    if fibermask is not None:
        mask[:, np.asarray(fibermask) != 0] = False
    widthterm = np.asarray(ansimage, dtype=np.float64)[np.arange(ntrace) * 2 + 1, :].T
    width = np.zeros_like(flux)
    width[mask] = 1 + widthterm[mask] / flux[mask]
    width = width * sigma
    # 2. Fibers with negative or zero widths
    width_final = width.copy()
    if np.any(width_final <= 0.0):
        smoothed = numerics.idl_medfilt2d(width_final, 21, axis=0, edge_copy=True)
        badfibers = np.where(np.min(smoothed, axis=0) <= 0.0)[0]
        x = np.arange(nrow, dtype=np.float64)
        for i, fib in enumerate(badfibers):
            bdpix = width_final[:, fib] <= 0.0
            gdpix = ~bdpix
            if gdpix.sum() > nrow / 2 or i == 0:
                if gdpix.sum() >= 3:
                    coef = np.polynomial.polynomial.polyfit(x[gdpix], width_final[gdpix, fib], 2)
                    width_final[bdpix, fib] = np.polynomial.polynomial.polyval(x[bdpix], coef)
            else:
                width_final[bdpix, fib] = width_final[bdpix, badfibers[i - 1]]
    # 3. Legendre fit of each fiber; bad fits replaced by neighbours
    widthset, _ = xy2traceset(width_final, ncoeff=ncoeff)
    width_fit0 = traceextract.traceset2xy(widthset)
    badfibers = np.where(np.min(width_fit0, axis=0) <= 0.0)[0]
    if len(badfibers) > 0:
        smcoeff = numerics.idl_medfilt2d(widthset["coeff"], 11, axis=0, edge_copy=True)
        widthset["coeff"][badfibers] = smcoeff[badfibers]
    width_fit = traceextract.traceset2xy(widthset)
    h, t = nrow // 2, ntrace // 2
    medwidth = np.array([np.median(width_fit[:h, :t]), np.median(width_fit[:h, t:]),
                         np.median(width_fit[h:, :t]), np.median(width_fit[h:, t:])])
    return widthset, medwidth


def flat_width_set(frame, xsol, *, sigma=1.0, ncoeff=5):
    """The WIDTHSET of a flat: proftype-3 fit, then :func:`fit_flat_width`.

    As IDL ``apmkpsf``: ``ap_extract_image`` with sigma 1, proftype 3,
    ``wfixed=[1,1]`` (amplitude and width), 3 background terms, rejection
    at 15 sigma (relative) and the good-pixel mask ``mask != 1 and mask !=
    8`` (whole values, not bits, as IDL).

    Parameters
    ----------
    frame : dict
        ``flux``, ``err`` and ``mask`` images, shape (ny, nx).
    xsol : ndarray, shape (nx, ntrace)
        Trace centres (:func:`~apogee_drp.apred.traceextract.traceset2xy`
        of the TRACESET).
    sigma : float, optional
        Profile width of the fit.  Default 1.
    ncoeff : int, optional
        Legendre terms of the width fit.  Default 5.

    Returns
    -------
    widthset : dict
        As :func:`fit_flat_width`, plus ``proftype`` 3.
    medwidth : ndarray, shape (4,)
    """
    m = np.asarray(frame["mask"])
    goodmask = ~((m == 1) | (m == 8))
    out, _, ansimage = traceextract.gaussfit_extract(
        frame, xsol, sigma, proftype=3, wfixed=(1, 1), npoly=3, highrej=15,
        lowrej=15, reject=(0.1, 0.6, 0.6), relative=True, goodmask=goodmask,
        return_ans=True)
    err = np.asarray(out["err"], dtype=np.float64)
    ivar = np.where(out["mask"] == 0, 1.0 / err ** 2, 0.0)
    widthset, medwidth = fit_flat_width(out["flux"], ivar, ansimage, ncoeff=ncoeff,
                                        sigma=sigma)
    widthset["proftype"] = 3
    return widthset, medwidth


# ---------------------------------------------------------------------------
# 4. apmkpsf's hand fixes of a few early frames
# ---------------------------------------------------------------------------

def idl_width_patches(widthset, frameid, mjd, chip_index):
    """Apply ``apmkpsf``'s fixes of bad width fits (in place).

    - MJD 55648, chip a, 299 traces: the last trace takes the previous one's.
    - Frames 0126xxxx and 0127xxxx: trace 90 takes trace 89's.
    - Frames 0126xxxx, chip c: trace 238 takes trace 237's.

    Parameters
    ----------
    widthset : dict
        ``coeff`` (ntrace, ncoeff), changed in place.
    frameid : int or str
        Exposure number.
    mjd : int or None
        Night of the exposure.
    chip_index : int
        0, 1, 2 for chips a, b, c.

    Returns
    -------
    dict
        The same ``widthset``.
    """
    coeff = widthset["coeff"]
    ntrace = coeff.shape[0]
    tag = "%08d" % int(frameid)
    if mjd is not None and int(mjd) == 55648 and ntrace == 299 and chip_index == 0:
        coeff[ntrace - 1] = coeff[ntrace - 2]
    if tag[:4] in ("0126", "0127") and ntrace > 90:
        coeff[90] = coeff[89]
    if tag[:4] == "0126" and chip_index == 2 and ntrace > 238:
        coeff[238] = coeff[237]
    return widthset
