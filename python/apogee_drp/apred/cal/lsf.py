"""Build APOGEE line-spread-function (apLSF) calibrations.

Python replacement for IDL ``mklsf.pro``/``aplsf.pro``.  The LSF is the
shape of an unresolved emission line on the detector, as a function of
fiber and pixel.  It is measured from sky (airglow) or lamp exposures and
used by the visit combination, Doppler and ASPCAP.

:func:`build_lsf` is the entry point.  By default it fits each fiber with
one Gauss-Hermite model across all three chips using
:class:`apogee_drp.utils.native_lsf.NativeLSFCalibration`.  The per-chip
fitters in this module are the older alternatives:

- :func:`fit_lsf_chip`: Gaussian width as a polynomial in pixel.
- :func:`fit_gauss_hermite_chip`: Gauss-Hermite core plus wings, per chip.

All write the historical ``LSF_GH`` parameter layout
(:func:`pack_ghlsf_parameters`), so the files work with the existing APOGEE
and Doppler LSF readers.  Spectra here are ordered (fiber, pixel).

``makecal --lsf <id>`` calls :func:`build_lsf` with the frames and
``psfid`` of the LSF's row in the master calibration file and the
multiwave solution valid on its MJD.

What :func:`build_lsf` does
---------------------------
1. Reduces the sky (or lamp) exposures to 1D with the row's PSF, and
   shifts the multiwave solution onto the sky lines (``skywave``), as IDL
   mklsf does.  With ``fpiid`` (makecal: when DailyLSF is on, or with
   ``lsffpi``), also reduces the FPI exposure for a joint airglow+FPI fit.
2. Sums the exposures taken at the same dither position
   (:func:`combine_frames`).
3. Fits the LSF:

   * by default (``global_fit=True``), one Gauss-Hermite model per fiber
     across all three chips (``NativeLSFCalibration.fit``), written to
     apLSF-<chip>-<id> and apLSF-<id>-diagnostics, with diagnostic plots;
   * otherwise chip by chip, with :func:`fit_gauss_hermite_chip`
     (``full=True``) or the Gaussian :func:`fit_lsf_chip`.

Example
-------
>>> from apogee_drp.apred.cal.lsf import build_lsf
>>> build_lsf(53780015, 53640000, psfid=53780002, apred="daily",   # doctest: +SKIP
...           telescope="apo25m", darkid=..., flatid=...)
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy import special
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit, least_squares
from scipy.signal import find_peaks
from scipy.stats import theilslopes

from ...utils import apload
from .utils import product_build_lock

CHIPS = ("a", "b", "c")
BADERR = 1.0e10

__all__ = [
    "CHIPS", "build_lsf", "evaluate_gauss_hermite_lsf",
    "fit_gauss_hermite_chip", "fit_sigma_model", "gaussian_lsf_array",
    "measure_line_widths", "pack_ghlsf_parameters",
]


def _sanitize_frame(frame):
    """Copy a frame's flux/err/mask; bad pixels (non-finite or non-positive
    error) get zero flux and BADERR.
    """
    flux = np.asarray(frame["flux"], dtype=float).copy()
    err = np.asarray(frame["err"], dtype=float).copy()
    mask = np.asarray(frame.get("mask", np.zeros_like(flux)), dtype=np.uint32).copy()
    if flux.ndim != 2 or err.shape != flux.shape or mask.shape != flux.shape:
        raise ValueError("flux, err, and mask must be matching 2-D arrays")
    bad = ~np.isfinite(flux) | ~np.isfinite(err) | (err <= 0)
    flux[bad] = 0
    err[bad] = BADERR
    mask[bad] |= 1
    return {**frame, "flux": flux, "err": err, "mask": mask}


def combine_frames(frames):
    """Sum several extracted exposures taken at the same dither position.

    Parameters
    ----------
    frames : list of dict
        One chip of each exposure, with ``"flux"``, ``"err"`` and
        ``"mask"`` arrays of shape (nfiber, npix) and optionally a
        ``"header"``.  Pixels with nonfinite flux or error, or error
        <= 0, are set to flux 0 and error ``BADERR`` (1e10) first.

    Returns
    -------
    combined : dict
        ``"flux"``: sum of the fluxes.  ``"err"``: errors added in
        quadrature.  ``"mask"``: bitwise OR of the masks.  ``"header"``:
        copy of the first header.

    Raises
    ------
    ValueError
        If ``frames`` is empty or the shapes differ.
    NotImplementedError
        If the DITHPIX header values differ by 0.01 pixel or more.
    """
    if not frames:
        raise ValueError("at least one frame is required")
    clean = [_sanitize_frame(frame) for frame in frames]
    shape = clean[0]["flux"].shape
    if any(frame["flux"].shape != shape for frame in clean):
        raise ValueError("all input frames must have the same shape")
    dithers = [float(frame.get("header", {}).get("DITHPIX", 0.0)) for frame in clean]
    if np.ptp(dithers) >= 0.01:
        raise NotImplementedError(
            "LSF combination of different dither positions is not yet supported")
    return {
        "flux": np.sum([frame["flux"] for frame in clean], axis=0),
        "err": np.sqrt(np.sum([frame["err"] ** 2 for frame in clean], axis=0)),
        "mask": np.bitwise_or.reduce([frame["mask"] for frame in clean]),
        "header": clean[0].get("header", fits.Header()).copy(),
    }


def remove_continuum(flux, width=101):
    """Remove the continuum from each spectrum with a running median.

    Parameters
    ----------
    flux : array-like, shape (nfiber, npix)
        Spectra, one per row.
    width : int, optional
        Running-median width in pixels along each row.  Must be odd and at
        least 3.  It should be much wider than the lines.  Default 101.

    Returns
    -------
    residual : ndarray of float, shape (nfiber, npix)
        ``flux`` minus its running median, i.e. the emission lines.

    Raises
    ------
    ValueError
        If ``width`` is even or < 3.
    """
    if int(width) < 3 or int(width) % 2 == 0:
        raise ValueError("continuum width must be an odd integer of at least 3")
    values = np.asarray(flux, dtype=float)
    return values - median_filter(values, size=(1, int(width)), mode="nearest")


def measure_line_widths(flux, err, mask=None, *, threshold_sigma=10.0,
                        half_width=4, minimum_distance=5):
    """Find emission lines in one spectrum and measure their Gaussian widths.

    1. Pixels that are masked, nonfinite or have error <= 0 are set to 0.
    2. Peaks higher than ``threshold_sigma`` times the median error, and at
       least ``minimum_distance`` pixels apart, are found.
    3. A Gaussian plus constant is fit to the ``2*half_width+1`` pixels
       around each peak, starting from the flux-weighted center and width.
       If the fit fails, those starting values are used.  Lines with sigma
       outside 0.3-8 pixels are dropped.

    Parameters
    ----------
    flux : array-like, shape (npix,)
        Continuum-subtracted spectrum of one fiber (see
        :func:`remove_continuum`).
    err : array-like, shape (npix,)
        Its 1-sigma errors.
    mask : array-like, shape (npix,), optional
        Pixel mask; nonzero pixels are not used.  Default None.
    threshold_sigma : float, optional, keyword-only
        Detection threshold in units of the median error.  Default 10.
    half_width : int, optional, keyword-only
        Half-width in pixels of the fitting window.  Default 4.
    minimum_distance : int, optional, keyword-only
        Smallest separation between peaks, in pixels.  Default 5.

    Returns
    -------
    lines : ndarray of float, shape (nline, 4)
        Columns: center (pixel), sigma (pixels), peak height and summed
        flux in the window.  Empty (0, 4) if there are no good pixels or
        lines.

    Raises
    ------
    ValueError
        If ``flux`` and ``err`` are not matching 1-D arrays, or ``mask``
        does not match.
    """
    values = np.asarray(flux, dtype=float)
    errors = np.asarray(err, dtype=float)
    if values.ndim != 1 or errors.shape != values.shape:
        raise ValueError("flux and err must be matching one-dimensional arrays")
    bad = ~np.isfinite(values) | ~np.isfinite(errors) | (errors <= 0)
    if mask is not None:
        if np.shape(mask) != values.shape:
            raise ValueError("mask must match flux")
        bad |= np.asarray(mask) != 0
    usable_error = errors[~bad & (errors < BADERR)]
    if usable_error.size == 0:
        return np.empty((0, 4), dtype=float)
    noise = max(float(np.nanmedian(usable_error)), np.finfo(float).eps)
    profile = values.copy()
    profile[bad] = 0
    peaks, properties = find_peaks(
        profile, height=float(threshold_sigma) * noise,
        distance=int(minimum_distance))
    measurements = []
    for peak, height in zip(peaks, properties["peak_heights"]):
        lo, hi = max(peak - half_width, 0), min(peak + half_width + 1, len(profile))
        x = np.arange(lo, hi, dtype=float)
        y = np.maximum(profile[lo:hi], 0.0)
        good = ~bad[lo:hi]
        total = np.sum(y[good])
        if good.sum() < 3 or total <= 0:
            continue
        center0 = np.sum(x[good] * y[good]) / total
        variance = np.sum((x[good] - center0) ** 2 * y[good]) / total
        sigma0 = np.sqrt(max(variance, 0.3 ** 2))
        def gaussian(xx, amplitude, center, sigma, baseline):
            return baseline + amplitude * np.exp(-0.5 * ((xx - center) / sigma) ** 2)
        try:
            fitted, _ = curve_fit(
                gaussian, x[good], profile[lo:hi][good],
                p0=(height, center0, sigma0, 0.0),
                bounds=([0, lo - 1, 0.3, -np.inf],
                        [np.inf, hi, 8.0, np.inf]), maxfev=2000)
            center, sigma = fitted[1:3]
        except (RuntimeError, ValueError):
            center, sigma = center0, sigma0
        if 0.3 <= sigma <= 8.0:
            measurements.append((center, sigma, float(height), total))
    return np.asarray(measurements, dtype=float).reshape(-1, 4)


def fit_sigma_model(measurements, *, npix=2048, order=1,
                    rejection_sigma=4.0):
    """Fit the LSF width as a polynomial in pixel, rejecting outliers.

    The pixel coordinate is centered on the detector, x = center -
    (npix-1)/2, to keep the coefficients well conditioned.  For a linear
    fit the first pass uses the Theil-Sen estimator, which ignores
    outliers.  Up to three passes then reject lines more than
    ``rejection_sigma`` robust standard deviations (1.4826 x the median
    absolute deviation) from the fit and refit.

    Parameters
    ----------
    measurements : array-like, shape (nline, >=2)
        Line measurements; column 0 is the center (pixel) and column 1
        the sigma (pixels), as from :func:`measure_line_widths`.
    npix : int, optional, keyword-only
        Number of detector pixels, for the centering.  Default 2048.
    order : int, optional, keyword-only
        Polynomial order.  Default 1.
    rejection_sigma : float, optional, keyword-only
        Outlier rejection threshold.  Default 4.

    Returns
    -------
    coefficient : ndarray, shape (order+1,)
        Polynomial coefficients, constant first, in the centered x.
    good : ndarray of bool, shape (nline,)
        Lines used in the final fit.
    xoffset : float
        Offset added to pixel to get x: -(npix-1)/2.

    Raises
    ------
    ValueError
        If ``measurements`` has the wrong shape or too few valid lines.
    """
    lines = np.asarray(measurements, dtype=float)
    if lines.ndim != 2 or lines.shape[1] < 2:
        raise ValueError("measurements must have columns center and sigma")
    good = np.isfinite(lines[:, 0]) & np.isfinite(lines[:, 1]) & (lines[:, 1] > 0)
    if good.sum() < order + 1:
        raise ValueError("not enough valid lines to fit the sigma model")
    xoffset = -(int(npix) - 1) / 2.0
    x = lines[:, 0] + xoffset
    for iteration in range(3):
        if iteration == 0 and order == 1 and good.sum() >= 3:
            slope, intercept, _, _ = theilslopes(lines[good, 1], x[good])
            coefficient = np.array([intercept, slope])
        else:
            coefficient = np.polynomial.polynomial.polyfit(
                x[good], lines[good, 1], order)
        residual = lines[:, 1] - np.polynomial.polynomial.polyval(x, coefficient)
        residual_center = np.nanmedian(residual[good])
        centered = residual - residual_center
        scale = 1.4826 * np.nanmedian(np.abs(centered[good]))
        if not np.isfinite(scale):
            break
        if scale == 0:
            scale = np.finfo(float).eps * max(1.0, np.nanmax(lines[good, 1]))
        new_good = good & (np.abs(centered) < rejection_sigma * scale)
        if new_good.sum() < order + 1 or np.array_equal(new_good, good):
            break
        good = new_good
    return coefficient, good, xoffset


def _parameter_vector(coefficient, xoffset):
    """Pack a Gaussian model into the historical LSF_GH parameter layout."""
    coefficient = np.asarray(coefficient, dtype=float)
    return np.concatenate((
        [1.0, float(xoffset), 0.0, float(len(coefficient) - 1)], coefficient))


def gaussian_lsf_array(parameters, npix, *, nlsfpix=None):
    """Evaluate a Gaussian LSF at every pixel of one fiber.

    Parameters
    ----------
    parameters : array-like
        LSF parameter vector of one fiber in the Gaussian layout written
        by :func:`fit_lsf_chip`: [binsize, xoffset, 0, order, c0, c1,
        ...].  The width at pixel p is sigma = polyval(p + xoffset, c),
        clipped at 0.3 pixels.
    npix : int
        Number of pixels.
    nlsfpix : int, optional, keyword-only
        Number of LSF samples per pixel, made odd and at least 3.
        Default: about 10 x the largest sigma.

    Returns
    -------
    lsf : ndarray of float32, shape (nlsfpix, npix)
        The LSF at offsets -nlsfpix//2 ... +nlsfpix//2 from each pixel,
        each column summing to 1.
    """
    parameters = np.asarray(parameters, dtype=float)
    order = int(parameters[3])
    coefficient = parameters[4:5 + order]
    x = np.arange(int(npix), dtype=float)
    sigma = np.polynomial.polynomial.polyval(x + parameters[1], coefficient)
    sigma = np.clip(sigma, 0.3, None)
    if nlsfpix is None:
        nlsfpix = int(2 * np.ceil(np.nanmax(sigma) * 5) + 1)
    nlsfpix = max(int(nlsfpix) | 1, 3)
    offsets = np.arange(nlsfpix, dtype=float) - nlsfpix // 2
    result = np.exp(-0.5 * (offsets[:, None] / sigma[None, :]) ** 2)
    result /= result.sum(axis=0, keepdims=True)
    return result.astype(np.float32)


def pack_ghlsf_parameters(binsize, xoffset, porder, ghcoefs, *,
                          wproftype=1, wporder=(0, 0),
                          wcoefs=(0.03, 3.5)):
    """Pack Gauss-Hermite LSF coefficients into the APOGEE ``LSF_GH`` vector.

    This is the parameter layout of apLSF files, read by
    ``doppler.lsf.unpack_ghlsf_params`` and the IDL ``lsf_gh`` routines.
    The vector is::

        [binsize, xoffset, Horder,
         Porder[0..Horder],              # polynomial order of each GH term
         GHcoefs (sum(Porder+1) values), # sigma, H1, H2, ... polynomials
         Wproftype, nWpar,
         WPorder[0..nWpar-1],            # polynomial order of each wing term
         Wcoefs (sum(WPorder+1) values)] # wing fraction, wing width, ...

    Each coefficient is a polynomial in (pixel + xoffset), constant term
    first.

    Parameters
    ----------
    binsize : float
        Pixel bin size the profile is integrated over (1 for native
        pixels).
    xoffset : float
        Offset added to the pixel number before evaluating the
        polynomials, usually -(npix-1)/2.
    porder : sequence of int
        Polynomial order of each Gauss-Hermite term: sigma, then H1,
        H2, ...  Its length is Horder + 1.
    ghcoefs : array-like
        The coefficients, either flat (sum(porder+1) values) or 2-D with
        one row per term (extra columns ignored).
    wproftype : int, optional, keyword-only
        Wing profile type (1 = Gaussian, 2 = Lorentzian, ... as in
        ``doppler.lsf.ghwingsbin``).  Default 1.
    wporder : sequence of 2 int, optional, keyword-only
        Polynomial orders of the two wing parameters.  Default (0, 0).
    wcoefs : array-like, optional, keyword-only
        Wing coefficients (fraction of light in the wings, wing width in
        pixels), flat or one row per parameter.  Default (0.03, 3.5).

    Returns
    -------
    parameters : ndarray of float
        The packed vector.

    Raises
    ------
    ValueError
        If the orders are not non-negative integers, ``wporder`` does not
        have 2 entries, or the number of coefficients does not match.
    """
    porder = np.asarray(porder)
    wporder = np.asarray(wporder)
    if (porder.ndim != 1 or porder.size == 0 or
            np.any(porder < 0) or np.any(porder != porder.astype(int))):
        raise ValueError("porder must contain nonnegative integers")
    if (wporder.ndim != 1 or np.any(wporder < 0) or
            np.any(wporder != wporder.astype(int))):
        raise ValueError("wporder must contain nonnegative integers")
    porder = porder.astype(int)
    wporder = wporder.astype(int)
    if wporder.size != 2:
        raise ValueError(
            "Doppler-compatible APOGEE LSFs require two wing parameters")

    def flatten_coefficients(values, orders, name):
        """Flatten per-order polynomial coefficients, checking each order has
        ``order + 1`` terms.
        """
        values = np.asarray(values, dtype=float)
        required = int(np.sum(orders + 1))
        if values.ndim == 1:
            if values.size != required:
                raise ValueError(
                    f"{name} has {values.size} values; expected {required}")
            return values
        if values.ndim != 2 or values.shape[0] != len(orders):
            raise ValueError(
                f"{name} must have one row for each polynomial order")
        maximum = max((int(order) for order in orders), default=-1)
        if values.shape[1] < maximum + 1:
            raise ValueError(f"{name} does not contain enough coefficients")
        return np.concatenate([
            values[index, :order + 1]
            for index, order in enumerate(orders)
        ])

    ghflat = flatten_coefficients(ghcoefs, porder, "ghcoefs")
    parts = [
        np.array([
            float(binsize), float(xoffset), float(len(porder) - 1)
        ]),
        porder.astype(float),
        ghflat,
    ]
    wflat = flatten_coefficients(wcoefs, wporder, "wcoefs")
    parts.extend([
        np.array([float(wproftype), float(len(wporder))]),
        wporder.astype(float),
        wflat,
    ])
    return np.concatenate(parts)


# Coefficients of x^k in the probabilists' Hermite polynomials He_n, n = 0..9.
_HERMITE_E = [np.polynomial.hermite_e.herme2poly([0] * n + [1]) for n in range(10)]


def _gausshermitebin(x, par, binsize=1.0):
    """Port of IDL ``gausshermitebin.pro`` (pixel-integrated Hermite functions).

    ``par`` is [N, 3+nherm]: height, center, sigma, H0..H(nherm-1).  The
    integral over all pixels is height*H0*binsize.  Unlike
    ``doppler.lsf.gausshermitebin`` (1.0.10), this keeps the highest-order
    term (doppler's loops stop at nherm-2).
    """
    x = np.asarray(x, dtype=float)
    par = np.asarray(par, dtype=float)
    nherm = par.shape[1] - 3
    if nherm < 1 or nherm > 10:
        raise ValueError("gausshermitebin supports H0..H9")
    w1 = (x - 0.5 * binsize - par[:, 1]) / par[:, 2]
    w2 = (x + 0.5 * binsize - par[:, 1]) / par[:, 2]
    e1 = np.exp(-0.5 * w1 ** 2)
    e2 = np.exp(-0.5 * w2 ** 2)
    # integ[i] = integral_{w1}^{w2} w^i exp(-w^2/2) dw
    integ = np.zeros((nherm, x.size))
    integ[0] = np.sqrt(np.pi / 2) * (special.erf(w2 / np.sqrt(2)) -
                                     special.erf(w1 / np.sqrt(2)))
    if nherm > 1:
        integ[1] = e1 - e2
    for i in range(2, nherm):
        integ[i] = (-w2 ** (i - 1) * e2 + w1 ** (i - 1) * e1) + (i - 1) * integ[i - 2]
    # power-of-w coefficients of sum_n H_n He_n(w)/sqrt(n!)
    hh = np.zeros((nherm, x.size))
    for n in range(nherm):
        coef = _HERMITE_E[n] / np.sqrt(math.factorial(n))
        for k, c in enumerate(coef):
            if c != 0:
                hh[k] += c * par[:, 3 + n]
    return (hh * integ).sum(axis=0) * par[:, 0] / np.sqrt(2 * np.pi)


def evaluate_gauss_hermite_lsf(parameters, centers, offsets, *,
                                positive=False, normalize=False):
    """Evaluate an APOGEE Gauss-Hermite LSF, as IDL ``lsf_gh``/``apgprofile``.

    The profile at each center is a pixel-integrated Gauss-Hermite core
    with height 1 - W0 (W0 = wing fraction), H0 = 1 and the stored
    H1..Hn, plus the wing profile with height W0.  The coefficients are
    evaluated at (center + xoffset).

    Do not use ``doppler.lsf.ghlsf`` (doppler 1.0.10) for this: it divides
    the coefficients by sqrt(2*pi*n!) before calling ``gausshermitebin``,
    normalizing twice (the core comes out ~2.5x too weak against the
    wings), and its ``gausshermitebin`` drops the highest-order term.

    Parameters
    ----------
    parameters : array-like or dict
        ``LSF_GH`` parameter vector of one fiber (see
        :func:`pack_ghlsf_parameters`), or the dict from
        ``doppler.lsf.unpack_ghlsf_params``.
    centers : float or array-like, shape (ncen,)
        Pixel positions of the line centers.
    offsets : array-like, shape (noff,)
        Pixel offsets from each center at which to evaluate.
    positive : bool, optional, keyword-only
        Set negative values (from the Hermite terms) to 0.  Default False.
    normalize : bool, optional, keyword-only
        Scale each profile to sum to 1 over ``offsets``.  Default False.

    Returns
    -------
    lsf : ndarray, shape (ncen, noff), or (noff,) for one center
        The LSF values.

    Raises
    ------
    ValueError
        If ``centers`` or ``offsets`` are not finite 1-D arrays, or
        ``normalize`` is set and a profile sums to <= 0.
    """
    from doppler.lsf import unpack_ghlsf_params

    centers = np.atleast_1d(np.asarray(centers, dtype=float))
    offsets = np.asarray(offsets, dtype=float)
    if centers.ndim != 1 or offsets.ndim != 1:
        raise ValueError("centers and offsets must be one-dimensional")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(offsets)):
        raise ValueError("centers and offsets must be finite")

    params = (parameters if isinstance(parameters, dict)
              else unpack_ghlsf_params(np.asarray(parameters, dtype=float)))
    ncen, noff = len(centers), len(offsets)
    xabs = (centers[:, None] + offsets[None, :]).ravel()
    result = _gauss_hermite_points(params, centers, xabs,
                                   np.repeat(np.arange(ncen), noff))
    result = result.reshape(ncen, noff)
    if positive:
        result = np.maximum(result, 0.0)
    if normalize:
        total = np.sum(result, axis=1, keepdims=True)
        if np.any(~np.isfinite(total)) or np.any(total <= 0):
            raise ValueError("Gauss-Hermite LSF has invalid normalization")
        result = result / total
    return result[0] if len(centers) == 1 else result


def _gauss_hermite_points(params, centers, xabs, line):
    """Gauss-Hermite LSF (core plus wings) at arbitrary pixel positions.

    The core of :func:`evaluate_gauss_hermite_lsf`, for points that belong
    to lines of different extent: ``xabs[i]`` is evaluated for the line
    centered at ``centers[line[i]]``.  Every value is computed exactly as
    in the grid form, so a line fit can evaluate all its lines in one
    call (one call per line costs ~35x more, in Python overhead).

    Parameters
    ----------
    params : dict
        Unpacked LSF parameters (``doppler.lsf.unpack_ghlsf_params``).
    centers : ndarray, shape (ncen,)
        Line centers in pixels.
    xabs : ndarray, shape (npoint,)
        Pixel positions to evaluate.
    line : ndarray of int, shape (npoint,)
        Index into ``centers`` of each point.

    Returns
    -------
    ndarray, shape (npoint,)
    """
    from doppler.lsf import ghwingsbin

    ncen = len(centers)
    xcen = centers + params["Xoffset"]
    horder = int(params["Horder"])
    nwpar = int(params.get("nWpar", 0) or 0)
    wing = np.zeros(ncen)
    if nwpar > 0:
        wings = np.array([np.polynomial.polynomial.polyval(xcen, c)
                          for c in params["Wcoefs"]])        # [nWpar, ncen]
        wing = wings[0]
    ghcoef = np.array([np.polynomial.polynomial.polyval(xcen, c)
                       for c in params["GHcoefs"]])           # [Horder+1, ncen]
    # IDL apgprofile GHinpar: [height, center, sigma, H0=1, H1..Hn]
    inpar = np.empty((ncen, horder + 4))
    inpar[:, 0] = 1.0 - wing
    inpar[:, 1] = centers
    inpar[:, 2] = ghcoef[0]
    inpar[:, 3] = 1.0
    inpar[:, 4:] = ghcoef[1:].T
    result = _gausshermitebin(xabs, inpar[line], params["binsize"])
    if nwpar > 0:
        winpar = np.empty((ncen, nwpar + 1))
        winpar[:, 0] = wing
        winpar[:, 1] = centers
        winpar[:, 2:] = wings[1:].T
        result = result + ghwingsbin(xabs, winpar[line],
                                     params["binsize"], params["Wproftype"])
    return np.asarray(result, dtype=float)


def fit_lsf_chip(frame, *, fibers=None, threshold_sigma=10.0,
                 continuum_width=101, polynomial_order=1, nlsfpix=None):
    """Fit a Gaussian LSF to every fiber of one chip (the simple method).

    For each fiber: remove the continuum, measure the emission lines
    (:func:`measure_line_widths`) and fit their sigma as a polynomial in
    pixel (:func:`fit_sigma_model`).  Used by :func:`build_lsf` with
    ``global_fit=False`` and ``full=False``.

    Parameters
    ----------
    frame : dict
        One chip of combined spectra (:func:`combine_frames`): ``"flux"``,
        ``"err"``, ``"mask"`` of shape (nfiber, npix).
    fibers : array-like of int, optional, keyword-only
        Row indices (0-based) of the fibers to fit.  Default: all.
    threshold_sigma : float, optional, keyword-only
        Line detection threshold; see :func:`measure_line_widths`.
        Default 10.
    continuum_width : int, optional, keyword-only
        See :func:`remove_continuum`.  Default 101.
    polynomial_order : int, optional, keyword-only
        Order of the sigma polynomial.  Default 1.
    nlsfpix : int, optional, keyword-only
        Number of LSF samples per pixel in the output array.  Default:
        about 10 x the largest sigma.

    Returns
    -------
    parameters : ndarray, shape (nfiber, 5+polynomial_order)
        Gaussian parameter vector of each fiber (see
        :func:`gaussian_lsf_array`).  NaN for fibers not fit.
    arrays : ndarray of float32, shape (nlsfpix, nfiber, npix)
        The LSF of each fiber at each pixel.
    diagnostics : structured ndarray
        One row per line: fiber, center, sigma, height, flux and whether
        it was used in the fit (accepted).

    Raises
    ------
    ValueError
        If ``fibers`` has an index out of range.
    """
    clean = _sanitize_frame(frame)
    residual = remove_continuum(clean["flux"], continuum_width)
    nfiber, npix = residual.shape
    selected = np.arange(nfiber) if fibers is None else np.asarray(fibers, dtype=int)
    if np.any((selected < 0) | (selected >= nfiber)):
        raise ValueError("fibers contains an out-of-range index")
    parameters = np.full((nfiber, 5 + polynomial_order), np.nan, dtype=float)
    diagnostics = []
    for fiber in selected:
        lines = measure_line_widths(
            residual[fiber], clean["err"][fiber], clean["mask"][fiber],
            threshold_sigma=threshold_sigma)
        if len(lines) < polynomial_order + 1:
            continue
        coefficient, used, xoffset = fit_sigma_model(
            lines, npix=npix, order=polynomial_order)
        parameters[fiber] = _parameter_vector(coefficient, xoffset)
        for line, accepted in zip(lines, used):
            diagnostics.append((fiber, *line, bool(accepted)))
    valid = np.flatnonzero(np.isfinite(parameters[:, 0]))
    if valid.size == 0:
        raise ValueError("No fibers had enough emission lines for an LSF fit")
    for fiber in range(nfiber):
        if not np.isfinite(parameters[fiber, 0]):
            nearest = valid[np.argmin(abs(valid - fiber))]
            parameters[fiber] = parameters[nearest]
    max_sigma = max(np.polynomial.polynomial.polyval(
        np.array([parameters[f, 1], parameters[f, 1] + npix - 1]),
        parameters[f, 4:]).max() for f in range(nfiber))
    width = nlsfpix or int(2 * np.ceil(max_sigma * 5) + 1)
    arrays = np.zeros((width, nfiber, npix), dtype=np.float32)
    for fiber in range(nfiber):
        arrays[:, fiber] = gaussian_lsf_array(
            parameters[fiber], npix, nlsfpix=width)
    dtype = [("fiber", np.int16), ("center", np.float32),
             ("sigma", np.float32), ("height", np.float32),
             ("flux", np.float32), ("accepted", bool)]
    return parameters, arrays, np.asarray(diagnostics, dtype=dtype)


def _initial_gh_coefficients(measurements, porder, wporder):
    """Return IDL-like starting coefficients for a full LSF fit."""
    gh = np.zeros(int(np.sum(porder + 1)), dtype=float)
    gh[0] = np.nanmedian(measurements[:, 1])
    wings = np.zeros(int(np.sum(wporder + 1)), dtype=float)
    if len(wporder):
        wings[0] = 0.03
    if len(wporder) > 1:
        wings[wporder[0] + 1] = 3.5
    return gh, wings


def _shared_parameter_bounds(porder, wporder, xscale):
    """Construct conservative bounds for GH and wing polynomials."""
    lower, upper = [], []
    for parameter, order in enumerate(porder):
        for degree in range(order + 1):
            scale = max(float(xscale) ** degree, 1.0)
            if parameter == 0 and degree == 0:
                lo, hi = 0.3, 8.0
            elif parameter == 0:
                lo, hi = -8.0 / scale, 8.0 / scale
            else:
                lo, hi = -1.0 / scale, 1.0 / scale
            lower.append(lo)
            upper.append(hi)
    for parameter, order in enumerate(wporder):
        for degree in range(order + 1):
            scale = max(float(xscale) ** degree, 1.0)
            if parameter == 0 and degree == 0:
                lo, hi = 0.0, 0.5
            elif parameter == 1 and degree == 0:
                lo, hi = 1.5, 20.0
            elif parameter == 0:
                lo, hi = -0.5 / scale, 0.5 / scale
            else:
                lo, hi = -20.0 / scale, 20.0 / scale
            lower.append(lo)
            upper.append(hi)
    return np.asarray(lower), np.asarray(upper)


def _fit_gh_fiber(residual, error, mask, *, porder, wporder,
                  wproftype, binsize, xoffset, threshold_sigma,
                  nsigfit, max_nfev, initial_shared=None):
    """Simultaneously fit emission lines and one fiber's full LSF."""
    from doppler.lsf import unpack_ghlsf_params

    measurements = measure_line_widths(
        residual, error, mask, threshold_sigma=threshold_sigma)
    minimum_lines = max(2, len(porder))
    if len(measurements) < minimum_lines:
        raise ValueError("not enough emission lines for Gauss-Hermite fit")

    segments = []
    for line in measurements:
        center, sigma = line[:2]
        half_width = max(4, int(np.ceil(float(nsigfit) * sigma)))
        lo = max(0, int(np.floor(center)) - half_width)
        hi = min(len(residual), int(np.floor(center)) + half_width + 1)
        pixel = np.arange(lo, hi, dtype=float)
        good = (
            np.isfinite(residual[lo:hi])
            & np.isfinite(error[lo:hi])
            & (error[lo:hi] > 0)
            & (error[lo:hi] < BADERR)
            & (np.asarray(mask[lo:hi]) == 0)
        )
        if np.count_nonzero(good) >= 5:
            segments.append((
                line,
                pixel[good],
                residual[lo:hi][good],
                error[lo:hi][good],
            ))
    if len(segments) < minimum_lines:
        raise ValueError("not enough uncontaminated lines for Gauss-Hermite fit")

    measurements = np.asarray([segment[0] for segment in segments])
    nlines = len(segments)
    gh0, wing0 = _initial_gh_coefficients(
        measurements, porder, wporder)
    if initial_shared is not None:
        initial_shared = np.asarray(initial_shared, dtype=float)
        if initial_shared.size == gh0.size + wing0.size:
            gh0 = initial_shared[:gh0.size].copy()
            wing0 = initial_shared[gh0.size:].copy()
    line0 = np.empty(3 * nlines, dtype=float)
    line_lower = np.empty_like(line0)
    line_upper = np.empty_like(line0)
    for index, segment in enumerate(segments):
        measurement, _, _, segment_error = segment
        center, _, _, flux = measurement
        noise = max(float(np.nanmedian(segment_error)), np.finfo(float).eps)
        line0[3 * index:3 * index + 3] = [
            max(float(flux), noise), float(center), 0.0]
        line_lower[3 * index:3 * index + 3] = [
            0.0, center - 1.5, -5.0 * noise]
        line_upper[3 * index:3 * index + 3] = [
            np.inf, center + 1.5, 5.0 * noise]

    # All segments as one set of points, so each residual evaluation is a
    # single call of the LSF (line[i] = segment of point i).
    seg_pixel = np.concatenate([segment[1] for segment in segments])
    seg_observed = np.concatenate([segment[2] for segment in segments])
    seg_error = np.concatenate([segment[3] for segment in segments])
    seg_line = np.repeat(np.arange(nlines),
                         [len(segment[1]) for segment in segments])
    seg_start = np.concatenate(([0], np.cumsum(
        [len(segment[1]) for segment in segments])[:-1]))

    xscale = max(abs(xoffset), abs(len(residual) - 1 + xoffset), 1.0)
    shared_lower, shared_upper = _shared_parameter_bounds(
        porder, wporder, xscale)
    initial = np.concatenate((line0, gh0, wing0))
    lower = np.concatenate((line_lower, shared_lower))
    upper = np.concatenate((line_upper, shared_upper))
    ngh = len(gh0)

    def residual_function(values):
        """Normalized residuals of all line segments for one parameter vector
        (line areas, centres and backgrounds, then the Gauss-Hermite and
        wing coefficients).
        """
        gh = values[3 * nlines:3 * nlines + ngh]
        wings = values[3 * nlines + ngh:]
        packed = pack_ghlsf_parameters(
            binsize, xoffset, porder, gh, wproftype=wproftype,
            wporder=wporder, wcoefs=wings)
        lines3 = values[:3 * nlines].reshape(nlines, 3)
        area, center, background = lines3[:, 0], lines3[:, 1], lines3[:, 2]
        point_center = center[seg_line]
        # Same arithmetic as evaluating each line on (pixel - center).
        xabs = point_center + (seg_pixel - point_center)
        if not np.all(np.isfinite(xabs)):
            return np.full(len(seg_pixel), 1.0e6)
        profile = _gauss_hermite_points(
            unpack_ghlsf_params(packed), center, xabs, seg_line)
        invalid = ~np.isfinite(profile) | (profile < 0)
        output = (seg_observed - (area[seg_line] * profile
                                  + background[seg_line])) / seg_error
        bad_line = np.logical_or.reduceat(invalid, seg_start)
        output[bad_line[seg_line]] = 1.0e6
        return output

    result = least_squares(
        residual_function, initial, bounds=(lower, upper),
        loss="soft_l1", f_scale=2.0, max_nfev=int(max_nfev),
        x_scale="jac")
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError(
            "Gauss-Hermite optimization failed: " + result.message)

    gh = result.x[3 * nlines:3 * nlines + ngh]
    wings = result.x[3 * nlines + ngh:]
    packed = pack_ghlsf_parameters(
        binsize, xoffset, porder, gh, wproftype=wproftype,
        wporder=wporder, wcoefs=wings)
    return packed, measurements, result


def fit_gauss_hermite_chip(
        frame, *, fibers=None, threshold_sigma=10.0,
        continuum_width=101, porder=(1, 1, 1, 1, 1, 0),
        wporder=(0, 0), wproftype=1, binsize=1.0, nsigfit=8.0,
        nlsfpix=None, max_nfev=2000):
    """Fit a Gauss-Hermite LSF with wings to every fiber of one chip.

    Python version of the per-chip IDL ``aplsf.pro`` fit.  Used by
    :func:`build_lsf` with ``global_fit=False`` and ``full=True``.  For
    each fiber, the emission lines are found (:func:`measure_line_widths`)
    and then all lines are fit together (``scipy.optimize.least_squares``)
    with their own heights and centers and one shared LSF whose
    Gauss-Hermite and wing parameters are polynomials in pixel.  Each fit
    starts from the previous fiber's solution.  Fibers with too few lines
    take the parameters of the nearest fitted fiber, and a fiber whose
    LSF at the middle pixel differs from its neighbor's by more than 0.03
    is replaced by its neighbor's.

    Parameters
    ----------
    frame : dict
        One chip of combined spectra (:func:`combine_frames`): ``"flux"``,
        ``"err"``, ``"mask"`` of shape (nfiber, npix).
    fibers : array-like of int, optional, keyword-only
        Row indices (0-based) of the fibers to fit.  Default: all.
    threshold_sigma : float, optional, keyword-only
        Line detection threshold.  Default 10.
    continuum_width : int, optional, keyword-only
        See :func:`remove_continuum`.  Default 101.
    porder : sequence of int, optional, keyword-only
        Polynomial order of each Gauss-Hermite term (sigma, H1, ...).
        Default (1, 1, 1, 1, 1, 0): linear sigma and H1-H4, constant H5.
    wporder : sequence of 2 int, optional, keyword-only
        Polynomial orders of the wing fraction and wing width.
        Default (0, 0).
    wproftype : int, optional, keyword-only
        Wing profile type, 1-5 (see :func:`pack_ghlsf_parameters`).
        Default 1.
    binsize : float, optional, keyword-only
        Pixel bin size.  Default 1.
    nsigfit : float, optional, keyword-only
        Half-width of each line's fitting window, in units of its sigma.
        Default 8.
    nlsfpix : int, optional, keyword-only
        Number of LSF samples per pixel in the output array.  Default:
        about 10 x the largest sigma.
    max_nfev : int, optional, keyword-only
        Maximum function evaluations per fiber fit.  Default 2000.

    Returns
    -------
    parameters : ndarray, shape (nfiber, nparam)
        ``LSF_GH`` vector of each fiber (:func:`pack_ghlsf_parameters`).
    arrays : ndarray of float32, shape (nlsfpix, nfiber, npix)
        The LSF of each fiber at each pixel, positive and normalized.
    diagnostics : structured ndarray
        One row per line: fiber, center, sigma, height, flux and whether
        the fiber's fit converged (accepted).

    Raises
    ------
    ValueError
        If an option is invalid, or no fiber has enough lines.
    """
    from doppler.lsf import unpack_ghlsf_params

    clean = _sanitize_frame(frame)
    residual = remove_continuum(clean["flux"], continuum_width)
    nfiber, npix = residual.shape
    selected = (
        np.arange(nfiber) if fibers is None
        else np.asarray(fibers, dtype=int))
    if np.any((selected < 0) | (selected >= nfiber)):
        raise ValueError("fibers contains an out-of-range index")
    raw_porder = np.asarray(porder)
    raw_wporder = np.asarray(wporder)
    if (raw_porder.ndim != 1 or raw_porder.size == 0 or
            np.any(raw_porder < 0) or
            np.any(raw_porder != raw_porder.astype(int))):
        raise ValueError("porder must contain nonnegative integers")
    if (raw_wporder.ndim != 1 or np.any(raw_wporder < 0) or
            np.any(raw_wporder != raw_wporder.astype(int))):
        raise ValueError("wporder must contain nonnegative integers")
    porder = raw_porder.astype(int)
    wporder = raw_wporder.astype(int)
    if wporder.size != 2:
        raise ValueError(
            "the supported wing profiles require two wing parameters")
    if int(wproftype) != wproftype or not 1 <= int(wproftype) <= 5:
        raise ValueError("wproftype must be an integer from 1 through 5")
    if not np.isfinite(binsize) or binsize <= 0:
        raise ValueError("binsize must be positive and finite")
    if not np.isfinite(nsigfit) or nsigfit <= 0:
        raise ValueError("nsigfit must be positive and finite")
    if int(max_nfev) != max_nfev or int(max_nfev) <= 0:
        raise ValueError("max_nfev must be a positive integer")

    xoffset = -(npix - 1) / 2.0
    fitted = {}
    diagnostics = []
    previous_shared = None
    for fiber in selected:
        try:
            parameters, lines, result = _fit_gh_fiber(
                residual[fiber], clean["err"][fiber],
                clean["mask"][fiber], porder=porder,
                wporder=wporder, wproftype=int(wproftype),
                binsize=float(binsize), xoffset=xoffset,
                threshold_sigma=threshold_sigma, nsigfit=nsigfit,
                max_nfev=max_nfev, initial_shared=previous_shared)
        except ValueError:
            continue
        fitted[int(fiber)] = parameters
        nline_parameters = 3 * len(lines)
        previous_shared = result.x[nline_parameters:].copy()
        accepted = bool(result.success)
        diagnostics.extend([
            (fiber, *line, accepted) for line in lines
        ])
    if not fitted:
        raise ValueError(
            "No fibers had enough emission lines for a Gauss-Hermite fit")

    valid = np.array(sorted(fitted), dtype=int)
    template = fitted[int(valid[0])]
    parameters = np.empty((nfiber, len(template)), dtype=float)
    for fiber in range(nfiber):
        nearest = int(valid[np.argmin(np.abs(valid - fiber))])
        parameters[fiber] = fitted[nearest]

    if nlsfpix is None:
        maximum_sigma = 0.0
        pixels = np.array([0.0, float(npix - 1)])
        for row in parameters:
            unpacked = unpack_ghlsf_params(row)
            sigma = np.polynomial.polynomial.polyval(
                pixels + unpacked["Xoffset"],
                unpacked["GHcoefs"][0])
            maximum_sigma = max(maximum_sigma, float(np.nanmax(sigma)))
        nlsfpix = int(2 * np.ceil(5.0 * maximum_sigma) + 1)
    nlsfpix = max(3, int(nlsfpix) | 1)
    offsets = np.arange(nlsfpix, dtype=float) - nlsfpix // 2
    centers = np.arange(npix, dtype=float)
    arrays = np.empty((nlsfpix, nfiber, npix), dtype=np.float32)
    for fiber in range(nfiber):
        profile = evaluate_gauss_hermite_lsf(
            parameters[fiber], centers, offsets,
            positive=True, normalize=True)
        arrays[:, fiber] = profile.T.astype(np.float32)
        if fiber > 0:
            difference = np.max(np.abs(
                arrays[:, fiber, npix // 2]
                - arrays[:, fiber - 1, npix // 2]))
            if difference > 0.03:
                parameters[fiber] = parameters[fiber - 1]
                arrays[:, fiber] = arrays[:, fiber - 1]

    dtype = [("fiber", np.int16), ("center", np.float32),
             ("sigma", np.float32), ("height", np.float32),
             ("flux", np.float32), ("accepted", bool)]
    return parameters, arrays, np.asarray(diagnostics, dtype=dtype)


def _write_chip(filename, parameters, array, header, *, apred, frameid,
                method):
    """Write one apLSF chip file through the datamodel.

    The LSF parameters (LSFPARS) are in the primary HDU, then the sampled
    LSF array (LSF ARRAY).

    Parameters
    ----------
    filename : str or Path
    parameters : numpy.ndarray
        LSF parameters, (nfiber, npar); written as float32, (npar, nfiber).
    array : numpy.ndarray
        LSF sampled at each pixel, (nwidth, nfiber, npix).
    header : astropy.io.fits.Header
        Primary header to start from (it isn't changed).
    apred : str, keyword-only
        Reduction version (APRED card).
    frameid : int, keyword-only
        LSF exposure number (LSFID card).
    method : str, keyword-only
        LSF profile type (LSFMETH card).

    Returns
    -------
    None
    """
    from ... import datamodel as dm

    coef = parameters.T.astype(np.float32)
    primary = fits.PrimaryHDU(coef, header=header.copy())
    primary.header["EXTNAME"] = "LSFPARS"
    primary.header["LSFMETH"] = str(method)
    primary.header["APRED"] = str(apred)
    primary.header["LSFID"] = int(frameid)
    image = fits.ImageHDU(array, name="LSF ARRAY")
    dm.write_files(dm.from_hdus("LSF", [primary, image],
                                {"lsfcoef": coef, "lsfarray": array}),
                   "LSF", str(filename))


def _measure_era_wing(load, frames, arcs, nights, table, *, observatory, builder,
                      frame_files, nproc, options, calibration_ids, verbose):
    """The era's wing (:mod:`apogee_drp.utils.lsf_wing`) for :func:`build_lsf` ``wing="measure"``.

    Arc windows come from the ``arcs`` ap1Ds (in the exposures directory),
    airglow windows from every fiber of the LSF ``frames`` (``frame_files``:
    exposure -> its a, b, c files, the LSF builder's extraction) plus the SKY
    fibers of OBJECT exposures on ``nights`` (default: the arc nights), which
    are reduced and extracted in the LSF ``builder``'s work directory (no
    science products are written).
    """
    from ...utils import lsf_wing as lsfwing
    from ...utils.native_lsf import default_line_catalog
    options = dict(options or {})
    collect = {k: options.pop(k) for k in ("target_lines", "max_exposures") if k in options}

    def onedpath(num):
        path = Path(str(load.filename("1D", num=int(num), mjd=load.cmjd(int(num)))))
        if "1D-a-" not in path.name:
            path = path.with_name(path.name.replace("1D-", "1D-a-", 1))
        return str(path)

    targets = lsfwing.read_catalog(default_line_catalog(clean=True))
    neighbours = lsfwing.read_catalog(default_line_catalog(clean=False), uselsf=False)
    arcs = [int(a) for a in np.atleast_1d(arcs)]
    arc_paths = [onedpath(a) for a in arcs if Path(onedpath(a)).exists()]
    if not arc_paths:
        raise FileNotFoundError("No arc ap1D files for the wing measurement")
    arc = lsfwing.arc_windows_from_files(arc_paths)
    if nights is None:
        nights = sorted({int(load.cmjd(a)) for a in arcs})
    science = lsfwing.science_exposures(observatory, nights)
    configs = dict(science)
    ids = dict(calibration_ids)

    def extract(num):
        builder.process3d([int(num)], darkid=ids.get("darkid"), flatid=ids.get("flatid"))
        files = builder.private([int(num)], psfid=ids["psfid"], waveid=ids["waveid"],
                                skywave=True)[int(num)]
        conf = load.filename("confSummary", configid=int(configs[num]))
        return files[0], conf

    air, used = lsfwing.collect_airglow(
        [frame_files[f][0] for f in frames], science, extract, targets, neighbours, **collect)
    result = lsfwing.measure_wing(arc, air, table, nproc=nproc, **options)
    result.science_exposures = used
    if verbose:
        for c, chip in enumerate("abc"):
            print(f"LSF wing {chip}: f={result.wing[c, 0]:.4f} gamma={result.wing[c, 1]:.3f} "
                  f"({result.source[c]}; {result.narc[c]} arc, {result.nair[c]} airglow lines)"
                  + (f" [{result.warnings[c]}]" if result.warnings[c] else ""))
    return result


def build_lsf(lsfid, waveid, *, apred="daily", telescope="apo25m",
              darkid=None, flatid=None, psfid=None, fiberid=None,
              fibers=None, threshold_sigma=10.0, continuum_width=101,
              polynomial_order=1, clobber=False, full=False,
              porder=(1, 1, 1, 1, 1, 0), wporder=(0, 0),
              wproftype=1, binsize=1.0, nsigfit=8.0,
              nlsfpix=None, max_nfev=2000,
              newwave=False, plot=False, nowait=False, unlock=False,
              verbose=False, global_fit=True, native_degree=3, native_horder=6,
              line_catalog=None, on_error="record", native_min_snr=15.0,
              native_coordinate="pixel", native_degree_overrides=None,
              native_fill_missing=None, native_fill_method="local_linear",
              native_fill_neighbors=5, native_check_filled_peaks=True,
              native_sigma_options=None, fpiid=None, fpi_files=None,
              fpi_catalog=None, fpi_options=None, fpi_fallback="airglow",
              fpi_shared=False, native_nproc=1, shared_wing=False,
              wing=None, wing_arcs=None, wing_nights=None, wing_options=None):
    """Build an APOGEE LSF calibration (apLSF) from sky or lamp exposures.

    Python replacement for IDL ``mklsf.pro``.  ``makecal("lsf", lsfid)``
    and ``makecal --lsf <lsfid>`` call it with the frames and ``psfid`` of
    the lsf row in the master calibration file and the multiwave solution
    valid at that MJD (made first if missing).

    1. Processes the exposures through ap3d, ap2d and wavelength
       calibration, shifting the multiwave solution to the sky lines
       (``skywave=True``), as IDL ``mklsf`` does; always afresh, in the
       work directory ``lsf/work/<lsfid>/`` (deleted at the end).
    2. Sums the exposures for each chip (:func:`combine_frames`).
    3. Fits the LSF:

       - ``global_fit=True`` (default): for each fiber, one Gauss-Hermite
         model in native pixels across all three chips, fit to isolated
         airglow lines from the DRP catalog
         (``data/skylines/airglow.txt``) with
         :class:`~apogee_drp.utils.native_lsf.NativeLSFCalibration`.  On
         the LSF sky frame 40030031 this fits isolated airglow lines about
         as well as the IDL LSF.  Fibers that fail are filled from their
         neighbors and flagged (see ``on_error``), and a PDF of
         diagnostic plots is written.
       - ``global_fit=False``: an independent fit per chip, either a
         Gaussian (:func:`fit_lsf_chip`) or, with ``full=True``, a
         Gauss-Hermite with wings (:func:`fit_gauss_hermite_chip`).  These
         fit the airglow lines much worse and are kept for comparison.

    4. Writes one file per chip plus a fourth combined/diagnostic file.

    Nothing is built if the product exists, unless ``clobber``.

    Parameters
    ----------
    lsfid : int or array-like of int
        Exposure numbers of the sky or lamp frames (all at the same dither
        position).  The first is the LSF ID.
    waveid : int
        Wavelength (multiwave) calibration used for the wavelengths.
        Required.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid, flatid : int, optional, keyword-only
        Dark and flat calibrations used for processing.
    psfid : int, keyword-only
        PSF calibration used for extraction.  Required.
    fiberid : int, optional, keyword-only
        Ignored (kept for the IDL interface).
    fibers : array-like of int, optional, keyword-only
        Fibers to fit.  With ``global_fit`` these are fiber IDs 1-300;
        otherwise 0-based row indices.  Default: all.
    threshold_sigma, continuum_width : optional, keyword-only
        Per-chip fits only; see :func:`fit_lsf_chip`.  Defaults 10, 101.
    polynomial_order : int, optional, keyword-only
        Per-chip Gaussian fit only.  Default 1.
    clobber : bool, optional, keyword-only
        Rebuild even if it exists.
        Default False.
    full : bool, optional, keyword-only
        Per-chip fits only: use the Gauss-Hermite fit instead of the
        Gaussian.  Default False.
    porder, wporder, wproftype, binsize, nsigfit, max_nfev : optional, keyword-only
        Per-chip Gauss-Hermite fit only; see
        :func:`fit_gauss_hermite_chip`.
    nlsfpix : int, optional, keyword-only
        Number of LSF samples per pixel in the LSF ARRAY.  Default: 33
        (half-width 16) for the global fit, about 10 x the largest sigma
        for the per-chip fits.
    newwave, plot : bool, optional, keyword-only
        Ignored (kept for the IDL interface).
    nowait : bool, optional, keyword-only
        Check the lock file continuously instead of every 10 seconds
        (``waittime=0``).  It still waits for another process's lock.
        Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    global_fit : bool, optional, keyword-only
        Use the native three-chip fit (see step 3).  Default True.
    native_degree : int, optional, keyword-only
        Global fit: polynomial degree in pixel of each LSF parameter.
        Default 3.
    native_horder : int, optional, keyword-only
        Global fit: highest Hermite order.  Default 5.
    line_catalog : str, Path or Table, optional, keyword-only
        Global fit: airglow line catalog.  Default: the DRP catalog.
    on_error : {"record", "raise"}, optional, keyword-only
        Global fit: ``"record"`` notes fibers that fail and fills them;
        ``"raise"`` stops at the first failure.  Default ``"record"``.
    native_min_snr : float, optional, keyword-only
        Global fit: smallest S/N of a line to use.  Default 15.
    native_coordinate : {"pixel", "log_wavelength"}, optional, keyword-only
        Global fit: coordinate the LSF is modeled in.  Default
        ``"pixel"``.
    native_degree_overrides : dict of int to int, optional, keyword-only
        Global fit: polynomial degree for particular fiber IDs.
    native_fill_missing : bool, optional, keyword-only
        Global fit: fill failed fibers from their neighbors.  Default
        None: fill in ``"pixel"`` mode, not in ``"log_wavelength"`` mode.
    native_fill_method : str, optional, keyword-only
        Global fit: how to fill; see
        ``NativeLSFCalibration.fill_missing``.  Default
        ``"local_linear"``.
    native_fill_neighbors : int, optional, keyword-only
        Global fit: number of neighboring fibers used to fill.  Default 5.
    native_check_filled_peaks : bool, optional, keyword-only
        Global fit: check each filled fiber against its own lines and
        refine its sigma.  Default True.
    native_sigma_options : dict, optional, keyword-only
        Global fit: extra options for that check.
    fpiid : int or sequence of int, optional, keyword-only
        Global fit: FPI exposure(s) to process (with the same calibrations
        and the sky exposures' wavelengths) and add to the fit, see
        :meth:`NativeLSFCalibration.fit`.  Should be taken close in time
        to the LSF exposures, since the instrumental LSF is assumed the
        same.  Default None (airglow lines only).
    fpi_files : sequence of str, optional, keyword-only
        Global fit: three already extracted FPI ap1D-like files, instead
        of ``fpiid``.
    fpi_catalog : str, Path or Table, optional, keyword-only
        FPI fiducial wavelengths.  Default for the telescope's observatory.
    fpi_options : dict, optional, keyword-only
        Options of the joint fit (etalon line shape, peak selection).
    fpi_fallback : {"airglow", "raise"}, optional, keyword-only
        Per-fiber failure of the joint fit: fall back to airglow only
        (flagged) or raise.  Default ``"airglow"``.
    fpi_shared : bool, optional, keyword-only
        Fit one etalon width and common FPI wavelengths for all fibers.
        Needs a single FPI exposure.  Default False.
    native_nproc : int, optional, keyword-only
        Global fit: processes for the independent per-fiber fits.  Same
        result as serial.  Default 1.
    shared_wing : bool, optional, keyword-only
        Global fit: hold the wing at the measured per-chip constants and
        profile type of the LSF era (``data/lsf/shared_wing.json``; a
        Lorentzian wing is the measured 1/x^2 grating scatter), centre the profile on
        its Gaussian fit (H1 from H3 and H5) and, unless ``line_catalog``
        is given, use the clean airglow list.  Default False.  Same as
        ``wing="table"``.
    wing : {"free", "table", "measure"}, optional, keyword-only
        Global fit: how the wing is set.  ``"free"``: fitted per fiber (the
        default unless ``shared_wing``); ``"table"``: as ``shared_wing``;
        ``"measure"``: measured for this era from its arcs (``wing_arcs``)
        and airglow (the LSF frames plus SKY fibers of science exposures on
        ``wing_nights``) by :mod:`apogee_drp.utils.lsf_wing`, falling
        back per chip to the table, then held fixed as with ``"table"``.
        The result is written to the apLSF headers (``WINGF_A`` ...) and a
        ``WING`` extension.
    wing_arcs : sequence of int, optional, keyword-only
        ``wing="measure"``: the era's arc exposures (the multiwave frames),
        already extracted to ap1D.
    wing_nights : sequence of int, optional, keyword-only
        ``wing="measure"``: nights whose OBJECT exposures supply sky fibers.
        Default: the nights of ``wing_arcs``.
    wing_options : dict, optional, keyword-only
        ``wing="measure"``: options for
        :func:`apogee_drp.utils.lsf_wing.collect_airglow`
        (``target_lines``, ``max_exposures``) and
        :func:`~apogee_drp.utils.lsf_wing.measure_wing`.

    Returns
    -------
    calibration : NativeLSFCalibration or None
        With ``global_fit``, the fitted calibration (per-fiber models,
        status and provenance).  None for the per-chip fits or if the
        product already existed.

    Raises
    ------
    ValueError
        If ``lsfid`` is empty, or ``psfid`` or ``waveid`` is missing.
    RuntimeError
        If the ap1D files have no wavelengths or not all products were
        written.
    NotImplementedError
        If the exposures are at different dither positions.

    Notes
    -----
    Writes in ``cal/<instrument>/lsf/``:

    ``<p>LSF-<chip>-<id>.fits``
        Per chip.  Primary HDU (EXTNAME = LSFPARS): the LSF_GH parameters,
        numpy shape (nparam, 300), i.e. [300, nparam] in IDL.
        ``LSF ARRAY``: the LSF of every fiber at every pixel, shape
        (nlsfpix, 300, 2048).
    ``<p>LSF-<id>-diagnostics.fits``
        The global model (global fit) or the line tables per chip
        (per-chip fits), and with the global fit a ``.pdf`` of
        diagnostic plots next to it.

    Warns
    -----
    UserWarning
        Global fit: if more than half of the fibers could not be fitted and
        are estimated from neighbors.

    Examples
    --------
    >>> from apogee_drp.apred.cal.lsf import build_lsf
    >>> cal = build_lsf([40030031], 39990000, psfid=40030035,   # doctest: +SKIP
    ...                 darkid=15640003, flatid=2410013)
    >>> cal.filled_fibers      # fibers estimated from their neighbors   # doctest: +SKIP
    """
    del fiberid, newwave, plot  # retained for API compatibility
    if (fpiid is not None or fpi_files is not None) and not global_fit:
        raise ValueError("FPI combination requires global native LSF fitting")
    if fpiid is not None and fpi_files is not None:
        raise ValueError("Supply fpiid or fpi_files, not both")
    if fpi_shared and fpiid is not None and len(np.atleast_1d(fpiid)) != 1:
        raise ValueError(
            "Shared source fitting requires one FPI exposure; do not average drifting resonances"
        )
    if wing is None:
        wing = "table" if shared_wing else "free"
    if wing not in ("free", "table", "measure"):
        raise ValueError(f"wing must be 'free', 'table' or 'measure', not {wing!r}")
    if wing != "free" and not global_fit:
        raise ValueError("A fixed or measured wing requires the global native LSF fit")
    if wing == "measure" and not wing_arcs:
        raise ValueError("wing='measure' needs the era's arc exposures (wing_arcs)")
    frames = [int(value) for value in np.atleast_1d(lsfid)]
    if not frames:
        raise ValueError("lsfid must contain at least one exposure")
    if psfid is None or int(psfid) <= 0:
        raise ValueError("psfid is required")
    if waveid is None:
        raise ValueError("waveid is required")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(
        load, "lsf", frames[0], clobber=clobber, unlock=unlock,
        waittime=(0 if nowait else 10), verbose=verbose,
    ) as (build, outputs):
        if not build:
            return
        if len(outputs) != len(CHIPS) + 1:
            raise RuntimeError(
                f"LSF product {frames[0]} resolved to {len(outputs)} files; "
                f"expected {len(CHIPS) + 1}")
        # 1. Reduce the exposures to 1D, with the wavelengths shifted onto
        #  the sky lines (skywave), and the FPI exposure if one is given
        from .extraction import BuilderSpectra, read_spectrum
        # 3D afresh, and the extraction with wavelengths (the sky-line shift
        # for the arcs), which the 2d step's ap1X does not have: all in
        # lsf/work/<lsfid>/, removed at the end
        with BuilderSpectra(load, "lsf", frames[0], unlock=unlock,
                            verbose=verbose) as builder:
            builder.process3d(frames, darkid=darkid, flatid=flatid)
            lsf_files = builder.private(frames, psfid=int(psfid), waveid=waveid, skywave=True)

            fpi_frames = None
            fpi_spectra = None
            if fpiid is not None:
                fpi_frames = [int(value) for value in np.atleast_1d(fpiid)]
                if not fpi_frames:
                    raise ValueError("No FPI exposure IDs supplied")
                builder.process3d(fpi_frames, darkid=darkid, flatid=flatid)
                fpi_files_ = builder.private(fpi_frames, psfid=int(psfid), waveid=waveid,
                                             skywave=False)
                fpi_spectra = [read_spectrum(fpi_files_[frame]) for frame in fpi_frames]
            spectra = [read_spectrum(lsf_files[frame]) for frame in frames]
            # 3a. The default: one fit per fiber across all three chips.  The
            #  summed spectra of each chip are written to temporary ap1D files,
            #  the input format of NativeLSFCalibration.
            if global_fit:
                from tempfile import TemporaryDirectory
                from ...utils.native_lsf import NativeLSFCalibration
                # Same exposure preparation and same-dither summation as the
                # per-chip builder, but all three chips are fit jointly per fiber.
                with TemporaryDirectory(prefix="apogee-native-lsf-") as temporary:
                    inputs = []
                    # Wavelengths of the first exposure's ap1D: the multiwave
                    # solution shifted to the sky lines (process(..., skywave=True)),
                    # as IDL mklsf uses.

                    def _fiber_pixel(array):
                        # [fiber, pixel], whichever way the loader returns it
                        array = np.asarray(array)
                        return array.T if array.shape[0] != 300 else array
                    for chip in CHIPS:
                        wavefile = lsf_files[frames[0]][CHIPS.index(chip)]
                        combined = combine_frames([
                            dict(header=sp[chip]["header"],
                                 flux=_fiber_pixel(sp[chip]["flux"]),
                                 err=_fiber_pixel(sp[chip]["err"]),
                                 mask=_fiber_pixel(sp[chip]["mask"]))
                            for sp in spectra])
                        with fits.open(wavefile) as hdul:
                            if len(hdul) < 6:
                                raise RuntimeError(f"{wavefile} has no wavelengths "
                                                   "(sky-line correction failed?)")
                            wavelength = np.array(hdul[4].data, float)
                            wavecoeff = np.array(hdul[5].data, float)
                        if wavelength.shape[0] != 300 and wavelength.shape[1] == 300:
                            wavelength = wavelength.T
                        if wavelength.shape != combined["flux"].shape:
                            raise ValueError("Wave calibration does not match the extraction")
                        path = Path(temporary) / f"ap1D-{chip}.fits"
                        head = combined["header"].copy()
                        head["APRED"] = str(apred)
                        head["LSFID"] = frames[0]
                        fits.HDUList([
                            fits.PrimaryHDU(header=head),
                            fits.ImageHDU(combined["flux"]), fits.ImageHDU(combined["err"]),
                            fits.ImageHDU(combined["mask"]), fits.ImageHDU(wavelength),
                            fits.ImageHDU(wavecoeff)]).writeto(path)
                        inputs.append(path)
                    fpi_inputs = fpi_files
                    if fpi_spectra is not None:
                        fpi_inputs = []
                        for chip, reference_file in zip(CHIPS, inputs):
                            combined = combine_frames(
                                [
                                    dict(
                                        header=sp[chip]["header"],
                                        flux=_fiber_pixel(sp[chip]["flux"]),
                                        err=_fiber_pixel(sp[chip]["err"]),
                                        mask=_fiber_pixel(sp[chip]["mask"]),
                                    )
                                    for sp in fpi_spectra
                                ]
                            )
                            with fits.open(reference_file) as reference:
                                hdus = fits.HDUList(
                                    [
                                        fits.PrimaryHDU(header=combined["header"]),
                                        fits.ImageHDU(combined["flux"]),
                                        fits.ImageHDU(combined["err"]),
                                        fits.ImageHDU(combined["mask"]),
                                        fits.ImageHDU(reference[4].data.copy()),
                                        fits.ImageHDU(reference[5].data.copy()),
                                    ]
                                )
                            path = Path(temporary) / f"fpi-ap1D-{chip}.fits"
                            hdus.writeto(path)
                            fpi_inputs.append(path)
                    joint_options = dict(fpi_options or {})
                    joint_options.setdefault(
                        "observatory", "lco" if telescope.startswith("lco") else "apo"
                    )
                    # (optional) The LSF wing: the era table, or measured
                    wing_result = None
                    fallback_catalog = None
                    if wing != "free":
                        from ...utils.native_lsf import default_line_catalog, shared_wing as wing_of
                        table_wing, wing_type = wing_of(
                            joint_options["observatory"], load.cmjd(frames[0]),
                            with_type=True)
                        if wing == "measure":
                            wing_result = _measure_era_wing(
                                load, frames, wing_arcs, wing_nights, table_wing,
                                observatory=joint_options["observatory"],
                                builder=builder, frame_files=lsf_files,
                                nproc=native_nproc,
                                options=wing_options,
                                calibration_ids=dict(
                                    darkid=darkid, flatid=flatid, psfid=int(psfid),
                                    waveid=waveid),
                                verbose=verbose)
                            table_wing, wing_type = wing_result.wing, 2
                        joint_options.setdefault("fixed_wing", table_wing)
                        joint_options.setdefault("wing_type", wing_type)
                        joint_options.setdefault("centred", True)
                        if line_catalog is None:
                            # Clean list (no blends) for the fixed wing; the full
                            # list where it leaves too few lines (single sky frames).
                            line_catalog = default_line_catalog(clean=True)
                            fallback_catalog = default_line_catalog(clean=False)
                    # Fit, and write apLSF-<chip>-<id> and the diagnostics file
                    calibration = NativeLSFCalibration.fit(
                        inputs, fibers=fibers, degree=native_degree,
                        horder=native_horder, line_catalog=line_catalog,
                        fallback_catalog=fallback_catalog,
                        min_snr=native_min_snr, on_error=on_error,
                        coordinate=native_coordinate,
                        degree_overrides=native_degree_overrides,
                        fill_missing=native_fill_missing,
                        fill_method=native_fill_method,
                        fill_neighbors=native_fill_neighbors,
                        check_filled_peaks=native_check_filled_peaks,
                        sigma_options=native_sigma_options,
                        fpi_files=fpi_inputs, fpi_catalog=fpi_catalog,
                        fpi_options=joint_options, fpi_fallback=fpi_fallback,
                        fpi_shared=fpi_shared, nproc=native_nproc)
                    # Too few lines (airglow only at LCO) leaves most fibers estimated
                    # from a few neighbors; the file is written, so say so.
                    filled = len(calibration.filled_fibers)
                    nfibers = 300 if fibers is None else len(fibers)
                    if filled > nfibers / 2:
                        warnings.warn(
                            f"LSF {lsfid}: only {nfibers - filled} of {nfibers} fibers were fitted; "
                            f"the other {filled} are estimated from neighbors."
                            + ("  Add an FPI exposure (makecal --lsffpi)." if fpi_inputs is None else ""))
                    calibration.provenance.update(
                        exposures=frames, waveid=str(waveid), apred=apred,
                        telescope=telescope, fpi_exposures=fpi_frames)
                    if wing_result is not None:
                        calibration.provenance.update(wing=wing_result.summary())
                    calibration.write(
                        inputs, outputs[:3], global_output=outputs[3],
                        overwrite=True,
                        halfwidth=16 if nlsfpix is None else int(nlsfpix) // 2,
                        **({} if wing_result is None else dict(
                            header_cards=wing_result.header_cards(),
                            extra_hdus=[wing_result.hdu()])))
                if not load.product_exists("lsf", frames[0]):
                    raise RuntimeError("Native LSF did not create all registered products")
                if native_coordinate == "pixel":
                    calibration.plot_diagnostics(
                        Path(outputs[3]).with_suffix(".pdf"))
                return calibration
            # 3b. The per-chip fits (global_fit=False)
            all_diagnostics = []
            for chip, output in zip(CHIPS, outputs[:3]):
                # ApLoad uses [pixel, fiber], while the LSF fitter uses
                # [fiber, pixel].
                chip_frames = [
                    {
                        "header": spectrum[chip]["header"],
                        "flux": spectrum[chip]["flux"].T,
                        "err": spectrum[chip]["err"].T,
                        "mask": spectrum[chip]["mask"].T,
                    }
                    for spectrum in spectra
                ]
                combined = combine_frames(chip_frames)
                if full:
                    parameters, array, diagnostics = fit_gauss_hermite_chip(
                        combined, fibers=fibers,
                        threshold_sigma=threshold_sigma,
                        continuum_width=continuum_width,
                        porder=porder, wporder=wporder,
                        wproftype=wproftype, binsize=binsize,
                        nsigfit=nsigfit, nlsfpix=nlsfpix,
                        max_nfev=max_nfev)
                    method = "GAUSS-HERMITE"
                else:
                    parameters, array, diagnostics = fit_lsf_chip(
                        combined, fibers=fibers,
                        threshold_sigma=threshold_sigma,
                        continuum_width=continuum_width,
                        polynomial_order=polynomial_order,
                        nlsfpix=nlsfpix)
                    method = "GAUSSIAN"
                _write_chip(output, parameters, array, combined["header"],
                            apred=apred, frameid=frames[0], method=method)
                if len(diagnostics):
                    table = Table(diagnostics)
                    table["chip"] = np.full(len(table), chip)
                    all_diagnostics.append(table)
            diagnostic_hdus = [fits.PrimaryHDU()]
            for table in all_diagnostics:
                diagnostic_hdus.append(fits.table_to_hdu(table))
                diagnostic_hdus[-1].header["EXTNAME"] = f"LINES-{table['chip'][0]}"
            fits.HDUList(diagnostic_hdus).writeto(outputs[3], overwrite=True)
            if not load.product_exists("lsf", frames[0]):
                raise RuntimeError(
                    f"LSF {frames[0]} did not create all registered files")
