"""Telluric absorption correction of visit exposures (IDL ``aptelluric.pro``).

The atmosphere's absorption is modeled as the product of three species,
CH4, CO2 and H2O, each a model transmission T_s raised to a free
strength: T = prod_s (1 + a_s (T_s - 1)).  The strengths a_s are fit to
the hot telluric standard stars of the plate, modeled across the focal
plane, and every star is divided by the resulting T.

The model spectra come from the apTelluric calibration files
(:func:`load_preconvolved_telluric`), already convolved with the LSF of
each fiber.  The main entry point is :func:`telluric_correct_frame`; the
other functions are its steps.  Model arrays have the species on the
last-but-one axis (CH4, CO2, H2O) and, optionally, several models per
species (e.g. different water columns) on the last axis.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from ...utils import numerics
from ...utils.bitmask import PixelBitMask

from ... import datamodel as dm
from ...datamodel.frame import Frame

SPECIES = ("CH4", "CO2", "H2O")
TELLURIC_BIT = int(PixelBitMask().getval("SIG_TELLURIC"))
# IDL badmask(): the pixel-mask bits that mark a pixel as bad.
BAD_BITS = int(PixelBitMask().badval())


def _spatial_basis(x: Any, y: Any, npars: int) -> np.ndarray:
    """Return ``FUNC_POLY2D`` terms for the orders used by APTELLURIC."""

    x, y = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    if npars == 1:
        terms = (np.ones_like(x),)
    elif npars == 3:
        terms = (np.ones_like(x), x, y)
    elif npars == 6:
        terms = (np.ones_like(x), x, x**2, x * y, y, y**2)
    else:
        raise ValueError("APTELLURIC spatial fits require 1, 3, or 6 terms")
    return np.stack(terms, axis=-1)


@dataclass
class TelluricStarFit:
    """Fit of the telluric model to one standard star (:func:`fit_telluric_star`).

    Attributes
    ----------
    fiber : int
        Detector row.
    scale : ndarray, shape (3,)
        Fitted strengths of CH4, CO2, H2O.
    snr : float
        Median S/N of the star.
    rchisq : float
        Mean squared normalized residual of the fit.
    status : int
        1 if fit, 0 if not (fewer than 10 good pixels or S/N < 10).
    best_model : ndarray of int, shape (3,)
        Index of the model chosen for each species (-1 if not fit).
    continuum : ndarray
        Fitted stellar continuum.
    transmission : ndarray
        Fitted telluric transmission.
    """
    fiber: int
    scale: np.ndarray
    snr: float
    rchisq: float
    status: int
    best_model: np.ndarray
    continuum: np.ndarray
    transmission: np.ndarray


@dataclass
class TelluricSpatialFit:
    """Fit of one species' strength across the focal plane (:func:`fit_spatial_scales`).

    Attributes
    ----------
    species : str
        ``"CH4"``, ``"CO2"`` or ``"H2O"``.
    coefficients : ndarray
        Polynomial in (zeta, eta): 1 term (constant), 3 (linear) or 6
        (quadratic).  Written to the headers as TLPR<species>_<n>.
    errors : ndarray
        Errors as IDL gives them: [scatter, 0, 0, ...] (TLER cards).
    scatter : float
        MAD of the residuals of the stars kept.
    npoints : int
        Number of stars before rejection.
    status : int
        Fit status.
    """
    species: str
    coefficients: np.ndarray
    errors: np.ndarray
    scatter: float
    npoints: int
    status: int


@dataclass
class TelluricCorrection:
    """Result of :func:`apply_telluric_correction` for one fiber.

    Attributes
    ----------
    flux, error : ndarray
        Corrected flux and its error (three chips joined).
    transmission, transmission_error : ndarray
        Telluric transmission divided out, and its error.
    scale, scale_error : ndarray, shape (3,)
        Species strengths at the fiber's position, and their errors.
    """
    flux: np.ndarray
    error: np.ndarray
    transmission: np.ndarray
    transmission_error: np.ndarray
    scale: np.ndarray
    scale_error: np.ndarray


@dataclass
class TelluricFrameResult:
    """Result of :func:`telluric_correct_frame`.

    Attributes
    ----------
    frame : Frame
        Corrected exposure, with ``telluric`` and ``telluricerr`` arrays.
    tellstar : dict
        Summary for the apTellstar file and the apCframe TELLURIC table:
        ``scale``, ``fitscale``, ``rchisq``, ``status``, ``zeta``, ``eta``,
        ``mag`` per fiber row; ``sig``, ``nfit``, ``bestmod`` and
        ``fitpars`` (3, 6) per species.
    star_fits : list of TelluricStarFit
        Fits of the standards.
    spatial_fits : list of TelluricSpatialFit
        One per species.
    """
    frame: Frame
    tellstar: dict[str, Any]
    star_fits: list[TelluricStarFit]
    spatial_fits: list[TelluricSpatialFit]


def telluric_transmission(
    models: Any, scales: Any, *, form: str = "linear"
) -> np.ndarray:
    """Telluric transmission for given species strengths.

    ``form="linear"`` (IDL ``fit_telluric``): T = prod_s (1 + scale_s *
    (model_s - 1)).  ``form="power"``: T = prod_s model_s ** scale_s, i.e.
    the strength scales the optical depth, so saturated lines keep their
    shape.  Either way a strength of 1 gives the model as is and 0 no
    absorption.

    Parameters
    ----------
    models : array-like, shape (..., 3)
        Transmission of CH4, CO2 and H2O (last axis).
    scales : array-like, shape (..., 3)
        Strengths, broadcast against ``models``.
    form : {"linear", "power"}, optional, keyword-only
        How a strength scales the model.  Default ``"linear"``.

    Returns
    -------
    transmission : ndarray
        Shape of ``models`` without the last axis.

    Raises
    ------
    ValueError
        If the last axis is not 3, or ``form`` is unknown.

    Examples
    --------
    >>> telluric_transmission([[0.9, 0.8, 0.5]], [1.0, 1.0, 1.0])
    array([0.36])
    >>> telluric_transmission([[0.9, 0.8, 0.5]], [1.0, 1.0, 0.5])
    array([0.54])
    >>> telluric_transmission([[0.9, 0.8, 0.25]], [1.0, 1.0, 0.5], form="power")
    array([0.36])
    """

    models = np.asarray(models, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    if models.shape[-1] != 3 or scales.shape[-1] != 3:
        raise ValueError("models and scales must contain CH4, CO2, and H2O")
    if form == "linear":
        return np.prod(1.0 + scales * (models - 1.0), axis=-1)
    if form == "power":
        return np.prod(np.clip(models, 1e-6, None) ** scales, axis=-1)
    raise ValueError(f"unknown transmission form {form!r}")


def _transmission_derivatives(
    models: np.ndarray, scales: np.ndarray, form: str
) -> np.ndarray:
    """dT/dscale_s for each species, shape (npix, 3)."""
    if form == "power":
        transmission = telluric_transmission(models, scales, form="power")
        return transmission[:, None] * np.log(np.clip(models, 1e-6, None))
    derivatives = np.empty(models.shape)
    for species in range(3):
        others = [item for item in range(3) if item != species]
        derivatives[:, species] = (models[:, species] - 1) * np.prod(
            1 + scales[others] * (models[:, others] - 1), axis=1
        )
    return derivatives




def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    """Running median of odd width (at most the array length)."""
    width = max(1, min(int(width), values.size))
    if width % 2 == 0:
        width = width - 1 if width == values.size else width + 1
    return median_filter(values, size=width, mode="nearest")


def _check_telluric_correction(
    spectrum: np.ndarray, model: np.ndarray
) -> tuple[float, float]:
    """IDL ``CHECK_TELLURIC_CORRECTION_FUNC`` for one species model.

    The normalized spectrum is divided by 1 + s (model - 1) for 100
    strengths s from 0.1 to 10; the standard deviation of the result is
    interpolated by IDL's tension spline (:func:`~apogee_drp.utils.numerics.spline`)
    onto 1000 strengths and its minimum taken.

    Parameters
    ----------
    spectrum, model : ndarray
        Normalized spectrum and model transmission at the species' pixels.

    Returns
    -------
    scale, std : float
        Strength at the minimum and the minimum standard deviation.
    """
    scales = np.linspace(0.1, 10.0, 100)
    transmission = 1 + scales[:, None] * (model[None, :] - 1)
    corrected = spectrum[None, :] / np.maximum(transmission, 0.01)
    std = np.std(corrected, axis=1, ddof=1)
    fine = np.linspace(0.1, 10.0, 1000)
    # IDL SPLINE (tension 1): it decides near-ties between models.
    fine_std = numerics.spline(scales, std, fine)
    index = int(np.argmin(fine_std))
    return float(fine[index]), float(fine_std[index])


def select_telluric_models(
    flux: Any,
    models: Any,
    *,
    good: Any | None = None,
    sky_lines: Any | None = None,
    max_iterations: int = 12,
    return_strengths: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray] | None:
    """Choose the model (scale) of each species as IDL APTELLURIC's first pass.

    IDL ``aptelluric`` fits every standard first with ``aptelluric_specfit``
    option 2 (RMS minimization) over all models, and takes the median of
    the chosen models.  Option 2:

    1. Rough continuum: 100-pixel running median.  Usable pixels have
       0.5 < flux / continuum < 1.5, no strong sky line and no bad mask.
    2. The pixels of each species are where its first model is below 0.99,
       grown by 5 pixels (IDL ``CONVOL``, so the 5 end pixels are dropped),
       and usable.
    3. Iterate (at most 12 times, until no strength grows by more than
       0.1%): continuum = 200-pixel running median of flux / transmission
       (at least 1); for each species and model, the strength minimizing
       the scatter of the corrected spectrum over the species' pixels
       (:func:`_check_telluric_correction`); keep the model with the
       smallest scatter; rebuild the transmission from the chosen models.

    Parameters
    ----------
    flux : array-like, shape (npix,)
        Spectrum, chips a, b, c joined.
    models : array-like, shape (npix, 3, nmodel)
        Model transmissions of CH4, CO2, H2O.
    good : array-like of bool, optional, keyword-only
        Pixels free of bad-mask bits (IDL ``badmask()``, not every bit).
        Default all finite pixels.
    sky_lines : array-like, optional, keyword-only
        Sky minus its 51-pixel running median.  Default zero.
    max_iterations : int, optional, keyword-only
        Default 12 (IDL stops after count > 10).
    return_strengths : bool, optional, keyword-only
        Also return the strengths of the chosen models (IDL's first-pass
        ``Norm=`` values in the apCframe HISTORY).  Default False.

    Returns
    -------
    best : ndarray of int, shape (3,), or None
        Chosen model index per species; None if a species has fewer than
        10 usable pixels (IDL "No good pixels for fitting").
    strengths : ndarray, shape (3,)
        Only with ``return_strengths``.
    """
    flux = np.asarray(flux, dtype=np.float64)
    models = np.asarray(models, dtype=np.float64)
    npix = flux.size
    good = np.isfinite(flux) if good is None else np.asarray(good, bool)
    sky_lines = (
        np.zeros(npix) if sky_lines is None else np.asarray(sky_lines, float)
    )
    continuum1 = numerics.idl_medfilt1d(flux, 100, edge_copy=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized1 = flux / continuum1
    usable = (
        good
        & (normalized1 < 1.5)
        & (normalized1 > 0.5)
        & (sky_lines < 0.5 * continuum1)
    )
    kernel = np.ones(11)
    pixels = []
    for species in range(3):
        lines = (models[:, species, 0] < 0.99).astype(float)
        grown = np.convolve(lines, kernel, mode="same") > 0
        grown[:5] = False
        grown[-5:] = False
        species_pixels = grown & usable
        if species_pixels.sum() < 10:
            return None
        pixels.append(species_pixels)

    transmission = np.prod(models[:, :, 0], axis=1)
    best = np.zeros(3, dtype=int)
    last = np.ones(3)
    for count in range(max_iterations):
        with np.errstate(divide="ignore", invalid="ignore"):
            continuum = np.maximum(
                numerics.idl_medfilt1d(flux / transmission, 200, edge_copy=1), 1.0
            )
        normalized = flux / continuum
        strengths = np.zeros(3)
        for species in range(3):
            fits = [
                _check_telluric_correction(
                    normalized[pixels[species]],
                    models[pixels[species], species, index],
                )
                for index in range(models.shape[2])
            ]
            best[species] = int(np.argmin([fit[1] for fit in fits]))
            strengths[species] = fits[best[species]][0]
        transmission = telluric_transmission(
            np.stack(
                [models[:, species, best[species]] for species in range(3)],
                axis=1,
            ),
            strengths,
        )
        if count > 0:
            # IDL: max(100*(par-lastpar)/abs(par)) < 0.1 (signed, so only
            # growing strengths keep it iterating).
            change = np.max(np.append(100 * (strengths - last) / np.abs(strengths), 0.0))
            if change < 0.1:
                break
        last = strengths
    if return_strengths:
        return best, strengths
    return best


def fit_telluric_star(
    flux: Any,
    error: Any,
    models: Any,
    *,
    mask: Any | None = None,
    sky: Any | None = None,
    fiber: int = -1,
    continuum_width: int = 201,
    max_iterations: int = 12,
    form: str = "linear",
    clip: float | None = None,
) -> TelluricStarFit:
    """Fit the strengths of CH4, CO2 and H2O to one hot standard star.

    Option 1 of IDL ``aptelluric_specfit``.  The star is assumed to have
    a smooth continuum.  If several models are given per species, the one
    of each species is chosen as in IDL's first pass (option 2, see
    :func:`select_telluric_models`).  Then, iterating up to ``max_iterations`` times,
    the continuum (running median of flux / transmission over
    ``continuum_width`` pixels) and the three strengths (least squares)
    are fit in turn.  Stars with fewer than 10 good pixels or S/N < 10
    return status 0.

    Parameters
    ----------
    flux, error : array-like, shape (npix,)
        Spectrum of the star, chips a, b, c joined.
    models : array-like, shape (npix, 3) or (npix, 3, nmodel)
        Model transmissions of CH4, CO2, H2O at the star's pixels
        (convolved with its LSF).
    mask : array-like of int, optional, keyword-only
        PIXMASK; pixels with any bit set are not fit.
    sky : array-like, optional, keyword-only
        Sky spectrum; pixels where its lines (sky minus a 51-pixel
        running median) are strong are not fit.
    fiber : int, optional, keyword-only
        Detector row, stored in the result.  Default -1.
    continuum_width : int, optional, keyword-only
        Continuum running-median width in pixels.  Default 201.
    max_iterations : int, optional, keyword-only
        Most fit iterations.  Default 12.
    form : {"linear", "power"}, optional, keyword-only
        Transmission form (:func:`telluric_transmission`).  Default
        ``"linear"`` (IDL).
    clip : float, optional, keyword-only
        If given, pixels whose residual exceeds ``clip`` sigma are dropped
        from the fit (and from ``rchisq``) in later iterations; unflagged
        detector defects and cosmic rays otherwise dominate the
        chi-square of faint standards.  Default None (IDL: no clipping).

    Returns
    -------
    fit : TelluricStarFit
    """

    flux = np.asarray(flux, dtype=np.float64)
    error = np.maximum(np.asarray(error, dtype=np.float64), 1.0)
    models = np.asarray(models, dtype=np.float64)
    if models.ndim == 2:
        models = models[..., None]
    if models.shape[:2] != (flux.size, 3):
        raise ValueError("models must have shape (pixel, 3[, nmodel])")
    # Pixels usable for the fit: finite, positive and unmasked.
    good = np.isfinite(flux) & np.isfinite(error) & (flux > 0)
    if mask is not None:
        good &= np.asarray(mask) == 0
    # Sky-line residue (sky minus its running median); pixels where it is large
    # are kept out of the fit.
    if sky is not None:
        sky = np.asarray(sky, dtype=np.float64)
        sky_lines = sky - _smooth(sky, 51)
    else:
        sky_lines = np.zeros_like(flux)
    snr = float(np.nanmedian(flux[good] / error[good])) if good.any() else 0.0
    # Too faint or too few good pixels: return a failed fit (status 0).
    if good.sum() < 10 or snr < 10:
        blank = np.ones_like(flux)
        return TelluricStarFit(
            fiber, np.ones(3), snr, np.inf, 0, np.full(3, -1), blank, blank
        )

    # Step 1: pick the model (scale) of each species' grid as IDL APTELLURIC
    # does in its first pass (APTELLURIC_SPECFIT, specfitopt=2).
    if models.shape[2] > 1:
        selectable = np.isfinite(flux)
        if mask is not None:
            selectable &= (np.asarray(mask).astype(np.int64) & BAD_BITS) == 0
        chosen = select_telluric_models(
            flux, models, good=selectable, sky_lines=sky_lines
        )
        if chosen is None:
            blank = np.ones_like(flux)
            return TelluricStarFit(
                fiber, np.ones(3), snr, np.inf, 0, np.full(3, -1), blank, blank
            )
        best = chosen
    else:
        best = np.zeros(3, dtype=int)
    selected = np.stack(
        [models[:, species, best[species]] for species in range(3)], axis=1
    )

    # Step 2: iterate a continuum (running median of flux/transmission) and a
    # least-squares fit of the three species scales, until the scales converge
    # to 0.1%.
    scales = np.ones(3)
    continuum = np.maximum(_smooth(flux, 101), 1.0)
    fit_pixels = good
    outliers = np.zeros(flux.size, dtype=bool)
    for _ in range(max_iterations):
        transmission = telluric_transmission(selected, scales, form=form)
        continuum = np.maximum(_smooth(flux / transmission, continuum_width), 1.0)
        normalized = flux / continuum
        normalized_error = np.maximum(error / continuum, 0.02)
        candidate = (
            good
            & (transmission < 0.99)
            & (normalized > 0)
            & (sky_lines < 0.5 * continuum)
            & ~outliers
        )
        if candidate.sum() < 10:
            break
        fit_pixels = candidate
        result = least_squares(
            lambda pars: (
                normalized[fit_pixels]
                - telluric_transmission(selected[fit_pixels], pars, form=form)
            )
            / normalized_error[fit_pixels],
            scales,
            bounds=(0.0, 10.0),
        )
        change = np.max(np.abs(result.x - scales) / np.maximum(result.x, 1e-8))
        scales = result.x
        new_outliers = np.zeros_like(outliers)
        if clip is not None:
            model = telluric_transmission(selected, scales, form=form)
            residual = (normalized - model) / normalized_error
            new_outliers = fit_pixels & (np.abs(residual) > clip)
            outliers |= new_outliers
        if change < 1e-3 and not new_outliers.any():
            break
    # Reduced chi-square of the final fit over the fitted pixels.
    if clip is not None:
        fit_pixels = fit_pixels & ~outliers
    transmission = telluric_transmission(selected, scales, form=form)
    residual = (flux / continuum - transmission) / np.maximum(
        error / continuum, 0.02
    )
    rchisq = float(np.mean(residual[fit_pixels] ** 2))
    return TelluricStarFit(
        fiber, scales, snr, rchisq, 1, best, continuum, transmission
    )


def choose_models_by_chi2(
    stars: Sequence[tuple],
    models: Any,
    start: Any,
    *,
    form: str = "linear",
    clip: float | None = None,
    max_passes: int = 2,
) -> tuple[np.ndarray, list[TelluricStarFit], dict]:
    """Choose the frame's model of each species by the standards' chi-square.

    Starting from ``start`` (e.g. the IDL-style first-pass choice), each
    species in turn is tried with every model, the others held fixed; every
    standard is refit (:func:`fit_telluric_star`) and the combination with
    the lowest median per-star chi-square is kept.  This is repeated until
    nothing changes (at most ``max_passes`` times).

    Unlike the IDL first pass, which scores each species alone and by an
    unweighted scatter, all three species are scored together, weighted by
    the errors, on one pixel set per star: unmasked pixels with telluric
    absorption (the ``start`` models below 0.99) away from strong sky
    lines.  Residuals beyond 5 sigma are left out of the score.

    Parameters
    ----------
    stars : sequence of tuple
        ``(fiber, flux, error, mask, sky)`` per standard, chips joined.
    models : array-like, shape (nfiber, npix, 3, nmodel)
        Model grids at every fiber.
    start : array-like of int, shape (3,)
        Starting model of each species.
    form, clip : optional, keyword-only
        Passed to :func:`fit_telluric_star`.
    max_passes : int, optional, keyword-only
        Most passes over the three species.  Default 2.

    Returns
    -------
    best : ndarray of int, shape (3,)
        Chosen model of each species.
    fits : list of TelluricStarFit
        The standards' fits with the chosen models (order of ``stars``).
    scores : dict
        Median chi-square of every combination tried, keyed by tuple.
    """

    models = np.asarray(models)
    nmodel = models.shape[-1]
    start = np.asarray(start, dtype=int)
    pixel_sets = []
    for fiber, flux, error, mask, sky in stars:
        flux = np.asarray(flux, dtype=np.float64)
        reference = np.prod(
            np.stack([models[fiber, :, s, start[s]] for s in range(3)], 1), 1
        )
        usable = np.isfinite(flux) & (flux > 0) & (reference < 0.99)
        if mask is not None:
            usable &= np.asarray(mask) == 0
        if sky is not None:
            sky = np.asarray(sky, dtype=np.float64)
            usable &= sky - _smooth(sky, 51) < 0.5 * np.maximum(
                _smooth(flux, 101), 1.0
            )
        pixel_sets.append(usable)
    fits_by_combo: dict = {}
    scores: dict = {}

    def score(combo: tuple) -> float:
        if combo in scores:
            return scores[combo]
        fits, values = [], []
        for (fiber, flux, error, mask, sky), usable in zip(stars, pixel_sets):
            chosen = np.stack([models[fiber, :, s, combo[s]] for s in range(3)], 1)
            fit = fit_telluric_star(
                flux, error, chosen, mask=mask, sky=sky, fiber=int(fiber),
                form=form, clip=clip,
            )
            fits.append(fit)
            if fit.status <= 0 or usable.sum() < 50:
                continue
            continuum = fit.continuum
            sigma = np.maximum(
                np.maximum(np.asarray(error, dtype=np.float64), 1.0) / continuum,
                0.02,
            )
            residual = (np.asarray(flux) / continuum - fit.transmission) / sigma
            residual = residual[usable]
            residual = residual[np.abs(residual) < 5]
            if residual.size:
                values.append(np.mean(residual**2))
        fits_by_combo[combo] = fits
        scores[combo] = float(np.median(values)) if values else np.inf
        return scores[combo]

    best = [int(value) for value in start]
    score(tuple(best))
    for _ in range(max_passes):
        changed = False
        for species in range(3):
            trial = []
            for model in range(nmodel):
                combo = list(best)
                combo[species] = model
                trial.append((score(tuple(combo)), model))
            model = min(trial)[1]
            if model != best[species]:
                best[species] = model
                changed = True
        if not changed:
            break
    return np.asarray(best), fits_by_combo[tuple(best)], scores


def fit_spatial_scales(
    zeta: Any,
    eta: Any,
    scales: Any,
    *,
    single: bool = False,
    reject_sigma: float = 2.5,
) -> list[TelluricSpatialFit]:
    """Fit the plate-wide scale surface of each species, as ``APTELLURIC``.

    For each species (CH4, CO2, H2O) the per-star scale factors are fit with a
    2D polynomial in the plate coordinates (zeta, eta): linear (3 terms) for
    CH4 and CO2, quadratic (6 terms) for H2O when there are at least 10 stars,
    and a constant for a single star.  Outliers beyond ``reject_sigma`` times
    the IDL ``mad()`` of the residuals are removed and the surface refit.

    As in IDL, the reported uncertainties are not covariance errors: the
    scatter is ``sig = mad(zz - median(zz))`` of the stars kept, and the
    parameter errors are ``[sig, 0, 0, ...]`` (IDL sets ``status=0`` before
    its error refit, so it always takes this branch).  ``npoints`` is the
    number of stars before rejection, as IDL stores it.

    One difference from IDL: ``mad()`` measures the scatter about the median of
    the residuals.  With only a few stars that can come out far smaller than
    the residuals themselves, so that most or all stars count as outliers and
    IDL gives up on the exposure.  When the rejection would fail like that, it
    is repeated with the scatter about zero, where at most half of the stars
    can be outliers.  Fits that pass the first test are not changed.

    Parameters
    ----------
    zeta, eta : array_like
        Plate coordinates of the stars, shape ``(nstar,)``.
    scales : array_like
        Fitted scale factors, shape ``(nstar, 3)``.
    single : bool
        One star only (``/single``): fit a constant.
    reject_sigma : float
        Outlier threshold in units of the residual ``mad()``.

    Returns
    -------
    list of TelluricSpatialFit
        One per species, in ``SPECIES`` order.

    Raises
    ------
    ValueError
        Too few stars, or more than half of them outliers or fewer than 4 left
        after rejection with both scatter estimates.
    """

    x = np.asarray(zeta, dtype=np.float64)
    y = np.asarray(eta, dtype=np.float64)
    values = np.asarray(scales, dtype=np.float64)
    if values.shape != (x.size, 3):
        raise ValueError("scales must have shape (nstar, 3)")
    nstar = x.size
    output = []
    for species in range(3):
        # Linear surface for CH4/CO2, quadratic for H2O; linear for <10 stars
        npars = 1 if single else (6 if species == 2 and nstar >= 10 else 3)
        design = _spatial_basis(x, y, npars)
        good = np.isfinite(values[:, species]) & np.all(np.isfinite(design), axis=1)
        if good.sum() < npars:
            raise ValueError(f"not enough stars to fit {SPECIES[species]}")
        coefficients, _, _, _ = np.linalg.lstsq(
            design[good], values[good, species], rcond=None
        )
        # Reject outliers (IDL: sig = mad(diff); bd = |diff| > 2.5*sig) and refit
        residual = values[:, species] - design @ coefficients
        sig = numerics.mad(residual[good])
        bad = good & (np.abs(residual) > reject_sigma * sig)
        nbad = int(bad.sum())
        if nbad > nstar // 2 or (nstar - nbad < 4 and npars > 1):
            # The scatter about the median can be tiny with few stars; use the
            # scatter about zero rather than lose the exposure.
            sig = numerics.mad(residual[good], zero=True)
            bad = good & (np.abs(residual) > reject_sigma * sig)
            nbad = int(bad.sum())
        if nbad > nstar // 2:
            raise ValueError("More than half the fits are outliers!")
        if nstar - nbad < 4 and npars > 1:
            raise ValueError(
                f"Not enough good telluric spectrum fits after rejection: {nstar - nbad}"
            )
        if nbad > 0:
            good &= ~bad
            coefficients, _, _, _ = np.linalg.lstsq(
                design[good], values[good, species], rcond=None
            )
        # Scatter about the median, and the error vector IDL uses downstream
        sig = numerics.mad(values[good, species] - numerics.median(values[good, species], even=True))
        errors = np.zeros(npars)
        errors[0] = sig
        output.append(
            TelluricSpatialFit(
                SPECIES[species],
                coefficients,
                errors,
                float(sig),
                int(nstar),
                1,
            )
        )
    return output


def evaluate_spatial_scales(
    zeta: float, eta: float, fits: Sequence[TelluricSpatialFit]
) -> tuple[np.ndarray, np.ndarray]:
    """Strengths of the three species at one focal-plane position.

    Parameters
    ----------
    zeta, eta : float
        Focal-plane coordinates of the fiber (plugmap ``zeta``, ``eta``).
    fits : sequence of TelluricSpatialFit
        CH4, CO2 and H2O fits from :func:`fit_spatial_scales`.

    Returns
    -------
    scales : ndarray, shape (3,)
        The fitted strengths.
    errors : ndarray, shape (3,)
        Their errors from the coefficient errors.
    """
    scales = np.empty(3)
    errors = np.empty(3)
    for index, fit in enumerate(fits):
        active = _spatial_basis(
            zeta, eta, fit.coefficients.size
        ).ravel()
        scales[index] = active @ fit.coefficients
        errors[index] = np.sqrt(np.sum((active * fit.errors) ** 2))
    return scales, errors


def apply_telluric_correction(
    flux: Any,
    error: Any,
    models: Any,
    zeta: float,
    eta: float,
    spatial_fits: Sequence[TelluricSpatialFit],
    *,
    form: str = "linear",
) -> TelluricCorrection:
    """Divide one fiber's spectrum by the telluric transmission at its position.

    The strengths come from the spatial fits at (zeta, eta)
    (:func:`evaluate_spatial_scales`); the transmission error is
    propagated from the strength errors.  The corrected error is
    max(corrected, 1) x sqrt((error / max(flux, 1))**2 +
    (transmission error / transmission)**2), as in IDL.

    Parameters
    ----------
    flux, error : array-like, shape (npix,)
        Spectrum and error, chips a, b, c joined.
    models : array-like, shape (npix, 3)
        Model transmissions of CH4, CO2, H2O at this fiber (the chosen
        model of each species).
    zeta, eta : float
        Focal-plane position of the fiber.
    spatial_fits : sequence of TelluricSpatialFit
        From :func:`fit_spatial_scales`.
    form : {"linear", "power"}, optional, keyword-only
        Transmission form (:func:`telluric_transmission`).  Default
        ``"linear"``.

    Returns
    -------
    correction : TelluricCorrection
    """

    flux = np.asarray(flux, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    models = np.asarray(models, dtype=np.float64)
    scales, scale_error = evaluate_spatial_scales(zeta, eta, spatial_fits)
    transmission = telluric_transmission(models, scales, form=form)
    derivatives = _transmission_derivatives(models, scales, form)
    transmission_error = np.sqrt(
        np.sum((derivatives * scale_error) ** 2, axis=1)
    )
    corrected = flux / transmission
    corrected_error = np.maximum(corrected, 1.0) * np.sqrt(
        (error / np.maximum(flux, 1.0)) ** 2
        + (transmission_error / transmission) ** 2
    )
    return TelluricCorrection(
        corrected,
        corrected_error,
        transmission,
        transmission_error,
        scales,
        scale_error,
    )


def normalize_preconvolved_models(
    models: Any, *, nfibers: int, npix: int
) -> np.ndarray:
    """Put telluric model arrays in the (fiber, pixel, species, model) layout.

    Parameters
    ----------
    models : array-like
        One of: (3*npix, nfiber, 3[, nmodel]) (IDL, chips joined),
        (nfiber, 3*npix, 3, nmodel) (already in order), or
        (nfiber, 3, npix, 3[, nmodel]) (per chip).
    nfibers, npix : int, keyword-only
        Fibers and pixels per chip of the frame.

    Returns
    -------
    models : ndarray of float64, shape (nfiber, 3*npix, 3, nmodel)

    Raises
    ------
    ValueError
        If the layout is none of these.
    """

    array = np.asarray(models, dtype=np.float64)
    if array.ndim == 3:
        array = array[..., None]
    if array.ndim == 4 and array.shape[:3] == (3 * npix, nfibers, 3):
        return np.moveaxis(array, 1, 0)
    if array.ndim == 4 and array.shape[:3] == (nfibers, 3 * npix, 3):
        return array
    if array.ndim == 4 and array.shape == (nfibers, 3, npix, 3):
        return array.reshape(nfibers, 3 * npix, 3, 1)
    if array.ndim == 5 and array.shape[:4] == (nfibers, 3, npix, 3):
        return array.reshape(nfibers, 3 * npix, 3, array.shape[-1])
    raise ValueError(
        "preconvolved models must be [3*npix,nfiber,3[,nmodel]] or "
        "[nfiber,3,npix,3[,nmodel]]"
    )


def load_preconvolved_telluric(
    files: Sequence[str],
    frame: Frame,
    *,
    fibers: Any | None = None,
) -> np.ndarray:
    """Read the apTelluric models and sample them at a frame's wavelengths.

    The reading half of IDL ``aptelluric_convolve``.  The apTelluric
    files (see :func:`apogee_drp.apred.cal.telluric.build_telluric`) hold
    the models already convolved with each fiber's LSF, on an oversampled
    grid, for a series of airmasses.  The airmass of the exposure, 1 /
    cos(90 - ALT) (ALT from the header; 60 deg if missing or < 5), is
    used to interpolate linearly between the two nearest airmass
    extensions.  Each fiber's models are then interpolated by spline onto
    that fiber's wavelengths.

    Parameters
    ----------
    files : sequence of str
        apTelluric files of chips a, b, c.
    frame : Frame
        Exposure with flux, wavelength and header per chip.
    fibers : array-like of int, optional, keyword-only
        Detector rows to fill.  Default all; others are left at 1.

    Returns
    -------
    models : ndarray of float64, shape (nfiber, 3*npix, 3, nmodel)
        Model transmissions, chips joined.

    Raises
    ------
    ValueError
        If not 3 files, or the files do not match the frame or each other.
    """

    if len(files) != 3:
        raise ValueError("exactly three chip telluric files are required")
    chips = list(frame)
    nfibers, npix = np.asarray(chips[0].flux).shape
    selected_fibers = (
        np.arange(nfibers, dtype=int)
        if fibers is None
        else np.asarray(fibers, dtype=int)
    )
    altitude = 60.0
    header = chips[0].header
    try:
        altitude = float(header.get("ALT", 60.0))
    except AttributeError:
        altitude = 60.0
    if altitude < 5:
        altitude = 60.0
    airmass = 1.0 / np.cos(np.deg2rad(90.0 - altitude))
    result = None
    for chip_index, filename in enumerate(files):
        # Each file has one model HDU per airmass (~840 MB per chip), so
        # read the header first and then only the two models that bracket
        # the exposure's airmass.
        grid = dm.read_files("Telluric", filename, fields=())
        primary = grid.header
        nmodels = len(grid.io.headers["models"])
        air0 = float(primary.get("AIR0", 0.0))
        dair = float(primary.get("DAIR", 1.0))
        if air0 == 0 or nmodels == 1:
            lower = 0
        else:
            lower = max(0, int((airmass - air0) / dair))
            lower = min(lower, nmodels - 1)
        upper = lower + 1 if lower + 1 < nmodels else None
        wanted = ["wavelength", f"models[{lower}]"]
        if upper is not None:
            wanted.append(f"models[{upper}]")
        grid = dm.read_files("Telluric", filename, fields=wanted)
        wavelength_grid = np.asarray(grid.wavelength, dtype=np.float64)
        if wavelength_grid.shape[0] == nfibers:
            wavelength_grid = wavelength_grid.T
        if wavelength_grid.shape[1] != nfibers:
            raise ValueError("telluric wavelength grid has wrong fiber count")
        data1 = np.asarray(grid.models[lower], dtype=np.float64)
        if upper is not None:
            data2 = np.asarray(grid.models[upper], dtype=np.float64)
            weight = np.clip(
                (airmass - (air0 + lower * dair)) / dair, 0.0, 1.0
            )
            data = data1 + weight * (data2 - data1)
        else:
            data = data1
        # FITS reverses the IDL [wave,fiber,species,scale] axes.
        if data.ndim == 2:
            data = data[None, None, ...]
        elif data.ndim == 3:
            data = data[None, ...]
        if data.shape[-2:] != (nfibers, wavelength_grid.shape[0]):
            raise ValueError("telluric data axes do not match wavelength grid")
        data = np.transpose(data, (3, 2, 1, 0))
        nspecies, nmodel = data.shape[2:]
        if nspecies != 3:
            raise ValueError("telluric products must contain three species")
        if result is None:
            result = np.ones(
                (nfibers, 3 * npix, 3, nmodel), dtype=np.float64
            )
        elif result.shape[-1] != nmodel:
            raise ValueError("telluric files have inconsistent model counts")
        target_wavelength = np.asarray(
            chips[chip_index].wavelength, dtype=np.float64
        )
        for fiber in selected_fibers:
            order = np.argsort(wavelength_grid[:, fiber])
            source_wave = wavelength_grid[order, fiber]
            unique = np.concatenate(([True], np.diff(source_wave) > 0))
            source_wave = source_wave[unique]
            target = target_wavelength[fiber]
            target_order = np.argsort(target)
            section = slice(chip_index * npix, (chip_index + 1) * npix)
            for species in range(3):
                for model_index in range(nmodel):
                    source = data[order, fiber, species, model_index][unique]
                    sampled = CubicSpline(
                        source_wave, source, extrapolate=False
                    )(target[target_order])
                    sampled = np.clip(
                        np.nan_to_num(sampled, nan=1.0), 0.0, np.inf
                    )
                    restored = np.empty(npix)
                    restored[target_order] = sampled
                    result[fiber, section, species, model_index] = restored
    assert result is not None
    return result


def select_telluric_standards(
    plugmap: Any,
    *,
    starfitopt: int = 1,
    force: bool = False,
    chip_b_flux: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose the telluric standard stars of a plate.

    Fibers on the APOGEE spectrograph with holetype OBJECT and objtype
    HOT_STD (``starfitopt=1``) or HOT_STD or STAR (``starfitopt=2``).
    With ``force`` and none found, stars with median chip-b counts > 100
    (pixels 900-1100) are used.

    Parameters
    ----------
    plugmap : dict
        Plugmap with ``fiberdata``.
    starfitopt : {1, 2}, optional, keyword-only
        Which stars, see above.  Default 1.
    force : bool, optional, keyword-only
        Fall back to bright stars.  Default False.
    chip_b_flux : array-like, shape (nfiber, npix), optional, keyword-only
        Chip-b flux, needed for the ``force`` fallback and to drop rows
        outside the frame.

    Returns
    -------
    plug_rows : ndarray of int
        Rows of the stars in ``fiberdata``.
    detector_rows : ndarray of int
        Their detector rows (300 - fiber ID).

    Raises
    ------
    ValueError
        If ``starfitopt`` is not 1 or 2.
    """

    fiberdata = plugmap["fiberdata"]
    spectrograph = np.asarray(fiberdata["spectrographid"], dtype=int)
    holetype = np.char.upper(np.asarray(fiberdata["holetype"]).astype(str))
    objtype = np.char.upper(np.asarray(fiberdata["objtype"]).astype(str))
    fiberid = np.asarray(fiberdata["fiberid"], dtype=int)
    if starfitopt == 1:
        allowed = objtype == "HOT_STD"
    elif starfitopt == 2:
        allowed = np.isin(objtype, ("HOT_STD", "STAR"))
    else:
        raise ValueError("starfitopt must be 1 (HOT_STD) or 2 (all stars)")
    selected = (spectrograph == 2) & (holetype == "OBJECT") & allowed
    rows = np.flatnonzero(selected)
    detector = 300 - fiberid[rows]
    valid = (detector >= 0) & (
        detector < (np.asarray(chip_b_flux).shape[0] if chip_b_flux is not None else 300)
    )
    rows, detector = rows[valid], detector[valid]
    if rows.size == 0 and force and chip_b_flux is not None:
        flux = np.asarray(chip_b_flux)
        lo, hi = min(900, flux.shape[1]), min(1101, flux.shape[1])
        median_flux = np.median(flux[:, lo:hi], axis=1)
        allowed = np.isin(objtype, ("HOT_STD", "STAR"))
        candidate = np.flatnonzero(
            (spectrograph == 2) & (holetype == "OBJECT") & allowed
        )
        candidate_detector = 300 - fiberid[candidate]
        valid = (
            (candidate_detector >= 0)
            & (candidate_detector < flux.shape[0])
            & (median_flux[np.clip(candidate_detector, 0, flux.shape[0] - 1)] > 100)
        )
        rows, detector = candidate[valid], candidate_detector[valid]
    return rows, detector


def _good_star_fits(fits: Sequence[TelluricStarFit]) -> np.ndarray:
    """Select the telluric-star fits used for the spatial fit, as APTELLURIC.

    Fits must have succeeded; stars whose reduced chi-square is more than 3
    sigma (``mad()``, at least 1) above the median, or whose scales are more
    than 4 ``mad()`` from the median, are dropped.
    """
    status = np.asarray([fit.status for fit in fits])
    snr = np.asarray([fit.snr for fit in fits])
    rchisq = np.asarray([fit.rchisq for fit in fits])
    scales = np.asarray([fit.scale for fit in fits])
    valid = (status > 0) & np.isfinite(rchisq)
    if not valid.any():
        return valid
    medchi = np.median(rchisq[valid])
    # IDL: sig_rchisq = mad(rchisq) > 1.0; sigpar = mad(par, dim=2)
    sigchi = max(numerics.mad(rchisq[valid]), 1.0)
    if valid.sum() >= 2:
        medscale = np.median(scales[valid], axis=0)
        sigscale = numerics.mad(scales[valid], axis=0)
    else:
        medscale = scales[valid][0]
        sigscale = np.full(3, 2.0)
    scale_ok = np.all(
        np.abs(scales - medscale)
        < 4 * np.maximum(sigscale, np.finfo(float).eps),
        axis=1,
    )
    good = valid & (snr > 20) & (rchisq <= medchi + 2.5 * sigchi) & scale_ok
    if good.sum() < 4:
        good = valid & (snr > 20) & (rchisq <= medchi + 2.5 * sigchi)
    if good.sum() < 4:
        good = valid & (snr > 10)
    return good


def telluric_correct_frame(
    frame: Frame,
    plugmap: Any,
    preconvolved_models: Any,
    *,
    starfitopt: int = 1,
    force: bool = False,
    single: bool = False,
    telescope: str = "apo25m",
    copy_frame: bool = True,
    model_choice: str = "chi2",
    form: str = "power",
    clip: float | None = 5.0,
) -> TelluricFrameResult:
    """Correct an exposure for telluric absorption (IDL ``aptelluric.pro``).

    1. Choose the standards (:func:`select_telluric_standards`).  If
       there are fewer than 2 (1 for ``single``): with ``force`` and no
       hot standards at all, return the frame uncorrected (transmission
       1); otherwise raise.
    2. Fit each standard (:func:`fit_telluric_star`) and take the median
       of the per-star model choices (IDL's first pass).  With
       ``model_choice="chi2"`` refine that choice by the standards' joint
       chi-square (:func:`choose_models_by_chi2`); with ``"idl"`` keep it.
       Every standard is then fit with the chosen models.
    3. Drop poor fits (failed, S/N <= 20, large chi-square or outlying
       strengths; relaxed if fewer than 4 remain).  At least 4 good
       standards are needed (1 for ``single``).
    4. Fit each species' strength over the focal plane
       (:func:`fit_spatial_scales`); write the coefficients to the headers
       (TLPR/TLER cards).
    5. Divide every non-sky fiber by its transmission
       (:func:`apply_telluric_correction`), except the FPI fibers in FPS
       data, and store the transmission in ``telluric``/``telluricerr``.

    Parameters
    ----------
    frame : Frame
        Sky-subtracted exposure: flux, err, mask, sky, wavelength and
        header per chip.
    plugmap : dict
        Plugmap with ``mjd`` and ``fiberdata`` (including zeta, eta, mag).
    preconvolved_models : array-like
        Model transmissions at the frame's pixels, from
        :func:`load_preconvolved_telluric` (any layout accepted by
        :func:`normalize_preconvolved_models`).
    starfitopt : {1, 2}, optional, keyword-only
        Standards: hot stars only (1) or all stars (2).  Default 1.
    force : bool, optional, keyword-only
        Use bright stars if there are no hot standards, and pass frames
        with no standards uncorrected.  Default False.
    single : bool, optional, keyword-only
        Single-object data: 1 standard is enough, constant strengths.
        Default False.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"`` (FPI fiber rows).  Default
        ``"apo25m"``.
    copy_frame : bool, optional, keyword-only
        Work on a copy.  Default True.
    model_choice : {"chi2", "idl"}, optional, keyword-only
        How the frame's model of each species is chosen.  Default
        ``"chi2"``.
    form : {"power", "linear"}, optional, keyword-only
        Transmission form (:func:`telluric_transmission`).  Default
        ``"power"``.
    clip : float or None, optional, keyword-only
        Outlier clipping of the star fits (:func:`fit_telluric_star`).
        Default 5.0.  ``model_choice="idl", form="linear", clip=None``
        reproduces IDL ``aptelluric``.

    Returns
    -------
    result : TelluricFrameResult

    Raises
    ------
    ValueError
        If the arrays do not match, there are not enough standards or good
        fits.
    """

    # Output frame and blank TELLURIC/TELLURIC ERROR arrays (1 and 0).
    output = copy.deepcopy(frame) if copy_frame else frame
    chips = list(output)
    fluxes = [np.asarray(chip.flux) for chip in chips]
    nfibers, npix = fluxes[0].shape
    if any(flux.shape != (nfibers, npix) for flux in fluxes):
        raise ValueError("all chip flux arrays must share [fiber,pixel] shape")
    for chip in chips:
        for name in ("err", "mask", "sky"):
            if np.asarray(getattr(chip, name)).shape != (nfibers, npix):
                raise ValueError(f"{name} must match the flux shape")
        chip.telluric = np.ones((nfibers, npix), np.float32)
        chip.telluricerr = np.zeros((nfibers, npix), np.float32)

    # Model grids sampled on each fiber's wavelengths and LSF, [fiber, pixel,
    # species, model].
    models = normalize_preconvolved_models(
        preconvolved_models, nfibers=nfibers, npix=npix
    )
    fiberdata = plugmap["fiberdata"]
    # Telluric standards (hot stars) on the plate, as plugmap and detector
    # rows.
    plug_rows, detector_rows = select_telluric_standards(
        plugmap,
        starfitopt=starfitopt,
        force=force,
        chip_b_flux=fluxes[1],
    )
    if detector_rows.size < (1 if single else 2):
        primary, _ = select_telluric_standards(plugmap, starfitopt=starfitopt)
        if force and primary.size == 0:
            # IDL APTELLURIC: no telluric stars, /force set and fewer than two
            # stars with decent flux (e.g. an all-sky configuration):
            # "Cannot perform telluric correction", telluric = 1, no error.
            magnitude = np.asarray(fiberdata["mag"], dtype=float)
            nmag = magnitude.shape[1] if magnitude.ndim == 2 else 5
            tellstar = {
                "im": np.int32(0),
                "scale": np.zeros((nfibers, 3), np.float32),
                "sig": np.zeros(3, np.float32),
                "nfit": np.zeros(3, np.int16),
                "bestmod": np.zeros(3, np.int16),
                "fitpars": np.zeros((3, 6), np.float32),
                "fitscale": np.zeros((nfibers, 3), np.float32),
                "rchisq": np.zeros(nfibers, np.float32),
                "status": np.zeros(nfibers, np.int16),
                "zeta": np.zeros(nfibers, np.float32),
                "eta": np.zeros(nfibers, np.float32),
                "mag": np.zeros((nfibers, nmag), np.float32),
            }
            output.tellstar = tellstar
            return TelluricFrameResult(output, tellstar, [], [])
        raise ValueError("not enough telluric standards")

    # Fit every telluric star with the full model grids, all three chips
    # joined.
    star_fits = []
    for detector in detector_rows:
        combined_flux = np.concatenate(
            [np.asarray(chip.flux)[detector] for chip in chips]
        )
        combined_error = np.concatenate(
            [np.asarray(chip.err)[detector] for chip in chips]
        )
        combined_mask = np.concatenate(
            [np.asarray(chip.mask)[detector] for chip in chips]
        )
        combined_sky = np.concatenate(
            [np.asarray(chip.sky)[detector] for chip in chips]
        )
        star_fits.append(
            fit_telluric_star(
                combined_flux,
                combined_error,
                models[detector],
                mask=combined_mask,
                sky=combined_sky,
                fiber=int(detector),
                form=form,
                clip=clip,
            )
        )
    successful = [fit for fit in star_fits if fit.status > 0]
    if not successful:
        raise ValueError("no good telluric spectrum fits")
    # Adopt the median best model of each species over the stars and refit
    # every star with only that model (IDL does the same second pass).
    # IDL: nint(median(bestmod)) without /EVEN, i.e. the upper middle value.
    best_model = np.asarray(
        numerics.median(np.asarray([fit.best_model for fit in successful]), axis=0)
    ).astype(int)

    if model_choice not in ("chi2", "idl"):
        raise ValueError(f"unknown model_choice {model_choice!r}")
    if models.shape[-1] > 1 and model_choice == "chi2":
        stars = []
        for detector in detector_rows:
            stars.append(
                (
                    int(detector),
                    *[
                        np.concatenate(
                            [np.asarray(getattr(chip, name))[detector] for chip in chips]
                        )
                        for name in ("flux", "err", "mask", "sky")
                    ],
                )
            )
        best_model, star_fits, _ = choose_models_by_chi2(
            stars, models, best_model, form=form, clip=clip
        )
    elif models.shape[-1] > 1:
        fixed = np.stack(
            [models[:, :, species, best_model[species]] for species in range(3)],
            axis=2,
        )[..., None]
        refitted = []
        for plug_row, detector in zip(plug_rows, detector_rows):
            combined_flux = np.concatenate(
                [np.asarray(chip.flux)[detector] for chip in chips]
            )
            combined_error = np.concatenate(
                [np.asarray(chip.err)[detector] for chip in chips]
            )
            combined_mask = np.concatenate(
                [np.asarray(chip.mask)[detector] for chip in chips]
            )
            combined_sky = np.concatenate(
                [np.asarray(chip.sky)[detector] for chip in chips]
            )
            refitted.append(
                fit_telluric_star(
                    combined_flux,
                    combined_error,
                    fixed[detector],
                    mask=combined_mask,
                    sky=combined_sky,
                    fiber=int(detector),
                    form=form,
                    clip=clip,
                )
            )
        star_fits = refitted

    # Drop outlying star fits, then fit the scale of each species across the
    # plate in (zeta, eta).
    good = _good_star_fits(star_fits)
    minimum = 1 if single else 4
    if good.sum() < minimum:
        raise ValueError(f"not enough good telluric spectrum fits: {good.sum()}")
    zeta_all = np.asarray(fiberdata["zeta"], dtype=float)
    eta_all = np.asarray(fiberdata["eta"], dtype=float)
    fit_scales = np.asarray([fit.scale for fit in star_fits])
    spatial_fits = fit_spatial_scales(
        zeta_all[plug_rows][good],
        eta_all[plug_rows][good],
        fit_scales[good],
        single=single,
    )

    fiberid = np.asarray(fiberdata["fiberid"], dtype=int)
    spectrograph = np.asarray(fiberdata["spectrographid"], dtype=int)
    objtype = np.char.upper(np.asarray(fiberdata["objtype"]).astype(str))
    magnitude = np.asarray(fiberdata["mag"], dtype=float)
    mjd = int(np.asarray(plugmap["mjd"]).ravel()[0])
    fpi = (87, 218) if telescope.lower() == "lco25m" else (75, 225)
    # apTellstar summary of this frame, filled below.
    tellstar = {
        "im": np.int32(0),
        "scale": np.zeros((nfibers, 3), np.float32),
        "sig": np.asarray([fit.scatter for fit in spatial_fits], np.float32),
        "nfit": np.asarray([fit.npoints for fit in spatial_fits], np.int16),
        "bestmod": best_model.astype(np.int16),
        "fitpars": np.zeros((3, 6), np.float32),
        "fitscale": np.zeros((nfibers, 3), np.float32),
        "rchisq": np.zeros(nfibers, np.float32),
        "status": np.zeros(nfibers, np.int16),
        "zeta": np.zeros(nfibers, np.float32),
        "eta": np.zeros(nfibers, np.float32),
        "mag": np.zeros((nfibers, magnitude.shape[1]), np.float32),
    }
    # Spatial-fit coefficients and errors go to the TLPR/TLER header cards.
    for species, fit in enumerate(spatial_fits):
        tellstar["fitpars"][species, : fit.coefficients.size] = fit.coefficients
        for chip in chips:
            header = chip.header
            # IDL stores the fit in maxpars=6 slots and writes all of them,
            # zero-padded for the 3-term species.
            pars = np.zeros(6)
            pars[: fit.coefficients.size] = fit.coefficients
            perrs = np.zeros(6)
            perrs[: fit.errors.size] = fit.errors
            for coefficient in range(6):
                header[f"TLPR{species + 1}_{coefficient + 1}"] = float(pars[coefficient])
                header[f"TLER{species + 1}_{coefficient + 1}"] = float(perrs[coefficient])
            try:
                header.add_history(
                    f"APTELLURIC: {fit.species} spatial fit "
                    f"N={fit.npoints} SIG={fit.scatter:.5f}"
                )
            except AttributeError:
                history = header.setdefault("HISTORY", [])
                if isinstance(history, str):
                    history = [history]
                    header["HISTORY"] = history
                history.append(
                    f"APTELLURIC: {fit.species} spatial fit "
                    f"N={fit.npoints} SIG={fit.scatter:.5f}"
                )
    for fit in star_fits:
        tellstar["fitscale"][fit.fiber] = fit.scale
        tellstar["rchisq"][fit.fiber] = fit.rchisq
        tellstar["status"][fit.fiber] = fit.status

    # Correct every non-sky fiber of the APOGEE spectrograph (the FPI fibers
    # are skipped after MJD 59556) with the models and the scales evaluated at
    # its plate position.
    row_by_detector = {
        300 - int(fid): row
        for row, fid in enumerate(fiberid)
        if spectrograph[row] == 2 and objtype[row] != "SKY"
    }
    for detector, plug_row in row_by_detector.items():
        if not 0 <= detector < nfibers:
            continue
        if mjd >= 59556 and detector in fpi:
            continue
        chosen_models = np.stack(
            [
                models[detector, :, species, best_model[species]]
                for species in range(3)
            ],
            axis=1,
        )
        combined_flux = np.concatenate(
            [np.asarray(chip.flux)[detector] for chip in chips]
        )
        combined_error = np.concatenate(
            [np.asarray(chip.err)[detector] for chip in chips]
        )
        corrected = apply_telluric_correction(
            combined_flux,
            combined_error,
            chosen_models,
            float(zeta_all[plug_row]),
            float(eta_all[plug_row]),
            spatial_fits,
            form=form,
        )
        tellstar["scale"][detector] = corrected.scale
        tellstar["zeta"][detector] = zeta_all[plug_row]
        tellstar["eta"][detector] = eta_all[plug_row]
        tellstar["mag"][detector] = magnitude[plug_row]
        for chip_index, chip in enumerate(chips):
            section = slice(chip_index * npix, (chip_index + 1) * npix)
            np.asarray(chip.flux)[detector] = corrected.flux[section]
            np.asarray(chip.err)[detector] = corrected.error[section]
            np.asarray(chip.telluric)[detector] = corrected.transmission[
                section
            ]
            np.asarray(chip.telluricerr)[
                detector
            ] = corrected.transmission_error[section]
            # Flag pixels in deep telluric absorption (smoothed transmission <
            # 0.9).
            deep = _smooth(corrected.transmission[section], 5) < 0.9
            mask = np.asarray(chip.mask)
            mask[detector, deep] |= TELLURIC_BIT
    output.tellstar = tellstar
    return TelluricFrameResult(output, tellstar, star_fits, spatial_fits)
