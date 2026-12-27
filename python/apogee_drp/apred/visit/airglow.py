"""Plate-wide airglow-line sky model (IDL ``apskysub`` with ``SUBOPTION=2``).

Not used in production (which subtracts the nearest sky fibers, see
:func:`~.subtract.sky_subtract`).  The OH and O2 airglow lines of a line
list are fit in every sky fiber with the fiber's LSF
(:func:`fit_sky_lines`); the line fluxes are modeled as a median
spectrum times a smooth 2-D polynomial in focal-plane position for each
species (:func:`build_airglow_model`); and a model sky is made for any
fiber (:func:`synthesize_airglow`).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from scipy.optimize import curve_fit
from scipy.special import erf, hermitenorm

from ...utils import numerics


@dataclass(frozen=True)
class AirglowLine:
    """One line of the airglow line list.

    Attributes
    ----------
    id : int
        Line ID.
    wave : float
        Wavelength in Angstroms (vacuum).
    species : str
        ``"OH"`` or ``"O2"``.
    doublet : bool
        The line is an unresolved doublet.
    separation : float
        Doublet separation in Angstroms.
    emission : float
        Tabulated strength.
    """
    id: int
    wave: float
    species: str
    doublet: bool = False
    separation: float = 0.0
    emission: float = 0.0


@dataclass
class MeasuredSkyLine:
    """One airglow line measured in one sky fiber (:func:`fit_sky_lines`).

    Attributes
    ----------
    skyfiber : int
        Index of the sky fiber in the list of sky fibers.
    fiber : int
        Its detector row.
    chip : int
        Chip index (0-2).
    model_id : int
        ID of the line in the line list.
    model_wave : float
        Its listed wavelength.
    species : str
        ``"OH"`` or ``"O2"``.
    flux, flux_error : float
        Fitted line flux and error.
    fitted_wave : float
        Fitted wavelength.
    status : int
        > 0 if the fit succeeded.
    fiber_species_norm : float
        Normalization of this fiber and species from the model.
    """
    skyfiber: int
    fiber: int
    chip: int
    model_id: int
    model_wave: float
    species: str
    flux: float
    flux_error: float
    fitted_wave: float
    status: int
    fiber_species_norm: float = 1.0


@dataclass
class AirglowModel:
    """Plate-wide airglow model (:func:`build_airglow_model`).

    The flux of line l in a fiber at (zeta, eta) is
    ``median_flux[l] * evaluate_poly2d(zeta, eta, species_coefficients[s])``.

    Attributes
    ----------
    lines : list of AirglowLine
        Lines in the model (measured in enough sky fibers).
    median_flux, line_scatter : dict of int to float
        Median flux and scatter of each line over the sky fibers.
    line_count : dict of int to int
        Number of fibers where each line was measured.
    species_coefficients, species_errors : dict of str to ndarray
        11-term spatial polynomial of each species and its errors.
    species_scatter : dict of str to float
        Scatter of each species' fit.
    measurements : list of MeasuredSkyLine
        The input measurements.
    """
    lines: list[AirglowLine]
    median_flux: dict[int, float]
    line_scatter: dict[int, float]
    line_count: dict[int, int]
    species_coefficients: dict[str, np.ndarray]
    species_errors: dict[str, np.ndarray]
    species_scatter: dict[str, float]
    measurements: list[MeasuredSkyLine]


def load_airglow_lines(source: Any) -> list[AirglowLine]:
    """Read an airglow line list.

    Parameters
    ----------
    source : str, Path or iterable
        The APOGEE ``airglow.txt`` file (columns id, chipnum, xpix, wave,
        emission, doublet, dbl_wsep, name, uselsf, usewave, source), or
        records: AirglowLine objects, dicts or tuples.

    Returns
    -------
    lines : list of AirglowLine
    """

    if isinstance(source, (str, Path)):
        rows = np.genfromtxt(
            source,
            comments="#",
            names=(
                "id",
                "chipnum",
                "xpix",
                "wave",
                "emission",
                "doublet",
                "dbl_wsep",
                "name",
                "uselsf",
                "usewave",
                "source",
            ),
            dtype=None,
            encoding=None,
        )
        return [
            AirglowLine(
                int(row["id"]),
                float(row["wave"]),
                str(row["name"]).upper(),
                bool(row["doublet"]),
                float(row["dbl_wsep"]),
                float(row["emission"]),
            )
            for row in np.atleast_1d(rows)
        ]
    output = []
    for row in source:
        if isinstance(row, AirglowLine):
            output.append(row)
        elif isinstance(row, dict):
            output.append(
                AirglowLine(
                    int(row["id"]),
                    float(row["wave"]),
                    str(row.get("species", row.get("name", ""))).upper(),
                    bool(row.get("doublet", False)),
                    float(row.get("separation", row.get("dbl_wsep", 0))),
                    float(row.get("emission", 0)),
                )
            )
        else:
            output.append(AirglowLine(*row))
    return output


def poly2d_basis(x: Any, y: Any) -> np.ndarray:
    """Terms of the 11-term 2-D polynomial (IDL ``func_poly2d`` order).

    1, x, x**2, x**3, x*y, x**2*y, x*y**2, x**2*y**2, y, y**2, y**3.

    Parameters
    ----------
    x, y : array-like
        Coordinates, broadcast together.

    Returns
    -------
    basis : ndarray, shape (..., 11)
    """

    x, y = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    return np.stack(
        (
            np.ones_like(x),
            x,
            x**2,
            x**3,
            x * y,
            x**2 * y,
            x * y**2,
            x**2 * y**2,
            y,
            y**2,
            y**3,
        ),
        axis=-1,
    )


def evaluate_poly2d(x: Any, y: Any, coefficients: Any) -> np.ndarray:
    """Evaluate the 11-term 2-D polynomial of :func:`poly2d_basis`.

    Parameters
    ----------
    x, y : array-like
        Coordinates.
    coefficients : array-like, shape (11,)
        Coefficients in :func:`poly2d_basis` order.

    Returns
    -------
    values : ndarray
        Shape of the broadcast ``x`` and ``y``.

    Examples
    --------
    >>> float(evaluate_poly2d(2.0, 3.0, [1, 1] + [0] * 8 + [1]))   # 1 + x + y**3
    30.0
    """
    return poly2d_basis(x, y) @ np.asarray(coefficients, dtype=np.float64)


def _unpack_lsf(parameters: Any, center: float) -> tuple[float, np.ndarray, int, np.ndarray]:
    """Unpack a Gauss-Hermite LSF parameter vector at pixel ``center``: (sigma,
    Hermite coefficients, wing type, wing parameters).
    """
    pars = np.asarray(parameters, dtype=np.float64).ravel()
    if pars.size < 5:
        raise ValueError("LSF coefficient vector is incomplete")
    binsize, xoffset, horder = pars[0], pars[1], int(round(pars[2]))
    porder = pars[3 : horder + 4].astype(int)
    cursor = horder + 4
    gh_values = []
    evaluation_x = center + xoffset
    for order in porder:
        coefficients = pars[cursor : cursor + order + 1]
        gh_values.append(np.polynomial.polynomial.polyval(evaluation_x, coefficients))
        cursor += order + 1
    wing_type = 0
    wing_values = np.array([], dtype=np.float64)
    if cursor + 1 < pars.size:
        wing_type = int(round(pars[cursor]))
        nwing = int(round(pars[cursor + 1]))
        cursor += 2
        wing_orders = pars[cursor : cursor + nwing].astype(int)
        cursor += nwing
        values = []
        for order in wing_orders:
            coefficients = pars[cursor : cursor + order + 1]
            values.append(
                np.polynomial.polynomial.polyval(evaluation_x, coefficients)
            )
            cursor += order + 1
        wing_values = np.asarray(values)
    return binsize, np.asarray(gh_values), wing_type, wing_values


def _power_integrals(w1: np.ndarray, w2: np.ndarray, maximum: int) -> np.ndarray:
    """Integrals of x**k exp(-x**2/2) from w1 to w2 for k = 0..maximum (by
    recursion), used to integrate the LSF over pixels.
    """
    integrals = np.zeros((maximum + 1, w1.size), dtype=np.float64)
    e1, e2 = np.exp(-0.5 * w1**2), np.exp(-0.5 * w2**2)
    integrals[0] = np.sqrt(np.pi / 2) * (
        erf(w2 / np.sqrt(2)) - erf(w1 / np.sqrt(2))
    )
    if maximum >= 1:
        integrals[1] = e1 - e2
    for power in range(2, maximum + 1):
        integrals[power] = (
            w1 ** (power - 1) * e1
            - w2 ** (power - 1) * e2
            + (power - 1) * integrals[power - 2]
        )
    return integrals


def lsf_gh(x: Any, center: float, parameters: Any) -> np.ndarray:
    """Evaluate a Gauss-Hermite LSF integrated over pixels (IDL ``lsf_gh``).

    Parameters
    ----------
    x : array-like
        Pixel positions (centers).
    center : float
        Line center, in the same pixels.
    parameters : array-like
        LSF coefficients of the fiber in the apLSF layout (binning, offset,
        Hermite order, polynomial orders, coefficients, wing parameters).
        Gaussian (type 1) and Lorentzian (type 2) wings are supported.

    Returns
    -------
    profile : ndarray
        The LSF at ``x``, integrated over each pixel and normalized to
        unit sum.

    Raises
    ------
    ValueError
        If the binning or sigma is not positive or the wing type is not
        supported.
    """

    x = np.asarray(x, dtype=np.float64)
    binsize, gh_values, wing_type, wing_values = _unpack_lsf(parameters, center)
    if binsize <= 0 or gh_values.size == 0 or gh_values[0] <= 0:
        raise ValueError("LSF requires positive binsize and sigma")
    sigma = gh_values[0]
    hcoeff = np.zeros(gh_values.size)
    hcoeff[0] = 1.0
    if gh_values.size > 1:
        hcoeff[1:] = gh_values[1:]
    wing_norm = float(wing_values[0]) if wing_values.size else 0.0
    hcoeff *= 1.0 - wing_norm
    w1 = (x - 0.5 * binsize - center) / sigma
    w2 = (x + 0.5 * binsize - center) / sigma
    integrals = _power_integrals(w1, w2, len(hcoeff) - 1)
    profile = np.zeros_like(x)
    for order, coefficient in enumerate(hcoeff):
        polynomial = hermitenorm(order)
        powers = polynomial.c[::-1]
        integral = sum(
            value * integrals[power] for power, value in enumerate(powers)
        )
        profile += coefficient * integral / np.sqrt(
            factorial(order) * 2 * np.pi
        )
    if wing_values.size:
        if wing_type not in (1, 2) or wing_values.size < 2:
            raise NotImplementedError(
                f"LSF wing profile type {wing_type} is not implemented"
            )
        wing_sigma = wing_values[1]
        ww1 = (x - 0.5 * binsize - center) / wing_sigma
        ww2 = (x + 0.5 * binsize - center) / wing_sigma
        if wing_type == 1:
            profile += 0.5 * wing_norm * (
                erf(ww2 / np.sqrt(2)) - erf(ww1 / np.sqrt(2))
            )
        else:  # Lorentzian, as IDL profwingsbin
            profile += wing_norm * (np.arctan(ww2) - np.arctan(ww1)) / np.pi
    return profile


def _grow_mask(mask: np.ndarray) -> np.ndarray:
    """IDL ``mask = convol(mask, indgen(5)); mask = mask/(mask>1)``.

    CONVOL correlates with the kernel [0,1,2,3,4] centred on the pixel, so a
    flagged pixel at j flags pixels j-2..j+1 (weight 0 for the j+2 neighbour).
    Without an edge keyword CONVOL sets the first and last two outputs to 0.
    """
    flags = mask.astype(np.int64)
    n = flags.size
    grown = np.zeros(n, dtype=bool)
    for offset, weight in zip(range(-2, 3), range(5)):
        if weight == 0:
            continue
        shifted = np.zeros(n, dtype=bool)
        lo, hi = max(0, -offset), min(n, n - offset)
        shifted[lo:hi] = flags[lo + offset:hi + offset] > 0
        grown |= shifted
    grown[:2] = False
    grown[n - 2:] = False
    return grown


def _continuum_removed(flux: np.ndarray) -> np.ndarray:
    """Continuum-subtracted sky spectrum, as ``APSKYSUB_SKYLINEFIT``.

    Three passes of a 101-pixel ``MEDFILT1D(/edge)``: the second and third
    ignore pixels more than 2 ``mad()`` from the previous continuum (grown by
    the IDL kernel), so the sky lines do not pull the continuum up.
    """
    flux = np.asarray(flux, dtype=np.float64)
    med0 = numerics.idl_medfilt1d(flux, 101, edge_copy=1)
    sig1 = numerics.mad(flux)
    temporary = flux.copy()
    temporary[_grow_mask(np.abs(flux - med0) > 2 * sig1)] = np.nan
    med1 = numerics.idl_medfilt1d(temporary, 101, edge_copy=1)
    temporary = flux.copy()
    temporary[_grow_mask(np.abs(flux - med1) > 2 * sig1)] = np.nan
    med2 = numerics.idl_medfilt1d(temporary, 101, edge_copy=1)
    return flux - med2


def fit_sky_lines(
    chips: list[Any],
    sky_rows: np.ndarray,
    lines: list[AirglowLine],
    field,
) -> list[MeasuredSkyLine]:
    """Measure the airglow lines in each sky fiber.

    For every line on each chip, the flux and a center offset (within +-3
    pixels) are fit with the fiber's LSF held fixed.

    Parameters
    ----------
    chips : list
        The three chips of the exposure (flux, err, wavelength, lsfcoef).
    sky_rows : ndarray of int
        Detector rows of the sky fibers.
    lines : list of AirglowLine
        Line list.
    field : callable
        ``field(chip, name)`` returns a chip array (e.g. :func:`getattr`).

    Returns
    -------
    measurements : list of MeasuredSkyLine
    """

    measurements: list[MeasuredSkyLine] = []
    for sky_number, row in enumerate(sky_rows):
        for chip_index, chip in enumerate(chips):
            flux = np.asarray(field(chip, "flux"), dtype=np.float64)[row]
            error = np.asarray(field(chip, "err"), dtype=np.float64)[row].copy()
            wavelength = np.asarray(field(chip, "wavelength"), dtype=np.float64)[row]
            lsfcoef = np.asarray(field(chip, "lsfcoef"), dtype=np.float64)[row]
            clean = _continuum_removed(flux)
            # IDL: sig = MAD(shift(flux,1)-flux, /zero)
            difference = np.roll(flux, 1) - flux
            difference_scatter = numerics.mad(difference, zero=True)
            median_error = np.median(error)
            added_error = np.sqrt(
                max(difference_scatter**2 - median_error**2, 0.0)
            )
            if added_error > 5:
                error = np.sqrt(error**2 + added_error**2)
            order = np.argsort(wavelength)
            pixel = np.arange(wavelength.size, dtype=np.float64)
            for line in lines:
                if not np.nanmin(wavelength) <= line.wave <= np.nanmax(wavelength):
                    continue
                center0 = float(np.interp(line.wave, wavelength[order], pixel[order]))
                use = np.flatnonzero(np.abs(pixel - center0) < 16)
                if use.size < 7:
                    continue

                def model(x, amplitude, center):
                    if line.doublet:
                        dw = np.median(np.abs(np.diff(wavelength)))
                        separation = line.separation / dw
                        return amplitude * (
                            lsf_gh(x, center - 0.5 * separation, lsfcoef)
                            + lsf_gh(x, center + 0.5 * separation, lsfcoef)
                        )
                    return amplitude * lsf_gh(x, center, lsfcoef)

                sigma = np.maximum(error[use], 1.0)
                initial = max(float(clean[int(round(center0))]), 1.0)
                try:
                    pars, covariance = curve_fit(
                        model,
                        pixel[use],
                        clean[use],
                        p0=(initial, center0),
                        sigma=sigma,
                        absolute_sigma=True,
                        bounds=((0, center0 - 3), (np.inf, center0 + 3)),
                        maxfev=10_000,
                    )
                    perror = np.sqrt(np.maximum(np.diag(covariance), 0))
                    fitted_wave = float(
                        np.interp(pars[1], pixel[order], wavelength[order])
                    )
                    measurements.append(
                        MeasuredSkyLine(
                            sky_number,
                            int(row),
                            chip_index,
                            line.id,
                            line.wave,
                            line.species,
                            float(pars[0]),
                            float(perror[0]),
                            fitted_wave,
                            1,
                        )
                    )
                except (RuntimeError, ValueError, FloatingPointError):
                    continue
    return measurements


def _weighted_location(
    values: np.ndarray, errors: np.ndarray, floor: float | None = None
) -> tuple[float, float]:
    """Weighted mean and scatter of ``values`` after a 3-sigma cut.

    IDL: ``sig0 = MAD(values) [> floor]``, keep ``|values - median| < 3*sig0``.
    The line-flux ratios use ``floor=1``; the fiber flux fractions none.
    """
    center = numerics.median(values, even=True)
    mad = numerics.mad(values)
    if floor is not None:
        mad = max(mad, floor)
    good = np.abs(values - center) < 3 * mad
    valid_error = np.isfinite(errors) & (errors > 0)
    good &= valid_error
    if np.any(good):
        weights = 1.0 / errors[good] ** 2
        mean = float(np.sum(values[good] * weights) / np.sum(weights))
        scatter = float(np.sqrt(np.sum(weights * (values[good] - mean) ** 2) / np.sum(weights)))
        return mean, scatter
    return float(center), float(mad)


def _spatial_fit(
    zeta: np.ndarray, eta: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit an 11-term 2-D polynomial over the plate, as APSKYSUB_AIRGLOWMODEL.

    With fewer than 11 points only the median is used and the scatter is
    ``mad(values - median)``. Otherwise the fit is repeated once without
    points beyond 2.5 ``mad()`` of the residuals, and the scatter is
    ``mad(residual, /zero)``. Returns (coefficients, errors, scatter).
    """
    design = poly2d_basis(zeta, eta)
    if values.size < 11:
        coefficients = np.zeros(11)
        coefficients[0] = np.median(values)
        scatter = numerics.mad(values - coefficients[0])     # IDL MAD(zz-median(zz))
        errors = np.zeros(11)
        errors[0] = scatter
        return coefficients, errors, scatter
    good = np.isfinite(values)
    coefficients, *_ = np.linalg.lstsq(design[good], values[good], rcond=None)
    residual = values - design @ coefficients
    scatter = numerics.mad(residual[good])                    # IDL sig = mad(diff)
    if scatter > 0:
        good &= np.abs(residual) <= 2.5 * scatter
        coefficients, *_ = np.linalg.lstsq(
            design[good], values[good], rcond=None
        )
        residual = values[good] - design[good] @ coefficients
    else:
        residual = residual[good]
    # IDL: sig = MAD(zz-yfit, /zero), taken about zero
    scatter = numerics.mad(residual, zero=True)
    dof = max(np.count_nonzero(good) - 11, 1)
    covariance = np.linalg.pinv(design[good].T @ design[good])
    variance = float(np.sum(residual**2) / dof)
    errors = np.sqrt(np.maximum(np.diag(covariance) * variance, 0))
    return coefficients, errors, scatter


def build_airglow_model(
    measurements: list[MeasuredSkyLine],
    lines: list[AirglowLine],
    sky_rows: np.ndarray,
    zeta: np.ndarray,
    eta: np.ndarray,
) -> AirglowModel:
    """Model the airglow over the plate from the sky-fiber measurements.

    Iterates (up to 11 times, until changes < 0.01%), as IDL
    ``apskysub_airglowmodel``: the median flux of each line over the sky
    fibers after dividing by each fiber's normalization, and each
    fiber's OH and O2 normalization relative to those medians.  Lines
    measured in fewer than half of the sky fibers are dropped.  Each
    species' normalizations are then fit with the 11-term polynomial in
    (zeta, eta).

    Parameters
    ----------
    measurements : list of MeasuredSkyLine
        From :func:`fit_sky_lines`.
    lines : list of AirglowLine
        Line list.
    sky_rows : ndarray of int
        Detector rows of the sky fibers.
    zeta, eta : ndarray
        Focal-plane positions of the sky fibers.

    Returns
    -------
    model : AirglowModel
    """

    species = ("OH", "O2")
    nsky = len(sky_rows)
    norms = np.ones((nsky, len(species)))
    median_flux: dict[int, float] = {}
    line_scatter: dict[int, float] = {}
    line_count: dict[int, int] = {}
    line_lookup = {line.id: line for line in lines}
    threshold = nsky / 2
    previous = None
    # Iterate (at most 11 times, until changes < 0.01%) between per-line median
    # fluxes and per-fiber, per-species normalizations, as
    # APSKYSUB_AIRGLOWMODEL.
    for _ in range(11):
        # Median flux of each line over the sky fibers, after dividing out each
        # fiber's normalization.
        for line_id in sorted({measurement.model_id for measurement in measurements}):
            selected = [
                measurement
                for measurement in measurements
                if measurement.model_id == line_id and measurement.status > 0
            ]
            line_count[line_id] = len(selected)
            if len(selected) <= 1:
                continue
            values = np.asarray(
                [
                    measurement.flux
                    / norms[
                        measurement.skyfiber,
                        species.index(measurement.species),
                    ]
                    for measurement in selected
                ]
            )
            errors = np.asarray(
                [
                    max(measurement.flux_error, 1.0)
                    / norms[
                        measurement.skyfiber,
                        species.index(measurement.species),
                    ]
                    for measurement in selected
                ]
            )
            median_flux[line_id], line_scatter[line_id] = _weighted_location(
                values, errors, floor=1.0
            )
        # Normalization of each sky fiber and species from its lines relative
        # to the medians, using lines seen in more than half the fibers (chip c
        # of fibers above row 200 excluded).
        for species_index, name in enumerate(species):
            for sky_number in range(nsky):
                selected = [
                    measurement
                    for measurement in measurements
                    if measurement.skyfiber == sky_number
                    and measurement.species == name
                    and line_count.get(measurement.model_id, 0) > threshold
                    and not (
                        sky_rows[sky_number] > 200 and measurement.chip >= 2
                    )
                    and measurement.model_id in median_flux
                ]
                if not selected:
                    continue
                fractions = np.asarray(
                    [
                        measurement.flux / median_flux[measurement.model_id]
                        for measurement in selected
                    ]
                )
                errors = np.asarray(
                    [
                        measurement.flux_error / median_flux[measurement.model_id]
                        for measurement in selected
                    ]
                )
                norms[sky_number, species_index], _ = _weighted_location(
                    fractions, errors
                )
                for measurement in selected:
                    measurement.fiber_species_norm = norms[
                        sky_number, species_index
                    ]
        state = np.concatenate(
            ([median_flux.get(line.id, 0) for line in lines], norms.ravel())
        )
        if previous is not None:
            denominator = np.maximum(np.abs(state), 1e-12)
            if np.max(np.abs(state - previous) / denominator * 100) < 0.01:
                break
        previous = state.copy()

    # Spatial (zeta, eta) fit of each species' normalization over the plate.
    coefficients: dict[str, np.ndarray] = {}
    coefficient_errors: dict[str, np.ndarray] = {}
    species_scatter: dict[str, float] = {}
    for species_index, name in enumerate(species):
        if not any(line.species == name for line in lines):
            continue
        result = _spatial_fit(zeta, eta, norms[:, species_index])
        coefficients[name], coefficient_errors[name], species_scatter[name] = result
    used_lines = [
        line
        for line in lines
        if line_count.get(line.id, 0) > threshold and line.id in median_flux
    ]
    return AirglowModel(
        used_lines,
        median_flux,
        line_scatter,
        line_count,
        coefficients,
        coefficient_errors,
        species_scatter,
        measurements,
    )


def synthesize_airglow(
    wavelength: np.ndarray,
    lsfcoef: np.ndarray,
    zeta: float,
    eta: float,
    model: AirglowModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Make the model airglow spectrum of one fiber and chip.

    Each line's flux at (zeta, eta) is placed at its wavelength (two
    components for doublets) with the fiber's LSF, within 50 pixels.

    Parameters
    ----------
    wavelength : ndarray, shape (npix,)
        Wavelengths of the fiber's pixels.  2048 or 4096 (dither-combined)
        pixels.
    lsfcoef : ndarray
        LSF coefficients of the fiber.
    zeta, eta : float
        Focal-plane position of the fiber.
    model : AirglowModel
        From :func:`build_airglow_model`.

    Returns
    -------
    spectrum : ndarray, shape (npix,)
        Model sky.
    error : ndarray, shape (npix,)
        Its error (sum of sqrt of each line's contribution, as IDL).
    """

    wavelength = np.asarray(wavelength, dtype=np.float64)
    pixel = np.arange(wavelength.size, dtype=np.float64)
    order = np.argsort(wavelength)
    output = np.zeros(wavelength.size)
    error = np.zeros(wavelength.size)
    pixel_width = abs(float(np.median(np.diff(wavelength))))
    scale = 2 if wavelength.size == 4096 else 1
    for line in model.lines:
        if not wavelength.min() - 2 <= line.wave <= wavelength.max() + 2:
            continue
        spatial = evaluate_poly2d(
            zeta, eta, model.species_coefficients[line.species]
        )
        flux = model.median_flux[line.id] * float(spatial)
        centers = [line.wave]
        if line.doublet:
            centers = [
                line.wave - 0.5 * line.separation,
                line.wave + 0.5 * line.separation,
            ]
        for wave_center in centers:
            center = float(
                np.interp(wave_center, wavelength[order], pixel[order])
            ) * scale
            use = np.flatnonzero(abs(wavelength - wave_center) <= 50 * pixel_width)
            if use.size == 0:
                continue
            profile = lsf_gh(pixel[use] * scale, center, lsfcoef)
            contribution = flux * profile
            output[use] += contribution
            # Preserve the IDL accumulation, which adds sqrt(line) directly.
            error[use] += np.sqrt(np.maximum(contribution, 0))
    return output, error
