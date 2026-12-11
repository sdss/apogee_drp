"""Approximate flux calibration of visit spectra (IDL ``ap1dfluxing.pro``).

``BADMASK`` (16639 = 0x40FF) are the PIXMASK bits counted as bad.
``H_ZEROPOINT_FLAMBDA`` is the flux density (erg/s/cm^2/A) of an H = 0
star, used to set the absolute level.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from .io import BADERR
from .models import ChipFrame, VisitFrame
from ...utils import idl
from ...utils.numerics import idl_robust_poly_fit

BADMASK = 16639
H_ZEROPOINT_FLAMBDA = 1.133e-10


def _column(fiberdata: Any, name: str) -> np.ndarray:
    """Return a fiber-table column (item or attribute access) as an array."""
    try:
        return np.asarray(fiberdata[name])
    except (KeyError, IndexError, TypeError, ValueError):
        return np.asarray(getattr(fiberdata, name))


def _validate_frame(frame: VisitFrame) -> tuple[list[ChipFrame], int, int]:
    """Check every chip has err/mask/wavelength/sky arrays of the flux shape;
    return (chips, nfiber, npix).
    """
    frame.validate()
    chips = list(frame)
    shape = chips[0].flux.shape
    for chip in chips:
        for name in ("err", "mask", "wavelength", "sky", "skyerr"):
            value = getattr(chip, name)
            if value is None or np.asarray(value).shape != shape:
                raise ValueError(f"{name} must have the same shape as flux")
    return chips, shape[0], shape[1]


def _fiber_rows(fiberid: np.ndarray, nfibers: int) -> np.ndarray:
    """Detector rows (300 - fiberid) of the given fibers; raise if outside the
    frame.
    """
    rows = 300 - np.asarray(fiberid, dtype=int)
    if np.any((rows < 0) | (rows >= nfibers)):
        raise ValueError("plugmap fiber IDs are outside the frame")
    return rows


def _add_header_metadata(
    chips: list[ChipFrame], coefficients: np.ndarray, telluric_fibers: np.ndarray
) -> None:
    """Record the AP1DFLUXING fit (coefficients and telluric fibers) in the
    chip headers.
    """
    history = (
        "AP1DFLUXING: 5th order polynomial fit to telluric stars",
        "AP1DFLUXING: fit to log10 flux",
        "AP1DFLUXING: x = wavelength(A) - 16000.0",
        f"AP1DFLUXING: {telluric_fibers.size} telluric stars",
        "AP1DFLUXING: " + ",".join(str(value) for value in telluric_fibers),
    )
    for chip in chips:
        header = chip.header
        if hasattr(header, "add_history"):
            for line in history:
                header.add_history(line)
        elif isinstance(header, dict):
            old = header.get("HISTORY", [])
            if isinstance(old, str):
                old = [old]
            header["HISTORY"] = [*old, *history]
        for index, coefficient in enumerate(coefficients, start=1):
            key = f"FLXPAR{index}"
            if isinstance(header, dict):
                header[key] = float(coefficient)
            else:
                header[key] = float(coefficient)


def _fit_relative_response(
    chips: list[ChipFrame],
    telluric_rows: np.ndarray,
    telluric_fibers: np.ndarray,
    npix: int,
) -> np.ndarray:
    """Fit the AP1DFLUXING relative response from the telluric stars.

    Every 10th pixel (100 from each edge) of each star is used. A 5th-order
    polynomial in wavelength - 16000 A is first fit to the median spectrum
    (IDL ROBUST_POLY_FIT), outliers beyond 3 mad (at least 0.1 dex) are
    rejected per star, and the final fit solves for the shared polynomial
    plus one log offset per star. Returns the polynomial coefficients.
    """
    xlo = 100
    xhi = (npix // 10) * 10 - 100
    sample_pixels = np.arange(xlo, xhi + 1, 10)
    nppix = sample_pixels.size
    if nppix < 7:
        raise ValueError("spectra are too short for AP1DFLUXING response fit")

    medflux = np.empty((3, nppix, telluric_rows.size), dtype=np.float64)
    for chip_index, chip in enumerate(chips):
        flux = np.asarray(chip.flux, dtype=np.float64)
        blocks = flux[telluric_rows, xlo : xhi + 10].reshape(
            telluric_rows.size, nppix, 10
        )
        medflux[chip_index] = np.median(blocks, axis=2).T
    with np.errstate(divide="ignore", invalid="ignore"):
        logmedflux = np.log10(medflux)
    star_offsets = np.nanmedian(logmedflux, axis=(0, 1))
    delta = logmedflux - star_offsets[None, None, :]
    initial_flux = np.nanmedian(delta, axis=2)
    center_row = min(150, chips[0].flux.shape[0] - 1)
    initial_x = np.stack(
        [
            np.asarray(chip.wavelength, dtype=np.float64)[
                center_row, sample_pixels
            ]
            - 16000.0
            for chip in chips
        ]
    )
    # IDL: coef = robust_poly_fit(x, f, 5) on the finite median spectrum
    usable = np.isfinite(initial_x) & np.isfinite(initial_flux)
    initial_coefficients = idl_robust_poly_fit(
        initial_x[usable], initial_flux[usable], 5
    )

    design_parts: list[np.ndarray] = []
    value_parts: list[np.ndarray] = []
    for star_index, row in enumerate(telluric_rows):
        for chip in chips:
            wavelength = np.asarray(chip.wavelength, dtype=np.float64)[
                row, sample_pixels
            ]
            x = wavelength - 16000.0
            block = np.zeros((nppix, 5 + telluric_rows.size), dtype=np.float64)
            block[:, :5] = np.column_stack([x**5, x**4, x**3, x**2, x])
            block[:, 5 + star_index] = 1.0
            with np.errstate(divide="ignore", invalid="ignore"):
                logflux = np.log10(
                    np.asarray(chip.flux, dtype=np.float64)[
                        row, sample_pixels
                    ]
                )
            model = (
                np.polynomial.polynomial.polyval(x, initial_coefficients)
                + star_offsets[star_index]
            )
            # IDL: thresh = 3*mad(flx-modelflx) > 0.1  (mad includes 1.4826)
            threshold = max(3.0 * idl.mad(logflux - model), 0.1)
            logflux[np.abs(logflux - model) > threshold] = np.nan
            design_parts.append(block)
            value_parts.append(logflux)

    design = np.concatenate(design_parts)
    values = np.concatenate(value_parts)
    finite = np.isfinite(values) & np.all(np.isfinite(design), axis=1)
    if np.count_nonzero(finite) < design.shape[1]:
        raise ValueError("too few valid telluric samples for response fit")
    # The raw x**5 column is about 10**15 larger than a star-intercept column.
    # Column scaling leaves the mathematical model unchanged while avoiding
    # numerical rank loss in LAPACK.
    fit_design = design[finite]
    scales = np.linalg.norm(fit_design, axis=0)
    scales[scales == 0] = 1.0
    scaled_parameters, *_ = np.linalg.lstsq(
        fit_design / scales, values[finite], rcond=None
    )
    parameters = scaled_parameters / scales

    coefficients = parameters[:5]
    for chip in chips:
        wavelength = np.asarray(chip.wavelength, dtype=np.float64)
        x = wavelength - 16000.0
        log_response = sum(
            coefficients[index] * x ** (5 - index) for index in range(5)
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_response += 4.0 * np.log10(wavelength / 16000.0)
            response = 10.0**log_response
        if np.any(~np.isfinite(response) | (response <= 0)):
            raise ValueError("relative response is non-finite or non-positive")
        for name in ("flux", "err", "sky", "skyerr"):
            original = np.asarray(getattr(chip, name))
            bad_error = (original == BADERR) if name == "err" else None
            calibrated = original / response
            if bad_error is not None:
                calibrated[bad_error] = BADERR
            setattr(chip, name, calibrated.astype(original.dtype, copy=False))

    _add_header_metadata(chips, coefficients, telluric_fibers)
    return np.asarray(coefficients, dtype=np.float64)


def _set_fluxnorm(chips: list[ChipFrame], value: float) -> None:
    """Set the FLUXNORM header card on all chips."""
    for chip in chips:
        header = chip.header
        if isinstance(header, dict):
            header["FLUXNORM"] = float(value)
        else:
            header["FLUXNORM"] = (float(value), "median flux normalization factor")


def flux_calibrate(
    frame: VisitFrame,
    plugmap: Any,
    *,
    badmask: int = BADMASK,
    copy_frame: bool = True,
) -> VisitFrame:
    """Put the visit spectra on an approximate flux scale (IDL ``ap1dfluxing``).

    1. Relative response (shape with wavelength): the hot telluric
       standards (objtype HOT_STD) are assumed to follow a Rayleigh-Jeans
       spectrum, proportional to lambda**-4.  Stars are used only if, on
       every chip, fewer than 500 pixels have a ``badmask`` bit, all
       wavelengths are within 15000-17100 A and at least half the pixels
       have positive flux.  A 5th-order polynomial in (lambda - 16000 A)
       for log10 of the response, shared by all stars, plus one offset
       per star, is fit to every 10th pixel with outlier rejection.  All
       fibers are divided by the response.  Skipped if there are no good
       standards.
    2. Absolute level: for each star, norm = 10**(-0.4 H) x
       ``H_ZEROPOINT_FLAMBDA`` / (median chip-b counts - median sky-fiber
       counts), if H < 30 and the counts exceed the sky by > 100.  Stars
       without a norm, and the sky fibers, get the median norm.  Flux,
       error and sky of each fiber are multiplied by its norm.

    Errors equal to ``BADERR`` are kept as ``BADERR``.

    Parameters
    ----------
    frame : VisitFrame
        Combined visit spectra with wavelengths.
    plugmap : dict or object
        Plugmap with ``fiberdata`` (spectrographid, holetype, objtype,
        fiberid, and mag with H as the second entry).
    badmask : int, optional, keyword-only
        PIXMASK bits counted as bad when choosing standards.  Default
        ``BADMASK``.
    copy_frame : bool, optional, keyword-only
        Work on a copy.  Default True; False changes ``frame`` in place.

    Returns
    -------
    calibrated : VisitFrame
        Spectra in approximately erg/s/cm^2/A.  ``metadata["fluxcorr"]``
        has each row's norm (0 for unused rows); the headers get FLUXNORM
        (median norm) and the response coefficients and standards used.

    Raises
    ------
    ValueError
        If the plugmap columns are inconsistent, mag lacks H, there are
        too few standard-star samples, or the response is not positive.
    """

    original_chips, nfibers, npix = _validate_frame(frame)
    output = copy.deepcopy(frame) if copy_frame else frame
    chips, _, _ = _validate_frame(output)
    fiberdata = plugmap["fiberdata"] if isinstance(plugmap, dict) else plugmap.fiberdata
    spectrograph = _column(fiberdata, "spectrographid").astype(int)
    holetype = np.char.upper(_column(fiberdata, "holetype").astype(str))
    objtype = np.char.upper(_column(fiberdata, "objtype").astype(str))
    fiberid = _column(fiberdata, "fiberid").astype(int)
    magnitude = np.asarray(_column(fiberdata, "mag"), dtype=np.float64)
    if magnitude.ndim != 2 or magnitude.shape[1] < 2:
        raise ValueError("plugmap fiberdata.mag must contain J and H magnitudes")
    nrows = fiberid.size
    if not all(array.size == nrows for array in (spectrograph, holetype, objtype)):
        raise ValueError("plugmap fiberdata columns have inconsistent lengths")

    # Telluric (hot) standards that pass the AP1DFLUXING checks define the
    # relative response.
    hot = (
        (spectrograph == 2) & (holetype == "OBJECT") & (objtype == "HOT_STD")
    )
    hot_indices = np.flatnonzero(hot)
    good_telluric_fibers: list[int] = []
    for index in hot_indices:
        # ap1dfluxing.pro: every chip needs <500 masked pixels, all
        # wavelengths within 15000-17100 A, and >= half the pixels with
        # finite, positive flux.
        row = _fiber_rows(np.asarray([fiberid[index]]), nfibers)[0]
        reason = ""
        for ichip, chip in enumerate(chips):
            mask = np.asarray(chip.mask)[row]
            wave = np.asarray(chip.wavelength)[row]
            flux = np.asarray(chip.flux)[row]
            if np.count_nonzero((mask.astype(np.int64) & int(badmask)) > 0) >= 500:
                reason += f" chip{ichip}:mask"
            if np.any(~np.isfinite(wave) | (wave < 15000.0) | (wave > 17100.0)):
                reason += f" chip{ichip}:wave"
            if np.count_nonzero(np.isfinite(flux) & (flux > 0)) < 0.5 * npix:
                reason += f" chip{ichip}:flux"
        if reason:
            print(f"Skipping telluric star fiber {int(fiberid[index])}:{reason}")
        else:
            good_telluric_fibers.append(int(fiberid[index]))
    telluric_fibers = np.asarray(good_telluric_fibers, dtype=int)
    if telluric_fibers.size:
        telluric_rows = _fiber_rows(telluric_fibers, nfibers)
        _fit_relative_response(
            chips, telluric_rows, telluric_fibers, npix
        )

    # Median sky level on chip b, subtracted before the absolute normalization.
    sky_selection = (
        (spectrograph == 2) & (holetype == "OBJECT") & (objtype == "SKY")
    )
    sky_indices = np.flatnonzero(sky_selection)
    if sky_indices.size:
        sky_rows = _fiber_rows(fiberid[sky_indices], nfibers)
        medsky = float(
            np.median(np.asarray(original_chips[1].flux)[sky_rows])
        )
    else:
        medsky = 0.0

    # Absolute normalization of each star: H-band flux density (10**(-0.4 H)
    # times the H zero point) over its sky-subtracted median counts.
    object_selection = (
        (spectrograph == 2) & (holetype == "OBJECT") & (objtype != "SKY")
    )
    object_indices = np.flatnonzero(object_selection)
    norms = np.full(object_indices.size, np.nan, dtype=np.float64)
    for position, index in enumerate(object_indices):
        fiber = fiberid[index]
        if 0 < fiber <= 300:
            row = _fiber_rows(np.asarray([fiber]), nfibers)[0]
            hmag = magnitude[index, 1]
            medflux = float(
                np.median(np.asarray(original_chips[1].flux)[row])
            )
            if hmag != 0 and hmag < 30 and medflux - medsky > 100:
                denominator = max(medflux - medsky, 1.0)
                norms[position] = (
                    10.0 ** (-0.4 * hmag)
                    * H_ZEROPOINT_FLAMBDA
                    / denominator
                )
    finite_norms = norms[np.isfinite(norms)]
    mednorm = float(np.median(finite_norms)) if finite_norms.size else 1.0
    fluxcorr = np.zeros(nfibers, dtype=np.float32)

    # Scale flux, error and sky of each star by its norm (the median norm when
    # it has none); BADERR stays BADERR.
    for position, index in enumerate(object_indices):
        fiber = fiberid[index]
        if not (0 < fiber <= 300):
            continue
        row = _fiber_rows(np.asarray([fiber]), nfibers)[0]
        norm = norms[position] if np.isfinite(norms[position]) else mednorm
        fluxcorr[row] = np.float32(norm)
        for chip in chips:
            for name in ("flux", "err", "sky", "skyerr"):
                original = np.asarray(getattr(chip, name))
                bad_error = (original[row] == BADERR) if name == "err" else None
                original[row] *= norm
                if bad_error is not None:
                    original[row, bad_error] = BADERR

    # Sky fibers get the median norm.
    for index in sky_indices:
        fiber = fiberid[index]
        if not (0 < fiber <= 300):
            continue
        row = _fiber_rows(np.asarray([fiber]), nfibers)[0]
        fluxcorr[row] = np.float32(mednorm)
        for chip in chips:
            for name in ("flux", "err", "sky", "skyerr"):
                original = np.asarray(getattr(chip, name))
                bad_error = (original[row] == BADERR) if name == "err" else None
                original[row] *= mednorm
                if bad_error is not None:
                    original[row, bad_error] = BADERR

    _set_fluxnorm(chips, mednorm)
    output.metadata["fluxcorr"] = fluxcorr
    return output
