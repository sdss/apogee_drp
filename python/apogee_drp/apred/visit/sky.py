"""Sky subtraction of visit exposures (IDL ``apskysub.pro``).

The production method (``method="nearest"``) subtracts, from each fiber,
an average of the nearest sky fibers with the sky lines scaled to the
fiber.  Alternatives: a plate-wide model of the airglow lines
(``"airglow"``, :mod:`.airglow`), and the sky fibers nearest in detector
row with a least-squares scale, optionally with an LSF-corrected line
model (``"rows"`` and ``"hybrid"``, :mod:`.skyhybrid`).  The pipeline's
choice is :func:`apogee_drp.skysub_method` (default ``"nearest"``).
``BADMASK`` (16639 = 0x40FF) are the PIXMASK bits treated as bad.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter, uniform_filter1d

from ...utils import numerics
from ...utils.bitmask import PixelBitMask
from .output import BADERR
from ...datamodel.frame import Frame
from . import skyhybrid
from .airglow import (
    AirglowModel,
    build_airglow_model,
    fit_sky_lines,
    load_airglow_lines,
    synthesize_airglow,
)

BADMASK = 16639
BITS = PixelBitMask()

#: Methods of :func:`sky_subtract`; ``suboption`` 1 and 2 are the first two.
METHODS = ("nearest", "airglow", "rows", "hybrid")

#: ``rows``/``hybrid`` need this many sky fibers, else the production
#: method is used (1-m and single-fiber plans).
MIN_ROW_SKIES = 3


@dataclass
class SkyMetrics:
    """Quality of the sky subtraction, measured on the sky fibers.

    Written to the headers as the cards in brackets.

    Attributes
    ----------
    nskies : int
        Number of sky fibers (NSKIES).
    median_sky : float
        Median sky level (SKYMED).
    median_abs_residual : float
        Median absolute residual of the sky fibers after subtraction
        (SMEDABS).
    line_rms : float
        RMS of the residuals in the sky lines (SLNRMS).
    line_zrms : float
        Same, relative to the sky (SLNZRMS).
    full_rms : float
        RMS of all residuals (SFULRMS).
    """
    nskies: int
    median_sky: float
    median_abs_residual: float
    line_rms: float
    line_zrms: float
    full_rms: float


def _validate(frame: Frame) -> tuple[list[Any], int, int]:
    """Check the three chips have flux, err, mask and wavelength arrays of
    one 2-D shape; return (chips, nfiber, npix).
    """
    chips = list(frame)
    shape = None
    for chip in chips:
        flux = np.asarray(chip.flux)
        if flux.ndim != 2:
            raise ValueError("flux must have [fiber, pixel] shape")
        if shape is None:
            shape = flux.shape
        elif flux.shape != shape:
            raise ValueError("all chips must have the same flux shape")
        for name in ("err", "mask", "wavelength"):
            if np.asarray(getattr(chip, name)).shape != flux.shape:
                raise ValueError(f"{name} must have the same shape as flux")
    assert shape is not None
    return chips, shape[0], shape[1]


def _spherical_distance(ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float) -> np.ndarray:
    """Angular distance in degrees from (ra0, dec0) to each (ra, dec)."""
    ra1, dec1 = np.deg2rad(ra), np.deg2rad(dec)
    ra0, dec0 = np.deg2rad(ra0), np.deg2rad(dec0)
    cosine = np.sin(dec1) * np.sin(dec0) + np.cos(dec1) * np.cos(dec0) * np.cos(ra1 - ra0)
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))




def _fiber_positions(fiberdata: Any) -> tuple[np.ndarray, np.ndarray]:
    """Positions of the fibers on the sky, for ranking the sky fibers.

    ``raobs``/``decobs`` are where the fiber was placed.  ``ra``/``dec`` come
    from the target catalog, so sky fibers and unmatched targets only have a
    placeholder (999999.9) there.  They are used for fibers without a valid
    observed position (1-m plans, old apPlateData files).

    Parameters
    ----------
    fiberdata : structured array, Table or dict of arrays
        Fiber table with ``ra`` and ``dec`` and, if available, ``raobs`` and
        ``decobs`` [deg].

    Returns
    -------
    ra, dec : ndarray of float, shape (nfiber,)
        Positions [deg]; NaN for fibers without any valid position.
    """
    dtype = getattr(fiberdata, "dtype", None)
    names = list(fiberdata) if dtype is None else dtype.names
    ra = np.full(len(fiberdata["ra"]), np.nan)
    dec = np.full(len(fiberdata["ra"]), np.nan)
    for racol, deccol in (("ra", "dec"), ("raobs", "decobs")):
        if racol not in names or deccol not in names:
            continue
        alpha = np.asarray(fiberdata[racol], dtype=float)
        delta = np.asarray(fiberdata[deccol], dtype=float)
        # (0, 0) is an unfilled row
        valid = (
            (alpha >= 0) & (alpha <= 360) & (np.abs(delta) <= 90)
            & ((alpha != 0) | (delta != 0))
        )
        ra[valid], dec[valid] = alpha[valid], delta[valid]
    return ra, dec


def _nearest_skies(
    candidates: np.ndarray, target: int, ra: np.ndarray, dec: np.ndarray, count: int = 5
) -> np.ndarray:
    """The ``count`` sky fibers closest on the sky to one fiber.

    Parameters
    ----------
    candidates : ndarray of int
        Fiber-table indices of the usable sky fibers.
    target : int
        Fiber-table index of the fiber; it is never chosen itself.
    ra, dec : ndarray of float
        Positions of all fibers [deg], NaN where unknown
        (:func:`_fiber_positions`).
    count : int, optional
        Number of sky fibers to return.  Default 5.

    Returns
    -------
    chosen : ndarray of int
        Fiber-table indices, closest first.  Fibers without a position come
        last, in table order.
    """
    others = candidates[candidates != target]
    distances = _spherical_distance(ra[others], dec[others], ra[target], dec[target])
    return others[np.argsort(distances, kind="stable")[:count]]


def _interpolate_sky(
    wavelength: np.ndarray,
    sky_wavelength: np.ndarray,
    sky_flux: np.ndarray,
    sky_error: np.ndarray,
    sky_bad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate a sky spectrum onto another fiber's wavelengths (cubic
    spline of flux, error and bad-pixel fraction; duplicate wavelengths
    dropped).
    """
    order = np.argsort(sky_wavelength)
    swave = np.asarray(sky_wavelength, dtype=np.float64)[order]
    unique = np.concatenate(([True], np.diff(swave) > 0))
    swave = swave[unique]
    sflux = np.asarray(sky_flux, dtype=np.float64)[order][unique]
    serr = np.asarray(sky_error, dtype=np.float64)[order][unique]
    sbad = np.asarray(sky_bad, dtype=np.float64)[order][unique]
    output = np.zeros(wavelength.size, dtype=np.float64)
    error = np.full(wavelength.size, np.nanmedian(serr), dtype=np.float64)
    bad = np.ones(wavelength.size, dtype=np.float64)
    inside = (
        np.isfinite(wavelength)
        & (wavelength >= swave[0])
        & (wavelength <= swave[-1])
    )
    if swave.size >= 4 and np.any(inside):
        output[inside] = CubicSpline(swave, sflux)(wavelength[inside])
        error[inside] = CubicSpline(swave, serr)(wavelength[inside])
        bad[inside] = CubicSpline(swave, sbad)(wavelength[inside])
    return output, error, bad


def _adjacent_is_faint(
    candidate_index: int,
    threshold: float,
    fiberid: np.ndarray,
    spectrograph: np.ndarray,
    magnitude: np.ndarray,
) -> bool:
    """True unless a neighbouring fiber (fiberid +/- 1) holds a star brighter
    than ``threshold`` in H, whose light could leak into the sky fiber.
    """
    candidate = fiberid[candidate_index]
    for neighbor in (candidate + 1, candidate - 1):
        found = np.flatnonzero((spectrograph == 2) & (fiberid == neighbor))
        if found.size and magnitude[int(found[0]), 1] <= threshold:
            return False
    return True


def _candidate_skies(
    target_fiber: int,
    sky_indices: np.ndarray,
    fiberid: np.ndarray,
    spectrograph: np.ndarray,
    magnitude: np.ndarray,
) -> np.ndarray:
    """Sky fibers usable for one target, as APSKYSUB picks them.

    Sky fibers within 75 fiber numbers whose neighbours are fainter than H =
    9.5; the limit is lowered in steps until at least two qualify (or it
    reaches 5).
    """
    nearby = sky_indices[np.abs(fiberid[sky_indices] - target_fiber) < 75]
    if nearby.size == 0:
        return nearby
    threshold = 9.5
    accepted = np.array([], dtype=int)
    while accepted.size <= 1 and threshold > 5:
        accepted = np.asarray(
            [
                index
                for index in nearby
                if _adjacent_is_faint(
                    int(index), threshold, fiberid, spectrograph, magnitude
                )
            ],
            dtype=int,
        )
        threshold -= 0.25
    return np.unique(accepted) if threshold > 5 else np.array([], dtype=int)


def _skyline_pixels(
    flux: np.ndarray,
    sky: np.ndarray,
    *,
    width: int = 5,
    threshold: float = 1.5,
    minimum: float = 100.0,
) -> np.ndarray:
    """Pixels where the smoothed sky exceeds ``threshold`` times the continuum
    of the object (and at least ``minimum``): the sky-line pixels.
    """
    smoothed_sky = uniform_filter1d(
        sky - np.median(sky), size=width, mode="nearest"
    )
    continuum = median_filter(flux, size=51, mode="nearest")
    return np.flatnonzero(smoothed_sky > np.maximum(threshold * continuum, minimum))


def _add_header_metrics(chips: list[Any], metrics: SkyMetrics) -> None:
    """Write the sky-subtraction metrics to all chip headers."""
    values = {
        "NSKIES": metrics.nskies,
        "SKYMED": metrics.median_sky,
        "SMEDABS": metrics.median_abs_residual,
        "SLNRMS": metrics.line_rms,
        "SLNZRMS": metrics.line_zrms,
        "SFULRMS": metrics.full_rms,
    }
    for chip in chips:
        header = chip.header
        for key, value in values.items():
            header[key] = value


def _metrics(chips: list[Any], sky_rows: np.ndarray) -> SkyMetrics:
    """Sky-subtraction quality metrics from the residuals of the sky fibers on
    chip b.
    """
    chip = chips[1]
    mask = np.asarray(chip.mask)[sky_rows]
    model = np.asarray(chip.sky)[sky_rows]
    residual = np.asarray(chip.flux)[sky_rows]
    error = np.asarray(chip.err)[sky_rows]
    med = median_filter(residual, size=(1, 51), mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        zresidual = residual / error
    zmed = median_filter(zresidual, size=(1, 51), mode="nearest")
    good = (mask.astype(np.int64) & BADMASK) == 0
    full = residual[good]
    full_rms = float(np.sqrt(np.nanmean(full**2))) if full.size else np.nan
    median_abs = float(np.median(np.median(np.abs(residual), axis=1)))
    line = good & (model > 1000)
    line_values = (residual - med)[line]
    line_zvalues = (zresidual - zmed)[line]
    line_rms = (
        float(np.sqrt(np.nanmean(line_values**2))) if line_values.size else np.nan
    )
    line_zrms = (
        float(np.sqrt(np.nanmean(line_zvalues**2)))
        if line_zvalues.size
        else np.nan
    )
    return SkyMetrics(
        len(sky_rows),
        float(np.median(model)),
        median_abs,
        line_rms,
        line_zrms,
        full_rms,
    )


def _subtract_row_neighbours(
    chips: list[Any],
    source_chips: list[Any],
    plugmap: Any,
    sky_indices: np.ndarray,
    fiberid: np.ndarray,
    spectrograph: np.ndarray,
    magnitude: np.ndarray,
    objtype: np.ndarray,
    nfibers: int,
    *,
    telescope: str,
    correction: str | tuple,
    method: str,
    airglow: Any | None,
) -> bool:
    """``method="rows"``/``"hybrid"`` of :func:`sky_subtract` (in place).

    Returns False, changing nothing, if there are fewer than
    :data:`MIN_ROW_SKIES` usable sky fibers; the caller then uses the
    production method.
    """
    fps = int(plugmap["mjd"]) >= 59556
    fpi_rows = (87, 218) if telescope == "lco25m" else (75, 225)
    # Skies: no bright neighbour (light leaking in), unless that leaves <2.
    faint = np.asarray([
        _adjacent_is_faint(int(i), 9.5, fiberid, spectrograph, magnitude)
        for i in sky_indices], dtype=bool)
    skies = sky_indices[faint] if faint.sum() >= 2 else sky_indices
    sky_rows = 300 - fiberid[skies]
    if fps:
        sky_rows = sky_rows[~np.isin(sky_rows, fpi_rows)]
    sky_rows = sky_rows[(sky_rows >= 0) & (sky_rows < nfibers)]
    if sky_rows.size < MIN_ROW_SKIES:
        return False
    lookup = {
        int(fid): int(index)
        for index, fid in enumerate(fiberid)
        if spectrograph[index] == 2
    }
    targets = [row for row in range(nfibers)
               if lookup.get(300 - row) is not None and not (fps and row in fpi_rows)]
    skies_by_chip = skyhybrid.row_neighbour_sky(
        source_chips, sky_rows, targets, correction=correction,
        telescope=telescope, airglow=airglow)
    nosky_bit = np.int16(BITS.getval("NOSKY"))
    skyline_bit = np.int16(BITS.getval("SIG_SKYLINE"))
    for chip, source_chip, result in zip(chips, source_chips, skies_by_chip):
        header = chip.header
        header["SKYMETH"] = (method, "sky subtraction method")
        header["SKYCORR"] = (result.correction, "sky line-shape correction")
        header["SKYNSKY"] = (int(len(sky_rows)), "sky fibers used")
        if result.correction != "none":
            header["SKYWSCL"] = (float(result.width_scale), "sky LSF width scale")
        if result.note:
            header["SKYNOTE"] = result.note[:60]
        exptime = float(header.get("EXPTIME", 373))
        for row in targets:
            if row not in result.rows:
                continue      # fewer than two usable sky fibers: left alone
            fiber = np.asarray(source_chip.flux)[row].astype(np.float64)
            fiber_error = np.asarray(source_chip.err)[row].astype(np.float64)
            mask = np.asarray(chip.mask)[row]
            sky_spectrum = np.array(result.sky[row], dtype=np.float64)
            sky_error = np.array(result.skyerr[row], dtype=np.float64)
            valid = np.isfinite(sky_spectrum) & np.isfinite(sky_error)
            subtracted = fiber - np.where(valid, sky_spectrum, 0.0)
            combined_error = np.sqrt(fiber_error**2 + np.where(valid, sky_error, 0.0) ** 2)
            subtracted[~valid] = 0
            sky_spectrum[~valid] = 0
            combined_error[~valid] = BADERR
            sky_error[~valid] = BADERR
            mask[~valid] |= nosky_bit
            chip.flux[row] = subtracted
            chip.err[row] = combined_error
            chip.sky[row] = sky_spectrum
            chip.skyerr[row] = sky_error
            chip.skyscale = np.float32(result.scale[row])
            if objtype[lookup[300 - row]] != "SKY":
                high = _skyline_pixels(
                    np.asarray(chip.flux)[row],
                    np.asarray(chip.sky)[row],
                    threshold=1.5,
                    minimum=100 * exptime / 373,
                )
                mask[high] |= skyline_bit
    return True


def sky_subtract(
    frame: Frame,
    plugmap: Any,
    *,
    suboption: int = 1,
    force: bool = False,
    telescope: str = "apo25m",
    sky_selector: Callable[[Any], np.ndarray] | None = None,
    airglow: Any | None = None,
    copy_frame: bool = True,
    return_metrics: bool = False,
    method: str | None = None,
    correction: str | tuple = "auto",
) -> Any | tuple[Any, SkyMetrics] | tuple[Any, SkyMetrics, AirglowModel]:
    """Subtract the sky from every fiber of an exposure (IDL ``apskysub``).

    Sky fibers are those on the APOGEE spectrograph with holetype OBJECT
    and objtype SKY (or chosen by ``sky_selector``).  With ``force`` and
    no sky fibers, the 31 faintest fibers are used.

    ``suboption=1`` (production), for each fiber:

    1. Candidate skies: sky fibers within 75 fiber numbers whose
       neighbors are fainter than H = 9.5 (lowered in steps, down to 5,
       until at least 2 qualify).  Skip the fiber if fewer than 2.  For
       FPS data the FPI fibers (rows 75 and 225; 87 and 218 at LCO) are
       skipped.
    2. Take the 5 closest on the sky (a sky fiber never uses itself),
       interpolate each to this fiber's wavelengths and average them with
       inverse-variance weights.
    3. Split this sky into continuum (251-pixel running median) and lines,
       and scale the lines by the median fiber/sky ratio at the strongest
       sky lines (> 10, 5 or 2 MAD; ratios within 0.5-1.5 when any).
    4. Subtract.  The error is the fiber and sky errors in quadrature.
       Pixels with no sky get flux 0, error ``BADERR`` and NOSKY; in
       star fibers, pixels where the smoothed sky lines exceed 1.5x the
       star's continuum (and 100 counts x EXPTIME/373 s) get SIG_SKYLINE.

    ``method="rows"`` / ``"hybrid"`` (:mod:`.skyhybrid`): sky fibers whose
    neighbours are fainter than H = 9.5 (all sky fibers if fewer than two
    are) are the skies; FPS FPI fibers are neither skies nor targets.  With
    fewer than three skies the production method is used instead (SKYNOTE
    says so).  Each
    fiber gets the clipped mean of the 10 sky fibers nearest in detector
    row (never itself), resampled to its wavelengths, scaled as a whole by
    a least-squares fit to its own sky lines.  ``"hybrid"`` adds the
    line-shape correction ``correction`` (``"auto"``, per chip a/b/c: APO
    LSF/LSF/resampling, LCO none/resampling/resampling;
    :data:`.skyhybrid.AUTO_CORRECTION`).  Errors, NOSKY and
    SIG_SKYLINE as above; SKYMETH and SKYCORR go in the headers.

    ``suboption=2`` (``method="airglow"``): the airglow lines (``airglow`` list) are fit in the
    sky fibers with the Gauss-Hermite LSF, their strength is modeled as a
    2-D polynomial over the focal plane (zeta, eta), and a model sky is
    made and subtracted for each fiber.  The model coefficients go in the
    header as SKPR<species>_<n> and SKER<species>_<n>.

    The quality metrics (:class:`SkyMetrics`) are added to the headers.

    Parameters
    ----------
    frame : Frame
        Exposure with, per chip, flux, err, mask, wavelength, lsfcoef,
        wcoef and header, plus ``shift``.
    plugmap : dict
        Plugmap with ``mjd`` and ``fiberdata`` (fiberid, spectrographid,
        holetype, objtype, ra, dec, mag; zeta and eta for
        ``suboption=2``).
    suboption : {1, 2}, optional, keyword-only
        Method, see above.  Default 1.
    force : bool, optional, keyword-only
        Use the faintest fibers if there are no sky fibers.  Default
        False.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"`` (FPI fiber rows).  Default
        ``"apo25m"``.
    sky_selector : callable, optional, keyword-only
        ``sky_selector(fiberdata) -> bool array`` choosing sky fibers
        instead of objtype SKY.
    airglow : str, Path or table, optional, keyword-only
        Airglow line list for ``suboption=2``.  Default
        ``$APOGEE_DRP_DIR/data/skylines/airglow.txt``.
    copy_frame : bool, optional, keyword-only
        Work on a copy.  Default True; False changes ``frame`` in place.
    return_metrics : bool, optional, keyword-only
        Also return the metrics (and for ``suboption=2`` the airglow
        model).  Default False.
    method : {'nearest', 'airglow', 'rows', 'hybrid'}, optional, keyword-only
        Method; overrides ``suboption`` when given.  Default: from
        ``suboption`` (1 nearest, 2 airglow).
    correction : {'auto', 'lsf', 'resample', 'none'} or tuple, optional, keyword-only
        Line-shape correction of ``method="hybrid"``, for all chips or one
        per chip.  Default ``"auto"``.

    Returns
    -------
    frame : Frame
        Sky-subtracted exposure; each chip also gets ``sky``, ``skyerr``
        and ``skyscale`` (sky-line scale of the last fiber).
    metrics : SkyMetrics
        Only with ``return_metrics``.
    airglow_model : AirglowModel
        Only with ``return_metrics`` and ``suboption=2``.

    Raises
    ------
    ValueError
        If ``suboption`` is not 1 or 2, no airglow list is found, there
        are no sky fibers, the frame is incomplete, or (``suboption=2``)
        no lines could be fit.
    """

    # suboption 1: nearest sky fibers (APSKYSUB default); 2: plate-wide airglow
    # line model.  ``method`` names these and the row-neighbour methods.
    if method is not None:
        method = str(method).strip().lower()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        # rows/hybrid run after the shared sky-fiber selection below.
        suboption = METHODS.index(method) + 1 if method in ("nearest", "airglow") else 1
    if method not in ("rows", "hybrid") and suboption not in (1, 2):
        raise ValueError("suboption must be 1 (nearest) or 2 (line model)")
    if suboption == 2 and airglow is None:
        candidates = []
        if os.environ.get("APOGEE_DRP_DIR"):
            candidates.append(
                Path(os.environ["APOGEE_DRP_DIR"]) / "data/skylines/airglow.txt"
            )
        candidates.append(
            Path(__file__).resolve().parents[4] / "data/skylines/airglow.txt"
        )
        airglow = next((path for path in candidates if path.exists()), None)
        if airglow is None:
            raise ValueError("suboption=2 requires an airglow line list")
    # Read from an untouched copy so already-subtracted fibers never feed later
    # ones.
    source_frame = frame if copy_frame else copy.deepcopy(frame)
    source_chips, nfibers, npix = _validate(source_frame)
    output = copy.deepcopy(frame) if copy_frame else frame
    chips = list(output)
    for chip in chips:
        chip.sky = np.zeros((nfibers, npix), dtype=np.float32)
        chip.skyerr = np.zeros((nfibers, npix), dtype=np.float32)
        chip.skyscale = np.float32(0)

    fiberdata = plugmap["fiberdata"]
    fiberid = np.asarray(fiberdata["fiberid"], dtype=int)
    spectrograph = np.asarray(fiberdata["spectrographid"], dtype=int)
    holetype = np.char.upper(np.asarray(fiberdata["holetype"]).astype(str))
    objtype = np.char.upper(np.asarray(fiberdata["objtype"]).astype(str))
    ra, dec = _fiber_positions(fiberdata)
    magnitude = np.asarray(fiberdata["mag"], dtype=float)
    # Sky fibers: SKY targets of the APOGEE spectrograph.
    if sky_selector is None:
        selected_sky = objtype == "SKY"
    else:
        selected_sky = np.asarray(sky_selector(fiberdata), dtype=bool)
    sky_indices = np.flatnonzero(
        (spectrograph == 2) & (holetype == "OBJECT") & selected_sky
    )
    # /force without sky fibers: use the 31 faintest fibers (median chip-b
    # flux) as skies.
    if sky_indices.size == 0 and force:
        middle = np.asarray(source_chips[1].flux)
        lo, hi = min(900, npix - 1), min(1101, npix)
        med = np.median(middle[:, lo:hi], axis=1)
        plug_rows = 300 - fiberid
        valid = (
            (spectrograph == 2)
            & (holetype == "OBJECT")
            & (plug_rows >= 0)
            & (plug_rows < nfibers)
        )
        order = np.argsort(med[plug_rows[valid]])
        valid_indices = np.flatnonzero(valid)
        sky_indices = valid_indices[order[: min(31, order.size)]]
    if sky_indices.size == 0:
        raise ValueError("no sky fibers; sky subtraction cannot be performed")
    sky_rows = 300 - fiberid[sky_indices]
    if np.any((sky_rows < 0) | (sky_rows >= nfibers)):
        raise ValueError("sky fiber IDs are outside the frame")

    # Airglow-model branch: fit the sky lines in the sky fibers, model their
    # plate-wide variation, and subtract a synthesized sky from every fiber.
    if suboption == 2:
        lines = load_airglow_lines(airglow)
        measurements = fit_sky_lines(source_chips, sky_rows, lines, getattr)
        if not measurements:
            raise ValueError("no airglow lines could be fitted in the sky fibers")
        zeta = np.asarray(fiberdata["zeta"], dtype=np.float64)[sky_indices]
        eta = np.asarray(fiberdata["eta"], dtype=np.float64)[sky_indices]
        airglow_model = build_airglow_model(
            measurements, lines, sky_rows, zeta, eta
        )
        if not airglow_model.lines:
            raise ValueError("no airglow line was detected in enough sky fibers")
        lookup = {
            int(fid): int(index)
            for index, fid in enumerate(fiberid)
            if spectrograph[index] == 2
        }
        all_zeta = np.asarray(fiberdata["zeta"], dtype=np.float64)
        all_eta = np.asarray(fiberdata["eta"], dtype=np.float64)
        for row in range(nfibers):
            plug_index = lookup.get(300 - row)
            if plug_index is None:
                continue
            for chip, source_chip in zip(chips, source_chips):
                model_spectrum, model_error = synthesize_airglow(
                    np.asarray(source_chip.wavelength)[row],
                    np.asarray(source_chip.lsfcoef)[row],
                    all_zeta[plug_index],
                    all_eta[plug_index],
                    airglow_model,
                )
                source_flux = np.asarray(source_chip.flux)[row]
                chip.flux[row] = source_flux - model_spectrum
                chip.sky[row] = model_spectrum
                chip.skyerr[row] = model_error
        for chip in chips:
            header = chip.header
            for species_index, species in enumerate(("OH", "O2"), start=1):
                if species not in airglow_model.species_coefficients:
                    continue
                coefficients = airglow_model.species_coefficients[species]
                errors = airglow_model.species_errors[species]
                for index, (coefficient, error) in enumerate(
                    zip(coefficients, errors), start=1
                ):
                    header[f"SKPR{species_index}_{index}"] = float(coefficient)
                    header[f"SKER{species_index}_{index}"] = float(error)
        metrics = _metrics(chips, sky_rows)
        _add_header_metrics(chips, metrics)
        if return_metrics:
            return output, metrics, airglow_model
        return output

    if method in ("rows", "hybrid"):
        if _subtract_row_neighbours(
            chips, source_chips, plugmap, sky_indices, fiberid, spectrograph,
            magnitude, objtype, nfibers, telescope=telescope,
            correction=correction if method == "hybrid" else "none",
            method=method, airglow=airglow):
            metrics = _metrics(chips, sky_rows)
            _add_header_metrics(chips, metrics)
            return (output, metrics) if return_metrics else output
        for chip in chips:
            chip.header["SKYMETH"] = ("nearest", "sky subtraction method")
            chip.header["SKYNOTE"] = f"{method}: <{MIN_ROW_SKIES} sky fibers, used nearest"

    # Nearest-sky branch (APSKYSUB): for each fiber, average up to 5 nearby sky
    # fibers on its wavelength grid and scale the sky lines to the fiber's own.
    fps = int(plugmap["mjd"]) >= 59556
    fpi_rows = (87, 218) if telescope == "lco25m" else (75, 225)
    lookup = {
        int(fid): int(index)
        for index, fid in enumerate(fiberid)
        if spectrograph[index] == 2
    }
    nosky_bit = np.int16(BITS.getval("NOSKY"))
    skyline_bit = np.int16(BITS.getval("SIG_SKYLINE"))

    for row in range(nfibers):
        target_fiber = 300 - row
        plug_index = lookup.get(target_fiber)
        if plug_index is None or (fps and row in fpi_rows):
            continue
        # Sky fibers within 75 fibers whose neighbours are faint; need at least
        # two.
        candidates = _candidate_skies(
            target_fiber, sky_indices, fiberid, spectrograph, magnitude
        )
        if candidates.size < 2:
            continue
        # Use the 5 closest on the sky (a sky fiber never uses itself).
        chosen = _nearest_skies(candidates, plug_index, ra, dec)
        chosen_rows = 300 - fiberid[chosen]

        for chip, source_chip in zip(chips, source_chips):
            fiber = np.asarray(source_chip.flux)[row].astype(np.float64)
            fiber_error = np.asarray(source_chip.err)[row].astype(np.float64)
            mask = np.asarray(chip.mask)[row]
            wavelength = np.asarray(source_chip.wavelength)[row]
            # The fiber's own line spectrum (minus a 150-pixel running median),
            # bad pixels zeroed.
            fiber_lines = fiber - median_filter(fiber, size=150, mode="nearest")
            fiber_lines[(mask.astype(np.int64) & BADMASK) > 0] = 0
            # Inverse-variance average of the chosen skies, each interpolated
            # onto this fiber's wavelengths; pixels near a bad sky pixel get no
            # weight.
            total = np.zeros(npix, dtype=np.float64)
            total_weight = np.zeros(npix, dtype=np.float64)
            for sky_row in chosen_rows:
                sky_flux = np.asarray(source_chip.flux)[sky_row]
                sky_error = np.asarray(source_chip.err)[sky_row]
                sky_wave = np.asarray(source_chip.wavelength)[sky_row]
                sky_bad = (
                    np.asarray(source_chip.mask)[sky_row].astype(np.int64)
                    & BADMASK
                ) > 0
                interpolated, interpolated_error, interpolated_bad = _interpolate_sky(
                    wavelength, sky_wave, sky_flux, sky_error, sky_bad
                )
                good = (
                    (interpolated != 0)
                    & (np.abs(interpolated_bad) <= 0.01)
                    & np.isfinite(interpolated_error)
                    & (interpolated_error > 0)
                )
                weight = np.zeros(npix)
                weight[good] = 1.0 / interpolated_error[good] ** 2
                total += interpolated * weight
                total_weight += weight

            valid = total_weight > 0
            sky_spectrum = np.zeros(npix)
            sky_error = np.full(npix, BADERR, dtype=np.float64)
            sky_spectrum[valid] = total[valid] / total_weight[valid]
            sky_error[valid] = np.sqrt(1.0 / total_weight[valid])
            # IDL: skycont = MEDFILT1D(skyspec,251,/edge); skysig = MAD(skylines)
            sky_continuum = numerics.idl_medfilt1d(sky_spectrum, 251, edge_copy=1)
            sky_lines = sky_spectrum - sky_continuum
            scatter = numerics.mad(sky_lines)
            # Sky-line scale: median ratio of fiber to sky lines at the
            # strongest lines (above 10, else 5, else 2 sigma), using ratios in
            # 0.5-1.5 when there are any.
            reference = np.array([], dtype=int)
            for factor in (10, 5, 2):
                reference = np.flatnonzero(sky_lines > factor * scatter)
                if reference.size:
                    break
            if reference.size == 0:
                continue
            ratios = fiber_lines[reference] / sky_lines[reference]
            central = ratios[(ratios > 0.5) & (ratios < 1.5)]
            scale = float(np.median(central if central.size else ratios))
            sky_spectrum = sky_continuum + scale * sky_lines
            # Subtract; pixels without any sky get zero flux, BADERR and NOSKY.
            subtracted = fiber - sky_spectrum
            combined_error = np.sqrt(fiber_error**2 + sky_error**2)
            subtracted[~valid] = 0
            sky_spectrum[~valid] = 0
            combined_error[~valid] = BADERR
            sky_error[~valid] = BADERR
            mask[~valid] |= nosky_bit
            chip.flux[row] = subtracted
            chip.err[row] = combined_error
            chip.sky[row] = sky_spectrum
            chip.skyerr[row] = sky_error
            chip.skyscale = np.float32(scale)
            # Flag strong sky-line pixels of non-sky fibers (SIG_SKYLINE).
            if objtype[plug_index] != "SKY":
                header = chip.header
                exptime = float(header.get("EXPTIME", 373))
                high = _skyline_pixels(
                    np.asarray(chip.flux)[row],
                    np.asarray(chip.sky)[row],
                    threshold=1.5,
                    minimum=100 * exptime / 373,
                )
                mask[high] |= skyline_bit

    metrics = _metrics(chips, sky_rows)
    _add_header_metrics(chips, metrics)
    return (output, metrics) if return_metrics else output
