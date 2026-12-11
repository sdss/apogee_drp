"""Numerical core of APOGEE dither combination.

The routines here translate the arithmetic in ``sincinterlaced.pro`` and the
pair/final-combination portions of ``apdithercomb.pro``.  They are kept as pure
array functions so IDL/Python intermediate products can be compared before the
full frame orchestration is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
from pathlib import Path
from typing import Any

import numpy as np
from ...utils import idl

from .io import BADERR
from .dither import DitherPair, dither_pairs
from .models import ChipFrame, VisitFrame


@dataclass
class CombinedSpectrum:
    """Result of :func:`combine_spectra` for one fiber and chip.

    Attributes
    ----------
    flux : ndarray, shape (npix,)
        Combined flux, on the scale of the summed exposures.
    error : ndarray, shape (npix,)
        Its 1-sigma error.  ``BADERR`` where no input was good.
    mask : ndarray of int, shape (npix,)
        OR of the input masks, plus BADPIX where no input was good.
    scale_sum : ndarray, shape (npix,)
        Sum of the input continua (``scales``) the result was multiplied by.
    """
    flux: np.ndarray
    error: np.ndarray
    mask: np.ndarray
    scale_sum: np.ndarray


SPECTRAL_FIELDS = (
    "flux",
    "err",
    "mask",
    "wavelength",
    "sky",
    "skyerr",
    "telluric",
    "telluricerr",
)


def _safe_sinc(x: np.ndarray, frequency: float) -> np.ndarray:
    """Gaussian-damped sinc kernel used by IDL SINC_INTERLACED."""
    argument = frequency * np.pi * x
    # np.sinc(z) is sin(pi*z)/(pi*z).
    return np.exp(-((x / 3.25) ** 2)) * np.sinc(frequency * x)


def sinc_interlaced(
    arr1: Any,
    arr2: Any,
    shift: float,
    outshift: float,
    *,
    err1: Any | None = None,
    err2: Any | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Interpolate two interlaced, undersampled spectra to a new shift.

    Python version of IDL ``sincinterlaced.pro``.  Two spectra of the
    same source offset by ``shift`` pixels together sample it on a finer
    grid.  The value at pixel positions shifted by ``outshift`` is found
    by convolving each spectrum with the matching kernel of the
    interlaced-sampling sinc formula (21 pixels, damped by a Gaussian of
    width 3.25 pixels).  If ``outshift`` equals ``shift`` or 0, the
    corresponding input is returned unchanged.

    Parameters
    ----------
    arr1, arr2 : array-like, shape (npix,)
        The two spectra.  ``arr1`` is the one at 0 when ``shift`` < 0.
    shift : float
        Offset between the spectra in pixels (fraction of a pixel).
    outshift : float
        Position of the output samples, in pixels.
    err1, err2 : array-like, shape (npix,), optional, keyword-only
        1-sigma errors of the spectra.  Both are needed for a variance.

    Returns
    -------
    output : ndarray, shape (npix,)
        Interpolated spectrum.
    variance : ndarray or None
        Its **variance** (not the error, as IDL ``ERROUT``), or None
        without errors.

    Raises
    ------
    ValueError
        If the spectra are not 1-D of the same length.
    """

    first = np.asarray(arr1)
    second = np.asarray(arr2)
    if first.ndim != 1 or second.ndim != 1 or first.shape != second.shape:
        raise ValueError("arr1 and arr2 must be equal-length 1-D arrays")
    shift = float(shift)
    outshift = float(outshift)
    have_errors = err1 is not None and err2 is not None

    # Preserve the exact shortcut branches and their input dtypes.
    if outshift == shift:
        if shift > 0:
            variance = np.asarray(err1) ** 2 if err1 is not None else None
            return first.copy(), variance
        variance = np.asarray(err2) ** 2 if err2 is not None else None
        return second.copy(), variance
    if outshift == 0.0:
        if shift > 0:
            variance = np.asarray(err2) ** 2 if err2 is not None else None
            return second.copy(), variance
        variance = np.asarray(err1) ** 2 if err1 is not None else None
        return first.copy(), variance

    if shift > 0:
        left, right = second, first
        if have_errors:
            leftvar = np.asarray(err2, dtype=np.float64) ** 2
            rightvar = np.asarray(err1, dtype=np.float64) ** 2
    else:
        left, right = first, second
        if have_errors:
            leftvar = np.asarray(err1, dtype=np.float64) ** 2
            rightvar = np.asarray(err2, dtype=np.float64) ** 2

    ksize = 21
    # IDL integer division: KSIZE/2 is 10.
    x1 = np.arange(ksize, dtype=np.float64) - (ksize // 2) - outshift
    sincx1 = _safe_sinc(x1, 1.0)
    sinc2x1 = _safe_sinc(x1, 2.0)
    cot_factor = np.pi / np.tan((1.0 - shift) * np.pi)
    afunc = sinc2x1 - cot_factor * x1 * sincx1**2
    apart = idl.convol(left, afunc)

    x2 = np.arange(ksize, dtype=np.float64) - (ksize // 2)
    x2 -= outshift - shift
    x2 = -x2
    sincx2 = _safe_sinc(x2, 1.0)
    sinc2x2 = _safe_sinc(x2, 2.0)
    bfunc = sinc2x2 - cot_factor * x2 * sincx2**2
    bpart = idl.convol(right, bfunc)
    output = apart + bpart

    variance = None
    if have_errors:
        variance = idl.convol(leftvar, afunc**2)
        variance += idl.convol(rightvar, bfunc**2)
    return output, variance


def interlace_pair(
    flux1: Any,
    flux2: Any,
    error1: Any,
    error2: Any,
    *,
    shift: float,
    absolute_shift: float = 0.0,
    scale1: Any | None = None,
    scale2: Any | None = None,
    npad: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine one dither pair into a spectrum with twice as many pixels.

    The even output pixels are the pair interpolated (with
    :func:`sinc_interlaced`) to ``-absolute_shift`` and the odd pixels to
    ``0.5 - absolute_shift``, so the output is on a grid of half pixels
    aligned with the reference exposure.

    Parameters
    ----------
    flux1, flux2 : array-like, shape (npix,)
        The two spectra (APDITHERCOMB's names: 1 is the left spectrum, 2
        the right), normally already divided by their continua.
    error1, error2 : array-like, shape (npix,)
        Their 1-sigma errors.
    shift : float, keyword-only
        Shift of spectrum 1 relative to spectrum 2, in pixels.
    absolute_shift : float, optional, keyword-only
        Shift of spectrum 1 relative to the visit's reference exposure.
        Default 0.
    scale1, scale2 : array-like, shape (npix,), optional, keyword-only
        Continua the spectra were divided by.  If both are given, the
        output is multiplied by their mean (interpolated to the half
        pixels), restoring the flux level of one exposure.
    npad : int, optional, keyword-only
        Pixels of edge padding added before the convolution, to reduce
        edge effects.  Default 0.

    Returns
    -------
    flux : ndarray, shape (2*npix,)
        Interlaced spectrum.
    error : ndarray, shape (2*npix,)
        Its 1-sigma error.

    Raises
    ------
    ValueError
        If the inputs are not 1-D of the same length.
    """

    f1 = np.asarray(flux1)
    f2 = np.asarray(flux2)
    e1 = np.asarray(error1)
    e2 = np.asarray(error2)
    if not (f1.shape == f2.shape == e1.shape == e2.shape) or f1.ndim != 1:
        raise ValueError("flux and error inputs must be equal-length 1-D arrays")
    npix = f1.size

    if npad:
        def pad_edge(array: np.ndarray) -> np.ndarray:
            return np.pad(array, npad, mode="edge")

        pf1, pf2, pe1, pe2 = map(pad_edge, (f1, f2, e1, e2))
    else:
        pf1, pf2, pe1, pe2 = f1, f2, e1, e2

    # IDL calls SINCINTERLACED(spec2,spec1,...,err1=err2,err2=err1).
    left, leftvar = sinc_interlaced(
        pf2,
        pf1,
        shift,
        -absolute_shift,
        err1=pe2,
        err2=pe1,
    )
    right, rightvar = sinc_interlaced(
        pf2,
        pf1,
        shift,
        0.5 - absolute_shift,
        err1=pe2,
        err2=pe1,
    )
    section = slice(npad, npad + npix)
    flux = np.empty(2 * npix, dtype=np.float64)
    variance = np.empty(2 * npix, dtype=np.float64)
    flux[0::2] = left[section]
    flux[1::2] = right[section]
    variance[0::2] = leftvar[section]
    variance[1::2] = rightvar[section]
    error = np.sqrt(variance)

    if scale1 is not None and scale2 is not None:
        scales = 0.5 * (
            np.asarray(scale1, dtype=np.float64)
            + np.asarray(scale2, dtype=np.float64)
        )
        x = np.arange(2 * npix, dtype=np.float64) / 2.0
        # IDL INTERPOLATE uses linear interpolation and clamps the last half
        # pixel to the final input sample.
        rescale = np.interp(x, np.arange(npix), scales)
        flux *= rescale
        error *= rescale
    return flux, error


def combine_spectra(
    flux: Any,
    error: Any,
    mask: Any,
    *,
    scales: Any | None = None,
    global_weight: bool = False,
    bad_mask: int = 0,
) -> CombinedSpectrum:
    """Combine several spectra of one fiber by weighted mean (APDITHERCOMB).

    Each spectrum and its error are divided by its continuum (``scales``);
    pixels that are nonfinite, have error <= 0 or a ``bad_mask`` bit are
    left out; the rest are averaged with inverse-variance weights.  The
    result is multiplied by the *sum* of the continua, so it is the
    total flux of all exposures, as APDITHERCOMB returns (not a mean
    exposure).

    Parameters
    ----------
    flux, error : array-like, shape (nspec, npix)
        Spectra and 1-sigma errors, one row per input.
    mask : array-like of int, shape (nspec, npix)
        PIXMASK of each.
    scales : array-like, shape (nspec, npix), optional, keyword-only
        Continuum of each spectrum.  Default: all 1 (no normalization; the
        result is then nspec times the mean).
    global_weight : bool, optional, keyword-only
        Weight each spectrum by 1 / (its median normalized error)**2
        instead of per pixel.  Default False.
    bad_mask : int, optional, keyword-only
        PIXMASK bits to leave out.  Default 0 (only invalid values).

    Returns
    -------
    combined : CombinedSpectrum

    Raises
    ------
    ValueError
        If the shapes do not match.

    Examples
    --------
    >>> import numpy as np
    >>> r = combine_spectra(np.array([[1.0, 2.0], [3.0, 2.0]]),
    ...                     np.ones((2, 2)), np.zeros((2, 2), int))
    >>> r.flux                        # 2 x mean, as scales are 1
    array([4., 4.])
    >>> r.error
    array([1.41421356, 1.41421356])
    """

    values = np.asarray(flux)
    errors = np.asarray(error)
    masks = np.asarray(mask)
    if values.ndim != 2 or errors.shape != values.shape or masks.shape != values.shape:
        raise ValueError("flux, error, and mask must have shape (nspec, npix)")
    nspec, npix = values.shape
    work_dtype = values.dtype if values.dtype.kind == "f" else np.dtype("f4")
    if scales is None:
        continuum = np.ones_like(values, dtype=work_dtype)
    else:
        continuum = np.asarray(scales, dtype=work_dtype)
        if continuum.shape != values.shape:
            raise ValueError("scales must match flux shape")

    # Preserve operation ordering while working in the input floating dtype.
    normalized_flux = values / continuum
    normalized_error = errors / continuum
    invalid = (
        ~np.isfinite(normalized_flux)
        | ~np.isfinite(normalized_error)
        | (normalized_error <= 0)
    )
    if bad_mask:
        invalid |= (masks.astype(np.int64) & int(bad_mask)) != 0

    work_error = normalized_error.copy()
    work_error[invalid] = np.nan
    work_flux = normalized_flux.copy()
    work_flux[invalid] = np.nan
    if global_weight:
        median_error = np.nanmedian(work_error, axis=1)
        weights = np.broadcast_to(
            (1.0 / median_error**2)[:, None], values.shape
        ).copy()
        weights[invalid] = np.nan
    else:
        weights = 1.0 / work_error**2

    numerator = np.nansum(work_flux * weights, axis=0)
    denominator = np.nansum(weights, axis=0)
    combined = numerator / denominator
    combined_error = np.sqrt(1.0 / denominator)
    combined_mask = np.bitwise_or.reduce(masks.astype(np.int64), axis=0)
    bad = ~np.isfinite(combined) | ~np.isfinite(combined_error)
    combined[bad] = 0.0
    combined_error[bad] = BADERR
    combined_mask[bad] |= 1

    scale_sum = np.sum(continuum, axis=0)
    combined *= scale_sum
    combined_error *= scale_sum
    return CombinedSpectrum(combined, combined_error, combined_mask, scale_sum)


def convert_wcoef_to_half_pixel(wcoef: Any) -> np.ndarray:
    """Convert wavelength coefficients from native to half-pixel numbering.

    The dither-combined spectra have twice as many pixels, so pixel x of
    an exposure is pixel 2x of the combined spectrum.  The offsets and
    period of the :func:`pix2wave` model are doubled and polynomial
    coefficient k is divided by 2**k.

    Parameters
    ----------
    wcoef : array-like, shape (..., ncoef)
        :func:`pix2wave` coefficients (last axis), e.g. (nfiber, 14).

    Returns
    -------
    wcoef2 : ndarray
        Same shape, for the half-pixel grid.
    """

    output = np.asarray(wcoef).copy()
    output[..., 0] *= 2
    output[..., 2] *= 2
    output[..., 3] *= 2
    output[..., 5] *= 2
    for index in range(6, output.shape[-1]):
        output[..., index] /= 2 ** (index - 6)
    return output


def convert_lsf_to_half_pixel(lsfcoef: Any) -> np.ndarray:
    """Convert Gauss-Hermite LSF coefficients to half-pixel numbering.

    Same idea as :func:`convert_wcoef_to_half_pixel` for the LSF: the
    widths and the polynomial coefficients in pixel are rescaled for
    pixels half as wide, and the binning (first parameter) and pixel
    offset are doubled.  Rows whose binning is not 1 (already
    converted) are left alone.  Wing parameters are converted when
    present.

    Parameters
    ----------
    lsfcoef : array-like, shape (..., ncoef)
        LSF coefficient rows in the apLSF layout (last axis), e.g.
        (nfiber, ncoef).

    Returns
    -------
    lsfcoef2 : ndarray
        Same shape, for the half-pixel grid.
    """

    output = np.asarray(lsfcoef).copy()
    flat = output.reshape(-1, output.shape[-1])
    for pars in flat:
        if pars[0] != 1:
            continue
        horder = int(pars[2])
        porder = pars[3 : horder + 4].astype(int)
        ngh = int(np.sum(porder + 1))
        start = horder + 4
        coefficients = pars[start : start + ngh].copy()
        offsets = np.concatenate(([0], np.cumsum(porder + 1)))
        for component in range(horder + 1):
            lo, hi = offsets[component], offsets[component + 1]
            for power in range(hi - lo):
                coefficients[lo + power] /= 2**power
            if component == 0:  # sigma
                coefficients[lo:hi] *= 2
        pars[0] *= 2
        pars[1] *= 2
        pars[start : start + ngh] = coefficients

        wing_start = start + ngh
        if wing_start >= pars.size:
            continue
        nwing = int(pars[wing_start + 1])
        orders = pars[wing_start + 2 : wing_start + 2 + nwing].astype(int)
        ncoef = int(np.sum(orders + 1))
        coef_start = wing_start + 2 + nwing
        if coef_start + ncoef > pars.size:
            continue
        coefficients = pars[coef_start : coef_start + ncoef].copy()
        offsets = np.concatenate(([0], np.cumsum(orders + 1)))
        for component in range(nwing):
            lo, hi = offsets[component], offsets[component + 1]
            for power in range(hi - lo):
                coefficients[lo + power] /= 2**power
            if component == 1:
                coefficients[lo:hi] *= 2
        pars[coef_start : coef_start + ncoef] = coefficients
    return output


def pix2wave(pixels: Any, coefficients: Any) -> np.ndarray:
    """Wavelengths of pixels from APOGEE wavelength coefficients (``pix2wave.pro``).

    With xb = x + c0, the wavelength is
    c1 * (sin((xb + c2) / c3 * pi/180) + c4) + sum_k c(6+k) * ((xb + c5)/3000)**k.

    Parameters
    ----------
    pixels : array-like
        Pixel positions (0-based, may be fractional).
    coefficients : array-like, shape (ncoef,)
        Coefficients of one fiber (a row of the WCOEF extension).

    Returns
    -------
    wavelength : ndarray of float64
        Wavelengths in Angstroms, same shape as ``pixels``.
    """

    x = np.asarray(pixels, dtype=np.float64)
    pars = np.asarray(coefficients, dtype=np.float64)
    xb = x + pars[0]
    sine = pars[1] * (
        np.sin((xb + pars[2]) / pars[3] * np.pi / 180.0) + pars[4]
    )
    scaled = (xb + pars[5]) / 3000.0
    polynomial = np.polynomial.polynomial.polyval(scaled, pars[6:])
    return sine + polynomial


def estimate_continuum(
    flux: Any,
    mask: Any | None = None,
    *,
    bad_mask: int = 0,
    median_width: int = 501,
    smooth_width: int = 100,
    positive: bool = True,
) -> np.ndarray:
    """Smooth continuum of a spectrum: running median then boxcar.

    Like IDL ``SMOOTH(MEDFILT1D(flux,501,EDGE=2),100,/NAN)``.  Bad pixels
    are first filled by linear interpolation; the median width is cut to
    the (odd) spectrum length for short spectra.  IDL's exact handling of
    NaNs inside the window may differ slightly.

    Parameters
    ----------
    flux : array-like, shape (npix,)
        Spectrum.
    mask : array-like of int, optional
        PIXMASK; pixels with a ``bad_mask`` bit are treated as bad.
    bad_mask : int, optional, keyword-only
        PIXMASK bits treated as bad.  Default 0.
    median_width : int, optional, keyword-only
        Running-median width in pixels.  Default 501.
    smooth_width : int, optional, keyword-only
        Boxcar width in pixels.  Default 100.
    positive : bool, optional, keyword-only
        Return all ones if any of the continuum is negative.  Default True.

    Returns
    -------
    continuum : ndarray, shape (npix,)
        All ones if every pixel is bad.
    """

    values = np.asarray(flux)
    dtype = values.dtype if values.dtype.kind == "f" else np.dtype("f4")
    work = np.asarray(values, dtype=dtype).copy()
    bad = ~np.isfinite(work)
    if mask is not None and bad_mask:
        bad |= (np.asarray(mask).astype(np.int64) & int(bad_mask)) != 0
    if np.all(bad):
        return np.ones_like(work)
    if np.any(bad):
        good = np.flatnonzero(~bad)
        work[bad] = np.interp(np.flatnonzero(bad), good, work[good])
    # IDL requires odd MEDFILT width.  Reduce it for short synthetic spectra.
    width = min(int(median_width), work.size if work.size % 2 else work.size - 1)
    width = max(width, 1)
    continuum = idl.medfilt1d(work, width, edge_copy=2)
    continuum = idl.smooth(continuum, int(smooth_width))
    if positive and np.any(continuum < 0):
        continuum = np.ones_like(continuum)
    return np.asarray(continuum, dtype=dtype)


def _shift_chipfit(frame: VisitFrame) -> np.ndarray:
    """Per-chip shift fit coefficients (CHIPFIT) stored on a frame, zeros if
    absent.
    """
    shift = frame.shift
    if isinstance(shift, dict):
        value = shift.get("chipfit", shift.get("CHIPFIT", np.zeros(4)))
    elif hasattr(shift, "colnames") or getattr(shift, "dtype", None) is not None \
            and getattr(shift.dtype, "names", None):
        names = list(getattr(shift, "colnames", None) or shift.dtype.names)
        match = [n for n in names if n.lower() == "chipfit"]
        value = shift[match[0]] if match and len(shift) else np.zeros(4)
    else:
        value = shift.chipfit
    array = np.asarray(value)
    return array[0] if array.ndim > 1 and array.shape[0] == 1 else array


def _empty_like_pair(frame: VisitFrame, npix: int) -> VisitFrame:
    """Copy of a frame with every spectral array replaced by zeros of length
    ``npix``.
    """
    output = copy.deepcopy(frame)
    for target in output:
        for name in SPECTRAL_FIELDS:
            value = getattr(target, name)
            if value is not None:
                array = np.asarray(value)
                setattr(target, name, np.zeros((array.shape[0], npix), dtype=array.dtype))
    return output


def _interlace_extra(
    first: np.ndarray, second: np.ndarray, absolute_shift: float
) -> np.ndarray:
    """IDL's simple [frame2,frame1] interlace for sky/telluric arrays."""

    output = np.empty(first.size * 2, dtype=np.result_type(first, second))
    output[0::2] = second
    output[1::2] = first
    if abs(absolute_shift * 2) > 0.5:
        amount = int(np.ceil(abs(absolute_shift * 2)))
        shifted = np.full(output.shape, np.nan, dtype=np.float64)
        if absolute_shift > 0:
            shifted[amount:] = output[:-amount]
        else:
            shifted[:-amount] = output[amount:]
        output = shifted.astype(output.dtype, copy=False)
    return output


def _interlace_mask(
    mask1: np.ndarray,
    mask2: np.ndarray,
    *,
    shift: float,
    absolute_shift: float,
    npad: int,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Interlace two dithered masks bit by bit.

    Each bit is shifted onto the combined grid like a flux; output pixels
    where the shifted fraction exceeds that bit's threshold get the bit.
    """
    npix = mask1.size
    output = np.zeros(2 * npix, dtype=np.uint16)
    unsigned1 = np.asarray(mask1, dtype=np.int16).view(np.uint16)
    unsigned2 = np.asarray(mask2, dtype=np.int16).view(np.uint16)
    for bit, threshold in enumerate(thresholds):
        value = np.uint16(1 << bit)
        first = ((unsigned1 & value) != 0).astype(np.float32)
        second = ((unsigned2 & value) != 0).astype(np.float32)
        if not np.any(first) and not np.any(second):
            continue
        if npad:
            first = np.pad(first, npad, constant_values=1)
            second = np.pad(second, npad, constant_values=1)
        left, _ = sinc_interlaced(
            second, first, shift, -absolute_shift
        )
        right, _ = sinc_interlaced(
            second, first, shift, 0.5 - absolute_shift
        )
        section = slice(npad, npad + npix)
        contribution = np.empty(2 * npix, dtype=np.float64)
        contribution[0::2] = left[section]
        contribution[1::2] = right[section]
        output[np.abs(contribution) > threshold] |= value
    return output.view(np.int16)


def interlace_frame_pair(
    frames: list[VisitFrame],
    pair: DitherPair,
    *,
    reference_index: int,
    fiber_types: Any | None = None,
    no_scale: bool = False,
    median_scale: bool = True,
    new_error: bool = True,
    npad: int = 50,
    average_wave: bool = True,
    bad_mask: int = 0x40FF,
    mask_thresholds: Any | None = None,
) -> VisitFrame:
    """Combine one dither pair, all fibers and chips, onto the half-pixel grid.

    The pair part of IDL ``apdithercomb.pro``.  For each fiber and chip:

    1. Take the shifts from the per-chip shift fits (CHIPFIT, linear in
       fiber): of exposure 1 relative to the reference exposure, and of
       exposure 2 relative to exposure 1.
    2. Find each spectrum's continuum (:func:`estimate_continuum`).  With
       ``median_scale``, bad pixels are replaced by the smoothed flux and
       error so they do not spread through the sinc kernel.  If either
       continuum is negative, both are set to 1.  Non-sky fibers are
       divided by their continua (unless ``no_scale``).
    3. Interlace with :func:`interlace_pair`; combine the masks; give
       pixels with a ``bad_mask`` bit 10x larger errors; flag VERY_NEGATIVE
       where flux < -5 sigma.
    4. Compute the wavelengths of the half pixels (mean of both
       exposures if ``average_wave``) and refit the cubic part of the
       wavelength coefficients.  Interlace the sky and telluric arrays.

    Finally the wavelength and LSF coefficients are converted to the
    half-pixel grid.

    Parameters
    ----------
    frames : list of VisitFrame
        All calibrated exposures of the visit.
    pair : DitherPair
        The pair; ``pair.index`` are positions in ``frames``.
    reference_index : int, keyword-only
        Position in ``frames`` of the reference exposure.
    fiber_types : array-like of str, optional, keyword-only
        Object type of each fiber row; ``"SKY"`` fibers are not
        continuum-normalized.  Default: none are sky.
    no_scale : bool, optional, keyword-only
        Do not normalize by the continuum.  Default False.
    median_scale : bool, optional, keyword-only
        Fill bad pixels with the smoothed spectrum first (APDITHERCOMB
        ``/median``).  Default True.
    new_error : bool, optional, keyword-only
        Kept for the IDL keyword; not used.
    npad : int, optional, keyword-only
        Edge padding for the interpolation.  Default 50.
    average_wave : bool, optional, keyword-only
        Average the wavelengths of the two exposures.  Default True.
    bad_mask : int, optional, keyword-only
        PIXMASK bits treated as bad.  Default 0x40FF: BADPIX, CRPIX,
        SATPIX, UNFIXABLE, BADDARK, BADFLAT, BADERR, NOSKY and
        NOT_ENOUGH_PSF.
    mask_thresholds : array-like, shape (16,), optional, keyword-only
        For each mask bit: the bit is interpolated onto the half-pixel
        grid like a flux, and output pixels where it exceeds the
        threshold get the bit.  Default 0.1 for all.

    Returns
    -------
    combined : VisitFrame
        The pair's spectra, (nfiber, 2*npix) per chip.
    """

    frame1 = frames[int(pair.index[0])]
    frame2 = frames[int(pair.index[1])]
    reference = frames[int(reference_index)]
    source = frame1.chipa
    nfiber, npix = source.flux.shape
    output = _empty_like_pair(frame1, 2 * npix)
    output.metadata["filename1"] = source.filename
    output.metadata["filename2"] = frame2.chipa.filename
    thresholds = (
        np.full(16, 0.1, dtype=np.float64)
        if mask_thresholds is None
        else np.asarray(mask_thresholds, dtype=np.float64)
    )
    types = (
        np.full(nfiber, "", dtype="U1")
        if fiber_types is None
        else np.asarray(fiber_types).astype(str)
    )
    fit0 = _shift_chipfit(reference)
    fit1 = _shift_chipfit(frame1)
    fit2 = _shift_chipfit(frame2)

    # Each fiber and chip of the pair is interlaced separately.
    for ifiber in range(nfiber):
        for ichip in range(3):
            chip1 = frame1.chip(ichip)
            chip2 = frame2.chip(ichip)
            outchip = output.chip(ichip)
            # Shift of frame 1 from the reference and of frame 2 from frame 1,
            # from the per-chip shift fits (linear in fiber).
            absolute_shift = (
                fit0[0] * ifiber + fit0[ichip + 1]
                - fit1[0] * ifiber
                - fit1[ichip + 1]
            )
            relative_shift = (
                fit1[0] * ifiber + fit1[ichip + 1]
                - fit2[0] * ifiber
                - fit2[ichip + 1]
            )
            f1, f2 = chip1.flux[ifiber].copy(), chip2.flux[ifiber].copy()
            e1, e2 = chip1.err[ifiber].copy(), chip2.err[ifiber].copy()
            m1, m2 = chip1.mask[ifiber], chip2.mask[ifiber]
            if median_scale:
                # APDITHERCOMB /median, on every fiber (sky included): bad
                # pixels get the smoothed flux AND the smoothed error, so
                # BADERR does not leak into neighbours through the sinc
                # interpolation.  (IDL gives frame 2 frame 1's smoothed
                # error, a tmperr/temperr typo; each frame's own is used.)
                scale1 = estimate_continuum(f1, m1, bad_mask=bad_mask, positive=False)
                scale2 = estimate_continuum(f2, m2, bad_mask=bad_mask, positive=False)
                bad1 = (m1.astype(np.int64) & bad_mask) != 0
                bad2 = (m2.astype(np.int64) & bad_mask) != 0
                f1[bad1] = scale1[bad1]
                e1[bad1] = estimate_continuum(e1, positive=False)[bad1]
                f2[bad2] = scale2[bad2]
                e2[bad2] = estimate_continuum(e2, positive=False)[bad2]
            else:
                scale1 = estimate_continuum(f1, m1, bad_mask=bad_mask, positive=False)
                scale2 = estimate_continuum(f2, m2, bad_mask=bad_mask, positive=False)
            # IDL: if either scale goes negative, both become 1
            if np.any(scale1 < 0) or np.any(scale2 < 0):
                scale1 = np.ones_like(scale1)
                scale2 = np.ones_like(scale2)
            if types[ifiber].strip() == "SKY" or no_scale:
                scale1 = scale2 = None      # sky fibers are not normalized
            else:
                f1 /= scale1
                e1 /= scale1
                f2 /= scale2
                e2 /= scale2
            # Sinc-interlace the two spectra onto the half-pixel grid.
            combined_flux, combined_error = interlace_pair(
                f1,
                f2,
                e1,
                e2,
                shift=float(relative_shift),
                absolute_shift=float(absolute_shift),
                scale1=scale1,
                scale2=scale2,
                npad=npad,
            )
            outchip.flux[ifiber] = combined_flux
            outchip.err[ifiber] = combined_error
            outchip.mask[ifiber] = _interlace_mask(
                m1,
                m2,
                shift=float(relative_shift),
                absolute_shift=float(absolute_shift),
                npad=npad,
                thresholds=thresholds,
            )
            # Pixels flagged bad after interlacing get 10x larger errors, as
            # IDL.
            bad = (outchip.mask[ifiber].astype(np.int64) & bad_mask) != 0
            outchip.err[ifiber, bad] *= 10
            # VERY_NEGATIVE (bit 15, the int16 sign bit).  Set it by value:
            # the mask is big-endian when read from FITS, and a uint16 view
            # of it set bit 7 (NOSKY) instead.
            negative = outchip.flux[ifiber] < -5 * outchip.err[ifiber]
            if np.any(negative):
                outchip.mask[ifiber, negative] |= np.int16(-32768)

            # Wavelengths of the interlaced pixels (average of both frames when
            # requested) and a refit of the polynomial wavelength coefficients.
            wcoef1, wcoef2 = chip1.wcoef[ifiber], chip2.wcoef[ifiber]
            y = np.arange(npix, dtype=np.float64)
            wave1 = np.empty(2 * npix, dtype=np.float64)
            wave2 = np.empty(2 * npix, dtype=np.float64)
            wave1[0::2] = pix2wave(y - absolute_shift, wcoef1)
            wave1[1::2] = pix2wave(y + 0.5 - absolute_shift, wcoef1)
            wave2[0::2] = pix2wave(
                y - absolute_shift - relative_shift, wcoef2
            )
            wave2[1::2] = pix2wave(
                y + 0.5 - absolute_shift - relative_shift, wcoef2
            )
            wave = 0.5 * (wave1 + wave2) if average_wave else wave1
            outchip.wavelength[ifiber] = wave
            combined_wcoef = wcoef1.copy()
            if average_wave:
                newy = np.empty(2 * npix, dtype=np.float64)
                newy[0::2] = y - absolute_shift
                newy[1::2] = y + 0.5 - absolute_shift
                combined_wcoef[6:10] = np.polynomial.polynomial.polyfit(
                    (newy + wcoef1[0]) / 3000.0, wave, 3
                )
            outchip.wcoef[ifiber] = combined_wcoef
            # Sky and telluric arrays are carried onto the interlaced grid as
            # well.
            for field in ("sky", "skyerr", "telluric", "telluricerr"):
                getattr(outchip, field)[ifiber] = _interlace_extra(
                    getattr(chip1, field)[ifiber], getattr(chip2, field)[ifiber],
                    float(absolute_shift),
                )

    # Coefficients refer to the half-pixel grid from here on.
    for ichip in range(3):
        chip = output.chip(ichip)
        chip.wcoef = convert_wcoef_to_half_pixel(chip.wcoef)
        chip.lsfcoef = convert_lsf_to_half_pixel(chip.lsfcoef)
    return output


def combine_pair_frames(
    pair_frames: list[VisitFrame],
    *,
    fiber_types: Any | None = None,
    no_scale: bool = False,
    median_scale: bool = True,
    global_weight: bool = False,
    average_wave: bool = True,
    bad_mask: int = 0x40FF,
) -> VisitFrame:
    """Combine the interlaced pairs (or undithered exposures) of a visit.

    The last part of IDL ``apdithercomb.pro``.  For each fiber and chip
    the spectra are combined with :func:`combine_spectra`, after dividing
    non-sky fibers by their continua (:func:`estimate_continuum`), so the
    result is the total flux of all inputs.  Sky and errors are summed,
    the telluric spectrum and (if ``average_wave``) wavelengths averaged,
    and the cubic part of the wavelength coefficients refit.  A single
    input is returned as a copy.

    Parameters
    ----------
    pair_frames : list of VisitFrame
        The frames to combine, all on the same pixel grid.
    fiber_types : array-like of str, optional, keyword-only
        Object type of each fiber row; ``"SKY"`` fibers are not
        continuum-normalized.  Default: none are sky.
    no_scale : bool, optional, keyword-only
        Do not normalize by the continuum.  Default False.
    median_scale : bool, optional, keyword-only
        Kept for the IDL keyword; not used here.
    global_weight : bool, optional, keyword-only
        One weight per input (see :func:`combine_spectra`).  Default False.
    average_wave : bool, optional, keyword-only
        Average the wavelengths.  Default True.
    bad_mask : int, optional, keyword-only
        PIXMASK bits treated as bad.  Default 0x40FF: BADPIX, CRPIX,
        SATPIX, UNFIXABLE, BADDARK, BADFLAT, BADERR, NOSKY and
        NOT_ENOUGH_PSF.

    Returns
    -------
    combined : VisitFrame

    Raises
    ------
    ValueError
        If ``pair_frames`` is empty.
    """

    if not pair_frames:
        raise ValueError("no pair frames")
    if len(pair_frames) == 1:
        return copy.deepcopy(pair_frames[0])
    first = pair_frames[0]
    nfiber, npix = first.chipa.flux.shape
    output = _empty_like_pair(first, npix)
    types = (
        np.full(nfiber, "", dtype="U1")
        if fiber_types is None
        else np.asarray(fiber_types).astype(str)
    )
    for ifiber in range(nfiber):
        for ichip in range(3):
            chips = [frame.chip(ichip) for frame in pair_frames]
            flux = np.asarray([chip.flux[ifiber] for chip in chips])
            error = np.asarray([chip.err[ifiber] for chip in chips])
            mask = np.asarray([chip.mask[ifiber] for chip in chips])
            scales = np.ones_like(flux)
            if types[ifiber].strip() != "SKY" and not no_scale:
                for index in range(len(chips)):
                    scales[index] = estimate_continuum(
                        flux[index], mask[index], bad_mask=bad_mask
                    )
            result = combine_spectra(
                flux,
                error,
                mask,
                scales=scales,
                global_weight=global_weight,
            )
            outchip = output.chip(ichip)
            outchip.flux[ifiber] = result.flux
            outchip.err[ifiber] = result.error
            outchip.mask[ifiber] = result.mask
            for field in ("sky", "skyerr", "telluricerr"):
                getattr(outchip, field)[ifiber] = np.sum(
                    [getattr(chip, field)[ifiber] for chip in chips], axis=0)
            outchip.telluric[ifiber] = np.mean(
                [chip.telluric[ifiber] for chip in chips], axis=0)
            waves = np.asarray([chip.wavelength[ifiber] for chip in chips])
            outchip.wavelength[ifiber] = (
                np.mean(waves, axis=0) if average_wave else waves[0]
            )
            wcoef = chips[0].wcoef[ifiber].copy()
            if average_wave:
                wcoef[6:10] = np.polynomial.polynomial.polyfit(
                    (np.arange(npix) + wcoef[0]) / 3000.0,
                    outchip.wavelength[ifiber],
                    3,
                )
            outchip.wcoef[ifiber] = wcoef
    return output


def dither_combine(
    frames: list[VisitFrame],
    shifts: Any,
    *,
    fiber_types: Any | None = None,
    no_dither: bool = False,
    no_scale: bool = False,
    median_scale: bool = True,
    new_error: bool = True,
    npad: int = 50,
    global_weight: bool = False,
    average_wave: bool = True,
    bad_mask: int = 0x40FF,
) -> tuple[VisitFrame, list[DitherPair] | None]:
    """Combine the exposures of a visit into one spectrum per fiber (APDITHERCOMB).

    - One exposure: returned as is, with no pairs.
    - ``no_dither``: the exposures are combined directly with
      :func:`combine_pair_frames`, keeping the native pixel grid.
    - Otherwise: the exposures are paired (:func:`~.dither.find_dither_pairs`
      with ``snsort=True``), each pair is interlaced onto the half-pixel
      grid (:func:`interlace_frame_pair`) relative to the first exposure of
      the first pair, and the pairs are combined
      (:func:`combine_pair_frames`).  The output has 2 x 2048 = 4096
      pixels per chip.

    The combination is described in the header (frames, pairs, shifts).

    Parameters
    ----------
    frames : list of VisitFrame
        Calibrated (apCframe) exposures.
    shifts : sequence of ShiftRecord
        Dither shift of each frame, same order.
    fiber_types : array-like of str, optional, keyword-only
        Object type of each fiber row; ``"SKY"`` fibers are not
        continuum-normalized.  Default: none are sky.
    no_dither : bool, optional, keyword-only
        The visit is not dithered.  Default False.
    no_scale : bool, optional, keyword-only
        Do not normalize by the continuum.  Default False.
    median_scale : bool, optional, keyword-only
        See :func:`interlace_frame_pair`.  Default True.
    new_error : bool, optional, keyword-only
        Kept for the IDL keyword; not used.
    npad : int, optional, keyword-only
        Edge padding for the interpolation.  Default 50.
    global_weight : bool, optional, keyword-only
        One weight per input.  Default False.
    average_wave : bool, optional, keyword-only
        Average the wavelengths of the inputs.  Default True.
    bad_mask : int, optional, keyword-only
        PIXMASK bits treated as bad.  Default 0x40FF: BADPIX, CRPIX,
        SATPIX, UNFIXABLE, BADDARK, BADFLAT, BADERR, NOSKY and
        NOT_ENOUGH_PSF.

    Returns
    -------
    combined : VisitFrame
        The visit spectra.
    pairs : list of DitherPair or None
        The pairs used, None if not dithered or only one exposure.

    Raises
    ------
    ValueError
        If ``frames`` and ``shifts`` differ in length, or no pairs can be
        made.
    """

    if len(frames) != len(shifts):
        raise ValueError("frames and shifts must have the same length")
    if len(frames) == 1:
        return copy.deepcopy(frames[0]), None
    if no_dither:
        output = combine_pair_frames(
            frames,
            fiber_types=fiber_types,
            no_scale=no_scale,
            median_scale=median_scale,
            global_weight=global_weight,
            average_wave=average_wave,
            bad_mask=bad_mask,
        )
        _combined_header(output, frames, frames, None, shifts,
                         global_weight=global_weight)
        return output, None
    pairs = dither_pairs(shifts, snsort=True)
    reference_index = int(pairs[0].index[0])
    pair_frames = [
        interlace_frame_pair(
            frames,
            pair,
            reference_index=reference_index,
            fiber_types=fiber_types,
            no_scale=no_scale,
            median_scale=median_scale,
            new_error=new_error,
            npad=npad,
            average_wave=average_wave,
            bad_mask=bad_mask,
        )
        for pair in pairs
    ]
    output = combine_pair_frames(
        pair_frames,
        fiber_types=fiber_types,
        no_scale=no_scale,
        median_scale=median_scale,
        global_weight=global_weight,
        average_wave=average_wave,
        bad_mask=bad_mask,
    )
    _combined_header(output, pair_frames, frames, pairs, shifts,
                     global_weight=global_weight)
    return output, pairs


def _combined_header(output, combframes, allframes, pairs, shifts, *,
                     global_weight=False):
    """Header bookkeeping at the end of APDITHERCOMB (apdithercomb.pro)."""
    from astropy.io import fits as _fits
    from astropy.time import Time

    def headers(frame):
        """The three chip headers of a frame, converted to FITS headers."""
        out = []
        for chip in frame:
            if chip.header is None:
                chip.header = _fits.Header()
            elif not isinstance(chip.header, _fits.Header):
                chip.header = _fits.Header(chip.header)
            out.append(chip.header)
        return out

    def first_header(frame):
        """Header of chip a, or an empty header."""
        header = frame.chipa.header
        return header if header is not None else _fits.Header()

    def add(key, value, comment=None):
        """Set a card on all chip headers of the output."""
        for header in headers(output):
            header[key] = value if comment is None else (value, comment)

    def history(text):
        """Add a HISTORY line to all chip headers of the output."""
        for header in headers(output):
            header.add_history(text)

    lead = "APDITHERCOMB: "
    npairs = len(combframes)
    history(lead + f"Combining {npairs} dither pairs")
    history(lead + ("Using global spectrum weighting" if global_weight
                    else "Using pixel-by-pixel weighting"))
    if pairs is not None:
        for i, (pair, frame) in enumerate(zip(pairs, combframes)):
            history(lead + f"Pair {i + 1}")
            history(lead + Path(str(frame.metadata.get("filename1", ""))).name)
            history(lead + f"Shift={float(pair.shift[0]):g} at row 0")
            history(lead + Path(str(frame.metadata.get("filename2", ""))).name)
            history(lead + f"Shift={float(pair.shift[1]):g} at row 0")
        add("NPAIRS", str(npairs))
        add("NCOMBINE", str(npairs * 2))
        number = 0
        for pair in pairs:
            for k in range(2):
                number += 1
                add(f"SHIFT{number}", float(pair.shift[k]))
                add(f"FRAME{number}", int(pair.framenum[k]))
    else:
        names = [getattr(s, "framenum", None) for s in shifts]
        add("NCOMBINE", len(names))
        for i, name in enumerate(names):
            add(f"FRAME{i + 1}", name)
    total = sum(float(first_header(f).get("EXPTIME", 0.0)) for f in combframes)
    add("EXPTIME", total, "Total visit exposure time per dither pos")
    if npairs == 1:
        return      # IDL returns here for a single pair
    jdmid = []
    exptime = []
    for frame in allframes:
        header = first_header(frame)
        exp = float(header.get("EXPTIME", 0.0))
        if "JD-MID" in header:
            jd = float(header["JD-MID"])
        elif "DATE-OBS" not in header:
            return          # no timing information to combine
        else:
            jd = Time(header["DATE-OBS"], format="isot", scale="utc").jd + \
                0.5 * exp / 86400.0
        jdmid.append(jd - 2400000.0)
        exptime.append(exp)
    jdmid = np.asarray(jdmid)
    exptime = np.asarray(exptime, dtype=np.float64)
    comb_jdmid = float(np.sum(exptime * jdmid) / np.sum(exptime)) + 2400000.0
    comb_utmid = Time(comb_jdmid, format="jd", scale="utc").isot
    add("UT-MID", comb_utmid, "Date at midpoint of visit")
    add("JD-MID", comb_jdmid, "JD at midpoint of visit")
    first = int(np.argmin(jdmid))
    add("DATE-OBS", first_header(allframes[first]).get("DATE-OBS"))
