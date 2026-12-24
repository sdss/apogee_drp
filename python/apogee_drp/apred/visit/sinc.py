"""Sinc interpolation of interlaced, undersampled APOGEE spectra.

Python version of IDL ``sincinterlaced.pro`` and of the pair interlacing in
``apdithercomb.pro``: two exposures dithered by about half a pixel are
interpolated onto a common grid with twice as many pixels.  These are pure
array functions; :mod:`.combine` applies them to frames.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...utils import numerics


def _safe_sinc(x: np.ndarray, frequency: float) -> np.ndarray:
    """Gaussian-damped sinc kernel used by IDL SINC_INTERLACED.

    Parameters
    ----------
    x : numpy.ndarray
        Offsets from the interpolation point, in pixels.
    frequency : float
        Frequency of the sinc: ``sinc(frequency * x)``, where ``sinc(z) =
        sin(pi z) / (pi z)``.

    Returns
    -------
    numpy.ndarray
        ``exp(-(x / 3.25)**2) * sinc(frequency * x)``.
    """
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
    apart = numerics.convol(left, afunc)

    x2 = np.arange(ksize, dtype=np.float64) - (ksize // 2)
    x2 -= outshift - shift
    x2 = -x2
    sincx2 = _safe_sinc(x2, 1.0)
    sinc2x2 = _safe_sinc(x2, 2.0)
    bfunc = sinc2x2 - cot_factor * x2 * sincx2**2
    bpart = numerics.convol(right, bfunc)
    output = apart + bpart

    variance = None
    if have_errors:
        variance = numerics.convol(leftvar, afunc**2)
        variance += numerics.convol(rightvar, bfunc**2)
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
