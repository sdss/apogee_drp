"""Build the APOGEE flux (apFlux) and response (apResponse) calibrations.

Python version of IDL ``mkflux.pro``/``apmkfluxcal.pro`` and
``mkresponse.pro``.  The fibers do not all transmit the same amount of
light, and their response changes slightly with wavelength.  The flux
calibration measures both from an exposure where every fiber sees the same
light (a dome flat, or a quartz or blackbody lamp), so ap1dvisit can
divide them out.  The response calibration turns a blackbody-lamp flux
calibration into an absolute response.  ``makecal --flux <id>`` calls
:func:`build_flux` with the calibrations valid on the exposure's MJD.

What :func:`build_flux` does
----------------------------
1. Reduces the exposure to 1D (``process``: ap3d and ap2d, extracted with
   the given PSF or model PSF; no wavelengths are needed).
2. Makes the reference spectrum, the light every fiber should see
   (:func:`make_reference_spectra`): for a blackbody, a Planck function;
   otherwise the median over fibers of the median-filtered spectra,
   smoothed with a 4th-order polynomial across the three chips.
3. Makes the flux calibration (:func:`make_flux_calibrations`): each
   fiber divided by the reference, with dead and FPI fibers repaired and
   the Littrow ghost columns of chip b interpolated in every fiber, then
   filtered and smoothed; and each fiber's throughput,
   the median of its ratio relative to the median fiber.
4. Writes apFlux-<chip>-<id> (the correction, the throughput and the
   reference spectra).
5. With ``temp``, also builds the response (:func:`build_response`).

What :func:`build_response` does
--------------------------------
From an existing flux calibration of a blackbody exposure and a wavelength
solution: response = Planck(wavelength, temp) / reference spectrum,
normalized at the centre of chip b, written to apResponse-<chip>-<id>.

Spectra here are ordered (pixel, fiber), as in IDL; ap1D files are
(fiber, pixel) and are transposed on reading and writing.

Example
-------
>>> from apogee_drp.apred.cal.fluxcal import build_flux
>>> build_flux(58190015, apred="daily", telescope="apo25m",   # doctest: +SKIP
...            darkid=..., flatid=..., modelpsf=..., littrowid=...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import warnings

from ...utils.numerics import idl_robust_poly_fit

import numpy as np
from astropy.io import fits
from scipy.ndimage import uniform_filter1d

from ... import datamodel as dm
from ... import setting as _setting
from ...datamodel.calibration import FluxCal
from ...utils import apload
from ...utils.bitmask import PixelBitMask
from ...utils import numerics
from .. import ap3d
from .extraction import FLUX_3D
from ...utils.numerics import (robust_polyfit, running_nanmedian,
                               interpolate_nonfinite)
from ...utils.spectra import planck
from .extraction import BuilderSpectra, read_spectrum
from .utils import product_build_lock

CHIPS = ("a", "b", "c")

# Columns of chip b (ap1D pixel index, inclusive) where the Littrow ghost
#  lands in the dome-flat spectra, for each telescope.  The ghost adds light
#  at the same columns in every fiber, so without a repair the apFlux of every
#  fiber carries a bump there and every science spectrum gets a dip (peak of
#  the bump in production apFlux, Dec 2026 survey of all files: APO median
#  0.37%, up to 18%; LCO median 0.09%, up to 47%).  Measured from
#  sparse flats: ghost center APO 1403, LCO 1351; ghost extent center -50..+70
#  (APO) and -30..+60 (LCO) columns.  Each window adds 30 columns on both
#  sides to allow for drift of the ghost over the years (~+-30 columns seen
#  in production apFlux files).  Every fiber is replaced there by a robust
#  quadratic fit to LITTROW_FIT_WIDTH columns on each side
#  (:func:`_repair_littrow_window`), with or without an apLittrow mask.
LITTROW_FLUX_WINDOW = {"apo25m": (1323, 1503), "lco25m": (1291, 1441)}
# The APO 1-m feeds the same APOGEE-N spectrograph
LITTROW_FLUX_WINDOW["apo1m"] = LITTROW_FLUX_WINDOW["apo25m"]
# Columns used on each side of the window for the quadratic fit
LITTROW_FIT_WIDTH = 150
# Chip (index into CHIPS) that the Littrow ghost falls on
LITTROW_CHIP = 1
__all__ = [
    "build_flux", "build_response", "make_flux_calibrations",
    "make_reference_spectra"
]


def make_reference_spectra(fluxes, masks=None, *, telescope="apo25m",
                           exptype="UNKNOWN", wavelengths=None, bbtemp=None,
                           absolute=False, bad_pixel_bits=None,
                           median_width=41):
    """Make the lamp spectrum that every fiber is divided by.

    Python version of the reference part of IDL ``apmkfluxcal.pro``.

    For a ``"BLACKBODY"`` exposure the reference is a Planck function at
    ``bbtemp`` on the given wavelengths, normalized to 1 at the middle
    pixel of chip b unless ``absolute``.

    Otherwise (dome or quartz flats):

    1. For each chip, mask bad pixels and fibers whose median is <= 0,
       median filter each fiber along pixels (``median_width``), take the
       median over fibers, set the 4 pixels at each end to NaN, and median
       filter again (41 pixels).  This is the "original" (measured)
       reference.
    2. Fit a robust 4th-order polynomial to the three chips together, in
       pixel with the chips placed side by side with 150-pixel gaps (chip
       a on the left as in the arrays).  At LCO pixels 700-1900 of chip a
       are left out of the fit, and the fit for chip a is then multiplied
       by the ratio of the data to a quadratic fit outside that range, to
       keep a known feature.  This smooth fit is the reference.

    Parameters
    ----------
    fluxes : sequence of 3 array-like, each shape (npix, nfiber)
        ap1D flux of chips a, b, c, ordered (pixel, fiber).
    masks : sequence of 3 array-like, optional
        ap1D pixel masks, same shapes.  Default None (no masking).
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"`` (see step 2).  Default ``"apo25m"``.
    exptype : str, optional, keyword-only
        EXPTYPE of the exposure.  ``"BLACKBODY"`` uses a Planck function.
        Default ``"UNKNOWN"``.
    wavelengths : sequence of 3 array-like, optional, keyword-only
        Wavelength (Angstroms) of each pixel of each chip.  Required for
        BLACKBODY.
    bbtemp : float, optional, keyword-only
        Blackbody temperature in K.  Required for BLACKBODY.
    absolute : bool, optional, keyword-only
        BLACKBODY only: do not normalize.  Default False.
    bad_pixel_bits : int, optional, keyword-only
        Mask bits that mark a pixel bad.  Default
        ``PixelBitMask().badval()``.
    median_width : int, optional, keyword-only
        First median filter width in pixels.  Default 41.

    Returns
    -------
    reference : ndarray, shape (npix, 3)
        Smooth reference spectrum of each chip (the fit, or the Planck
        function).
    original : ndarray, shape (npix, 3)
        Measured median spectrum of each chip (or the unnormalized Planck
        function).

    Raises
    ------
    ValueError
        If there are not three 2-D arrays of the same shape, masks do not
        match, or BLACKBODY inputs are missing.
    """
    arrays = [np.asarray(flux, float) for flux in fluxes]
    if len(arrays) != 3 or any(array.ndim != 2 for array in arrays):
        raise ValueError("fluxes must contain three [pixel, fiber] arrays")
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("all flux arrays must have the same shape")
    npix, _ = arrays[0].shape
    if str(exptype).strip().upper() == "BLACKBODY":
        if wavelengths is None or len(wavelengths) != 3:
            raise ValueError("BLACKBODY calibration requires three wavelength arrays")
        if bbtemp is None:
            raise ValueError("BLACKBODY calibration requires bbtemp")
        original = np.column_stack([
            planck(np.asarray(wave, float), bbtemp) for wave in wavelengths])
        if original.shape != (npix, 3):
            raise ValueError("wavelength arrays must have one value per pixel")
        fitted = original.copy()
        if not absolute:
            fitted /= fitted[npix // 2, 1]
        return fitted, original

    bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
    if masks is None:
        masks = [None] * 3
    if len(masks) != 3:
        raise ValueError("masks must contain three arrays")
    def _edge_copy(values, width):
        # IDL MEDFILT1D(...,/edge): the first and last width//2 samples take
        # the nearest fully-filtered value.
        """Copy the nearest fully-filtered value into the ``width//2`` edge
        samples.
        """
        half = int(width) // 2
        values[:half] = values[half]
        values[-half:] = values[-half - 1]
        return values

    original = np.empty((npix, 3), float)
    for chip, (flux, mask) in enumerate(zip(arrays, masks)):
        # IDL apmkfluxcal: use fibers whose (unmasked) median level is > 0.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            level = numerics.median(flux, axis=0, dtype=np.float64)
        work = flux.copy()
        if mask is not None:
            if np.shape(mask) != flux.shape:
                raise ValueError("mask and flux shapes must match")
            work[(np.asarray(mask, dtype=np.uint64) & bits) != 0] = np.nan
        work[:, ~(np.isfinite(level) & (level > 0))] = np.nan
        smooth = numerics.idl_medfilt1d(work, median_width, edge_copy=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reference = numerics.median(smooth, axis=1, dtype=np.float64)
        reference[:4] = np.nan
        reference[-4:] = np.nan
        # IDL then smooths the fiber median once more: MEDFILT1D(...,41,/edge).
        original[:, chip] = numerics.idl_medfilt1d(reference, 41, edge_copy=1)

    offsets = np.array([-2048 - 150, 0, 2048 + 150], float)
    x = np.arange(npix, dtype=float)[:, None] - (npix - 1) / 2 + offsets
    good = np.isfinite(original)
    if telescope == "lco25m":
        flat_pixel = np.arange(3 * npix).reshape(npix, 3, order="F")
        good &= (flat_pixel < 700) | (flat_pixel > 1900)
    coefficients = idl_robust_poly_fit(x[good], original[good], 4)
    fitted = np.polynomial.polynomial.polyval(x, coefficients)
    if telescope == "lco25m":
        pixel = np.arange(npix, dtype=float)
        outside = (pixel < 700) | (pixel > 1900)
        redfit = idl_robust_poly_fit(pixel[outside], original[outside, 0], 2)
        fitted[:, 0] *= original[:, 0] / np.polynomial.polynomial.polyval(
            pixel, redfit)
    return fitted, original


def _repair_fibers(ratio, *, mjd, telescope):
    """Replace the response of the FPI fibers (after MJD 59556) and broken
    fibers by the mean of their two nearest good neighbours (within 10
    fibers), else by the median over fibers.

    Unlike IDL APMKFLUXCAL the fiber itself is excluded from its neighbours;
    IDL includes it, which halves the response of the FPI fibers (75 and 225
    at APO).
    """
    medians = np.nanmedian(ratio, axis=0)
    broken = np.flatnonzero(~np.isfinite(medians))
    targets = list(broken)
    if int(mjd) >= 59556:
        targets = list((87, 218) if telescope == "lco25m" else (75, 225)) + targets
    good = np.flatnonzero(np.isfinite(medians))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        global_ratio = numerics.median(ratio, axis=1, dtype=np.float64)
    for target in sorted(set(t for t in targets if 0 <= t < ratio.shape[1])):
        candidates = good[good != target]
        nearest = candidates[np.argsort(np.abs(candidates - target))[:2]]
        if nearest.size == 2 and abs(int(nearest[0]) - target) < 10:
            ratio[:, target] = np.nanmean(ratio[:, nearest], axis=1)
        else:
            ratio[:, target] = global_ratio


def _repair_littrow_window(ratio, window, fit_width=LITTROW_FIT_WIDTH):
    """Replace a fixed column window of every fiber by a quadratic fit.

    The Littrow ghost puts extra light at the same columns of chip b in all
    fibers of a dome flat.  For each fiber, the ratio inside ``window`` is
    replaced by a robust quadratic fitted to the finite values in the
    ``fit_width`` columns on each side.  This does not depend on the
    LITTROW_GHOST mask bits, which at APO come from a 2013 mask that misses
    the red part of the ghost and flag only scattered columns, and which do
    not exist at LCO.

    Parameters
    ----------
    ratio : ndarray, shape (npix, nfiber)
        Flux ratio (fiber / reference), modified in place.  NaN marks bad
        pixels; they are left out of the fit.
    window : tuple of int
        First and last column (inclusive) to replace.  Clipped to the array;
        nothing is done if it lies outside.
    fit_width : int, optional
        Number of columns on each side of the window used in the fit.
        Default ``LITTROW_FIT_WIDTH`` (150).

    Returns
    -------
    None
        ``ratio`` is changed in place.  A fiber with fewer than 4 finite
        values around the window is left as it was.
    """
    npix = ratio.shape[0]
    lo, hi = max(0, int(window[0])), min(npix - 1, int(window[1]))
    if hi < lo:
        return
    inside = np.arange(lo, hi + 1)
    start, stop = max(0, lo - int(fit_width)), min(npix, hi + 1 + int(fit_width))
    # Pixel coordinate centered on the window, for a well-conditioned fit
    center = 0.5 * (lo + hi)
    pixel = np.arange(start, stop, dtype=float) - center
    around = np.ones(stop - start, bool)
    around[lo - start:hi + 1 - start] = False
    for fiber in range(ratio.shape[1]):
        values = ratio[start:stop, fiber]
        good = around & np.isfinite(values)
        if good.sum() < 4:
            continue
        coefficients = idl_robust_poly_fit(pixel[good], values[good], 2)
        ratio[inside, fiber] = np.polynomial.polynomial.polyval(
            inside - center, coefficients)


def make_flux_calibrations(fluxes, masks, reference, *, mjd,
                           telescope="apo25m", bad_pixel_bits=None,
                           littrow_bit=None, littrow_window=None,
                           median_width=51, fill_width=201,
                           smooth_width=100):
    """Make the relative-flux correction of every fiber and pixel.

    Python version of the main part of IDL ``apmkfluxcal.pro``.  For each
    chip:

    1. Divide each fiber by the reference spectrum.  Ratios < 0.001, the 4
       pixels at each end and bad pixels are set to NaN.
    2. Replace the FPI fibers (rows 75 and 225 at APO, 87 and 218 at LCO,
       after MJD 59556, as they do not see the flat lamp) and fibers with
       no good pixels by the mean of their two nearest good fibers (if
       within 10 rows), otherwise by the median over all fibers.  Unlike
       IDL the fiber itself is not counted as its own neighbor; IDL does,
       which halves the response of the FPI fibers.
    3. The Littrow ghost: on chip b, every fiber's ratio in the fixed column
       window ``LITTROW_FLUX_WINDOW[telescope]`` is replaced by a robust
       quadratic fit to the ``LITTROW_FIT_WIDTH`` (150) columns on each side,
       whether or not the LITTROW_GHOST mask bit is set.  This is done
       before the filtering so the ghost is not smoothed into neighboring
       columns.  On chips a and c, pixels with the LITTROW_GHOST bit (if
       any) are replaced by a robust quadratic fit to the 50 pixels on each
       side, as in IDL.  (IDL repaired chip b the same way, but the APO
       mask misses the red part of the ghost and flags only scattered
       columns, and LCO has no mask, so the ghost stayed in apFlux.)
    4. Median filter each fiber (``median_width``), fill remaining gaps
       with a wider median (``fill_width``) and then by interpolation, and
       boxcar smooth (``smooth_width``).
    5. The throughput of each fiber is the median of its ratio, divided by
       the median over fibers.

    Parameters
    ----------
    fluxes : sequence of 3 array-like, each shape (npix, nfiber)
        ap1D flux of chips a, b, c, ordered (pixel, fiber).
    masks : sequence of 3 array-like, each shape (npix, nfiber)
        ap1D pixel masks.
    reference : array-like, shape (npix, 3)
        Reference spectrum of each chip (:func:`make_reference_spectra`).
    mjd : int, keyword-only
        MJD of the exposure, to decide whether FPI fibers exist.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"``, for the FPI fiber rows.  Default
        ``"apo25m"``.
    bad_pixel_bits : int, optional, keyword-only
        Mask bits that mark a pixel bad.  Default
        ``PixelBitMask().badval()``.
    littrow_bit : int, optional, keyword-only
        Mask bit of the Littrow ghost, used on chips a and c.  Default: the
        LITTROW_GHOST bit.
    littrow_window : tuple of int or False, optional, keyword-only
        First and last chip-b column (inclusive) of the Littrow repair.
        Default ``LITTROW_FLUX_WINDOW[telescope]``, or off when the instance
        setting ``littrow_window`` is false.  ``False`` turns the chip-b
        repair off.
    median_width : int, optional, keyword-only
        Median filter width in pixels.  Default 51.
    fill_width : int, optional, keyword-only
        Wider median filter for filling gaps.  Default 201.
    smooth_width : int, optional, keyword-only
        Boxcar width in pixels (an even value is increased by 1, as IDL
        ``SMOOTH`` does).  Default 100.

    Returns
    -------
    calibrations : list of 3 ndarray of float32, shape (npix, nfiber)
        Relative flux of each fiber and pixel.  Science spectra are
        divided by this.
    throughputs : list of 3 ndarray of float32, shape (nfiber,)
        Relative throughput of each fiber, median 1.

    Raises
    ------
    ValueError
        If the inputs do not have three chips or the shapes do not match.
    """
    if len(fluxes) != 3 or len(masks) != 3:
        raise ValueError("fluxes and masks must each contain three arrays")
    bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
    ghost = (PixelBitMask().getval("LITTROW_GHOST") if littrow_bit is None
             else int(littrow_bit))
    # None: the fixed window, unless the instance setting littrow_window is off
    if littrow_window is None and not _setting('littrow_window', True):
        littrow_window = False
    if littrow_window is None:
        if telescope not in LITTROW_FLUX_WINDOW:
            raise ValueError(f"no Littrow window for telescope {telescope!r}")
        window = LITTROW_FLUX_WINDOW[telescope]
    elif littrow_window is not False:
        window = tuple(int(value) for value in littrow_window)
        if len(window) != 2:
            raise ValueError("littrow_window must be (first, last) columns")
    results, throughputs = [], []
    for chip, (flux, mask) in enumerate(zip(fluxes, masks)):
        flux, mask = np.asarray(flux, float), np.asarray(mask)
        if flux.ndim != 2 or mask.shape != flux.shape:
            raise ValueError("flux and mask arrays must have matching 2-D shapes")
        if np.shape(reference) != (flux.shape[0], 3):
            raise ValueError("reference must have shape [pixel, 3]")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = flux / np.asarray(reference)[:, chip, None]
        ratio[ratio < 1e-3] = np.nan
        ratio[:4] = np.nan
        ratio[-4:] = np.nan
        ratio[(mask.astype(np.uint64) & bits) != 0] = np.nan
        _repair_fibers(ratio, mjd=mjd, telescope=telescope)
        if chip == LITTROW_CHIP:
            # Fixed window in every fiber, before the median and boxcar
            if littrow_window is not False:
                _repair_littrow_window(ratio, window)
            ghost_fibers = ()
        else:
            ghost_fibers = range(flux.shape[1])
        pixel = np.arange(flux.shape[0], dtype=float)
        for fiber in ghost_fibers:
            affected = np.flatnonzero((mask[:, fiber].astype(np.uint64) & ghost) != 0)
            if affected.size:
                ratio[affected, fiber] = np.nan
                lo, hi = max(0, affected[0] - 50), min(flux.shape[0], affected[-1] + 51)
                good = np.isfinite(ratio[lo:hi, fiber])
                if good.sum() > 2:
                    coefficients = idl_robust_poly_fit(
                        pixel[lo:hi][good], ratio[lo:hi, fiber][good], 2)
                    ratio[affected, fiber] = np.polynomial.polynomial.polyval(
                        pixel[affected], coefficients)
        smoothed = numerics.idl_medfilt1d(ratio, median_width, edge_copy=1)
        missing = ~np.isfinite(smoothed)
        for fiber in np.flatnonzero(missing.any(axis=0) & np.isfinite(smoothed).any(axis=0)):
            fallback = numerics.idl_medfilt1d(smoothed[:, fiber], fill_width, edge_copy=1)
            smoothed[missing[:, fiber], fiber] = fallback[missing[:, fiber]]
        smoothed = interpolate_nonfinite(smoothed)
        # IDL SMOOTH uses width+1 for an even width; /EDGE_TRUNCATE = nearest.
        width = int(smooth_width) + (1 - int(smooth_width) % 2)
        smoothed = uniform_filter1d(smoothed, size=width,
                                    axis=0, mode="nearest")
        throughput = numerics.median(smoothed, axis=0, dtype=np.float64)
        throughput /= numerics.median(throughput, dtype=np.float64)
        results.append(smoothed.astype(np.float32))
        throughputs.append(throughput.astype(np.float32))
    return results, throughputs


def _write_flux(filename, calibration, throughput, reference, original,
                header, *, apred, exptype):
    """Write one apFlux chip file through the datamodel.

    Parameters
    ----------
    filename : str or Path
    calibration : numpy.ndarray
        Relative flux response, (npix, nfiber); written transposed.
    throughput : numpy.ndarray
        Fiber throughput, (nfiber,).
    reference, original : array_like
        Reference spectrum and median reference spectrum, (npix,); written
        as float32.
    header : astropy.io.fits.Header
        Primary header (copied), to which OBSTYPE, APRED and LAMPTYPE are
        added.
    apred : str, keyword-only
    exptype : str, keyword-only
        Lamp type of the flux exposure.

    Returns
    -------
    None
    """
    primary = header.copy()
    primary["OBSTYPE"] = "FLUXCORR"
    primary["APRED"] = str(apred)
    primary["LAMPTYPE"] = str(exptype)
    dm.write_files(FluxCal(relflux=np.asarray(calibration).T,
                           throughput=np.asarray(throughput),
                           refspec=np.asarray(reference, np.float32),
                           medrefspec=np.asarray(original, np.float32),
                           header=primary), "Flux", filename)

        
def _central_wavelength(wavelength):
    """Return the central wavelength vector from an apWave array."""
    wavelength = np.asarray(wavelength, dtype=float)
    if wavelength.ndim == 1:
        return wavelength
    if wavelength.ndim != 2:
        raise ValueError(
            "wavelength array must have one or two dimensions"
        )
    if wavelength.shape[0] < wavelength.shape[1]:
        return wavelength[wavelength.shape[0] // 2]
    return wavelength[:, wavelength.shape[1] // 2]


def build_flux(ims: Sequence[int] | int, *, apred="daily", telescope="apo25m",
               cmjd=None, darkid=None, flatid=None, psfid=None, modelpsf=None,
               waveid=None, littrowid=None, persistid=None, clobber=False,
               onedclobber=False, bbtemp=None, plate=None, plugid=None,
               holtz=False, temp=None, unlock=False, verbose=False):
    """Build a relative flux calibration (apFlux) from a dome or lamp flat.

    Python version of IDL ``mkflux.pro``/``apmkfluxcal.pro``.
    ``makecal("flux", fluxid)`` and ``makecal --flux <fluxid>`` call it
    with the calibrations valid at the exposure's MJD.  The daily
    reduction divides science spectra by the result to correct for fiber
    throughput and fiber-to-fiber response differences.

    1. Processes the exposure to ap2D if needed (``process``: no
       cosmic-ray detection, Fowler sampling with 1 read) and reads its
       ap1X, the unfluxed extraction without wavelengths
       (:class:`.extraction.BuilderSpectra`: the ``2d`` step's ap1X, made
       now if missing; a private copy in ``flux/work/`` if the ap1X has
       other extraction settings).
    2. Makes the reference lamp spectrum (:func:`make_reference_spectra`).
       For a BLACKBODY exposure this is a Planck function, using the
       wavelengths of ``waveid``.
    3. Makes the relative flux of every fiber and pixel and the fiber
       throughputs (:func:`make_flux_calibrations`) and writes them.
    4. If ``temp`` is given, also builds the response calibration
       (:func:`build_response`), even if the flux calibration already
       existed.

    Parameters
    ----------
    ims : int or sequence of int
        Exposure number(s) of the flat.  The first is the flux ID and the
        only one used for the calibration.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"``.  Default ``"apo25m"``.
    cmjd : int, optional, keyword-only
        MJD used for processing.  Default: from the exposure number.
    darkid, flatid, littrowid, persistid : int, optional, keyword-only
        Calibrations used for processing.
    psfid : int, optional, keyword-only
        PSF used for extraction.
    modelpsf : int or str, optional, keyword-only
        Model PSF used for extraction instead of ``psfid``.
    waveid : int, optional, keyword-only
        Wavelength calibration.  Only used for BLACKBODY exposures and for
        the response.
    clobber : bool, optional, keyword-only
        Rebuild, and reprocess to ap2D, even if they exist.  Default
        False.
    onedclobber : bool, optional, keyword-only
        Re-extract the ap1X even if it is up to date.  Default False.
    bbtemp : float, optional, keyword-only
        Blackbody temperature in K for BLACKBODY exposures.
    plate, plugid : optional, keyword-only
        Ignored.
    holtz : bool, optional, keyword-only
        The old "holtz" algorithm.  Not supported; must be False.
    temp : float, optional, keyword-only
        If given, also build the response calibration for a blackbody at
        this temperature (K).
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``ims`` is empty, or a BLACKBODY exposure has no ``waveid``.
    NotImplementedError
        If ``holtz`` is True.
    RuntimeError
        If the product does not resolve to three chip files.

    Notes
    -----
    Writes ``<p>Flux-<chip>-<fluxid>.fits`` for each chip in
    ``cal/<instrument>/flux/``.  Primary HDU: the exposure's header plus
    OBSTYPE = FLUXCORR, APRED and LAMPTYPE.  Extensions: ``RELATIVE
    FLUX`` (float32, numpy shape (300, 2048)), ``THROUGHPUT`` (300
    values), ``REFERENCE SPECTRUM`` (the smooth reference) and ``MEDIAN
    REFERENCE SPECTRUM`` (the measured median), each 2048 values.

    Examples
    --------
    >>> from apogee_drp.apred.cal.fluxcal import build_flux
    >>> build_flux(61000005, darkid=15640003, flatid=2410013,   # doctest: +SKIP
    ...            modelpsf=39870034, littrowid=13400052)
    """
    del plate, plugid
    if holtz:
        raise NotImplementedError("the obsolete holtz algorithm is not supported")
    frames = [int(value) for value in np.atleast_1d(ims)]
    if not frames:
        raise ValueError("ims must contain at least one exposure")
    fluxid = frames[0]
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it.  The
    #  response (with temp) is still made from an existing flux cal.
    with product_build_lock(
        load, "flux", fluxid, clobber=clobber, unlock=unlock,
        verbose=verbose,
    ) as (build, outputs):
        if not build:
            if temp is not None:
                build_response(
                    fluxid, waveid=waveid, temp=temp, load=load,
                    clobber=clobber, unlock=unlock, verbose=verbose)
            return
        if len(outputs) != len(CHIPS):
            raise RuntimeError(
                f"Flux product {fluxid} resolved to {len(outputs)} files; "
                f"expected {len(CHIPS)}")
        # 1. Reduce the exposure to 2D (skipped where the ap2D exists, unless
        #  clobber), and extract its ap1X (no flux correction, of course)
        ap3d.process_exposures(frames, load=load, mjd=cmjd, darkid=darkid,
                               bpmid=darkid, flatid=flatid, littrowid=littrowid,
                               persistid=persistid, overwrite=clobber,
                               verbose=verbose, settings=FLUX_3D)
        # The dome's ap1X: unfluxed and wavelength-free, as IDL mkflux's
        # extraction (approcess without fluxid or waveid; waveid is only
        # used below for BLACKBODY references)
        with BuilderSpectra(load, "flux", fluxid,
                            clobber=(clobber or onedclobber), unlock=unlock,
                            verbose=verbose) as builder:
            files = builder.ap1x([fluxid], psfid=psfid, modelpsf=modelpsf)[fluxid]
            spectra = read_spectrum(files)
        chips = [spectra[chip] for chip in CHIPS]
        # ap1D arrays are [fiber, pixel] (file layout); the flux algorithms
        # work on [pixel, fiber] (IDL order), and _write_flux transposes back.
        fluxes = [np.asarray(chip["flux"]).T for chip in chips]
        masks = [np.asarray(chip["mask"]).T for chip in chips]
        # A blackbody reference needs the wavelengths of each pixel
        exptype = chips[0]["header"].get("EXPTYPE", "UNKNOWN")
        wavelengths = None
        if str(exptype).strip().upper() == "BLACKBODY":
            if waveid is None:
                raise ValueError("BLACKBODY calibration requires waveid")
            waves = load.wave(waveid)
            wavelengths = [_central_wavelength(waves[chip]["wavelength"])
                           for chip in CHIPS]
        # 2. The reference spectrum, and 3. the correction and throughputs
        reference, original = make_reference_spectra(
            fluxes, masks, telescope=telescope, exptype=exptype,
            wavelengths=wavelengths, bbtemp=bbtemp)
        calibrations, throughputs = make_flux_calibrations(
            fluxes, masks, reference, mjd=int(load.cmjd(fluxid)),
            telescope=telescope)
        # 4. Write apFlux-<chip>-<id>
        for index, filename in enumerate(outputs):
            # Each chip's own extraction header, without the ap1X's own
            # cards (the old ap1D had chip c's header in all three chips,
            # and the apFlux took chip a's)
            header = chips[index]["header"].copy()
            for key in ("FILETYPE", "R2DXKEY", "R2DPSF", "R2DMPSF", "R2DEXTT"):
                header.remove(key, ignore_missing=True, remove_all=True)
            _write_flux(filename, calibrations[index], throughputs[index],
                        reference[:, index], original[:, index],
                        header, apred=apred, exptype=exptype)
    # 5. The response calibration, if a blackbody temperature is given
    if temp is not None:
        build_response(fluxid, waveid=waveid, temp=temp, load=load,
                       clobber=clobber, unlock=unlock, verbose=verbose)


def build_response(number, *, waveid, temp, load=None, apred="daily",
                   telescope="apo25m", clobber=False, unlock=False,
                   verbose=False):
    """Build an absolute response calibration (apResponse) from a blackbody flux.

    Python version of the response part of IDL ``mkflux.pro``.
    ``makecal("response", number)`` and ``makecal --response <number>``
    call it with the ``temp`` of the response row in the master
    calibration file and the wave calibration valid at that MJD.

    For each chip, response = B(lambda, temp) x norm / reference, where B
    is the Planck function, ``reference`` is the REFERENCE SPECTRUM of the
    apFlux file of ``number`` (the measured lamp spectrum), and ``norm``
    makes the response equal to 1 at the middle pixel of chip b.
    Multiplying a flux-calibrated spectrum by it corrects the overall
    instrument response.

    Parameters
    ----------
    number : int
        Flux calibration ID of a blackbody (quartz lamp) exposure.  Also
        the response ID.  Its apFlux files must exist.
    waveid : int, keyword-only
        Wavelength calibration; its apWave files must exist.  Required.
    temp : float, keyword-only
        Lamp blackbody temperature in K.  Required.
    load : ApLoad, optional, keyword-only
        Loader to use; then ``apred`` and ``telescope`` are ignored.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"``.  Default ``"apo25m"``.
    clobber : bool, optional, keyword-only
        Rebuild even if it exists.  Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``waveid`` or ``temp`` is missing, the arrays do not match, the
        middle reference value is 0 or nonfinite, or the response has
        nonfinite values.
    FileNotFoundError
        If the apFlux or apWave files are missing.

    Notes
    -----
    Writes ``<p>Response-<chip>-<number>.fits`` for each chip in
    ``cal/<instrument>/flux/``: 2048 float32 values in the primary HDU,
    with APRED, BBTEMP and WAVEID in the header.

    Examples
    --------
    >>> from apogee_drp.apred.cal.fluxcal import build_response
    >>> build_response(61000005, waveid=60990000, temp=3400.0)   # doctest: +SKIP
    """
    if waveid is None or temp is None:
        raise ValueError("response calibration requires waveid and temp")
    if load is None:
        load = apload.ApLoad(apred=apred, telescope=telescope)
    else:
        apred = load.apred
    with product_build_lock(
        load, "response", number, clobber=clobber, unlock=unlock,
        verbose=verbose,
    ) as (build, outputs):
        if not build:
            return
        if len(outputs) != len(CHIPS):
            raise RuntimeError(
                f"Response product {number} resolved to {len(outputs)} "
                f"files; expected {len(CHIPS)}")
        # The flux calibration and wavelength solution must both exist
        flux_status = load.product_status("flux", number)
        wave_status = load.product_status("wave", waveid)
        missing = [
            filename
            for filename, complete in {**flux_status, **wave_status}.items()
            if not complete
        ]
        if missing:
            raise FileNotFoundError(
                "Missing Response dependency files: " + ", ".join(missing))
        flux_files = load.product_files("flux", number)
        references = [np.asarray(dm.read_files("Flux", name, fields=["refspec"]).refspec,
                                 float)
                      for name in flux_files]
        wave_products = load.wave(waveid)
        waves = [_central_wavelength(wave_products[chip]["wavelength"])
                 for chip in CHIPS]
        center = len(references[1]) // 2
        if (any(reference.ndim != 1 for reference in references) or
                any(wave.shape != reference.shape
                    for wave, reference in zip(waves, references))):
            raise ValueError(
                "Flux reference spectra and Wave arrays must be matching 1-D arrays")
        if not np.isfinite(references[1][center]) or references[1][center] == 0:
            raise ValueError("central Flux reference value must be finite and nonzero")
        # Response = Planck / reference, normalized at the centre of chip b
        normalization = references[1][center] / planck(waves[1][center], temp)
        for filename, reference, wave in zip(outputs, references, waves):
            with np.errstate(divide="ignore", invalid="ignore"):
                response = planck(wave, temp) * normalization / reference
            if not np.all(np.isfinite(response)):
                raise ValueError("Response contains nonfinite values")
            header = fits.Header({"APRED": str(apred), "BBTEMP": float(temp),
                                  "WAVEID": str(waveid)})
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            fits.PrimaryHDU(response.astype(np.float32), header).writeto(
                filename, overwrite=True)

