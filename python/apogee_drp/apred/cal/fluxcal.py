"""Build APOGEE relative-flux and blackbody-response calibrations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import warnings

from ...utils.numerics import idl_robust_poly_fit

import numpy as np
from astropy.io import fits
from scipy.ndimage import uniform_filter1d

from ...utils import apload
from ...utils.bitmask import PixelBitMask
from ..process import process
from .utils import (product_build_lock,robust_polyfit,running_nanmedian,
                    interpolate_nonfinite,planck)

CHIPS = ("a", "b", "c")
__all__ = [
    "build_flux", "build_response", "make_flux_calibrations",
    "make_reference_spectra"
]


def _idl_median(values, axis=None):
    """NaN-ignoring median with IDL MEDIAN semantics (no /EVEN).

    For an even number of finite values IDL returns the upper of the two
    middle values rather than their mean.
    """
    data = np.sort(np.asarray(values, dtype=float), axis=axis)  # NaNs last
    if axis is None:
        data, axis = data.ravel(), 0
    count = np.sum(np.isfinite(data), axis=axis, keepdims=True)
    index = np.minimum(count // 2, data.shape[axis] - 1)
    result = np.take_along_axis(data, index, axis=axis)
    result = np.where(count > 0, result, np.nan)
    return np.squeeze(result, axis=axis)


def _idl_medfilt(values, width):
    """IDL MEDFILT1D/MEDFILT2D(dim=1) with /EDGE along axis 0.

    Interior points get the NaN-ignoring, upper-middle (no /EVEN) median of
    a centred ``width`` window; the first and last ``width//2`` points copy
    the nearest interior value.
    """
    from numpy.lib.stride_tricks import as_strided  # numpy<1.20 has no sliding_window_view
    data = np.asarray(values, dtype=float)
    squeeze = data.ndim == 1
    if squeeze:
        data = data[:, None]
    width, half = int(width), int(width) // 2
    result = np.empty_like(data)
    for start in range(0, data.shape[1], 16):
        block = np.ascontiguousarray(data[:, start:start + 16])
        nout = block.shape[0] - width + 1
        windows = as_strided(block, shape=(nout, block.shape[1], width),
                             strides=(block.strides[0], block.strides[1], block.strides[0]),
                             writeable=False)  # (n-w+1, nf, w)
        result[half:half + windows.shape[0], start:start + 16] = _idl_median(windows, axis=-1)
    result[:half] = result[half]
    result[data.shape[0] - half:] = result[data.shape[0] - half - 1]
    return result[:, 0] if squeeze else result


def make_reference_spectra(fluxes, masks=None, *, telescope="apo25m",
                           exptype="UNKNOWN", wavelengths=None, bbtemp=None,
                           absolute=False, bad_pixel_bits=None,
                           median_width=41):
    """Construct the original and fitted lamp reference spectra."""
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
        half = int(width) // 2
        values[:half] = values[half]
        values[-half:] = values[-half - 1]
        return values

    original = np.empty((npix, 3), float)
    for chip, (flux, mask) in enumerate(zip(arrays, masks)):
        # IDL apmkfluxcal: use fibers whose (unmasked) median level is > 0.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            level = _idl_median(flux, axis=0)
        work = flux.copy()
        if mask is not None:
            if np.shape(mask) != flux.shape:
                raise ValueError("mask and flux shapes must match")
            work[(np.asarray(mask, dtype=np.uint64) & bits) != 0] = np.nan
        work[:, ~(np.isfinite(level) & (level > 0))] = np.nan
        smooth = _idl_medfilt(work, median_width)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reference = _idl_median(smooth, axis=1)
        reference[:4] = np.nan
        reference[-4:] = np.nan
        # IDL then smooths the fiber median once more: MEDFILT1D(...,41,/edge).
        original[:, chip] = _idl_medfilt(reference, 41)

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
    medians = np.nanmedian(ratio, axis=0)
    broken = np.flatnonzero(~np.isfinite(medians))
    targets = list(broken)
    if int(mjd) >= 59556:
        targets = list((87, 218) if telescope == "lco25m" else (75, 225)) + targets
    good = np.flatnonzero(np.isfinite(medians))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        global_ratio = _idl_median(ratio, axis=1)
    for target in sorted(set(t for t in targets if 0 <= t < ratio.shape[1])):
        candidates = good[good != target]
        nearest = candidates[np.argsort(np.abs(candidates - target))[:2]]
        if nearest.size == 2 and abs(int(nearest[0]) - target) < 10:
            ratio[:, target] = np.nanmean(ratio[:, nearest], axis=1)
        else:
            ratio[:, target] = global_ratio


def make_flux_calibrations(fluxes, masks, reference, *, mjd,
                           telescope="apo25m", bad_pixel_bits=None,
                           littrow_bit=None, median_width=51,
                           fill_width=201, smooth_width=100):
    """Calculate relative-flux images and normalized fiber throughputs."""
    if len(fluxes) != 3 or len(masks) != 3:
        raise ValueError("fluxes and masks must each contain three arrays")
    bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
    ghost = (PixelBitMask().getval("LITTROW_GHOST") if littrow_bit is None
             else int(littrow_bit))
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
        pixel = np.arange(flux.shape[0], dtype=float)
        for fiber in range(flux.shape[1]):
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
        smoothed = _idl_medfilt(ratio, median_width)
        missing = ~np.isfinite(smoothed)
        for fiber in np.flatnonzero(missing.any(axis=0) & np.isfinite(smoothed).any(axis=0)):
            fallback = _idl_medfilt(smoothed[:, fiber], fill_width)
            smoothed[missing[:, fiber], fiber] = fallback[missing[:, fiber]]
        smoothed = interpolate_nonfinite(smoothed)
        # IDL SMOOTH uses width+1 for an even width; /EDGE_TRUNCATE = nearest.
        width = int(smooth_width) + (1 - int(smooth_width) % 2)
        smoothed = uniform_filter1d(smoothed, size=width,
                                    axis=0, mode="nearest")
        throughput = _idl_median(smoothed, axis=0)
        throughput /= _idl_median(throughput)
        results.append(smoothed.astype(np.float32))
        throughputs.append(throughput.astype(np.float32))
    return results, throughputs


def _write_flux(filename, calibration, throughput, reference, original,
                header, *, apred, exptype):
    primary = fits.PrimaryHDU(header=header.copy())
    primary.header["OBSTYPE"] = "FLUXCORR"
    primary.header["APRED"] = str(apred)
    primary.header["LAMPTYPE"] = str(exptype)
    flux_hdu = fits.ImageHDU(calibration.T, name="RELATIVE FLUX")
    flux_hdu.header["BUNIT"] = "Relative Flux"
    thru_hdu = fits.ImageHDU(throughput, name="THROUGHPUT")
    thru_hdu.header["BUNIT"] = "Throughput"
    ref_hdu = fits.ImageHDU(np.asarray(reference, np.float32), name="REFERENCE SPECTRUM")
    med_hdu = fits.ImageHDU(np.asarray(original, np.float32), name="MEDIAN REFERENCE SPECTRUM")
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary, flux_hdu, thru_hdu, ref_hdu, med_hdu]).writeto(
        filename, overwrite=True)

        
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
    """Reduce lamp exposure(s) and build three relative-flux calibrations."""
    del plate, plugid
    if holtz:
        raise NotImplementedError("the obsolete holtz algorithm is not supported")
    frames = [int(value) for value in np.atleast_1d(ims)]
    if not frames:
        raise ValueError("ims must contain at least one exposure")
    fluxid = frames[0]
    load = apload.ApLoad(apred=apred, telescope=telescope)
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
        for chip in CHIPS:
            path = Path(load.filename("1D", num=fluxid, chip=chip))
            if path.exists() or path.is_symlink():
                path.unlink()
                
        process(frames, load=load, fluxid=0, nocr=True, nfs=1,
                doproc=True,cmjd=cmjd, darkid=darkid, flatid=flatid,
                # IDL mkflux calls approcess without waveid: the flux
                # extraction is wavelength-free (waveid is only used below for
                # BLACKBODY references).
                psfid=psfid, modelpsf=modelpsf, waveid=None,
                littrowid=littrowid, persistid=persistid, clobber=clobber,
                onedclobber=onedclobber, unlock=unlock, verbose=verbose)

        spectra = load.spectrum(fluxid)
        chips = [spectra[chip] for chip in CHIPS]
        # ap1D arrays are [fiber, pixel] (file layout); the flux algorithms
        # work on [pixel, fiber] (IDL order), and _write_flux transposes back.
        fluxes = [np.asarray(chip["flux"]).T for chip in chips]
        masks = [np.asarray(chip["mask"]).T for chip in chips]
        exptype = chips[0]["header"].get("EXPTYPE", "UNKNOWN")
        wavelengths = None
        if str(exptype).strip().upper() == "BLACKBODY":
            if waveid is None:
                raise ValueError("BLACKBODY calibration requires waveid")
            waves = load.wave(waveid)
            wavelengths = [_central_wavelength(waves[chip]["wavelength"])
                           for chip in CHIPS]
        reference, original = make_reference_spectra(
            fluxes, masks, telescope=telescope, exptype=exptype,
            wavelengths=wavelengths, bbtemp=bbtemp)
        calibrations, throughputs = make_flux_calibrations(
            fluxes, masks, reference, mjd=int(load.cmjd(fluxid)),
            telescope=telescope)
        for index, filename in enumerate(outputs):
            _write_flux(filename, calibrations[index], throughputs[index],
                        reference[:, index], original[:, index],
                        chips[0]["header"], apred=apred, exptype=exptype)
    if temp is not None:
        build_response(fluxid, waveid=waveid, temp=temp, load=load,
                       clobber=clobber, unlock=unlock, verbose=verbose)


def build_response(number, *, waveid, temp, load=None, apred="daily",
                   telescope="apo25m", clobber=False, unlock=False,
                   verbose=False):
    """Build chip-level blackbody response vectors from Flux products."""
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
        references = [np.asarray(fits.getdata(name, 3), float)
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

