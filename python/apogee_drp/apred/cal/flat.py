"""APOGEE flat combination and calibration-product construction."""

import getpass
import os
import platform
import socket
from datetime import datetime

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation
from dlnpyutils import robust

from ...utils import apload, utils
from ...utils.bitmask import PixelBitMask
from .. import ap3d
from .utils import product_build_lock,nan_uniform_filter,safe_divide
from .flathtml import flathtml
from .flatplot import flatplot


CHIPS = ("a", "b", "c")
DETECTOR_SHAPE = (2048, 2048)
# IDL flatsum[800:1200,800:1000] (inclusive, [x,y]) -> rows 800..1000, cols 800..1200
NORM_SLICE = (slice(800, 1001), slice(800, 1201))
A_OUTER_SLICE = (slice(500, 1501), slice(1950, 2045))
B_LEFT_SLICE = (slice(500, 1501), slice(5, 101))
C_INNER_SLICE = (slice(500, 1501), slice(5, 101))
B_RIGHT_SLICE = (slice(500, 1501), slice(1950, 2045))

__all__ = [
    "CHIPS", "build_flat", "combine_flat_frames", "make_flat_chip",
    "normalize_flat_chips",
]

def _idl_median(values, axis=None):
    """IDL MEDIAN without /EVEN: NaNs ignored, upper middle of an even count."""
    data = np.asarray(values)
    if axis is None:
        data = np.sort(data, axis=None)
        data = data[np.isfinite(data)]
        return data[data.size // 2] if data.size else np.float32(np.nan)
    ordered = np.sort(data, axis=axis)                     # NaNs last
    count = np.sum(np.isfinite(ordered), axis=axis, keepdims=True)
    index = np.minimum(count // 2, data.shape[axis] - 1)
    value = np.take_along_axis(ordered, index, axis=axis)
    return np.squeeze(np.where(count > 0, value, np.nan), axis=axis)


def _idl_zap(image, xwidth=100, ywidth=10):
    """IDL ``zap(image, [xwidth, ywidth])``: running median, numpy (y, x).

    The window is x-xwidth/2..x+xwidth/2, y-ywidth/2..y+ywidth/2, truncated
    at the edges; NaNs are ignored and an even count takes the upper middle.
    """
    from numpy.lib.stride_tricks import as_strided
    data = np.asarray(image, dtype=np.float32)
    ny, nx = data.shape
    hx, hy = int(xwidth) // 2, int(ywidth) // 2
    wx, wy = 2 * hx + 1, 2 * hy + 1
    padded = np.full((ny + 2 * hy, nx + 2 * hx), np.inf, dtype=np.float32)
    inner = np.where(np.isfinite(data), data, np.inf)
    padded[hy:hy + ny, hx:hx + nx] = inner
    result = np.empty_like(data)
    for y in range(ny):
        block = padded[y:y + wy]
        windows = as_strided(block, shape=(nx, wy, wx),
                             strides=(block.strides[1], block.strides[0],
                                      block.strides[1])).reshape(nx, wy * wx)
        count = np.isfinite(windows).sum(axis=1)
        kth = count // 2
        part = np.partition(windows, np.unique(np.minimum(kth, wy * wx - 1)), axis=1)
        value = part[np.arange(nx), np.minimum(kth, wy * wx - 1)]
        result[y] = np.where(count > 0, value, np.nan)
    return result


def _idl_grow_mask(mask, localflat, low=0.95, high=1.05, niter=11):
    """IDL mkflat neighbour growth on the flattened image.

    Neighbours are found with flat-index offsets, so they wrap across rows
    as in IDL; bit 4 is ORed onto every qualifying neighbour, masked or not.
    """
    flatmask = mask.reshape(-1)
    local = np.asarray(localflat).reshape(-1)
    npix = flatmask.size
    offsets = (-1, 1, -2049, -2048, -2047, 2047, 2048, 2049)
    with np.errstate(invalid="ignore"):
        for _ in range(niter):
            masked = np.flatnonzero(flatmask > 0)
            for offset in offsets:
                neighbors = masked + offset
                neighbors[(neighbors < 0) | (neighbors > npix)] = 0
                neighbors = np.minimum(neighbors, npix - 1)   # IDL clips
                values = local[neighbors]
                flatmask[neighbors[values < low]] |= np.uint8(4)
                flatmask[neighbors[values > high]] |= np.uint8(4)
    return mask


def _normalization_median(array, region, label):
    """Return a valid normalization median (IDL MEDIAN semantics)."""
    value = _idl_median(np.asarray(array)[region])
    if not np.isfinite(value) or value == 0:
        raise ValueError(f"Invalid {label} normalization: {value}")
    return np.float32(value)


def normalize_flat_chips(flatsum):
    """Normalize three summed detector flats across their chip boundaries."""
    flatsum = np.asarray(flatsum, dtype=np.float32).copy()
    if flatsum.shape != DETECTOR_SHAPE + (3,):
        raise ValueError(
            "flatsum must have shape (2048, 2048, 3); "
            f"received {flatsum.shape}"
        )

    middle_norm = _normalization_median(
        flatsum[:, :, 1], NORM_SLICE, "middle-chip"
    )
    flatsum[:, :, 1] /= middle_norm

    # IDL images are indexed (x, y), whereas Python/FITS arrays are (y, x).
    a_outer = _normalization_median(
        flatsum[:, :, 0],
        A_OUTER_SLICE,
        "chip-a outer edge",
    )
    b_left = _normalization_median(
        flatsum[:, :, 1],
        B_LEFT_SLICE,
        "chip-b left edge",
    )
    c_inner = _normalization_median(
        flatsum[:, :, 2],
        C_INNER_SLICE,
        "chip-c inner edge",
    )
    b_right = _normalization_median(
        flatsum[:, :, 1],
        B_RIGHT_SLICE,
        "chip-b right edge",
    )

    flatsum[:, :, 0] /= a_outer / b_left
    flatsum[:, :, 2] /= c_inner / b_right
    return flatsum


def make_flat_chip(flat,flatmask,dithered=False,kludge=False,bad_pixel_bits=None):
    """Create the flat, spectral-flat, and mask arrays for one chip.

    This function contains no APOGEE path handling or FITS I/O, making it
    suitable for direct unit testing with synthetic arrays.
    """
    flat = np.asarray(flat, dtype=np.float32).copy()
    flatmask = np.asarray(flatmask)
    if flat.shape != flatmask.shape:
        raise ValueError("flat and flatmask must have identical shapes")
    if flat.ndim != 2:
        raise ValueError("flat and flatmask must be two-dimensional")

    if bad_pixel_bits is None:
        bad_pixel_bits = PixelBitMask().badval()

    mask = np.zeros(flat.shape, dtype=np.uint8)
    reduction_bad = (flatmask.astype(np.uint64) & bad_pixel_bits) != 0
    flat[reduction_bad] = np.nan
    mask[reduction_bad] |= np.uint8(1)

    # IDL: localflat = flat/zap(flat,[100,10])
    with np.errstate(invalid="ignore", divide="ignore"):
        localflat = flat / _idl_zap(flat, 100, 10)
        rejected = (localflat < 0.85) | (flat < 0.1) | (localflat > 1.25)
    mask[rejected] |= np.uint8(2)
    _idl_grow_mask(mask, localflat)

    zero = np.isfinite(flat) & (flat == 0)
    mask[zero] |= np.uint8(8)
    flat[zero] = np.nan

    if dithered:
        smooth = nan_uniform_filter(flat, size=100)
        row_level = np.nanmean(smooth, axis=1)[:, None]
        column_level = np.nanmean(smooth, axis=0)[None, :]

        spectral_flat = nan_uniform_filter(flat, size=(1, 50))
        flat = safe_divide(flat, spectral_flat)
        flat *= safe_divide(
            smooth,
            row_level * column_level,
        )

        if kludge:
            width = min(14, flat.shape[0] // 2)
            for row in list(range(width)) + list(
                range(flat.shape[0] - width, flat.shape[0])
            ):
                bad = ~np.isfinite(flat[row, :])
                flat[row, bad] = 1.0
                mask[row, bad] = 0
    else:
        # Preserve the historical behavior: record an estimate of the
        # spectral signature, but do not divide it out of the flat.
        # IDL: cols[icol]=median(flat[icol,*]) (no /EVEN: upper middle of
        # an even count, NaNs ignored), then ROBUST_POLY_FIT(x,cols,2).
        from ...utils.numerics import idl_robust_poly_fit
        ordered = np.sort(flat, axis=0)  # NaNs last
        count = np.sum(np.isfinite(ordered), axis=0)
        profile = np.where(count > 0, ordered[np.minimum(count // 2, flat.shape[0] - 1),
                                             np.arange(flat.shape[1])], np.nan)
        x = np.arange(flat.shape[1], dtype=float)
        good = np.isfinite(profile)
        if np.count_nonzero(good) >= 3:
            coefficients = idl_robust_poly_fit(x[good], profile[good], 2)
            profile = np.polynomial.polynomial.polyval(x, coefficients)
        else:
            profile = np.ones(flat.shape[1], dtype=float)
        spectral_flat = np.broadcast_to(
            profile[None, :], flat.shape
        ).copy()

    flat[~np.isfinite(flat)] = 0.0
    spectral_flat[~np.isfinite(spectral_flat)] = 0.0
    return flat, spectral_flat, mask


def combine_flat_frames(load, images, nrep):
    """Median groups of ap2D frames and sum the resulting groups."""
    flatsum = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.float32)   # IDL fltarr
    flatmasks = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.uint32)
    first_header = None

    for start in range(0, len(images), nrep):
        group = images[start : start + nrep]
        group_frames = {
            int(number): load.frame(int(number))
            for number in group
        }
        for ichip, chip in enumerate(CHIPS):
            samples = []
            for number in group:
                frame = group_frames[int(number)][chip]
                if first_header is None:
                    first_header = frame["header"].copy()
                samples.append(
                    np.asarray(frame["flux"], dtype=np.float32))
                flatmasks[:, :, ichip] = frame["mask"]

            if len(samples) == 1:
                flatsum[:, :, ichip] += samples[0]
            else:
                flatsum[:, :, ichip] += _idl_median(np.stack(samples), axis=0)

    if first_header is None:
        raise RuntimeError("No ap2D flat frames were read")
    return flatsum, flatmasks, first_header


def _add_provenance(header, darkfile, flatid):
    """Add calibration and software provenance to a FITS header."""
    header["DARKFILE"] = (
        os.path.basename(darkfile) if darkfile else "NONE", "dark file"
    )
    header["FLATID"] = (int(flatid), "flat calibration ID")

    gitvers = utils.software_version()
    softvers = utils.reduction_version()
    header["V_APRED"] = (gitvers, "apogee software version")
    header["APRED"] = (softvers, "apogee reduction version")

    module = __name__.split(".")[-1]
    header.add_history(
        f"{module}: "
        + datetime.now().astimezone().strftime("%a %b %d %H:%M:%S %Y")
    )
    header.add_history(f"{module}: {getpass.getuser()} on {socket.gethostname()}")
    header.add_history(
        f"{module}: Python {platform.python_version()} "
        f"{platform.system().lower()} {platform.machine()}"
    )
    header.add_history(f"{module}: APOGEE Reduction Pipeline Version: {softvers}")


def build_flat(images, apred="daily", telescope="apo25m", detid=None,
               darkid=None, clobber=False, process_clobber=False, kludge=False,
               nrep=1, dithered=False, unlock=False, verbose=False):
    """Make APOGEE superflat calibration files from individual flat ramps."""
    images = np.atleast_1d(images).astype(np.int64)
    if images.size == 0:
        raise ValueError("images must contain at least one exposure number")
    nrep = int(nrep)
    if nrep < 1:
        raise ValueError("nrep must be at least 1")

    flatid = int(images[0])
    load = apload.ApLoad(apred=apred, telescope=telescope)

    with product_build_lock(load, "flat", flatid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, files):
        if not build:
            return

        output_files = files[:3]
        summary_file = files[3]
        flatdir = load.filename("Flat", num=flatid, directory=True)

        ap3d.process_exposures(
            images,
            load=load,
            detectorid=detid,
            darkid=darkid,
            overwrite=process_clobber,
            verbose=verbose,
            detect_cosmic_rays=False,
            up_the_ramp=False,
            nfowler=1,
        )
        flatsum, flatmasks, header = combine_flat_frames(load, images, nrep)
        flatsum = normalize_flat_chips(flatsum)

        dtype = np.dtype([("NAME", "S256"), ("NUM", np.int64), ("NFRAMES", np.int32)])
        flatlog = np.zeros(3, dtype=dtype)
        plotdir = os.path.join(flatdir, "plots")
        os.makedirs(plotdir, exist_ok=True)

        for ichip, chip in enumerate(CHIPS):
            flat, spectral_flat, mask = make_flat_chip(flatsum[:, :, ichip],
                                                       flatmasks[:, :, ichip],
                                                       dithered=dithered,
                                                       kludge=kludge)
            chip_header = header.copy()
            darkfile = (
                load.filename("Dark", num=darkid, chip=chip)
                if darkid is not None and int(darkid) > 0
                else None
            )
            _add_provenance(chip_header,darkfile,flatid)

            outfile = output_files[ichip]
            hdul = fits.HDUList(
                [
                    fits.PrimaryHDU(header=chip_header),
                    fits.ImageHDU(flat.astype(np.float32), name="FLAT"),
                    fits.ImageHDU(
                        spectral_flat.astype(np.float32),
                        name="SPECTRAL FLAT",
                    ),
                    fits.ImageHDU(mask, name="MASK"),
                ]
            )
            hdul.writeto(outfile, overwrite=True)

            flatplot(flat,os.path.join(plotdir,
                                       os.path.splitext(os.path.basename(outfile))[0]))
            flatlog[ichip] = (outfile.encode(),flatid,len(images))

        fits.BinTableHDU(flatlog, name="FLATLOG").writeto(summary_file, overwrite=True)
        flathtml(flatdir,[{"num": flatid, "nframes": len(images)}])
