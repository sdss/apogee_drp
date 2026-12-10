"""Build APOGEE static persistence masks from dark/flat exposures."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from ...utils import apload
from ...utils.bitmask import PixelBitMask
from .utils import product_build_lock

CHIPS = ("a", "b", "c")
__all__ = ["build_persist", "make_persistence_mask"]


def _idl_zap(image, width):
    """IDL ``zap(image, width)`` without ``sig``: running median.

    For pixel (y, x) the window is rows y-wy/2..y+wy/2 and columns
    x-wx/2..x+wx/2 (integer division, so width 10 gives an 11-pixel window),
    truncated at the image edges, and IDL MEDIAN without /EVEN (the upper
    middle value for an even count).
    """
    data = np.asarray(image, dtype=float)
    ny, nx = data.shape
    hy, hx = int(width[1]) // 2, int(width[0]) // 2
    result = median_filter(data, size=(2 * hy + 1, 2 * hx + 1), mode="nearest")
    edge = np.zeros(data.shape, bool)
    edge[:hy] = edge[ny - hy:] = True
    edge[:, :hx] = edge[:, nx - hx:] = True
    for y, x in zip(*np.nonzero(edge)):
        region = np.sort(data[max(y - hy, 0):min(y + hy, ny - 1) + 1,
                              max(x - hx, 0):min(x + hx, nx - 1) + 1], axis=None)
        region = region[np.isfinite(region)]
        result[y, x] = region[region.size // 2] if region.size else np.nan
    return result


def make_persistence_mask(dark_flux, flat_flux, dark_mask=None, flat_mask=None,
                          *, threshold=0.1, smooth_size=(10, 10),
                          bad_pixel_bits=None):
    """Return the IDL-compatible severity mask and smoothed dark/flat rate."""
    dark = np.asarray(dark_flux, float)
    flat = np.asarray(flat_flux, float)
    if dark.ndim != 2 or dark.shape != flat.shape:
        raise ValueError("dark_flux and flat_flux must be matching 2-D arrays")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if (len(smooth_size) != 2 or
            any(int(value) != value or int(value) <= 0
                for value in smooth_size)):
        raise ValueError("smooth_size must contain two positive integers")

    bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
    bad = ~np.isfinite(dark) | ~np.isfinite(flat) | (flat == 0)
    for mask in (dark_mask, flat_mask):
        if mask is not None:
            if np.shape(mask) != dark.shape:
                raise ValueError("input masks must match the flux arrays")
            bad |= (np.asarray(mask).astype(np.uint64) & bits) != 0

    ratio = np.zeros_like(dark, dtype=float)
    np.divide(dark, flat, out=ratio, where=~bad)
    # ZAP(r,[10,10]) in the IDL code: an 11x11 running median with
    # truncated edges (not a 10x10 window with replicated edges).
    rate = _idl_zap(ratio, smooth_size)
    severity = np.zeros(dark.shape, dtype=np.int16)
    severity[rate > threshold / 4] = 4
    severity[rate > threshold / 2] = 2
    severity[rate > threshold] = 1
    return severity, rate.astype(np.float32)


def _process(load, frames, *, cmjd, darkid, flatid, clobber, unlock,
             verbose):
    from ..process import process

    return process(frames, load=load, cmjd=cmjd, darkid=darkid,
                   flatid=flatid, nfs=1, doap3dproc=True, clobber=clobber,
                   unlock=unlock, verbose=verbose, )


def _write_persist(filename, mask, rate, header, *, apred, threshold):
    """Write one chip-level persistence product."""
    primary_header = header.copy()
    primary_header["EXTNAME"] = "PERSIST"
    primary_header["PTHRESH"] = float(threshold)
    primary_header["APRED"] = str(apred)
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([
        fits.PrimaryHDU(np.asarray(mask, dtype=np.int16), primary_header),
        fits.ImageHDU(np.asarray(rate, dtype=np.float32),
                      name="PERSIST_RATE"),
    ]).writeto(filename, overwrite=True)


def build_persist(persistid, dark, flat, *, apred="daily",
                  telescope="apo25m", cmjd=None, darkid=None, flatid=None,
                  sparseid=None, fiberid=None, psfid=None, threshold=0.1,
                  thresh=None, clobber=False, unlock=False, verbose=False):
    """Build the three chip-level Persist mask/rate products."""
    del sparseid, fiberid, psfid
    persistid = str(persistid)
    dark, flat = int(dark), int(flat)
    if thresh is not None:
        threshold = thresh
    threshold = float(threshold)

    load = apload.ApLoad(apred=apred, telescope=telescope)
    with product_build_lock(load, "persist", persistid, clobber=clobber,
                            unlock=unlock, verbose=verbose, ) as (build, outputs):
        if not build:
            return

        _process(load, [dark, flat], cmjd=cmjd, darkid=darkid,
                 flatid=flatid, clobber=clobber, unlock=unlock,
                 verbose=verbose, )
        if len(outputs) != len(CHIPS):
            raise RuntimeError(
                f"Persist product {persistid} resolved to {len(outputs)} "
                f"files; expected {len(CHIPS)}"
            )

        dark_frames = load.frame(dark)
        flat_frames = load.frame(flat)
        for chip, output in zip(CHIPS, outputs):
            dark_frame = dark_frames[chip]
            flat_frame = flat_frames[chip]
            mask, rate = make_persistence_mask(dark_frame["flux"],
                                               flat_frame["flux"],
                                               dark_frame["mask"],
                                               flat_frame["mask"],
                                               threshold=threshold, )
            _write_persist(output, mask, rate, dark_frame["header"],
                           apred=apred, threshold=threshold, )
