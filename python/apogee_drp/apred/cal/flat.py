"""Build the APOGEE master flat (apFlat): the Python version of IDL ``mkflat.pro``.

The flat holds the pixel-to-pixel sensitivity of each detector (normalized
to about 1); ap2d divides every 2D image by it.  It is made from a set of
internal flat-lamp exposures, usually taken with the detector dithered so
the fiber traces are smeared out.  ``makecal --flat <id>`` calls
:func:`build_flat` with the frames, ``nrep`` and ``dithered`` columns of the
flat's row in the master calibration file and the dark valid on its MJD.

What :func:`build_flat` does
----------------------------
1. Reduces every exposure to 2D (ap3d, with the dark; no cosmic-ray
   detection, no up-the-ramp fit).
2. Sums them (:func:`combine_flat_frames`): each group of ``nrep``
   consecutive exposures is first combined by a median.
3. Normalizes the three chips together (:func:`normalize_flat_chips`):
   chip b to 1 in a central box, then chips a and c to match chip b at
   the chip gaps.
4. For each chip (:func:`make_flat_chip`):

   a. masks pixels that were bad in the reduction (mask bit 1);
   b. divides by a 100x10-pixel smoothed version to get the local flat,
      and masks pixels with local flat < 0.85 or > 1.25, or flat < 0.1
      (bit 2, grown to the neighbours as mkflat.pro does) and zero pixels
      (bit 8);
   c. for a dithered flat, divides out the spectral shape (a 50-pixel
      running median along each row, kept as SPECFLAT) and keeps the large
      scale variation; for an undithered one, records a quadratic fit of
      the spectral shape as SPECFLAT but leaves the flat as it is.

5. Writes apFlat-<chip>-<id> (FLAT, SPECFLAT, MASK) and a plot of each
   chip, the summary table apFlat-<id>.tab and the flats web page.

Example
-------
>>> from apogee_drp.apred.cal.flat import build_flat
>>> build_flat(list(range(53550017, 53550048)), apred="daily",   # doctest: +SKIP
...            telescope="apo25m", darkid=53540002)
"""

import os
import re
import warnings

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation
from dlnpyutils import robust

from ... import datamodel as dm
from ...datamodel.calibration import FlatCal
from ...utils import apload, utils
from ...utils import provenance
from ...utils.bitmask import PixelBitMask
from ...utils import numerics
from .. import ap3d
from ...utils.numerics import nan_uniform_filter, safe_divide
from .utils import product_build_lock
from .diagnostics import flathtml, flatplot
from .extraction import BuilderSpectra, LAMP_3D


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
    "median_stack_flat", "normalize_flat_chips", "stack_flat_frames",
]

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
    value = numerics.median(np.asarray(array)[region])
    if not np.isfinite(value) or value == 0:
        raise ValueError(f"Invalid {label} normalization: {value}")
    return np.float32(value)


def normalize_flat_chips(flatsum):
    """Scale the three chips of a summed flat so they join smoothly.

    Python version of the normalization in IDL ``mkflat.pro``:

    1. Divide chip b (the middle chip) by its median in rows 800-1000,
       columns 800-1200, so chip b is about 1 in the middle.
    2. Scale chip a so that its median in columns 1950-2044 (the edge next
       to chip b) matches chip b's median in columns 5-100.
    3. Scale chip c so that its median in columns 5-100 matches chip b's
       median in columns 1950-2044.

    All edge medians use rows 500-1500.  Medians follow IDL ``MEDIAN``
    (the upper middle value of an even count).

    Parameters
    ----------
    flatsum : array-like, shape (2048, 2048, 3)
        Summed flat counts for chips a, b and c along the last axis, as
        returned by :func:`combine_flat_frames`.  Arrays are indexed
        (row, column) = (y, x).  The input is not changed.

    Returns
    -------
    flatsum : ndarray of float32, shape (2048, 2048, 3)
        The normalized flat.

    Raises
    ------
    ValueError
        If ``flatsum`` has the wrong shape, or any of the medians is zero
        or not finite (e.g. a chip with no light).
    """
    flatsum = np.asarray(flatsum, dtype=np.float32).copy()
    if flatsum.shape != DETECTOR_SHAPE + (3,):
        raise ValueError(
            "flatsum must have shape (2048, 2048, 3); "
            f"received {flatsum.shape}"
        )

    # Chip b: 1 in the central box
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

    # Chips a and c: scaled to match chip b across each chip gap
    flatsum[:, :, 0] /= a_outer / b_left
    flatsum[:, :, 2] /= c_inner / b_right
    return flatsum


def make_flat_chip(flat,flatmask,dithered=False,kludge=False,bad_pixel_bits=None):
    """Make the pixel flat, spectral flat and bad-pixel mask of one chip.

    Python version of the per-chip part of IDL ``mkflat.pro``.  No file
    I/O, so it can be tested on synthetic arrays.

    1. Pixels flagged bad in ``flatmask`` (by default the
       ``PixelBitMask().badval()`` bits) are set to NaN and get mask bit 1.
    2. A local flat is made by dividing by a running median of the flat
       (IDL ``zap``, 101 columns by 11 rows).  Pixels with local flat < 0.85 or
       > 1.25, or flat < 0.1, get bit 2.
    3. The mask is grown 11 times: every neighbor (8-connected) of a
       masked pixel whose local flat is < 0.95 or > 1.05 gets bit 4.  As in
       IDL this uses flattened indices, so it wraps across row ends.
    4. Pixels that are exactly 0 get bit 8 and are set to NaN.
    5. The spectral flat (the large-scale shape along the dispersion
       direction, i.e. the lamp spectrum) is found:

       - ``dithered=True``: a running median 50 pixels along each row
         (IDL ``zap(flat,[50,1])``) is divided out of the flat, which is
         then multiplied by the 100x100 smoothed flat normalized by its row
         and column levels (sums divided by the full length, as IDL
         ``total(sm,/nan)/2048``).  This keeps the large-scale pixel
         response.
       - ``dithered=False``: the median of each column is fit with a
         robust quadratic in x.  This is stored as the spectral flat but,
         as in IDL, is not divided out of the flat.

    6. NaNs in the flat and spectral flat are set to 0.

    Parameters
    ----------
    flat : array-like, shape (ny, nx)
        Normalized summed flat of one chip (one slice of
        :func:`normalize_flat_chips` output).
    flatmask : array-like of int, shape (ny, nx)
        ap2D pixel mask of the flat frames (``PixelBitMask`` bits).
    dithered : bool, optional
        True if the flat frames were taken at several dither positions, so
        the fiber traces are smeared and a full 2-D flat can be made.
        From the ``dithered`` column of the master calibration file.
        Default False.
    kludge : bool, optional
        Only with ``dithered=True``: set NaN pixels in the top and bottom
        14 rows to 1 and unmask them.  Default False.
    bad_pixel_bits : int, optional
        Bits of ``flatmask`` that mark a pixel bad.  Default
        ``PixelBitMask().badval()``.

    Returns
    -------
    flat : ndarray of float32, shape (ny, nx)
        Pixel-to-pixel flat, about 1, with 0 for bad pixels.
    spectral_flat : ndarray, shape (ny, nx)
        Large-scale spectral shape (see step 5).
    mask : ndarray of uint8, shape (ny, nx)
        Bitmask.  1: bad in the input mask.  2: local flat < 0.85 or
        > 1.25, or flat < 0.1.  4: grown from a masked neighbor.  8: flat
        is exactly 0.

    Raises
    ------
    ValueError
        If ``flat`` and ``flatmask`` are not 2-D arrays of the same shape.
    """
    flat = np.asarray(flat, dtype=np.float32).copy()
    flatmask = np.asarray(flatmask)
    if flat.shape != flatmask.shape:
        raise ValueError("flat and flatmask must have identical shapes")
    if flat.ndim != 2:
        raise ValueError("flat and flatmask must be two-dimensional")

    if bad_pixel_bits is None:
        bad_pixel_bits = PixelBitMask().badval()

    # a. Bit 1: pixels that were bad in the 2D reduction
    mask = np.zeros(flat.shape, dtype=np.uint8)
    reduction_bad = (flatmask.astype(np.uint64) & bad_pixel_bits) != 0
    flat[reduction_bad] = np.nan
    mask[reduction_bad] |= np.uint8(1)

    # b. Bit 2: pixels far from their local level (grown to neighbours);
    #  bit 8: zero pixels.  IDL: localflat = flat/zap(flat,[100,10])
    with np.errstate(invalid="ignore", divide="ignore"):
        localflat = flat / numerics.zap(flat, (100, 10), dtype=np.float32)
        rejected = (localflat < 0.85) | (flat < 0.1) | (localflat > 1.25)
    mask[rejected] |= np.uint8(2)
    _idl_grow_mask(mask, localflat)

    zero = np.isfinite(flat) & (flat == 0)
    mask[zero] |= np.uint8(8)
    flat[zero] = np.nan

    # c. The spectral flat
    if dithered:
        # Divide out the spectral shape along each row (SPECFLAT), and
        #  keep the large-scale (100-pixel) variation of the flat
        smooth = nan_uniform_filter(flat, size=100)
        # IDL: total(sm,1,/nan)/2048 and total(sm,2,/nan)/2048 -- NaN
        # pixels count as zero, the divisor is the full row/column length.
        row_level = (np.nansum(smooth, axis=1) / flat.shape[1])[:, None]
        column_level = (np.nansum(smooth, axis=0) / flat.shape[0])[None, :]

        # IDL: sflat = zap(flat,[50,1]) -- a running median along rows.
        spectral_flat = numerics.zap(flat, (50, 1), dtype=np.float32)
        flat = safe_divide(flat, spectral_flat)
        flat *= safe_divide(
            smooth,
            row_level * column_level,
        )

        # kludge: bad pixels in the 14 rows at each edge -> 1, unmasked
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
    """Combine the ap2D images of the flat frames into one summed flat.

    Frames are taken in consecutive groups of ``nrep`` (e.g. with
    ``nrep=3``, frames 1-3, 4-6, ...).  The frames of each group are
    median-combined pixel by pixel, which removes cosmic rays and other
    outliers when the same flat was repeated, and the group medians are
    summed.  With ``nrep=1`` all frames are simply summed.

    Parameters
    ----------
    load : ApLoad or BuilderSpectra
        Anything with ``frame(num)`` that reads the ap2D files, e.g. the
        builder's work directory.  The ap2D files must already exist.
    images : sequence of int
        Exposure numbers of the flat frames, in order.
    nrep : int
        Number of consecutive frames per group (``nrep`` column of the
        master calibration file).  A last group with fewer frames is
        still used.

    Returns
    -------
    flatsum : ndarray of float32, shape (2048, 2048, 3)
        Summed flat for chips a, b and c along the last axis.
    flatmasks : ndarray of uint32, shape (2048, 2048, 3)
        ap2D pixel mask of the last frame read for each chip.
    header : astropy.io.fits.Header
        Header of the first frame (chip a).

    Raises
    ------
    RuntimeError
        If ``images`` is empty.
    """
    flatsum = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.float32)   # IDL fltarr
    flatmasks = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.uint32)
    first_header = None

    # Each group of nrep consecutive exposures: median, then add to the sum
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
                flatsum[:, :, ichip] += numerics.median(np.stack(samples), axis=0)

    if first_header is None:
        raise RuntimeError("No ap2D flat frames were read")
    return flatsum, flatmasks, first_header


def median_stack_flat(images, masks=None, bad_pixel_bits=None,
                      norm_slice=NORM_SLICE):
    """Median of many flat images of one chip, each normalized first.

    Each image is divided by its own median in ``norm_slice``, so frames
    taken on different nights with different lamp levels can be combined.
    Pixels flagged in ``masks``, NaN, or exactly 0 (how ap2D stores
    pixels masked by the BPM) are ignored in that frame.  The median is
    taken pixel by pixel over the frames that remain.

    Parameters
    ----------
    images : sequence of array-like, shape (ny, nx)
        Flat images (counts) of one chip.  At least one.
    masks : sequence of array-like of int, optional
        ap2D pixel masks, one per image.  Default None: no mask.
    bad_pixel_bits : int, optional
        Bits of ``masks`` that mark a pixel bad.  Default
        ``PixelBitMask().getval("BADPIX")``: only the static bad pixels
        (ap2D sets these to 0 as well).
    norm_slice : tuple of slice, optional
        Region used to normalize each frame.  Default the middle of the
        chip (rows 800-1000, columns 800-1200).

    Returns
    -------
    flat : ndarray of float32, shape (ny, nx)
        Normalized median flat; NaN where no frame had a good value.
    error : ndarray of float32, shape (ny, nx)
        Robust error of the median, 1.2533*1.4826*MAD/sqrt(n).
    nused : ndarray of int16, shape (ny, nx)
        Number of frames used at each pixel.

    Raises
    ------
    ValueError
        If ``images`` is empty, shapes differ, or a frame has no good
        pixels in ``norm_slice``.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.full((4, 4), 2.0); b = np.full((4, 4), 6.0); b[0, 0] = 0
    >>> flat, err, n = median_stack_flat([a, b], norm_slice=np.s_[:, :])
    >>> float(flat[1, 1]), int(n[0, 0]), int(n[1, 1])
    (1.0, 1, 2)
    """
    images = list(images)
    if len(images) == 0:
        raise ValueError("images must contain at least one image")
    if bad_pixel_bits is None:
        bad_pixel_bits = PixelBitMask().getval("BADPIX")
    shape = np.shape(images[0])
    stack = np.empty((len(images),) + tuple(shape), dtype=np.float32)
    for i, image in enumerate(images):
        image = np.array(image, dtype=np.float32)
        if image.shape != shape:
            raise ValueError("all images must have the same shape")
        bad = ~np.isfinite(image) | (image == 0)
        if masks is not None:
            bad |= (np.asarray(masks[i]).astype(np.uint64) & bad_pixel_bits) != 0
        image[bad] = np.nan
        norm = image[norm_slice]
        if not np.any(np.isfinite(norm)):
            raise ValueError(f"image {i} has no good pixels in the normalization region")
        stack[i] = image / np.nanmedian(norm)
    nused = np.sum(np.isfinite(stack), axis=0).astype(np.int16)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        flat = np.nanmedian(stack, axis=0)
        mad = np.nanmedian(np.abs(stack - flat[None]), axis=0)
        error = 1.2533 * 1.4826 * mad / np.sqrt(np.maximum(nused, 1))
    error[nused < 2] = np.nan
    return flat.astype(np.float32), error.astype(np.float32), nused


def _undo_flat_field(load, frame, chip, cache):
    """Return an ap2D frame's flux with its flat-field correction undone.

    Nightly ap2D frames written by the daily reduction are already divided
    by the master flat named in the FLATFILE header card; flat frames made
    for a flat calibration are not (no FLATFILE).
    """
    flux = np.asarray(frame["flux"], dtype=np.float32)
    flatfile = str(frame["header"].get("FLATFILE", "") or "").strip()
    if flatfile in ("", "0", "NONE"):
        return flux
    if flatfile not in cache:
        number = int(re.findall(r"(\d{8})", flatfile)[-1])
        path = load.filename("Flat", num=number, chip=chip)
        cache[flatfile] = np.asarray(
            dm.read_files("Flat", path, fields=["flat"]).flat, dtype=np.float32)
    used = cache[flatfile]
    return np.where(used > 0, flux * used, 0.0).astype(np.float32)


def stack_flat_frames(load, images, verbose=False, reader=None):
    """Normalized median of many flat frames, e.g. nightly internal flats.

    Used by :func:`build_flat` when ``nrep=0``.  For each chip the ap2D
    images are read, the flat field of already flat-fielded nightly frames
    is undone (FLATFILE header), and :func:`median_stack_flat` combines
    them.  Unlike :func:`combine_flat_frames` the frames can come from
    many nights with different lamp levels, so a master flat can be built
    from months of nightly flats with ~0.03% pixel noise.

    Parameters
    ----------
    load : ApLoad
        Used to read the ap2D files and the flats named in FLATFILE.
    images : sequence of int
        Exposure numbers of the flat frames.
    verbose : bool, optional
        Print progress.
    reader : BuilderSpectra, optional
        Reads the ap2D files instead of ``load`` (``build_flat`` passes its
        work directory, whose ap2Ds carry no FLATFILE).

    Returns
    -------
    flatsum : ndarray of float32, shape (2048, 2048, 3)
        Median flat of chips a, b, c (each about 1 in the middle).
    flatmasks : ndarray of uint32, shape (2048, 2048, 3)
        BADPIX where no frame had a good value, else 0.
    header : astropy.io.fits.Header
        Header of the first frame (chip a).
    error : ndarray of float32, shape (2048, 2048, 3)
        Error of the median (see :func:`median_stack_flat`).
    """
    images = [int(n) for n in images]
    if len(images) == 0:
        raise RuntimeError("No ap2D flat frames were given")
    badpix = PixelBitMask().getval("BADPIX")
    flatsum = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.float32)
    error = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.float32)
    flatmasks = np.zeros(DETECTOR_SHAPE + (3,), dtype=np.uint32)
    header = None
    for ichip, chip in enumerate(CHIPS):
        cache = {}
        fluxes, masks = [], []
        for number in images:
            frame = (load if reader is None else reader).frame(number)[chip]
            if header is None:
                header = frame["header"].copy()
            fluxes.append(_undo_flat_field(load, frame, chip, cache))
            masks.append(np.asarray(frame["mask"]))
        flat, err, nused = median_stack_flat(fluxes, masks, bad_pixel_bits=badpix)
        del fluxes, masks
        flatmasks[:, :, ichip][nused == 0] = badpix
        flatsum[:, :, ichip] = np.nan_to_num(flat)
        error[:, :, ichip] = err
        if verbose:
            print(f"chip {chip}: {len(images)} frames, median pixel error "
                  f"{np.nanmedian(err):.5f}")
    return flatsum, flatmasks, header, error


def _add_provenance(header, darkfile, flatid):
    """Add calibration and software provenance to a FITS header."""
    provenance.add_provenance(header, __name__.split(".")[-1], {
        "DARKFILE": (os.path.basename(darkfile) if darkfile else "NONE", "dark file"),
        "FLATID": (int(flatid), "flat calibration ID"),
    })


def build_flat(images, apred="daily", telescope="apo25m", detid=None,
               darkid=None, clobber=False, process_clobber=False, kludge=False,
               nrep=1, dithered=False, unlock=False, verbose=False,
               combine="sum"):
    """Build an APOGEE superflat (apFlat) from a set of internal flat frames.

    Python version of IDL ``mkflat.pro``.  ``makecal("flat", flatid)``
    and the command line ``makecal --flat <flatid>`` call it with the
    frames, ``nrep`` and ``dithered`` values from the flat's row in the
    master calibration file and the dark valid at the flat's MJD.

    1. Runs ap3d on every frame to make ap2D images (dark-subtracted,
       no cosmic-ray detection, Fowler sampling with 1 read at each end)
       in the work directory ``cal/<instrument>/flat/work/<flatid>/``,
       always afresh; the directory is deleted after step 2.
    2. Median-combines each group of ``nrep`` frames and sums the groups
       (:func:`combine_flat_frames`).
    3. Normalizes the three chips to each other
       (:func:`normalize_flat_chips`).
    4. For each chip makes the pixel flat, spectral flat and bad-pixel mask
       (:func:`make_flat_chip`) and writes them, with plots.

    Nothing is built if the product already exists, unless ``clobber``.
    A lock file stops two processes from building the same flat.

    Parameters
    ----------
    images : int or array-like of int
        Exposure numbers of the flat frames.  At least one is required.
        The first is the flat ID, which names the output files.
    apred : str, optional
        Reduction version, e.g. ``"daily"``.  Default ``"daily"``.
    telescope : str, optional
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    detid : int, optional
        Detector calibration (apDetector) ID for ap3d (gain, read noise,
        linearity).  Default None: no detector file is used.  ``makecal``
        does not pass it.
    darkid : int, optional
        Dark calibration ID subtracted by ap3d.  Default None or 0: no
        dark subtraction.
    clobber : bool, optional
        Rebuild the flat even if it exists.  Default False.
    process_clobber : bool, optional
        Ignored: the frames are always processed afresh into the work
        directory ``cal/<instrument>/flat/work/<flatid>/``, deleted after.
    kludge : bool, optional
        Passed to :func:`make_flat_chip`; only used with ``dithered``.
        Default False.
    nrep : int, optional
        Number of consecutive frames that repeat the same flat and are
        median-combined before summing.  Default 1.  Ignored with
        ``combine="median"``.
    dithered : bool, optional
        True if the frames were taken at several dither positions; see
        :func:`make_flat_chip`.  Default False.
    unlock : bool, optional
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional
        Print progress.  Default False.
    combine : {"sum", "median"}, optional
        ``"sum"`` (default): the production method, sum of the frames
        (:func:`combine_flat_frames`).  ``"median"``: normalized median of
        all frames (:func:`stack_flat_frames`), for a master flat built
        from many nights of nightly internal flats; frames that are
        already flat-fielded ap2D files have their flat field undone.
        ``makecal`` uses it for a flat row whose ``nrep`` is 0.

    Returns
    -------
    None
        The products are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``images`` is empty, ``nrep`` < 1, ``combine`` is unknown, or
        the chip normalization fails.

    Notes
    -----
    Written to ``<redux>/<apred>/cal/<instrument>/flat/`` (e.g.
    ``cal/apogee-n/flat/``), with ``<id>`` the 8-digit flat ID and ``<p>`` the file
    prefix (``ap`` or ``as``):

    ``<p>Flat-<chip>-<id>.fits``
        One per chip.  HDU0: header of the first frame plus provenance
        (DARKFILE, FLATID).  ``FLAT``: pixel flat.  ``SPECTRAL FLAT``:
        large-scale spectral shape.  ``MASK``: uint8 bitmask (see
        :func:`make_flat_chip`).
    ``<p>Flat-<id>.tab``
        FLATLOG table with the file NAME, NUM (flat ID) and NFRAMES of each
        chip.
    ``plots/`` and ``html/``
        Flat images and the flat summary web page.

    Examples
    --------
    >>> from apogee_drp.apred.cal.flat import build_flat
    >>> build_flat(range(2410013, 2410023), apred="daily",   # doctest: +SKIP
    ...            telescope="apo25m", darkid=15640003, verbose=True)
    """
    images = np.atleast_1d(images).astype(np.int64)
    if images.size == 0:
        raise ValueError("images must contain at least one exposure number")
    nrep = int(nrep)
    if nrep < 1:
        raise ValueError("nrep must be at least 1")
    if combine not in ("sum", "median"):
        raise ValueError("combine must be 'sum' or 'median'")

    flatid = int(images[0])
    load = apload.ApLoad(apred=apred, telescope=telescope)

    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "flat", flatid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, files):
        if not build:
            return

        output_files = files[:3]
        summary_file = files[3]
        flatdir = load.filename("Flat", num=flatid, directory=True)

        # 1. Reduce the exposures to 2D, with the dark: the flat's own 3D
        #  settings (no cosmic rays, Fowler 1, dark only), in its work
        #  directory, always afresh (the stage's ap2D in the exposures
        #  directory is neither read nor replaced)
        with BuilderSpectra(load, "flat", flatid, verbose=verbose) as work:
            work.ap3d(images, detectorid=detid, darkid=darkid, settings=LAMP_3D)
            # 2. Sum them (median within each group of nrep; or a normalized
            #    median stack of many nightly flats with combine="median"), and
            # 3. normalize the three chips together
            if combine == "median":
                flatsum, flatmasks, header, _ = stack_flat_frames(
                    load, images, verbose=verbose, reader=work)
            else:
                flatsum, flatmasks, header = combine_flat_frames(work, images, nrep)
        flatsum = normalize_flat_chips(flatsum)

        dtype = np.dtype([("NAME", "S256"), ("NUM", np.int64), ("NFRAMES", np.int32)])
        flatlog = np.zeros(3, dtype=dtype)
        plotdir = os.path.join(flatdir, "plots")
        os.makedirs(plotdir, exist_ok=True)

        for ichip, chip in enumerate(CHIPS):
            # 4. The flat, spectral flat and mask of this chip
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

            # 5. Write apFlat-<chip>-<id> and its plot
            outfile = output_files[ichip]
            dm.write_files(FlatCal(flat=flat.astype(np.float32),
                                   specflat=spectral_flat.astype(np.float32),
                                   mask=mask, header=chip_header),
                           "Flat", outfile)

            flatplot(flat,os.path.join(plotdir,
                                       os.path.splitext(os.path.basename(outfile))[0]))
            flatlog[ichip] = (outfile.encode(),flatid,len(images))

        # The summary table and the flats web page
        fits.BinTableHDU(flatlog, name="FLATLOG").writeto(summary_file, overwrite=True)
        flathtml(flatdir,[{"num": flatid, "nframes": len(images)}])
