"""Build the APOGEE persistence mask (apPersist): the Python version of IDL ``mkpersist.pro``.

Parts of the APOGEE detectors (mostly chip a) show persistence: after a
bright exposure, the pixels keep releasing charge in the following
exposures.  The persistence mask flags those pixels, so ap3d can mark them
in science exposures.  It is measured from a dark taken just after a flat:
the persistent pixels show the flat's light in the dark.  ``makecal
--persist <id>`` calls :func:`build_persist` with the ``darkid``,
``flatid`` and ``thresh`` columns of the row in the master calibration
file.

What :func:`build_persist` does
-------------------------------
1. Reduces the dark and flat exposures to 2D (with the dark and flat
   calibrations valid on their MJD).
2. For each chip (:func:`make_persistence_mask`): the ratio dark / flat,
   smoothed with an 11x11 running median, is the persistence rate.  The
   mask is 1 where the rate is above ``thresh``, 2 above thresh/2 and 4
   above thresh/4 (pixels bad in either frame are left at 0).
3. Writes apPersist-<chip>-<id> (the mask, and the rate).

Example
-------
>>> from apogee_drp.apred.cal.persistence import build_persist
>>> build_persist(13400061, 13400061, 13400060, apred="daily",   # doctest: +SKIP
...               telescope="apo25m", thresh=0.03)
"""

import numpy as np

from ... import datamodel as dm
from ...datamodel.calibration import Persist
from ...utils import apload
from ...utils.bitmask import PixelBitMask
from ...utils import numerics
from .extraction import BuilderSpectra, PERSIST_3D
from .utils import product_build_lock

CHIPS = ("a", "b", "c")
__all__ = ["build_persist", "make_persistence_mask"]


def make_persistence_mask(dark_flux, flat_flux, dark_mask=None, flat_mask=None,
                          *, threshold=0.1, smooth_size=(10, 10),
                          bad_pixel_bits=None):
    """Map detector persistence from a dark taken just after a bright flat.

    Python version of the mask logic in IDL ``mkpersist.pro``.  Pixels
    with strong persistence keep giving off charge after being exposed to
    a lot of light.  If a dark is taken right after a bright flat, the
    dark counts divided by the flat counts measure the fraction of the
    light that comes back as persistence.

    1. Compute ratio = dark / flat.  Pixels that are nonfinite, have
       flat = 0, or are flagged bad in either input mask are set to 0.
    2. Smooth the ratio with a running median (IDL ``zap``) of
       ``smooth_size`` (10x10, which is an 11x11-pixel window).
    3. Classify each pixel by the smoothed ratio (the persistence rate).

    Parameters
    ----------
    dark_flux : array-like, shape (ny, nx)
        ap2D flux of the dark exposure taken after the flat.
    flat_flux : array-like, shape (ny, nx)
        ap2D flux of the bright flat exposure.
    dark_mask, flat_mask : array-like of int, shape (ny, nx), optional
        ap2D pixel masks (PixelBitMask bits) of the two exposures.  Pixels
        with any ``bad_pixel_bits`` set are excluded.  Default None.
    threshold : float, optional, keyword-only
        Persistence rate for the strongest class.  Default 0.1; the
        master calibration file uses 0.03.
    smooth_size : tuple of 2 int, optional, keyword-only
        ``zap`` widths (x, y).  Default (10, 10).
    bad_pixel_bits : int, optional, keyword-only
        Mask bits that exclude a pixel.  Default
        ``PixelBitMask().badval()``.

    Returns
    -------
    severity : ndarray of int16, shape (ny, nx)
        1: rate > threshold (strong), 2: rate > threshold/2 (medium),
        4: rate > threshold/4 (weak), 0: below that.  These are the
        PERSIST_HIGH, PERSIST_MED and PERSIST_LOW levels used by ap3d.
    rate : ndarray of float32, shape (ny, nx)
        Smoothed dark/flat ratio.

    Raises
    ------
    ValueError
        If the arrays are not matching 2-D arrays, ``threshold`` <= 0, or
        ``smooth_size`` is not two positive integers.
    """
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
    # Pixels bad in either frame are not used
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
    rate = numerics.zap(ratio, smooth_size)
    # 1 = strongest persistence, 2 and 4 = weaker levels
    severity = np.zeros(dark.shape, dtype=np.int16)
    severity[rate > threshold / 4] = 4
    severity[rate > threshold / 2] = 2
    severity[rate > threshold] = 1
    return severity, rate.astype(np.float32)


def _process(work, frames, *, cmjd, darkid, flatid):
    """Run ap3dproc on the persistence frames with the given dark and flat,
    into the builder's work directory (:class:`~.extraction.BuilderSpectra`)."""
    return work.process3d(frames, cmjd=cmjd, darkid=darkid, flatid=flatid,
                          settings=PERSIST_3D)


def _write_persist(filename, mask, rate, header, *, apred, threshold):
    """Write one apPersist chip file through the datamodel.

    Parameters
    ----------
    filename : str or Path
    mask : array_like
        Persistence severity mask, written as int16.
    rate : array_like
        Persistence ratio, written as float32.
    header : astropy.io.fits.Header
        Primary header (copied), to which EXTNAME, PTHRESH and APRED are
        added.
    apred : str, keyword-only
    threshold : float, keyword-only
        Threshold of the mask (PTHRESH card).

    Returns
    -------
    None
    """
    primary_header = header.copy()
    primary_header["EXTNAME"] = "PERSIST"
    primary_header["PTHRESH"] = float(threshold)
    primary_header["APRED"] = str(apred)
    dm.write_files(Persist(mask=np.asarray(mask, dtype=np.int16),
                           ratio=np.asarray(rate, dtype=np.float32),
                           header=primary_header),
                   "Persist", filename)


def build_persist(persistid, dark, flat, *, apred="daily",
                  telescope="apo25m", cmjd=None, darkid=None, flatid=None,
                  sparseid=None, fiberid=None, psfid=None, threshold=0.1,
                  thresh=None, clobber=False, unlock=False, verbose=False):
    """Build an APOGEE persistence mask (apPersist) from a flat and a dark.

    Python version of IDL ``mkpersist.pro``.  ``makecal("persist",
    persistid)`` and the command line ``makecal --persist <persistid>``
    call it with the ``darkid``, ``flatid`` and ``thresh`` columns of the
    persist row in the master calibration file (these are the persistence
    exposures, passed as ``dark`` and ``flat``), and with the dark and
    flat calibrations valid at that MJD (``darkid``, ``flatid``).

    1. Processes the two exposures to ap2D (``process`` with ap3dproc),
       using the calibration dark and flat, always afresh, in the work
       directory ``cal/<instrument>/persist/work/<persistid>/`` (deleted
       after step 2).
    2. For each chip, makes the persistence severity mask and rate with
       :func:`make_persistence_mask` and writes them.

    ap3d uses this mask to flag pixels affected by persistence in science
    exposures.  Nothing is built if the product exists, unless
    ``clobber``.

    Parameters
    ----------
    persistid : int or str
        Persistence calibration ID.  Names the output files.
    dark : int
        Exposure number of the dark taken right after the bright flat.
    flat : int
        Exposure number of the bright flat.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    cmjd : int, optional, keyword-only
        MJD used to process the exposures.  Default: from the exposure
        number.
    darkid : int, optional, keyword-only
        Dark calibration subtracted when processing the two exposures.
    flatid : int, optional, keyword-only
        Flat calibration used when processing the two exposures.
    sparseid, fiberid, psfid : optional, keyword-only
        Ignored.  Accepted because the IDL routine takes them.
    threshold : float, optional, keyword-only
        Persistence-rate threshold; see :func:`make_persistence_mask`.
        Default 0.1.
    thresh : float, optional, keyword-only
        Same as ``threshold`` (the name in the master calibration file).
        Overrides ``threshold`` if given.
    clobber : bool, optional, keyword-only
        Rebuild the product even if it exists.  Default False.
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
    RuntimeError
        If the product does not resolve to three chip files.

    Notes
    -----
    Writes ``<p>Persist-<chip>-<persistid>.fits`` for each chip.  The
    primary HDU (EXTNAME = PERSIST) is the int16 severity mask, with the
    dark exposure's header plus PTHRESH (the threshold) and APRED.
    ``PERSIST_RATE`` is the float32 smoothed rate.

    Examples
    --------
    >>> from apogee_drp.apred.cal.persistence import build_persist
    >>> build_persist(13400061, 13400061, 13400060, thresh=0.03,   # doctest: +SKIP
    ...               darkid=15640003, flatid=2410013)
    """
    del sparseid, fiberid, psfid
    persistid = str(persistid)
    dark, flat = int(dark), int(flat)
    if thresh is not None:
        threshold = thresh
    threshold = float(threshold)

    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "persist", persistid, clobber=clobber,
                            unlock=unlock, verbose=verbose, ) as (build, outputs):
        if not build:
            return

        if len(outputs) != len(CHIPS):
            raise RuntimeError(
                f"Persist product {persistid} resolved to {len(outputs)} "
                f"files; expected {len(CHIPS)}"
            )
        # 1. Reduce the dark and flat exposures to 2D: its own 3D settings
        #  (Fowler 1), in persist/work/<persistid>/, always afresh (deleted
        #  after); 2-3. the mask of each chip, and write it
        with BuilderSpectra(load, "persist", persistid, unlock=unlock,
                            verbose=verbose) as work:
            _process(work, [dark, flat], cmjd=cmjd, darkid=darkid,
                     flatid=flatid)
            dark_frames = work.frame(dark)
            flat_frames = work.frame(flat)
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
