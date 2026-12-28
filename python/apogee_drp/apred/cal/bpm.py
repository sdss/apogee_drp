"""Build the APOGEE bad-pixel mask (apBPM): the Python version of IDL ``mkbpm.pro``.

The BPM marks the pixels that are always bad, from a master dark (hot,
saturated or unstable pixels) and a master flat (dead or low-sensitivity
pixels).  ap3d adds it to the mask of every exposure.  ``makecal --bpm
<id>`` calls :func:`build_bpm` with the ``darkid`` and ``flatid`` of the
BPM's row in the master calibration file; both must already exist.

What :func:`build_bpm` does, for each chip (a, b, c)
----------------------------------------------------
1. Reads the MASK extension of the dark and (if there is one) the flat.
2. Combines them (:func:`combine_bpm_masks`): pixels flagged in the dark
   get BADDARK and BADPIX, pixels flagged in the flat get BADFLAT and
   BADPIX, and any listed bad detector rows get BADPIX.
3. Writes apBPM-<chip>-<id>, with the names of the dark and flat in the
   header.

The output is bit-identical to IDL's.

Example
-------
>>> from apogee_drp.apred.cal.bpm import build_bpm
>>> build_bpm(53540002, apred="daily", telescope="apo25m",   # doctest: +SKIP
...           darkid=53540002, flatid=53550017)
"""

import os

import numpy as np
from astropy.io import fits

from ... import datamodel as dm
from ...datamodel.calibration import BPM
from ...utils import apload, utils
from ...utils import provenance
from ...utils.bitmask import PixelBitMask
from .utils import product_build_lock

CHIPS = ("a", "b", "c")

__all__ = ["CHIPS", "build_bpm", "combine_bpm_masks"]


def combine_bpm_masks(darkmask, flatmask=None, badrows=None, pixmask=None):
    """Combine the dark and flat masks of one chip into a bad-pixel mask.

    Python version of the mask logic in IDL ``mkbpm.pro``.  No file I/O.
    Every pixel flagged in the dark mask gets BADDARK and BADPIX, every
    pixel flagged in the flat mask gets BADFLAT and BADPIX, and whole
    detector rows listed in ``badrows`` get BADPIX.

    Parameters
    ----------
    darkmask : array-like of int, shape (ny, nx)
        The ``MASK`` extension of an apDark file (see
        :func:`~.dark.build_dark`).  Any nonzero value (saturated, hot or
        hot neighbor) counts as bad.
    flatmask : array-like of int, shape (ny, nx), optional
        The ``MASK`` extension of an apFlat file (see
        :func:`~.flat.make_flat_chip`).  Any nonzero value counts as bad.
        Default None: nothing is flagged from the flat.
    badrows : array-like of int, optional
        0-based row (y) indices of whole bad detector rows.  Default None.
    pixmask : PixelBitMask, optional
        :class:`apogee_drp.utils.bitmask.PixelBitMask` used to look up the
        bit values.  Default: a new one.

    Returns
    -------
    mask : ndarray of int64, shape (ny, nx)
        Pixel bitmask using the APOGEE PIXMASK bits: BADPIX (1),
        BADDARK (16) and BADFLAT (32).  0 for good pixels.

    Raises
    ------
    ValueError
        If ``darkmask`` is not 2-D, ``flatmask`` has a different shape, or
        a row in ``badrows`` is outside the image.

    Examples
    --------
    >>> import numpy as np
    >>> dark = np.zeros((4, 4), int); dark[1, 2] = 2
    >>> flat = np.zeros((4, 4), int); flat[3, 0] = 1
    >>> combine_bpm_masks(dark, flat, badrows=[0])
    array([[ 1,  1,  1,  1],
           [ 0,  0, 17,  0],
           [ 0,  0,  0,  0],
           [33,  0,  0,  0]])
    """
    darkmask = np.asarray(darkmask)

    if darkmask.ndim != 2:
        raise ValueError("darkmask must be a two-dimensional array")

    if flatmask is None:
        flatmask = np.zeros_like(darkmask)
    else:
        flatmask = np.asarray(flatmask)

        if flatmask.shape != darkmask.shape:
            raise ValueError("flatmask and darkmask must have identical shapes")

    if pixmask is None:
        pixmask = PixelBitMask()

    # Any nonzero dark or flat mask value is a bad pixel
    mask = np.zeros(darkmask.shape,dtype=np.int64)

    dark_bad = darkmask != 0
    flat_bad = flatmask != 0

    mask[dark_bad] |= pixmask.getval("BADDARK")
    mask[flat_bad] |= pixmask.getval("BADFLAT")

    # Preserve the historical general BADPIX flag.
    any_bad = dark_bad | flat_bad
    mask[any_bad] |= pixmask.getval("BADPIX")

    if badrows is not None:
        badrows = np.asarray(badrows,dtype=int)
        if np.any(badrows < 0) or np.any(badrows >= darkmask.shape[0]):
            raise ValueError("badrows contains an index outside the detector")

        # IDL uses mask[*, row] with (x, y) storage. NumPy images are (y, x).
        mask[badrows, :] |= pixmask.getval("BADPIX")

    return mask


def _chip_badrows(badrow, ichip):
    """Return bad-row indices associated with one detector chip."""
    if badrow is None:
        return None

    rows = []

    for entry in badrow:
        # Support structured arrays, Astropy rows, and simple objects.
        try:
            entry_chip = entry["chip"]
            entry_row = entry["row"]
        except (IndexError, KeyError, TypeError):
            entry_chip = entry.chip
            entry_row = entry.row

        if entry_chip == ichip:
            rows.append(int(entry_row))

    return np.asarray(rows, dtype=int)


def _add_provenance(header, darkfile, flatfile):
    """Record input products, software versions, and execution details."""
    provenance.add_provenance(header, __name__.split(".")[-1], {
        "DARKFILE": (os.path.basename(darkfile), "dark file"),
        "FLATFILE": (os.path.basename(flatfile) if flatfile else "NONE", "flat file"),
    })


def build_bpm(bpmid, apred="daily", telescope="apo25m", darkid=None,
              flatid=None, badrow=None, clobber=False, unlock=False,
              verbose=False):
    """Build an APOGEE bad-pixel mask (apBPM) from a dark and a flat.

    Python version of IDL ``mkbpm.pro``.  ``makecal("bpm", bpmid)`` and
    the command line ``makecal --bpm <bpmid>`` call it with the
    ``darkid`` and ``flatid`` from the BPM's row in the master
    calibration file.  For each chip it reads the ``MASK`` extension of
    the dark and flat, combines them with :func:`combine_bpm_masks` and
    writes the result.  The dark and flat must already exist.

    Nothing is built if the product already exists, unless ``clobber``.
    A lock file stops two processes from building the same BPM.

    Parameters
    ----------
    bpmid : int
        BPM calibration ID.  Names the output files.  By convention it is
        the dark ID.
    apred : str, optional
        Reduction version, e.g. ``"daily"``.  Default ``"daily"``.
    telescope : str, optional
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid : int
        Dark calibration ID whose mask is used.  Required.
    flatid : int, optional
        Flat calibration ID whose mask is used.  Default None or 0: no flat
        mask, only the dark mask.
    badrow : sequence, optional
        Known bad detector rows.  Each entry has ``chip`` (0, 1 or 2 for a,
        b, c) and ``row`` (0-based y index) fields or attributes, e.g. a
        structured array with those fields.  Default None.  ``makecal``
        does not pass it.
    clobber : bool, optional
        Rebuild even if the BPM exists.  Default False.
    unlock : bool, optional
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional
        Print progress.  Default False.

    Returns
    -------
    None
        The products are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``darkid`` is not given, or a mask has the wrong shape.

    Notes
    -----
    Writes ``<p>BPM-<chip>-<id>.fits`` (``<p>`` is ``ap`` or ``as``) for
    each chip in the bpm calibration directory: a 2048x2048 int16 image in
    the primary HDU (EXTNAME = BPM) with the PIXMASK bits of
    :func:`combine_bpm_masks`, and the input DARKFILE and FLATFILE and
    software provenance in the header.

    Examples
    --------
    >>> from apogee_drp.apred.cal.bpm import build_bpm
    >>> build_bpm(15640003, apred="daily", telescope="apo25m",   # doctest: +SKIP
    ...           darkid=15640003, flatid=2410013)
    """
    if darkid is None:
        raise ValueError("darkid must be supplied")

    load = apload.ApLoad(apred=apred, telescope=telescope)

    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "bpm", bpmid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, output_files):
        if not build:
            return

        if verbose:
            print(f"Making BPM: {int(bpmid):08d}")

        pixmask = PixelBitMask()
        for ichip, chip in enumerate(CHIPS):
            # 1. The dark mask, and the flat mask if there is a flat
            darkfile = load.filename("Dark", num=darkid, chip=chip)
            darkmask = dm.read_files("Dark", darkfile, fields=["mask"]).mask

            if flatid is not None and int(flatid) > 0:
                flatfile = load.filename("Flat", num=flatid, chip=chip)
                flatmask = dm.read_files("Flat", flatfile, fields=["mask"]).mask
            else:
                flatfile = None
                flatmask = None

            # 2. Combine them, with this chip's bad rows
            rows = _chip_badrows(badrow,ichip)

            mask = combine_bpm_masks(
                darkmask, flatmask=flatmask, badrows=rows, pixmask=pixmask
            )
            mask = mask.astype(np.int16)

            # 3. Write it.  The mask is the primary HDU (EXTNAME BPM, no comment, as
            # this writer always wrote it).
            header = fits.Header()
            header["EXTEND"] = True
            header["EXTNAME"] = "BPM"
            _add_provenance(header, darkfile, flatfile)
            dm.write_files(BPM(mask=mask, header=header), "BPM",
                           output_files[ichip])
