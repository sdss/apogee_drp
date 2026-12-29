"""Build the APOGEE Littrow ghost mask (apLittrow): the Python version of IDL ``mklittrow.pro``.

Light reflected back through the spectrograph makes a faint ghost image
(the Littrow ghost) on chip b, around columns 1250-1450.  The Littrow mask
marks the affected pixels so later stages can flag them.  It is measured
on a bright exposure where every fiber is lit.  ``makecal --littrow <id>``
calls :func:`build_littrow` with the dark, flat, BPM, sparse and fiber
calibrations valid on the exposure's MJD.

What :func:`build_littrow` does
-------------------------------
1. Builds a PSF calibration from the exposure itself (``build_psf``,
   averaging 200 columns), which also reduces it to 2D.
2. Extracts chip b with that PSF (ap2d, empirical-PSF extraction), which
   gives a model of the image without the ghost.
3. Subtracts a single scattered-light level, the mean of the medians of a
   few rows at the bottom and top of the detector
   (:func:`subtract_scattered_light`).
4. Finds the ghost (:func:`make_littrow_mask`): in columns 1200-1500 the
   residual image - model is median filtered (20 pixels), and pixels above
   ``threshold`` (10) are the ghost; the mask keeps columns 1250-1450.
5. Writes apLittrow-b-<id>.  With ``keep_auxiliary``, the intermediate
   files of steps 1-2 are moved next to it.

NumPy images are ``(y, x)``, so IDL's ``image[1200:1500, *]`` is
``image[:, 1200:1501]`` here.

Example
-------
>>> from apogee_drp.apred.cal.littrow import build_littrow
>>> build_littrow(13400052, apred="daily", telescope="apo25m",   # doctest: +SKIP
...               darkid=..., flatid=..., bpmid=..., sparseid=..., fiberid=...)
"""

from __future__ import annotations

import getpass
from pathlib import Path
import platform
import shutil
from typing import Sequence

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from ... import datamodel as dm
from ...datamodel.calibration import Littrow
from ...utils import apload, numerics
from ...utils.bitmask import PixelBitMask
from .psfcal import build_psf
from .extraction import BuilderSpectra
from .utils import product_build_lock

__all__ = ["build_littrow", "make_littrow_mask", "subtract_scattered_light"]


def subtract_scattered_light(image, *, x_range=(100, 1948),
                             bottom_rows=(5, 11), top_rows=(2038, 2043)):
    """Subtract one scattered-light level measured at the top and bottom.

    Python version of IDL ``scat_remove,/scat=1``.  The level is the mean
    of the median of a band of rows at the bottom of the chip and the
    median of a band at the top, where there are no fibers.  NaNs are
    ignored.  All ranges are inclusive, as in IDL.

    Parameters
    ----------
    image : array-like, shape (ny, nx)
        2-D image (e.g. ap2D flux of chip b).  Not changed.
    x_range : tuple of 2 int, optional, keyword-only
        First and last column of both bands.  Default (100, 1948).
    bottom_rows : tuple of 2 int, optional, keyword-only
        First and last row of the bottom band.  Default (5, 11).
    top_rows : tuple of 2 int, optional, keyword-only
        First and last row of the top band.  Default (2038, 2043).

    Returns
    -------
    image : ndarray of float, shape (ny, nx)
        The image minus the level.
    level : float
        The subtracted level.

    Raises
    ------
    ValueError
        If the image is not 2-D, a band falls outside it, or a band has no
        finite pixels.
    """
    flux = np.asarray(image, dtype=float).copy()
    if flux.ndim != 2:
        raise ValueError("image must be two-dimensional")
    x0, x1 = map(int, x_range)
    b0, b1 = map(int, bottom_rows)
    t0, t1 = map(int, top_rows)
    ny, nx = flux.shape
    if not (0 <= x0 <= x1 < nx and 0 <= b0 <= b1 < ny
            and 0 <= t0 <= t1 < ny):
        raise ValueError("scattered-light regions fall outside the image")
    bottom_region = flux[b0:b1 + 1, x0:x1 + 1]
    top_region = flux[t0:t1 + 1, x0:x1 + 1]
    if not np.any(np.isfinite(bottom_region)) or not np.any(np.isfinite(top_region)):
        raise ValueError("cannot measure a finite scattered-light level")
    # One level: the mean of the bottom and top medians
    bottom = np.nanmedian(bottom_region)
    top = np.nanmedian(top_region)
    level = 0.5 * (bottom + top)
    if not np.isfinite(level):
        raise ValueError("cannot measure a finite scattered-light level")
    return flux - level, float(level)


def make_littrow_mask(flux, model, pixel_mask=None, *, threshold=10.0,
                      median_width=20, search_columns=(1200, 1500),
                      output_columns=(1250, 1450), bad_pixel_bits=None):
    """Find the Littrow ghost from the residuals of a PSF-model fit.

    Python version of the detection in IDL ``mklittrow.pro``.  The Littrow
    ghost is light reflected back through the spectrograph that shows up
    as a broad extra feature on chip b around columns 1250-1450.  It is
    found as positive residuals of the data about the extraction model.

    1. Set bad pixels (``bad_pixel_bits`` in ``pixel_mask``) to NaN.
    2. Within ``search_columns``, take data - model and fill NaNs with the
       nearest finite pixel.
    3. Median filter the residual with a ``median_width`` x
       ``median_width`` box, and flag pixels where it is above
       ``threshold``.
    4. Copy the flags for ``output_columns`` only into the output mask.
       Using a wider search region avoids edge effects in the filter.

    Parameters
    ----------
    flux : array-like, shape (ny, nx)
        ap2D flux of chip b after scattered light removal.
    model : array-like, shape (ny, nx)
        Extraction model of the same image (ap2Dmodel), i.e. the fitted
        fiber profiles without the ghost.
    pixel_mask : array-like of int, shape (ny, nx), optional
        ap2D pixel mask.  Default None.
    threshold : float, optional, keyword-only
        Smallest smoothed residual, in counts, that is flagged.
        Default 10.
    median_width : int, optional, keyword-only
        Median filter box size in pixels.  Default 20.
    search_columns : tuple of 2 int, optional, keyword-only
        First and last column (inclusive) used to compute residuals.
        Default (1200, 1500).
    output_columns : tuple of 2 int, optional, keyword-only
        First and last column (inclusive) where flags are kept.  Must be
        inside ``search_columns``.  Default (1250, 1450).
    bad_pixel_bits : int, optional, keyword-only
        Mask bits that mark a pixel bad.  Default
        ``PixelBitMask().badval()``.

    Returns
    -------
    mask : ndarray of int16, shape (ny, nx)
        1 where the ghost was detected, otherwise 0.

    Raises
    ------
    ValueError
        If the arrays do not match, ``median_width`` < 1, the column
        ranges are invalid, or the search region has no finite pixels.
    """
    image = np.asarray(flux, dtype=float).copy()
    model = np.asarray(model, dtype=float)
    if image.ndim != 2 or model.shape != image.shape:
        raise ValueError("flux and model must be matching two-dimensional arrays")
    if median_width < 1:
        raise ValueError("median_width must be positive")
    if pixel_mask is not None:
        mask = np.asarray(pixel_mask)
        if mask.shape != image.shape:
            raise ValueError("pixel_mask must match flux")
        bits = PixelBitMask().badval() if bad_pixel_bits is None else int(bad_pixel_bits)
        image[(mask.astype(np.uint64) & bits) != 0] = np.nan

    sx0, sx1 = map(int, search_columns)
    ox0, ox1 = map(int, output_columns)
    ny, nx = image.shape
    if not (0 <= sx0 <= sx1 < nx and 0 <= ox0 <= ox1 < nx):
        raise ValueError("Littrow column bounds fall outside the image")
    search_width = sx1 - sx0 + 1
    output_width = ox1 - ox0 + 1
    offset = ox0 - sx0
    if offset < 0 or offset + output_width > search_width:
        raise ValueError("output_columns must map inside search_columns")

    # Residual image - model in the search columns, bad pixels filled from
    #  their neighbours, then median filtered: the ghost is what is left
    residual = numerics.fill_nonfinite_nearest(
        image[:, sx0:sx1 + 1] - model[:, sx0:sx1 + 1])
    smoothed = median_filter(residual, size=int(median_width), mode="nearest")
    detected = smoothed > float(threshold)
    result = np.zeros((ny, nx), dtype=np.int16)
    result[:, ox0:ox1 + 1] = detected[:, offset:offset + output_width]
    return result


def _run_empirical_extraction(load, frameid, outdir, *, unlock=False, verbose=False):
    """Extract the Littrow exposure with its own empirical PSF (ap2dproc)
    into ``outdir`` (the builder's work directory) and return the result.
    """
    from .. import ap2d

    # The ap2D the builder made in the work directory
    psf = load.filename("PSF", num=frameid, chip="b")
    return ap2d.ap2dproc(
        str(Path(outdir) / f"{int(frameid):08d}"),
        str(Path(psf).parent / f"{int(frameid):08d}"),
        extract_type=4, load=load, outdir=str(outdir) + "/",
        wavefile=None, chips=[1], clobber=True, unlock=unlock,
        verbose=verbose)


def _write_littrow(filename, mask, *, apred, frameid, scatter_level):
    """Write an apLittrow file through the datamodel.

    Parameters
    ----------
    filename : str or Path
    mask : array_like
        Littrow ghost mask, written as int16.
    apred : str, keyword-only
    frameid : int, keyword-only
        The Littrow exposure (LITID card).
    scatter_level : float, keyword-only
        Scattered light subtracted (SCATLEV card).

    Returns
    -------
    None
    """
    header = fits.Header()
    header["EXTNAME"] = "LITTROW MASK"
    header["APRED"] = str(apred)
    header["LITID"] = int(frameid)
    header["SCATLEV"] = (float(scatter_level), "Subtracted scattered light")
    header.add_history("MKLITTROW: Python calibration builder")
    header.add_history(f"MKLITTROW: {getpass.getuser()} on {platform.node()}")
    dm.write_files(Littrow(mask=np.asarray(mask, dtype=np.int16), header=header),
                   "Littrow", filename)


def _move_auxiliary_files(load, frameid, destination,
                          extra_files: Sequence[str] = ()):
    """Move temporary PSF/extraction products beside the Littrow mask."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    candidates = []
    # The PSF products of the exposure (in cal/<instrument>/psf/); the
    # extraction files come in extra_files from the work directory.  The
    # exposures directory is not searched: its ap1X and ap1D are the 2d
    # stage's.
    for kind in ("PSF", "EPSF", "ETrace"):
        directory = Path(load.filename(
            kind, num=frameid, directory=True))
        candidates.extend(directory.glob(
            f"*{kind}*{int(frameid):08d}*.fits"))
    candidates.extend(Path(filename) for filename in extra_files)
    moved = []
    for source in dict.fromkeys(candidates):
        if not source.is_file() or source.parent == destination:
            continue
        target = destination / source.name
        if target.exists():
            target.unlink()
        shutil.move(str(source), str(target))
        moved.append(str(target))
    return moved


def build_littrow(frameid, *, apred="daily", telescope="apo25m",
                   darkid=None, flatid=None, bpmid=None, sparseid=None,
                   fiberid=None, threshold=10.0, median_width=20,
                   clobber=False, unlock=False, verbose=False,
                   keep_auxiliary=True):
    """Build the Littrow ghost mask (apLittrow) for chip b.

    Python version of IDL ``mklittrow.pro``.  ``makecal("littrow",
    frameid)`` and ``makecal --littrow <frameid>`` call it with the
    calibrations valid at the exposure's MJD.  ap3d uses the mask to flag
    LITTROW_GHOST pixels in later exposures.

    1. Builds the PSF of the exposure itself (:func:`~.psfcal.build_psf`,
       always remade, with 200-column smoothing), processing the exposure
       afresh into the work directory ``littrow/work/<frameid>/`` (removed
       at the end; the exposures directory is not touched).
    2. Extracts chip b with that PSF (``ap2d.ap2dproc``, empirical PSF
       extraction) to get the model image, in the work directory.
    3. Subtracts the scattered light level from the ap2D image
       (:func:`subtract_scattered_light`).
    4. Detects the ghost as positive residuals about the model
       (:func:`make_littrow_mask`) and writes the mask.
    5. If ``keep_auxiliary``, moves the PSF, extraction and model files
       made along the way into the littrow directory, so they do not get
       mixed up with the regular PSF and 1D products.

    Parameters
    ----------
    frameid : int
        Exposure number of a dome or quartz flat in which the ghost is
        visible.  Also the Littrow ID.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid, flatid, bpmid, sparseid, fiberid : int, optional, keyword-only
        Calibrations passed to :func:`~.psfcal.build_psf`.  ``sparseid``
        is required there.
    threshold : float, optional, keyword-only
        Detection threshold in counts; see :func:`make_littrow_mask`.
        Default 10.
    median_width : int, optional, keyword-only
        Median filter size; see :func:`make_littrow_mask`.  Default 20.
    clobber : bool, optional, keyword-only
        Rebuild even if the mask exists.  Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    keep_auxiliary : bool, optional, keyword-only
        Move the intermediate files into the littrow directory (True) or
        leave them where they were written (False).  Default True.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Notes
    -----
    Writes ``<p>Littrow-b-<frameid>.fits`` in ``cal/<instrument>/
    littrow/``: an int16 2048x2048 mask (1 = ghost), with EXTNAME =
    LITTROW MASK, APRED, LITID (the exposure) and SCATLEV (the subtracted
    scattered light level) in the header.

    Examples
    --------
    >>> from apogee_drp.apred.cal.littrow import build_littrow
    >>> build_littrow(13400052, darkid=15640003, flatid=2410013,   # doctest: +SKIP
    ...               bpmid=15640003, sparseid=2410059, fiberid=53920003)
    """
    frameid = int(frameid)
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "littrow", frameid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        output = outputs[0]
        # The 3D (ap2D), the extraction (ap1D, ap2Dmodel, EPSFmodel of chip
        # b) go to littrow/work/<frameid>/, removed at the end
        with BuilderSpectra(load, "littrow", frameid, unlock=unlock,
                            verbose=verbose) as builder:
            # 1. A PSF from the exposure itself (this also reduces it to 2D)
            build_psf(
                frameid, apred=apred, telescope=telescope, darkid=darkid,
                flatid=flatid, bpmid=bpmid, sparseid=sparseid,
                fiberid=fiberid, average=200, clobber=True, unlock=unlock,
                verbose=verbose, work=builder)
            # 2. Extract chip b with it: the model image, without the ghost
            _, models = _run_empirical_extraction(
                load, frameid, builder.workdir, unlock=unlock, verbose=verbose)
            reduced = builder.frame(frameid, chip="b")
            # 3. Subtract the scattered-light level from the 2D image
            image, scatter_level = subtract_scattered_light(reduced["flux"])
            # The model of chip b (index 1), from ap2d or its 2Dmodel file
            model = None if models is None else models.get(1)
            if model is None:
                model = fits.getdata(
                    builder.workdir / f"{load.prefix}2Dmodel-b-{frameid:08d}.fits", 0)
            # 4-5. Find the ghost in image - model, and write the mask
            littrow = make_littrow_mask(
                image, model, reduced["mask"], threshold=threshold,
                median_width=median_width)
            _write_littrow(output, littrow, apred=apred, frameid=frameid,
                           scatter_level=scatter_level)
            if keep_auxiliary:
                # Not the ap2D: it stayed in the exposures directory before
                extra = sorted(str(p) for p in builder.workdir.glob(f"*{frameid:08d}*.fits")
                               if not p.name.startswith(load.prefix + "2D-"))
                _move_auxiliary_files(load, frameid, Path(output).parent,
                                      extra_files=extra)
