"""Helpers shared by the calibration builders: locking and frame averaging.

The ``*_lock`` context managers implement the build protocol used by every
``build_*`` function: skip if the product exists, otherwise take a lock
file (``<file>.lock``), delete partial leftovers, build, and always clear
the lock.  A lock older than 3 hours with no change to its file is treated
as stale and removed (see :func:`apogee_drp.utils.lock.lock`).

What a builder does with :func:`product_build_lock`::

    with product_build_lock(load, "dark", darkid, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, files):
        if not build:          # it exists (or another job made it meanwhile)
            return
        ...                    # make the product and write ``files``

:func:`file_build_lock` does the same for a single file that is not a
registered product (e.g. apLinearity-<id>.dat), and
:func:`calibration_lock` is the bare lock.  :func:`average_calibration_frames`
averages the frames of a calibration exposure set.
:func:`nearest_night_psf` finds the night's PSF to trace an exposure with.
"""

from contextlib import contextmanager
from glob import glob
import os
from pathlib import Path
import numpy as np

from ...utils import lock

__all__ = [
    "average_calibration_frames",
    "calibration_lock",
    "file_build_lock",
    "nearest_night_psf",
    "product_build_lock",
]


def nearest_night_psf(load, number):
    """The complete PSF of the same night closest in number to an exposure.

    This is how ``mkplan`` picks the PSF for an exposure: from the apPSF
    files of the night (the first four digits of the exposure number), the
    one whose ID is closest to ``number`` and whose files all exist.  An
    extraction with a model PSF still takes its traces from this PSF; on
    nights with no model PSF (the plate era) it is the PSF extracted with.

    Parameters
    ----------
    load : ApLoad
        Loader of the reduction.
    number : int
        Exposure number.

    Returns
    -------
    int or None
        The PSF ID, or None if the night has no complete PSF.
    """
    base = "%08d" % int(number)
    directory = os.path.dirname(str(load.filename("PSF", num=int(number), chip="b")))
    prefix = getattr(load, "prefix", "ap")
    candidates = []
    for filename in glob(os.path.join(directory, f"{prefix}PSF-b-{base[:4]}????.fits")):
        stem = os.path.basename(filename)[len(prefix) + 6:len(prefix) + 14]
        if stem.isdigit() and load.product_exists("psf", int(stem)):
            candidates.append(int(stem))
    if not candidates:
        return None
    return min(candidates, key=lambda value: abs(value - int(number)))


def average_calibration_frames(frames):
    """Average several frames pixel by pixel, ignoring masked pixels.

    Parameters
    ----------
    frames : sequence of dict
        Frames with ``"flux"``, ``"err"``, ``"mask"`` arrays of the same
        shape and a ``"header"``.  Pixels with nonzero mask or nonfinite
        flux are left out of the mean.  The inputs are not changed.

    Returns
    -------
    combined : dict
        ``"flux"``: mean of the good values (NaN where none).
        ``"err"``: sqrt of the mean of err**2 over all frames (the
        historical convention; not divided by the number of frames).
        ``"mask"``: uint16, 1 where no frame was good.  ``"header"``:
        copy of the first header.

    Raises
    ------
    ValueError
        If ``frames`` is empty or the shapes differ.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("frames must contain at least one frame")

    shape = np.asarray(frames[0]["flux"]).shape
    fluxes = []
    errors = []
    for frame in frames:
        flux = np.asarray(frame["flux"], dtype=float)
        error = np.asarray(frame["err"], dtype=float)
        mask = np.asarray(frame["mask"])
        if flux.shape != shape or error.shape != shape or mask.shape != shape:
            raise ValueError("calibration frames must have matching shapes")
        valid = np.isfinite(flux) & (mask == 0)
        fluxes.append(np.where(valid, flux, np.nan))
        errors.append(error)

    fluxes = np.stack(fluxes)
    errors = np.stack(errors)
    nvalid = np.sum(np.isfinite(fluxes), axis=0)
    flux = np.full(shape, np.nan, dtype=float)
    np.divide(np.nansum(fluxes, axis=0), nvalid, out=flux,
              where=nvalid > 0)

    # Preserve the historical calibration-combination convention.
    error = np.sqrt(np.nanmean(errors**2, axis=0))
    return {
        "flux": flux,
        "err": error,
        "mask": (nvalid == 0).astype(np.uint16),
        "header": frames[0]["header"].copy(),
    }

@contextmanager
def calibration_lock(filename, *, waittime=10, unlock=False):
    """Context manager: hold the lock file of ``filename`` while building.

    Waits until ``<filename>.lock`` does not exist (checking every
    ``waittime`` seconds; a lock untouched for 3 hours is removed as
    stale), creates it, runs the ``with`` block, and removes it on exit,
    even after an error.

    Parameters
    ----------
    filename : str or Path
        The file being built.  The lock file is ``<filename>.lock``.
    waittime : float, optional, keyword-only
        Seconds between checks while waiting.  Default 10.
    unlock : bool, optional, keyword-only
        Remove an existing lock file instead of waiting for it.  Default
        False.

    Examples
    --------
    >>> with calibration_lock("/path/apWave-a-61377.fits"):   # doctest: +SKIP
    ...     pass   # build the file here
    """
    filename = str(filename)

    lock.lock(
        filename,
        waittime=waittime,
        unlock=unlock,
    )
    lock.lock(filename, lock=True)

    try:
        yield
    finally:
        lock.lock(filename, clear=True)

@contextmanager
def file_build_lock(filename, *, clobber=False, unlock=False,
                    waittime=10, verbose=False):
    """Context manager for building one file that is not a registered product.

    Yields False if the file already exists and is not empty (and not
    ``clobber``): the caller should not build it.  Otherwise it takes the
    file's lock (see :func:`calibration_lock`), checks again in case
    another process made the file while waiting, deletes any incomplete
    or old file, and yields True: the caller should build it.

    Parameters
    ----------
    filename : str or Path
        The file to build.
    clobber : bool, optional, keyword-only
        Rebuild even if the file exists.  Default False.
    unlock : bool, optional, keyword-only
        Remove an existing lock file instead of waiting.  Default False.
    waittime : float, optional, keyword-only
        Seconds between lock checks.  Default 10.
    verbose : bool, optional, keyword-only
        Print a message if the file already exists.  Default False.

    Yields
    ------
    build : bool
        Whether the caller should build the file.

    Examples
    --------
    >>> with file_build_lock(filename, clobber=False) as build:   # doctest: +SKIP
    ...     if build:
    ...         write_the_file(filename)
    """
    path = Path(filename)

    def complete():
        """True when the output file exists and is not empty."""
        return path.is_file() and path.stat().st_size > 0

    def report_existing():
        """In verbose mode, report that the file already exists."""
        if verbose:
            print(f"File {path} already exists")

    # Fast path.
    if complete() and not clobber:
        report_existing()
        yield False
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with calibration_lock(
        path,
        waittime=waittime,
        unlock=unlock,
    ):
        # The file may have been created while waiting for the lock.
        if complete() and not clobber:
            report_existing()
            yield False
            return

        # Remove an incomplete file or a file being clobbered.
        if path.exists() or path.is_symlink():
            path.unlink()
        
        yield True
        
@contextmanager
def product_build_lock(load, product, name, *, clobber=False,
                       unlock=False, waittime=10, verbose=False):
    """Context manager for building one calibration product (all its files).

    This is how every ``build_*`` function starts.  A product is the set
    of files registered for it in :mod:`apogee_drp.datamodel.products`
    (e.g. the three apDark chip files and the apDark .tab file).

    1. If the whole product exists and not ``clobber``, yield
       ``(False, files)`` without locking.
    2. Otherwise take the lock on the first file (see
       :func:`calibration_lock`).  If the product appeared while waiting,
       yield ``(False, files)``.
    3. Otherwise delete all of the product's files (old or partial) and
       yield ``(True, files)``.  The lock is held until the ``with`` block
       ends.

    Parameters
    ----------
    load : ApLoad
        Loader for the reduction version and telescope.
    product : str
        Product type, e.g. ``"dark"``, ``"psf"``, ``"dailywave"``.
    name : int or str
        Product name or ID.
    clobber : bool, optional, keyword-only
        Rebuild even if the product exists.  Default False.
    unlock : bool, optional, keyword-only
        Remove an existing lock file instead of waiting.  Default False.
    waittime : float, optional, keyword-only
        Seconds between lock checks.  Default 10.
    verbose : bool, optional, keyword-only
        Print a message if the product already exists.  Default False.

    Yields
    ------
    build : bool
        Whether the caller should build the product.
    filenames : list of str
        The files of the product, in registry order (e.g. chips a, b, c,
        then any summary file).

    Examples
    --------
    >>> with product_build_lock(load, "dark", 15640003) as (build, files):   # doctest: +SKIP
    ...     if build:
    ...         ...   # write files[0], files[1], ...
    """
    filenames = load.product_files(product, name)

    def report_existing():
        """In verbose mode, report that the product already exists."""
        if verbose:
            print(f"{product} product {name} already exists")
    
    # Fast path: avoid acquiring a lock for an existing product.
    if load.product_exists(product, name) and not clobber:
        report_existing()
        yield False, filenames
        return

    lockfile = filenames[0]
    Path(lockfile).parent.mkdir(parents=True, exist_ok=True)

    with calibration_lock(lockfile, waittime=waittime, unlock=unlock):

        # The product may have been created while waiting.
        if load.product_exists(product, name) and not clobber:
            report_existing()
            yield False, filenames
            return

        # Remove an old complete product or partial leftovers.
        load.product_delete(product, name, verbose=verbose)
        
        yield True, filenames
