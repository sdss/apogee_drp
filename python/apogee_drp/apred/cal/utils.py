"""Helpers shared by the calibration builders: locking and small numerics.

The ``*_lock`` context managers implement the build protocol used by every
``build_*`` function: skip if the product exists, otherwise take a lock
file (``<file>.lock``), delete partial leftovers, build, and always clear
the lock.  A lock older than 3 hours with no change to its file is treated
as stale and removed (see :func:`apogee_drp.utils.lock.lock`).
"""

from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
import warnings

from ...utils import lock
from ...utils.numerics import robust_polyfit
from .flatsmooth import flatsmooth
from .robust_slope import robust_slope

__all__ = [
    "average_calibration_frames",
    "calibration_lock",
    "file_build_lock",
    "flatsmooth",
    "product_build_lock",
    "robust_slope",
    "nan_uniform_filter",
    "safe_divide",
    "robust_polyfit",
    "running_nanmedian",
    "interpolate_nonfinite",
    "planck"
]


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


def nan_uniform_filter(array, size):
    """Boxcar-smooth an array, ignoring nonfinite values.

    Each output value is the mean of the finite values in the box around
    it (edges use the nearest value).  Where the box has no finite values
    the result is NaN.

    Parameters
    ----------
    array : array-like
        Input array, any number of dimensions.
    size : int or sequence of int
        Box size, for all axes or per axis.

    Returns
    -------
    smoothed : ndarray of float
        Same shape as ``array``.

    Examples
    --------
    >>> import numpy as np
    >>> nan_uniform_filter(np.array([1.0, np.nan, 3.0]), 3)
    array([1., 2., 3.])
    """
    array = np.asarray(array, dtype=float)
    finite = np.isfinite(array)

    values = uniform_filter(
        np.where(finite, array, 0.0),
        size=size,
        mode="nearest",
    )
    weights = uniform_filter(
        finite.astype(float),
        size=size,
        mode="nearest",
    )

    output = np.full(array.shape, np.nan, dtype=float)
    np.divide(values, weights, out=output, where=weights > 0)
    return output


def safe_divide(numerator, denominator):
    """Divide two arrays, giving NaN where the division is not valid.

    Parameters
    ----------
    numerator, denominator : array-like
        Broadcast against each other.

    Returns
    -------
    ratio : ndarray of float
        numerator / denominator, NaN where either is nonfinite or the
        denominator is 0.  No warnings are raised.

    Examples
    --------
    >>> safe_divide([1.0, 2.0, 3.0], [2.0, 0.0, np.nan])
    array([0.5, nan, nan])
    """
    numerator, denominator = np.broadcast_arrays(
        np.asarray(numerator, dtype=float),
        np.asarray(denominator, dtype=float),
    )

    output = np.full(numerator.shape, np.nan, dtype=float)
    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (denominator != 0)
    )
    np.divide(numerator, denominator, out=output, where=valid)
    return output


def running_nanmedian(values, width, axis=0):
    """Calculate a running NaN-aware median along one axis.

    The array is padded by replicating its edge values, so the returned
    array has the same shape as the input.

    Parameters
    ----------
    values : array-like
        Input data.
    width : int
        Width of the running window.
    axis : int, optional
        Axis along which to calculate the median.

    Returns
    -------
    result : numpy.ndarray
        Running median with the same shape as the input.
    """
    data = np.asarray(values, dtype=float)

    if data.ndim == 0:
        raise ValueError("values must have at least one dimension")

    if isinstance(width, (bool, np.bool_)) or int(width) != width:
        raise ValueError("width must be a positive integer")
    width = int(width)

    if width <= 0:
        raise ValueError("width must be a positive integer")

    axis = np.core.numeric.normalize_axis_index(axis, data.ndim)
    moved = np.moveaxis(data, axis, 0)

    before = width // 2
    after = width - 1 - before

    pad_width = [(0, 0)] * moved.ndim
    pad_width[0] = (before, after)
    padded = np.pad(moved, pad_width, mode="edge")

    shape = (moved.shape[0],) + moved.shape[1:] + (width,)
    strides = padded.strides + (padded.strides[0],)

    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=shape,
        strides=strides,
        writeable=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = np.nanmedian(windows, axis=-1)

    return np.moveaxis(result, 0, axis)


def interpolate_nonfinite(values, axis=0):
    """Linearly interpolate nonfinite values along one axis.

    Finite edge values are extended outward. A vector containing no finite
    values is left unchanged.

    Parameters
    ----------
    values : array-like
        Input data.
    axis : int, optional
        Axis along which to interpolate.

    Returns
    -------
    result : numpy.ndarray
        A floating-point copy with nonfinite values interpolated.
    """
    result = np.asarray(values, dtype=float).copy()

    if result.ndim == 0:
        raise ValueError("values must have at least one dimension")

    axis = np.core.numeric.normalize_axis_index(axis, result.ndim)
    moved = np.moveaxis(result, axis, 0)

    original_shape = moved.shape
    columns = moved.reshape(original_shape[0], -1)
    coordinates = np.arange(original_shape[0])

    for column_index in range(columns.shape[1]):
        column = columns[:, column_index]
        good = np.isfinite(column)

        if good.any() and not good.all():
            column[~good] = np.interp(
                coordinates[~good],
                coordinates[good],
                column[good],
            )

    moved = columns.reshape(original_shape)
    return np.moveaxis(moved, 0, axis)


def planck(wavelength, temperature):
    """Planck blackbody spectrum per unit wavelength, without constants.

    Returns 1 / (lambda**5 * (exp(hc / (lambda k T)) - 1)), with lambda
    in meters: proportional to B_lambda(T).  Only ratios are meaningful.

    Parameters
    ----------
    wavelength : array-like
        Wavelengths in Angstroms, all positive.
    temperature : float
        Temperature in K, positive.

    Returns
    -------
    spectrum : ndarray of float
        Same shape as ``wavelength``.

    Raises
    ------
    ValueError
        If any wavelength or the temperature is <= 0.
    """
    wavelength = np.asarray(wavelength, float)
    if temperature <= 0 or np.any(wavelength <= 0):
        raise ValueError("wavelength and temperature must be positive")
    meters = wavelength * 1e-10
    exponent = 1.438776877e-2 / (meters * float(temperature))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        spectrum = 1.0 / (meters ** 5 * np.expm1(exponent))
    return spectrum
