"""Build the APOGEE master dark (apDark): the Python version of IDL ``mkdark.pro``.

A dark is the median, read by read, of a set of dark exposures (typically
15-30 of them).  It is subtracted, read by read, from every
exposure in ap3d, and its mask flags hot and saturated pixels for the BPM.
``makecal --dark <id>`` calls :func:`build_dark` with the frames of the
dark's row in the master calibration file.

What :func:`build_dark` does, for each chip (a, b, c)
-----------------------------------------------------
1. Loads every raw ramp (``_load_ramps``), reference-corrects it with
   ap3d's ``reference_correct`` and subtracts read 1, so each read holds
   the counts since read 1.  The ramps go to a memory-mapped scratch cube
   in ``$APOGEE_LOCALDIR``, as they do not fit in memory; several
   exposures are prepared in parallel (``nproc``).
2. Combines them (:func:`combine_dark_ramps`):

   a. the median over exposures of each read is the dark;
   (optional, off by default) with ``psfid``, the faint thermal light of
      the fibers is modeled and subtracted from each read
      (:func:`subtract_fiber_light`), so the dark holds only the
      detector's own signal;
   b. a chi-squared per read and pixel, from :func:`dark_variance`;
   c. the dark rate, (last read - read 1) / (nreads - 2);
   d. the mask: 1 = no valid rate (saturated or bad), 2 = hot
      (rate > ``maxrate``), 4 = next to a hot or bad pixel with rate >
      maxrate/4;
   e. a 7-read median filter along the reads, and values below -10 set
      to 0.

3. Writes apDark-<chip>-<id> (DARK cube, CHI-SQUARED, MASK), the
   diagnostic apDarkRate-<chip>-<id>, and the plots.

Then it writes the summary table (apDark-<id>.tab) and the darks web page.
The arithmetic follows mkdark.pro step for step, and the results are
bit-identical to IDL's.

Example
-------
>>> from apogee_drp.apred.cal.dark import build_dark
>>> build_dark(list(range(53540002, 53540017)), apred="daily",   # doctest: +SKIP
...            telescope="apo25m")
"""

import os
import tempfile
import time
from pathlib import Path
import shutil
import warnings

import numpy as np
from astropy.io import fits

from ... import datamodel as dm
from ...datamodel.calibration import DarkCal, DarkRate
from ...utils import apload, numerics, utils
from ...utils import provenance
from .. import ap3d
from .utils import product_build_lock
from .diagnostics import darkhtml, darkplot


CHIPS = ("a", "b", "c")
_IDL_LONG_INVALID = np.float32(np.iinfo(np.int32).min)

__all__ = ["CHIPS", "build_dark", "combine_dark_ramps", "dark_variance",
           "subtract_fiber_light"]


def dark_variance(data, nread=1, gain=1.9, readnoise=18.0):
    """Return the expected variance of APOGEE counts (IDL ``apvariance``).

    variance = max(data / gain, 0) + nread * (readnoise / gain)**2,
    in counts**2: Poisson noise of the signal plus the read noise of
    ``nread`` reads.  Used for the dark chi-squared.

    Parameters
    ----------
    data : array-like
        Counts (DN).
    nread : int, optional
        Number of reads whose read noise is included.  Default 1.
    gain : float, optional
        Gain in electrons/DN.  Default 1.9.
    readnoise : float, optional
        Read noise in electrons.  Default 18.0.

    Returns
    -------
    variance : ndarray of float
        Same shape as ``data``, in DN**2.

    Examples
    --------
    >>> dark_variance([0.0, 19.0])
    array([89.75069252, 99.75069252])
    """
    variance = np.maximum(np.asarray(data, dtype=float) / gain, 0.0)
    variance += nread * (readnoise / gain) ** 2
    return variance


def _idl_apvariance_float(data, nread=1, gain=1.9, readnoise=18.0):
    """apvariance.pro evaluated in IDL single precision (FLOAT data)."""
    gain32 = np.float32(gain)
    rng = np.float32(readnoise) / gain32
    variance = np.asarray(data, dtype=np.float32) / gain32
    variance[variance <= 0] = 0
    variance += np.float32(nread) * (rng * rng)
    return variance


def subtract_fiber_light(dark, epsf, *, niter=2, back_width=10,
                         smooth_width=200):
    """Model and subtract the fibers' thermal light from a dark cube.

    Python version of the ``psfid`` block of IDL ``mkdark.pro``.  Even with
    no lamp on, the fibers carry faint thermal light, so a dark shows weak
    fiber traces.  This removes them, so the dark holds only the
    detector's own signal (dark current, hot pixels).  For each read from
    read 2 on (reads 0 and 1 are left as they are):

    1. The background is a ``back_width`` x ``back_width`` running median
       of the read (IDL ``median(dark,10)``; edges unfiltered).
    2. The read minus the background is extracted with the empirical PSF
       (:func:`apogee_drp.apred.psf.extract2`, the tridiagonal EPSF
       extraction).
    3. Each fiber's spectrum is smoothed with a ``smooth_width``-column
       running median (IDL ``zap(spec,[200,1])``), and negative values
       are set to 0.
    4. The smoothed spectra times the PSF profiles give a 2-D model of
       the fiber light.
    5. Steps 2-4 are repeated (``niter`` times in all); before each
       repeat the background is measured again from the read minus the
       fiber model.
    6. The last fiber model (not the background) is subtracted from the
       read.

    Parameters
    ----------
    dark : ndarray, shape (nread, ny, nx)
        Median dark cube (counts since read 1), changed in place.
    epsf : list of dict
        Empirical PSF of a quartz flat (from
        :func:`apogee_drp.apred.psf.loadepsf` on an apEPSF file), with
        ``fiber``, ``lo``, ``hi`` and ``img``.
    niter : int, optional, keyword-only
        Number of extract-and-model passes per read.  Default 2, as IDL.
    back_width : int, optional, keyword-only
        Width in pixels of the background median.  Default 10.
    smooth_width : int, optional, keyword-only
        Width in columns of the running median of the spectra.
        Default 200.

    Returns
    -------
    dark : ndarray, shape (nread, ny, nx)
        The same array, with the fiber light removed from reads 2 on.

    Raises
    ------
    ValueError
        If ``dark`` is not 3-D or ``niter`` < 1.
    """
    from ..psf import epsfmodel, extract2

    if np.ndim(dark) != 3:
        raise ValueError("dark must have shape (nread, ny, nx)")
    if niter < 1:
        raise ValueError("niter must be at least 1")
    header = fits.Header()
    for iread in range(2, dark.shape[0]):
        image = np.asarray(dark[iread], dtype=float)
        finite = np.isfinite(image)
        filled = numerics.fill_nonfinite_nearest(image)
        # 1. IDL: back = median(dark[*,*,iread],10)
        back = numerics.idl_median_filter_2d(filled, back_width)
        model = np.zeros_like(image)
        for iteration in range(niter):
            # 2. Extract the read minus the background.  The spectra do not
            #  depend on the variance; IDL passes the dark itself.
            frame = {"flux": np.where(finite, image - back, 0.0),
                     "err": np.sqrt(np.abs(filled)) + 1.0,
                     "mask": (~finite).astype(np.int64),
                     "header": header}
            out, _, _ = extract2(frame, epsf)
            spec = np.asarray(out["flux"], dtype=float)        # (ncol, nfiber)
            # 3. IDL: sspec = zap(spec,[200,1]), along the columns
            smooth = numerics.zap(spec.T, (smooth_width, 1)).T
            smooth[~np.isfinite(smooth)] = 0.0
            # 4. The fiber model (epsfmodel sets negative fluxes to 0)
            model = epsfmodel(epsf, smooth)
            # 5. IDL: back = median(dark[*,*,iread]-d,10) between passes
            if iteration < niter - 1:
                back = numerics.idl_median_filter_2d(filled - model,
                                                     back_width)
        # 6. IDL: dark[*,*,iread] -= d
        dark[iread] = (image - model).astype(dark.dtype, copy=False)
    return dark


def _dark_chi2(ramps, dark, chi2, read_masks, gain, readnoise, row_block):
    """chi2 of the frames about a dark cube that is already made."""
    nframe, nread, ny, nx = np.shape(ramps)
    for ylo in range(0, ny, row_block):
        yhi = min(ylo + row_block, ny)
        samples = np.asarray(ramps[:, :, ylo:yhi, :], dtype=np.float32)
        if read_masks is not None and np.any(read_masks):
            samples = samples.copy()
            samples[read_masks] = _IDL_LONG_INVALID
        model = dark[:, ylo:yhi, :]
        _chi2_block(samples, model, chi2[:, ylo:yhi, :], gain, readnoise)


def _chi2_block(samples, model, out, gain, readnoise):
    """chi2 of a block of rows: mean over frames of (sample - dark)^2 /
    variance, accumulated frame by frame in float32 as mkdark.pro does."""
    variance = _idl_apvariance_float(model, nread=1, gain=gain,
                                     readnoise=readnoise)
    good = np.isfinite(samples) & np.isfinite(model[None, :, :, :])
    contribution = np.zeros(samples.shape, dtype=np.float32)
    np.divide((samples - model[None, :, :, :]) ** 2, variance[None, :, :, :],
              out=contribution, where=good)
    number = np.sum(good, axis=0)
    # mkdark.pro accumulates chi2 frame by frame in float32; np.sum's
    # pairwise summation differs by a few ULP, so add in IDL order.
    total = np.zeros(contribution.shape[1:], dtype=np.float32)
    for frame_contribution in contribution:
        total += frame_contribution
    np.divide(total, number, out=out, where=number > 0)
    out[number == 0] = 0.0


def combine_dark_ramps(ramps, gain=1.9, readnoise=18.0, maxrate=10.0,
                       row_block=32, read_masks=None, epsf=None):
    """Median-combine dark ramps into a superdark cube, chi-squared and mask.

    This is the array part of :func:`build_dark` (no file I/O), so it can
    be run on ramps that are already in memory.  It follows IDL
    ``mkdark.pro`` closely, including single-precision arithmetic:

    1. For each read, take the median over frames at every pixel.  This
       is the dark cube.
    2. For each read, compute a reduced chi-squared of the frames about
       the median, using the Poisson + read-noise variance of the median
       (:func:`dark_variance`).
    3. Compute the dark rate, (dark[-1] - dark[1]) / (nread - 2), in
       counts/read, and build the bitmask from it (see Returns).
    4. Set nonfinite dark and chi-squared values to 0, then median-filter
       the dark cube along the read axis with a 7-read window.
    5. Set dark values below -10 counts to 0.

    To limit memory, steps 1-2 work on ``row_block`` detector rows at a
    time, so ``ramps`` can be a disk-backed memmap.

    Parameters
    ----------
    ramps : array-like, shape (nframe, nread, ny, nx)
        Reference-corrected ramps for one chip, in counts, with read 1
        subtracted from every read from 1 onward (read 0 is left as
        is).  Needs at least one frame and three reads.  A NumPy memmap
        is accepted, and it is only read, never changed.
    gain : float, optional
        Detector gain in electrons/count, used in the variance for
        chi-squared.  Default 1.9, the value hard-wired in IDL.
    readnoise : float, optional
        Read noise in electrons, used in the variance for chi-squared.
        Default 18.0, as in IDL.
    maxrate : float, optional
        Hot-pixel threshold in counts/read.  Pixels with rate > maxrate
        get mask bit 2.  Neighbors with rate > maxrate/4 get bit 4.
        Default 10.0.
    row_block : int, optional
        Number of detector rows combined at a time.  Larger values are
        faster but use more memory (about nframe*nread*row_block*nx*4
        bytes per block).  It does not change the result.  Default 32.
    read_masks : array-like of bool, shape (nframe, nread), optional
        True for reads that ``ap3d.reference_correct`` rejected (for
        example, a bad reference correction).  As in IDL, those samples
        are set to the minimum 32-bit integer before the median rather
        than being left out of it.  Where enough frames are rejected that
        the median lands on that value, step 5 counts it in ``nneg`` and
        sets it to 0.
        Default None (no rejected reads).
    epsf : list of dict, optional
        Empirical PSF (from :func:`apogee_drp.apred.psf.loadepsf`).  When
        given, after step 1 the fibers' thermal light is removed from
        reads 2 on with :func:`subtract_fiber_light`, and the chi-squared
        is computed about that dark, as in IDL.  Default None: off.

    Returns
    -------
    dark : ndarray of float32, shape (nread, ny, nx)
        Median dark counts accumulated at each read, relative to read 1,
        after the 7-read median filter and clipping.
    chi2 : ndarray of float32, shape (nread, ny, nx)
        Mean over frames of (ramp - median)**2 / variance.  0 where no
        frame had a finite value.
    mask : ndarray of uint8, shape (ny, nx)
        Bitmask.  1: dark rate is nonfinite (saturated or bad pixel).
        2: hot pixel, rate > ``maxrate``.  4: left/right/up/down neighbor
        of a bit-1 or bit-2 pixel, with rate > ``maxrate``/4.  The
        neighbor search reproduces IDL, which works on the flattened
        array, so it wraps across row ends.
    rate : ndarray of float32, shape (ny, nx)
        Dark rate in counts/read, (dark[-1] - dark[1]) / (nread - 2),
        before filtering.  Nonfinite values are set to 0.
    statistics : dict
        Values for the DARKLOG table: ``nframes``, ``nreads``, ``nsat``
        (number of bit-1 pixels), ``nhot`` (bit-2 pixels), ``nhotneigh``
        (8*nhot, as IDL reports it, not the real neighbor count),
        ``nbad`` (nonfinite dark values set to 0), ``medrate`` (median
        rate, counts/read) and ``nneg`` (dark values < -10 set to 0).

    Raises
    ------
    ValueError
        If ``ramps`` is not 4-D, has no frames or fewer than three reads,
        if ``row_block`` < 1, ``gain`` <= 0, ``readnoise`` < 0 or
        ``maxrate`` <= 0, or if ``read_masks`` has the wrong shape.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(1)
    >>> ramps = rng.normal(0.0, 5.0, size=(5, 10, 64, 64)).astype(np.float32)
    >>> ramps += 0.5 * np.arange(10)[None, :, None, None]   # 0.5 counts/read
    >>> dark, chi2, mask, rate, stats = combine_dark_ramps(ramps)
    >>> dark.shape, mask.shape
    ((10, 64, 64), (64, 64))
    """
    if np.ndim(ramps) != 4:
        raise ValueError("ramps must have shape (nframe, nread, ny, nx)")
    nframe, nread, ny, nx = np.shape(ramps)
    if nframe < 1:
        raise ValueError("At least one ramp is required")
    if nread < 3:
        raise ValueError("Dark ramps require at least three reads")
    row_block = int(row_block)
    if row_block < 1:
        raise ValueError("row_block must be at least 1")
    if gain <= 0 or readnoise < 0:
        raise ValueError("gain must be positive and readnoise non-negative")
    if maxrate <= 0:
        raise ValueError("maxrate must be positive")
    if read_masks is not None:
        read_masks = np.asarray(read_masks, dtype=bool)
        if read_masks.shape != (nframe, nread):
            raise ValueError(
                "read_masks must have shape (nframe, nread); "
                f"expected {(nframe, nread)}, received {read_masks.shape}"
            )

    dark = np.empty((nread, ny, nx), dtype=np.float32)
    chi2 = np.zeros((nread, ny, nx), dtype=np.float32)

    # a-b. The dark (median over exposures) and chi2, a block of rows at a
    #  time so that only part of the ramp cube is in memory
    for ylo in range(0, ny, row_block):
        yhi = min(ylo + row_block, ny)
        samples = np.asarray(ramps[:, :, ylo:yhi, :], dtype=np.float32)
        if read_masks is not None and np.any(read_masks):
            # aprefcorr.pro assigns !VALUES.F_NAN to a LONG array for a
            # rejected read. IDL stores the minimum LONG value. Work on a
            # copy so the disk-backed Python ramp cache remains unchanged.
            samples = samples.copy()
            samples[read_masks] = _IDL_LONG_INVALID
        # The median over exposures of each read and pixel
        model = numerics.median(samples, axis=0).astype(np.float32, copy=False)
        dark[:, ylo:yhi, :] = model
        # chi2: mean over exposures of (sample - dark)^2 / variance.  With
        #  epsf, IDL computes it after the fiber light is removed, below.
        if epsf is None:
            _chi2_block(samples, model, chi2[:, ylo:yhi, :], gain, readnoise)

    del samples, model
    # (optional) The fibers' thermal light, removed from reads 2 on, and
    #  then chi2 about that dark, as in mkdark.pro
    if epsf is not None:
        subtract_fiber_light(dark, epsf)
        _dark_chi2(ramps, dark, chi2, read_masks, gain, readnoise, row_block)
    # c. The dark rate per read, from read 1 to the last read
    rate = (dark[-1] - dark[1]) / float(nread - 2)
    # d. The mask: 1 = no valid rate, 2 = hot, 4 = neighbour of either
    mask = np.zeros((ny, nx), dtype=np.uint8)
    nonfinite_rate = ~np.isfinite(rate)
    hot = np.isfinite(rate) & (rate > maxrate)
    mask[nonfinite_rate] |= np.uint8(1)
    mask[hot] |= np.uint8(2)

    # Reproduce the flattened-index neighbor handling in mkdark.pro.
    flat_rate = rate.ravel()
    flat_mask = mask.ravel()
    npixel = flat_rate.size
    hot_indices = np.flatnonzero(hot)
    bad_indices = np.flatnonzero(nonfinite_rate)
    for seed_indices, is_hot in ((hot_indices, True), (bad_indices, False)):
        for offset in (-1, 1, -nx, nx):
            neighbors = seed_indices + offset
            neighbors = neighbors[(neighbors >= 0) & (neighbors < npixel)]
            selected = (np.isfinite(flat_rate[neighbors]) &
                        (flat_rate[neighbors] > maxrate / 4.0))
            flat_mask[neighbors[selected]] |= np.uint8(4)
            if is_hot and not selected.any() and neighbors.size:
                # mkdark.pro tests "if nbad ge 0" for hot seeds, so with no
                # match on[nlow] = on[-1] (last element) still gets bit 4.
                flat_mask[neighbors[-1]] |= np.uint8(4)

    # Bad values -> 0, keeping the counts for the summary
    nbad = int(np.count_nonzero(~np.isfinite(dark)))
    dark[~np.isfinite(dark)] = 0.0
    chi2[~np.isfinite(chi2)] = 0.0
    medrate = float(numerics.median(rate))
    rate[~np.isfinite(rate)] = 0.0

    # e. Smooth along the reads; MEDFILT2D(slice, 7, DIM=2) filters along
    #  the read dimension.
    dark = numerics.idl_medfilt2d(dark, 7, axis=0)

    # Strongly negative values (artifacts) -> 0
    negative = dark < -10
    nneg = int(np.count_nonzero(negative))
    dark[negative] = 0.0
    statistics = {
        "nframes": int(nframe), "nreads": int(nread),
        "nsat": int(np.count_nonzero(nonfinite_rate)),
        "nhot": int(np.count_nonzero(hot)),
        "nhotneigh": 8 * int(np.count_nonzero(hot)),
        "nbad": nbad, "medrate": medrate, "nneg": nneg,
    }
    return dark, chi2, mask, rate, statistics


def _close_memmap(array):
    """Flush and close a NumPy memmap; ignore ordinary arrays."""
    if array is None:
        return
    flush = getattr(array, "flush", None)
    if callable(flush):
        flush()
    mmap = getattr(array, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


def _prepare_ramp(rawfile, number, max_read, directory, unlock, verbose,
                  trap=None):
    """Read one raw dark ramp and reference-correct it.

    Returns the ramp minus read 1 (float32, (nread, ny, nx)), the raw
    header and the rejected-read mask from ``ap3d.reference_correct``.

    ``trap`` is None or this exposure's {"trap_state": ..., "persist_model":
    ...} files (see :func:`_trap_inputs`).  With it, the charge the traps
    release in each read is subtracted first, exactly as ap3d does for a
    science exposure, so the ramp is free of persistence.
    """
    cube, header = ap3d.load_raw_ramp(
        rawfile, max_read=max_read,
        temporary_directory=directory,
        unlock=unlock, verbose=verbose)
    # IDL mkdark -> process() reads the raw cube as FLOAT
    # (aploadraw,/real), which changes aprefcorr's truncation.
    ramp, _, read_mask, _ = ap3d.reference_correct(
        cube, header, indiv=3, float_cube=True)
    del cube
    if trap is not None:
        # Persistence: the trap model's charge by each read (0 at index 0),
        # as in ap3d.process_array, before the read-1 baseline.
        from .persisttrap import READTIME, read_model
        model, amplitudes = ap3d.read_persistence_trap(**trap)
        ramp = np.asarray(ramp, dtype=np.float32)
        ramp[:, model.yy, model.xx] -= read_model(
            amplitudes, model, ramp.shape[0], READTIME)
    baseline = ramp[1].copy()
    ramp[1:] -= baseline[None, :, :]
    ramp = ramp.astype(np.float32, copy=False)
    if read_mask is not None:
        read_mask = np.asarray(read_mask, dtype=bool)
        if read_mask.shape != (ramp.shape[0],):
            raise ValueError(
                "reference_correct returned a read mask with "
                f"shape {read_mask.shape}; expected "
                f"{(ramp.shape[0],)}"
            )
    return ramp, header, read_mask


def _prepare_into_stack(filename, iframe, rawfile, number, max_read,
                        directory, unlock, verbose, trap=None):
    """Worker for :func:`_load_ramps`: prepare one ramp and write it into
    the stack file ``filename`` at ``iframe``.  Returns the read mask.
    """
    ramp, _, read_mask = _prepare_ramp(
        rawfile, number, max_read, directory, unlock, verbose, trap)
    stack = np.load(filename, mmap_mode="r+")
    try:
        if ramp.shape != stack.shape[1:]:
            raise ValueError(
                f"All ramps must have the same shape; "
                f"expected {stack.shape[1:]}, received "
                f"{ramp.shape} for exposure {number}"
            )
        stack[iframe] = ramp
        stack.flush()
    finally:
        _close_memmap(stack)
    return read_mask


def _default_nproc(nframes):
    """Worker processes for loading dark ramps: the CPUs this process may
    use, at most 4 (each worker holds ~6 GB) and at most ``nframes``.
    """
    try:
        ncpu = len(os.sched_getaffinity(0))
    except AttributeError:          # macOS
        ncpu = os.cpu_count() or 1
    return max(1, min(ncpu, 4, nframes))


def _load_ramps(load, images, chip, directory, max_read=None,
                unlock=False, verbose=False, nproc=None, traps=None):
    """Store corrected ramps in a disk-backed array and return it.

    The first exposure is prepared here (it fixes the stack shape and the
    header); the others are prepared by ``nproc`` worker processes, each
    writing its ramp straight into the stack file.  Every ramp is computed
    the same way as one at a time, so the stack does not depend on
    ``nproc``.

    Parameters
    ----------
    nproc : int, optional
        Worker processes.  Default: :func:`_default_nproc`.  1 loads the
        ramps one at a time in this process.
    traps : list, optional
        One entry per exposure, None or its trap-model files (see
        :func:`_trap_inputs`): persistence to subtract from that ramp.
    """
    if traps is None:
        traps = [None] * len(images)
    ramps = None
    read_masks = None
    header = None
    filename = os.path.join(directory, f"ramps-{chip}.npy")
    if len(images) == 0:
        raise RuntimeError("No dark ramps were loaded")
    rawfiles = [load.filename("R", num=int(number), chip=chip)
                for number in images]
    try:
        if verbose:
            print(f"1/{len(images)} {chip} {int(images[0])}")
        ramp, header, read_mask = _prepare_ramp(
            rawfiles[0], images[0], max_read, directory, unlock, verbose,
            traps[0])
        header = header.copy()
        ramps = np.lib.format.open_memmap(
            filename, mode="w+", dtype=np.float32,
            shape=(len(images),) + ramp.shape)
        read_masks = np.zeros((len(images), ramp.shape[0]), dtype=bool)
        if read_mask is not None:
            read_masks[0] = read_mask
        ramps[0] = ramp
        ramps.flush()
        del ramp
        rest = list(range(1, len(images)))
        nproc = _default_nproc(len(rest)) if nproc is None else max(1, int(nproc))
        if rest and nproc > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            if verbose:
                print(f"Preparing {len(rest)} {chip} ramps with {nproc} processes")
            context = multiprocessing.get_context(
                "fork" if "fork" in multiprocessing.get_all_start_methods()
                else None)
            with ProcessPoolExecutor(nproc, mp_context=context) as pool:
                futures = [
                    pool.submit(_prepare_into_stack, filename, iframe,
                                rawfiles[iframe], images[iframe], max_read,
                                directory, unlock, verbose, traps[iframe])
                    for iframe in rest]
                # Results in exposure order: the first failing exposure's
                # error is raised, as when loading one at a time.
                for iframe, future in zip(rest, futures):
                    read_mask = future.result()
                    if read_mask is not None:
                        read_masks[iframe] = read_mask
            # The workers wrote through their own maps; reopen to see it.
            _close_memmap(ramps)
            ramps = np.load(filename, mmap_mode="r+")
        else:
            for iframe in rest:
                if verbose:
                    print(f"{iframe + 1}/{len(images)} {chip} {int(images[iframe])}")
                ramp, _, read_mask = _prepare_ramp(
                    rawfiles[iframe], images[iframe], max_read, directory,
                    unlock, verbose, traps[iframe])
                if ramp.shape != ramps.shape[1:]:
                    raise ValueError(
                        f"All ramps must have the same shape; "
                        f"expected {ramps.shape[1:]}, received "
                        f"{ramp.shape} for exposure {images[iframe]}"
                    )
                if read_mask is not None:
                    read_masks[iframe] = read_mask
                ramps[iframe] = ramp
        ramps.flush()
        return ramps, header, read_masks
    except Exception:
        _close_memmap(ramps)
        raise

def _trap_inputs(load, images, chip, persistmodelid):
    """Trap-model files of each dark frame for one chip, or None.

    None when there is no trap-format apPersistModel ``persistmodelid``
    for this chip (then no persistence is removed).  Otherwise a list of
    {"trap_state": ..., "persist_model": ...}, one per frame.  Every
    frame's apTrapState must exist (the nightly history step, makehist,
    makes them); a missing one is an error rather than a dark that is
    silently only partly corrected.
    """
    if persistmodelid is None or int(persistmodelid) <= 0:
        return None
    traps, missing = [], []
    for number in images:
        files, miss = ap3d._trap_files(load, persistmodelid, int(number), chip)
        if not files:
            return None  # no trap model for this chip
        traps.append(files)
        if miss is not None:
            missing.append(miss)
    if missing:
        mjds = sorted({int(load.cmjd(int(n))) for n in images})
        raise FileNotFoundError(
            f"{len(missing)} apTrapState files are missing for chip {chip} "
            f"(first: {missing[0]}).  Run makehist on {mjds} first, or build "
            "the dark without the persistence correction (persistmodelid=None).")
    return traps


def _add_provenance(header, darkid, load):
    """Add software and execution provenance to a FITS header."""
    provenance.add_provenance(
        header, "APMKDARK", {"DARKID": (int(darkid), "dark calibration ID")},
        version=load.apred, style="asctime")


def build_dark(ims, apred="daily", telescope="apo25m", psfid=None,
               clobber=False, unlock=False, verbose=False, nproc=None,
               persistmodelid=None):
    """Build an APOGEE superdark (apDark) from a set of raw dark exposures.

    This is the Python version of IDL ``mkdark.pro``.  ``makecal("dark",
    darkid, ...)`` and the command line ``makecal --dark <darkid>`` call it
    with the frames listed for that dark in the master calibration file.
    For each detector chip (a, b, c) it:

    1. Reads every raw dark ramp (apR, decompressing .apz if needed),
       applies the reference-pixel correction (``ap3d.reference_correct``)
       and subtracts read 1 from all later reads, so each ramp starts at
       zero counts.  With ``persistmodelid``, chips that have that
       trap-model apPersistModel first have each frame's persistence
       removed (its apTrapState, from makehist), as ap3d does for science
       frames.  Otherwise persistence from earlier exposures ends up in the
       dark and is subtracted from everything reduced with it.  The corrected ramps are kept in a disk-backed memmap
       under ``$APOGEE_LOCALDIR/<apred>/`` so that many long ramps do not
       have to fit in memory at once.
    2. Combines the ramps read by read with a median
       (:func:`combine_dark_ramps`) to get the mean dark current
       accumulated at each read, and a reduced chi-squared of the ramps
       about that median.
    3. Measures the dark rate of each pixel (counts/read between read 2
       and the last read) and flags saturated/nonfinite pixels, hot pixels
       (rate > 10 counts/read) and their neighbors in a bitmask.
    4. Median-filters the dark cube along the read axis (7 reads) and zeroes
       values below -10 counts.
    5. Writes the products and diagnostic plots.

    Nothing is built if all products already exist, unless ``clobber`` is
    set.  The build is protected by a lock file so two processes do not
    write the same dark at the same time.

    Parameters
    ----------
    ims : int or array-like of int
        Exposure numbers of the raw dark frames to combine (e.g.
        ``[40740001, 40740002, ...]``).  At least one is required, and all
        ramps must have the same number of reads.  The first number is
        used as the dark ID, so it names every output file.
    apred : str, optional
        Reduction version (e.g. ``"daily"``, ``"1.3"``).  Picks the redux
        directory the products are written to.  Default ``"daily"``.
    telescope : str, optional
        Telescope/instrument: ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.
        Picks the raw-data directory and the file prefix (``ap`` for APO,
        ``as`` for LCO).  Default ``"apo25m"``.
    psfid : int, optional
        PSF calibration ID.  When given, the fibers' thermal light is
        modeled with that apEPSF and subtracted from the dark
        (:func:`subtract_fiber_light`), as IDL ``mkdark`` does with
        ``psfid``.  Default None: off, as in production (``makecal``
        never passes it).
    clobber : bool, optional
        If True, delete and rebuild the products even if they all exist.
        Default False.
    unlock : bool, optional
        If True, remove an existing lock file before starting, e.g. one
        left behind by a job that crashed.  Use with care: if another
        process really is building this dark, both will write the same
        files.  Default False.
    verbose : bool, optional
        If True, print progress (each ramp as it is read, the time taken
        per chip, and whether the product already exists).
        Default False.
    nproc : int, optional
        Processes that read and reference-correct the ramps in parallel
        (step 1, about three-quarters of the run time).  Default: the CPUs
        available, at most 4 (each holds ~6 GB).  The result does not
        depend on it.
    persistmodelid : int, optional
        apPersistModel ID (the trap model).  Chips with a trap-format file
        of that ID get their frames' persistence removed; that needs the
        apTrapState of every frame (run makehist on the dark's nights
        first).  The dark's header gets PERSMOD.  Default None: no
        correction.

    Returns
    -------
    None
        The results are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``ims`` is empty or the ramps do not all have the same shape.
    FileNotFoundError
        If ``psfid`` is given and its apEPSF file is missing.

    Notes
    -----
    Files written to ``<redux>/<apred>/cal/<instrument>/dark/`` (e.g.
    ``cal/apogee-n/dark/``), with
    ``<id>`` the 8-digit dark ID and ``<p>`` the prefix (``ap`` or ``as``):

    ``<p>Dark-<chip>-<id>.fits``
        One per chip.  HDU0 is the raw-frame header with provenance cards
        added (APMKDARK, DARKID).  ``DARK`` is the median-combined dark
        cube, shape (nread, 2048, 2048), in counts relative to read 1.
        ``CHI-SQUARED`` has the same shape: the mean of
        (ramp - dark)**2 / variance over the input frames.  ``MASK`` is a
        2048x2048 uint8 bitmask: 1 = nonfinite rate (saturated or bad),
        2 = hot (rate > 10 counts/read), 4 = neighbor of a hot or bad pixel
        with rate > 2.5 counts/read.
    ``<p>Dark-<id>.tab``
        DARKLOG binary table, one row per chip: NUM, NFRAMES, NREADS,
        NSAT, NHOT, NHOTNEIGH, NBAD, MEDRATE, PSFID, NNEG.
    ``<p>DarkRate-<chip>-<id>.fits``
        Diagnostic 2048x2048 float32 image of the dark rate.  It is not
        part of the registered product and is deleted on every rebuild.
    ``plots/`` and ``html/``
        Per-chip dark and mask images and an updated summary web page.

    Examples
    --------
    >>> from apogee_drp.apred.cal.dark import build_dark
    >>> build_dark([40740001, 40740002, 40740003], apred="daily",   # doctest: +SKIP
    ...            telescope="apo25m", verbose=True)
    """
    # The exposures; the dark is named after the first
    images = np.atleast_1d(ims).astype(np.int64)
    if images.size == 0:
        raise ValueError("ims must contain at least one exposure number")

    darkid = int(images[0])
    load = apload.ApLoad(apred=apred, telescope=telescope)

    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(
            load, "dark", darkid, clobber=clobber,
            unlock=unlock, verbose=verbose) as (build, files):
        if not build:
            return

        # The product files: apDark-[abc]-<id> and the summary table
        output_files = files[:3]
        summary_file = files[3]
        darkdir = load.filename("Dark", num=darkid, directory=True)
        rate_files = [
            os.path.join(
                darkdir,
                f"{load.prefix}DarkRate-{chip}-{darkid:08d}.fits")
            for chip in CHIPS
        ]

        # DarkRate files are diagnostic files rather than registered product
        # components. Remove stale copies whenever the Dark is rebuilt.
        for filename in rate_files:
            path = Path(filename)
            if path.exists() or path.is_symlink():
                path.unlink()

        # One row per chip of the summary table (apDark-<id>.tab)
        dtype = np.dtype([
            ("NUM", np.int64),
            ("NFRAMES", np.int32),
            ("NREADS", np.int32),
            ("NSAT", np.int64),
            ("NHOT", np.int64),
            ("NHOTNEIGH", np.int64),
            ("NBAD", np.int64),
            ("MEDRATE", np.float64),
            ("PSFID", np.int64),
            ("NNEG", np.int64),
        ])
        darklog = np.zeros(len(CHIPS), dtype=dtype)

        plotdir = os.path.join(darkdir, "plots")
        os.makedirs(plotdir, exist_ok=True)

        # Scratch space for the memory-mapped ramp cubes
        temporary_root = Path(utils.localdir()) / apred
        temporary_root.mkdir(parents=True, exist_ok=True)

        for ichip, chip in enumerate(CHIPS):
            started = time.time()
            workdir = tempfile.mkdtemp(
                prefix=f"mkdark-{chip}-",
                dir=str(temporary_root))
            ramps = None

            try:
                # 1. Load and reference-correct the ramps of this chip
                traps = _trap_inputs(load, images, chip, persistmodelid)
                if verbose and traps is not None:
                    print(f"Removing trap-model persistence from the {chip} frames "
                          f"(apPersistModel {int(persistmodelid)})")
                ramps, header, read_masks = _load_ramps(
                    load, images, chip, workdir,
                    unlock=unlock, verbose=verbose, nproc=nproc, traps=traps)
                # (optional) The EPSF used to remove the fibers' light
                epsf = None
                if psfid is not None:
                    from ..psf import loadepsf
                    epsffile = load.filename("EPSF", num=int(psfid), chip=chip)
                    if not os.path.exists(epsffile):
                        raise FileNotFoundError(epsffile)
                    epsf = loadepsf(epsffile)
                try:
                    # 2. Combine them into the dark, chi2, mask and rate
                    dark, chi2, mask, rate, stats = combine_dark_ramps(
                        ramps, read_masks=read_masks, epsf=epsf)
                finally:
                    _close_memmap(ramps)
                    del ramps
                    ramps = None

                # 3. Write the apDark and apDarkRate files and the plots
                _add_provenance(header, darkid, load)
                header["PERSMOD"] = (
                    -1 if traps is None else int(persistmodelid),
                    "apPersistModel removed from frames (-1 none)")

                dm.write_files(DarkCal(dark=dark, chisq=chi2, mask=mask,
                                       header=header),
                               "Dark", output_files[ichip])
                # The rate image is the primary HDU, with no EXTNAME.
                rate_header = fits.Header()
                rate_header["EXTEND"] = True
                dm.write_files(DarkRate(rate=rate.astype(np.float32),
                                        header=rate_header),
                               "DarkRate", rate_files[ichip])

                plotbase = os.path.join(plotdir, os.path.splitext(
                    os.path.basename(output_files[ichip]))[0])
                darkplot(np.moveaxis(dark, 0, -1), mask, plotbase)

            finally:
                # Always remove this chip's scratch cube
                _close_memmap(ramps)
                try:
                    shutil.rmtree(workdir)
                except OSError as error:
                    warnings.warn(
                        f"Could not completely remove dark workspace "
                        f"{workdir}: {error}"
                    )

            darklog[ichip] = (darkid, stats["nframes"],
                              stats["nreads"], stats["nsat"], stats["nhot"],
                              stats["nhotneigh"], stats["nbad"], stats["medrate"],
                              0 if psfid is None else int(psfid),
                              stats["nneg"], )
            if verbose:
                elapsed = time.time() - started
                print(f"Done {chip} in {elapsed:.1f} seconds")

        # The summary table and the darks web page
        fits.BinTableHDU(darklog, name="DARKLOG").writeto(summary_file, overwrite=True)

        html_rows = []
        for ichip, row in enumerate(darklog):
            html_rows.append({
                "num": int(row["NUM"]),
                "chip": CHIPS[ichip],
                "nreads": int(row["NREADS"]),
                "nframes": int(row["NFRAMES"]),
                "medrate": float(row["MEDRATE"]),
                "nsat": int(row["NSAT"]),
                "nhot": int(row["NHOT"]),
                "nhotneigh": int(row["NHOTNEIGH"]),
                "nbad": int(row["NBAD"]),
                "nneg": int(row["NNEG"]),
            })

        darkhtml(darkdir, html_rows)




