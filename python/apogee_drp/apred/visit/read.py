"""Read the inputs of a visit reduction.

Everything ap1dvisit reads goes through this module:

========================  ====================================================
Function                  Reads
========================  ====================================================
:func:`load_plugmap`      Plate/configuration data (``platedata.getdata``)
:func:`read_relflux`      Relative fiber throughput from the apFlux file
:func:`check_files`       Checks input files exist and are for the right MJD
:func:`read_1d`           ap1D spectra of one exposure
:func:`attach_calibration`  Adds the apLSF solution (and with newwave the apWave) to a frame
:func:`read_cframe`       apCframe files of one exposure
:func:`read_plate`        apPlate files of the visit
:func:`sanitize_frame`    Zeros NaN pixels in freshly read spectra
========================  ====================================================

Files are read with :func:`apogee_drp.datamodel.read_files` from their
layouts in :mod:`apogee_drp.datamodel.layouts`.  Frames are returned as
:class:`~apogee_drp.datamodel.frame.Frame` with arrays in (fiber, pixel)
order and coefficients in (fiber, coefficient) order.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from astropy.io import fits

from ... import datamodel as dm
from ...datamodel.frame import Frame
from .visit import Visit


def _exposure_field(exposure: Any, name: str) -> Any:
    """Field ``name`` of a plan exposure entry, or None."""
    try:
        return exposure[name]
    except (KeyError, IndexError, TypeError, ValueError):
        return getattr(exposure, name, None)


def _fiber_major(data: Any, nfiber: int, name: str) -> np.ndarray:
    """Return a two-dimensional calibration array with fibers in rows."""
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got {array.shape}")
    if array.shape[0] == nfiber:
        return array.copy()
    if array.shape[1] == nfiber:
        return array.T.copy()
    raise ValueError(f"{name} has no {nfiber}-fiber axis: {array.shape}")


def _pixel_image(data: Any, shape: tuple, name: str) -> np.ndarray:
    """Return a calibration image in (fiber, pixel) orientation."""
    array = np.asarray(data, dtype=np.float64)
    if array.shape == shape:
        return array.copy()
    if array.T.shape == shape:
        return array.T.copy()
    raise ValueError(f"{name} shape {array.shape} does not match frame {shape}")


def _file_key(path: Any) -> tuple:
    """Cache key of a file: its name, size and modification time, so a
    file rewritten in the same process is read again."""
    stat = os.stat(path)
    return (str(path), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=12)
def _lsf_coefficients(key: tuple) -> np.ndarray:
    """LSF coefficients (nfiber, ncoef) of an apLSF file (see :func:`_file_key`)."""
    return dm.read_files("LSF", key[0]).lsfcoef


@functools.lru_cache(maxsize=12)
def _wave_solution(key: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (nfiber, ncoef) and wavelength image of an apWave file."""
    wave = dm.read_files("Wave", key[0])
    return wave.wcoef, wave.wavelength


# ----------------------------------------------------------------------
# Plate data and calibration inputs
# ----------------------------------------------------------------------
def load_plugmap(visit: Visit, *, mapper_data: Any = None) -> dict | None:
    """Load the plate or FPS-configuration data of the visit.

    Calls :func:`apogee_drp.utils.platedata.getdata` for the plan's plugmap,
    with the single-fiber or twilight options when the plate type needs
    them, and sets the plugmap's ``mjd`` to the visit MJD.

    Parameters
    ----------
    visit : Visit
    mapper_data : str, optional
        Directory of the plate mapper files (plate era).

    Returns
    -------
    plugmap : dict or None
        ``platedata`` dictionary (``fiberdata`` is a structured array with
        one row per fiber), or None for calibration (``cal``) plans, which
        have no plate data.
    """
    if visit.platetype == "cal":
        return None
    from ...utils import platedata

    plan = visit.plan
    kwargs: dict[str, Any] = {
        "plugid": plan.get("plugmap"),
        "mapper_data": mapper_data,
        "fixfiberid": plan.get("fixfiberid", False),
        "badfiberid": plan.get("badfiberid"),
    }
    if visit.single:
        exposure0 = visit.exposures[0]
        kwargs.update(obj1m=_exposure_field(exposure0, "singlename"),
                      starfiber=_exposure_field(exposure0, "single"))
    elif visit.platetype == "twilight":
        kwargs["twilight"] = True
    plugmap = platedata.getdata(visit.plateid, visit.mjd, visit.apred,
                                visit.telescope, **kwargs)
    plugmap["mjd"] = int(visit.mjd)
    return plugmap


def read_relflux(visit: Visit, plugmap: Any) -> np.ndarray:
    """Relative fiber throughputs from the visit's apFlux file.

    Parameters
    ----------
    visit : Visit
    plugmap : dict or None
        Plate data; with no plate data (``cal`` plans) no apFlux is read.

    Returns
    -------
    relflux : ndarray of float32, shape (300,)
        Throughput of each detector row relative to the median fiber, or
        ones if the visit has no apFlux (``fluxid`` 0).
    """
    filename = visit.flux_file
    if plugmap is None or filename is None:
        return np.ones(300, dtype=np.float32)
    return np.asarray(dm.read_files("Flux", filename).throughput,
                      dtype=np.float32).squeeze()


def check_files(files: Sequence[str], *, mjd: int, kind: str) -> None:
    """Check that input files exist and were made for this MJD.

    Parameters
    ----------
    files : sequence of str
        Files to check.
    mjd : int
        Expected MJD.  A file whose primary header has ``MJD5`` (or ``MJD``)
        different from it is rejected; files without either keyword pass.
    kind : str
        Product name for the error messages (e.g. ``"Wave"``).

    Raises
    ------
    FileNotFoundError
        If any file is missing.
    ValueError
        If a file is for another MJD.
    """
    missing = [str(path) for path in files if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {kind} file(s): " + ", ".join(missing))
    for path in files:
        with fits.open(path, memmap=False) as hdul:
            header = hdul[0].header
            file_mjd = header.get("MJD5", header.get("MJD"))
            if file_mjd is not None and int(float(file_mjd)) != int(mjd):
                raise ValueError(f"{kind} file {path} has MJD {file_mjd}, expected {mjd}")


# ----------------------------------------------------------------------
# Spectra
# ----------------------------------------------------------------------
def read_1d(visit: Visit, framenum: str) -> Frame:
    """Read the ap1D spectra of one exposure.

    Parameters
    ----------
    visit : Visit
    framenum : str
        Eight-digit frame number.

    Returns
    -------
    frame : Frame
        Flux, error and mask, and the wavelengths and wavelength
        coefficients (``WAVEPARS``) when the files have them.
    """
    return dm.read_files("1D", visit.oned_files(framenum))


def sanitize_frame(frame: Frame, *, bad_error: float = 1e30) -> int:
    """Zero non-finite pixels of freshly read spectra and flag them.

    A pixel with non-finite flux or error, or error <= 0, gets flux 0, error
    ``bad_error`` and mask bit 1 (BADPIX).

    Parameters
    ----------
    frame : Frame
        Modified in place.
    bad_error : float, optional
        Error given to bad pixels.

    Returns
    -------
    nbad : int
        Number of pixels fixed, over all chips.
    """
    nbad = 0
    for chip in frame:
        bad = ~np.isfinite(chip.flux) | ~np.isfinite(chip.err) | (chip.err <= 0)
        count = int(np.count_nonzero(bad))
        if count:
            chip.flux[bad] = 0.0
            chip.err[bad] = bad_error
            chip.mask[bad] |= 1
            nbad += count
    return nbad


def attach_calibration(frame: Frame, visit: Visit, *, newwave: bool = False) -> Frame:
    """Add the wavelength and LSF calibrations to an ap1D frame.

    For each chip this sets ``lsfcoef`` from the apLSF file.  The
    wavelengths are the ap1D's own (written by the calib1d step, with the
    FPI or sky shift); only ``newwave`` replaces them with the visit's
    wavelength solution.  A frame without wavelengths is an error: they
    are no longer filled in silently from the unshifted solution, and the
    visit is reduced from its other exposures.  Missing sky and telluric arrays
    are set to neutral values (sky 0, telluric 1) so later steps can rely
    on them.

    Parameters
    ----------
    frame : Frame
        Modified in place.
    visit : Visit
        Supplies :attr:`~Visit.wave_files`, :attr:`~Visit.lsf_files` and
        :attr:`~Visit.plate_dir`.
    newwave : bool, optional
        Replace the frame's own wavelength solution with the visit's.

    Returns
    -------
    frame : Frame
        The same frame.

    Raises
    ------
    ValueError
        If the frame has no wavelengths (and not ``newwave``), an apLSF or
        apWave file lacks its coefficients, or a calibration array does not
        match the frame shape.
    """
    wavefiles = visit.wave_files
    lsffiles = visit.lsf_files
    for index, chip in enumerate(frame):
        shape = chip.flux.shape
        nfiber = shape[0]
        chip.lsfcoef = _fiber_major(_lsf_coefficients(_file_key(lsffiles[index])),
                                    nfiber, "LSF coefficients")
        if newwave:
            wcoef, wavelength = _wave_solution(_file_key(wavefiles[index]))
            chip.wcoef = _fiber_major(wcoef, nfiber, "wave coefficients")
            chip.wavelength = _pixel_image(wavelength, shape, "wavelength image")
        elif chip.wcoef is None or chip.wavelength is None:
            raise ValueError("ap1D chip %d has no wavelengths (not calibrated by calib1d)" % index)
        chip.lsffile = str(lsffiles[index])
        chip.wavefile = str(wavefiles[index])
        chip.wave_dir = str(visit.plate_dir)
        if chip.sky is None:
            chip.sky = np.zeros(shape, dtype=np.float32)
        if chip.skyerr is None:
            chip.skyerr = np.zeros(shape, dtype=np.float32)
        if chip.telluric is None:
            chip.telluric = np.ones(shape, dtype=np.float32)
        if chip.telluricerr is None:
            chip.telluricerr = np.zeros(shape, dtype=np.float32)
    return frame


def check_wavelengths(frame: Frame) -> None:
    """Check each chip has a wavelength image and per-fiber coefficients.

    Raises
    ------
    ValueError
        If ``wavelength`` does not match the flux shape, or ``wcoef`` does
        not have one row per fiber.
    """
    for chip in frame:
        wavelength = np.asarray(chip.wavelength)
        wcoef = np.asarray(chip.wcoef)
        if wavelength.shape != chip.flux.shape:
            raise ValueError("ap1D wavelength array must match [fiber,pixel] flux shape")
        if wcoef.ndim != 2 or wcoef.shape[0] != chip.flux.shape[0]:
            raise ValueError("ap1D wavelength coefficients must have one row per fiber")


def shift_from_table(table: Any) -> dict:
    """Convert the SHIFT table of an apCframe to the ``frame.shift`` dict.

    Parameters
    ----------
    table : astropy.table.Table or None
        One-row table with TYPE, SHIFTFIT, SHIFTERR, CHIPSHIFT, CHIPFIT.

    Returns
    -------
    shift : dict
        Lower-case keys; ``chipshift`` as (3, 2).  Empty if the table is
        empty or missing.
    """
    if table is None or len(table) == 0:
        return {}
    out = {str(name).lower(): np.asarray(table[name][0]) for name in table.colnames}
    if "type" in out:
        out["type"] = str(out["type"])
    if "chipshift" in out and out["chipshift"].shape == (2, 3):
        out["chipshift"] = out["chipshift"].T
    return out


def read_cframe(visit: Visit, framenum: str) -> Frame:
    """Read the apCframe files of one exposure.

    Parameters
    ----------
    visit : Visit
    framenum : str
        Eight-digit frame number.

    Returns
    -------
    frame : Frame
        With ``shift`` converted to a dict (see :func:`shift_from_table`),
        ``tellstar`` the telluric-star table, and ``metadata["plugmap"]``
        = {"fiberdata": PLUGMAP table, "metadata": PLUGMAP HEADER table}
        (lower-case columns).  Each chip keeps the file's tables in
        ``extra``.
    """
    files = visit.cframe_files(framenum)
    check_files(files, mjd=visit.mjd, kind="Cframe")
    frame = dm.read_files("Cframe", files)
    frame.shift = shift_from_table(frame.table("shift"))
    frame.tellstar = frame.table("tellstar")
    frame.metadata["plugmap"] = {"fiberdata": frame.table("plugmap"),
                                 "metadata": frame.table("plugmap_header")}
    return frame


def read_plate(visit: Visit) -> Frame:
    """Read the apPlate files (a, b, c) of the visit.

    Parameters
    ----------
    visit : Visit

    Returns
    -------
    frame : Frame
        All the apPlate HDUs (see the ``"Plate"`` layout); the tables
        are in each chip's ``extra``.

    Raises
    ------
    ValueError
        If a file lacks a required HDU.
    """
    frame = dm.read_files("Plate", visit.plate_files)
    frame.validate()
    return frame
