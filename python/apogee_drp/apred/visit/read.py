"""Read the inputs of a visit reduction.

Everything ap1dvisit reads goes through this module:

========================  ====================================================
Function                  Reads
========================  ====================================================
:func:`load_plugmap`      Plate/configuration data (``platedata.getdata``)
:func:`read_relflux`      Relative fiber throughput from the apFlux file
:func:`check_files`       Checks input files exist and are for the right MJD
:func:`read_1d`           ap1D spectra of one exposure
:func:`attach_calibration`  Adds the apWave and apLSF solutions to a frame
:func:`read_cframe`       apCframe files of one exposure
:func:`read_plate`        apPlate files of the visit
:func:`sanitize_frame`    Zeros NaN pixels in freshly read spectra
========================  ====================================================

All frames are returned as :class:`~apogee_drp.apred.visit.models.VisitFrame`
with arrays in (fiber, pixel) order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from astropy.io import fits

from .io import read_cframes
from .models import ChipFrame, VisitFrame
from .visit import CHIPS, Visit


def _exposure_field(exposure: Any, name: str) -> Any:
    """Field ``name`` of a plan exposure entry, or None."""
    try:
        return exposure[name]
    except (KeyError, IndexError, TypeError, ValueError):
        return getattr(exposure, name, None)


def _hdu_by_name(hdul: fits.HDUList, name: str, fallback: int | None = None) -> Any:
    """Return the data of the HDU whose EXTNAME matches ``name`` (spaces and
    case ignored), else of HDU ``fallback``, else None.
    """
    wanted = name.replace(" ", "").upper()
    for hdu in hdul[1:]:
        extname = str(hdu.header.get("EXTNAME", "")).replace(" ", "").upper()
        if extname == wanted:
            return hdu.data
    if fallback is not None and fallback < len(hdul):
        return hdul[fallback].data
    return None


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


def _coefficients_by_fiber(frame: VisitFrame, nfiber: int = 300) -> None:
    """Files store wavelength/LSF coefficients [coef, fiber]; use [fiber, coef]."""
    for chip in frame:
        for name in ("wcoef", "lsfcoef"):
            value = getattr(chip, name, None)
            if value is None:
                continue
            value = np.asarray(value)
            if value.ndim == 2 and value.shape[1] == nfiber and value.shape[0] != nfiber:
                setattr(chip, name, value.T.copy())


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
    with fits.open(filename, memmap=False) as hdul:
        index = 2 if len(hdul) > 2 else 1
        return np.asarray(hdul[index].data, dtype=np.float32).squeeze()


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
def read_1d(visit: Visit, framenum: str) -> VisitFrame:
    """Read the ap1D spectra of one exposure.

    The spectra are read with :meth:`ApLoad.spectrum`.  If a chip has no
    wavelength coefficients, they are taken from the file's ``WAVEPARS``
    extension when present.

    Parameters
    ----------
    visit : Visit
    framenum : str
        Eight-digit frame number.

    Returns
    -------
    frame : VisitFrame
    """
    files = visit.oned_files(framenum)
    frame = VisitFrame.from_mapping(visit.load.spectrum(int(framenum)))
    for chip, filename in zip(frame, files):
        chip.filename = str(filename)
        if chip.wcoef is None and Path(filename).exists():
            with fits.open(filename, memmap=False) as hdul:
                wavepars = _hdu_by_name(hdul, "WAVEPARS")
            if wavepars is not None:
                chip.wcoef = _fiber_major(wavepars, chip.flux.shape[0], "ap1D WAVEPARS")
    return frame


def sanitize_frame(frame: VisitFrame, *, bad_error: float = 1e30) -> int:
    """Zero non-finite pixels of freshly read spectra and flag them.

    A pixel with non-finite flux or error, or error <= 0, gets flux 0, error
    ``bad_error`` and mask bit 1 (BADPIX).

    Parameters
    ----------
    frame : VisitFrame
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


def attach_calibration(frame: VisitFrame, visit: Visit, *, newwave: bool = False) -> VisitFrame:
    """Add the wavelength and LSF calibrations to an ap1D frame.

    For each chip this sets ``lsfcoef`` from the apLSF file, and
    ``wcoef``/``wavelength`` from the wavelength solution when the frame
    has none (or always with ``newwave``).  Missing sky and telluric arrays
    are set to neutral values (sky 0, telluric 1) so later steps can rely
    on them.

    Parameters
    ----------
    frame : VisitFrame
        Modified in place.
    visit : Visit
        Supplies :attr:`~Visit.wave_files`, :attr:`~Visit.lsf_files` and
        :attr:`~Visit.plate_dir`.
    newwave : bool, optional
        Replace the frame's own wavelength solution with the visit's.

    Returns
    -------
    frame : VisitFrame
        The same frame.

    Raises
    ------
    ValueError
        If an apLSF file has no 2-D coefficient array for the frame's
        fibers, or a calibration array does not match the frame shape.
    """
    wavefiles = visit.wave_files
    lsffiles = visit.lsf_files
    for index, chip in enumerate(frame):
        shape = chip.flux.shape
        nfiber = shape[0]
        with fits.open(lsffiles[index], memmap=False) as hdul:
            lsf_data = next(
                (hdu.data for hdu in hdul
                 if hdu.data is not None and np.asarray(hdu.data).ndim == 2
                 and nfiber in np.asarray(hdu.data).shape),
                None,
            )
            if lsf_data is None:
                raise ValueError(
                    f"no two-dimensional LSF coefficient array with {nfiber} fibers "
                    f"in {lsffiles[index]}")
            chip.lsfcoef = _fiber_major(lsf_data, nfiber, "LSF coefficients")
        if newwave or chip.wcoef is None or chip.wavelength is None:
            with fits.open(wavefiles[index], memmap=False) as hdul:
                if newwave or chip.wcoef is None:
                    chip.wcoef = _fiber_major(hdul[1].data, nfiber, "wave coefficients")
                if newwave or chip.wavelength is None:
                    chip.wavelength = _pixel_image(hdul[2].data, shape, "wavelength image")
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


def check_wavelengths(frame: VisitFrame) -> None:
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


def read_cframe(visit: Visit, framenum: str) -> VisitFrame:
    """Read the apCframe files of one exposure.

    Parameters
    ----------
    visit : Visit
    framenum : str
        Eight-digit frame number.

    Returns
    -------
    frame : VisitFrame
        With ``shift`` converted to a dict (see :func:`shift_from_table`).
    """
    files = visit.cframe_files(framenum)
    check_files(files, mjd=visit.mjd, kind="Cframe")
    frame = read_cframes(files)
    frame.shift = shift_from_table(frame.shift)
    return frame


def read_plate(visit: Visit) -> VisitFrame:
    """Read the apPlate files (a, b, c) of the visit.

    Parameters
    ----------
    visit : Visit

    Returns
    -------
    frame : VisitFrame
        Flux, error and mask, plus wavelength, sky, telluric and the
        coefficient arrays when the files have them.

    Raises
    ------
    ValueError
        If a chip lacks flux, error or mask.
    """
    files = visit.plate_files
    optional = {
        "wavelength": ("WAVELENGTH", 4, np.float64),
        "sky": ("SKYFLUX", 5, np.float32),
        "skyerr": ("SKYERROR", 6, np.float32),
        "telluric": ("TELLURIC", 7, np.float32),
        "telluricerr": ("TELLURICERROR", 8, np.float32),
        "wcoef": ("WAVECOEFFICIENTS", 9, np.float64),
        "lsfcoef": ("LSFCOEFFICIENTS", 10, np.float64),
    }
    chips = []
    for chip_name, filename in zip(CHIPS, files):
        with fits.open(filename, memmap=False) as hdul:
            flux = _hdu_by_name(hdul, "FLUX", 1)
            error = _hdu_by_name(hdul, "ERROR", 2)
            mask = _hdu_by_name(hdul, "MASK", 3)
            if flux is None or error is None or mask is None:
                raise ValueError(f"plate chip {chip_name} lacks flux/error/mask")
            values: dict[str, Any] = {
                "filename": str(filename),
                "header": hdul[0].header.copy(),
                "flux": np.asarray(flux, dtype=np.float32).copy(),
                "err": np.asarray(error, dtype=np.float32).copy(),
                "mask": np.asarray(mask, dtype=np.int16).copy(),
            }
            for name, (extname, fallback, dtype) in optional.items():
                value = _hdu_by_name(hdul, extname, fallback)
                if value is not None:
                    values[name] = np.asarray(value, dtype=dtype).copy()
        chips.append(ChipFrame(**values))
    frame = VisitFrame(*chips)
    _coefficients_by_fiber(frame)
    frame.validate()
    return frame
