"""Python driver for APOGEE visit-level reduction.

This module follows the control flow in ``ap1dvisit.pro`` and dispatches to the
native Python shift, sky, telluric, combination, flux, and output routines.
``VisitBackend`` remains temporarily as an I/O compatibility boundary while
the visit code migrates to the canonical frame models in :mod:`.models`.

The important array convention is the native Python convention used elsewhere
in ``apogee_drp``: spectra have shape ``(nfiber, npix)``.  A backend wrapping
IDL must transpose the legacy ``(npix, nfiber)`` representation at its boundary.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Protocol, Sequence
import numpy as np
from dlnpyutils import utils as dln

__all__ = [
    "CHIPS",
    "FrameFailure",
    "PlanFailure",
    "ShiftRecord",
    "VisitBackend",
    "VisitResult",
    "ap1dvisit",
    "sanitize_frame",
    "select_visit_objects",
]

CHIPS = ("a", "b", "c")
ALLOWED_PLATE_TYPES = {"normal", "twilight", "sky", "single", "cal"}
# Plate types that ap1dvisit.pro reduces past the dither shift
FULL_REDUCTION_TYPES = {"normal", "single", "twilight"}

@dataclass
class VisitContext:
    """Everything the per-plate visit reduction needs once the plan is loaded.

    Built by the driver from the apPlan file: the plan itself, the plugmap
    and its fiber table, the indices of the science fibers, the wavelength
    and LSF calibration files for the three chips, and the output
    directories and run flags.
    """
    plan: MutableMapping[str, Any]
    plugmap: Any
    fiberdata: Any
    science: np.ndarray
    wavefiles: Sequence[str]
    lsffiles: Sequence[str]
    plate_dir: str
    plots_dir: str
    force: bool
    test: bool
    tellstars: list = field(default_factory=list)
    # Dither state carried between exposures, as in ap1dvisit.pro: the
    # reference frame is the uncalibrated (pre-sky) frame of the last
    # exposure seen while the plan was still "not dithered".
    nodither: bool = True
    reference_frame: Any = None
    reference_command: float | None = None


class PlanFailure(RuntimeError):
    """Raised when a whole visit plan cannot be reduced.

    For example: too few good exposures (fewer than 2 for a dithered
    visit) or no dither pairs could be formed.
    """


class FrameFailure(RuntimeError):
    """Raised when one exposure of a visit cannot be reduced.

    :func:`ap1dvisit` records it and carries on with the other exposures
    unless ``halt=True``.
    """


@dataclass
class ShiftRecord:
    """Dither shift and quality of one exposure (IDL ``shiftstr``).

    One per exposure of a visit, used to pair and combine the dithers.

    Attributes
    ----------
    index : int
        Position of the exposure in the plan (0-based).  -1 if unset.
    framenum : str
        Exposure number as an 8-digit string.
    shift : float
        Measured dither shift in pixels relative to the reference
        (first) exposure (header DITHSH).  999999 if unset.
    shifterr : float
        Its uncertainty (EDITHSH).  999999 if unset.
    shiftfit : ndarray, shape (2,)
        Shift at the detector center and its slope with fiber.
    chipshift : ndarray, shape (3, 2)
        Shift and error measured on each chip.
    chipfit : ndarray, shape (4,)
        Fit of the shift across chips.
    pixshift : float
        Median wavelength shift from the sky lines (MEDWSH), in pixels.
    sn : float
        Ranking statistic: median S/N of the brightest star for "single"
        plates, otherwise the median zeropoint, H + 2.5 log10(flux), of
        the science fibers.  -1 if it could not be computed.
    """

    index: int = -1
    framenum: str = ""
    shift: float = 999999.0
    shifterr: float = 999999.0
    shiftfit: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float32)
    )
    chipshift: np.ndarray = field(
        default_factory=lambda: np.zeros((3, 2), dtype=np.float32)
    )
    chipfit: np.ndarray = field(
        default_factory=lambda: np.zeros(4, dtype=np.float32)
    )
    pixshift: float = 0.0
    sn: float = -1.0


@dataclass
class VisitResult:
    """What :func:`ap1dvisit` did with one plan file.

    Attributes
    ----------
    planfile : str
        The apPlan file.
    plate_file : str or None
        The apPlate file (combined visit spectra) of the plan.
    visit_summary_file : str or None
        The apVisitSum file, if written.
    processed_frames : int
        Exposures that were fully reduced.
    failed_frames : int
        Exposures that failed.
    skipped_plate_reduction : bool
        True if the apPlate file already existed and was reused (no
        ``clobber``).
    errors : list of str
        One message per failed exposure.
    """

    planfile: str
    plate_file: str | None = None
    visit_summary_file: str | None = None
    processed_frames: int = 0
    failed_frames: int = 0
    skipped_plate_reduction: bool = False
    errors: list[str] = field(default_factory=list)


class VisitBackend(Protocol):
    """Interface that :func:`ap1dvisit` uses for all I/O and processing steps.

    :func:`ap1dvisit` only controls the order of the steps; everything
    that reads or writes files, or does the numerical work, goes through
    a backend.  This keeps the control flow testable with a fake backend.
    The production backend is
    :class:`~apogee_drp.apred.visit.apload_backend.ApLoadVisitBackend`
    (file access through ``ApLoad``, numerical steps from
    :class:`~apogee_drp.apred.visit.backend.NativeVisitBackendMixin`).

    The methods fall in these groups:

    - Plan, paths and calibrations: ``load_plan``, ``directories``,
      ``filename``, ``load_plugmap``, ``calibration_files``,
      ``read_relflux``, ``frame_number``, ``one_d_files``,
      ``cframe_files``, ``validate_files``.
    - Frames and headers: ``load_frame``, ``prepare_frame`` (attach
      wavelengths, LSF and plugmap), ``header_value``, ``add_header``,
      ``add_history``, ``chip_pixel_arrays``, ``chip_arrays``.
    - Per-exposure steps: ``dither_shift``, ``wavelength_calibrate``,
      ``sky_subtract``, ``telluric_correct``, ``write_cframes``,
      ``shift_result``.
    - Visit steps: ``combine_dithers``, ``flux_calibrate``,
      ``write_visit_products``, ``plate_file``.
    - Summary: ``visit_summary_file``, ``build_visit_rows``,
      ``write_visit_summary``, ``ingest_visits`` (database),
      ``write_tellstar_summary``, ``fiber_data``, ``set_plugmap_mjd``.

    Plan metadata are plain dicts.  Frames and plugmaps are whatever the
    backend uses (dicts, astropy Tables or
    :class:`~apogee_drp.apred.visit.models.VisitFrame`).  Spectra are
    (nfiber, npix).
    """

    # Plan, paths, calibrations, and plug maps.
    def load_plan(self, planfile: str, *, verbose: bool) -> MutableMapping[str, Any]:
        """Read an apPlan file and return it as a mutable mapping."""
    def directories(self, plan: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return the site directory layout (telescope, instrument, prefix,
        visit directory) for a plan.
        """
    def filename(self, kind: str, **kwargs: Any) -> str | Sequence[str]:
        """Return the path of a product of type ``kind`` (an apload file type)
        for the given keywords.
        """
    def load_plugmap(
        self,
        plan: Mapping[str, Any],
        *,
        mapper_data: Any = None,
    ) -> Any:
        """Load the plugmap (plate/fiber design and target data) for the plan's
        first exposure.
        """
    def make_lsf(self, lsfid: Any) -> None:
        """Make the LSF calibration ``lsfid`` if it does not exist yet."""
    def calibration_files(
        self, plan: Mapping[str, Any], chips: Sequence[str]
    ) -> tuple[Sequence[str], Sequence[str]]:
        """Return the (wavelength, LSF) calibration files for the requested
        chips.
        """
    def read_relflux(self, filename: str) -> np.ndarray:
        """Read the per-fiber relative flux (fiber throughput) array from an
        apFlux file.
        """

    # Frame I/O and numerical reduction stages.
    def frame_number(self, exposure: Any, plan: Mapping[str, Any]) -> str:
        """Return the 8-digit frame number of one plan exposure as a string."""
    def one_d_files(
        self, plan: Mapping[str, Any], framenum: str, chips: Sequence[str]
    ) -> Sequence[str]:
        """Return the ap1D files of one exposure for the requested chips."""
    def cframe_files(
        self, plan: Mapping[str, Any], framenum: str, chips: Sequence[str]
    ) -> Sequence[str]:
        """Return the apCframe files of one exposure for the requested chips.
        """
    def validate_files(
        self, files: Sequence[str], *, mjd: int, kind: str
    ) -> None:
        """Check that the files exist and belong to MJD ``mjd``; raise
        otherwise.
        """
    def load_frame(self, files: Sequence[str], *, kind: str) -> Any:
        """Load a three-chip frame (``kind`` is "1D", "cframe" or "plate")."""
    def prepare_frame(
        self,
        frame: Any,
        *,
        plan: Mapping[str, Any],
        wavefiles: Sequence[str],
        lsffiles: Sequence[str],
        plate_dir: str,
        newwave: bool,
    ) -> Any:
        """Attach the wavelength solution and LSF coefficients to a freshly
        loaded ap1D frame.
        """
    def header_value(
        self, frame: Any, keyword: str, default: Any = None, chip: int = 0
    ) -> Any:
        """Return a primary-header keyword of chip ``chip`` of a frame, or
        ``default``.
        """
    def add_header(
        self,
        frame: Any,
        keyword: str,
        value: Any,
        comment: str | None = None,
    ) -> None:
        """Set a header keyword (with optional comment) on all three chips."""
    def add_history(self, frame: Any, text: str) -> None:
        """Append a HISTORY line to all three chip headers."""
    def dither_shift(
        self,
        reference: Any,
        frame: Any,
        *,
        plugmap: Any,
        plan: Mapping[str, Any],
        plotfile: str,
        nofit: bool,
    ) -> Any:
        """Measure the dither shift of ``frame`` relative to ``reference`` (IDL
        APDITHERSHIFT).
        """
    def wavelength_calibrate(
        self,
        frame: Any,
        *,
        plugmap: Any,
        plan: Mapping[str, Any],
        plotfile: str,
        dithonly: bool,
    ) -> Any:
        """Refine the frame's wavelength solution from its sky lines (IDL
        APSKYWAVECAL / skycal).
        """
    def sky_subtract(
        self, frame: Any, *, plugmap: Any, force: bool
    ) -> Any:
        """Subtract the sky from the frame (IDL APSKYSUB)."""
    def telluric_correct(
        self,
        frame: Any,
        *,
        plugmap: Any,
        plan: Mapping[str, Any],
        plots_dir: str,
        test: bool,
        force: bool,
    ) -> tuple[Any, Any]:
        """Fit and divide out the telluric absorption (IDL APTELLURIC); returns
        (frame, telluric-star info).
        """
    def write_cframes(
        self, frame: Any, plugmap: Any, files: Sequence[str]
    ) -> None:
        """Write the frame as three apCframe files."""
    def shift_result(self, frame: Any) -> Mapping[str, Any]:
        """Return the dither-shift result stored on a frame as a mapping."""
    def chip_pixel_arrays(
        self, frame: Any, chip: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (flux, error, mask) arrays of one chip."""
    def chip_arrays(self, frame: Any, chip: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (flux, error) arrays of one chip."""
    def combine_dithers(
        self,
        frames: Sequence[Any],
        shifts: Sequence[ShiftRecord],
        *,
        plugmap: Any,
        nodither: bool,
    ) -> tuple[Any, Any]:
        """Combine the dithered frames into one plate frame (IDL APDITHERCOMB);
        returns (frame, pairs).
        """
    def flux_calibrate(self, frame: Any, *, plugmap: Any) -> Any:
        """Apply the relative flux calibration from the telluric stars (IDL
        AP1DFLUXING).
        """
    def write_visit_products(
        self,
        frame: Any,
        *,
        plan: Mapping[str, Any],
        plugmap: Any,
        shifts: Sequence[ShiftRecord],
        pairs: Any,
        survey: str,
        relflux: np.ndarray,
    ) -> str:
        """Write the apPlate files and per-star apVisit files; returns the
        plate file name.
        """

    # Summary/RV metadata.  RV measurement itself is performed downstream,
    # matching the current IDL routine, which only assembles visit metadata.
    def plate_file(self, plan: Mapping[str, Any]) -> str:
        """Return the path of the apPlate file of the plan."""
    def visit_summary_file(self, plan: Mapping[str, Any], plugmap: Any) -> str:
        """Return the path of the apVisitSum file of the plan."""
    def build_visit_rows(
        self,
        *,
        plan: Mapping[str, Any],
        plugmap: Any,
        object_indices: np.ndarray,
        survey: str,
        nframes: int,
        relflux: np.ndarray,
    ) -> Any:
        """Build the apVisitSum rows (one per science fiber) for the plan."""
    def write_visit_summary(
        self,
        filename: str,
        rows: Any,
        *,
        plan: Mapping[str, Any],
        source_frame: Any,
    ) -> None:
        """Write the apVisitSum file."""
    def ingest_visits(self, rows: Any) -> None:
        """Load the apVisitSum rows into the database (IDL DBINGEST_VISIT),
        when enabled.
        """

    # Small compatibility hooks for heterogeneous legacy containers.
    def fiber_data(self, plugmap: Any) -> Any:
        """Return the fiber table of a plugmap."""
    def set_plugmap_mjd(self, plugmap: Any, mjd: int) -> None:
        """Set the MJD recorded in the plugmap."""
    def write_tellstar_summary(
        self, plan: Mapping[str, Any], tellstars: Sequence[Any]
    ) -> None:
        """Write the apTellstar summary of the telluric-star fits."""


def _value(row: Any, name: str, default: Any = None) -> Any:
    """Get a field from a mapping, structured row, or attribute object."""

    if isinstance(row, Mapping):
        return row.get(name, default)
    try:
        return row[name]
    except (IndexError, KeyError, TypeError, ValueError):
        return getattr(row, name, default)


def _column(rows: Any, name: str, default: Any = None) -> np.ndarray:
    """Return a field from an Astropy table, structured array, or row list."""

    try:
        return np.asarray(rows[name])
    except (IndexError, KeyError, TypeError, ValueError):
        return np.asarray([_value(row, name, default) for row in rows])


def _string_column(rows: Any, name: str, default: str = "") -> np.ndarray:
    """Return a plugmap column as stripped strings (``default`` where missing).
    """
    values = _column(rows, name, default)
    return np.char.strip(values.astype(str))


def select_visit_objects(fiberdata: Any, *, fps: bool) -> np.ndarray:
    """Pick the fibers that get an apVisit file and a visit database row.

    Same selection as the ``objind=where(...)`` block of IDL
    ``ap1dvisit.pro``: fibers on the APOGEE spectrograph
    (spectrographid = 2), with holetype OBJECT, objtype STAR or HOT_STD,
    and a 2MASS-style ID that is not ``"2MNone"``.  For FPS data the fiber
    must also be assigned, on target and valid.

    Parameters
    ----------
    fiberdata : structured array or Table
        Fiber table of the plugmap (``fiberdata`` of the plugmap), with
        spectrographid, holetype, objtype, tmass_style and, for FPS,
        assigned, on_target and valid columns.
    fps : bool, keyword-only
        True for FPS-era data (MJD >= 59556).

    Returns
    -------
    indices : ndarray of int
        Row indices into ``fiberdata`` of the selected fibers.
    """

    spectrograph = _column(fiberdata, "spectrographid", 0).astype(int)
    holetype = _string_column(fiberdata, "holetype")
    objtype = _string_column(fiberdata, "objtype")
    apogee_id = _string_column(fiberdata, "tmass_style")

    keep = (
        (spectrograph == 2)
        & (holetype == "OBJECT")
        & np.isin(objtype, ("STAR", "HOT_STD"))
        & (objtype != "SKY")
        & (objtype != "none")
        & (apogee_id != "2MNone")
    )
    if fps:
        keep &= (
            (_column(fiberdata, "assigned", 0).astype(int) == 1)
            & (_column(fiberdata, "on_target", 0).astype(int) == 1)
            & (_column(fiberdata, "valid", 0).astype(int) == 1)
        )
    return np.flatnonzero(keep)


def sanitize_frame(
    frame: Any,
    *,
    chip_arrays: Any,
    bad_error: float = 1.0e30,
) -> int:
    """Mark bad pixels of a frame: nonfinite flux or error, or error <= 0.

    Those pixels get flux 0, error ``bad_error`` and mask bit 1 (BADPIX).
    The arrays are changed in place.

    Parameters
    ----------
    frame : object
        The frame, in whatever form ``chip_arrays`` accepts.
    chip_arrays : callable, keyword-only
        ``chip_arrays(frame, chip) -> (flux, error, mask)`` for chip 0, 1,
        2; the arrays must be writable views into the frame.
    bad_error : float, optional, keyword-only
        Error given to bad pixels.  Default 1e30.

    Returns
    -------
    nbad : int
        Number of pixels marked, summed over the chips.
    """

    nbad = 0
    for chip in range(3):
        flux, error, mask = chip_arrays(frame, chip)
        bad = ~np.isfinite(flux) | ~np.isfinite(error) | (error <= 0)
        count = int(np.count_nonzero(bad))
        if count:
            flux[bad] = 0.0
            error[bad] = bad_error
            mask[bad] |= 1
            nbad += count
    return nbad


def _science_indices(fiberdata: Any, *, single: bool) -> np.ndarray:
    """Indices of the science fibers of the APOGEE spectrograph, as AP1DVISIT
    selects them.

    Non-sky fibers on spectrograph 2; for normal plates also brighter than
    H=7.5 is excluded and fiber 195 (a known bad fiber) is dropped.
    """
    objtype = _string_column(fiberdata, "objtype")
    spectrograph = _column(fiberdata, "spectrographid", 0).astype(int)
    keep = (objtype != "SKY") & (spectrograph == 2)
    if not single:
        mag = np.asarray([np.asarray(x)[1] for x in _column(fiberdata, "mag")])
        fiberid = _column(fiberdata, "fiberid", 0).astype(int)
        keep &= (mag > 7.5) & (fiberid != 195)
    return np.flatnonzero(keep)


def _frame_score(
    backend: VisitBackend,
    frame: Any,
    fiberdata: Any,
    objects: np.ndarray,
    *,
    single: bool,
) -> float:
    """Return the IDL sorting statistic (S/N for single, zeropoint otherwise)."""

    if objects.size == 0:
        return -1.0
    hmags = np.asarray(
        [float(np.asarray(_value(fiberdata[i], "mag"))[1]) for i in objects]
    )
    fiberids = np.asarray(
        [int(_value(fiberdata[i], "fiberid")) for i in objects]
    )
    flux, error = backend.chip_arrays(frame, 1)
    locations = 300 - fiberids
    if single:
        location = locations[np.argmin(hmags)]
        ratio = np.divide(
            flux[location],
            error[location],
            out=np.full_like(flux[location], np.nan, dtype=float),
            where=error[location] > 0,
        )
        return float(np.nanmedian(ratio))

    medflux = np.nanmedian(flux[locations], axis=1)
    valid = np.isfinite(medflux) & (medflux > 0)
    if not np.any(valid):
        return -1.0
    return float(np.nanmedian(hmags[valid] + 2.5 * np.log10(medflux[valid])))


def _shift_record(
    backend: VisitBackend,
    frame: Any,
    index: int,
    framenum: str,
    score: float,
) -> ShiftRecord:
    """Collect one frame's dither-shift measurement into a
    :class:`ShiftRecord`.
    """
    result = backend.shift_result(frame)
    shiftfit = np.asarray(result.get("shiftfit", (0.0, 0.0)), dtype=np.float32)
    return ShiftRecord(
        index=index,
        framenum=str(framenum),
        shift=float(backend.header_value(frame, "DITHSH", shiftfit[0])),
        shifterr=float(backend.header_value(frame, "EDITHSH", 0.0)),
        shiftfit=shiftfit,
        chipshift=np.asarray(
            result.get("chipshift", np.zeros((3, 2))), dtype=np.float32
        ),
        chipfit=np.asarray(result.get("chipfit", np.zeros(4)), dtype=np.float32),
        pixshift=float(backend.header_value(frame, "MEDWSH", 0.0)),
        sn=score,
    )



def _set_shift(frame: Any, shiftout: Mapping[str, Any]) -> None:
    """Attach the APDITHERSHIFT result as the one-row SHIFT table."""
    from astropy.table import Table
    table = Table()
    table["TYPE"] = [str(shiftout.get("type", "xcorr"))]
    table["SHIFTFIT"] = [np.asarray(shiftout["shiftfit"], dtype=np.float32)]
    table["SHIFTERR"] = [np.float32(shiftout.get("shifterr", 0.0))]
    # IDL fltarr(3,2) is written with dim (3,2), i.e. numpy shape (2,3)
    table["CHIPSHIFT"] = [np.asarray(shiftout["chipshift"], dtype=np.float32).reshape(3, 2).T]
    table["CHIPFIT"] = [np.asarray(shiftout["chipfit"], dtype=np.float32)]
    if hasattr(frame, "shift"):
        frame.shift = table
    else:
        frame["shift"] = table


def calibrate_exposure(
    exposure: dict,
    backend: VisitBackend,
    context: VisitContext,
    clobber: bool = False,
    verbose: bool = False,
    newwave: bool = False,
    dithonly: bool = False,
    logger: logging.Logger | None = None,
    index: int = 0,
) -> None:
    """Calibrate one exposure of a visit and write its apCframe files.

    The per-exposure part of IDL ``ap1dvisit.pro``.  Nothing is done if
    all apCframe files exist and not ``clobber``.

    1. Read the ap1D files, mark bad pixels (:func:`sanitize_frame`) and
       attach the wavelength solution, LSF and plugmap
       (``backend.prepare_frame``).
    2. Dither shift: the first exposure (or any while the visit is not
       dithered) is the reference.  Later exposures of a dithered visit
       are cross-correlated with the reference
       (``backend.dither_shift``).  The result goes in the DITHSH,
       DITHSLOP, EDITHSH header cards and the SHIFT table.  For "cal" and
       "sky" plates it stops here.
    3. If ``newwave``, refine the wavelengths with the sky lines.
    4. Subtract the sky (``backend.sky_subtract``).
    5. Correct for telluric absorption (``backend.telluric_correct``),
       saving the telluric-star results in ``context.tellstars``.
    6. Write the apCframe files.

    Parameters
    ----------
    exposure : dict
        One row of the plan's APEXP list (``name`` is the exposure
        number).
    backend : VisitBackend
        The backend doing the I/O and processing.
    context : VisitContext
        Plan-level state from :func:`ap1dvisit`.  Its dither reference
        (``nodither``, ``reference_frame``, ``reference_command``) is
        updated here.
    clobber : bool, optional
        Recalibrate even if the apCframe files exist.  Default False.
    verbose : bool, optional
        Log more detail.  Default False.
    newwave : bool, optional
        Refine the wavelength solution with sky lines (step 3).  Default
        False.
    dithonly : bool, optional
        Passed to the wavelength step.  Default False.
    logger : logging.Logger, optional
        Logger to use.  Default: a basic logger.
    index : int, optional
        Position of the exposure in the plan (0 = first).  Default 0.

    Raises
    ------
    Exception
        Any error from a step; :func:`ap1dvisit` catches it and records
        the exposure as failed.
    """
    log = logger or dln.basiclogger()
    plan = context.plan
    plugmap = context.plugmap
    j = int(index)
    framenum = backend.frame_number(exposure, plan)
    cfiles = list(backend.cframe_files(plan, framenum, CHIPS))
    wavefiles, lsffiles = context.wavefiles, context.lsffiles

    # Nothing to do if the apCframe files exist and clobber is off.
    if not clobber and all(Path(f).exists() for f in cfiles):
        if verbose:
            log.info('  {:s} exposure files exist already'.format(framenum))
        return

    if verbose:
        log.info('Calibrating exposure {:s}'.format(framenum))

    files = list(backend.one_d_files(plan, framenum, CHIPS))
    backend.validate_files(files, mjd=int(plan["mjd"]), kind="1D")
    # Load 1D files
    raw = backend.load_frame(files, kind="1D")
    sanitize_frame(raw, chip_arrays=backend.chip_pixel_arrays)
    frame = backend.prepare_frame(raw, plan=plan, wavefiles=wavefiles,
                                  lsffiles=lsffiles, plate_dir=context.plate_dir,
                                  newwave=newwave)
    # A change of commanded dither position (DITHPIX) means the visit is
    # dithered.
    commanded = float(backend.header_value(frame, "DITHPIX", 0.0))
    log.info('  dither_commanded: {:.4f}'.format(commanded))
    if (j > 0 and commanded != 0 and context.reference_command is not None and
            abs(commanded - context.reference_command) > 0.002):
        context.nodither = False
    nofit = plan['platetype'] == "single"
    zero_shift = {"type": "xcorr", "shiftfit": np.zeros(2), "shifterr": 0.0,
                  "chipshift": np.zeros((3, 2)), "chipfit": np.zeros(4)}
    # Measure dither shift relative to the reference frame
    if j > 0 and not context.nodither and context.reference_frame is not None:
        shiftout = dict(backend.dither_shift(
            context.reference_frame, frame, plugmap=plugmap, plan=plan,
            plotfile=str(Path(context.plots_dir) / f"dithershift-{framenum}"),
            nofit=nofit))
    else:
        # Reference frame.  It keeps its sky and telluric absorption.
        context.reference_frame = copy.deepcopy(frame)
        if commanded != 0:
            context.reference_command = commanded
        shiftout = dict(zero_shift)
    shiftout.setdefault("type", "xcorr")
    shiftfit = np.asarray(shiftout["shiftfit"])
    backend.add_history(frame, "APDITHERSHIFT: Measuring dither shift")
    if shiftfit[0] == 0:
        backend.add_history(frame, "APDITHERSHIFT: This is the reference frame")
    backend.add_header(frame, "DITHSH", float(shiftfit[0]))
    backend.add_header(frame, "DITHSLOP", float(shiftfit[1]))
    backend.add_header(frame, "EDITHSH", float(shiftout.get("shifterr", 0.0)))
    _set_shift(frame, shiftout)
    log.info('  dither shift={:.4f}  slope={:.3g}'.format(shiftfit[0], shiftfit[1]))
    # ap1dvisit.pro: other plate types (cal, sky) stop here (goto,BOMB1),
    # so only the dither shift is measured and no apCframe is written.
    if plan['platetype'] not in FULL_REDUCTION_TYPES:
        return
    # Wavelength calibration
    if newwave:
        if verbose:
            log.info('  Wavelength calibration')
        frame = backend.wavelength_calibrate(frame, plugmap=plugmap, plan=plan,
                                             plotfile=str(Path(context.plots_dir) /
                                                          f"pixshift-{framenum}"),
                                             dithonly=dithonly)
    # Sky subtraction
    log.info('  Sky subtraction')
    frame = backend.sky_subtract(frame, plugmap=plugmap, force=context.force)
    if isinstance(frame, tuple):      # (frame, metrics)
        frame = frame[0]
    # Telluric correction
    if plan['platetype'] not in {"sky", "cal"}:
        log.info('  Telluric correction')
        frame, tellstar = backend.telluric_correct(frame, plugmap=plugmap,
                                                   plan=plan, plots_dir=context.plots_dir,
                                                   test=context.test, force=context.force)
        if tellstar is not None:
            tellstar["im"] = np.int32(int(framenum))
            context.tellstars.append(tellstar)
    # Write apCframe
    log.info('  Writing apCframe files')
    backend.write_cframes(frame, plugmap, cfiles)
    return


def ap1dvisit(
    planfile: str | Path,
    backend: VisitBackend | None = None,
    *,
    apred: str | None = None,
    telescope: str | None = None,
    clobber: bool = False,
    verbose: bool = False,
    newwave: bool = False,
    test: bool = False,
    mapper_data: Any = None,
    halt: bool = False,
    dithonly: bool = False,
    ap1dwavecal: bool = False,
    force: bool | None = None,
    logger: logging.Logger | None = None,
) -> list[VisitResult]:
    """Reduce one APOGEE visit: ap1D exposures to apCframe, apPlate and apVisit.

    Python version of IDL ``ap1dvisit.pro``, run by ``apred`` for the
    third stage of the reduction (after ap3d and ap2d).

    1. Load the apPlan file.  Plans whose plate type is not one of
       normal, single, twilight, sky or cal are skipped.  Load the plugmap
       (not for cal), the relative flux calibration and the wave and LSF
       calibration files.
    2. For each exposure, unless its apCframe files exist and not
       ``clobber``: calibrate it with :func:`calibrate_exposure` (dither
       shift, sky subtraction, telluric correction).  A failure is
       logged, recorded and the exposure is skipped (raised if
       ``halt``).  For sky and cal plates nothing more is done.
    3. If the apPlate file exists and not ``clobber``, reuse it.
       Otherwise pair the dithered exposures and combine them onto a
       twice-finer pixel grid (``backend.combine_dithers``), flux
       calibrate (``backend.flux_calibrate``) and write the apPlate and
       apVisit files (``backend.write_visit_products``).
    4. For normal and single plates, write the apVisitSum table for the
       fibers chosen by :func:`select_visit_objects` and load those rows
       into the visit database table (``backend.ingest_visits``).

    Parameters
    ----------
    planfile : str or Path
        apPlan file of the visit.  Empty: return at once.
    backend : VisitBackend, optional
        Backend for I/O and processing.  Default: a new
        :class:`~apogee_drp.apred.visit.apload_backend.ApLoadVisitBackend`
        for ``apred`` and ``telescope``.
    apred : str, optional, keyword-only
        Reduction version.  Required if ``backend`` is not given.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Required if
        ``backend`` is not given.
    clobber : bool, optional, keyword-only
        Redo every step even if its files exist.  Default False.
    verbose : bool, optional, keyword-only
        Log more detail.  Default False.
    newwave : bool, optional, keyword-only
        Refine each exposure's wavelengths with the sky lines.  Default
        False.
    test : bool, optional, keyword-only
        Passed to the telluric correction.  Default False.
    mapper_data : optional, keyword-only
        Plugmap/mapper data to use instead of reading it.
    halt : bool, optional, keyword-only
        Raise on the first failed exposure, and raise
        :class:`PlanFailure` if any exposure had telluric errors.
        Default False.
    dithonly : bool, optional, keyword-only
        Only calibrate the exposures (steps 1-2); no combination.
        Default False.
    ap1dwavecal : bool, optional, keyword-only
        Same as ``newwave=True`` (IDL keyword).  Default False.
    force : bool, optional, keyword-only
        Keep exposures whose sky or telluric step failed.  Default: the
        plan's ``force`` value, else False.
    logger : logging.Logger, optional, keyword-only
        Logger to use.  Default: a basic logger.

    Returns
    -------
    results : list of VisitResult
        One :class:`VisitResult` for the plan: the output files, the
        number of exposures processed and failed, and the error messages
        of failed exposures.

    Raises
    ------
    ValueError
        If ``backend`` is not given and ``apred`` or ``telescope`` is
        missing.
    PlanFailure
        If there are too few good exposures, no dither pairs, or (with
        ``halt``) telluric errors.
    FileNotFoundError
        If calibration or input files are missing (from
        ``backend.validate_files``).

    Notes
    -----
    Writes (names from ``ApLoad``): apCframe-<chip>-<num> for each
    exposure; apPlate-<chip>-<plate>-<mjd> with the combined spectra of
    all fibers; apVisit-<apred>-<telescope>-<plate>-<mjd>-<fiber> for each
    selected star; apVisitSum-<plate>-<mjd>; and the telluric-star
    summary.  Plots go in the plate directory's ``plots/``.

    Examples
    --------
    >>> from apogee_drp.apred.visit import ap1dvisit
    >>> from apogee_drp.apred.visit.apload_backend import ApLoadVisitBackend
    >>> backend = ApLoadVisitBackend(apred="daily", telescope="apo25m",   # doctest: +SKIP
    ...                              ingest=True)
    >>> ap1dvisit("apPlan-12345-61377.yaml", backend, clobber=True,   # doctest: +SKIP
    ...           verbose=True)
    """
    
    log = logger or dln.basiclogger()
    if not planfile:
        return []
    if backend is None:
        if apred is None or telescope is None:
            raise ValueError("apred and telescope are required when backend is omitted")
        from .apload_backend import ApLoadVisitBackend
        backend = ApLoadVisitBackend(apred=apred, telescope=telescope, verbose=verbose)
    if ap1dwavecal:
        newwave = True
        
    started = time.monotonic()
    results: list[VisitResult] = []
    log.info("RUNNING AP1DVISIT")

    log.info('')
    log.info('=========================================================================')
    log.info('Processing Plan file '+str(planfile))
    log.info('=========================================================================')
        
    outcome = VisitResult(planfile=str(planfile))  # load the plan file
    results.append(outcome)
    # Loading the plugmap file
    plan = backend.load_plan(planfile, verbose=verbose)
    plate_type = str(plan.get("platetype", "normal")).strip().lower()
    if plate_type not in ALLOWED_PLATE_TYPES:
        # ap1dvisit.pro skips these plans (e.g. dark plans) with goto,BOMB
        log.info("Skipping plan with plate type %r (not reduced by ap1dvisit)", plate_type)
        return results
    plan["platetype"] = plate_type
    plan.setdefault("field", "")
    fps = int(plan["mjd"]) >= 59556
    survey = str(plan.get("survey", "mwm" if
                          int(plan["plateid"]) >= 15000 or int(plan["plateid"])
                          == 0 else "apogee"))
    use_force = bool(plan.get("force", False) if force is None else force)
    dirs = backend.directories(plan)
    plugmap = None if plate_type == "cal" else backend.load_plugmap(
        plan, mapper_data=mapper_data)
    if plugmap is not None:
        backend.set_plugmap_mjd(plugmap, int(plan["mjd"]))
        fiberdata = backend.fiber_data(plugmap)
        science = _science_indices(fiberdata,single=plate_type == "single")
    else:
        fiberdata = None
        science = np.array([], dtype=int)

    if plugmap is not None and int(plan.get("fluxid", 0)) != 0:
        fluxfile = backend.filename("Flux", chip="b", num=plan["fluxid"])
        relflux = backend.read_relflux(str(fluxfile))
    else:
        relflux = np.ones(300, dtype=np.float32)

    #backend.make_lsf(plan["lsfid"])
    wavefiles, lsffiles = backend.calibration_files(plan, CHIPS)
    backend.validate_files(wavefiles, mjd=int(plan["mjd"]), kind="Wave")
    backend.validate_files(lsffiles, mjd=int(plan["mjd"]), kind="LSF")
    plate_dir = str(backend.filename("Plate",mjd=plan["mjd"],
                                     plate=plan["plateid"], chip="a",
                                     field=plan["field"], directory=True))
    Path(plate_dir).mkdir(parents=True, exist_ok=True)
    plots_dir = str(Path(plate_dir) / "plots")
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    outcome.plate_file = backend.plate_file(plan)

    # Load all of the plans-specific information into a context
    context = VisitContext(plan=plan, plugmap=plugmap, fiberdata=fiberdata,
                           science=science, wavefiles=wavefiles,
                           lsffiles=lsffiles, plate_dir=plate_dir, plots_dir=plots_dir,
                           force=use_force, test=test)
    
    exposures = list(plan["APEXP"])
    nframes = len(exposures)
    nodither = True
    reference_command = None
    telluric_errors = 0
    allframes = []
    tellstars = []
    shifts = []

    if Path(outcome.plate_file).exists() and not clobber:
        outcome.skipped_plate_reduction = True
        source_frame = backend.load_frame([outcome.plate_file],kind="Plate")
    else:
        # Exposure loop
        for j, exposure in enumerate(exposures):
            log.info('')
            log.info('-----------------------------------------')
            log.info('{:d}/{:d}  Processing Frame Number >>{:d}<<'.format(j+1,nframes,exposure['name']))
            log.info('-----------------------------------------')
            log.info('Processing exposure {:} {:} '.format(j+1,exposure['name']))            
            frame_start = time.monotonic()
            framenum = backend.frame_number(exposure, plan)
            cfiles = list(backend.cframe_files(plan, framenum, CHIPS))
            # Calibrate single exposure
            if not backend.load.exists('Cframe',num=framenum) or clobber:
                try:
                    calibrate_exposure(exposure, backend, context,
                                       clobber=clobber, verbose=verbose,
                                       newwave=newwave, dithonly=dithonly,
                                       logger=log, index=j)
                except Exception as exc:
                    outcome.failed_frames += 1
                    message = f"frame {framenum}: {exc}"
                    outcome.errors.append(message)
                    log.exception("%s %s", planfile, message)
                    if "tellur" in str(exc).lower():
                        telluric_errors += 1
                    if halt:
                        raise

            if plate_type not in FULL_REDUCTION_TYPES:
                continue        # IDL BOMB1: nothing more for cal/sky plans
            # Validate and load the Cframe data
            backend.validate_files(cfiles,mjd=int(plan["mjd"]),kind="Cframe")
            frame = backend.load_frame(cfiles, kind="Cframe")
            commanded = float(backend.header_value(frame,"DITHPIX",0.0))
            if reference_command is None:
                reference_command = commanded
            elif (commanded != 0 and abs(commanded - reference_command) > 0.002):
                nodither = False
            nodither = nodither and context.nodither
            score = _frame_score(backend, frame, fiberdata,
                                 science, single=plate_type=="single")
            shifts.append(_shift_record(backend,frame,j,framenum,score))
            allframes.append(frame)
            outcome.processed_frames += 1
            log.info("frame %s completed in %.1f s",framenum,time.monotonic()-frame_start)
                    

        if dithonly or plate_type not in FULL_REDUCTION_TYPES:
            return results
        if context.tellstars and plate_type in {"single", "normal"}:
            backend.write_tellstar_summary(plan, context.tellstars)
        minframes = 1 if nodither else 2
        if len(allframes) < minframes:
            raise PlanFailure(f"only {len(allframes)} good frame(s); need {minframes}")
        if telluric_errors and halt:
            raise PlanFailure(f"{telluric_errors} frame(s) had telluric errors")
        # Combine dither pairs
        combined, pairs = backend.combine_dithers(allframes,shifts,plugmap=plugmap,
                                                  nodither=nodither)
        if pairs is None and not nodither:
            raise PlanFailure("no dither pairs")
        final = backend.flux_calibrate(combined, plugmap=plugmap)
        # Write final 
        backend.write_visit_products(final, plan=plan, plugmap=plugmap, shifts=shifts,
                                     pairs=pairs, survey=survey, relflux=relflux)
        source_frame = final

    if plate_type not in {"normal", "single"}:
        return results
    object_indices = select_visit_objects(fiberdata, fps=fps)
    summary = backend.visit_summary_file(plan, plugmap)
    outcome.visit_summary_file = summary
    if Path(summary).exists() and not clobber:
        return results
    rows = backend.build_visit_rows(plan=plan, plugmap=plugmap, object_indices=object_indices,
                                    survey=survey, nframes=nframes, relflux=relflux)
    backend.write_visit_summary(summary, rows, plan=plan, source_frame=source_frame)
    if object_indices.size:
        backend.ingest_visits(rows)

    log.info("AP1DVISIT finished in %.1f s", time.monotonic() - started)
    return results
