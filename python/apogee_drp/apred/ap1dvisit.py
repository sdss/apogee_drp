"""Reduce the exposures of one visit to apVisit spectra (IDL ``ap1dvisit.pro``).

:func:`ap1dvisit` takes an apPlan file and runs, for each exposure:

1. read the ap1D spectra and add the wavelength and LSF calibrations
   (:mod:`.visit.read`);
2. measure the dither shift relative to the first exposure
   (:func:`.visit.shift.dither_shift`);
3. subtract the sky (:func:`.visit.sky.sky_subtract`);
4. correct the telluric absorption (:func:`.visit.telluric.telluric_correct_frame`);
5. write the apCframe files (:func:`.visit.output.write_cframes`).

Then, for the whole visit:

6. pair and combine the dithered exposures (:func:`.visit.combine.dither_combine`);
7. flux-calibrate the combined spectra (:func:`.visit.flux.flux_calibrate`);
8. write the apPlate and apVisit files (:func:`.visit.output.write_visit_products`);
9. write the apVisitSum file and load it into the database
   (:mod:`.visit.summary`).

Steps 3-9 apply to ``normal``, ``single`` and ``twilight`` plans.  For
``sky`` and ``cal`` plans only the dither shifts are measured.  Existing
products are kept unless ``clobber`` is set.

Command line: ``apred`` runs this as its third stage (``--steps``).
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from dlnpyutils import utils as dln

from ..datamodel.frame import Frame
from .visit.combine import dither_combine
from .visit.dither import ShiftRecord
from .visit.flux import flux_calibrate
from .visit.output import write_cframes, write_visit_products
from .visit.read import (
    attach_calibration,
    check_files,
    check_wavelengths,
    load_plugmap,
    read_1d,
    read_cframe,
    read_plate,
    read_relflux,
    sanitize_frame,
)
from .visit.shift import dither_shift
from .visit.sky import sky_subtract
from .visit.summary import (
    build_visit_rows,
    ingest_visits,
    select_visit_objects,
    write_tellstar_summary,
    write_visit_summary,
)
from .visit.telluric import load_preconvolved_telluric, telluric_correct_frame
from .visit.visit import ALLOWED_PLATE_TYPES, Visit

__all__ = ["PlanFailure", "VisitResult", "ap1dvisit", "reduce_exposure"]

#: Commanded dither positions (DITHPIX, pixels) closer than this are the same.
DITHER_TOLERANCE = 0.002


class PlanFailure(RuntimeError):
    """The visit cannot be completed (e.g. too few good exposures)."""


@dataclass
class VisitResult:
    """Outcome of :func:`ap1dvisit` for one plan.

    Attributes
    ----------
    planfile : str
        The apPlan file.
    plate_file : str or None
        apPlate file (chip a) of the visit.
    visit_summary_file : str or None
        apVisitSum file, for normal and single plans.
    processed_frames : int
        Exposures whose apCframe files were read for the combination.
    failed_frames : int
        Exposures that failed (see ``errors``).
    skipped_plate_reduction : bool
        True if the apPlate files existed and were reused.
    errors : list of str
        One message per failed exposure.
    shift : dict
        The wavelength shifts of the combined exposures
        (:func:`shift_summary`).
    """

    planfile: str
    plate_file: str | None = None
    visit_summary_file: str | None = None
    processed_frames: int = 0
    failed_frames: int = 0
    skipped_plate_reduction: bool = False
    errors: list[str] = field(default_factory=list)
    shift: dict = field(default_factory=dict)


# A visit mixing FPI- and sky-shifted exposures is flagged (MIXSHIFT) when
# an FPI exposure's FPI - sky difference exceeds this (km/s, design section
# 4.7).  Survey of 10 FPS nights (2026-12-28, 404 exposures): FPI - sky is
# +0.11 (APO) / -0.13 (LCO) km/s median, 95% within 0.20, max 0.30.
# Provisional, for review.
FPISKY_MIXED_MAX = 0.3


def shift_summary(headers: list, threshold: float = FPISKY_MIXED_MAX) -> dict:
    """The wavelength shifts of a visit's exposures, from their headers.

    Parameters
    ----------
    headers : list of fits.Header (or dict)
        One per exposure (WSHIFT, and FPISKY on FPI-shifted exposures).
    threshold : float, optional
        Largest |FPI - sky| (km/s) at which a mixed visit is not flagged.

    Returns
    -------
    dict
        nfpi, nsky, nnone : exposures per shift method;
        fpiskymax : the largest |FPISKY| of the FPI exposures (None if none
        was measured); mixed : both FPI and sky exposures; flagged : mixed,
        and fpiskymax above the threshold or not measured.
    """
    used = [str(h.get("WSHIFT", "") or "").strip().lower() for h in headers]
    nfpi, nsky = used.count("fpi"), used.count("sky")
    vals = []
    for u, h in zip(used, headers):
        if u == "fpi" and h.get("FPISKY") is not None:
            try:
                vals.append(abs(float(h.get("FPISKY"))))
            except (TypeError, ValueError):
                pass
    fpiskymax = max(vals) if vals else None
    mixed = nfpi > 0 and nsky > 0
    flagged = mixed and (fpiskymax is None or fpiskymax > threshold)
    return {"nfpi": nfpi, "nsky": nsky, "nnone": len(used) - nfpi - nsky,
            "fpiskymax": fpiskymax, "mixed": mixed, "flagged": flagged}


def add_shift_cards(frame: Frame, summary: dict) -> None:
    """The shift summary as header cards of the combined visit frame."""
    frame.add_header("NSHFTFPI", summary["nfpi"], "exposures with the FPI wavelength shift")
    frame.add_header("NSHFTSKY", summary["nsky"], "exposures with the sky-line shift")
    if summary["fpiskymax"] is not None:
        frame.add_header("FPISKYMX", round(summary["fpiskymax"], 5),
                         "largest |FPI - sky| of the FPI exposures, km/s")
    frame.add_header("MIXSHIFT", bool(summary["flagged"]),
                     "FPI and sky shifts mixed, FPI - sky large or unknown")


@dataclass
class DitherState:
    """What the exposure loop remembers between exposures.

    Attributes
    ----------
    reference_frame : Frame or None
        First reduced exposure; dither shifts are measured relative to it.
    reference_command : float or None
        Its commanded dither position (DITHPIX), if non-zero.
    nodither : bool
        True while all exposures have the same commanded dither position.
    tellstars : list of dict
        Telluric-star fits of the exposures, for the apTellstar file.
    """

    reference_frame: Frame | None = None
    reference_command: float | None = None
    nodither: bool = True
    tellstars: list = field(default_factory=list)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _science_indices(fiberdata: Any, *, single: bool) -> np.ndarray:
    """Fibers used to rank the exposures (see :func:`_frame_score`).

    Non-sky fibers of the APOGEE spectrograph; for plates also H > 7.5 and
    not fiber 195.
    """
    objtype = np.char.strip(np.asarray(fiberdata["objtype"]).astype(str))
    spectrograph = np.asarray(fiberdata["spectrographid"]).astype(int)
    keep = (objtype != "SKY") & (spectrograph == 2)
    if not single:
        mag = np.asarray([np.asarray(x)[1] for x in fiberdata["mag"]])
        fiberid = np.asarray(fiberdata["fiberid"]).astype(int)
        keep &= (mag > 7.5) & (fiberid != 195)
    return np.flatnonzero(keep)


def _frame_score(frame: Frame, fiberdata: Any, objects: np.ndarray, *,
                 single: bool) -> float:
    """Quality of an exposure, used to rank the dithers (``shiftstr.sn``).

    For plates: the median over the science fibers of H + 2.5 log10(median
    chip-b flux), i.e. a throughput zero point.  For single-fiber visits:
    the median S/N of the brightest object.  -1 if it cannot be measured.
    """
    if objects.size == 0:
        return -1.0
    hmags = np.asarray([float(np.asarray(fiberdata[i]["mag"])[1]) for i in objects])
    fiberids = np.asarray([int(fiberdata[i]["fiberid"]) for i in objects])
    flux, error = frame.chipb.flux, frame.chipb.err
    locations = 300 - fiberids
    if single:
        location = locations[np.argmin(hmags)]
        ratio = np.divide(
            flux[location], error[location],
            out=np.full_like(flux[location], np.nan, dtype=float),
            where=error[location] > 0)
        return float(np.nanmedian(ratio))
    medflux = np.nanmedian(flux[locations], axis=1)
    valid = np.isfinite(medflux) & (medflux > 0)
    if not np.any(valid):
        return -1.0
    return float(np.nanmedian(hmags[valid] + 2.5 * np.log10(medflux[valid])))


def _shift_record(frame: Frame, index: int, framenum: str, score: float) -> ShiftRecord:
    """The ShiftRecord of an exposure, from its apCframe header and SHIFT table."""
    shift = frame.shift
    shiftfit = np.asarray(shift.get("shiftfit", (0.0, 0.0)), dtype=np.float32)
    return ShiftRecord(
        index=index,
        framenum=str(framenum),
        shift=float(frame.header_value("DITHSH", shiftfit[0])),
        shifterr=float(frame.header_value("EDITHSH", 0.0)),
        shiftfit=shiftfit,
        chipshift=np.asarray(shift.get("chipshift", np.zeros((3, 2))), dtype=np.float32),
        chipfit=np.asarray(shift.get("chipfit", np.zeros(4)), dtype=np.float32),
        pixshift=float(frame.header_value("MEDWSH", 0.0)),
        sn=score,
    )


def _fiber_types(plugmap: Any, nfibers: int) -> np.ndarray:
    """Object type of each detector row (row = 300 - fiber ID), '' if unused."""
    fiberdata = plugmap["fiberdata"]
    fiberids = np.asarray(fiberdata["fiberid"], dtype=int)
    objtypes = np.asarray(fiberdata["objtype"]).astype(str)
    fiber_types = np.full(nfibers, "", dtype=object)
    rows = 300 - fiberids
    valid = (rows >= 0) & (rows < nfibers)
    fiber_types[rows[valid]] = objtypes[valid]
    return fiber_types


# ----------------------------------------------------------------------
# One exposure
# ----------------------------------------------------------------------
def reduce_exposure(
    visit: Visit,
    framenum: str,
    plugmap: Any,
    state: DitherState,
    *,
    index: int,
    newwave: bool = False,
    clobber: bool = False,
    verbose: bool = False,
    logger: logging.Logger | None = None,
) -> None:
    """Reduce one exposure from ap1D to apCframe.

    Reads the ap1D spectra, adds the calibrations, measures the dither
    shift, and (for normal, single and twilight plans) subtracts the sky,
    corrects the tellurics and writes the apCframe files.

    Parameters
    ----------
    visit : Visit
    framenum : str
        Eight-digit frame number.
    plugmap : dict or None
        Plate data (None for ``cal`` plans).
    state : DitherState
        Updated in place: the first exposure becomes the dither reference,
        a different commanded dither position clears ``nodither``, and the
        telluric-star fit is appended to ``tellstars``.
    index : int
        Position of the exposure in the plan (0 for the first).
    newwave : bool, optional
        Use the visit's wavelength solution instead of the ap1D one.
    clobber : bool, optional
        Redo the exposure even if its apCframe files exist.
    verbose : bool, optional
        Log more detail.
    logger : logging.Logger, optional

    Raises
    ------
    Exception
        Any error from a step.  :func:`ap1dvisit` catches it, records it and
        carries on with the other exposures (unless ``halt``).
    """
    log = logger or dln.basiclogger()
    cfiles = visit.cframe_files(framenum)

    # Nothing to do if the apCframe files exist and clobber is off.
    if not clobber and all(Path(f).exists() for f in cfiles):
        if verbose:
            log.info('  {:s} exposure files exist already'.format(framenum))
        return
    if verbose:
        log.info('Calibrating exposure {:s}'.format(framenum))

    # Read the ap1D spectra and add the calibrations.
    check_files(visit.oned_files(framenum), mjd=visit.mjd, kind="1D")
    frame = read_1d(visit, framenum)
    sanitize_frame(frame)
    attach_calibration(frame, visit, newwave=newwave)

    # A change of commanded dither position (DITHPIX) means the visit is
    # dithered.
    commanded = float(frame.header_value("DITHPIX", 0.0))
    log.info('  dither_commanded: {:.4f}'.format(commanded))
    if (index > 0 and commanded != 0 and state.reference_command is not None
            and abs(commanded - state.reference_command) > DITHER_TOLERANCE):
        state.nodither = False

    # Measure the dither shift relative to the reference exposure.
    if index > 0 and not state.nodither and state.reference_frame is not None:
        result = dither_shift(
            state.reference_frame, frame,
            xcorr=visit.dither_shift_mode in {"xcorr", "correlation"},
            object_spectra=visit.dither_object_spectra,
            plugmap=plugmap, nofit=visit.single, mjd=visit.mjd)
        shifttype = str(result.type)
        shiftfit, shifterr = result.shiftfit, result.shifterr
        chipshift, chipfit = result.chipshift, result.chipfit
    else:
        # Reference exposure.  It keeps its sky and telluric absorption.
        state.reference_frame = copy.deepcopy(frame)
        if commanded != 0:
            state.reference_command = commanded
        shifttype = "xcorr"
        shiftfit, shifterr = np.zeros(2), 0.0
        chipshift, chipfit = np.zeros((3, 2)), np.zeros(4)
    shiftfit = np.asarray(shiftfit)
    frame.add_history("APDITHERSHIFT: Measuring dither shift")
    if shiftfit[0] == 0:
        frame.add_history("APDITHERSHIFT: This is the reference frame")
    frame.add_header("DITHSH", float(shiftfit[0]))
    frame.add_header("DITHSLOP", float(shiftfit[1]))
    frame.add_header("EDITHSH", float(shifterr))
    frame.shift = {
        "type": shifttype,
        "shiftfit": shiftfit.astype(np.float32),
        "shifterr": np.float32(shifterr),
        "chipshift": np.asarray(chipshift, dtype=np.float32).reshape(3, 2),
        "chipfit": np.asarray(chipfit, dtype=np.float32),
    }
    log.info('  dither shift={:.4f}  slope={:.3g}'.format(shiftfit[0], shiftfit[1]))

    # ap1dvisit.pro: other plate types (cal, sky) stop here (goto,BOMB1),
    # so only the dither shift is measured and no apCframe is written.
    if not visit.full_reduction:
        return

    if newwave:
        if verbose:
            log.info('  Wavelength calibration')
        check_wavelengths(frame)

    log.info('  Sky subtraction ({})'.format(visit.skysub))
    # The new methods need the telescope (FPI rows, per-chip correction).
    # The production method keeps its old default ("apo25m") for now: passing
    # the telescope there too changes the LCO FPI rows (IDL apskysub.pro uses
    # 87/218 at LCO), which waits on a separate decision.
    sky_kw = {"telescope": visit.telescope} if visit.skysub in ("rows", "hybrid") else {}
    frame, _ = sky_subtract(frame, plugmap, force=visit.force, return_metrics=True,
                            method=visit.skysub, **sky_kw)

    log.info('  Telluric correction')
    models = load_preconvolved_telluric(visit.telluric_files, frame)
    result = telluric_correct_frame(
        frame, plugmap, models, starfitopt=visit.starfitopt, force=visit.force,
        single=visit.single, telescope=visit.telescope)
    frame = result.frame
    if result.tellstar is not None:
        result.tellstar["im"] = np.int32(int(framenum))
        state.tellstars.append(result.tellstar)

    log.info('  Writing apCframe files')
    write_cframes(frame, plugmap, cfiles)


# ----------------------------------------------------------------------
# The visit
# ----------------------------------------------------------------------
def ap1dvisit(
    planfile: str | Path,
    apred: str | None = None,
    telescope: str | None = None,
    *,
    clobber: bool = False,
    verbose: bool = False,
    newwave: bool = False,
    mapper_data: Any = None,
    halt: bool = False,
    dithonly: bool = False,
    ap1dwavecal: bool = False,
    force: bool | None = None,
    ingest: bool = False,
    load: Any = None,
    logger: logging.Logger | None = None,
) -> VisitResult:
    """Reduce one visit from ap1D exposures to apVisit spectra.

    Parameters
    ----------
    planfile : str or Path
        The apPlan file of the visit.
    apred, telescope : str, optional
        Reduction version and telescope.  Default: from the plan.
    clobber : bool, optional
        Redo products that already exist (apCframe, apPlate, apVisitSum).
    verbose : bool, optional
        Log more detail.
    newwave : bool, optional
        Use the plan's wavelength solution instead of each ap1D's own.
    mapper_data : str, optional
        Directory of the plate mapper files (plate era).
    halt : bool, optional
        Stop at the first failed exposure instead of carrying on.
    dithonly : bool, optional
        Only measure the dither shifts: stop before combining.
    ap1dwavecal : bool, optional
        Same as ``newwave``.
    force : bool, optional
        Push through sky and telluric problems.  Default: the plan's
        ``force``.
    ingest : bool, optional
        Load the apVisitSum rows into the database.
    load : ApLoad, optional
        File-name helper (default: made from ``apred`` and ``telescope``).
    logger : logging.Logger, optional

    Returns
    -------
    result : VisitResult
        Output files, numbers of processed and failed exposures, and the
        error messages of failed exposures.

    Raises
    ------
    PlanFailure
        If there are too few good exposures to combine, no dither pairs
        could be formed, or (with ``halt``) an exposure had a telluric
        error.
    FileNotFoundError, ValueError
        If a calibration file is missing or for the wrong MJD.

    Examples
    --------
    >>> from apogee_drp.apred.ap1dvisit import ap1dvisit
    >>> result = ap1dvisit("apPlan-12345-61377.yaml", ingest=True)   # doctest: +SKIP
    >>> result.failed_frames, result.visit_summary_file              # doctest: +SKIP
    """
    log = logger or dln.basiclogger()
    if ap1dwavecal:
        newwave = True
    started = time.monotonic()
    log.info("RUNNING AP1DVISIT")
    log.info('')
    log.info('=========================================================================')
    log.info('Processing Plan file ' + str(planfile))
    log.info('=========================================================================')

    result = VisitResult(planfile=str(planfile))
    visit = Visit.from_planfile(planfile, apred=apred, telescope=telescope, load=load,
                                force=force, verbose=verbose)
    if visit.platetype not in ALLOWED_PLATE_TYPES:
        # ap1dvisit.pro skips these plans (e.g. dark plans) with goto,BOMB
        log.info("Skipping plan with plate type %r (not reduced by ap1dvisit)",
                 visit.platetype)
        return result

    # Plate data, relative fiber throughputs and calibration files.
    plugmap = load_plugmap(visit, mapper_data=mapper_data)
    if plugmap is not None:
        fiberdata = plugmap["fiberdata"]
        science = _science_indices(fiberdata, single=visit.single)
    else:
        fiberdata = None
        science = np.array([], dtype=int)
    relflux = read_relflux(visit, plugmap)
    check_files(visit.wave_files, mjd=visit.mjd, kind="Wave")
    check_files(visit.lsf_files, mjd=visit.mjd, kind="LSF")
    Path(visit.plots_dir).mkdir(parents=True, exist_ok=True)
    result.plate_file = visit.plate_files[0]

    nframes = len(visit.exposures)
    state = DitherState()
    nodither = True
    reference_command = None
    telluric_errors = 0
    allframes: list[Frame] = []
    shifts: list[ShiftRecord] = []
    visit_files: list[str] = []

    if Path(result.plate_file).exists() and not clobber:
        result.skipped_plate_reduction = True
        source_frame = read_plate(visit)
    else:
        # Exposure loop
        for j, exposure in enumerate(visit.exposures):
            framenum = visit.frame_number(exposure)
            log.info('')
            log.info('-----------------------------------------')
            log.info('{:d}/{:d}  Processing Frame Number >>{:d}<<'.format(
                j + 1, nframes, int(framenum)))
            log.info('-----------------------------------------')
            frame_start = time.monotonic()
            try:
                reduce_exposure(visit, framenum, plugmap, state, index=j,
                                newwave=newwave, clobber=clobber, verbose=verbose,
                                logger=log)
            except Exception as exc:
                result.failed_frames += 1
                message = f"frame {framenum}: {exc}"
                result.errors.append(message)
                log.exception("%s %s", planfile, message)
                if "tellur" in str(exc).lower():
                    telluric_errors += 1
                if halt:
                    raise
                # ap1dvisit.pro: goto,BOMB1.  The failed exposure has no
                # apCframe, so drop it and carry on with the others.
                continue
            if not visit.full_reduction:
                continue        # IDL BOMB1: nothing more for cal/sky plans

            # Read back the apCframe and record its shift and quality.  The
            # commanded dither is checked again here because exposures whose
            # apCframe already existed were not reduced above (as IDL).
            frame = read_cframe(visit, framenum)
            commanded = float(frame.header_value("DITHPIX", 0.0))
            if reference_command is None:
                reference_command = commanded
            elif commanded != 0 and abs(commanded - reference_command) > DITHER_TOLERANCE:
                nodither = False
            nodither = nodither and state.nodither
            score = _frame_score(frame, fiberdata, science, single=visit.single)
            shifts.append(_shift_record(frame, j, framenum, score))
            allframes.append(frame)
            result.processed_frames += 1
            log.info("frame %s completed in %.1f s", framenum, time.monotonic() - frame_start)

        if dithonly or not visit.full_reduction:
            return result
        if state.tellstars and visit.platetype in {"single", "normal"}:
            write_tellstar_summary(visit, state.tellstars)
        minframes = 1 if nodither else 2
        if len(allframes) < minframes:
            raise PlanFailure(f"only {len(allframes)} good frame(s); need {minframes}")
        if telluric_errors and halt:
            raise PlanFailure(f"{telluric_errors} frame(s) had telluric errors")

        # Combine the dithers, flux-calibrate, and write apPlate/apVisit.
        nfibers = allframes[0].chipa.flux.shape[0]
        combined, pairs = dither_combine(allframes, shifts,
                                         fiber_types=_fiber_types(plugmap, nfibers),
                                         no_dither=nodither)
        if pairs is None and not nodither:
            raise PlanFailure("no dither pairs")
        final = flux_calibrate(combined, plugmap)
        # 4.7: which shifts the exposures used; flag a visit that mixes
        #   FPI and sky when the two disagree
        result.shift = shift_summary([f.chipa.header for f in allframes])
        add_shift_cards(final, result.shift)
        if result.shift["flagged"]:
            log.warning("visit mixes FPI (%d) and sky (%d) shifts, |FPI - sky| max %s km/s",
                        result.shift["nfpi"], result.shift["nsky"], result.shift["fpiskymax"])
        products = write_visit_products(
            final, plugmap, shifts, pairs,
            plate_files=visit.plate_files,
            visit_directory=visit.plate_dir,
            visit_filename=lambda fiber, obj: Path(visit.visit_file(fiber, obj)).name,
            single=visit.single,
            mjdfrac=visit.plan.get("mjdfrac"),
            survey=visit.survey,
            relflux=relflux,
            telescope=visit.telescope,
            reduction_version=visit.apred,
            software_version=visit.software_version,
        )
        visit_files = list(products.visit_files)
        source_frame = final

    # Visit summary (apVisitSum) and database.
    if visit.platetype not in {"normal", "single"}:
        return result
    object_indices = select_visit_objects(fiberdata, fps=visit.fps)
    result.visit_summary_file = visit.visitsum_file
    if Path(result.visit_summary_file).exists() and not clobber:
        return result
    rows = build_visit_rows(visit, plugmap, object_indices, nframes=nframes,
                            visit_files=visit_files)
    write_visit_summary(visit, rows, source_frame)
    if ingest and object_indices.size:
        ingest_visits(rows)

    log.info("AP1DVISIT finished in %.1f s", time.monotonic() - started)
    return result
