"""Calibration-exposure processing wrapper.

This module is the Python counterpart of ``process.pro``.  It reduces a
list of raw ramps to ap2D images and, optionally, extracts the three ap1D
spectra.  The numerical work is delegated to :mod:`apogee_drp.apred.ap3d`
and :mod:`apogee_drp.apred.ap2d`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

from ..utils.apload import ApLoad
from .ap2d import ap2dproc
from .ap3d import process_file

__all__ = ["ProcessRecord", "process"]


@dataclass(frozen=True)
class ProcessRecord:
    """One step done by :func:`process`.

    Attributes
    ----------
    exposure : int
        Exposure number.
    stage : str
        ``"3d"`` (raw ramp to ap2D, one chip) or ``"2d"`` (ap2D to ap1D,
        all chips).
    chip : str or None
        Chip for the 3d stage, None for 2d.
    status : str
        ``"processed"`` or ``"skipped"`` (output existed).
    input_file : str
        Raw file (3d) or ap2D base name (2d).
    output_file : str or None
        ap2D file (3d), None (2d).
    elapsed : float
        Seconds taken.
    """

    exposure: int
    stage: str
    chip: str | None
    status: str
    input_file: str
    output_file: str | None
    elapsed: float


def _nearest_night_psf(load: ApLoad, number: int) -> int | None:
    """Closest-numbered complete PSF from the same day, as ``mkplan`` picks it.

    The production path (``bin/ap2d`` -> ``mkplan``) traces with the night's
    PSF and uses the model PSF only for the profiles.
    """
    from glob import glob
    import os

    base = ("%08d" % int(number))[:4]
    directory = os.path.dirname(str(load.filename("PSF", num=int(number), chip="b")))
    prefix = getattr(load, "prefix", "ap")
    candidates = []
    for filename in glob(os.path.join(directory, f"{prefix}PSF-b-{base}????.fits")):
        stem = os.path.basename(filename)[len(prefix) + 6:len(prefix) + 14]
        if stem.isdigit() and load.product_exists("psf", int(stem)):
            candidates.append(int(stem))
    if not candidates:
        return None
    return min(candidates, key=lambda value: abs(value - int(number)))


def _id(current: int | None, legacy: int | None, name: str) -> int | None:
    """Combine a Python ``*id`` argument with its legacy IDL spelling."""

    current = None if current in (None, 0) else int(current)
    legacy = None if legacy in (None, 0) else int(legacy)
    if current is not None and legacy is not None and current != legacy:
        raise ValueError(f"Conflicting {name} calibration IDs: {current} and {legacy}")
    return current if current is not None else legacy


def process(
    nums: int | Sequence[int] | np.ndarray,
    *,
    apred: str = "daily",
    telescope: str = "apo25m",
    load: Any | None = None,
    cmjd: int | str | None = None,
    clobber: bool = False,
    onedclobber: bool = False,
    detid: int | None = None,
    darkid: int | None = None,
    flatid: int | None = None,
    traceid: int | None = None,
    psfid: int | None = None,
    modelpsf: int | str | None = None,
    fluxid: int | None = None,
    waveid: int | None = None,
    littrowid: int | None = None,
    persistid: int | None = None,
    detector: int | None = None,
    dark: int | None = None,
    flat: int | None = None,
    trace: int | None = None,
    psf: int | None = None,
    flux: int | None = None,
    wave: int | None = None,
    littrow: int | None = None,
    persist: int | None = None,
    nocr: bool = False,
    jchip: int | str | None = None,
    nfs: int = 0,
    doproc: bool = False,
    doap3dproc: bool = False,
    doap2dproc: bool = False,
    outdir: str | Path | None = None,
    maxread: int | Sequence[int] | None = None,
    skywave: bool = False,
    unlock: bool = False,
    verbose: bool = False,
    process_3d: Callable[..., Any] | None = None,
    process_2d: Callable[..., Any] | None = None,
    **process_options: Any,
) -> list[ProcessRecord]:
    """Reduce exposures from raw ramps to ap2D images and ap1D spectra.

    Python version of IDL ``process.pro``, used by the calibration builders
    (e.g. :func:`~apogee_drp.apred.cal.flat.build_flat`) to reduce their
    input exposures.  Nothing is done unless ``doproc``, ``doap3dproc``
    or ``doap2dproc`` is set.

    - 3d stage (``doproc`` or ``doap3dproc``): for each exposure and chip,
      :func:`apogee_drp.apred.ap3d.process_file` turns the raw ramp
      (apR) into an ap2D image, with the detector, BPM (keyed by the dark
      ID), dark, flat, Littrow (chip b only) and persistence
      calibrations given.  Skipped if the ap2D exists and not ``clobber``.
    - 2d stage (``doproc`` or ``doap2dproc``): :func:`apogee_drp.apred.ap2d.
      ap2dproc` extracts the three ap2D images to ap1D spectra with the
      PSF (``psfid``; default: the night's nearest PSF, else the model
      PSF's own) and, if given, the model PSF (extraction type 5 instead
      of 4), flux and wave calibrations.

    Each calibration can be given by its ID (``darkid`` etc.) or by the
    IDL keyword name (``dark`` etc.); giving both with different values
    is an error.

    Parameters
    ----------
    nums : int or sequence of int
        Exposure numbers.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        Telescope.  Default ``"apo25m"``.
    load : ApLoad, optional, keyword-only
        Loader; default ``ApLoad(apred, telescope)``.
    cmjd : int or str, optional, keyword-only
        MJD directory of the raw data.  Default: from the exposure number.
    clobber : bool, optional, keyword-only
        Redo existing ap2D (and ap1D) files.  Default False.
    onedclobber : bool, optional, keyword-only
        Redo existing ap1D files.  Default False (True if ``clobber``).
    detid, darkid, flatid, psfid, fluxid, waveid, littrowid, persistid : int, optional, keyword-only
        Calibration IDs.  None: not used.
    traceid : int, optional, keyword-only
        Same as ``psfid``.
    modelpsf : int or str, optional, keyword-only
        Model PSF name, e.g. ``"apPSFModel-..-<psfid>"`` ending in the dense
        PSF ID.
    detector, dark, flat, trace, psf, flux, wave, littrow, persist : int, optional, keyword-only
        IDL names of the IDs above.
    nocr : bool, optional, keyword-only
        Do not detect or fix cosmic rays.  Default False.
    jchip : int or str, optional, keyword-only
        Only this chip (0-2 or a-c) in the 3d stage.
    nfs : int, optional, keyword-only
        Number of Fowler samples; 0 (default) fits up the ramp.
    doproc : bool, optional, keyword-only
        Do both stages.
    doap3dproc, doap2dproc : bool, optional, keyword-only
        Do the 3d or the 2d stage.
    outdir : str or Path, optional, keyword-only
        Write the ap2D files here instead of the standard directory.
    maxread : int or sequence of 3 int, optional, keyword-only
        Use only reads up to this number (per chip).
    skywave : bool, optional, keyword-only
        Refine wavelengths with sky lines in the extraction.
    unlock : bool, optional, keyword-only
        Remove existing lock files.  Default False.
    verbose : bool, optional, keyword-only
        Print more.  Default False.
    process_3d, process_2d : callable, optional, keyword-only
        Replacements for the two stage functions (tests).
    **process_options
        Passed to the 3d stage function.

    Returns
    -------
    records : list of ProcessRecord
        One per chip for the 3d stage and one per exposure for the 2d
        stage.

    Raises
    ------
    ValueError
        If an ID is given twice with different values, ``jchip`` or
        ``maxread`` is invalid, or no PSF is available for extraction.
    FileNotFoundError
        If ap2D files are missing for extraction.

    Examples
    --------
    >>> from apogee_drp.apred.process import process
    >>> recs = process([61377012], apred="daily", telescope="apo25m",   # doctest: +SKIP
    ...                darkid=61370003, flatid=61370004, psfid=61377005,
    ...                doproc=True)                      # doctest: +SKIP
    """

    numbers = [int(value) for value in np.atleast_1d(nums)]
    if not numbers:
        return []
    if load is None:
        load = ApLoad(apred=apred, telescope=telescope)
    process_3d = process_file if process_3d is None else process_3d
    process_2d = ap2dproc if process_2d is None else process_2d

    modelpsf_name = None
    modelpsf_psfid = None
    if modelpsf not in (None, 0, ""):
        modelpsf_name = str(modelpsf).strip()
        if not modelpsf_name:
            raise ValueError("modelpsf cannot be empty")
        try:
            modelpsf_psfid = int(modelpsf_name.rsplit("-", 1)[-1])
        except ValueError as error:
            raise ValueError(
                f"Cannot determine the dense PSF ID from modelpsf "
                f"{modelpsf_name!r}"
            ) from error

    selected_psfid = psfid if psfid is not None else traceid
    legacy_psf = psf if psf is not None else trace
    if selected_psfid is None and legacy_psf is None:
        # Trace with the night's PSF (as mkplan does); fall back to the model
        # PSF's own dense PSF only when the night has none.
        selected_psfid = _nearest_night_psf(load, numbers[0])
        if selected_psfid is None:
            selected_psfid = modelpsf_psfid

    ids = {
        "Detector": _id(detid, detector, "detector"),
        "Dark": _id(darkid, dark, "dark"),
        "Flat": _id(flatid, flat, "flat"),
        "PSF": _id(selected_psfid, legacy_psf, "PSF"),
        "PSFModel": modelpsf_name,
        "Flux": _id(fluxid, flux, "flux"),
        "Wave": _id(waveid, wave, "wave"),
        "Littrow": _id(littrowid, littrow, "Littrow"),
        "Persist": _id(persistid, persist, "persistence"),
    }
    do_3d = bool(doproc or doap3dproc)
    do_2d = bool(doproc or doap2dproc)
    if not do_3d and not do_2d:
        return []

    chip_names = ("a", "b", "c")
    if jchip is not None:
        chip = chip_names[int(jchip)] if isinstance(jchip, (int, np.integer)) else str(jchip)
        if chip not in chip_names:
            raise ValueError("jchip must be 0, 1, 2, 'a', 'b', or 'c'")
        chips = (chip,)
    else:
        chips = chip_names
    if maxread is None:
        max_reads = (None, None, None)
    elif np.ndim(maxread) == 0:
        max_reads = (int(maxread),) * 3
    else:
        values = tuple(int(value) for value in maxread)
        if len(values) != 3:
            raise ValueError("maxread must be a scalar or a three-element sequence")
        max_reads = values

    records: list[ProcessRecord] = []
    onedclobber = bool(onedclobber or clobber)
    for number in numbers:
        mjd = str(cmjd if cmjd is not None else load.cmjd(number))
        if do_3d:
            for chip in chips:
                started = perf_counter()
                raw_file = load.filename("R", num=number, mjd=mjd, chip=chip)
                output_file = load.filename("2D", num=number, mjd=mjd, chip=chip)
                if outdir is not None:
                    output_file = str(Path(outdir) / Path(output_file).name)
                if Path(output_file).exists() and not clobber:
                    status = "skipped"
                else:
                    calibration_files = {}
                    mapping = {
                        "detector": "Detector", "bpm": "BPM",
                        "dark": "Dark", "flat": "Flat",
                        "littrow": "Littrow", "persistence_mask": "Persist",
                    }
                    for keyword, root in mapping.items():
                        # As in approcess.pro, the BPM product is keyed by
                        # darkid rather than by a separate calibration ID.
                        cal_id = ids["Dark"] if root == "BPM" else ids[root]
                        if cal_id is None or (root == "Littrow" and chip != "b"):
                            calibration_files[keyword] = None
                        else:
                            calibration_files[keyword] = load.filename(
                                root, num=cal_id, chip=chip
                            )
                    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
                    process_3d(
                        raw_file, output_file, overwrite=clobber,
                        detect_cosmic_rays=not nocr, fix_cosmic_rays=not nocr,
                        up_the_ramp=(int(nfs) == 0), nfowler=int(nfs),
                        max_read=max_reads[chip_names.index(chip)],
                        verbose=verbose, **calibration_files, **process_options,
                    )
                    status = "processed"
                records.append(ProcessRecord(number, "3d", chip, status,
                                             raw_file, output_file,
                                             perf_counter() - started))

        if do_2d:
            all_two_d = [
                load.filename("2D", num=number, mjd=mjd, chip=chip)
                for chip in chip_names
            ]
            if outdir is not None:
                all_two_d = [str(Path(outdir) / Path(filename).name)
                             for filename in all_two_d]
            missing = [filename for filename in all_two_d if not Path(filename).exists()]
            if missing:
                raise FileNotFoundError(
                    f"Cannot extract exposure {number:08d}; missing ap2D files: "
                    + ", ".join(missing)
                )
            psf_id = ids["PSF"]
            if psf_id is None:
                raise ValueError("psfid (or traceid) is required for 2D-to-1D extraction")
            started = perf_counter()
            inpfile = str(Path(all_two_d[0]).parent / f"{number:08d}")
            psf_dir = Path(load.filename("PSF", num=psf_id, directory=True))
            psf_file = str(psf_dir / f"{psf_id:08d}")
            model_file = None
            if ids["PSFModel"] is not None:
                model_file = str(Path(load.filename("PSFModel", num=ids["PSFModel"],
                                                    directory=True)) /
                                 ids["PSFModel"])
            # ap2dproc takes calibration "files" as directory/ID8, like the PSF
            flux_file = None
            if ids["Flux"] is not None:
                flux_file = str(Path(load.filename("Flux", num=ids["Flux"])).parent
                                / f"{int(ids['Flux']):08d}")
            wave_file = None
            if ids["Wave"] is not None:
                wave_file = str(Path(load.filename("Wave", num=ids["Wave"])).parent
                                / f"{int(ids['Wave']):08d}")
            process_2d(
                inpfile, psf_file,
                extract_type=(5 if ids["PSFModel"] is not None else 4),
                load=load,
                modelpsffile=model_file, fluxcalfile=flux_file,
                wavefile=wave_file, skywave=skywave,
                clobber=onedclobber, unlock=unlock, verbose=verbose,
            )
            records.append(ProcessRecord(number, "2d", None, "processed",
                                         inpfile, None, perf_counter() - started))
    return records
