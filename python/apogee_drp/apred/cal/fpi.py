"""Build the APOGEE nightly Fabry-Perot (FPI) wavelength calibration (apWaveFPI).

Python version of the FPI branch of IDL ``makecal.pro`` (``mkfpi``).  The
FPI etalon gives a dense comb of lines at very stable wavelengths, seen in
two dedicated fibers in every science exposure and in full-frame FPI
exposures.  Combined with the night's arc solution (DailyWave), the FPI
exposures of a night give a more precise wavelength solution for each
fiber.  ``makecal --fpi <expnum>`` calls :func:`build_fpi` with the
calibrations valid on the exposure's MJD.

What :func:`build_fpi` does
---------------------------
1. Finds all the FPI exposures of the night (:func:`fpi_exposures`, from
   the exposure log); the requested one must be among them.
2. Chooses the PSF to extract with: the given ``psfid`` or ``modelpsf``,
   or with ``librarypsf`` the best match from the PSF library
   (:func:`getpsfcal`).
3. Reduces all of them to 1D.
4. Fits the solution with :func:`apogee_drp.apred.fpi.dailyfpiwave`, and
   checks that apWaveFPI-<chip>-<mjd>-<expnum> was written.

The module also has :func:`getpsfcal` (IDL ``getpsfcal``), which picks the
PSF calibration for an exposure: since the FPS era (MJD >= 59556) from the
``psflibrary`` command, otherwise the nearest existing PSF, otherwise it
builds one from the nearest quartz flat.

Example
-------
>>> from apogee_drp.apred.cal.fpi import build_fpi
>>> build_fpi(58190009, apred="daily", telescope="apo25m",   # doctest: +SKIP
...           darkid=..., flatid=..., modelpsf=...)
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from ...utils import apload
from .utils import product_build_lock

CHIPS = ("a", "b", "c")

__all__ = ["CHIPS", "build_fpi", "fpi_exposures", "getpsfcal"]


def fpi_exposures(rows):
    """Pick the FPI exposures out of a list of exposures.

    Parameters
    ----------
    rows : structured array, astropy Table or None
        Exposure information with ``num`` and ``exptype`` columns, e.g.
        from ``apogee_drp.utils.info.expinfo``.

    Returns
    -------
    numbers : list of int
        Exposure numbers whose EXPTYPE is ``"FPI"`` (any case and
        spacing), sorted and without duplicates.  Empty if ``rows`` is
        None or empty.

    Raises
    ------
    ValueError
        If ``rows`` has no ``num`` or ``exptype`` column.

    Examples
    --------
    >>> import numpy as np
    >>> rows = np.array([(61000012, "FPI"), (61000010, "ARCLAMP"),
    ...                  (61000011, "fpi ")],
    ...                 dtype=[("num", int), ("exptype", "U10")])
    >>> fpi_exposures(rows)
    [61000011, 61000012]
    """
    if rows is None or len(rows) == 0:
        return []
    names = getattr(getattr(rows, "dtype", None), "names", None)
    if names is None and hasattr(rows, "colnames"):
        names = tuple(rows.colnames)
    if not names or "num" not in names or "exptype" not in names:
        raise ValueError("exposure metadata must contain num and exptype")
    numbers = [
        int(row["num"]) for row in rows
        if str(row["exptype"]).strip().upper() == "FPI"
    ]
    return sorted(set(numbers))


def _discover_exposures(*, observatory, mjd, verbose=False):
    """FPI exposures of an MJD from the exposure log."""
    from ...utils import info
    return fpi_exposures(info.expinfo(
        observatory=observatory, mjd5=int(mjd), verbose=verbose,
        fieldinfo=False))


def _select_library_psf(number, *, mjd, telescope, unlock=False):
    """Library PSF matching an exposure (via getpsfcal); raise if none."""
    selected = getpsfcal(
        number, mjd=mjd, telescope=telescope, psflibrary=True,
        unlock=unlock)
    if selected is None or int(selected) <= 0:
        raise RuntimeError(f"No library PSF was found for exposure {int(number):08d}")
    return int(selected)


def _process_exposures(exposures, *, load, darkid, flatid, psfid,
                       modelpsf, clobber, unlock, verbose):
    """Reduce the FPI exposures to ap1D with the given calibrations."""
    from ..process import process
    return process(exposures, load=load, darkid=darkid,
                   flatid=flatid, psfid=psfid, modelpsf=modelpsf, fluxid=None,
                   doproc=True, clobber=clobber, onedclobber=clobber,
                   unlock=unlock, verbose=verbose)


def _run_fpi_solution(mjd, *, observatory, apred, number, clobber, verbose):
    # dailyfpiwave() has no "dependencies" keyword; it builds the dailywave
    # solution itself only if that file is missing (makecal builds it first).
    """Run the daily FPI wavelength solution (fpi.dailyfpiwave) for an MJD."""
    from .. import fpi
    return fpi.dailyfpiwave(int(mjd), observatory=observatory,
                            apred=apred, num=str(int(number)), clobber=clobber,
                            verbose=verbose)


def build_fpi(fpiid, *, name=None, apred="daily", telescope="apo25m",
              darkid=None, flatid=None, psfid=None, modelpsf=None,
              fiberid=None, librarypsf=False, clobber=False, unlock=False,
              verbose=False, night_exposures=None):
    """Build the FPI wavelength solution (apWaveFPI) of one night.

    ``makecal("fpi", fpiid)`` and ``makecal --fpi <fpiid>`` call it with
    the calibrations valid at the exposure's MJD.

    1. Finds the night's FPI exposures in the exposure list (or uses
       ``night_exposures``) and checks that ``fpiid`` is one of them.
    2. Processes them all to ap1D (``process``) with the given dark,
       flat and PSF, model PSF or library PSF.
    3. Runs :func:`apogee_drp.apred.fpi.dailyfpiwave`: it measures the
       FPI line positions in exposure ``fpiid``, gets their wavelengths
       from the daily arc solution, and refits the wavelength solution of
       every fiber to the FPI lines.

    Prerequisites are not built here: the daily wavelength solution
    (apWave-<mjd>) and the PSF must already exist.  ``makecal`` builds
    them first only with ``dependencies=True``.  Nothing is built if the
    product exists, unless ``clobber``.

    Parameters
    ----------
    fpiid : int or array-like of int
        FPI exposure to use.  Only the first value is used.  Also the
        product name.
    name : int, optional, keyword-only
        Must equal ``fpiid`` if given.  Default None.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"``.  Default ``"apo25m"``.
    darkid, flatid : int, optional, keyword-only
        Dark and flat calibrations used for processing.
    psfid : int, optional, keyword-only
        PSF calibration used for extraction.
    modelpsf : int or str, optional, keyword-only
        Model PSF used for extraction instead of ``psfid``.
    fiberid : int, optional, keyword-only
        Ignored.
    librarypsf : bool, optional, keyword-only
        Pick the best-matching PSF from the PSF library
        (:func:`getpsfcal`).  Cannot be used with ``psfid`` or
        ``modelpsf``.  One of the three PSF options is required.  Default
        False.
    clobber : bool, optional, keyword-only
        Rebuild, and reprocess the exposures, even if they exist.
        Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    night_exposures : sequence of int, optional, keyword-only
        The night's FPI exposure numbers, instead of looking them up.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``fpiid`` is empty or not an FPI exposure of its night, ``name``
        differs from it, no FPI exposures are found, or the PSF options are
        missing or conflict.
    RuntimeError
        If no library PSF matches, or the solution files were not written.

    Notes
    -----
    Writes ``<p>WaveFPI-<chip>-<mjd>-<fpiid>.fits`` for each chip in
    ``cal/<instrument>/wave/``.

    Examples
    --------
    >>> from apogee_drp.apred.cal.fpi import build_fpi
    >>> build_fpi(61370012, darkid=15640003, flatid=2410013,   # doctest: +SKIP
    ...           modelpsf=39870034)
    """
    requested = [int(value) for value in np.atleast_1d(fpiid)]
    if not requested:
        raise ValueError("fpiid must contain at least one exposure")
    number = requested[0]
    output_name = number if name is None else int(name)
    if output_name != number:
        raise ValueError("WaveFPI output name must match the selected FPI exposure")
    load = apload.ApLoad(apred=apred, telescope=telescope)
    mjd = int(load.cmjd(number))
    observatory = telescope[:3].lower()
    # Skip if the product exists (unless clobber); otherwise lock it
    with product_build_lock(load, "fpi", output_name, clobber=clobber,
                            unlock=unlock, verbose=verbose) as (build, outputs):
        if not build:
            return

        # 1. All the FPI exposures of the night
        exposures = (_discover_exposures(
            observatory=observatory, mjd=mjd, verbose=verbose)
            if night_exposures is None else
            sorted(set(int(value) for value in night_exposures)))
        if not exposures:
            raise ValueError(f"No FPI exposures found for MJD {mjd}")
        if number not in exposures:
            raise ValueError(
                f"Requested exposure {number:08d} is not an FPI exposure on MJD {mjd}")
        if verbose:
            print(f"Found {len(exposures)} FPI exposures for MJD {mjd}: "
                  + ", ".join(f"{value:08d}" for value in exposures))

        # 2. The PSF to extract with
        selected_psf = psfid
        if librarypsf:
            if psfid is not None or modelpsf is not None:
                raise ValueError(
                    "librarypsf cannot be combined with psfid or modelpsf")
            selected_psf = _select_library_psf(
                number, mjd=mjd, telescope=telescope, unlock=unlock)
        if selected_psf is None and modelpsf is None:
            raise ValueError("psfid, modelpsf, or librarypsf is required")

        # 3. Reduce them to 1D, and 4. fit the FPI solution
        _process_exposures(
            exposures, load=load, darkid=darkid, flatid=flatid,
            psfid=selected_psf, modelpsf=modelpsf, clobber=clobber,
            unlock=unlock, verbose=verbose)
        _run_fpi_solution(
            mjd, observatory=observatory, apred=apred, number=number,
            clobber=clobber, verbose=verbose)
        missing = [filename for filename in outputs
                   if not Path(filename).is_file() or Path(filename).stat().st_size == 0]
        if missing:
            raise RuntimeError(
                "FPI wavelength solution did not create: " + ", ".join(missing))


# ----------------------------------------------------------------------
# PSF library selection (IDL getpsfcal), formerly getpsfcal.py
# ----------------------------------------------------------------------

def _parse_psflibrary(output):
    """Parse the PSF ID from the "PSF FLAT RESULTS:" block of the psflibrary
    output (None if absent).
    """
    lines = output.splitlines()
    try:
        start = next(i for i, line in enumerate(lines)
                     if line.startswith("PSF FLAT RESULTS:"))
    except StopIteration:
        return None
    for line in lines[start + 1 :]:
        if not line.strip():
            break
        fields = line.split()
        if len(fields) >= 2 and fields[1].isdigit():
            return int(fields[1])
    return None


def getpsfcal(
    num,
    *,
    mjd,
    telescope,
    psf_files=(),
    psflibrary=None,
    exposure_rows=(),
    makecal_func=None,
    verify_files_func=None,
    unlock=False,
):
    """Choose the PSF calibration to extract an exposure with.

    Python version of IDL ``getpsfcal.pro``.  Since the FPS era (MJD >=
    59556) the fiber positions change from field to field, so the PSF
    has to match the exposure.  The choice is made in this order:

    1. If ``psflibrary`` (by default, for MJD >= 59556): run the
       ``psflibrary <observatory> --ims <num>`` command, which picks the
       library dome flat whose traces best match the exposure, and return
       the ID from its "PSF FLAT RESULTS:" output.
    2. Otherwise, or if that fails: of the existing PSF files in
       ``psf_files``, the one whose ID is closest to ``num``.
    3. Otherwise: the QUARTZFLAT exposure in ``exposure_rows`` closest to
       ``num``.  Its PSF is built with ``makecal_func`` and checked with
       ``verify_files_func``.

    The caller supplies the file list, exposure list and functions, so
    this function does no database or path lookups itself and can be
    tested on its own.

    Parameters
    ----------
    num : int or array-like of int
        Exposure number; only the first value is used.
    mjd : int, keyword-only
        MJD of the exposure.
    telescope : str, keyword-only
        ``"apo25m"`` or ``"lco25m"``; the first three letters are passed
        to ``psflibrary``.
    psf_files : sequence of str, optional, keyword-only
        Paths of existing apPSF files to choose from (step 2).
    psflibrary : bool, optional, keyword-only
        Use the PSF library (step 1).  Default None: True for MJD >=
        59556.
    exposure_rows : sequence of mapping, optional, keyword-only
        The night's exposures, with ``num`` and ``exptype`` (step 3).
    makecal_func : callable, optional, keyword-only
        ``makecal_func(psf=id, unlock=unlock)`` to build the chosen PSF in
        step 3.  Without it step 3 returns -1.
    verify_files_func : callable, optional, keyword-only
        ``verify_files_func(id) -> bool``: check the PSF was built.
    unlock : bool, optional, keyword-only
        Passed to ``makecal_func``.  Default False.

    Returns
    -------
    psfid : int
        The chosen PSF calibration ID, or -1 if none was found or built.
    """
    num = int(np.atleast_1d(num)[0])
    # FPS era (MJD >= 59556): ask the PSF library first
    fps = int(mjd) >= 59556
    if psflibrary is None:
        psflibrary = fps
    if psflibrary:
        observatory = telescope[:3].lower()
        result = subprocess.run(
            ["psflibrary", observatory, "--ims", str(num)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0:
            selected = _parse_psflibrary(result.stdout)
            if selected is not None:
                return selected

    # Otherwise the existing PSF closest in exposure number
    candidates = []
    for item in psf_files:
        path = Path(item)
        match = re.search(r"PSF-[abc]-([0-9]{8})", path.name, re.IGNORECASE)
        if match:
            candidates.append((int(match.group(1)), item))
    if candidates:
        ids = np.array([item[0] for item in candidates])
        return int(ids[np.argmin(np.abs(ids - num))])

    # Otherwise build one from the nearest quartz flat (-1 if none)
    rows = [
        row for row in exposure_rows
        if str(row["exptype"]).upper() == "QUARTZFLAT"
    ]
    if not rows:
        return -1
    ids = np.asarray([int(row["num"]) for row in rows])
    selected = int(ids[np.argmin(np.abs(ids - num))])
    if makecal_func is None:
        return -1
    makecal_func(psf=selected, unlock=unlock)
    if verify_files_func is not None and not verify_files_func(selected):
        return -1
    return selected
