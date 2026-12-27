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
2. Takes the PSF to extract with: the given ``psfid`` or ``modelpsf``
   (``makecal`` chooses it; see ``_selected_psf`` in
   :mod:`apogee_drp.apred.makecal`).
3. Reduces all of them to 1D.
4. Fits the solution with :func:`apogee_drp.apred.fpi.dailyfpiwave`, and
   checks that apWaveFPI-<chip>-<mjd>-<expnum> was written.

Example
-------
>>> from apogee_drp.apred.cal.fpi import build_fpi
>>> build_fpi(58190009, apred="daily", telescope="apo25m",   # doctest: +SKIP
...           darkid=..., flatid=..., modelpsf=...)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...utils import apload
from .extraction import BuilderSpectra
from .utils import product_build_lock

CHIPS = ("a", "b", "c")

__all__ = ["CHIPS", "build_fpi", "fpi_exposures"]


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


def _process_exposures(exposures, *, load, darkid, flatid, psfid,
                       modelpsf, clobber, unlock, verbose, builder):
    """The FPI exposures' ap1X with the given calibrations.

    3D as before (``process``, skipped where the ap2D exists unless
    ``clobber``); then each exposure's ap1X (``builder``, a
    :class:`.extraction.BuilderSpectra`).  Returns exposure number -> its
    a, b, c ap1X files.
    """
    from .. import ap3d
    from .extraction import ARC_UTR_3D
    ap3d.process_exposures(exposures, load=load, darkid=darkid, bpmid=darkid,
                           flatid=flatid, overwrite=clobber, verbose=verbose,
                           settings=ARC_UTR_3D)
    return builder.ap1x(exposures, psfid=psfid, modelpsf=modelpsf)


def _run_fpi_solution(mjd, *, observatory, apred, number, clobber, verbose,
                      spectra=None):
    # dailyfpiwave() has no "dependencies" keyword; it builds the dailywave
    # solution itself only if that file is missing (makecal builds it first).
    """Run the daily FPI wavelength solution (fpi.dailyfpiwave) for an MJD."""
    from .. import fpi
    return fpi.dailyfpiwave(int(mjd), observatory=observatory,
                            apred=apred, num=str(int(number)), clobber=clobber,
                            verbose=verbose, spectra=spectra)


def build_fpi(fpiid, *, name=None, apred="daily", telescope="apo25m",
              darkid=None, flatid=None, psfid=None, modelpsf=None,
              fiberid=None, clobber=False, unlock=False,
              verbose=False, night_exposures=None):
    """Build the FPI wavelength solution (apWaveFPI) of one night.

    ``makecal("fpi", fpiid)`` and ``makecal --fpi <fpiid>`` call it with
    the calibrations valid at the exposure's MJD.

    1. Finds the night's FPI exposures in the exposure list (or uses
       ``night_exposures``) and checks that ``fpiid`` is one of them.
    2. Processes them to ap2D if needed (``process``) and reads their
       ap1X, extracted with the given PSF or model PSF
       (:class:`.extraction.BuilderSpectra`: the ``2d`` step's ap1X, made
       now if missing; a private copy in ``fpi/work/`` if the ap1X has
       other extraction settings).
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
        both missing.
    RuntimeError
        If the solution files were not written.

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
        if psfid is None and modelpsf is None:
            raise ValueError("psfid or modelpsf is required")

        # 3. Reduce them to 2D and read their ap1X, and 4. fit the FPI solution
        with BuilderSpectra(load, "fpi", output_name, clobber=clobber,
                            unlock=unlock, verbose=verbose) as builder:
            spectra = _process_exposures(
                exposures, load=load, darkid=darkid, flatid=flatid,
                psfid=psfid, modelpsf=modelpsf, clobber=clobber,
                unlock=unlock, verbose=verbose, builder=builder)
            _run_fpi_solution(
                mjd, observatory=observatory, apred=apred, number=number,
                clobber=clobber, verbose=verbose, spectra=spectra)
        missing = [filename for filename in outputs
                   if not Path(filename).is_file() or Path(filename).stat().st_size == 0]
        if missing:
            raise RuntimeError(
                "FPI wavelength solution did not create: " + ", ".join(missing))
