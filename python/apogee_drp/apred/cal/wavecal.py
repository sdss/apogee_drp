"""Build the APOGEE wavelength calibrations (apWave) from arc lamp exposures.

Python version of IDL ``mkwave.pro`` and ``mkmultiwave.pro``.  A wavelength
solution gives the wavelength of every pixel of every fiber.  It is fit to
the lines of the uranium-neon (UNe) and thorium-argon (ThAr) arc lamps by
:func:`apogee_drp.apred.wave.wavecal`: one polynomial in pixel for all
three chips, with offsets for each chip and each group of arcs.  This
module prepares the arcs and calls that fit; there are three builders:

=================  ===================================================
Builder            What it makes
=================  ===================================================
:func:`build_wave` One solution from one or a few arc exposures
                   (``makecal --wave``), or with ``nofit`` only the
                   measured line positions of each exposure (apLines).
:func:`build_multiwave`
                   A master solution fit to the arcs of many nights at
                   once (``makecal --multiwave``).  Used for the LSF and
                   as a reference.
:func:`build_dailywave`
                   The solution of one night (``makecal --dailywave
                   <mjd>``), fit to the arcs of the 7 nearest nights by
                   :func:`apogee_drp.apred.wave.dailywave`.  This is what
                   the daily reduction uses.
=================  ===================================================

What :func:`build_wave` does
----------------------------
1. Reduces the arcs to 1D (``process``; ap3d and ap2d, with the given PSF
   or model PSF).
2. Keeps the arcs that are bright enough: the peak of a bright lamp line
   per read must be above a threshold (:func:`arc_flux_metric`, as
   mkwave.pro), which rejects arcs where the lamp did not fire.
3. Fits the solution with ``wave.wavecal`` (or only measures the lines,
   with ``nofit``), and touches apWave-<id>.dat, the marker IDL makecal
   checks for.

:func:`build_multiwave` first measures the lines of each arc pair (unless
``dependencies=False``; makecal measures them itself), then fits all the
nights that have line measurements together.

The outputs are apWave-<chip>-<id> (or <mjd> for the daily solution) and
apLines-<id> files.  The fits are the same code as IDL's (IDL mkwave
calls this Python fit), so the results are bit-identical.

Example
-------
>>> from apogee_drp.apred.cal.wavecal import build_dailywave
>>> build_dailywave(61398, apred="daily", telescope="apo25m")   # doctest: +SKIP
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from ...utils import apload
from .. import wave
from .extraction import BuilderSpectra, builder_recipe
from .utils import calibration_lock, product_build_lock

CHIPS = ("a", "b", "c")

__all__ = [
    "arc_flux_metric", "build_dailywave", "build_multiwave", "build_wave",
]


def _marker_file(load, number, suffix=".dat"):
    """Path of a marker file next to the apWave file of exposure ``number``."""
    template = load.filename("Wave", num=number)
    return str(Path(template).with_suffix(suffix))


def _lines_file(load, number):
    """Path of the apLines file of exposure ``number``."""
    template = Path(load.filename("Wave", num=int(number)))
    return str(template.with_name(
        template.name.replace("Wave-", "Lines-", 1)))


def arc_flux_metric(image, header, *, spatial_bin=8, smooth_width=7):
    """Measure how bright an arc exposure is, to reject failed arcs.

    Python version of the flux check in IDL ``mkwave.pro``.  Looks at a
    201-column region around a bright line of the lamp: column 1452 for
    UNe (LAMPUNE set), 1566 for ThAr (LAMPTHAR set), otherwise 1000.  The
    region is median filtered along rows, summed in groups of
    ``spatial_bin`` rows (about 1 fiber pair), and the median over groups
    of the peak value, divided by NREAD, is the metric.

    Parameters
    ----------
    image : array-like, shape (ny, nx)
        ap2D flux of the arc exposure (normally chip b).
    header : dict-like
        Its header: LAMPUNE, LAMPTHAR and NREAD are used.
    spatial_bin : int, optional, keyword-only
        Rows summed per group.  Default 8.
    smooth_width : int, optional, keyword-only
        Median filter width along rows, in columns.  Default 7.

    Returns
    -------
    metric : float
        Peak line counts per read.
    threshold : float
        The smallest acceptable metric for this lamp: 40 for UNe, 1000
        for ThAr, 10 otherwise.

    Raises
    ------
    ValueError
        If the image is not 2-D, too small, or NREAD is missing or <= 0.
    """
    data = np.asarray(image, dtype=float)
    if data.ndim != 2:
        raise ValueError("arc image must be two-dimensional")
    nx = data.shape[1]
    if bool(header.get("LAMPUNE", False)):
        center, threshold = 1452, 40.0
    elif bool(header.get("LAMPTHAR", False)):
        center, threshold = 1566, 1000.0
    else:
        center, threshold = 1000, 10.0
    lo, hi = max(center - 100, 0), min(center + 101, nx)
    if hi - lo < 3:
        raise ValueError("arc image does not cover the diagnostic line region")
    nread = int(header.get("NREAD", 0))
    if nread <= 0:
        raise ValueError("arc image has no positive NREAD value")
    subsection = median_filter(
        np.nan_to_num(data[:, lo:hi], nan=0.0),
        size=(1, int(smooth_width)), mode="nearest")
    usable_rows = subsection.shape[0] // int(spatial_bin) * int(spatial_bin)
    if usable_rows == 0:
        raise ValueError("arc image is too short for the spatial bin")
    rebinned = subsection[:usable_rows].reshape(
        -1, int(spatial_bin), subsection.shape[1]).sum(axis=1)
    metric = float(np.nanmedian(np.nanmax(rebinned, axis=1)) / nread)
    return metric, threshold


def _check_arc(load, number, work=None):
    """Check the arc exposure has enough flux per read; returns (ok, message).

    With ``work`` (a :class:`.extraction.BuilderSpectra`), its work
    directory's ap2D is checked instead of the exposures directory's.
    """
    filename = (work.twod_files(number)[1] if work is not None
                else load.filename("2D", num=int(number), chip="b"))
    if not Path(filename).is_file():
        return False, f"{filename} NOT FOUND"
    frame = (work.frame(int(number), chip="b") if work is not None
             else load.frame(int(number), chip="b"))
    metric, threshold = arc_flux_metric(frame["flux"], frame["header"])
    return metric >= threshold, (
        f"{number:08d}: arc flux/read={metric:.1f}, required={threshold:.1f}")


def build_wave(waveid, *, name=None, apred="daily", telescope="apo25m",
               darkid=None, flatid=None, psfid=None, modelpsf=None,
               fiberid=None, npoly=4, clobber=False, nowait=False,
               nofit=False, unlock=False, plot=False, verbose=False,
               private=False):
    """Build a wavelength solution (apWave) from one or a few arc exposures.

    Python version of IDL ``mkwave.pro``.  ``makecal("wave", waveid)``
    and ``makecal --wave <waveid>`` call it with the frames and ``psfid``
    of the wave row in the master calibration file (or the single
    exposure if there is no row).  :func:`build_multiwave` also calls it
    with ``nofit=True`` to measure the lines of each arc pair.

    1. Processes the arcs to ap2D if needed (``process``) and reads their
       ap1X, extracted with the given PSF or model PSF
       (:class:`.extraction.BuilderSpectra`: the ``2d`` step's ap1X, made
       now if missing; a private copy in ``wave/work/`` if the ap1X has
       other extraction settings).  With ``private`` (the line
       measurements of a master multiwave), the arcs are processed and
       extracted afresh in ``wave/work/<name>/`` instead, and the
       exposures directory is not touched.
    2. Drops arcs that are too faint (:func:`arc_flux_metric`).
    3. Finds and fits the arc lines in all 300 fibers with
       :func:`apogee_drp.apred.wave.wavecal`, writing an apLines file per
       exposure.  With ``nofit`` it stops here.
    4. Fits the wavelength solution and writes it.

    Parameters
    ----------
    waveid : int or array-like of int
        Exposure numbers of the arcs (usually a UNe and ThAr pair taken at
        the same dither).
    name : int or str, optional, keyword-only
        Name of the output solution.  Default: the first exposure number.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    darkid, flatid : int, optional, keyword-only
        Dark and flat calibrations used for processing.
    psfid : int, optional, keyword-only
        PSF calibration used for extraction.  One of ``psfid`` and
        ``modelpsf`` is required.
    modelpsf : int or str, optional, keyword-only
        Model PSF used for extraction instead of ``psfid``.
    fiberid : int, optional, keyword-only
        Ignored; the traces come from the PSF.
    npoly : int, optional, keyword-only
        Order of the wavelength polynomial.  Default 4.
    clobber : bool, optional, keyword-only
        Remake the solution, reprocess the arcs and remeasure the lines,
        even if they exist.  Default False.
    nowait : bool, optional, keyword-only
        Check the lock file continuously instead of every 10 seconds
        (``waittime=0``).  It still waits for another process's lock.
        Default False.
    nofit : bool, optional, keyword-only
        Only measure the lines (apLines files); do not fit or write
        apWave.  Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    plot : bool, optional, keyword-only
        Make diagnostic plots of the fit.  Default False.
    verbose : bool, optional, keyword-only
        Print progress and the arc flux checks.  Default False.
    private : bool, optional, keyword-only
        Process (3D) and extract the arcs in the work directory, always
        afresh, with the extraction settings of step 1.  For the master
        multiwave's line measurements of old nights.  Default False.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``waveid`` is empty, neither ``psfid`` nor ``modelpsf`` is
        given, or no arc passes the flux check.
    RuntimeError
        If the line or solution files were not written.

    Notes
    -----
    Writes in ``cal/<instrument>/wave/``: ``<p>Lines-<num>.fits`` (the
    measured lines) for each arc, ``<p>Wave-<chip>-<name>.fits`` for each
    chip (the solution coefficients and the wavelength of every pixel of
    every fiber), and an empty ``<p>Wave-<name>.dat`` marker file.

    Examples
    --------
    >>> from apogee_drp.apred.cal.wavecal import build_wave
    >>> build_wave([1370096, 1370099], psfid=1370098, darkid=12910009,   # doctest: +SKIP
    ...            flatid=1380106)
    """
    del fiberid  # trace information is carried by the selected PSF product
    frames = [int(value) for value in np.atleast_1d(waveid)]
    if not frames:
        raise ValueError("waveid must contain at least one exposure")
    output_name = frames[0] if name is None else name
    load = apload.ApLoad(apred=apred, telescope=telescope)
    # The lock: with nofit only a lock file (the products are apLines files),
    #  otherwise the usual product lock (skip if it exists, unless clobber)
    waittime = 0 if nowait else 10
    if nofit:
        lockfile = Path(load.filename("Wave", num=output_name))
        lockfile.parent.mkdir(parents=True, exist_ok=True)
        lock_context = calibration_lock(
            lockfile, waittime=waittime, unlock=unlock)
    else:
        lock_context = product_build_lock(
            load, "wave", output_name, clobber=clobber, unlock=unlock,
            waittime=waittime, verbose=verbose)

    with lock_context as state:
        if not nofit:
            build, _ = state
            if not build:
                return
        if psfid is None and modelpsf is None:
            raise ValueError("psfid or modelpsf is required to process arc exposures")
        with BuilderSpectra(load, "wave", output_name, clobber=clobber,
                            unlock=unlock, verbose=verbose) as builder:
            # 1. Reduce the arcs to 1D
            twod = None
            if private:
                # Master: 3D and extraction afresh in the work directory
                builder.process3d(frames, darkid=darkid, flatid=flatid)
                recipe = builder_recipe(load, frames[0], psfid=psfid,
                                        modelpsf=modelpsf)
                spectra = builder.private(frames, psfid=recipe["psfid"],
                                          modelpsf=recipe["modelpsf"])
                twod = {frame: builder.twod_files(frame)[1] for frame in frames}
            else:
                from .. import ap3d
                from .extraction import ARC_UTR_3D
                # 3D as before (skipped where the ap2D exists, unless clobber)
                ap3d.process_exposures(frames, load=load, darkid=darkid,
                                       bpmid=darkid, flatid=flatid,
                                       overwrite=clobber, verbose=verbose,
                                       settings=ARC_UTR_3D)
                # The arcs' ap1X (no flux calibration, no wavelengths)
                spectra = builder.ap1x(frames, psfid=psfid, modelpsf=modelpsf)
            usable = []
            for frame in frames:
                okay, message = _check_arc(load, frame,
                                           builder if private else None)
                if verbose:
                    print(message)
                if okay:
                    usable.append(frame)
            if not usable:
                raise ValueError("No input arc exposure passed the flux check")
            wave.wavecal(usable, rows=np.arange(300), name=output_name,
                         npoly=int(npoly), inst=load.instrument, plot=plot,
                         hard=plot, nofit=nofit, verbose=verbose, clobber=clobber,
                         init=False, vers=load.apred, dependencies=True,
                         spectra=spectra, twod=twod)
        if nofit:
            missing = [frame for frame in usable
                       if not Path(_lines_file(load, frame)).is_file()]
            if missing:
                raise RuntimeError("Line measurement failed for: " +
                                   ", ".join(map(str, missing)))
            return
        # Check the files were made, and touch the marker file IDL checks
        if not load.product_exists("wave", output_name):
            raise RuntimeError("Wavelength solver did not create all chip products")
        Path(_marker_file(load, output_name)).touch()


def build_multiwave(waveid, *, name=None, apred="daily", telescope="apo25m",
                    npoly=4, clobber=False, nowait=False, unlock=False,
                    plot=False, verbose=False, dependencies=False,
                    single_builder_options=None, nproc=1):
    """Build a multi-night wavelength solution (apWave) from many arcs.

    Python version of IDL ``mkmultiwave.pro``.  Fitting arcs from many
    nights at once (with an offset per group) gives a better-constrained
    solution than one night.  ``makecal("multiwave", name)`` and
    ``makecal --multiwave <name>`` call it with the frames of the
    multiwave row in the master calibration file, after measuring the
    lines of each arc pair (``build_wave(..., nofit=True)``).

    1. If ``dependencies``, measures the lines of each consecutive pair of
       frames with :func:`build_wave` (``nofit=True``).
    2. Fits one solution to the apLines files of all frames with
       :func:`apogee_drp.apred.wave.wavecal`.  Frames without an apLines
       file are skipped.

    Parameters
    ----------
    waveid : int or array-like of int
        Exposure numbers of the arcs, in pairs (UNe, ThAr) of the same
        night.
    name : int or str, optional, keyword-only
        Name of the output solution (the multiwave ID).  Default: the
        first exposure number.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"``, ``"lco25m"`` or ``"apo1m"``.  Default ``"apo25m"``.
    npoly : int, optional, keyword-only
        Order of the wavelength polynomial.  Default 4.
    clobber : bool, optional, keyword-only
        Refit even if the solution exists.  Default False.
    nowait : bool, optional, keyword-only
        Check the lock file continuously instead of every 10 seconds
        (``waittime=0``).  It still waits for another process's lock.
        Default False.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    plot : bool, optional, keyword-only
        Make diagnostic plots.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    dependencies : bool, optional, keyword-only
        Measure the lines of the arcs first (step 1).  Default False:
        use the apLines files that exist.
    nproc : int, optional, keyword-only
        Processes for the row fits of :func:`~apogee_drp.apred.wave.wavecal`.
        Default 1 (serial).
    single_builder_options : dict, optional, keyword-only
        Extra keyword arguments for :func:`build_wave` in step 1, such
        as ``psfid``, ``darkid`` and ``flatid``.

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``waveid`` is empty or none of the frames has an apLines file.
    RuntimeError
        If the solution files were not written.

    Notes
    -----
    Writes ``<p>Wave-<chip>-<name>.fits`` for each chip in
    ``cal/<instrument>/wave/``, and the marker files
    ``<p>Wave-<name>.multidat`` and ``<p>Wave-<name>py.dat`` (which IDL
    ``mkmultiwave``/``makecal`` look for).

    Examples
    --------
    >>> from apogee_drp.apred.cal.wavecal import build_multiwave
    >>> build_multiwave([2390007, 2390008, 2500007, 2500008], name=2380000)   # doctest: +SKIP
    """
    frames = [int(value) for value in np.atleast_1d(waveid)]
    if not frames:
        raise ValueError("waveid must contain at least one exposure")
    output_name = frames[0] if name is None else name
    load = apload.ApLoad(apred=apred, telescope=telescope)
    with product_build_lock(
        load, "multiwave", output_name, clobber=clobber, unlock=unlock,
        waittime=(0 if nowait else 10), verbose=verbose,
    ) as (build, _):
        if not build:
            return
        # Measure the lines of each arc pair first, if asked
        if dependencies:
            options = dict(single_builder_options or {})
            for index in range(0, len(frames), 2):
                build_wave(
                    frames[index:index + 2], name=frames[index], apred=apred,
                    telescope=telescope, nofit=True, unlock=unlock,
                    verbose=verbose, private=True, **options)
        # Fit all the arcs that have line measurements together
        available = [frame for frame in frames
                     if Path(_lines_file(load, frame)).is_file()]
        if not available:
            raise ValueError("No individual arc-line measurements are available")
        from .. import wave
        wave.wavecal(frames, rows=np.arange(300), name=output_name,
                     npoly=int(npoly), inst=load.instrument, plot=plot,
                     hard=plot, nofit=False, verbose=verbose, clobber=clobber,
                     init=False, vers=load.apred, dependencies=False,
                     nproc=int(nproc))
        if not load.product_exists("multiwave", output_name):
            raise RuntimeError("Multiwave solver did not create all chip products")
        Path(_marker_file(load, output_name, suffix=".multidat")).touch()
        # IDL mkmultiwave/makecal check for apWave-NAMEpy.dat
        Path(str(Path(load.filename("Wave", num=output_name)).with_suffix(""))
             + "py.dat").touch()


def build_dailywave(mjd, *, apred="daily", telescope="apo25m", darkid=None,
                    flatid=None, psfid=None, modelpsf=None, fiberid=None,
                    npoly=4, clobber=False, nowait=False, nofit=False,
                    unlock=False, verbose=False,
                    dependencies=False, nproc=1):
    """Build the daily wavelength solution (apWave-<chip>-<mjd>) for a night.

    ``makecal("dailywave", mjd)`` and ``makecal --dailywave <mjd>`` call
    it.  The daily reduction uses this solution for the night's science
    exposures, which are then shifted to the sky lines.

    :func:`apogee_drp.apred.wave.dailywave` finds the UNe and ThAr arc
    exposures of the 7 nights nearest to ``mjd`` (within 10 days, from
    the exposure list in the raw data directory) and fits them together
    with :func:`~apogee_drp.apred.wave.wavecal`, reusing their apLines
    files.  Arcs without an apLines file are skipped, unless
    ``dependencies`` is set.

    Parameters
    ----------
    mjd : int
        MJD of the night.  Also the output name.
    apred : str, optional, keyword-only
        Reduction version.  Default ``"daily"``.
    telescope : str, optional, keyword-only
        ``"apo25m"`` or ``"lco25m"``.  The first three letters pick the
        observatory.  Default ``"apo25m"``.
    darkid, flatid, psfid, modelpsf, fiberid : optional, keyword-only
        Ignored.  Accepted because ``makecal`` passes them.
    npoly : int, optional, keyword-only
        Order of the wavelength polynomial.  Default 4.
    clobber : bool, optional, keyword-only
        Refit even if the solution exists.  Default False.
    nowait : bool, optional, keyword-only
        Check the lock file continuously instead of every 10 seconds
        (``waittime=0``).  It still waits for another process's lock.
        Default False.
    nofit : bool, optional, keyword-only
        Must be False; only valid for :func:`build_wave`.
    unlock : bool, optional, keyword-only
        Remove a stale lock file before building.  Default False.
    verbose : bool, optional, keyword-only
        Print progress.  Default False.
    dependencies : bool, optional, keyword-only
        Measure the lines of arcs that have no apLines file yet.  Default
        False.
    nproc : int, optional, keyword-only
        Processes for the row fits of :func:`~apogee_drp.apred.wave.wavecal`.
        Default 1 (serial).

    Returns
    -------
    None
        The files are written to disk; see Notes.

    Raises
    ------
    ValueError
        If ``nofit`` is True.
    RuntimeError
        If the solution files were not written (for example, no arcs were
        found near ``mjd``).

    Notes
    -----
    Writes ``<p>Wave-<chip>-<mjd>.fits`` for each chip and an empty
    ``<p>Wave-<mjd>.dat`` marker in ``cal/<instrument>/wave/``.

    Examples
    --------
    >>> from apogee_drp.apred.cal.wavecal import build_dailywave
    >>> build_dailywave(61377, apred="daily", telescope="apo25m")   # doctest: +SKIP
    """
    del darkid, flatid, psfid, modelpsf, fiberid
    if nofit:
        raise ValueError("nofit is meaningful for individual wave solutions only")
    mjd = int(mjd)
    load = apload.ApLoad(apred=apred, telescope=telescope)
    with product_build_lock(
        load, "dailywave", mjd, clobber=clobber, unlock=unlock,
        waittime=(0 if nowait else 10), verbose=verbose,
    ) as (build, _):
        if not build:
            return
        # The fit to the arcs of the nearest nights (wave.dailywave finds
        #  and reduces them)
        wave.dailywave(mjd, observatory=telescope[:3].lower(),
                       apred=apred, npoly=int(npoly), init=False,
                       clobber=clobber, verbose=verbose,
                       dependencies=dependencies, nproc=int(nproc))
        if not load.product_exists("dailywave", mjd):
            raise RuntimeError("Daily wavelength solver did not create all chip products")
        Path(_marker_file(load, mjd)).touch()
