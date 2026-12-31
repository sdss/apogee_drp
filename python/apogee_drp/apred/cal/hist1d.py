"""Quick per-fiber extraction of a night's lit exposures: apHist1D.

The second part of the history step (``makehist``, after the persistence
history of :mod:`.history`).  It runs before ap3d, for every chip at both
sites, and gives each fiber's light in each lit exposure of the night.

Why: ap3d reduces one chip of one exposure at a time, but some corrections
it should make need the light of every fiber in the same exposure, on all
three chips.  The Littrow ghost on chip b is the first: its strength
follows each fiber's total detected light (chips a + b + c), and it has to
be removed from the 2D image, before extraction.  The regular extraction
(ap2d) comes after ap3d, so ap3d cannot use it.

For each chip and night:

1. **The night's lit exposures** (flats, arcs, dome flats, science), from
   the raw files, as for apHist (:func:`.history.list_exposures`).
2. **Their count-rate images** (ADU per read), the same as apHist uses:
   (last read - read 2) / (nread - 2), from the average read difference in
   the .apz file, minus the dark's when the dark exists.  A pixel whose
   last read is at or above the saturation level (55 000 ADU, as ap3d) is
   flagged; for ``fluxsat`` its rate is replaced by its rate before
   saturation, read 2 - read 1.
3. **The traces**: the night's fiber trace calibration (apFiber, all 300
   fiber rows; its ID from the master calibration index).  The night's own
   apPSF is made after this step, so the traces are shifted by the
   vertical offset measured on each exposure: the profile of the image
   across the traces, in a few column blocks, cross-correlated with a comb
   at the trace rows (:func:`trace_shift`).
4. **A boxcar extraction**: the exact pixel overlap with a window of +-3.25
   rows about each trace (6.5 rows; fibers are about 6.7 rows apart, so the
   windows don't overlap), summed over columns 10-2037.  No clipping:
   arc and FPI lines count in full.  Non-finite pixels count in ``nbad``
   and add nothing.
5. **apHist1D-<chip>-<mjd>**, beside apHist in exposures/<instrument>/<mjd>/:
   the exposure table (with the measured shift), ``flux``, ``fluxsat``,
   ``nsat`` and ``nbad`` per exposure and fiber, and optionally each
   exposure's boxcar spectrum.

Rows are in ap1D order (row k is the apFiber's trace k; ap1D row k holds
fiber 300 - k).  The fluxes are the detected light: count rates in ADU per
read, with no flat field, unlike ap1D (which is divided by apFlat and
apFlux).  The ap2D counts of an exposure are the rate times the reads ap3d
counts, which depends on its sampling (about NREAD for up-the-ramp science
exposures, NREAD - 2 for the 5-read dome flats).

Checked on APO 61356 (science 57940013, dome flat 57940010) against
ap1D x apFlux x apFlat along the traces: per-fiber correlation 0.998-0.9995
on every chip; rms of the ratio 1% for the flat, 3-6% for the science
exposure (fibers 100x fainter than their neighbors suffer most from the
boxcar's overlap with the neighbors' wings).

Example
-------
>>> from apogee_drp.utils.apload import ApLoad
>>> load = ApLoad(apred="daily", telescope="lco25m")      # doctest: +SKIP
>>> build_hist1d(60300, "b", load, fiberid=51480002)      # doctest: +SKIP
"""

from __future__ import annotations

import os

import numpy as np
from astropy.table import Table
from scipy.ndimage import maximum_filter1d

from ... import datamodel as dm
from . import history

__all__ = ["aperture", "trace_shift", "quick_extract", "exposure_spectra",
           "build_hist1d", "SATURATION", "HALFWIDTH"]

SATURATION = 55_000.0   # raw ADU; a read at or above it is saturated (as ap3d)
HALFWIDTH = 3.25        # rows each side of the trace; fibers are ~6.7 rows apart
X0, X1 = 10, 2038       # columns summed (as the Littrow ghost prototypes)
SHIFTS = np.arange(-3.2, 3.2001, 0.05)   # trial shifts, rows: under half the fiber spacing
#                                          (a larger shift looks like a smaller one the other way)
BLOCKS = ((200, 264), (600, 664), (1000, 1064), (1400, 1464), (1800, 1864))


def aperture(trace, halfwidth=HALFWIDTH, ny=2048):
    """Rows and weights of a boxcar of +-``halfwidth`` rows about each trace.

    A weight is the overlap of the pixel [r - 0.5, r + 0.5] with the window
    [t - h, t + h], so the window sums to 2h rows at every column whatever
    the trace's fractional row.

    Parameters
    ----------
    trace : (ntrace, nx) array
        Trace row at every column.
    halfwidth : float, optional
        Half width of the window, rows.  Default :data:`HALFWIDTH`.
    ny : int, optional
        Image rows (pixels outside get weight 0).  Default 2048.

    Returns
    -------
    rows : (ntrace, nrow, nx) int
        Image rows of the window pixels (clipped into the image).
    weights : (ntrace, nrow, nx) float32
        Their weights, 0 to 1.
    """
    t = np.asarray(trace, float)[:, None, :]
    nrow = int(np.ceil(2 * halfwidth)) + 2
    lo = np.floor(t - halfwidth + 0.5).astype(int)
    rows = lo + np.arange(nrow)[None, :, None]
    w = np.minimum(rows + 0.5, t + halfwidth) - np.maximum(rows - 0.5, t - halfwidth)
    w = np.clip(w, 0.0, 1.0)
    w[(rows < 0) | (rows >= ny)] = 0.0
    return np.clip(rows, 0, ny - 1), w.astype(np.float32)


def trace_shift(rate, trace, shifts=SHIFTS, blocks=BLOCKS, sigma=1.2):
    """Vertical shift of the traces in one exposure, rows.

    The median of the rate image over each block of columns is
    cross-correlated with a comb of Gaussians (``sigma`` rows) at the trace
    rows, each weighted by the square root of that trace's light; the
    correlations of the blocks are added, and the peak is refined with a
    parabola.

    Parameters
    ----------
    rate : (2048, 2048) array
        Count-rate image.
    trace : (ntrace, 2048) array
        Reference trace rows.
    shifts : array, optional
        Trial shifts, rows.  Default -3.2 to 3.2 in steps of 0.05: a shift of
        half the fiber spacing (3.35 rows) or more can't be told from a
        smaller one the other way.
    blocks : sequence of (x0, x1), optional
        Column blocks used.
    sigma : float, optional
        Width of the comb's Gaussians, rows.  Default 1.2.

    Returns
    -------
    dy : float
        Shift to add to the reference traces (0 if not measured).
    ok : bool
        Whether a peak inside the trial range was found.
    """
    yy = np.arange(rate.shape[0], dtype=float)
    cc = np.zeros(len(shifts))
    # sum_y prof(y) sum_k wt_k G(y - c_k - d) = sum_k wt_k (prof * G)(c_k + d):
    # smooth the profile once, then sample it at the shifted trace rows.
    g = np.exp(-0.5 * (np.arange(-6, 7) / sigma) ** 2)
    for x0, x1 in blocks:
        prof = np.nanmedian(rate[:, x0:x1], axis=1)
        if not np.any(np.isfinite(prof)):
            continue
        prof = np.nan_to_num(prof - np.nanmedian(prof))
        cen = np.median(np.asarray(trace)[:, x0:x1], axis=1)
        # light in each trace: the profile's peak within +-3.5 rows of it
        # (so a shift of up to half the fiber spacing doesn't hide it)
        light = np.interp(cen, yy, maximum_filter1d(prof, 7))
        wt = np.sqrt(np.clip(light, 0, None))
        if not np.any(wt > 0):
            continue
        sm = np.convolve(prof, g, mode="same")
        cc += (wt[None, :] * np.interp(cen[None, :] + shifts[:, None], yy, sm)).sum(1)
    i = int(np.argmax(cc))
    if not np.any(cc > 0) or i == 0 or i == len(shifts) - 1:
        return 0.0, False
    a, b, c = cc[i - 1], cc[i], cc[i + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    return float(shifts[i] + off * (shifts[1] - shifts[0])), True


def quick_extract(rate, trace, *, saturated=None, early=None, halfwidth=HALFWIDTH,
                  spectrum=False):
    """Boxcar fluxes of every trace in one count-rate image.

    Parameters
    ----------
    rate : (2048, 2048) array
        Count rate, ADU per read.
    trace : (ntrace, 2048) array
        Trace rows (already shifted for this exposure).
    saturated : (2048, 2048) bool array, optional
        Saturated pixels.  Default none.
    early : (2048, 2048) array, optional
        Rate before saturation (read 2 - read 1), used for the saturated
        pixels in ``fluxsat``.  Default: ``rate`` itself.
    halfwidth : float, optional
        Window half width, rows.
    spectrum : bool, optional
        Also return the boxcar spectra.  Default False.

    Returns
    -------
    dict
        ``flux``, ``fluxsat`` (ntrace,) float32, ADU per read summed over
        columns 10-2037; ``nsat``, ``nbad`` (ntrace,) int16, saturated and
        non-finite pixels with weight > 0.5 there; with ``spectrum``,
        ``spec`` (ntrace, 2048) float32.
    """
    rows, w = aperture(trace, halfwidth, rate.shape[0])
    cols = np.broadcast_to(np.arange(rate.shape[1]), rows.shape)
    v = rate[rows, cols]
    bad = ~np.isfinite(v)
    v = np.where(bad, 0.0, v)
    spec = (w * v).sum(1)
    xs = slice(X0, X1)
    big = w[:, :, xs] > 0.5
    out = dict(flux=spec[:, xs].sum(1).astype(np.float32),
               nbad=(bad[:, :, xs] & big).sum((1, 2)).astype(np.int16))
    if saturated is not None:
        s = saturated[rows, cols]
        ve = v if early is None else np.where(s, np.nan_to_num(early[rows, cols]), v)
        out["fluxsat"] = (w * ve)[:, :, xs].sum((1, 2)).astype(np.float32)
        out["nsat"] = (s[:, :, xs] & big).sum((1, 2)).astype(np.int16)
    else:
        out["fluxsat"] = out["flux"].copy()
        out["nsat"] = np.zeros(len(spec), np.int16)
    if spectrum:
        out["spec"] = spec.astype(np.float32)
    return out


def exposure_spectra(filename, trace, dark_cube=None, *, saturation=SATURATION,
                     spectrum=False):
    """Quick extraction of one raw exposure (one chip).

    Parameters
    ----------
    filename : str
        Raw .apz file.
    trace : (ntrace, 2048) array
        Reference trace rows (apFiber).
    dark_cube : (nread, 2048, 2048) array, optional
        Dark ramp to subtract from the rate.
    saturation : float, optional
        Raw ADU at which a read is saturated.  Default 55 000.
    spectrum : bool, optional
        Also return the boxcar spectra.

    Returns
    -------
    dict
        As :func:`quick_extract`, plus ``dy``, ``dyok`` (the measured trace
        shift) and ``nread``.  An exposure with fewer than 3 reads gives
        zero fluxes and ``dyok`` False.
    """
    parts = history.apz_parts(filename, read1=True)
    ntrace = len(trace)
    if parts is None:
        out = dict(flux=np.zeros(ntrace, np.float32), fluxsat=np.zeros(ntrace, np.float32),
                   nsat=np.zeros(ntrace, np.int16), nbad=np.zeros(ntrace, np.int16),
                   dy=0.0, dyok=False, nread=0)
        if spectrum:
            out["spec"] = np.zeros((ntrace, 2048), np.float32)
        return out
    nread = parts["nread"]
    rate = history._rate_from_parts(parts, dark_cube)
    # The last read, from read 1 and the average read difference
    last = parts["read1"] + parts["average"] * (nread - 1)
    saturated = last >= saturation
    dy, ok = trace_shift(rate, trace)
    out = quick_extract(rate, np.asarray(trace, float) + dy, saturated=saturated,
                        early=parts["first"], spectrum=spectrum)
    out.update(dy=dy, dyok=ok, nread=nread)
    return out


def build_hist1d(mjd, chip, load, *, fiberid, dark=None, spectrum=False, clobber=False,
                 verbose=False):
    """Make apHist1D-<chip>-<mjd>: the quick extraction of a night's lit exposures.

    Parameters
    ----------
    mjd : int
        Night.
    chip : str
        'a', 'b' or 'c'.
    load : ApLoad
        Reduction version and telescope.
    fiberid : int
        apFiber ID of the night's traces (:func:`.history.night_fiber`).
    dark : int, optional
        apDark ID whose ramp is subtracted from the rates (left out if the
        file doesn't exist yet).
    spectrum : bool, optional
        Also save each exposure's boxcar spectrum (about 1 MB each,
        compressed).  Default False.
    clobber : bool, optional
        Remake the file if it exists.  Default False.
    verbose : bool, optional
        Print progress.

    Returns
    -------
    list of str
        The file written (empty if it existed and not ``clobber``).

    Raises
    ------
    FileNotFoundError
        If the apFiber file doesn't exist.
    """
    outfile = load.filename("Hist1D", mjd=mjd, chip=chip)
    if os.path.exists(outfile) and not clobber:
        if verbose:
            print(f"{outfile} exists; skipping")
        return []
    fiberfile = load.filename("Fiber", num=int(fiberid), chip=chip)
    if not os.path.exists(fiberfile):
        raise FileNotFoundError(f"apFiber {fiberfile} not found")
    trace = np.asarray(dm.read_files("Fiber", fiberfile).trace, float)

    rawdir = os.path.dirname(load.filename("R", num=0, mjd=mjd, chip=chip))
    prefix = "ap" if load.instrument == "apogee-n" else "as"
    exposures = history.list_exposures(rawdir, chip, prefix=prefix)
    lit = exposures[exposures["LIT"]] if len(exposures) else exposures

    dark_cube = None
    if dark is not None:
        darkfile = load.filename("Dark", num=dark, chip=chip)
        if os.path.exists(darkfile):
            from ..ap3d import read_calibrations
            dark_cube = read_calibrations(dark=darkfile)["dark"]
        else:
            if verbose:
                print(f"hist1d {mjd} {chip}: {darkfile} not found; rates not dark-subtracted")
            dark = None

    res = [exposure_spectra(row["FILE"], trace, dark_cube, spectrum=spectrum) for row in lit]
    names = ["NUM", "IMAGETYP", "TSTART", "NREAD"]
    tab = Table([lit[n] for n in names], names=names) if len(lit) else \
        Table(names=names, dtype=[int, str, float, int])
    tab["DY"] = np.array([r["dy"] for r in res], np.float32)
    tab["DYOK"] = np.array([r["dyok"] for r in res], bool)
    out = dm.QuickSpectra(exposures=tab)
    if res:
        out.flux = np.array([r["flux"] for r in res], np.float32)
        out.fluxsat = np.array([r["fluxsat"] for r in res], np.float32)
        out.nsat = np.array([r["nsat"] for r in res], np.int16)
        out.nbad = np.array([r["nbad"] for r in res], np.int16)
        if spectrum:
            out.spec = [r["spec"] for r in res]
    h = out.header
    h["CHIP"] = chip
    h["MJD"] = int(mjd)
    h["FIBERID"] = (int(fiberid), "apFiber ID of the traces")
    h["DARKID"] = (-1 if dark is None else int(dark), "apDark ID subtracted")
    h["HALFWID"] = (HALFWIDTH, "boxcar half width, rows")
    h["XRANGE"] = (f"{X0}-{X1 - 1}", "columns summed")
    h["SATLEVEL"] = (SATURATION, "raw ADU at which a read is saturated")
    h["FLUXUNIT"] = ("ADU/read", "count rate, no flat field")
    if verbose:
        print(f"hist1d {mjd} {chip}: {len(res)} lit exposures")
    return dm.write_files(out, "Hist1D", outfile)
