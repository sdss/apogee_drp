"""Measure the LSF wing of an era from its own arc and airglow frames.

The master LSF (:func:`apogee_drp.apred.cal.lsf.build_lsf`) holds the wing of
every fiber at one per-chip value: a Lorentzian of fraction ``f`` and half
width ``gamma`` (native pixels) around the Gauss-Hermite core.  This module
measures those values for an LSF era:

1. **Arc windows** from the era's multiwave arc ap1Ds: bright lines with no
   other line above 3% of their peak within +-80 px, 121-px windows.
2. **Airglow windows** from sky fibers: every fiber of the LSF sky frame plus
   the SKY fibers (configuration fiber map) of a few science exposures,
   isolated lines of the clean airglow list, 33-px windows.
3. **gamma** per chip: the median of free per-line fits to the arc lines
   (H6 core, H1 tied, H2 = 0, linear background).
4. **f** per chip at S/N 100: in bins of line peak S/N, each line keeps its
   own core and the bin shares one ``f`` (gamma fixed), scanned on a grid;
   then ``f = f0 + f1 log10(S/N / 100)`` across arc and airglow bins with
   reduced chi^2 < 3.  ``f0`` is the wing.  The fitted fraction rises with
   S/N (about x2 from S/N 100 to 300 on chip a), so S/N 100 is fixed by
   definition, matching ``data/lsf/shared_wing.json``.

Checks fall back, per chip, to the era's ``shared_wing.json`` entry.  The
measurement was developed with scratch scripts on the APO 60916+ era
(2026-12, fraction 0.075 / 0.09 / 0.09, gamma 1.30 / 1.67 / 1.07 px).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.optimize import least_squares

from .calibration_lsf import edge_profile

CHIPS = ("a", "b", "c")
LORENTZIAN = 2
HORDER = 6
#: Hard bad bits (BADPIX .. BADERR, NOT_ENOUGH_PSF); persistence bits are kept.
BAD_BITS = sum(1 << i for i in (0, 1, 2, 3, 4, 5, 6, 7, 14, 15))
ARC_BAD_BITS = 0b0100000001111111
ARC_HALF = 60
ARC_MIN_HEIGHT = 2e4
AIR_HALF = 16
AIR_MIN_SNR = 15.0
FLOOR = 0.005                       # model-error floor, fraction of the data
GAMMA_GRID = (0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)
F_GRID = np.round(np.arange(0.0, 0.3001, 0.025), 4)
SNR_BINS = (0.0, 75.0, 150.0, 300.0, 600.0, 1e9)
NPER_BIN = 300                      # lines per S/N bin in the stacked fits
MIN_BIN_LINES = 15
MAX_RED_CHI2 = 3.0
TARGET_SNR = 100.0
TARGET_RANGE = (50.0, 200.0)        # a bin here is needed for f at S/N 100
MIN_FIT_SNR = 50.0                  # fainter bins are not used for f
F_LIMITS = (0.0, 0.3)
GAMMA_LIMITS = (0.5, 4.0)
NO_WING_F = 0.01                    # below this f, gamma is not measured


# ---------------------------------------------------------------- windows
@dataclass
class Windows:
    """Line windows of one chip, normalised by the line peak.

    ``off`` (n, m) pixel offsets from the line centre; ``y`` and ``e`` the
    normalised flux and error; ``v`` valid pixels; ``sep`` doublet
    separation (px, 0 for single lines); ``fiber`` 1-300; ``source`` "arc"
    or "air"; ``snr`` the peak S/N (1/e at the centre pixel).
    """

    off: list = field(default_factory=list)
    y: list = field(default_factory=list)
    e: list = field(default_factory=list)
    v: list = field(default_factory=list)
    sep: list = field(default_factory=list)
    fiber: list = field(default_factory=list)
    source: list = field(default_factory=list)

    def add(self, other: "Windows") -> None:
        for name in ("off", "y", "e", "v", "sep", "fiber", "source"):
            getattr(self, name).extend(getattr(other, name))

    def __len__(self) -> int:
        return len(self.y)

    @property
    def snr(self) -> np.ndarray:
        return np.array([1.0 / e[np.argmin(np.abs(o))] for o, e in zip(self.off, self.e)])

    def count(self, lo=75.0, hi=150.0, source=None) -> int:
        """Number of windows with lo <= peak S/N < hi (optionally one source)."""
        if not len(self):
            return 0
        s = self.snr
        keep = (s >= lo) & (s < hi)
        if source is not None:
            keep &= np.array(self.source) == source
        return int(keep.sum())


def _rows(flux):
    flux = np.asarray(flux)
    return flux if flux.shape[0] == 300 else flux.T


def _arc_peaks(f, e, ok):
    s = np.where(ok, f, np.nan)
    base = np.nanmedian(s)
    loc = (s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] - base > 5 * e[1:-1])
    p = np.flatnonzero(loc) + 1
    return p, s[p] - base


def arc_windows(flux, err, mask, *, half=ARC_HALF, min_height=ARC_MIN_HEIGHT,
                rows=None) -> Windows:
    """Bright, isolated arc-lamp lines of one chip.

    A line is kept if no other detected line within +-(half+20) px is above
    3% of its peak; pixels within 6 px of weaker neighbours are masked, the
    median level at 45 < |x| <= half is subtracted, and the window is
    normalised by a log-parabola peak through the three brightest pixels.

    Parameters
    ----------
    flux, err, mask : array, (300, npix) or (npix, 300)
        One extracted arc frame (ap1D) chip.
    half : int, optional
        Half width of the windows.  Default 60.
    min_height : float, optional
        Smallest line peak above the median level.  Default 2e4.
    rows : iterable of int, optional
        Rows (0-299) to use.  Default all.

    Returns
    -------
    Windows
    """
    F, E, M = (_rows(np.asarray(a)) for a in (flux, err, mask))
    F, E = F.astype(float), E.astype(float)
    M = M.astype(np.int64)
    x = np.arange(-half, half + 1)
    out = Windows()
    npix = F.shape[1]
    for row in (range(300) if rows is None else rows):
        f, e, m = F[row], E[row], M[row]
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & ((m & ARC_BAD_BITS) == 0)
        if ok.sum() < npix // 4:
            continue
        p, ht = _arc_peaks(f, e, ok)
        for pp, hh in zip(p, ht):
            if pp - half < 0 or pp + half >= npix or hh < min_height:
                continue
            d = p - pp
            near = (np.abs(d) <= half + 20) & (d != 0)
            if np.any(ht[near] > 0.03 * hh):
                continue
            win = slice(pp - half, pp + half + 1)
            y, v = f[win].copy(), ok[win].copy()
            if not v[half - 4:half + 5].all():
                continue
            for q in d[(np.abs(d) <= half + 6) & (d != 0)]:
                v &= np.abs(x - q) > 6
            far = v & (np.abs(x) > 45)
            if far.sum() < 10:
                continue
            y -= np.median(y[far])
            k = np.argmax(y[half - 3:half + 4]) + half - 3
            a, b, c = np.log(np.clip(y[k - 1:k + 2], 1e-30, None))
            den = a - 2 * b + c
            if not den < 0:
                continue
            dx = 0.5 * (a - c) / den
            amp = np.exp(b - 0.25 * (a - c) * dx)
            centre = x[k] + dx
            if not (np.isfinite(centre) and abs(centre) < 1 and amp > 0):
                continue
            out.off.append(x - centre)
            out.y.append(y / amp)
            out.e.append(e[win] / amp)
            out.v.append(v)
            out.sep.append(0.0)
            out.fiber.append(300 - row)
            out.source.append("arc")
    return out


def read_catalog(path, uselsf=True) -> Table:
    """An airglow line list (``data/skylines`` format).

    With ``uselsf`` (default) only USELSF lines: the targets.  Use
    ``uselsf=False`` for the neighbours, so every catalogue line near a
    target is rejected or masked (as #22's window selection).
    """
    cat = Table.read(str(path), format="ascii.commented_header")
    return cat[np.asarray(cat["USELSF"]) == 1] if uselsf else cat


def line_shift(flux, err, wave, lines, *, rows=None, search=8.0, step=0.05,
               isolation=None, sigma=1.3):
    """Offset (px) of the observed airglow spectrum from its catalogue
    positions on the wavelength solution of one chip.

    The rows are cross-correlated with a model of the catalogue lines
    (Gaussians of width ``sigma``, weighted by ``EMISSION`` when given) over
    lags of +-``search`` px; the summed correlation peak is the shift.  The
    wavelengths of an exposure can be off by a pixel or more (dithers,
    drifts); the windows are cut around the shifted positions.

    Parameters
    ----------
    flux, err, wave : array, (300, npix) or (npix, 300)
    lines : Table
        Catalogue (``WAVE``, optional ``EMISSION``).  The full list is best.
    rows : iterable of int, optional
        Rows to use.  Default all.
    search, step : float, optional
        Lag range and step.  Defaults 8 and 0.05 px.
    isolation : Table, optional
        If given, used instead of ``lines`` for the model (the fuller list).
    sigma : float, optional
        Model line width.  Default 1.3 px.

    Returns
    -------
    shift : float
        0 if no row has a finite solution.
    """
    F, E, WV = (_rows(np.asarray(a)).astype(float) for a in (flux, err, wave))
    cat = lines if isolation is None else isolation
    lam = np.asarray(cat["WAVE"], float)
    amp = (np.asarray(cat["EMISSION"], float) if "EMISSION" in cat.colnames
           else np.ones(len(lam)))
    amp = np.sqrt(np.clip(amp, 0, None))           # keep the brightest from dominating
    npix = F.shape[1]
    pix = np.arange(npix, dtype=float)
    lags = np.arange(-search, search + step / 2, step)
    total = np.zeros(len(lags))
    used = 0
    for row in (range(300) if rows is None else rows):
        w = WV[row]
        y = F[row]
        if not (np.isfinite(w).all() and np.ptp(w) > 0):
            continue
        good = np.isfinite(y)
        if good.sum() < npix // 2:
            continue
        y = np.where(good, y - np.nanmedian(y), 0.0)
        y = np.clip(y, 0, np.nanpercentile(y, 99.9))
        order = np.argsort(w)
        inr = (lam > w.min()) & (lam < w.max())
        pos = np.interp(lam[inr], w[order], pix[order])
        if len(pos) == 0:
            continue
        near = [np.flatnonzero(np.abs(pix - q) < search + 4 * sigma) for q in pos]
        for k, lag in enumerate(lags):
            acc = 0.0
            for q, a, idx in zip(pos, amp[inr], near):
                acc += a * np.dot(y[idx], np.exp(-0.5 * ((pix[idx] - q - lag) / sigma) ** 2))
            total[k] += acc
        used += 1
    if not used or not np.any(total > 0):
        return 0.0
    k = int(np.argmax(total))
    if 0 < k < len(lags) - 1:
        a, b, c = total[k - 1:k + 2]
        den = a - 2 * b + c
        if den < 0:
            return float(lags[k] + 0.5 * (a - c) / den * step)
    return float(lags[k])


def airglow_windows(flux, err, mask, wave, targets: Table, neighbours: Table, *,
                    rows=None, half=AIR_HALF, min_snr=AIR_MIN_SNR,
                    shift=None, recentre=1) -> Windows:
    """Isolated airglow lines of one chip in the given fiber rows.

    Lines of ``targets`` (the clean list) within 6 px of another
    ``neighbours`` line are rejected; pixels within 4 px of neighbours inside
    the window (+5 px) are masked.  The window must be at least half valid
    with a valid core, the median is subtracted and it is normalised by the
    peak; lines below ``min_snr`` are dropped.

    Parameters
    ----------
    flux, err, mask, wave : array, (300, npix) or (npix, 300)
        One extracted sky exposure chip with its wavelengths (ap1D HDU 4).
    targets, neighbours : Table
        Clean and full USELSF airglow lists (:func:`read_catalog`).
    rows : iterable of int, optional
        Rows (0-299) to use, e.g. the SKY fibers.  Default all.
    half : int, optional
        Half width of the windows.  Default 16.
    min_snr : float, optional
        Smallest peak S/N.  Default 15.
    shift : float, optional
        Pixel offset of the lines from their catalogue positions.  Default:
        measured (:func:`line_shift`) on the same rows.
    recentre : int, optional
        Each window is centred on the observed peak within this many pixels
        of the shifted catalogue position.  Default 1.

    Returns
    -------
    Windows
    """
    if shift is None:
        shift = line_shift(flux, err, wave, targets, rows=rows, isolation=neighbours)
    F, E, M, WV = (_rows(np.asarray(a)) for a in (flux, err, mask, wave))
    F, E, WV = F.astype(float), E.astype(float), WV.astype(float)
    M = M.astype(np.int64)
    npix = F.shape[1]
    pix = np.arange(npix)
    twave = np.asarray(targets["WAVE"], float)
    nwave = np.asarray(neighbours["WAVE"], float)
    out = Windows()
    for row in (range(300) if rows is None else rows):
        w = WV[row]
        if not np.isfinite(w).all() or np.ptp(w) <= 0:
            continue
        order = np.argsort(w)
        inr = (nwave > w.min()) & (nwave < w.max())
        npos = np.interp(nwave[inr], w[order], pix[order]) + shift
        tin = (twave > w.min()) & (twave < w.max())
        tsub = targets[tin]
        tpos = np.interp(twave[tin], w[order], pix[order]) + shift
        f, e, m = F[row], E[row], M[row]
        for k, pos in enumerate(tpos):
            if pos < half + 2 or pos > npix - half - 3:
                continue
            other = np.abs(npos - pos)
            other = other[other > 0.05]          # the line itself
            if other.size and other.min() < 6:
                continue
            # Recentre on the observed peak (within +-recentre px): exposures
            # move by a pixel or more against their wavelength solution.
            kk = int(np.rint(pos)) + np.arange(-recentre - 1, recentre + 2)
            seg = f[kk]
            good = np.isfinite(seg) & ((m[kk] & BAD_BITS) == 0)
            if not good.all():
                continue
            j = int(np.argmax(seg[1:-1])) + 1
            if j in (1, len(seg) - 2):
                continue            # peak at the edge: not this line
            a, b, c = seg[j - 1:j + 2]
            den = a - 2 * b + c
            if not den < 0:
                continue
            moved = kk[j] + 0.5 * (a - c) / den - pos
            pos = pos + moved
            if pos < half + 2 or pos > npix - half - 3:
                continue
            p = int(np.rint(pos)) + np.arange(-half, half + 1)
            valid = (np.isfinite(f[p]) & np.isfinite(e[p]) & (e[p] > 0) & (e[p] < 1e5)
                     & ((m[p] & BAD_BITS) == 0))
            for nb in npos[(np.abs(npos - pos + moved) > 0.05)
                           & (np.abs(npos - pos + moved) < half + 5)] + moved:
                valid &= np.abs(p - nb) > 4.0
            if valid.sum() < len(p) * 0.5 or not np.all(valid[half - 2:half + 3]):
                continue
            bg = np.median(f[p][valid])
            peak = np.max(f[p[half - 3:half + 4]]) - bg
            if not peak > 0 or peak / max(float(np.median(e[p][valid])), 1.0) < min_snr:
                continue
            sep = 0.0
            if int(tsub["DOUBLET"][k]):
                pw = pos - shift - moved
                disp = abs(np.interp(pw + 0.5, pix, w) - np.interp(pw - 0.5, pix, w))
                sep = float(tsub["DBL_WSEP"][k]) / disp
            out.off.append(p - pos)
            out.y.append((f[p] - bg) / peak)
            out.e.append(e[p] / peak)
            out.v.append(valid)
            out.sep.append(sep)
            out.fiber.append(300 - row)
            out.source.append("air")
    return out


def sky_rows(confsummary, reader=None) -> np.ndarray:
    """ap1D rows (0-299) of the APOGEE SKY fibers of a configuration.

    Parameters
    ----------
    confsummary : str or Path
        The configuration's confSummary file (``ApLoad.filename(
        'confSummary', configid=...)``).

    Returns
    -------
    rows : ndarray of int
        ``300 - fiberId`` for fibers with objType SKY (categories SKY,
        SKY_APOGEE, SKY_BOSS) on the APOGEE spectrograph.
    reader : callable, optional
        Reads the file into ``{"fiberdata": ...}``.  Default
        :func:`apogee_drp.utils.plugmap.load`.
    """
    if reader is None:
        from .plugmap import load as reader
    data = reader(str(confsummary))["fiberdata"]
    fid = np.asarray(data["fiberId"], int)
    keep = ((np.char.strip(np.asarray(data["objType"]).astype(str)) == "SKY")
            & (np.asarray(data["spectrographId"]) == 2) & (fid >= 1) & (fid <= 300))
    return np.unique(300 - fid[keep])


# ---------------------------------------------------------------- fits
def _profile(off, centres, core, f, gamma):
    fields = np.array([core[0], *core[1:], f, gamma], float)[:, None]
    return edge_profile((off - 0.5)[None, :], (off + 0.5)[None, :],
                        np.asarray(centres, float), fields, HORDER,
                        centred=True, wing_type=LORENTZIAN)


def _line_model(p, off, sep, f, gamma):
    """p = amp, dc, sigma, H3..H6, bg0, bg1."""
    amp, dc, *rest = p
    core = rest[:HORDER - 1]
    bg0, bg1 = rest[-2], rest[-1]
    if sep:
        prof = 0.5 * _profile(off, [dc - sep / 2, dc + sep / 2], core, f, gamma).sum(0)
    else:
        prof = _profile(off, [dc], core, f, gamma)[0]
    return amp * prof + bg0 + bg1 * off / 16.0


_P0 = [2.6, 0.0, 1.2] + [0.0] * (HORDER - 2) + [0.0, 0.0]
_LO = [0.05, -1.0, 0.4] + [-0.5] * (HORDER - 2) + [-1.0, -0.5]
_HI = [50.0, 1.0, 4.0] + [0.5] * (HORDER - 2) + [1.0, 0.5]


def _data(window):
    off, y, e, v, sep = window
    err = np.sqrt(e ** 2 + (FLOOR * np.clip(y, 0, None)) ** 2)
    return off[v], y[v], err[v], float(sep)


def fit_arc_line(window):
    """Free fit of one line: core, fraction f and half width gamma.

    gamma is first scanned on :data:`GAMMA_GRID` (f free), then freed from
    the best grid point.

    Parameters
    ----------
    window : tuple
        (off, y, e, v, sep) of one window.

    Returns
    -------
    dict
        ``f``, ``gamma``, ``chi2``, ``npix``.
    """
    o, y, err, sep = _data(window)
    best = None
    for g in GAMMA_GRID:
        r = least_squares(
            lambda q: (_line_model(np.delete(q, 3 + HORDER - 2), o, sep,
                                   q[3 + HORDER - 2], g) - y) / err,
            np.insert(_P0, 3 + HORDER - 2, 0.08),
            bounds=(np.insert(_LO, 3 + HORDER - 2, 0.0), np.insert(_HI, 3 + HORDER - 2, 0.6)))
        if best is None or r.cost < best[0]:
            best = (r.cost, g, r.x)
    _, g0, x0 = best
    ifr = 3 + HORDER - 2
    start = np.concatenate([x0[:ifr + 1], [g0], x0[ifr + 1:]])
    lo = np.concatenate([np.insert(_LO, ifr, 0.0)[:ifr + 1], [0.1], _LO[ifr:]])
    hi = np.concatenate([np.insert(_HI, ifr, 0.6)[:ifr + 1], [15.0], _HI[ifr:]])
    r = least_squares(
        lambda q: (_line_model(np.concatenate([q[:ifr], q[ifr + 2:]]), o, sep,
                               q[ifr], q[ifr + 1]) - y) / err,
        np.clip(start, lo, hi), bounds=(lo, hi))
    return dict(f=float(r.x[ifr]), gamma=float(r.x[ifr + 1]), chi2=float(2 * r.cost),
                npix=int(len(y)))


def chi2_curve(args):
    """chi^2 of one line on :data:`F_GRID` with gamma fixed, core free.

    Parameters
    ----------
    args : tuple
        (window, gamma).

    Returns
    -------
    curve : list of float
    dof : int
    """
    window, gamma = args
    o, y, err, sep = _data(window)
    p0 = list(_P0)
    p0[0] = 1.0 / 0.33
    out = []
    for f in F_GRID:
        r = least_squares(lambda p: (_line_model(p, o, sep, f, gamma) - y) / err,
                          p0, bounds=(_LO, _HI))
        out.append(float(2 * r.cost))
        p0 = list(np.clip(r.x, _LO, _HI))
    return out, len(y) - len(p0)


def _grid_minimum(curve):
    k = int(np.argmin(curve))
    if 0 < k < len(F_GRID) - 1:
        y0, y1, y2 = curve[k - 1:k + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            return float(F_GRID[k] + 0.5 * (y0 - y2) / den * (F_GRID[1] - F_GRID[0]))
    return float(F_GRID[k])


def _curve_error(curve):
    """Half width (in f) where the summed chi^2 rises by 1 from its minimum,
    on the side(s) the grid allows (one-sided at an edge)."""
    d = np.asarray(curve) - np.min(curve)
    k = int(np.argmin(d))
    widths = []
    for direction in (-1, 1):
        j = k
        while 0 <= j + direction < len(d) and d[j + direction] < 1.0:
            j += direction
        if 0 <= j + direction < len(d):
            lo, hi = d[j], d[j + direction]
            frac = (1.0 - lo) / (hi - lo) if hi > lo else 0.0
            widths.append(abs(F_GRID[j] + frac * (F_GRID[j + direction] - F_GRID[j]) - F_GRID[k]))
    return float(max(widths)) if widths else float(F_GRID[-1] - F_GRID[0])


def _map(func, jobs, nproc):
    if nproc and nproc > 1 and len(jobs) > 1:
        with Pool(int(nproc)) as pool:
            return pool.map(func, jobs, chunksize=4)
    return [func(j) for j in jobs]


def _jobs(win: Windows, idx):
    return [(win.off[i], win.y[i], win.e[i], win.v[i], win.sep[i]) for i in idx]


def stacked_bins(win: Windows, gamma: float, *, rng, nproc=1, nper=NPER_BIN,
                 nboot=200) -> list:
    """Shared-f fit per (source, peak-S/N bin) with gamma fixed.

    Parameters
    ----------
    win : Windows
        Arc and/or airglow windows of one chip.
    gamma : float
        Lorentzian half width (px).
    rng : numpy.random.Generator
        For thinning bins to ``nper`` lines and the bootstrap.
    nproc : int, optional
        Processes.  Default 1.
    nper : int, optional
        Most lines per bin.  Default 300.
    nboot : int, optional
        Bootstrap resamplings for the error.  Default 200.

    Returns
    -------
    rows : list of dict
        ``source``, ``snr_lo``, ``snr_hi``, ``n``, ``med_snr``, ``f``,
        ``f_err``, ``red_chi2``, ``dchi2_f0``; bins with fewer than 15 lines
        are skipped.
    """
    if not len(win):
        return []
    snr = win.snr
    source = np.array(win.source)
    rows = []
    for src in ("arc", "air"):
        for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
            idx = np.flatnonzero((source == src) & (snr >= lo) & (snr < hi))
            if len(idx) < MIN_BIN_LINES:
                continue
            if len(idx) > nper:
                idx = np.sort(rng.choice(idx, nper, replace=False))
            res = _map(chi2_curve, [(j, gamma) for j in _jobs(win, idx)], nproc)
            chi = np.array([r[0] for r in res])
            dof = np.array([r[1] for r in res])
            total = chi.sum(0)
            boot = [_grid_minimum(chi[rng.integers(0, len(idx), len(idx))].sum(0))
                    for _ in range(nboot)]
            rows.append(dict(
                source=src, snr_lo=float(lo), snr_hi=float(hi), n=int(len(idx)),
                med_snr=float(np.median(snr[idx])), f=_grid_minimum(total),
                f_err=float(max(np.std(boot), _curve_error(total), 1e-3)),
                red_chi2=float(np.median(chi.min(1) / np.maximum(dof, 1))),
                dchi2_f0=float(total[0] - total.min())))
    return rows


def f_at_snr(rows, target=TARGET_SNR):
    """f at S/N ``target`` from the stacked bins.

    Uses bins with reduced chi^2 < 3 and median S/N >= 50 (fainter bins
    give f = 0 whatever the wing).  Each bin's error is the larger of the
    bootstrap spread and the Delta chi^2 = 1 width, so a bin at the grid
    edge keeps a usable error.  With two or more such bins and one inside
    :data:`TARGET_RANGE`, a weighted straight line in log10(S/N / target),
    its error scaled up by the line's reduced chi^2 when above 1; with only
    bins inside the range, their weighted mean.  Otherwise None (an
    extrapolation is not trusted).

    Returns
    -------
    (f0, f0_err, f1) or None
    """
    good = [r for r in rows if r["red_chi2"] < MAX_RED_CHI2 and np.isfinite(r["f"])
            and r["med_snr"] >= MIN_FIT_SNR]
    if not good:
        return None
    s = np.array([r["med_snr"] for r in good])
    f = np.array([r["f"] for r in good])
    w = 1.0 / np.array([r["f_err"] for r in good]) ** 2
    inside = (s >= TARGET_RANGE[0]) & (s <= TARGET_RANGE[1])
    if not inside.any():
        return None
    x = np.log10(s / target)
    if len(good) >= 2 and np.ptp(x) > 0.1:
        A = np.vstack([np.ones_like(x), x]).T * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A, f * np.sqrt(w), rcond=None)
        cov = np.linalg.inv(A.T @ A)
        scale = 1.0
        if len(good) > 2:
            resid = (f - coef[0] - coef[1] * x) * np.sqrt(w)
            scale = max(1.0, float(np.sqrt(np.sum(resid ** 2) / (len(good) - 2))))
        return float(coef[0]), float(scale * np.sqrt(cov[0, 0])), float(coef[1])
    mean = float(np.sum(w[inside] * f[inside]) / np.sum(w[inside]))
    return mean, float(1.0 / np.sqrt(np.sum(w[inside]))), 0.0


# ---------------------------------------------------------------- per era
@dataclass
class WingResult:
    """Per-chip wing of an era.

    ``wing`` (3, 2): (fraction, half width) per chip, the values to hold;
    ``source`` per chip: "measured" or "table"; ``table`` the era's
    ``shared_wing.json`` values; ``bins`` the stacked-fit rows.
    """

    wing: np.ndarray
    wing_err: np.ndarray
    source: list
    table: np.ndarray
    narc: list
    nair: list
    slope: list
    gamma_range: list
    warnings: list
    bins: list
    science_exposures: list = field(default_factory=list)

    def summary(self) -> dict:
        """JSON-serialisable summary (for the calibration provenance)."""
        return dict(wing=self.wing.tolist(), wing_err=self.wing_err.tolist(),
                    source=list(self.source), table=self.table.tolist(),
                    narc=[int(n) for n in self.narc], nair=[int(n) for n in self.nair],
                    slope=[None if not np.isfinite(x) else float(x) for x in self.slope],
                    warnings=list(self.warnings), bins=self.bins,
                    science_exposures=[int(n) for n in self.science_exposures])

    def header_cards(self) -> dict:
        """apLSF primary-header keywords (same in every chip file)."""
        cards = {"WINGTYPE": (LORENTZIAN, "LSF wing profile (2 = Lorentzian)"),
                 "WNSCI": (len(self.science_exposures), "science exposures for airglow")}
        for c, chip in enumerate(CHIPS):
            u = chip.upper()
            cards[f"WINGF_{u}"] = (round(float(self.wing[c, 0]), 5), f"wing fraction chip {chip}, S/N 100")
            cards[f"WINGFE_{u}"] = (round(float(self.wing_err[c, 0]), 5), f"its error, chip {chip}")
            cards[f"WINGG_{u}"] = (round(float(self.wing[c, 1]), 4), f"wing HWHM (px) chip {chip}")
            cards[f"WINGGE_{u}"] = (round(float(self.wing_err[c, 1]), 4), f"its error, chip {chip}")
            cards[f"WSRC_{u}"] = (self.source[c], f"wing source chip {chip}")
            cards[f"WNARC_{u}"] = (int(self.narc[c]), f"arc lines, chip {chip}")
            cards[f"WNAIR_{u}"] = (int(self.nair[c]), f"airglow lines, chip {chip}")
            cards[f"WWARN_{u}"] = (self.warnings[c][:60] or "none", f"wing check, chip {chip}")
        return cards

    def hdu(self) -> fits.BinTableHDU:
        """The ``WING`` extension: one row per chip and stacked bin."""
        if self.bins:
            table = Table(rows=[(r["chip"], r["source"], r["snr_lo"], r["snr_hi"], r["n"],
                                 r["med_snr"], r["f"], r["f_err"], r["red_chi2"])
                                for r in self.bins],
                          names=("CHIP", "SOURCE", "SNR_LO", "SNR_HI", "N", "MED_SNR",
                                 "F", "F_ERR", "RED_CHI2"))
        else:
            table = Table(names=("CHIP", "SOURCE", "SNR_LO", "SNR_HI", "N", "MED_SNR",
                                 "F", "F_ERR", "RED_CHI2"),
                          dtype=("U1", "U3", float, float, int, float, float, float, float))
        hdu = fits.table_to_hdu(table)
        hdu.header["EXTNAME"] = "WING"
        for key, value in self.header_cards().items():
            hdu.header[key] = value
        for c, chip in enumerate(CHIPS):
            lo, hi = self.gamma_range[c]
            for key, value, comment in (
                    (f"WSLOPE_{chip.upper()}", self.slope[c], f"df/dlog10(S/N), chip {chip}"),
                    (f"WG16_{chip.upper()}", lo, "arc gamma 16th percentile"),
                    (f"WG84_{chip.upper()}", hi, "arc gamma 84th percentile")):
                if value is not None and np.isfinite(value):
                    hdu.header[key] = (round(float(value), 5), comment)
        return hdu


def measure_wing(arc: Sequence[Windows], air: Sequence[Windows], table, *,
                 nproc=1, seed=11, max_arc_lines=600, min_arc_lines=50) -> WingResult:
    """Measure the wing of each chip from its arc and airglow windows.

    Parameters
    ----------
    arc, air : sequence of 3 Windows
        Per chip.
    table : array (3, 2)
        The era's ``shared_wing.json`` values: the fallback and the
        reference for the 3-sigma warning.
    nproc : int, optional
        Processes.  Default 1.
    seed : int, optional
        Random seed (thinning, bootstrap).  Default 11.
    max_arc_lines : int, optional
        Most arc lines fitted freely per chip for gamma.  Default 600.
    min_arc_lines : int, optional
        Fewest arc lines for a measured gamma.  Default 50.

    Returns
    -------
    WingResult
    """
    rng = np.random.default_rng(seed)
    table = np.asarray(table, float)
    wing = table.copy()
    err = np.zeros((3, 2))
    source, warns, slopes, granges, narc, nair, allbins = [], [], [], [], [], [], []
    for c in range(3):
        a, s = arc[c], air[c]
        narc.append(len(a))
        nair.append(len(s))
        problems = []
        gamma, gerr, grange = table[c, 1], 0.0, (np.nan, np.nan)
        if len(a) >= min_arc_lines:
            idx = np.arange(len(a))
            if len(idx) > max_arc_lines:
                idx = np.sort(rng.choice(idx, max_arc_lines, replace=False))
            fits_ = _map(fit_arc_line, _jobs(a, idx), nproc)
            g = np.array([q["gamma"] for q in fits_])
            gamma = float(np.median(g))
            p16, p84 = np.percentile(g, [16, 84])
            grange = (float(p16), float(p84))
            gerr = float(1.2533 * 0.5 * (p84 - p16) / np.sqrt(len(g)))
        else:
            problems.append(f"{len(a)} arc lines")
        both = Windows()
        both.add(a)
        both.add(s)
        rows = stacked_bins(both, gamma, rng=rng, nproc=nproc)
        for r in rows:
            r["chip"] = CHIPS[c]
        allbins.extend(rows)
        fit = f_at_snr(rows)
        if fit is None:
            problems.append("no good S/N bin near 100")
        f0, f0err, f1 = fit if fit is not None else (np.nan, np.nan, np.nan)
        no_wing = fit is not None and f0 < NO_WING_F
        if fit is not None and not (F_LIMITS[0] <= f0 <= F_LIMITS[1]):
            problems.append(f"f {f0:.3f} out of range")
        if no_wing:
            # No measurable wing: its width is undefined, keep the table's.
            gamma, gerr = table[c, 1], 0.0
            problems = [p for p in problems if not p.endswith("arc lines")]
        elif not (GAMMA_LIMITS[0] <= gamma <= GAMMA_LIMITS[1]):
            problems.append(f"gamma {gamma:.2f} out of range")
        if problems:
            source.append("table")
            warns.append("; ".join(problems))
            slopes.append(np.nan if fit is None else f1)
        else:
            source.append("measured")
            wing[c] = (f0, gamma)
            err[c] = (f0err, gerr)
            slopes.append(f1)
            note = []
            if abs(f0 - table[c, 0]) > 3 * max(f0err, 1e-3):
                note.append(f"f differs from table {table[c, 0]:.3f}")
            if gerr > 0 and abs(gamma - table[c, 1]) > 3 * gerr:
                note.append(f"gamma differs from table {table[c, 1]:.2f}")
            if no_wing:
                note.append("no wing measured; gamma from table")
            warns.append("; ".join(note))
        granges.append(grange)
    return WingResult(wing=wing, wing_err=err, source=source, table=table, narc=narc,
                      nair=nair, slope=slopes, gamma_range=granges, warnings=warns,
                      bins=allbins)


# ---------------------------------------------------------------- inputs
def science_exposures(observatory: str, mjds: Iterable[int], *, min_nread=20,
                      info=None) -> list:
    """OBJECT exposures of the given nights, alternating between nights.

    Parameters
    ----------
    observatory : {"apo", "lco"}
    mjds : iterable of int
        Nights to draw from (default in :func:`windows_for_era`: the nights
        of the multiwave arcs).
    min_nread : int, optional
        Skip shorter exposures (sky flats, tests).  Default 20.
    info : callable, optional
        ``info(observatory, mjd)`` returning the night's exposure table
        (``num``, ``exptype``, ``nread``, ``configid``).  Default
        :func:`apogee_drp.utils.info.expinfo`.

    Returns
    -------
    list of (num, configid)
    """
    if info is None:
        from .info import expinfo

        def info(obs, mjd):
            return expinfo(observatory=obs, mjd5=int(mjd), fieldinfo=False)
    per_night = []
    for mjd in sorted(set(int(m) for m in mjds)):
        tab = info(observatory, mjd)
        if tab is None or len(tab) == 0:
            continue
        keep = [(int(t["num"]), str(t["configid"]).strip()) for t in tab
                if str(t["exptype"]).strip().upper() == "OBJECT"
                and int(t["nread"]) >= min_nread
                and str(t["configid"]).strip() not in ("", "None", "-999", "0")]
        if keep:
            per_night.append(keep)
    out = []
    while any(per_night):
        for night in per_night:
            if night:
                out.append(night.pop(0))
    return out


def read_ap1d(path_a, wavelengths=True) -> list:
    """(flux, err, mask, wave) per chip from the chip-a ap1D path.

    With ``wavelengths=False`` (arc frames, which are extracted before the
    wavelength solution exists) ``wave`` is None.
    """
    out = []
    for chip in CHIPS:
        with fits.open(str(path_a).replace("1D-a-", f"1D-{chip}-")) as h:
            if wavelengths and len(h) < 5:
                raise RuntimeError(f"{h.filename()} has no wavelengths")
            wave = np.array(h[4].data) if wavelengths else None
            out.append(tuple(np.array(h[i].data) for i in (1, 2, 3)) + (wave,))
    return out


def arc_windows_from_files(paths_a, lamp="LAMPTHAR") -> list:
    """Arc windows per chip from the chip-a paths of the arc ap1Ds.

    Only exposures whose header has ``lamp`` set (default ThArNe, as in the
    APO measurement) are used; ``lamp=None`` uses all.
    """
    win = [Windows(), Windows(), Windows()]
    for path in paths_a:
        if lamp is not None:
            head = fits.getheader(str(path))
            if lamp in head and not bool(head[lamp]):
                continue
        for c, (f, e, m, _) in enumerate(read_ap1d(path, wavelengths=False)):
            win[c].add(arc_windows(f, e, m))
    return win


def airglow_from_file(path_a, targets, neighbours, rows=None) -> list:
    """Airglow windows per chip from one exposure (chip-a ap1D path)."""
    return [airglow_windows(f, e, m, w, targets, neighbours, rows=rows)
            for f, e, m, w in read_ap1d(path_a)]


def collect_airglow(sky_paths, science, extract, targets, neighbours, *,
                    target_lines=300, max_exposures=20, rows_of=sky_rows, log=print):
    """Airglow windows from the sky frame(s) and, as needed, science exposures.

    Science exposures are extracted one at a time until every chip has
    ``target_lines`` windows at S/N 75-150, or ``max_exposures``.

    Parameters
    ----------
    sky_paths : sequence of str
        Chip-a ap1D paths of the LSF sky frame(s): all fibers are used.
    science : sequence of (num, configid)
        Candidates (:func:`science_exposures`).
    extract : callable
        ``extract(num)`` reduces one exposure to ap1D and returns
        ``(chip-a ap1D path, confSummary path)``.
    targets, neighbours : Table
        Clean and full USELSF lists.
    target_lines, max_exposures : int, optional
        Stopping rule.  Defaults 300 and 20.
    rows_of : callable, optional
        confSummary path -> SKY rows.  Default :func:`sky_rows`.

    Returns
    -------
    windows : list of 3 Windows
    used : list of int
        Science exposures used.
    """
    win = [Windows(), Windows(), Windows()]
    for path in sky_paths:
        for c, w in enumerate(airglow_from_file(path, targets, neighbours)):
            win[c].add(w)
    used = []
    for num, _ in science:
        if all(w.count() >= target_lines for w in win) or len(used) >= max_exposures:
            break
        try:
            path, conf = extract(num)
            rows = rows_of(conf)
        except Exception as exc:  # one bad exposure must not stop the build
            log(f"LSF wing: skipping exposure {num}: {exc}")
            continue
        if len(rows) == 0:
            continue
        for c, w in enumerate(airglow_from_file(path, targets, neighbours, rows=rows)):
            win[c].add(w)
        used.append(int(num))
        log(f"LSF wing: exposure {num}, {len(rows)} sky fibers; S/N 75-150 lines "
            + " / ".join(str(w.count()) for w in win))
    return win, used
