"""Row-neighbour sky with an LSF-corrected line model (the "hybrid").

Pipeline version of the test-bed methods ``empirical_lsq``,
``emp10_resampcorr`` and ``emp10_lsfcorr`` of :mod:`.skyeval`
(``doc/skysub/REPORT.md``).  :func:`.sky.sky_subtract` calls
:func:`row_neighbour_sky` for ``method="rows"`` and ``method="hybrid"``.

For each target fiber and chip:

1. Take the ``nearest`` (10) sky fibers closest in *detector row* (never
   the fiber itself) and resample each onto the target's wavelengths
   (cubic spline, bad pixels left out); their sigma-clipped mean is the
   empirical sky ``E``.  Continuum and lines are taken together, at full
   resolution.
2. ``correction="lsf"`` or ``"resample"`` (hybrid): fit the airglow lines in
   every sky fiber with its own Gauss-Hermite LSF (one set of line
   wavelengths and a frame-wide LSF width scale, both fitted to the sky
   fibers).  With ``a`` the clipped mean line fluxes of the chosen skies,

       sky = E + L_t a - mean_s resample(L_s a)

   where ``L_t`` draws the lines with the target's LSF on its own pixels
   and ``L_s`` with the sky fiber's LSF on the sky fiber's pixels
   (``"lsf"``), or with the target's LSF on the sky fiber's pixels
   (``"resample"``: only the spline-resampling error is corrected).  The
   model supplies only the change of line shape; errors common to both
   terms cancel.  ``correction="none"`` (``method="rows"``) uses ``E``.
3. Scale the whole sky by a weighted least-squares fit of its lines to the
   target's own lines (high-passed, outliers rejected; 0.5-1.5).  This takes
   out the +-4% fiber-to-fiber throughput error, and stellar features
   don't bias it.

If the line model can't be built for a chip (no valid LSF, too few lines)
that chip falls back to ``correction="none"``; the reason is returned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter

from ...utils import numerics
from . import skymodel as sm

#: Sky fibers per target (nearest in detector row).
NEAREST = 10

#: Corrections, and the ``"auto"`` choice per telescope and chip (a, b, c),
#: from the held-out sky-fiber tests (doc/skysub/REPORT.md section 8): at
#: APO the full LSF correction helps in a and b, but in c the
#: resampling-only correction is better (the apLSF fiber-to-fiber shapes are
#: not quite right there); at LCO the apLSF is not validated, so b and c
#: correct only the resampling and chip a (where it hurts) none.
CORRECTIONS = ("lsf", "resample", "none")
AUTO_CORRECTION = {
    "apo25m": ("lsf", "lsf", "resample"),
    "lco25m": ("none", "resample", "resample"),
}
DEFAULT_AUTO = ("resample", "resample", "resample")


@dataclass
class ChipSky:
    """Sky of the target rows of one chip (:func:`row_neighbour_sky`)."""
    sky: np.ndarray            # (nrow, npix), NaN where there is no sky
    skyerr: np.ndarray         # (nrow, npix)
    scale: np.ndarray          # (nrow,) least-squares line scale, NaN if not set
    correction: str            # correction actually used
    width_scale: float = 1.0   # frame LSF width scale (hybrid)
    nlines: int = 0
    note: str = ""             # why the correction fell back, if it did
    rows: dict = field(default_factory=dict)   # target row -> sky rows used


def nearest_rows(sky_rows: np.ndarray, row: int, n: int = NEAREST) -> np.ndarray:
    """The ``n`` sky rows closest in detector row to ``row``, not ``row``
    itself (ties: the lower row first)."""
    sky_rows = np.asarray(sky_rows)
    sky_rows = sky_rows[sky_rows != row]
    distance = np.abs(sky_rows - row)
    return sky_rows[np.argsort(distance, kind="stable")[:n]]


def self_scale(flux, err, mask, sky, lines, *, frac=0.05, nsigma=4.0):
    """Scale of the sky that best fits a target's own sky lines.

    Weighted least squares of the high-passed (151-pixel median) target
    flux on ``lines`` over pixels where ``lines`` exceeds ``frac`` of its
    maximum, iterated with ``nsigma`` rejection (stellar features).  The
    high-passed non-line part of the sky (``sky - lines``) is removed from
    the flux first.  Clipped to 0.5-1.5; 1 if fewer than 5 pixels.
    """
    f = np.nan_to_num(np.asarray(flux, dtype=np.float64))
    err = np.asarray(err, dtype=np.float64)
    sky = np.nan_to_num(sky)
    lines = np.nan_to_num(lines)
    rest = sky - lines
    hp = (f - median_filter(f, 151, mode="nearest")) - (
        rest - median_filter(rest, 151, mode="nearest"))
    good = (((np.asarray(mask).astype(np.int64) & sm.BADMASK) == 0)
            & np.isfinite(flux) & np.isfinite(err) & (err > 0))
    peak = np.max(lines) if lines.size else 0.0
    if not peak > 0:
        return 1.0
    use = good & (lines > frac * peak)
    if use.sum() < 5:
        return 1.0
    w = np.where(good, 1.0 / np.where(good, err, 1.0) ** 2, 0.0)
    k = 1.0
    for _ in range(4):
        k = np.sum(w[use] * hp[use] * lines[use]) / np.sum(w[use] * lines[use] ** 2)
        z = np.where(good, (hp - k * lines) / np.where(good, err, 1.0), np.inf)
        s = 1.4826 * np.median(np.abs(z[use]))
        new = use & (np.abs(z) < nsigma * max(s, 1.0))
        if new.sum() < 5 or np.array_equal(new, use):
            break
        use = new
    return float(np.clip(k, 0.5, 1.5))


class _RowSpline:
    """A sky fiber's flux and variance, resampled to other wavelengths.

    Cubic splines through the good pixels; a resampled pixel is NaN where
    the linearly interpolated bad-pixel fraction exceeds 0.01 (as the
    production method) or outside the fiber's wavelength range.
    """

    def __init__(self, wave, flux, var, bad):
        order = np.argsort(wave)
        w = np.asarray(wave, dtype=np.float64)[order]
        keep = np.concatenate(([True], np.diff(w) > 0))
        w = w[keep]
        f = np.asarray(flux, dtype=np.float64)[order][keep]
        v = np.asarray(var, dtype=np.float64)[order][keep]
        b = np.asarray(bad, dtype=bool)[order][keep]
        self.wave, self.bad = w, b.astype(np.float64)
        good = ~b
        self.lo, self.hi = w[0], w[-1]
        self.ok = good.sum() >= 4
        if self.ok:
            self.fspline = CubicSpline(w[good], f[good])
            self.vspline = CubicSpline(w[good], v[good])

    def __call__(self, wave_to):
        out = np.full(wave_to.shape, np.nan)
        var = np.full(wave_to.shape, np.nan)
        if not self.ok:
            return out, var
        inside = (wave_to >= self.lo) & (wave_to <= self.hi)
        badfrac = np.interp(wave_to, self.wave, self.bad)
        use = inside & (badfrac <= 0.01)
        out[use] = self.fspline(wave_to[use])
        var[use] = self.vspline(wave_to[use])
        return out, var


def _good_row(wave: np.ndarray, flux: np.ndarray) -> bool:
    """Finite, monotonic wavelengths and some finite non-zero flux."""
    if not np.all(np.isfinite(wave)):
        return False
    d = np.diff(wave)
    if not (np.all(d > 0) or np.all(d < 0)):
        return False
    return bool(np.isfinite(flux).mean() > 0.5 and np.nanmedian(flux) != 0)


def _line_fits(wave, flux, err, mask, lsf, sky_rows, catalog):
    """Line list, frame width scale and line fits of the sky fibers of one
    chip (as ``skyeval._prepare_airglow`` with ``linelist='data+...'``)."""
    found, _ = sm.find_lines(wave, flux, sky_rows)
    if found.size < 3:
        raise ValueError(f"only {found.size} sky lines found")
    line_wave = sm.merge_doublets(found, catalog) if catalog is not None else sm.as_linelist(found)
    sub = list(sky_rows[:: max(len(sky_rows) // 15, 1)])
    fw = sm.fit_chip(wave, flux, err, mask, lsf, sub, line_wave, fit_shift=True, fit_width=True)
    scale = float(np.median([x.width_scale for x in fw.fits.values()]))
    if not np.isfinite(scale):
        scale = 1.0
    fits = sm.fit_chip(wave, flux, err, mask, lsf, sky_rows, line_wave, width_scale=scale)
    for _ in range(2):
        line_wave = sm.refine_line_waves(wave, flux, err, mask, lsf, sky_rows, line_wave,
                                         [fits.fits[int(r)] for r in sky_rows])
        fits = sm.fit_chip(wave, flux, err, mask, lsf, sky_rows, line_wave, width_scale=scale)
    return fits, scale


def chip_sky(wave, flux, err, mask, lsfcoef, sky_rows, target_rows, *,
             correction="lsf", catalog=None, nearest=NEAREST):
    """Row-neighbour sky of the target rows of one chip.

    Parameters
    ----------
    wave, flux, err, mask : ndarray, shape (nrow, npix)
        The exposure (before sky subtraction).
    lsfcoef : ndarray, shape (nrow, ncoef) or None
        apLSF parameters, fiber-major (``chip.lsfcoef``).  Needed unless
        ``correction="none"``.
    sky_rows, target_rows : array of int
        Detector rows of the sky fibers and of the fibers to get a sky.
    correction : {'lsf', 'resample', 'none'}
    catalog : :class:`.skymodel.LineList`, optional
        Airglow list whose doublets replace the matching found lines.
    nearest : int
        Sky fibers per target.

    Returns
    -------
    ChipSky
        ``sky``/``skyerr``/``scale`` have one row per detector row (NaN /
        0 for rows not in ``target_rows``).
    """
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}")
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    mask = np.asarray(mask).astype(np.int64)
    nrow, npix = flux.shape
    # Sky fibers with broken wavelengths or no flux can't be resampled.
    sky_rows = np.asarray([int(r) for r in sky_rows if _good_row(wave[int(r)], flux[int(r)])],
                          dtype=int)
    out = ChipSky(np.full((nrow, npix), np.nan), np.zeros((nrow, npix)),
                  np.full(nrow, np.nan), correction)

    fits = lsf = None
    if correction != "none":
        try:
            if lsfcoef is None:
                raise ValueError("no LSF coefficients")
            lsf = sm.ChipLSF(np.asarray(lsfcoef, dtype=np.float64).T)
            if not any(lsf.valid(int(r)) for r in sky_rows):
                raise ValueError("no valid LSF for the sky fibers")
            fits, out.width_scale = _line_fits(wave, flux, err, mask, lsf, sky_rows, catalog)
            out.nlines = int(sm.as_linelist(fits.line_wave).nairglow)
        except Exception as exc:      # fall back to the plain row-neighbour sky
            out.note = f"{type(exc).__name__}: {exc}"
            out.correction = correction = "none"
            fits = lsf = None

    bad = ((mask & sm.BADMASK) > 0) | ~np.isfinite(flux) | ~np.isfinite(err) | (err <= 0)
    # Per sky fiber, made once: splines of flux and variance over its good
    # pixels and, for the LSF correction, its line-profile matrix.
    splines = {int(r): _RowSpline(wave[r], flux[r], err[r] ** 2, bad[r]) for r in sky_rows}
    own_lines = {}
    if fits is not None and correction == "lsf":
        own_lines = {int(r): sm.line_matrix(lsf, int(r), wave[r], fits.line_wave, npix,
                                            out.width_scale) for r in sky_rows}
    for t in target_rows:
        t = int(t)
        use = nearest_rows(sky_rows, t, nearest)
        if use.size < 2:
            continue
        wt = wave[t]
        stack, vstack = zip(*(splines[int(r)](wt) for r in use))
        stack, vstack = np.array(stack), np.array(vstack)
        empirical = sm.robust_mean(stack, axis=0)
        ngood = np.sum(np.isfinite(stack), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            skyerr = np.sqrt(np.nansum(np.clip(vstack, 0, None), axis=0)) / ngood
        if fits is not None:
            ll = fits.line_wave
            a = np.nan_to_num(sm.robust_mean(
                np.array([fits.fits[int(r)].amplitude for r in use]), axis=0))
            model_t = sm.line_matrix(lsf, t, wt, ll, npix, out.width_scale) @ a
            drawn = []
            for r in use:
                r = int(r)
                if correction == "lsf":
                    Ms = own_lines[r] @ a
                else:      # the target's LSF on the sky fiber's pixels
                    Ms = sm.line_matrix(lsf, t, wave[r], ll, npix, out.width_scale) @ a
                drawn.append(sm.resample(wt, wave[r], Ms))
            with np.errstate(invalid="ignore"):
                model_s = np.nanmean(np.array(drawn), axis=0)
            sky = empirical + model_t - np.nan_to_num(model_s)
            lines = model_t
        else:
            sky = empirical
            s0 = np.nan_to_num(empirical)
            lines = s0 - numerics.idl_medfilt1d(s0, 251, edge_copy=1)
        k = self_scale(flux[t], err[t], mask[t], sky, lines)
        out.sky[t] = k * sky
        out.skyerr[t] = k * skyerr
        out.scale[t] = k
        out.rows[t] = use
    return out


def default_catalog() -> Path | None:
    """``data/skylines/airglow.txt`` of this checkout (or of
    ``$APOGEE_DRP_DIR``)."""
    import os
    candidates = [Path(__file__).resolve().parents[4] / "data/skylines/airglow.txt"]
    if os.environ.get("APOGEE_DRP_DIR"):
        candidates.append(Path(os.environ["APOGEE_DRP_DIR"]) / "data/skylines/airglow.txt")
    return next((p for p in candidates if p.exists()), None)


def row_neighbour_sky(chips: list[Any], sky_rows, target_rows, *, correction="auto",
                      telescope="apo25m", airglow=None, nearest=NEAREST) -> list[ChipSky]:
    """:func:`chip_sky` for the three chips of an exposure.

    ``correction`` is one value for all chips, one per chip, or
    ``"auto"``: :data:`AUTO_CORRECTION` for ``telescope``.  ``airglow``
    is the doublet catalog (default :func:`default_catalog`).
    """
    chips = list(chips)
    if isinstance(correction, str):
        correction = (AUTO_CORRECTION.get(telescope, DEFAULT_AUTO) if correction == "auto"
                      else (correction,) * len(chips))
    if len(correction) != len(chips):
        raise ValueError("one correction per chip is needed")
    catalog = None
    if any(c != "none" for c in correction):
        path = airglow if airglow is not None else default_catalog()
        catalog = sm.load_linelist(path) if path is not None else None
    return [
        chip_sky(chip.wavelength, chip.flux, chip.err, chip.mask, getattr(chip, "lsfcoef", None),
                 sky_rows, target_rows, correction=corr, catalog=catalog, nearest=nearest)
        for chip, corr in zip(chips, correction)
    ]
