"""Test bed for sky subtraction methods on frames where every fiber sees sky.

On an all-sky exposure (an FPS configuration with every APOGEE fiber
unassigned, or a dedicated sky frame) a subset of fibers is called the
"sky fibers" (:func:`layouts`), a sky model is built from them with each
method (:data:`METHODS`), and every other clean fiber is a target whose
true sky is its own spectrum.  The residual ``flux - sky`` of the targets
measures the method directly (:func:`metrics`).

Run from the command line::

    python -m apogee_drp.apred.visit.skyeval apogee-n 61381 58190030 \
        --lsfid 53780015 --confsummary <file> --output out.npz
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import time
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter, binary_dilation

from . import skymodel as sm

CHIPS = "abc"
LINELIST = "data"   # "data" (found in the sky fibers) or a data/skylines file
PLATE_SCALE = {"apo25m": 217.7358, "lco25m": 330.275}   # mm per degree
FPI_ROWS = {"apo25m": (75, 225), "lco25m": (87, 218)}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_frame(instrument, mjd, frame, lsfid, *, redux=None, confsummary=None):
    """Read the three ap1D chips of an exposure and their apLSF parameters.

    Returns
    -------
    data : SimpleNamespace
        ``flux, err, mask, wave`` (3, 300, 2048), ``lsf`` (list of
        :class:`~.skymodel.ChipLSF`), ``header``, ``telescope``, ``xy``
        (300, 2) focal-plane mm (NaN if unknown).
    """
    redux = redux or os.path.join(os.environ["APOGEE_REDUX"], "daily")
    pre = "ap" if instrument == "apogee-n" else "as"
    arrays = {k: [] for k in ("flux", "err", "mask", "wave")}
    lsf = []
    for ch in CHIPS:
        with fits.open(f"{redux}/exposures/{instrument}/{mjd}/{pre}1D-{ch}-{frame}.fits") as h:
            if ch == "a":
                header = h[0].header.copy()
            arrays["flux"].append(h[1].data.astype(np.float64))
            arrays["err"].append(h[2].data.astype(np.float64))
            arrays["mask"].append(h[3].data.astype(np.int64))
            arrays["wave"].append(h[4].data.astype(np.float64))
        lsf.append(sm.ChipLSF(fits.getdata(f"{redux}/cal/{instrument}/lsf/{pre}LSF-{ch}-{lsfid}.fits", 1)))
    telescope = "apo25m" if instrument == "apogee-n" else "lco25m"
    xy = np.full((300, 2), np.nan)
    if confsummary:
        from pydl.pydlutils.yanny import yanny
        t = yanny(confsummary)["FIBERMAP"]
        ft = np.char.strip(np.asarray(t["fiberType"]).astype(str))
        t = t[(ft == "APOGEE") & (np.asarray(t["fiberId"]) > 0)]
        rows = 300 - np.asarray(t["fiberId"], int)
        xy[rows, 0] = t["xFocal"]
        xy[rows, 1] = t["yFocal"]
    return SimpleNamespace(
        flux=np.array(arrays["flux"]), err=np.array(arrays["err"]),
        mask=np.array(arrays["mask"]), wave=np.array(arrays["wave"]),
        lsf=lsf, header=header, telescope=telescope, xy=xy,
        mjd=int(mjd), frame=str(frame), instrument=instrument,
    )


ROW_SUBSET = None   # if set, only these detector rows may be sky or target fibers


def classify_rows(data, *, star_factor=1.4):
    """Split the rows into clean sky rows and the rest.

    A row is unusable if it is an FPI row, has no flux or has broken
    wavelengths.  A usable row is *contaminated* (sees a star or other
    light) if its line-free continuum is more than ``star_factor`` times
    the median in any chip.

    Returns
    -------
    clean : ndarray of int
        Rows that can be targets and sky fibers.
    usable : ndarray of int
        Clean plus contaminated rows (possible sky fibers in a real layout).
    """
    nrow = data.flux.shape[1]
    ok = np.ones(nrow, bool)
    ok[list(FPI_ROWS[data.telescope])] = False
    if ROW_SUBSET is not None:
        ok &= np.isin(np.arange(nrow), ROW_SUBSET)
    cont = np.zeros((3, nrow))
    for c in range(3):
        f = data.flux[c]
        ok &= np.isfinite(f).mean(axis=1) > 0.9
        ok &= np.nanmedian(f, axis=1) != 0
        w = data.wave[c]
        dw = np.diff(w, axis=1)
        mono = (np.all(dw < 0, axis=1) | np.all(dw > 0, axis=1)) & np.isfinite(w).all(axis=1)
        ok &= mono
        cont[c] = np.nanpercentile(f[:, 200:1850], 20, axis=1)
    # A star (or other extra light) shows as continuum excess over the
    # median of the fibers; the sky continuum can be near zero, so the cut is
    # on the excess relative to the fiber-to-fiber scatter (and level).
    med = np.nanmedian(cont[:, ok], axis=1)
    mad = 1.4826 * np.nanmedian(np.abs(cont[:, ok] - med[:, None]), axis=1)
    excess = cont - med[:, None]
    limit = np.maximum(4 * mad, (star_factor - 1) * np.abs(med))[:, None]
    line_level = np.nanmedian(data.flux[1], axis=1) / np.nanmedian(data.flux[1][ok])
    ok &= line_level > 0.3
    clean = ok & np.all(excess < limit, axis=0)
    return np.flatnonzero(clean), np.flatnonzero(ok)


# ----------------------------------------------------------------------
# Layouts
# ----------------------------------------------------------------------
def real_layouts(confsummary_files, usable, *, max_layouts=None):
    """Sky-fiber rows of real science configurations (category sky_apogee),
    restricted to the usable rows of the test frame."""
    from pydl.pydlutils.yanny import yanny
    out = []
    for f in confsummary_files:
        t = yanny(f)["FIBERMAP"]
        ft = np.char.strip(np.asarray(t["fiberType"]).astype(str))
        cat = np.char.strip(np.asarray(t["category"]).astype(str))
        sel = (ft == "APOGEE") & (np.asarray(t["fiberId"]) > 0) & np.char.startswith(cat, "sky")
        rows = 300 - np.asarray(t["fiberId"][sel], int)
        rows = np.intersect1d(rows, usable)
        if rows.size >= 10:
            out.append((os.path.basename(f).replace("confSummary-", "real").replace(".par", ""), rows))
        if max_layouts and len(out) >= max_layouts:
            break
    return out


def random_layouts(usable, n, count, seed=0):
    """``count`` random sets of ``n`` sky rows from the usable rows."""
    rng = np.random.default_rng(seed + n)
    return [(f"rand{n}_{i}", np.sort(rng.choice(usable, n, replace=False))) for i in range(count)]


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------
class _Chip(SimpleNamespace):
    pass


class _Frame(list):
    pass


def method_production(data, sky_rows, target_rows, ctx, *, method=None):
    """The production method, :func:`.sky.sky_subtract` (suboption 1).

    Sky fibers get objtype SKY; positions are the focal-plane positions
    converted to degrees; magnitudes are set faint (all-sky frames have no
    catalog magnitudes, and the bright-neighbor rule would reject every
    sky fiber).
    """
    from .sky import sky_subtract
    frame = _Frame()
    for c in range(3):
        frame.append(_Chip(
            flux=data.flux[c].astype(np.float32).copy(), err=data.err[c].astype(np.float32).copy(),
            mask=data.mask[c].astype(np.int16).copy(), wavelength=data.wave[c],
            header=fits.Header({"EXPTIME": float(data.header.get("EXPTIME", 373))}),
            lsfcoef=data.lsf[c].lsfpars.T,
        ))
    nrow = data.flux.shape[1]
    scale = PLATE_SCALE[data.telescope]
    xy = np.nan_to_num(data.xy / scale)
    fiberdata = {
        "fiberid": 300 - np.arange(nrow),
        "spectrographid": np.full(nrow, 2),
        "holetype": np.full(nrow, "OBJECT"),
        "objtype": np.where(np.isin(np.arange(nrow), sky_rows), "SKY", "STAR"),
        "ra": 180.0 + xy[:, 0],
        "dec": xy[:, 1],
        "mag": np.full((nrow, 5), 99.0),
    }
    plugmap = {"mjd": data.mjd, "fiberdata": fiberdata}
    out = sky_subtract(frame, plugmap, telescope=data.telescope, copy_frame=True, method=method)
    return np.array([np.asarray(ch.sky, dtype=np.float64)[target_rows] for ch in out])


def nearest_rows_of(sky_rows, t, n, block=False):
    """The ``n`` sky rows closest to row ``t``; with ``block`` those in the
    same 30-fiber block (row // 30) come first."""
    sky_rows = np.asarray(sky_rows)
    d = np.abs(sky_rows - t).astype(float)
    if block == "only":
        same = sky_rows // 30 == t // 30
        if same.sum() >= 2:
            return sky_rows[same][np.argsort(d[same], kind="stable")[:n]]
        return sky_rows[np.argsort(d, kind="stable")[:max(2, min(n, 4))]]
    if block:
        d = d + 1000.0 * (sky_rows // 30 != t // 30)
    return sky_rows[np.argsort(d, kind="stable")[:n]]


def method_empirical(data, sky_rows, target_rows, ctx, nearest_rows=None, block=False):
    """Clipped mean of all sky fibers (or the ``nearest_rows`` closest in
    detector row) resampled (cubic) to the target wavelengths; no scaling."""
    out = np.zeros((3, len(target_rows), data.flux.shape[2]))
    sky_rows = np.asarray(sky_rows)
    for c in range(3):
        for i, t in enumerate(target_rows):
            use = sky_rows if nearest_rows is None else nearest_rows_of(sky_rows, t, nearest_rows, block)
            stack = np.array([sm.resample(data.wave[c, t], data.wave[c, r],
                                          np.where(data.mask[c, r] & sm.BADMASK, np.nan, data.flux[c, r]))
                              for r in use])
            out[c, i] = sm.robust_mean(stack, axis=0)
    return out


TEMPLATE_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "data", "skylines", "continuum_templates.npz")
TEMPLATE_VELOCITIES = np.arange(-250.0, 251.0, 5.0)


def _prepare_airglow(data, sky_rows, ctx, c, fit_width_scale=True):
    """Airglow line list, global width scale and line fits of the sky fibers of one chip."""
    key = ("prep_ag", c, tuple(sky_rows), fit_width_scale)
    if key in ctx:
        return ctx[key]
    w, f, e, m, lsf = data.wave[c], data.flux[c], data.err[c], data.mask[c], data.lsf[c]
    sky_rows = list(sky_rows)
    listname = ctx.get("linelist", "data")
    if listname == "data":
        line_wave, _ = sm.find_lines(w, f, sky_rows)
    elif listname.startswith("data+"):
        found, _ = sm.find_lines(w, f, sky_rows)
        line_wave = sm.merge_doublets(found, sm.load_linelist(listname[5:]))
    else:
        ll = sm.load_linelist(listname)
        lo, hi = np.nanmin(w[sky_rows]), np.nanmax(w[sky_rows])
        line_wave = ll.subset((ll.wave > lo + 2) & (ll.wave < hi - 2))
    scale = 1.0
    if fit_width_scale:
        sub = sky_rows[:: max(len(sky_rows) // 15, 1)]
        fw = sm.fit_chip(w, f, e, m, lsf, sub, line_wave, fit_shift=True, fit_width=True)
        scale = float(np.median([x.width_scale for x in fw.fits.values()]))
    fits_ = sm.fit_chip(w, f, e, m, lsf, sky_rows, line_wave, width_scale=scale)
    for _ in range(2):
        line_wave = sm.refine_line_waves(w, f, e, m, lsf, sky_rows, line_wave,
                                         [fits_.fits[r] for r in sky_rows])
        fits_ = sm.fit_chip(w, f, e, m, lsf, sky_rows, line_wave, width_scale=scale)
    ctx[key] = (fits_, scale)
    return ctx[key]


def load_templates(path=None):
    """High-resolution normalized continuum templates (vacuum wavelengths):
    dict name -> flux, plus ``wave``."""
    z = np.load(path or TEMPLATE_FILE)
    return {k: z[k] for k in z.files}


def _nan_highpass(y, width):
    """y minus its running median over ``width`` pixels, NaN-aware (gaps
    filled by linear interpolation for the filter only)."""
    ok = np.isfinite(y)
    if ok.sum() < 10:
        return np.full(y.shape, np.nan)
    x = np.arange(y.size)
    fill = np.interp(x, x[ok], y[ok])
    return np.where(ok, y - median_filter(fill, width, mode="nearest"), np.nan)


def emission_mask(data, rows, c, *, nsigma=4.0, grow=3):
    """Pixels (on the wavelengths of ``rows[0]``) with any emission above the
    continuum in the median sky spectrum: listed or unlisted airglow lines,
    their wings and residual features.  True = masked."""
    ref = int(rows[0])
    wref = data.wave[c, ref]
    st = np.array([data.flux[c, ref] if r == ref else sm.resample(wref, data.wave[c, r], data.flux[c, r])
                   for r in rows])
    med = np.nanmedian(st, axis=0)
    base = median_filter(np.nan_to_num(med, nan=np.nanmedian(med)), 101, mode="nearest")
    err = np.nanmedian(np.array([data.err[c, r] for r in rows]), axis=0) / np.sqrt(len(rows))
    hp = med - base
    noise = 1.4826 * np.nanmedian(np.abs(hp - np.nanmedian(hp)))
    m = (hp > nsigma * np.maximum(noise, err)) | ~np.isfinite(med)
    return binary_dilation(m, iterations=grow)


def sky_remainder_stack(data, sky_rows, ctx, c, *, hp_width=41):
    """High-passed mean continuum remainder of the sky fibers of chip ``c`` on
    the wavelengths of the first sky fiber, with every emission feature
    masked.  Returns wave, stack, err."""
    key = ("remstack", c, tuple(sky_rows))
    if key in ctx:
        return ctx[key]
    fits_, _ = _prepare_airglow(data, sky_rows, ctx, c)
    ref = int(sky_rows[0])
    wref = data.wave[c, ref]
    emis = emission_mask(data, sky_rows, c)
    vals, errs = [], []
    for r in sky_rows:
        ft = fits_.fits[int(r)]
        e = data.err[c, r]
        rem = ft.residual
        bad = ~np.isfinite(rem) | ~np.isfinite(e) | (e <= 0) | (e > 1e5)
        rem = np.where(bad, np.nan, rem)
        e = np.where(bad, np.nanmedian(np.where(bad, np.nan, e)), e)
        if r != ref:
            okr = sm.resample(wref, data.wave[c, r], (~bad).astype(float)) > 0.99
            rem = np.where(okr, sm.resample(wref, data.wave[c, r], np.nan_to_num(rem)), np.nan)
            e = np.where(okr, sm.resample(wref, data.wave[c, r], np.nan_to_num(e)), np.nan)
        rem = np.where(emis, np.nan, rem)
        vals.append(_nan_highpass(rem, hp_width))
        errs.append(np.where(np.isfinite(rem), e, np.nan))
    vals = np.array(vals); errs = np.array(errs)
    n = np.sum(np.isfinite(vals), axis=0)
    stack = sm.robust_mean(vals, axis=0)
    err = np.sqrt(np.nanmean(errs**2, axis=0)) / np.sqrt(np.maximum(n, 1))
    stack = np.where(n >= max(3, len(sky_rows) // 3), stack, np.nan)
    ctx[key] = (wref, stack, err)
    return ctx[key]


def _template_model(twave, thp, wave, sigma_aa, velocity, hp_width=41):
    """High-passed template, Doppler shifted, Gaussian-smoothed and
    sampled at ``wave`` (pixel centers), high-passed again like the data."""
    w = twave * (1 + velocity / 299792.458)
    step = np.median(np.diff(twave))
    n = int(4 * sigma_aa / step) + 1
    x = np.arange(-n, n + 1) * step
    k = np.exp(-0.5 * (x / sigma_aa) ** 2); k /= k.sum()
    sm_ = np.convolve(thp, k, "same")
    m = np.interp(wave, w, sm_)
    return m - median_filter(m, hp_width, mode="nearest")


def choose_template(data, sky_rows, ctx, *, names=None):
    """Best continuum template and velocity for a frame, by the chi^2
    improvement of fitting its features to the stacked sky remainder in all
    three chips.  Returns (name, velocity, table) where table maps
    name -> (best velocity, delta chi2, amplitude per chip)."""
    key = ("template_choice", tuple(sky_rows))
    if key in ctx:
        return ctx[key]
    tpl = load_templates(ctx.get("template_file"))
    twave = tpl.pop("wave")
    names = names or list(tpl)
    stacks = [sky_remainder_stack(data, sky_rows, ctx, c) for c in range(3)]
    table = {}
    for nm in names:
        thp = sm.highpass_template(twave, tpl[nm])
        best = (-np.inf, 0.0, None)
        for v in TEMPLATE_VELOCITIES:
            dchi, amps = 0.0, []
            for c, (w, d, e) in enumerate(stacks):
                ok = np.isfinite(d) & np.isfinite(e) & (e > 0)
                sig = float(np.nanmedian(np.abs(np.gradient(w)))) * 0.45 * 2.0   # ~LSF sigma in A
                m = _template_model(twave, thp, w, sig, v)
                wt = 1 / e[ok] ** 2
                mm = np.sum(m[ok] ** 2 * wt)
                a = np.sum(m[ok] * d[ok] * wt) / mm if mm > 0 else 0.0
                dchi += a * a * mm if a > 0 else 0.0
                amps.append(a)
            if dchi > best[0]:
                best = (dchi, v, amps)
        table[nm] = (best[1], best[0], best[2])
    name = max(table, key=lambda k: table[k][1])
    ctx[key] = (name, table[name][0], table)
    return ctx[key]


def _prepare_lsf(data, sky_rows, ctx, c, *, fit_width_scale=True):
    """Line list (airglow, plus continuum-template knots when
    ``ctx['template']`` is set), width scale and fits of the sky fibers."""
    tsel = ctx.get("template")
    key = ("prep", c, tuple(sky_rows), fit_width_scale, tsel)
    if key in ctx:
        return ctx[key]
    ctx[key] = _prepare_airglow(data, sky_rows, ctx, c, fit_width_scale)
    return ctx[key]


def template_term(data, sky_rows, ctx, c):
    """Continuum-template knots for chip ``c`` and their amplitude (counts per
    pixel of the stellar continuum), from :func:`choose_template` on the
    stacked sky remainder.  Returns (LineList, amplitude) or (None, 0)."""
    tsel = ctx.get("template")
    if not tsel:
        return None, 0.0
    key = ("tterm", c, tuple(sky_rows), tsel)
    if key in ctx:
        return ctx[key]
    name, vel, table = choose_template(data, sky_rows, ctx, names=None if tsel == "auto" else [tsel])
    amp = max(float(table[name][2][c]), 0.0)
    tpl = load_templates(ctx.get("template_file"))
    thp = sm.highpass_template(tpl["wave"], tpl[name])
    tl = sm.template_linelist(tpl["wave"], thp, data.wave[c, int(sky_rows[0])], velocity=vel,
                              nknot=2, name=name)
    ctx[key] = (tl, amp)
    return ctx[key]


def with_context(method, **settings):
    """Run ``method`` with its own cache context holding ``settings``
    (e.g. template='auto'), so cached fits are not shared with other methods."""
    def wrapped(data, sky_rows, target_rows, ctx):
        k = ("sub",) + tuple(sorted(settings.items()))
        sub = ctx.setdefault(k, {"linelist": ctx.get("linelist", "data"), **settings})
        # share the airglow-only fits
        for kk, vv in ctx.items():
            if isinstance(kk, tuple) and kk and kk[0] == "prep_ag":
                sub.setdefault(kk, vv)
        out = method(data, sky_rows, target_rows, sub)
        for kk, vv in sub.items():
            if isinstance(kk, tuple) and kk and kk[0] == "prep_ag":
                ctx.setdefault(kk, vv)
        return out
    return wrapped


def _self_scale(flux, err, mask, sky, lines, *, frac=0.05, nsigma=4.0):
    """Scale of the sky lines that best fits a target's own lines.

    Weighted least squares of the high-passed target flux on the line
    model, over pixels where the model exceeds ``frac`` of its maximum,
    with outlier rejection (stellar features).  The high-passed
    non-line part of the sky is removed from the flux first.
    """
    f = np.nan_to_num(flux)
    rest = sky - lines
    hp = (f - median_filter(f, 151, mode="nearest")) - (rest - median_filter(rest, 151, mode="nearest"))
    good = ((mask & sm.BADMASK) == 0) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    use = good & (lines > frac * np.max(lines))
    if use.sum() < 5:
        return 1.0
    w = 1.0 / err**2
    k = 1.0
    for _ in range(4):
        k = np.sum(w[use] * hp[use] * lines[use]) / np.sum(w[use] * lines[use] ** 2)
        z = (hp - k * lines) / err
        s = 1.4826 * np.median(np.abs(z[use]))
        new = use & (np.abs(z) < nsigma * max(s, 1.0))
        if new.sum() < 5 or np.array_equal(new, use):
            break
        use = new
    return float(np.clip(k, 0.5, 1.5))


def _empirical_self(data, sky_rows, target_rows, ctx, nearest_rows=None):
    """Clipped mean of all skies (as :func:`method_empirical`) with the
    production line scaling (251-pixel median continuum, lines scaled)."""
    from ...utils import numerics
    sky = method_empirical(data, sky_rows, target_rows, ctx, nearest_rows=nearest_rows)
    for c in range(3):
        for i, t in enumerate(target_rows):
            s = np.nan_to_num(sky[c, i])
            cont = numerics.idl_medfilt1d(s, 251, edge_copy=1)
            k = _self_scale(data.flux[c, t], data.err[c, t], data.mask[c, t], s, s - cont)
            sky[c, i] = cont + k * (s - cont)
    return sky


def make_lsf_method(amp_mode="mean", fit_width_scale=True, self_scale=False, self_shift=False,
                    nearest=10, residual_nearest=None, scale_all=False, self_width=False,
                    residual_rows=None):
    """Factory for the LSF-matched methods (:func:`.skymodel.sky_model`)."""
    def method(data, sky_rows, target_rows, ctx):
        out = np.zeros((3, len(target_rows), data.flux.shape[2]))
        for c in range(3):
            fits_, scale = _prepare_lsf(data, sky_rows, ctx, c, fit_width_scale=fit_width_scale)
            tshift = None
            tshift = twidth = None
            if self_shift or self_width:
                tshift, twidth = {}, {}
                for t in target_rows:
                    ff = sm.fit_fiber(data.flux[c, t], data.err[c, t], data.mask[c, t], data.wave[c, t],
                                      data.lsf[c], int(t), fits_.line_wave, width_scale=scale,
                                      fit_shift=self_shift, fit_width=self_width)
                    tshift[int(t)] = ff.shift
                    twidth[int(t)] = ff.width_scale
            sky, lines = sm.sky_model(
                fits_, data.wave[c], data.lsf[c], sky_rows, target_rows, xy=data.xy,
                amp_mode=amp_mode, nearest=nearest, width_scale=scale, target_shift=tshift,
                target_width=twidth, residual_nearest=residual_nearest, residual_rows=residual_rows)
            if self_scale:
                for i, t in enumerate(target_rows):
                    k = _self_scale(data.flux[c, t], data.err[c, t], data.mask[c, t], sky[i], lines[i])
                    sky[i] = k * sky[i] if scale_all else sky[i] + (k - 1) * lines[i]
            out[c] = sky
        return out
    return method


def make_corrected_empirical(nearest_rows=10, same_lsf=False, self_scale=True, block=False):
    """Empirical sky of the ``nearest_rows`` sky fibers closest in detector
    row, plus a model correction for what resampling and LSF differences do
    to the lines:

        sky_t = mean_s resample(F_s) + L_t a - mean_s resample(L_s a)

    with one set of line amplitudes ``a`` (clipped mean of those sky
    fibers' fits).  ``same_lsf`` draws the sky fibers' lines with the
    target's LSF too, so only the resampling error is corrected.  Then the
    whole sky is scaled to the target's lines (:func:`_self_scale`).
    """
    def method(data, sky_rows, target_rows, ctx):
        sky_rows_a = np.asarray(sky_rows)
        emp = method_empirical(data, sky_rows, target_rows, ctx, nearest_rows=nearest_rows, block=block)
        out = np.zeros_like(emp)
        npix = data.flux.shape[2]
        for c in range(3):
            fits_, scale = _prepare_lsf(data, sky_rows, ctx, c)
            lsf = data.lsf[c]
            for i, t in enumerate(target_rows):
                use = nearest_rows_of(sky_rows_a, t, nearest_rows, block)
                a = np.nan_to_num(sm.robust_mean(np.array([fits_.fits[int(r)].amplitude for r in use]), axis=0))
                Lt = sm.line_matrix(lsf, int(t), data.wave[c, t], fits_.line_wave, npix, scale)
                Mt = Lt @ a
                na = sm.as_linelist(fits_.line_wave).nairglow
                Mt_air = Lt[:, :na] @ a[:na]
                stack = []
                for r in use:
                    # Draw with the sky fiber's LSF (or the target's) at its own pixels.
                    row_lsf = int(t) if same_lsf else int(r)
                    Ms = sm.line_matrix(lsf, row_lsf, data.wave[c, r], fits_.line_wave, npix, scale) @ a
                    stack.append(sm.resample(data.wave[c, t], data.wave[c, r], Ms))
                Mbar = np.nanmean(np.array(stack), axis=0)
                tl, tamp = template_term(data, sky_rows, ctx, c)
                if tl is not None and tamp > 0:
                    ta = np.full(tl.size, tamp)
                    Mt = Mt + sm.line_matrix(lsf, int(t), data.wave[c, t], tl, npix, scale) @ ta
                    tst = [sm.resample(data.wave[c, t], data.wave[c, r],
                                       sm.line_matrix(lsf, int(t) if same_lsf else int(r), data.wave[c, r], tl, npix, scale) @ ta)
                           for r in use]
                    Mbar = Mbar + np.nanmean(np.array(tst), axis=0)
                sky = np.nan_to_num(emp[c, i]) + Mt - np.nan_to_num(Mbar)
                if self_scale:
                    k = _self_scale(data.flux[c, t], data.err[c, t], data.mask[c, t], sky, Mt_air)
                    sky = k * sky
                out[c, i] = sky
        return out
    return method


def make_empirical_lsq(nearest_rows=10, block=False):
    """Empirical sky of the nearest-row sky fibers, whole sky scaled by the
    least-squares line scale (no model)."""
    def method(data, sky_rows, target_rows, ctx):
        from ...utils import numerics
        emp = method_empirical(data, sky_rows, target_rows, ctx, nearest_rows=nearest_rows, block=block)
        for c in range(3):
            for i, t in enumerate(target_rows):
                s_ = np.nan_to_num(emp[c, i])
                lines = s_ - numerics.idl_medfilt1d(s_, 251, edge_copy=1)
                k = _self_scale(data.flux[c, t], data.err[c, t], data.mask[c, t], s_, lines)
                emp[c, i] = k * s_
        return emp
    return method


def _smooth_continuum(values, width=101):
    """Running median of a remainder spectrum (NaNs filled by interpolation)."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 10:
        return np.full(v.shape, np.nan)
    x = np.arange(v.size)
    v = np.interp(x, x[ok], v[ok])
    return median_filter(v, width, mode="nearest")


def make_split_continuum(cont_mode="sky10", nearest_rows=10, block=False, same_lsf=False, width=101):
    """Hybrid lines (row neighbours + model correction) with the smooth
    continuum taken from other sky fibers.

    The continuum of a sky fiber is the running median (``width`` px) of its
    spectrum minus its fitted line model.  The row-neighbour sky has its own
    mean continuum replaced by the continuum of:

    * ``"rows"``: the same row neighbours (no change; control),
    * ``"all"``: clipped mean of all sky fibers,
    * ``"skyK"``: clipped inverse-distance-weighted mean of the K sky fibers
      nearest in the focal plane,
    * ``"plane"``: a clipped linear fit in focal-plane x, y per pixel.
    """
    hybrid = make_corrected_empirical(nearest_rows, same_lsf=same_lsf, self_scale=False, block=block)

    def method(data, sky_rows, target_rows, ctx):
        sky_rows_a = np.asarray(sky_rows)
        sky = hybrid(data, sky_rows, target_rows, ctx)
        out = np.zeros_like(sky)
        for c in range(3):
            fits_, scale = _prepare_lsf(data, sky_rows, ctx, c)
            key = ("cont", c, tuple(sky_rows), width)
            if key not in ctx:
                ctx[key] = {int(r): _smooth_continuum(fits_.fits[int(r)].residual, width) for r in sky_rows_a}
            cont = ctx[key]
            for i, t in enumerate(target_rows):
                rows_used = nearest_rows_of(sky_rows_a, t, nearest_rows, block)
                c_rows = sm.robust_mean(np.array([sm.resample(data.wave[c, t], data.wave[c, r], cont[int(r)])
                                                  for r in rows_used]), axis=0)
                if cont_mode == "rows":
                    c_new = c_rows
                else:
                    if cont_mode == "all":
                        use, wts = sky_rows_a, None
                    elif cont_mode.startswith("sky"):
                        k = int(cont_mode[3:])
                        dist = np.hypot(*(data.xy[sky_rows_a] - data.xy[t]).T)
                        o = np.argsort(dist)[:k]
                        use = sky_rows_a[o]
                        wts = 1.0 / np.maximum(dist[o], 5.0)[:, None]
                    stack = np.array([sm.resample(data.wave[c, t], data.wave[c, r], cont[int(r)]) for r in sky_rows_a]) \
                        if cont_mode == "plane" else \
                        np.array([sm.resample(data.wave[c, t], data.wave[c, r], cont[int(r)]) for r in use])
                    if cont_mode == "plane":
                        X = np.column_stack([np.ones(len(sky_rows_a)), data.xy[sky_rows_a]])
                        good = np.isfinite(stack).all(axis=1)
                        coef = np.linalg.lstsq(X[good], np.nan_to_num(stack[good]), rcond=None)[0]
                        for _ in range(2):
                            r_ = stack - X @ coef
                            s_ = 1.4826 * np.nanmedian(np.abs(r_[good]))
                            g2 = good & (np.nanmedian(np.abs(r_), axis=1) < 4 * s_)
                            coef = np.linalg.lstsq(X[g2], np.nan_to_num(stack[g2]), rcond=None)[0]
                        c_new = np.array([1.0, *data.xy[t]]) @ coef
                    else:
                        c_new = sm.robust_mean(stack, axis=0, weights=None if wts is None else
                                               np.broadcast_to(wts, stack.shape))
                s_ = np.nan_to_num(sky[c, i]) - np.nan_to_num(c_rows) + np.nan_to_num(c_new)
                lines_only = s_ - np.nan_to_num(c_new)
                k = _self_scale(data.flux[c, t], data.err[c, t], data.mask[c, t], s_,
                                lines_only - median_filter(lines_only, 151, mode="nearest"))
                out[c, i] = k * s_
        return out
    return method


METHODS = {
    "production": method_production,
    # The pipeline's own sky_subtract(method=...) (apred/visit/skyhybrid.py).
    "pipe_rows": lambda d, s, t, c: method_production(d, s, t, c, method="rows"),
    "pipe_hybrid": lambda d, s, t, c: method_production(d, s, t, c, method="hybrid"),
    "empirical_mean": method_empirical,
    "empirical_self": _empirical_self,
    "empirical_row5_self": lambda d, s, t, c: _empirical_self(d, s, t, c, nearest_rows=5),
    "empirical_row10_self": lambda d, s, t, c: _empirical_self(d, s, t, c, nearest_rows=10),
    "empirical_row5_all": make_empirical_lsq(5),
    "empirical_row10_all": make_empirical_lsq(10),
    "empirical_row20_all": make_empirical_lsq(20),
    "emp10_resampcorr": make_corrected_empirical(10, same_lsf=True),
    "empirical_block10_all": make_empirical_lsq(10, block=True),
    "emp10b_resampcorr": make_corrected_empirical(10, same_lsf=True, block=True),
    "emp10b_lsfcorr": make_corrected_empirical(10, same_lsf=False, block=True),
    "empirical_row4_all": make_empirical_lsq(4),
    "empirical_blockonly_all": make_empirical_lsq(10, block="only"),
    "emp4_lsfcorr": make_corrected_empirical(4, same_lsf=False),
    "empbo_lsfcorr": make_corrected_empirical(10, same_lsf=False, block="only"),
    "empbo_resampcorr": make_corrected_empirical(10, same_lsf=True, block="only"),
    "hyb_tmpl": with_context(make_corrected_empirical(10), template="auto"),
    "hyb_tmpl_resamp": with_context(make_corrected_empirical(10, same_lsf=True), template="auto"),
    "split_rows": make_split_continuum("rows"),
    "split_bo_sky10": make_split_continuum("sky10", block="only"),
    "split_all": make_split_continuum("all"),
    "split_sky5": make_split_continuum("sky5"),
    "split_sky10": make_split_continuum("sky10"),
    "split_plane": make_split_continuum("plane"),
    "emp10_lsfcorr": make_corrected_empirical(10, same_lsf=False),
    "emp20_lsfcorr": make_corrected_empirical(20, same_lsf=False),
    "lsf_nowidth": make_lsf_method(fit_width_scale=False),
    "lsf_mean": make_lsf_method(),
    "lsf_plane": make_lsf_method(amp_mode="plane"),
    "lsf_nearest": make_lsf_method(amp_mode="nearest", nearest=10),
    "lsf_mean_self": make_lsf_method(self_scale=True),
    "lsf_mean_selfall": make_lsf_method(self_scale=True, scale_all=True),
    "lsf_nowidth_self": make_lsf_method(fit_width_scale=False, self_scale=True),
    "empirical_all_lsq": make_empirical_lsq(None),
    "lsf_selfall_row10": make_lsf_method(self_scale=True, scale_all=True, residual_rows=10),
    "lsf_selfall_width": make_lsf_method(self_scale=True, scale_all=True, self_width=True, self_shift=True),
    "lsf_selfall_width_row10": make_lsf_method(self_scale=True, scale_all=True, self_width=True,
                                               self_shift=True, residual_rows=10),
    "lsf_plane_self": make_lsf_method(amp_mode="plane", self_scale=True),
    "lsf_plane_shift": make_lsf_method(amp_mode="plane", self_shift=True),
}


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def reference_lines(data, clean):
    """Line list and line-pixel masks used for the metrics (independent of
    the method): lines found in all clean rows; per chip a (row, pixel)
    mask of strong-line pixels and of line-free continuum pixels."""
    out = []
    for c in range(3):
        lw, peak = sm.find_lines(data.wave[c], data.flux[c], clean[::2], nsigma=8)
        med = np.nanmedian(data.flux[c][clean], axis=0)
        out.append(SimpleNamespace(line_wave=lw, peak=peak))
    return out


def metrics(data, target_rows, sky, reflines, *, halfwin=3, contbin=128):
    """Residual statistics of the targets.

    Returns
    -------
    dict
        Per chip (lists of 3): ``line_frac`` (ntarget,) RMS of the residual
        over line windows / RMS of the line flux; ``line_chi`` (ntarget,)
        RMS of residual/err in line windows; ``cont_chi`` (ntarget,) RMS of
        residual/err off lines; ``cont_frac`` (ntarget, nbin) binned median
        residual / continuum level; ``per_line`` (ntarget, nline)
        integrated residual / integrated line flux; ``resid`` (ntarget,
        npix) residual / err.
    """
    res = {k: [] for k in ("line_frac", "line_chi", "cont_chi", "cont_frac", "cont_abs", "per_line", "line_rms", "zresid",
                           "hp_chi", "hp_abs", "hp_stack", "hp_stack_err", "hp_wave")}
    npix = data.flux.shape[2]
    for c in range(3):
        lw = reflines[c].line_wave
        R = data.flux[c][target_rows] - sky[c]
        E = data.err[c][target_rows]
        M = (data.mask[c][target_rows] & sm.BADMASK) > 0
        bad = M | ~np.isfinite(R) | ~np.isfinite(E) | (E <= 0)
        lf, lc, cc, cf, pl, lr, ca = [], [], [], [], [], [], []
        hpc, hpa, hps, hpe = [], [], [], []
        wref = data.wave[c, target_rows[0]]
        for i, t in enumerate(target_rows):
            x = sm.pixel_of_wave(data.wave[c, t], lw)
            win = np.zeros(npix, bool)
            perl = np.full(lw.size, np.nan)
            perr = np.full(lw.size, np.nan)
            f = data.flux[c, t]
            base = median_filter(np.nan_to_num(f), 61, mode="nearest")
            for j, xx in enumerate(x):
                if not np.isfinite(xx):
                    continue
                lo, hi = int(round(xx)) - halfwin, int(round(xx)) + halfwin + 1
                if lo < 0 or hi > npix or bad[i, lo:hi].any():
                    continue
                win[lo:hi] = True
                lflux = np.sum(f[lo:hi] - base[lo:hi])
                perl[j] = np.sum(R[i, lo:hi]) / lflux if lflux > 0 else np.nan
                perr[j] = np.sqrt(np.mean(R[i, lo:hi] ** 2)) / max(np.max(f[lo:hi] - base[lo:hi]), 1e-6)
            g = win & ~bad[i]
            lineflux = (f - base)[g]
            lf.append(np.sqrt(np.mean(R[i, g] ** 2)) / np.sqrt(np.mean(lineflux**2)) if g.sum() else np.nan)
            lc.append(np.sqrt(np.mean((R[i, g] / E[i, g]) ** 2)) if g.sum() else np.nan)
            off = ~binary_dilation(win, iterations=3) & ~bad[i]
            # Full-resolution continuum features: high-passed off-line residual.
            rr = np.where(off, R[i], np.nan)
            fill = np.where(off, R[i], np.nanmedian(rr) if off.sum() else 0.0)
            hp = np.where(off, R[i] - median_filter(fill, 41, mode="nearest"), np.nan)
            hpc.append(np.sqrt(np.nanmean((hp / E[i]) ** 2)) if off.sum() else np.nan)
            hpa.append(np.sqrt(np.nanmean(hp ** 2)) if off.sum() else np.nan)
            hps.append(sm.resample(wref, data.wave[c, t], hp))
            hpe.append(sm.resample(wref, data.wave[c, t], np.where(off, E[i], np.nan)))
            cc.append(np.sqrt(np.mean((R[i, off] / E[i, off]) ** 2)) if off.sum() else np.nan)
            nb = npix // contbin
            cbin = np.full(nb, np.nan)
            cabs = np.full(nb, np.nan)
            for b in range(nb):
                s = slice(b * contbin, (b + 1) * contbin)
                o = off[s]
                if o.sum() > contbin // 4:
                    cabs[b] = np.median(R[i, s][o])
                    cbin[b] = cabs[b] / max(np.median(f[s][o]), 1e-6)
            ca.append(cabs)
            cf.append(cbin)
            pl.append(perl)
            lr.append(perr)
        res["line_frac"].append(np.array(lf))
        res["line_chi"].append(np.array(lc))
        res["cont_chi"].append(np.array(cc))
        res["cont_frac"].append(np.array(cf))
        res["cont_abs"].append(np.array(ca))
        res["hp_chi"].append(np.array(hpc))
        res["hp_abs"].append(np.array(hpa))
        hps, hpe = np.array(hps), np.array(hpe)
        nn = np.sum(np.isfinite(hps), axis=0)
        res["hp_stack"].append(np.where(nn >= 5, np.nanmean(hps, axis=0), np.nan))
        res["hp_stack_err"].append(np.sqrt(np.nanmean(hpe ** 2, axis=0)) / np.sqrt(np.maximum(nn, 1)))
        res["hp_wave"].append(wref)
        res["per_line"].append(np.array(pl))
        res["line_rms"].append(np.array(lr))
        res["zresid"].append(np.where(bad, np.nan, R / np.where(E > 0, E, 1)).astype(np.float32))
    return res


def summarize(m):
    """One-line summary per chip: medians over targets."""
    out = {}
    for c, ch in enumerate(CHIPS):
        out[ch] = dict(
            line_frac=float(np.nanmedian(m["line_frac"][c])),
            line_chi=float(np.nanmedian(m["line_chi"][c])),
            cont_chi=float(np.nanmedian(m["cont_chi"][c])),
            cont_frac=float(np.nanmedian(np.abs(m["cont_frac"][c]))),
            per_line_abs=float(np.nanmedian(np.abs(m["per_line"][c]))),
            cont_abs=float(np.nanmedian(np.abs(m["cont_abs"][c]))),
            cont_abs_rms=float(np.sqrt(np.nanmean(m["cont_abs"][c] ** 2))),
            line_rms=float(np.nanmedian(m["line_rms"][c])),
            hp_chi=float(np.nanmedian(m["hp_chi"][c])),
            hp_abs=float(np.nanmedian(m["hp_abs"][c])),
            # common (systematic) feature residual: RMS of the target-averaged
            # high-passed residual, in units of its noise and in counts
            hp_stack_chi=float(np.sqrt(np.nanmean((m["hp_stack"][c] / m["hp_stack_err"][c]) ** 2))),
            hp_stack_abs=float(np.sqrt(np.nanmean(m["hp_stack"][c] ** 2))),
        )
    return out


# ----------------------------------------------------------------------
# Star injection (robustness of the self-scaling)
# ----------------------------------------------------------------------
def load_star(cframe_files, *, percentile=80):
    """A real sky-subtracted stellar spectrum from apCframe files (a, b, c):
    the science fiber at the given percentile of median flux.  Returns
    (wave (3, npix), flux (3, npix)) normalized to median 1 per chip."""
    fl, wv = [], []
    for f in cframe_files:
        with fits.open(f) as h:
            fl.append(h[1].data.astype(float)); wv.append(h[4].data.astype(float))
    med = np.nanmedian(fl[1], axis=1)
    order = np.argsort(med)
    good = order[np.isfinite(med[order]) & (med[order] > 0)]
    row = good[int(len(good) * percentile / 100)]
    flux = np.array([f[row] / np.nanmedian(f[row]) for f in fl])
    return np.array([w[row] for w in wv]), flux


def inject(data, target_rows, star, factor):
    """Copy of ``data`` with the star added to the target rows, at
    ``factor`` times each row's sky continuum level."""
    out = copy.copy(data)
    out.flux = data.flux.copy()
    swave, sflux = star
    for c in range(3):
        for t in target_rows:
            cont = np.nanpercentile(data.flux[c, t, 200:1850], 20)
            s_ = sm.resample(data.wave[c, t], swave[c], sflux[c])
            out.flux[c, t] += factor * cont * np.nan_to_num(s_, nan=1.0)
    return out


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def inject_continuum(data, name, level, *, velocity=0.0, rows=None):
    """Copy of ``data`` with a stellar/solar continuum added to every row:
    ``level`` counts per pixel times (1 + template features drawn with that
    row's own LSF and wavelengths).  Simulates moonlight or diffuse
    starlight whose absorption lines are blurred by each fiber's LSF."""
    out = copy.copy(data)
    out.flux = data.flux.copy()
    tpl = load_templates()
    thp = sm.highpass_template(tpl["wave"], tpl[name])
    npix = data.flux.shape[2]
    rows = range(data.flux.shape[1]) if rows is None else rows
    for c in range(3):
        for r in rows:
            w = data.wave[c, r]
            if not np.all(np.isfinite(w)):
                continue
            tl = sm.template_linelist(tpl["wave"], thp, w, velocity=velocity, nknot=2, name=name)
            feat = sm.line_matrix(data.lsf[c], int(r), w, tl, npix) @ np.full(tl.size, float(level))
            out.flux[c, r] = data.flux[c, r] + level + feat
    # No noise is added: the residual of the injected light is purely systematic.
    return out


def run(data, layouts, methods, *, max_targets=None, seed=1, verbose=True, keep_resid=(),
        star=None, factors=(0,)):
    """Evaluate every method on every layout.

    Returns
    -------
    results : list of dict
        layout, nsky, method, per-chip summary and per-target arrays.
    """
    clean, usable = classify_rows(data)
    reflines = reference_lines(data, clean)
    results = []
    rng = np.random.default_rng(seed)
    for lname, sky_rows in layouts:
        targets = np.setdiff1d(clean, sky_rows)
        if max_targets and targets.size > max_targets:
            targets = np.sort(rng.choice(targets, max_targets, replace=False))
        ctx = {"linelist": LINELIST}
        for factor, mname in [(f, m_) for f in factors for m_ in methods]:
            t0 = time.time()
            dmod = data if factor == 0 else inject(data, targets, star, factor)
            sky = METHODS[mname](dmod, sky_rows, targets, ctx)
            m = metrics(data, targets, sky, reflines)
            s = summarize(m)
            entry = dict(layout=lname, nsky=len(sky_rows), method=mname, targets=targets, star=factor,
                         summary=s, time=time.time() - t0,
                         **{k: v for k, v in m.items() if k != "zresid"})
            if (lname, mname) in keep_resid or "all" in keep_resid:
                entry["zresid"] = m["zresid"]
            results.append(entry)
            if verbose:
                print(f"{lname:14s} {len(sky_rows):3d} star={factor:<4g} {mname:22s} "
                      + "  ".join(f"{ch}: lf={s[ch]['line_frac']:.4f} lchi={s[ch]['line_chi']:.2f} "
                                  f"cchi={s[ch]['cont_chi']:.2f} cf={s[ch]['cont_frac']:.4f}"
                                  for ch in CHIPS)
                      + f"  ({time.time() - t0:.0f}s)", flush=True)
    return results, reflines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("instrument"); p.add_argument("mjd"); p.add_argument("frame")
    p.add_argument("--lsfid", required=True)
    p.add_argument("--confsummary", help="confSummary of the all-sky frame (fiber positions)")
    p.add_argument("--real", nargs="*", default=[], help="confSummary files giving real sky layouts")
    p.add_argument("--nreal", type=int, default=6)
    p.add_argument("--random", nargs="*", type=int, default=[35], help="random layout sizes")
    p.add_argument("--nrandom", type=int, default=3)
    p.add_argument("--methods", nargs="*", default=list(METHODS))
    p.add_argument("--max-targets", type=int, default=None)
    p.add_argument("--keep", nargs="*", default=[], help="layout:method pairs whose residual images to keep")
    p.add_argument("--star", nargs=3, help="apCframe a/b/c files giving a star to inject")
    p.add_argument("--factors", nargs="*", type=float, default=[0])
    p.add_argument("--linelist", default="data", help="'data' or a line list file (data/skylines)")
    p.add_argument("--output", required=True)
    p.add_argument("--inject-continuum", nargs=2, metavar=("TEMPLATE", "LEVEL"),
                   help="add a template continuum (counts/pixel) to every fiber, drawn with its own LSF")
    p.add_argument("--inject-velocity", type=float, default=0.0)
    p.add_argument("--sky-and-unassigned", action="store_true",
                   help="use only sky and unassigned fibers of --confsummary (science configurations)")
    a = p.parse_args(argv)
    global LINELIST, ROW_SUBSET
    LINELIST = a.linelist
    if a.sky_and_unassigned:
        from pydl.pydlutils.yanny import yanny
        fm = yanny(a.confsummary)["FIBERMAP"]
        ft = np.char.strip(np.asarray(fm["fiberType"]).astype(str))
        cat = np.char.strip(np.asarray(fm["category"]).astype(str))
        fid = np.asarray(fm["fiberId"])
        sel = (ft == "APOGEE") & (fid > 0) & (np.char.startswith(cat, "sky") | (np.asarray(fm["assigned"]) == 0))
        ROW_SUBSET = np.unique(300 - fid[sel])
        print(f"{ROW_SUBSET.size} sky/unassigned rows", flush=True)
    data = load_frame(a.instrument, a.mjd, a.frame, a.lsfid, confsummary=a.confsummary)
    clean, usable = classify_rows(data)
    print(f"{len(clean)} clean rows, {len(usable)} usable rows", flush=True)
    if a.inject_continuum:
        data = inject_continuum(data, a.inject_continuum[0], float(a.inject_continuum[1]),
                                velocity=a.inject_velocity)
        print(f"injected {a.inject_continuum[0]} continuum of {a.inject_continuum[1]} counts/pixel", flush=True)
    layouts = real_layouts(a.real, usable, max_layouts=a.nreal) if a.real else []
    for n in a.random:
        layouts += random_layouts(usable, n, a.nrandom)
    keep = [tuple(k.split(":")) for k in a.keep]
    if "all" in a.keep:
        keep = ["all"]
    star = load_star(a.star) if a.star else None
    results, reflines = run(data, layouts, a.methods, max_targets=a.max_targets, keep_resid=keep,
                            star=star, factors=a.factors)
    np.save(a.output, dict(results=results, clean=clean, usable=usable,
                           line_wave=[r.line_wave for r in reflines], xy=data.xy,
                           wave=data.wave[:, 150], frame=a.frame, mjd=a.mjd,
                           instrument=a.instrument), allow_pickle=True)


if __name__ == "__main__":
    main()
