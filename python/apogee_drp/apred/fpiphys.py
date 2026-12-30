# Physical FPI wavelength model
#
# An alternative to the line-by-line FPI wavelength solution of fpi.fpiwavesol.
# Selected with the "fpiwave" switch (apogee_drp.fpiwave_method); the
# line-by-line solution stays the default and the fallback.
#
# Model (a port of the nightly FPI comb fit of Saydjari's ApogeeReduction.jl,
# with two additions measured on 2021-2026 APO and LCO data):
#
#   * every FPI peak of order m sits at
#         lambda_m = 2 D / (m + eps) * (1 + delta_c(m) / c)
#     D (cavity size) is set each night from the night's Gaussian arc lines,
#     eps is fixed per era, delta_c(m) is a smooth per-chip correction to the
#     line spacing, fixed per era (data/fpi/fpiphys-<obs>.json);
#   * per fiber, lambda is ONE quartic in a common pixel coordinate xt for the
#     three chips: xt = xi on chip b and xt = p0_c + p1_c xi on chips a and c,
#     xi = (x - 1023) / 2048;
#   * after D is set, each chip gets a fixed per-era cubic in pixel, fitted to
#     the arc residuals of the era's nights, so that the model follows the arcs'
#     low-order shape on every chip.  The Gaussian arc lines stay the wavelength
#     zero point; the arcs are not refit.
#
# Validation: wave_pca/REPORT.md sections 11-12 (apogee-drp-debugging).

from __future__ import division, print_function, absolute_import

import os
import json
import numpy as np
from scipy.optimize import least_squares
from astropy.io import fits

C = 299792458.0              # m/s
CHIPS = ['a', 'b', 'c']
WPORDER = 4                  # quartic in xt
NSIG = 4.0                   # peak clipping, in robust sigma
MAXANG = 0.2                 # cap on the clipping sigma (Angstrom)
MINANG = 1e-4                # floor on the clipping sigma (Angstrom, ~2 m/s; real peaks scatter ~3e-3)
NITER = 3                    # clip iterations per fiber
EDGEPIX = 5                  # drop FPI peaks this close to the detector edges
MINPEAKS = 20                # minimum peaks per chip for a fiber fit
MINARCS = 500                # minimum arc lines to set D


def tablefile(observatory):
    """Path of the per-era parameter table for an observatory ('apo' or 'lco')."""
    root = os.environ.get('APOGEE_DRP_DIR')
    if root is None or not os.path.isdir(os.path.join(root, 'data', 'fpi')):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
    return os.path.join(root, 'data', 'fpi', 'fpiphys-%s.json' % observatory)


def load_eras(observatory, filename=None):
    """Read the per-era parameters.

    Parameters
    ----------
    observatory : str
        'apo' or 'lco'.
    filename : str, optional
        Table to read instead of data/fpi/fpiphys-<observatory>.json.

    Returns
    -------
    list of dict
        One entry per era, with keys name, mjdmin, mjdmax, D0, eps,
        delta (per chip: m, ms) and arccubic (per chip, m/s, highest power
        first, in u = (x - 1023.5) / 1024).
    """
    if filename is None:
        filename = tablefile(observatory)
    with open(filename) as f:
        tab = json.load(f)
    return tab['eras']


def select_era(eras, mjd):
    """The era containing ``mjd``; outside every era, the nearest one."""
    mjd = int(mjd)
    for e in eras:
        if e['mjdmin'] <= mjd <= e['mjdmax']:
            return e
    dist = [min(abs(mjd - e['mjdmin']), abs(mjd - e['mjdmax'])) for e in eras]
    return eras[int(np.argmin(dist))]


def delta_ms(era, ichip, m):
    """Spacing correction delta_c(m) in m/s for chip index ``ichip``."""
    d = era['delta'].get(CHIPS[ichip])
    m = np.asarray(m, float)
    if d is None or len(d['m']) == 0:
        return np.zeros(m.shape)
    return np.interp(m, np.asarray(d['m'], float), np.asarray(d['ms'], float))


def arccubic_ms(era, ichip, x):
    """Per-era arc-shape correction (m/s) for chip index ``ichip`` at pixel ``x``."""
    cf = era['arccubic'].get(CHIPS[ichip])
    if cf is None:
        return np.zeros(np.shape(x))
    return np.polyval(cf, (np.asarray(x, float) - 1023.5) / 1024.0)


def fpi_orders(fpilines, fpilinestr, D0, eps):
    """Integer FPI order m of every measured peak, from its line id.

    The order of each unique line follows from its line-list wavelength,
    m = round(2 D0 / lambda - eps).  Line ids whose order is shared with
    another line id on the same chip are dropped (m = -1), as are peaks
    within EDGEPIX pixels of the detector edges.

    Returns
    -------
    numpy.ndarray of int, one per row of ``fpilines``
    """
    order = np.full(len(fpilines), -1, int)
    lid = np.asarray(fpilines['lineid'])
    chip = np.asarray(fpilines['chip']).astype(str)
    x = np.asarray(fpilines['pars'])[:, 1]
    for c in CHIPS:
        s = np.asarray(fpilinestr['chip']).astype(str) == c
        ids = np.asarray(fpilinestr['id'])[s]
        w = np.asarray(fpilinestr['wave'], float)[s]
        ok = np.isfinite(w) & (w > 1.4e4) & (w < 1.8e4)
        ids, w = ids[ok], w[ok]
        m = np.round(2 * D0 / w - eps).astype(int)
        u, cnt = np.unique(m, return_counts=True)
        dup = np.isin(m, u[cnt > 1])
        lut = dict(zip(ids[~dup], m[~dup]))
        sel = np.where(chip == c)[0]
        order[sel] = [lut.get(int(i), -1) for i in lid[sel]]
    order[(x < EDGEPIX) | (x > 2047 - EDGEPIX)] = -1
    return order


def _design(xt):
    return np.vander(xt, WPORDER + 1, increasing=True)


def _xform(p, xi, ch):
    """Common pixel coordinate: identity on chip b, linear on chips a and c."""
    xt = np.array(xi, float, copy=True)
    for k, cc in enumerate((0, 2)):
        m = ch == cc
        xt[m] = p[2 * k] + p[2 * k + 1] * xi[m]
    return xt


def fit_fiber(x, ch, T):
    """Fit one fiber: quartic in xt through the comb targets.

    Parameters
    ----------
    x : array
        0-based pixel positions of the FPI peaks.
    ch : array of int
        Chip index (0, 1, 2) of each peak.
    T : array
        Comb target wavelength of each peak (Angstrom).

    Returns
    -------
    p : array
        Chip transforms [p0_a, p1_a, p0_c, p1_c].
    co : array
        Quartic coefficients (increasing powers of xt).
    good : array of bool
        Peaks kept after clipping.
    """
    xi = (np.asarray(x, float) - 1023.0) / 2048.0
    T = np.asarray(T, float)
    Tm = T.mean()
    # starting chip transforms from per-chip linear fits
    lin = [np.polyfit(xi[ch == cc], T[ch == cc], 1) for cc in range(3)]
    sb, ub = lin[1]
    p = np.array([(lin[0][1] - ub) / sb, lin[0][0] / sb, (lin[2][1] - ub) / sb, lin[2][0] / sb])
    good = np.ones(len(T), bool)

    def resid(pp, msk):
        A = _design(_xform(pp, xi[msk], ch[msk]))
        co, *_ = np.linalg.lstsq(A, T[msk] - Tm, rcond=None)
        return (T[msk] - Tm) - A @ co

    for it in range(NITER):
        p = least_squares(resid, p, args=(good,), method='lm', x_scale='jac').x
        A = _design(_xform(p, xi, ch))
        co, *_ = np.linalg.lstsq(A[good], T[good] - Tm, rcond=None)
        r = (T - Tm) - A @ co
        ng = np.zeros_like(good)
        for cc in range(3):
            m = ch == cc
            if m.sum() < 5:
                continue
            ref = r[m & good] if (m & good).sum() >= 5 else r[m]
            q16, q50, q84 = np.percentile(ref, [16, 50, 84])
            s = min(MAXANG, max(MINANG, 0.5 * (q84 - q16)))
            ng[m] = np.abs(r[m] - q50) <= NSIG * s
        if np.array_equal(ng, good):
            break
        good = ng
    co = co.copy()
    co[0] += Tm
    return p, co, good


def fiber_wave(p, co, ichip, x):
    """Wavelength of the fitted fiber on chip ``ichip`` at pixels ``x``."""
    xi = (np.asarray(x, float) - 1023.0) / 2048.0
    return _design(_xform(p, xi, np.full(len(xi), ichip))) @ co


def read_arclines(linesfile, mjd):
    """Tonight's Gaussian arc lines from the DailyWave line table (apWave-<MJD>_lines.fits).

    Only lines the DailyWave fit itself used, from frames of this MJD.

    Returns
    -------
    dict of arrays: row, chip (0-2), pixel, pixelerr, wave, group
    """
    t = fits.getdata(linesfile, 1)
    names = [n.lower() for n in t.columns.names]
    col = lambda n: t.field(names.index(n))
    mjdf = col('frameid') // 10000 + 55562
    ok = ((col('failed') == 0) & (col('bad') == 0) & (col('peak') > 100) &
          (col('pixel') >= 0) & (col('pixel') <= 2047) & (col('used') == 1) & (mjdf == int(mjd)))
    return dict(row=col('row')[ok].astype(int), chip=col('chip')[ok].astype(int) - 1,
                pixel=col('pixel')[ok].astype(float), pixelerr=col('pixelerr')[ok].astype(float),
                wave=col('wave')[ok].astype(float), group=col('group')[ok].astype(int))


def anchor(arcs, fibers):
    """Set the cavity size D from the arcs.

    Fits v = c (lambda_arc - lambda_model(x_arc)) / lambda_arc as
    v = -c dD/D + (c dlambda/dx / lambda) * shift_g, with one pixel shift per
    arc group (the arcs are not at the FPI frame's pixel positions), weighted,
    with clipping.

    Parameters
    ----------
    arcs : dict
        From read_arclines.
    fibers : dict
        row -> (p, co) of the fitted fibers.

    Returns
    -------
    dict with dD_over_D, shifts_px, arc_rms_ms, narc, or None with too few lines.
    """
    keep = np.array([r in fibers for r in arcs['row']], bool)
    if keep.sum() < MINARCS:
        return None
    row, chip, pix = arcs['row'][keep], arcs['chip'][keep], arcs['pixel'][keep]
    wav, perr, grp = arcs['wave'][keep], arcs['pixelerr'][keep], arcs['group'][keep]
    ls = np.empty(len(row))
    dl = np.empty(len(row))
    for k in np.unique(row * 3 + chip):
        m = (row * 3 + chip) == k
        r, c = k // 3, k % 3
        p, co = fibers[r]
        ls[m] = fiber_wave(p, co, c, pix[m])
        dl[m] = (fiber_wave(p, co, c, pix[m] + 0.5) - fiber_wave(p, co, c, pix[m] - 0.5))
    v = C * (wav - ls) / wav
    Dl = C * dl / ls
    ug, gi = np.unique(grp, return_inverse=True)
    A = np.zeros((len(v), 1 + len(ug)))
    A[:, 0] = -C
    A[np.arange(len(v)), 1 + gi] = Dl
    w = 1.0 / ((perr * Dl) ** 2 + 300.0 ** 2)   # single arc lines scatter by 350-650 m/s
    good = np.zeros(len(v), bool)
    for g in range(len(ug)):
        for c in range(3):
            m = (gi == g) & (chip == c)
            if m.any():
                good[m] = np.abs(v[m] - np.median(v[m])) < 3000
    for it in range(6):
        Aw = A[good] * w[good, None]
        sol = np.linalg.solve(Aw.T @ A[good], Aw.T @ v[good])
        z = (v - A @ sol) * np.sqrt(w)
        s = 1.4826 * np.median(np.abs(z[good]))
        ngd = np.abs(z) < 4 * s
        if np.array_equal(ngd, good):
            break
        good = ngd
    res = (v - A @ sol)[good]
    return dict(dD_over_D=float(sol[0]), shifts_px=[float(s) for s in sol[1:]],
                arc_rms_ms=float(np.std(res)), narc=int(good.sum()))


def common_shift(waves, refwaves, step=40, nclip=3):
    """The one pixel shift that takes a wavelength solution onto a reference one.

    Least squares of waves - refwaves = s * d(refwaves)/dx over all the
    fibers and chips given, with 5 sigma clipping.

    Parameters
    ----------
    waves, refwaves : (3, nfiber, 2048) arrays
        Wavelengths of the same fibers.
    step : int, optional
        Use every ``step``-th pixel.
    nclip : int, optional
        Clipping iterations.

    Returns
    -------
    shift : float
        Pixels.
    shift_ms : float
        The same as a velocity (m/s), at the median dispersion.
    """
    disp = np.gradient(refwaves, axis=2)[:, :, step // 2::step]
    ref = refwaves[:, :, step // 2::step]
    dv = (C * (waves[:, :, step // 2::step] - ref) / ref).ravel()
    dl = (C * disp / ref).ravel()
    shift = np.median(dv / dl)
    for _ in range(nclip):
        res = dv - shift * dl
        sig = 1.4826 * np.median(np.abs(res))
        good = np.abs(res) <= 5 * sig + 1e-6
        shift = np.sum(dv[good] * dl[good]) / np.sum(dl[good] ** 2)
    return float(shift), float(shift * np.median(dl))


def physical_wavesol(fpilines, fpilinestr, arcs, era, norder=4, verbose=True):
    """Physical FPI wavelength solution for one FPI exposure.

    Parameters
    ----------
    fpilines : table
        The exposure's measured FPI peaks with line ids (output of
        fpi.getfpiwave / fpi.fpiwavesol: columns row, chip, pars, lineid).
    fpilinestr : table
        Unique FPI lines (id, chip, wave): only used to give each line id its order.
    arcs : dict
        Tonight's arc lines (read_arclines).
    era : dict
        Per-era parameters (select_era).
    norder : int, optional
        Order of the per-chip polynomial written to WAVEPARS (default 4).

    Returns
    -------
    wcoef : (3, norder+1, 300) array
        Per-chip polynomial coefficients (highest power first, as fpiwavesol).
    waves : (3, 300, 2048) array
        Wavelengths; NaN for fibers without a solution.
    ok : (300,) bool array
        Fibers with a physical solution.
    info : dict
        Anchor results and per-fiber fit rms (m/s), for the header.
    Returns None when the arcs cannot set D (caller falls back).
    """
    D0, eps = float(era['D0']), float(era['eps'])
    m = fpi_orders(fpilines, fpilinestr, D0, eps)
    use = m > 0
    if 'success' in fpilines.colnames:
        use &= np.asarray(fpilines['success'], bool)
    use &= np.isfinite(np.asarray(fpilines['pars'])[:, 1])
    if 'perr' in fpilines.colnames:   # peaks with a poorly measured centre
        perr = np.asarray(fpilines['perr'])[:, 1]
        use &= np.isfinite(perr) & (perr > 0) & (perr < 0.5)
    rows_all = np.asarray(fpilines['row'])[use]
    chip_all = np.searchsorted(CHIPS, np.asarray(fpilines['chip']).astype(str)[use])
    x_all = np.asarray(fpilines['pars'])[use, 1].astype(float)
    m_all = m[use]
    fibers = {}
    rms = np.full(300, np.nan)
    for r in np.unique(rows_all):
        s = rows_all == r
        ch, x, mm = chip_all[s], x_all[s], m_all[s]
        if any((ch == cc).sum() < MINPEAKS for cc in range(3)):
            continue
        T = 2 * D0 / (mm + eps)
        for cc in range(3):
            T[ch == cc] *= 1 + delta_ms(era, cc, mm[ch == cc]) / C
        try:
            p, co, good = fit_fiber(x, ch, T)
        except Exception:
            continue
        res = T - _design(_xform(p, (x - 1023.0) / 2048.0, ch)) @ co
        rms[r] = np.std(res[good]) / T.mean() * C
        fibers[int(r)] = (p, co)
    if len(fibers) == 0:
        return None
    anc = anchor(arcs, fibers)
    if anc is None:
        return None
    pix = np.arange(2048, dtype=float)
    waves = np.full((3, 300, 2048), np.nan)
    wcoef = np.zeros((3, norder + 1, 300))
    ok = np.zeros(300, bool)
    for r, (p, co) in fibers.items():
        for cc in range(3):
            w = fiber_wave(p, co, cc, pix) * (1 - anc['dD_over_D'])
            w *= 1 + arccubic_ms(era, cc, pix) / C
            waves[cc, r] = w
            wcoef[cc, :, r] = np.polyfit(pix, w, norder)
        ok[r] = True
    info = dict(anc, era=era['name'], D=D0 * (1 - anc['dD_over_D']), eps=eps,
                nfiber=int(ok.sum()), fiber_rms_ms=float(np.nanmedian(rms)))
    if verbose:
        print('Physical FPI model: era %s, %d fibers, D/D0-1 = %.3e, arc rms %.0f m/s (%d lines), '
              'median fiber rms %.1f m/s' % (info['era'], info['nfiber'], -anc['dD_over_D'],
                                             anc['arc_rms_ms'], anc['narc'], info['fiber_rms_ms']))
    return wcoef, waves, ok, info
