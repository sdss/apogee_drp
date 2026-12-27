"""LSF-matched sky model for APOGEE exposures.

The production sky subtraction (:func:`.sky.sky_subtract`) averages the
spectra of nearby sky fibers on the target fiber's wavelength grid.  The
sky lines of one fiber then carry that fiber's LSF and are resampled with
a cubic spline, so they don't match the line shapes of the target fiber.

This module separates the sky of each fiber into

* airglow lines, modeled as amplitudes times the fiber's own
  Gauss-Hermite LSF (apLSF ``LSFPARS``) at line centers known in
  wavelength, and
* everything else (continuum, lines too weak to fit, fit errors), the
  *residual*, which is smooth enough to be averaged and resampled.

The sky of a target fiber is the mean line amplitudes of the sky fibers
(optionally a smooth function of focal-plane position) drawn with the
target's LSF on the target's pixels, plus the mean residual of the sky
fibers on the target's wavelengths.  No sharp feature is ever resampled.

Main entry points: :class:`ChipLSF` (profiles from LSFPARS),
:func:`find_lines` (line list from the data), :func:`fit_fiber`
(per-fiber line fit) and :func:`sky_model` (sky for target fibers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter
from scipy.special import ndtr, eval_hermitenorm
from scipy import sparse
from scipy.sparse.linalg import lsqr

from ...utils.lsf_parameters import check_wing_type, integrated_wing, unpack_parameters

BADMASK = 16639


def _integrated_basis(offset, sigma, order, binsize=1.0):
    """Unit-area pixel-integrated Hermite basis (as ``apstar_lsf``)."""
    lo = (offset - 0.5 * binsize) / sigma
    hi = (offset + 0.5 * binsize) / sigma
    phi_lo = np.exp(-0.5 * lo**2) / np.sqrt(2 * np.pi)
    phi_hi = np.exp(-0.5 * hi**2) / np.sqrt(2 * np.pi)
    basis = [ndtr(hi) - ndtr(lo)]
    for m in range(1, order + 1):
        basis.append(
            (phi_lo * eval_hermitenorm(m - 1, lo) - phi_hi * eval_hermitenorm(m - 1, hi))
            / np.sqrt(math.factorial(m))
        )
    return basis


class ChipLSF:
    """Gauss-Hermite LSF of every fiber of one chip, from apLSF ``LSFPARS``.

    Parameters
    ----------
    lsfpars : ndarray, shape (nparam, 300)
        Packed parameters, column = detector row.
    halfwidth : int, optional
        Profiles are evaluated over +/- ``halfwidth`` pixels.  Default 10.
    """

    def __init__(self, lsfpars, halfwidth=10):
        self.lsfpars = np.asarray(lsfpars, dtype=np.float64)
        self.halfwidth = int(halfwidth)
        self._cache = {}

    def valid(self, row):
        """True if the row has a usable parameter vector."""
        try:
            self._unpacked_exact(row)
            return True
        except (ValueError, NotImplementedError):
            return False

    def _unpacked_exact(self, row):
        p = unpack_parameters(self.lsfpars[:, row])
        if p["nWpar"] != 2:
            raise NotImplementedError("only two-parameter wings are supported")
        check_wing_type(p["Wproftype"])  # 1 Gaussian, 2 Lorentzian
        return p

    def _unpacked(self, row):
        """Unpacked parameters of a row; a row without valid parameters uses
        the nearest row that has them."""
        if row not in self._cache:
            nrow = self.lsfpars.shape[1]
            for d in range(nrow):
                for r in (row - d, row + d):
                    if 0 <= r < nrow:
                        try:
                            self._cache[row] = self._unpacked_exact(r)
                            return self._cache[row]
                        except (ValueError, NotImplementedError):
                            pass
            raise ValueError("no valid LSF parameters")
        return self._cache[row]

    def sigma(self, row, x):
        """Core Gaussian sigma (pixels) of a row at pixel(s) ``x``."""
        p = self._unpacked(row)
        return np.polynomial.polynomial.polyval(np.asarray(x) + p["Xoffset"], p["GHcoefs"][0])

    def profiles(self, row, centers, width_scale=1.0):
        """LSF profiles of lines at sub-pixel ``centers`` of one row.

        Returns
        -------
        start : ndarray of int, shape (n,)
            First pixel of each profile.
        values : ndarray, shape (n, 2*halfwidth+1)
            Pixel-integrated profile, normalized to unit sum over the window
            (a Lorentzian wing extends beyond it).
        """
        p = self._unpacked(row)
        centers = np.atleast_1d(np.asarray(centers, dtype=np.float64))
        hw = self.halfwidth
        start = np.floor(centers).astype(int) - hw
        pix = start[:, None] + np.arange(2 * hw + 1)[None, :]
        offsets = pix - centers[:, None]
        coord = centers + p["Xoffset"]
        gh = np.array([np.polynomial.polynomial.polyval(coord, r) for r in p["GHcoefs"]])
        wings = np.array([np.polynomial.polynomial.polyval(coord, r) for r in p["Wcoefs"]])
        sig = np.maximum(gh[0] * width_scale, 0.3)[:, None]
        basis = _integrated_basis(offsets, sig, p["Horder"], p["binsize"])
        core = basis[0].copy()
        for m in range(1, p["Horder"] + 1):
            core += gh[m][:, None] * basis[m]
        wsig = np.maximum(wings[1] * width_scale, 0.3)[:, None]
        wing = integrated_wing(offsets, wsig, p["Wproftype"], p["binsize"])
        values = (1 - wings[0][:, None]) * core + wings[0][:, None] * wing
        return start, values / values.sum(axis=1, keepdims=True)


@dataclass
class LineList:
    """Lines with possibly several components (doublets).

    ``wave`` (nline,) is each line's reference wavelength; component k is
    at ``wave[group[k]] + offset[k]`` with relative strength ``weight[k]``
    (the weights of a line sum to 1).
    """
    wave: np.ndarray
    offset: np.ndarray
    group: np.ndarray
    weight: np.ndarray
    name: str = ""
    ntemplate: int = 0          # the last ``ntemplate`` lines are continuum-template knots

    @property
    def size(self):
        return self.wave.size

    @property
    def nairglow(self):
        return self.wave.size - self.ntemplate

    def shifted(self, dwave):
        return LineList(self.wave + dwave, self.offset, self.group, self.weight, self.name, self.ntemplate)

    def subset(self, keep):
        keep = np.flatnonzero(keep)
        remap = -np.ones(self.wave.size, int)
        remap[keep] = np.arange(keep.size)
        k = remap[self.group] >= 0
        ntemp = int(np.sum(keep >= self.nairglow))
        return LineList(self.wave[keep], self.offset[k], remap[self.group[k]], self.weight[k], self.name, ntemp)


def concat_linelists(lines, template):
    """Airglow ``lines`` followed by the knots of a continuum ``template``
    (:func:`template_linelist`)."""
    a = as_linelist(lines)
    if a.ntemplate:
        a = a.subset(np.arange(a.size) < a.nairglow)
    t = template
    return LineList(
        np.concatenate([a.wave, t.wave]),
        np.concatenate([a.offset, t.offset]),
        np.concatenate([a.group, t.group + a.size]),
        np.concatenate([a.weight, t.weight]),
        a.name + "+" + t.name,
        t.size,
    )


def highpass_template(twave, tflux, *, width=20.0):
    """Absorption features of a normalized template: T / running mean(T) - 1
    over ``width`` Angstrom."""
    step = np.median(np.diff(twave))
    n = max(int(round(width / step)) | 1, 3)
    k = np.ones(n) / n
    smooth = np.convolve(np.pad(tflux, n, mode="edge"), k, "same")[n:-n]
    return tflux / smooth - 1.0


def template_linelist(twave, thp, wave_ref, *, velocity=0.0, nknot=8, threshold=0.002,
                      name="template"):
    """Continuum-template features as a :class:`LineList` of ``nknot`` knots.

    The high-passed template ``thp`` (on a fine vacuum grid ``twave``) is
    Doppler shifted by ``velocity`` and cut to the wavelengths of
    ``wave_ref`` (one fiber's pixel wavelengths).  Each fine sample becomes
    a component with flux ``thp * dlambda / (Angstrom per pixel)`` so that
    the model of knot k with amplitude ``C_k`` (counts per pixel) is ``C *
    (T convolved with the LSF - 1)``; the samples are shared between the two
    nearest knots with linear (hat) weights so the level varies smoothly.
    """
    w = twave * (1.0 + velocity / 299792.458)
    lo, hi = np.nanmin(wave_ref), np.nanmax(wave_ref)
    sel = (w > lo + 1) & (w < hi - 1) & (np.abs(thp) > threshold)
    w, f = w[sel], thp[sel]
    step = np.median(np.diff(twave))
    g = np.abs(np.gradient(wave_ref))
    order = np.argsort(wave_ref)
    disp = np.interp(w, wave_ref[order], g[order])
    flux = f * step / disp
    knots = np.linspace(lo + 1, hi - 1, nknot)
    pos = np.interp(w, knots, np.arange(nknot))
    k0 = np.clip(np.floor(pos).astype(int), 0, nknot - 2)
    t = pos - k0
    group = np.concatenate([k0, k0 + 1])
    weight = np.concatenate([flux * (1 - t), flux * t])
    ww = np.concatenate([w, w])
    return LineList(knots, ww - knots[group], group, weight, name, 0)


def as_linelist(lines):
    """A :class:`LineList` from a LineList or an array of single lines."""
    if isinstance(lines, LineList):
        return lines
    w = np.asarray(lines, dtype=np.float64)
    return LineList(w, np.zeros(w.size), np.arange(w.size), np.ones(w.size), "single")


def load_linelist(path, *, use_doublets=True):
    """Read an APOGEE airglow line list (``data/skylines``).

    ``airglow.txt`` columns: ID CHIPNUM XPIX WAVE EMISSION DOUBLET DBL_WSEP
    NAME ...; the vetted end-of-night list has a WIDTH column before
    DOUBLET.  A doublet (DOUBLET=1) becomes two equal components
    +/- DBL_WSEP/2 around WAVE.  Commented lines are skipped; duplicate
    IDs keep the first.
    """
    rows = []
    header = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                if header is None:
                    header = line.lstrip("#").split()
                continue
            if line.strip():
                rows.append(line.split())
    cols = {name.upper(): i for i, name in enumerate(header)}
    seen, waves, seps = set(), [], []
    for r in rows:
        if r[cols["ID"]] in seen:
            continue
        seen.add(r[cols["ID"]])
        waves.append(float(r[cols["WAVE"]]))
        dbl = int(float(r[cols["DOUBLET"]])) if "DOUBLET" in cols else 0
        seps.append(float(r[cols["DBL_WSEP"]]) if (dbl and use_doublets) else 0.0)
    waves, seps = np.array(waves), np.array(seps)
    order = np.argsort(waves)
    waves, seps = waves[order], seps[order]
    off, grp, wt = [], [], []
    for i, sep in enumerate(seps):
        if sep > 0:
            off += [-sep / 2, sep / 2]; grp += [i, i]; wt += [0.5, 0.5]
        else:
            off.append(0.0); grp.append(i); wt.append(1.0)
    return LineList(waves, np.array(off), np.array(grp), np.array(wt), str(path))


def merge_doublets(found_wave, catalog, *, tolerance=0.5):
    """Lines found in the data, with each one that matches a catalog doublet
    (within ``tolerance`` A) replaced by its two components; unmatched
    lines stay single.  Returns a :class:`LineList`."""
    found_wave = np.asarray(found_wave, dtype=np.float64)
    off, grp, wt = [], [], []
    for i, w in enumerate(found_wave):
        j = np.argmin(np.abs(catalog.wave - w))
        comps = np.flatnonzero(catalog.group == j)
        if abs(catalog.wave[j] - w) < tolerance and comps.size > 1:
            off += list(catalog.offset[comps]); grp += [i] * comps.size; wt += list(catalog.weight[comps])
        else:
            off.append(0.0); grp.append(i); wt.append(1.0)
    return LineList(found_wave, np.array(off), np.array(grp), np.array(wt), "data+doublets")


def pixel_of_wave(wave_row, lam):
    """Sub-pixel position of wavelength(s) ``lam`` in one row's solution."""
    pix = np.arange(wave_row.size, dtype=np.float64)
    good = np.isfinite(wave_row)
    w, x = wave_row[good], pix[good]
    if w[0] > w[-1]:
        w, x = w[::-1], x[::-1]
    out = np.interp(lam, w, x, left=np.nan, right=np.nan)
    return out


def _bspline_basis(npix, spacing):
    """Sparse linear (hat) B-spline continuum basis with knots every ``spacing``."""
    knots = np.linspace(0, npix - 1, max(int(round((npix - 1) / spacing)), 1) + 1)
    x = np.arange(npix, dtype=np.float64)
    rows, cols, vals = [], [], []
    for k in range(knots.size):
        if k > 0:
            lo, c = knots[k - 1], knots[k]
            sel = (x >= lo) & (x <= c)
            rows.append(np.flatnonzero(sel)); cols.append(np.full(sel.sum(), k))
            vals.append((x[sel] - lo) / (c - lo))
        if k < knots.size - 1:
            c, hi = knots[k], knots[k + 1]
            sel = (x > c) & (x < hi)
            rows.append(np.flatnonzero(sel)); cols.append(np.full(sel.sum(), k))
            vals.append((hi - x[sel]) / (hi - c))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(npix, knots.size),
    )


def _line_matrix(lsf, row, centers, npix, width_scale=1.0, group=None, weight=None, nline=None):
    """Sparse (npix, nline) matrix whose columns are the line profiles.

    ``centers`` are component pixel positions; with ``group``/``weight``
    the components of a line are summed (weighted) into its column.
    """
    nc = centers.size
    group = np.arange(nc) if group is None else group
    weight = np.ones(nc) if weight is None else weight
    nl = nc if nline is None else nline
    ok = np.isfinite(centers)
    start, values = lsf.profiles(row, np.where(ok, centers, 0.0), width_scale)
    values = values * weight[:, None]
    nw = values.shape[1]
    pix = start[:, None] + np.arange(nw)[None, :]
    cols = np.repeat(group, nw).reshape(nc, nw)
    keep = ok[:, None] & (pix >= 0) & (pix < npix)
    return sparse.csr_matrix(
        (values[keep], (pix[keep], cols[keep])), shape=(npix, nl)
    )


def line_matrix(lsf, row, wave_row, lines, npix, width_scale=1.0, shift=0.0):
    """(npix, nline) profile matrix of a :class:`LineList` (or array of
    single lines) for one row, with a pixel ``shift``."""
    ll = as_linelist(lines)
    cen = pixel_of_wave(wave_row, ll.wave[ll.group] + ll.offset) + shift
    return _line_matrix(lsf, row, cen, npix, width_scale, ll.group, ll.weight, ll.size)


@dataclass
class FiberFit:
    """Line fit of one fiber and chip (:func:`fit_fiber`)."""
    amplitude: np.ndarray        # (nline,) line flux (counts summed over pixels)
    amplitude_error: np.ndarray  # (nline,)
    lines: np.ndarray            # (npix,) model of the lines
    continuum: np.ndarray        # (npix,) fitted smooth continuum
    residual: np.ndarray         # (npix,) flux - lines (continuum + unmodeled)
    shift: float = 0.0           # pixel shift of the line centers that was fit
    width_scale: float = 1.0     # LSF width scale that was fit
    chi2: float = np.nan


def _solve(A, flux, weight, ridge):
    """Weighted linear least squares with a small ridge, sparse A."""
    W = sparse.diags(weight)
    AtW = A.T @ W
    N = (AtW @ A).toarray()
    N[np.diag_indices_from(N)] += ridge * np.maximum(np.diag(N), 1e-12)
    rhs = AtW @ flux
    try:
        coef = np.linalg.solve(N, rhs)
        cov_diag = np.diag(np.linalg.inv(N))
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(N, rhs, rcond=None)[0]
        cov_diag = np.full(coef.size, np.nan)
    return coef, cov_diag


def fit_fiber(
    flux, err, mask, wave_row, lsf, row, line_wave, *,
    shift=0.0, width_scale=1.0, fit_shift=False, fit_width=False,
    continuum_spacing=40.0, niter=3, ridge=1e-6,
):
    """Fit the airglow lines of one fiber and chip with its own LSF.

    Model: sum_l a_l LSF(x - x_l - shift) + linear spline continuum (knots
    every ``continuum_spacing`` pixels).  The line amplitudes and the
    continuum are linear.  With ``fit_shift``/``fit_width``, a common pixel
    shift and LSF width scale are found by Gauss-Newton on top.

    Parameters
    ----------
    flux, err, mask : ndarray, shape (npix,)
    wave_row : ndarray, shape (npix,)
        Wavelengths of this fiber.
    lsf : ChipLSF
    row : int
        Detector row (index into the LSF).
    line_wave : ndarray
        Line wavelengths.

    Returns
    -------
    FiberFit
    """
    npix = flux.size
    flux = np.asarray(flux, dtype=np.float64)
    bad = (
        ~np.isfinite(flux) | ~np.isfinite(err) | (err <= 0)
        | ((np.asarray(mask).astype(np.int64) & BADMASK) > 0)
    )
    f = np.where(bad, 0.0, flux)
    weight = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, err) ** 2)
    C = _bspline_basis(npix, continuum_spacing)

    def Lm(sh, ws):
        return line_matrix(lsf, row, wave_row, line_wave, npix, ws, sh)

    for it in range(niter if (fit_shift or fit_width) else 1):
        L = Lm(shift, width_scale)
        A = sparse.hstack([L, C]).tocsr()
        coef, cov = _solve(A, f, weight, ridge)
        a = coef[: L.shape[1]]
        if not (fit_shift or fit_width):
            break
        # Gauss-Newton on shift / width scale with the amplitudes fixed.
        model = A @ coef
        resid = f - model
        derivs = []
        if fit_shift:
            dx = 0.02
            Lp = Lm(shift + dx, width_scale)
            derivs.append(((Lp - L) @ a) / dx)
        if fit_width:
            ds = 0.01
            Lp = Lm(shift, width_scale + ds)
            derivs.append(((Lp - L) @ a) / ds)
        D = np.vstack(derivs).T
        N = D.T @ (D * weight[:, None])
        step = np.linalg.lstsq(N, D.T @ (resid * weight), rcond=None)[0]
        k = 0
        if fit_shift:
            shift += float(np.clip(step[k], -0.5, 0.5)); k += 1
        if fit_width:
            width_scale *= float(np.clip(1 + step[k] / width_scale, 0.8, 1.25))
    L = Lm(shift, width_scale)
    A = sparse.hstack([L, C]).tocsr()
    coef, cov = _solve(A, f, weight, ridge)
    nl = L.shape[1]
    a = coef[:nl]
    lines = L @ a
    cont = C @ coef[nl:]
    resid_full = f - lines - cont
    chi2 = float(np.sum(weight * resid_full**2) / max(np.sum(weight > 0) - A.shape[1], 1))
    residual = np.where(bad, np.nan, flux - lines)
    return FiberFit(
        a, np.sqrt(np.abs(cov[:nl])), lines, cont, residual, shift, width_scale, chi2
    )


def find_lines(wave, flux, rows, *, nsigma=8.0, min_separation=1.5, edge=8):
    """Airglow line list from the sky fibers of one chip.

    The sky fibers are resampled onto the wavelengths of the first one and
    medianed; peaks of the high-passed median above ``nsigma`` MAD and at
    least ``min_separation`` pixels apart are kept.  Their wavelengths are
    flux-weighted centroids (3 pixels) in each fiber, medianed over the
    fibers.

    Returns
    -------
    line_wave : ndarray
    peak : ndarray
        Peak height in the median spectrum (for ordering).
    """
    rows = np.asarray(rows)
    ref = wave[rows[0]]
    stack = []
    for r in rows:
        w, fl = wave[r], flux[r]
        ok = np.isfinite(w) & np.isfinite(fl)
        o = np.argsort(w[ok])
        stack.append(np.interp(ref, w[ok][o], fl[ok][o]))
    med = np.nanmedian(np.array(stack), axis=0)
    hp = med - median_filter(med, 31, mode="nearest")
    sig = 1.4826 * np.nanmedian(np.abs(hp - np.nanmedian(hp)))
    npix = med.size
    cand = np.flatnonzero(
        (hp[1:-1] > hp[:-2]) & (hp[1:-1] >= hp[2:]) & (hp[1:-1] > nsigma * sig)
    ) + 1
    cand = cand[(cand >= edge) & (cand < npix - edge)]
    # Per-fiber centroids in wavelength.
    lam = []
    for r in rows:
        w, fl = wave[r], np.nan_to_num(flux[r])
        hpr = fl - median_filter(fl, 31, mode="nearest")
        xr = pixel_of_wave(w, ref[cand])
        cen = []
        for x in xr:
            if not np.isfinite(x):
                cen.append(np.nan); continue
            i = int(round(x))
            j = i + np.argmax(hpr[i - 1:i + 2]) - 1
            seg = hpr[j - 1:j + 2].clip(0)
            if seg.sum() <= 0:
                cen.append(np.nan); continue
            xc = j + np.sum(seg * np.array([-1, 0, 1])) / seg.sum()
            cen.append(np.interp(xc, np.arange(npix), w))
        lam.append(cen)
    lam = np.nanmedian(np.array(lam), axis=0)
    peak = hp[cand]
    ok = np.isfinite(lam)
    return lam[ok], peak[ok]


def refine_line_waves(wave, flux, err, mask, lsf, rows, line_wave, fits, *, maxstep=0.3):
    """Shift each line's wavelength to best fit all the given fibers.

    Linearized: for every fiber, the residual is regressed on
    a_l dLSF/dx for each line, and the per-line pixel shifts are averaged
    over fibers (weighted) and converted to wavelength.
    """
    ll = as_linelist(line_wave)
    nl = ll.size
    num = np.zeros(nl); den = np.zeros(nl)
    dlam_dpix = np.zeros(nl); cnt = np.zeros(nl)
    for r, ft in zip(rows, fits):
        npix = flux.shape[1]
        cen = pixel_of_wave(wave[r], ll.wave)
        dx = 0.02
        L0 = line_matrix(lsf, r, wave[r], ll, npix, ft.width_scale, ft.shift)
        L1 = line_matrix(lsf, r, wave[r], ll, npix, ft.width_scale, ft.shift + dx)
        D = ((L1 - L0) / dx).multiply(ft.amplitude[None, :]).tocsc()
        bad = ~np.isfinite(ft.residual) | ~np.isfinite(err[r]) | (err[r] <= 0)
        res = np.where(bad, 0.0, flux[r] - ft.lines - ft.continuum)
        w = np.where(bad, 0.0, 1.0 / np.where(bad, 1, err[r]) ** 2)
        Dw = D.multiply(w[:, None]).tocsc()
        num += np.asarray(Dw.T @ res).ravel()
        den += np.asarray(D.multiply(Dw).sum(axis=0)).ravel()
        ok = np.isfinite(cen)
        g = np.gradient(wave[r])
        dlam_dpix[ok] += np.interp(cen[ok], np.arange(npix), g)
        cnt[ok] += 1
    step = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    step = np.clip(step, -maxstep, maxstep)
    new = ll.wave + step * dlam_dpix / np.maximum(cnt, 1)
    return ll.shifted(new - ll.wave) if isinstance(line_wave, LineList) else new


def resample(wave_to, wave_from, values):
    """Cubic-spline resampling of a smooth row onto other wavelengths (NaNs
    are interpolated over linearly first)."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(wave_from)
    if ok.sum() < 4:
        return np.full(wave_to.shape, np.nan)
    w = wave_from[ok]; v = v[ok]
    o = np.argsort(w)
    w, v = w[o], v[o]
    keep = np.concatenate(([True], np.diff(w) > 0))
    out = CubicSpline(w[keep], v[keep])(wave_to)
    out[(wave_to < w[0]) | (wave_to > w[-1])] = np.nan
    return out


def robust_mean(values, axis=0, nsigma=3.0, niter=3, weights=None):
    """Sigma-clipped mean along ``axis`` (NaNs ignored)."""
    v = np.asarray(values, dtype=np.float64)
    good = np.isfinite(v)
    for _ in range(niter):
        med = np.nanmedian(np.where(good, v, np.nan), axis=axis, keepdims=True)
        mad = 1.4826 * np.nanmedian(np.abs(np.where(good, v, np.nan) - med), axis=axis, keepdims=True)
        mad = np.where(mad > 0, mad, np.inf)
        good = np.isfinite(v) & (np.abs(v - med) <= nsigma * mad)
    w = good.astype(float) if weights is None else good * weights
    num = np.nansum(np.where(good, v, 0.0) * w, axis=axis)
    den = np.sum(w, axis=axis)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def spatial_amplitudes(amp, xy_sky, xy_target, *, mode="mean", nearest=10, nsigma=3.0):
    """Line amplitudes at target positions from those of the sky fibers.

    Parameters
    ----------
    amp : ndarray, shape (nsky, nline)
    xy_sky, xy_target : ndarray, shape (n, 2)
        Focal-plane positions.
    mode : {'mean', 'plane', 'nearest'}
        Clipped mean of all skies, a clipped least-squares plane in (x, y)
        per line, or the clipped mean of the ``nearest`` skies.

    Returns
    -------
    ndarray, shape (ntarget, nline)
    """
    if mode == "mean":
        m = robust_mean(amp, axis=0, nsigma=nsigma)
        return np.broadcast_to(m, (len(xy_target), amp.shape[1])).copy()
    if mode == "nearest":
        out = np.empty((len(xy_target), amp.shape[1]))
        for i, p in enumerate(xy_target):
            d = np.hypot(*(xy_sky - p).T)
            sel = np.argsort(d)[:nearest]
            out[i] = robust_mean(amp[sel], axis=0, nsigma=nsigma)
        return out
    if mode == "plane":
        # Fit a common relative gradient to all lines: amp_sl = m_l (1 + gx x + gy y),
        # i.e. regress amp/m on (x, y), clipped; robust to few fibers.
        m = robust_mean(amp, axis=0, nsigma=nsigma)
        strong = m > np.nanpercentile(m, 50)
        rel = amp[:, strong] / m[strong]
        ratio = np.nanmedian(rel, axis=1)            # per-sky-fiber relative level
        good = np.isfinite(ratio)
        X = np.column_stack([np.ones(len(xy_sky)), xy_sky[:, 0], xy_sky[:, 1]])
        for _ in range(3):
            c = np.linalg.lstsq(X[good], ratio[good], rcond=None)[0]
            r = ratio - X @ c
            s = 1.4826 * np.median(np.abs(r[good]))
            good = np.isfinite(ratio) & (np.abs(r) < nsigma * max(s, 1e-6))
        Xt = np.column_stack([np.ones(len(xy_target)), xy_target[:, 0], xy_target[:, 1]])
        # Normalize the clipped mean to the plane's mean over the sky fibers.
        level = Xt @ c / np.mean(X[good] @ c)
        return level[:, None] * m[None, :]
    raise ValueError(mode)


@dataclass
class ChipFits:
    """Per-fiber line fits of one chip for a set of rows."""
    line_wave: np.ndarray
    fits: dict = field(default_factory=dict)   # row -> FiberFit


def fit_chip(wave, flux, err, mask, lsf, rows, line_wave, **kw):
    """:func:`fit_fiber` for every row in ``rows``; returns :class:`ChipFits`."""
    out = ChipFits(line_wave)
    for r in rows:
        out.fits[int(r)] = fit_fiber(flux[r], err[r], mask[r], wave[r], lsf, int(r), line_wave, **kw)
    return out


def sky_model(
    chipfits, wave, lsf, sky_rows, target_rows, *,
    xy=None, amp_mode="mean", nearest=10, width_scale=1.0,
    target_shift=None, target_width=None, residual_nearest=None, residual_rows=None,
):
    """Sky spectrum of each target row from the sky rows.

    Lines: the sky rows' fitted amplitudes, combined with
    :func:`spatial_amplitudes`, drawn with the target's LSF at its own
    pixel positions.  Residual (continuum and unmodeled light): clipped
    mean of the sky rows' residuals resampled to the target wavelengths
    (all skies, or the ``residual_nearest`` nearest).

    Returns
    -------
    sky : ndarray, shape (ntarget, npix)
    lines : ndarray, shape (ntarget, npix)
        Just the line part.
    """
    sky_rows = [int(r) for r in sky_rows]
    target_rows = [int(r) for r in target_rows]
    npix = wave.shape[1]
    amp = np.array([chipfits.fits[r].amplitude for r in sky_rows])
    if xy is None:
        xy = np.zeros((wave.shape[0], 2))
    tamp = spatial_amplitudes(amp, xy[sky_rows], xy[target_rows], mode=amp_mode, nearest=nearest)
    sky = np.zeros((len(target_rows), npix))
    lines = np.zeros((len(target_rows), npix))
    resid_sky = {r: chipfits.fits[r].residual for r in sky_rows}
    for i, t in enumerate(target_rows):
        sh = 0.0 if target_shift is None else target_shift.get(t, 0.0)
        ws = width_scale if target_width is None else target_width.get(t, width_scale)
        L = line_matrix(lsf, t, wave[t], chipfits.line_wave, npix, ws, sh)
        a = np.nan_to_num(tamp[i])
        lines[i] = L @ a
        use = sky_rows
        if residual_nearest is not None:
            d = np.hypot(*(xy[sky_rows] - xy[t]).T)
            use = [sky_rows[j] for j in np.argsort(d)[:residual_nearest]]
        elif residual_rows is not None:
            d = np.abs(np.asarray(sky_rows) - t)
            use = [sky_rows[j] for j in np.argsort(d)[:residual_rows]]
        stack = np.array([resample(wave[t], wave[r], resid_sky[r]) for r in use])
        sky[i] = lines[i] + robust_mean(stack, axis=0)
    return sky, lines
