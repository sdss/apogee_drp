"""Per-amplifier conversion gain and IPC from internal-flat ramps.

The gain is measured inside single flat ramps, from second differences of reads.  For a
reference-corrected ramp ``R_k``

    s2 = R_{k+2m} - 2 R_{k+m} + R_k ,      x = R_{k+2m} - R_k

``s2`` cancels the flat field, the lamp pattern and any linear drift; its variance is
``x / g + const`` (const: read noise).  Fitting the variance against ``x`` over windows
``m = 1..mmax`` and reads ``k >= kmin`` gives ``1/g`` free of read noise.  Details:

* statistics are summed in tiles of 68 x 64 pixels (30 x 32 tiles; 8 tile columns per amp);
* deterministic patterns in ``s2`` (lamp drift, curvature from nonlinearity, colour gradients)
  are removed per tile by regression on ``1, p, p^2, p*x, p*y`` with ``p`` the pixel's median
  read difference over the tile median, and the variance is corrected for the fitted terms;
* 7-sigma clipping per tile; pixels with a read-to-read jump above 8 MAD (cosmic rays) or
  flagged in the BPM are dropped;
* the variance of the 8 neighbour covariances is added to give the conversion gain (IPC-free,
  electrons per ADU); the variance alone gives the variance gain, and
  ``ipc = g_var / g_conv - 1``;
* the read-noise part depends on ``m`` (correlated noise), so the same statistics are measured
  on dark ramps (same reads) and subtracted per ``m``;
* nonlinearity, ``S = Q (1 + bQ + cQ^2)`` with per-amp ``b, c`` from
  :func:`fit_ramp_linearity`, raises the apparent gain; the fit uses ``VC / f^2`` against
  ``X / f``, ``f = 1 + 2bQ + 3cQ^2`` at the window centre.

Use ``kmin = 10``: early reads carry an excess (lamp warm-up, reset settling) on some chips.
Leave out the first internal flat of a sequence (lamp warm-up).

The linearity is measured from the same kind of ramps (:func:`fit_ramp_linearity`): per tile
and read, the median signal since read 1, modelled as ``M (1 + bM + cM^2)`` with linear charge
``M = rate(tile) x exposure(frame, read)``, all free; lamp drift and nonlinearity separate
through the spread of tile rates.  (An earlier estimator normalized each tile by its rate from
reads 2-5, which the nonlinearity itself biases; it got even the sign of ``b`` wrong on
synthetic ramps.)

See MASTERCAL_REPORT sections 11-11b.  :func:`apogee_drp.apred.cal.detector.measure_gain` and
``bin/mkgaintable`` drive these functions from raw frames.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["second_difference_sums", "amp_points", "fit_gain", "linearity_rows",
           "fit_ramp_linearity", "TY", "TX"]

TY, TX = 68, 64
NTY, NTX = 30, 32
_ROWS = slice(4, 2044)


def _tsum(a: np.ndarray) -> np.ndarray:
    """Sum over tiles of a (2040, 2048) array -> (30, 32)."""
    return a.reshape(NTY, TY, NTX, TX).sum(axis=(1, 3), dtype=np.float64)


def _tiles(a: np.ndarray) -> np.ndarray:
    return a.reshape(NTY, TY, NTX, TX)


def _expand(t: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(t, TY, 0), TX, 1)


def _shift_pairs(d: np.ndarray, w: np.ndarray):
    """Products of ``d`` with its right, down, down-right and down-left neighbours (weight-masked,
    counted at the first pixel); pairs across amp boundaries dropped."""
    out = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p = np.zeros_like(d); q = np.zeros_like(w)
        ys = slice(0, d.shape[0] - dy)
        if dx >= 0:
            xs, xs2 = slice(0, d.shape[1] - dx), slice(dx, d.shape[1])
        else:
            xs, xs2 = slice(-dx, d.shape[1]), slice(0, d.shape[1] + dx)
        ww = w[ys, xs] * w[dy:, xs2]
        if dx != 0:
            col = np.arange(d.shape[1])[xs]
            ww = ww * ((col // 512) == ((col + dx) // 512))[None, :]
        p[ys, xs] = d[ys, xs] * d[dy:, xs2] * ww
        q[ys, xs] = ww
        out.append((p, q))
    return out


def second_difference_sums(cube: np.ndarray, good: np.ndarray, *, flat: bool = True,
                           kmin: int = 1, mmax: int = 9, label=None) -> list[dict]:
    """Tile sums of second-difference statistics of one reference-corrected ramp.

    Parameters
    ----------
    cube : ndarray, (nread, 2048, >=2048)
        Reference-corrected ramp in ADU.
    good : ndarray of bool, (2048, 2048)
        Usable pixels.
    flat : bool
        True for an illuminated ramp (per-tile pattern regression, pixels with positive
        rate only); False for a dark (tile mean removed).
    kmin, mmax : int
        First read and largest window used.
    label : optional
        Stored as ``"frame"`` in every row.

    Returns
    -------
    list of dict, one per (m, k), with tile arrays (30, 32): ``sw`` (weights), ``sx`` (sum of
    x), ``sy`` (sum of squared residual, dof-corrected), ``lev`` (mean level since read 0 at
    read k+2m), and ``cov``/``ncov`` (4 neighbour-product sums and pair counts).
    """
    R = np.asarray(cube[:, _ROWS, :2048], dtype=np.float32)
    good = np.asarray(good[_ROWS, :2048], dtype=bool)
    nr = R.shape[0]
    lev0 = R[0]
    D = np.diff(R[1:], axis=0)
    medD = np.median(D, axis=0)
    madD = np.median(np.abs(D - medD), axis=0) * 1.4826 + 1.0
    crp = (np.abs(D - medD) > 8 * madD).any(axis=0)
    del D
    wbase = (good & ~crp).astype(np.float32)
    nfit = 1
    if flat:
        wbase = wbase * (medD > 0)
        med_t = _expand(_tsum(wbase * medD) / np.maximum(_tsum(wbase), 1))
        pr = medD / np.where(med_t > 0, med_t, 1)
        cy = np.repeat(((np.arange(TY) - TY / 2) / TY)[None], NTY, 0).reshape(-1)[:, None] * np.ones((1, 2048))
        cx = np.ones((2040, 1)) * np.tile((np.arange(TX) - TX / 2) / TX, NTX)[None, :]
        F = np.stack([_tiles(np.ones_like(pr)), _tiles(pr), _tiles(pr ** 2), _tiles(pr * cx),
                      _tiles(pr * cy)]).astype(np.float64)
        nfit = F.shape[0]
        Wt = _tiles(wbase).astype(np.float64)
        G = np.einsum('iaybx,jaybx,aybx->abij', F, F, Wt) + 1e-9 * np.eye(nfit)
        Ginv = np.linalg.inv(G)
    out = []
    for m in range(1, mmax + 1):
        for k in range(kmin, nr - 2 * m):
            s2 = R[k + 2 * m] - 2 * R[k + m] + R[k]
            x = R[k + 2 * m] - R[k]
            w = wbase.copy()
            sw = _tsum(w)
            if flat:
                b = np.einsum('iaybx,aybx->abi', F, Wt * _tiles(s2))
                coef = np.einsum('abij,abj->abi', Ginv, b)
                d = (s2 - np.einsum('abi,iaybx->aybx', coef, F).reshape(2040, 2048)) * w
            else:
                d = (s2 - _expand(_tsum(w * s2) / np.maximum(sw, 1))) * w
            sig = np.sqrt(_tsum(d * d) / np.maximum(sw, 1))
            w = w * (np.abs(d) <= 7 * _expand(sig))
            d = d * w
            sw = _tsum(w)
            covs = [(_tsum(p), _tsum(q)) for p, q in _shift_pairs(d, w)]
            dof = sw / np.maximum(sw - nfit, 1)
            out.append(dict(frame=label, m=m, k=k, sw=sw, sx=_tsum(w * x), sy=_tsum(d * d) * dof,
                            cov=[c for c, _ in covs], ncov=[q for _, q in covs],
                            lev=_tsum(w * (R[k + 2 * m] - lev0)) / np.maximum(sw, 1)))
    return out


def _dark_terms(drows: Sequence[dict], tiles) -> tuple[dict, dict]:
    dv, dc = {}, {}
    for m in sorted({r["m"] for r in drows}):
        sel = [r for r in drows if r["m"] == m]
        sw = sum(r["sw"][tiles].sum() for r in sel)
        dv[m] = sum(r["sy"][tiles].sum() for r in sel) / sw
        dc[m] = sum(2 * sum(r["cov"][i][tiles].sum() for r in sel)
                    / max(sum(r["ncov"][i][tiles].sum() for r in sel), 1) for i in range(4))
    return dv, dc


def amp_points(rows: Sequence[dict], drows: Sequence[dict], amp: int, *,
               qmax: float = 16000.0) -> tuple[np.ndarray, ...]:
    """Per (frame, m, k) points of one amp: signal ``X``, dark-subtracted variance ``V``,
    variance plus neighbour covariances ``VC``, and level ``L`` (ADU since read 0).
    Windows whose median level is ``qmax`` or more are left out."""
    tiles = (slice(None), slice(8 * amp, 8 * amp + 8))
    dv, dc = _dark_terms(drows, tiles)
    X, V, VC, L = [], [], [], []
    for r in rows:
        if np.median(r["lev"]) >= qmax:
            continue
        sw = r["sw"][tiles].sum()
        if sw < 100:
            continue
        v = r["sy"][tiles].sum() / sw
        c = sum(2 * r["cov"][i][tiles].sum() / max(r["ncov"][i][tiles].sum(), 1) for i in range(4))
        X.append(r["sx"][tiles].sum() / sw)
        V.append(v - dv[r["m"]])
        VC.append(v + c - dv[r["m"]] - dc[r["m"]])
        L.append(np.average(r["lev"][tiles], weights=r["sw"][tiles]))
    return tuple(np.array(a) for a in (X, V, VC, L))


def fit_gain(X, V, VC, L, linearity: tuple[float, float] | None = None) -> dict:
    """Conversion gain, variance gain and IPC factor from :func:`amp_points` output.

    ``linearity`` = (b, c) of ``S = Q (1 + bQ + cQ^2)``; the fit is then ``VC/f^2`` against
    ``X/f`` with ``f = 1 + 2bQ + 3cQ^2`` at the window centre ``Q = L - X/2``.
    """
    X, V, VC, L = map(np.asarray, (X, V, VC, L))
    f = np.ones_like(X)
    if linearity is not None:
        b, c = linearity
        Q = L - X / 2
        f = 1 + 2 * b * Q + 3 * c * Q ** 2
    A = np.vstack([X / f, np.ones_like(X)]).T
    sc = np.linalg.lstsq(A, VC / f ** 2, rcond=None)[0]
    sv = np.linalg.lstsq(A, V / f ** 2, rcond=None)[0]
    return dict(g_conv=float(1 / sc[0]), g_var=float(1 / sv[0]), ipc=float(sc[0] / sv[0] - 1),
                icpt_conv=float(sc[1]), n=int(len(X)))


def linearity_rows(cube: np.ndarray, good: np.ndarray, *, tile: int = 32, frame: int = 0) -> np.ndarray:
    """Per-tile linearity samples of one reference-corrected internal-flat ramp.

    Returns rows (frame, read j, amp, tile id, S_j) for reads j >= 1 of usable tiles (at least
    90% good pixels), with ``S_j`` the tile median signal since read 1."""
    c = np.asarray(cube[:, :2048, :2048], dtype=np.float32)
    good = np.array(good[:2048, :2048], dtype=bool)
    good[:4] = good[-4:] = False; good[:, :4] = good[:, -4:] = False
    nr = c.shape[0]
    ny = 2048 // tile
    gt = good.reshape(ny, tile, ny, tile).transpose(0, 2, 1, 3).reshape(ny, ny, -1)
    okt = gt.mean(2) > 0.9
    amp = ((np.arange(ny) * tile) // 512)[None, :] * np.ones((ny, 1), int)
    tid = np.arange(ny * ny).reshape(ny, ny)
    rows = []
    for j in range(1, nr - 1):
        v = (c[j + 1] - c[1]).reshape(ny, tile, ny, tile).transpose(0, 2, 1, 3).reshape(ny, ny, -1)
        tm = np.nanmedian(np.where(gt, v, np.nan), axis=2)
        ok = okt & np.isfinite(tm) & (tm > 0)
        rows.append(np.column_stack([np.full(ok.sum(), frame), np.full(ok.sum(), j), amp[ok],
                                     tid[ok], tm[ok]]))
    return np.concatenate(rows)


def _nl(x, b, c):
    return x * (1 + b * x + c * x * x)


def _invert(S, b, c):
    Q = S.copy()
    for _ in range(8):
        Q = S / (1 + b * Q + c * Q * Q)
    return Q


def fit_ramp_linearity(rows: np.ndarray, *, niter: int = 20, reads_before: float = 2.0) -> dict:
    """Per-amp ``b, c`` of ``S = Q (1 + bQ + cQ^2)`` (``Q``: charge since reset, ADU) from
    :func:`linearity_rows` output of one or more frames.

    Model: tile t of a frame collects linear charge ``M_tj = r_t * L_j`` between read 1 and read
    j+1 (free tile rate, free cumulative lamp exposure per frame and read, shared by all tiles of
    the chip), on top of ``m_t = r_t * reads_before * L_1`` already collected at read 1 (read 1
    comes two read intervals after the reset).  The observed signal since read 1 is
    ``S = N(m + M) - N(m)``, ``N(Q) = Q (1 + bQ + cQ^2)``, with ``b, c`` per amp.  All parameters (log rates, log
    exposures, b, c) are fitted jointly by Gauss-Newton on relative residuals (sparse least
    squares), starting from a two-way fit of ``log S``.  The product
    ``r_t L_j`` makes nonlinearity an interaction that tile and read factors cannot absorb, so the
    spread of tile rates separates it from lamp drift.
    """
    from scipy.sparse import csr_matrix, hstack
    from scipy.sparse.linalg import lsqr
    fr, kj, amp, tid = (rows[:, i].astype(np.int64) for i in range(4))
    S = rows[:, 4].astype(float)
    n = len(S)
    tkey = np.unique(fr * 10 ** 6 + tid, return_inverse=True)[1]
    jkey = np.unique(fr * 10 ** 4 + kj, return_inverse=True)[1]
    fkey = np.unique(fr, return_inverse=True)[1]
    nt, nj = tkey.max() + 1, jkey.max() + 1
    j1 = np.empty(fkey.max() + 1, np.int64)       # jkey of the first sample (read 2) of each frame
    for f in range(len(j1)):
        s = fkey == f
        j1[f] = jkey[s][np.argmin(kj[s])]
    is1 = jkey == j1[fkey]
    # start: linear response, two-way fit of log S
    y = np.log(S)
    at = np.zeros(nt); lj = np.zeros(nj)
    cnt_t = np.bincount(tkey, minlength=nt); cnt_j = np.bincount(jkey, minlength=nj)
    for _ in range(50):
        at = np.bincount(tkey, y - lj[jkey], nt) / cnt_t
        lj = np.bincount(jkey, y - at[tkey], nj) / cnt_j
    b = np.zeros(4); c = np.zeros(4)
    idx = np.arange(n)
    for _ in range(niter):
        M = np.exp(at[tkey] + lj[jkey])
        m = reads_before * np.exp(at[tkey] + lj[j1[fkey]])
        bb, cc = b[amp], c[amp]
        dN = lambda x: 1 + 2 * bb * x + 3 * cc * x * x
        model = _nl(m + M, bb, cc) - _nl(m, bb, cc)
        w = 1 / model
        r = (S - model) * w
        d_at = (dN(m + M) * (m + M) - dN(m) * m) * w
        d_lj = dN(m + M) * M * w
        d_l1 = (dN(m + M) * m - dN(m) * m) * w             # through m (read-1 charge)
        Jt = csr_matrix((d_at, (idx, tkey)), shape=(n, nt))
        Jj = csr_matrix((d_lj, (idx, jkey)), shape=(n, nj)) + csr_matrix((d_l1, (idx, j1[fkey])), shape=(n, nj))
        cols = []
        for a in range(4):
            s = amp == a
            cols.append(csr_matrix((np.where(s, ((m + M) ** 2 - m ** 2) * w, 0), (idx, np.zeros(n, int))), shape=(n, 1)))
            cols.append(csr_matrix((np.where(s, ((m + M) ** 3 - m ** 3) * w, 0), (idx, np.zeros(n, int))), shape=(n, 1)))
        Jbc = hstack(cols)
        # scale the b, c columns to unit norm for conditioning
        sc = np.sqrt(np.asarray(Jbc.multiply(Jbc).sum(0))).ravel()
        sc[sc == 0] = 1
        J = hstack([Jt, Jj, Jbc.multiply(1 / sc[None, :])]).tocsr()
        step = lsqr(J, r, atol=1e-12, btol=1e-12, iter_lim=5000)[0]
        at += step[:nt]; lj += step[nt:nt + nj]
        dbc = step[nt + nj:] / sc
        b += dbc[0::2]; c += dbc[1::2]
        if np.max(np.abs(step[:nt + nj])) < 1e-7:
            break
    return {a: dict(b=float(b[a]), c=float(c[a])) for a in range(4)}
