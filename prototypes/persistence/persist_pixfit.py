#!/usr/bin/env python
"""Per-pixel trap amounts N_k for the superpersistence region, at full resolution.

Prototype for docs/design/persistence.md, section 7.2, item 6.

persist_fit.py fits the trap-population parameters theta = [(S0, p, tau_c), ...] and the
amounts N_k on 8x8 bins.  Here theta is held fixed (read from a persist_fit summary.json)
and N_k is fit for every pixel, from the full-resolution dark block sums that
persist_reduce.py writes.  Then the model predicts other nights, pixel by pixel, with
N_k fixed and only each pixel's offset taken from the fit.

Model per pixel (as in persist_fit.simulate):
  * lit exposure, per read: S += total/nread (a flat's rate is constant); for each
    population g = 1 - exp(-(S/S0)^p); f_k += (g - f_k)(1 - exp(-dt/tau_c)) where f_k < g;
    then each family emits f_k (1 - exp(-dt/tau_k)), which is lost into the lit frame.
  * idle gap: f_k *= exp(-gap/tau_k).
  * dark: closed form.  After j read steps f = f0 q^j with q = exp(-dt/tau_k), so a block
    of increments [a, b) collects f0 (q^(a-1) - q^(b-1)); increment n is step n-1.
  * data = sum_k N_k e_k + c * (number of increments in the block).

Steps:
  1. Load theta and the exposures: lit totals and dark block sums for the region's rows,
     with the per-read, per-amplifier common mode (from the binned cube) summed into the
     same blocks and subtracted.
  2. Simulate per-pixel emission columns E for the fit nights and the prediction nights.
  3. Per pixel NNLS for N_k (plus a signed offset) on the fit nights.
  4. Predict: residuals on the prediction nights for (a) per-pixel N_k and (b) the bin
     model mapped onto each pixel (N_k of the pixel's 8x8 bin), and no correction (c).
  5. Write N_k images, residual images and a summary table.

Usage:
    persist_pixfit.py --fit "out2/5603[78]/apR-c-*_inc.npz" --fit "out2/5604[0]/apR-c-*_inc.npz" \
        --predict "out2/5603[0]/apR-c-*_inc.npz" --theta results/fit6_c/summary.json --variant two \
        --binN results/fit6_c/N_two.npz --persist cal/apPersist-c-04680019.fits --out results/pix_c
"""

import argparse
import glob
import json
import os

import numpy as np
from astropy.io import fits
from scipy.optimize import lsq_linear, nnls

from scipy.optimize import minimize

from persist_fit import LIT, X0, common_mode, theta_from, tsec

ROW0, ROW1 = 1280, 2048  # rows holding the superpersistence region of old chip c
CMMASK = None  # optional normal-pixel image for the dark common mode (--cmmask)
WEIGHT = {}  # optional weight per type of the last lit exposure before a dark (--weight)
OFFSET = True  # fit a signed per-pixel offset per increment (--no-offset turns it off)
IDLE = 1.0  # trap emission rate during idle gaps between exposures, relative to during reads (--idle)
ALPHA = 1.0  # idle drain law: effective time = min(gap, IDLE * 600 s * (gap / 600 s)**ALPHA) (--idle-alpha)
GRACE = 0.0  # seconds at the start of each gap that drain at the full rate before IDLE applies (--grace)


def load(pattern, persist_file, sel):
    """1. Exposures of the matched nights, time ordered, reduced to the selected pixels."""
    exps = []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        typ = str(d["EXPTYPE"]).strip().upper()
        e = dict(name=os.path.basename(f)[:14], typ=typ, nread=int(d["nread"]),
                 t0=tsec(str(d["DATE_OBS"])), dt=float(d["readtime"]))
        if typ in LIT:
            e["total"] = d["total"][ROW0:ROW1][sel].astype(np.float32)
        elif typ == "DARK":
            edges = d["block_edges"]
            binned = d["binned"]
            cm = binned - common_mode(binned, persist_file, CMMASK)  # (nread-1, nb, nb): per read/amp
            nb = binned.shape[1]
            w = nb // 4
            # one value per read and amplifier (constant within an amplifier; NaN-median skips bad bins)
            cm_amp = np.stack([np.nanmedian(cm[:, :, a * w:(a + 1) * w], axis=(1, 2)) for a in range(4)], axis=1)
            amp = (np.nonzero(sel)[1] // 512)  # amplifier of each selected pixel
            blk = d["blocks"][:, ROW0:ROW1][:, sel].astype(np.float32)
            for b in range(len(edges) - 1):
                # increment n is binned index n-2
                rr = slice(edges[b] - 2, edges[b + 1] - 2)
                blk[b] -= cm_amp[rr].sum(axis=0)[amp]
            e["edges"], e["blocks"] = edges, blk
        else:
            continue
        exps.append(e)
    exps.sort(key=lambda e: e["t0"])
    return exps


def simulate(exps, pops, taus, npix, first_block=1):
    """2. Emission columns per dark block: E (nrow, P*K, npix), D (nrow, npix), nincs."""
    P, K = len(pops), len(taus)
    S0 = np.array([q["S0"] for q in pops], np.float32)[:, None, None]
    pp = np.array([q["p"] for q in pops], np.float32)[:, None, None]
    tc = np.array([q["tau_c"] for q in pops], np.float32)[:, None, None]
    tk = taus.astype(np.float32)[None, :, None]
    f = np.zeros((P, K, npix), np.float32)
    E, D, nin, rows = [], [], [], []
    tprev = None
    last_lit = None
    for ie, e in enumerate(exps):
        dt = e["dt"]
        if tprev is not None:
            gap = max(e["t0"] - tprev, 0.0)
            if ALPHA != 1.0:
                teff = min(gap, IDLE * 600.0 * (gap / 600.0) ** ALPHA)
            else:
                teff = min(gap, GRACE) + IDLE * max(gap - GRACE, 0.0)
            f *= np.exp(-teff / tk)
        q = np.exp(-dt / tk)
        if e["typ"] in LIT:
            last_lit = e["typ"]
            rate = np.maximum(np.nan_to_num(e["total"]), 0) / max(e["nread"] - 1, 1)
            cap = 1 - np.exp(-dt / tc)
            S = np.zeros(npix, np.float32)
            for j in range(e["nread"]):
                S = S + rate
                with np.errstate(over="ignore"):
                    g = 1 - np.exp(-np.power(S[None, None, :] / S0, pp))
                f = np.where(f < g, f + (g - f) * cap, f)
                f *= q
        else:
            ed = e["edges"]
            for b in range(first_block, len(ed) - 1):
                E.append((f * (q ** (ed[b] - 1) - q ** (ed[b + 1] - 1))).reshape(P * K, npix))
                D.append(e["blocks"][b])
                nin.append(ed[b + 1] - ed[b])
                rows.append((ie, b, int(1000 * WEIGHT.get(last_lit, 1.0))))
            f *= q ** e["nread"]
        tprev = e["t0"] + dt * e["nread"]
    return np.array(E), np.array(D), np.array(nin, np.float32), np.array(rows)


def fit_pixels(E, D, nin, rows=None):
    """3. Per pixel NNLS for N_k with a signed offset per increment; one 5-sigma clip.

    rows (from simulate): its 3rd column, /1000, weights each dark block (--weight).
    """
    if rows is not None and len(rows) and np.any(rows[:, 2] != 1000):
        w = np.sqrt(rows[:, 2] / 1000.0).astype(np.float32)
        E, D, nin = E * w[:, None, None], D * w[:, None], nin * w
    nrow, ncol, npix = E.shape
    N = np.zeros((ncol, npix), np.float32)
    c = np.zeros(npix, np.float32)
    ss = 0.0
    for i in range(npix):
        y = D[:, i]
        good = np.isfinite(y)
        if good.sum() < ncol + 4:
            continue
        for _ in range(2):
            A = np.column_stack([E[good, :, i], nin[good] * OFFSET, -nin[good] * OFFSET]).astype(np.float64)
            # scale columns to unit norm (conditioning); all-zero columns get N = 0
            nrm = np.sqrt((A ** 2).sum(axis=0))
            use = nrm > 1e-12 * max(nrm.max(), 1e-30)
            s = np.zeros(A.shape[1])
            As = A[:, use] / nrm[use]
            try:
                sol, _ = nnls(As, y[good], maxiter=50 * As.shape[1])
            except (RuntimeError, np.linalg.LinAlgError):
                sol = lsq_linear(As, y[good], bounds=(0, np.inf), method="bvls").x
            s[use] = sol / nrm[use]
            r = y - (E[:, :, i] @ s[:ncol] + nin * (s[ncol] - s[ncol + 1]))
            mad = 1.4826 * np.nanmedian(np.abs(r[good]))
            good = good & (np.abs(r) < 5 * max(mad, 1e-3))
        N[:, i], c[i] = s[:ncol], s[ncol] - s[ncol + 1]
        ss += float(np.nansum(r[good] ** 2))
    return N, c, ss


def as_pops(th):
    pops = [th] if np.isscalar(th[0]) else th
    return [dict(S0=float(a), p=float(b), tau_c=float(c)) for a, b, c in pops]


def search(fit, variant, taus, npix, out):
    """Pixel-level search for theta: Nelder-Mead on the summed per-pixel NNLS residual.

    Uses every exposure's own per-pixel stimulus, so quartz and dome flats (which light
    each pixel to a different level across a fiber trace) constrain the shape of g(S).
    """
    log = open(os.path.join(out, f"search_{variant}.log"), "w")

    def cost(x):
        pops = as_pops(theta_from(x, variant))
        E, D, nin, rr = simulate(fit, pops, taus, npix)
        ss = fit_pixels(E, D, nin, rr)[2]
        print(json.dumps(pops), ss, file=log, flush=True)
        return ss

    res = minimize(cost, X0[variant], method="Nelder-Mead",
                   options=dict(maxiter=50 * len(X0[variant]), xatol=0.02, fatol=1e-4))
    return as_pops(theta_from(res.x, variant)), float(res.fun)


def main():
    global ROW0, ROW1, CMMASK, WEIGHT, OFFSET, IDLE, GRACE, ALPHA
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", action="append", required=True)
    ap.add_argument("--predict", action="append", default=[])
    ap.add_argument("--theta", help="persist_fit summary.json (theta held fixed)")
    ap.add_argument("--search", help="instead: search theta for this variant on the fit "
                    "nights' pixels (use --pixstride) and write theta_<variant>.json")
    ap.add_argument("--taus", default="30,100,300,1000,3000,10000,30000")
    ap.add_argument("--variant", default="two")
    ap.add_argument("--binN", help="persist_fit N_<variant>.npz (optional: bin-model comparison)")
    ap.add_argument("--rows", default=f"{ROW0},{ROW1}", help="first,last+1 detector rows to fit")
    ap.add_argument("--select", help="instead of the HIGH bit: FITS map (file[,EXT]) and --thresh; "
                    "fit pixels where map > thresh (e.g. chip b: the dark after internal flats)")
    ap.add_argument("--thresh", type=float, default=30.0)
    ap.add_argument("--weight", default="", help="weights of dark blocks by the type of the last lit "
                    "exposure before them, e.g. DOMEFLAT=5,INTERNALFLAT=1")
    ap.add_argument("--idle", type=float, default=1.0, help="emission rate during idle gaps relative "
                    "to during reads (0: traps frozen while the detector is idle)")
    ap.add_argument("--idle-alpha", type=float, default=1.0, help="power of the idle gap in the drain law "
                    "(1: --idle is a constant rate; 0: every idle gap drains like --idle x 10 min, capped at the gap)")
    ap.add_argument("--grace", type=float, default=0.0, help="minutes at the start of each idle gap "
                    "that drain at the full rate before --idle applies")
    ap.add_argument("--no-offset", action="store_true", help="no per-pixel dark offset (it can absorb a slow persistence tail)")
    ap.add_argument("--cmmask", help="normal-pixel image for the dark common mode (default: unflagged, rows 320-1280)")
    ap.add_argument("--persist", required=True)
    ap.add_argument("--chunk", type=int, default=50000)
    ap.add_argument("--pixstride", type=int, default=1, help="use every n-th pixel (testing)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ROW0, ROW1 = (int(x) for x in a.rows.split(","))
    CMMASK = a.cmmask
    OFFSET = not a.no_offset
    IDLE = a.idle
    ALPHA = a.idle_alpha
    GRACE = 60.0 * a.grace
    WEIGHT = {k: float(v) for k, v in (x.split("=") for x in a.weight.split(",") if x)}

    bz = np.load(a.binN) if a.binN else None
    taus = bz["taus"] if (bz is not None and not a.search) else np.array([float(x) for x in a.taus.split(",")])
    if a.select:
        f, ext = (a.select.split(",") + [0])[:2]
        smap = fits.getdata(f, ext)[ROW0:ROW1]
        sel = np.isfinite(smap) & (smap > a.thresh)
    else:
        m = fits.getdata(a.persist, 0).astype(int)[ROW0:ROW1]
        sel = (m & 1) > 0
    sel[:, :8] = sel[:, -8:] = False
    if ROW0 == 0:
        sel[:8] = False
    if ROW1 == 2048:
        sel[-8:] = False
    if a.pixstride > 1:
        keep = np.zeros(sel.size, bool)
        keep[np.flatnonzero(sel)[::a.pixstride]] = True
        sel = keep.reshape(sel.shape)
    yy, xx = np.nonzero(sel)
    npix = sel.sum()
    print(f"{npix} pixels", flush=True)
    # bin-model N_k for each pixel (its 8x8 bin), NaN where the bin was not fit
    if bz is not None:
        nb = int(bz["nb"])
        binmap = np.full((bz["N"].shape[0], nb * nb), np.nan, np.float32)
        binmap[:, bz["bins"]] = bz["N"]
        pix_bin = ((yy + ROW0) // (2048 // nb)) * nb + xx // (2048 // nb)
        Nbin = binmap[:, pix_bin]
    else:
        Nbin = np.zeros((0, npix), np.float32)

    fit = sorted(sum((load(p, a.persist, sel) for p in a.fit), []), key=lambda e: e["t0"])
    if a.search:
        th, ss = search(fit, a.search, taus, npix, a.out)
        json.dump({a.search: dict(theta=th, ss=ss, npix=int(npix))},
                  open(os.path.join(a.out, f"theta_{a.search}.json"), "w"), indent=1)
        print(a.search, json.dumps(th), ss)
        return
    pops = json.load(open(a.theta))[a.variant]["theta"]
    pred = {os.path.basename(os.path.dirname(p)): load(p, a.persist, sel) for p in a.predict}

    Npix = np.zeros((len(pops) * len(taus), npix), np.float32)
    cpix = np.zeros(npix, np.float32)
    stats = {}
    res_img = {}
    for i0 in range(0, npix, a.chunk):
        sl = slice(i0, min(i0 + a.chunk, npix))
        sub = lambda ex: [dict(e, total=e["total"][sl]) if "total" in e else
                          dict(e, blocks=e["blocks"][:, sl]) for e in ex]
        E, D, nin, rr = simulate(sub(fit), pops, taus, sl.stop - sl.start)
        Npix[:, sl], cpix[sl], _ = fit_pixels(E, D, nin, rr)
        for night, ex in pred.items():
            Ep, Dp, ninp, rp = simulate(sub(ex), pops, taus, sl.stop - sl.start)
            mp = np.einsum("rkp,kp->rp", Ep, Npix[:, sl]) + ninp[:, None] * cpix[sl]
            if Nbin.shape[0] == Ep.shape[1]:  # bin model only when --binN has the same columns
                mb = np.einsum("rkp,kp->rp", Ep, np.nan_to_num(Nbin[:, sl]))
            else:
                mb = np.full_like(Ep[:, 0], np.nan)
            st = stats.setdefault(night, dict(rows=rp, D=[], pix=[], bin=[]))
            st["D"].append(Dp)
            st["pix"].append(mp)
            st["bin"].append(mb + ninp[:, None] * cpix[sl])
        print(f"pixels {sl.stop}/{npix}", flush=True)

    # 5. outputs
    img = np.full((len(pops) * len(taus), ROW1 - ROW0, 2048), np.nan, np.float32)
    img[:, yy, xx] = Npix
    fits.writeto(os.path.join(a.out, "N_pixel.fits"), img, overwrite=True)
    summary = {}
    lines = ["| night | dark | blocks | data | per-pixel model | bin model | rms none | rms pixel | rms bin |",
             "|---|---|---|---|---|---|---|---|---|"]
    for night, st in stats.items():
        D = np.concatenate(st["D"], axis=1)
        Mp = np.concatenate(st["pix"], axis=1)
        Mb = np.concatenate(st["bin"], axis=1)
        rows = st["rows"]
        ex = pred[night]
        for ie in np.unique(rows[:, 0]):
            s = rows[:, 0] == ie
            # per-pixel sum over this dark's fitted blocks, minus the pixel offset term
            d, p_, b_ = (np.nansum(X[s], axis=0) for X in (D, Mp, Mb))
            off = cpix * float(sum(ex[ie]["edges"][b + 1] - ex[ie]["edges"][b] for b in rows[s, 1]))
            rn = lambda x: float(1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))))
            lines.append(f"| {night} | {ex[ie]['name']} | {s.sum()} | {np.nanmedian(d - off):.0f} | "
                         f"{np.nanmedian(p_ - off):.0f} | {np.nanmedian(b_ - off):.0f} | "
                         f"{rn(d - off):.1f} | {rn(d - p_):.1f} | {rn(d - b_):.1f} |")
        # per dark, per pixel: data and per-pixel model summed over the dark's blocks (offset removed)
        dk = np.unique(rows[:, 0])
        Dd, Md = [], []
        for ie in dk:
            s = rows[:, 0] == ie
            off = cpix * float(sum(ex[ie]["edges"][b + 1] - ex[ie]["edges"][b] for b in rows[s, 1]))
            Dd.append(np.nansum(D[s], axis=0) - off)
            Md.append(np.nansum(Mp[s], axis=0) - off)
        np.savez_compressed(os.path.join(a.out, f"darks_{night}.npz"), yy=yy + ROW0, xx=xx,
                            names=np.array([ex[ie]["name"] for ie in dk]), data=np.array(Dd, np.float32),
                            model=np.array(Md, np.float32))
        tot = lambda X: np.nansum(X, axis=0)
        summary[night] = dict(
            robust_rms_none=float(1.4826 * np.nanmedian(np.abs(tot(D) - np.nanmedian(tot(D))))),
            robust_rms_pixel=float(1.4826 * np.nanmedian(np.abs(tot(D) - tot(Mp)))),
            robust_rms_bin=float(1.4826 * np.nanmedian(np.abs(tot(D) - tot(Mb)))))
        im = np.full((3, ROW1 - ROW0, 2048), np.nan, np.float32)
        im[0, yy, xx] = tot(D)
        im[1, yy, xx] = tot(D) - tot(Mp)
        im[2, yy, xx] = tot(D) - tot(Mb)
        fits.writeto(os.path.join(a.out, f"resid_{night}.fits"), im, overwrite=True)
    with open(os.path.join(a.out, "pixfit.md"), "w") as fh:
        fh.write("Per dark: medians over pixels of the charge in the fitted blocks (offset term "
                 "removed), and robust rms over pixels of data minus model.\n\n" + "\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
