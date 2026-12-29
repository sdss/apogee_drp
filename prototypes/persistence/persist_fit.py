#!/usr/bin/env python
"""Fit the trap-family persistence model to a night of persist_reduce.py outputs.

Prototype for docs/design/persistence.md, sections 5.2 and 7.1.

Model, per detector bin b (8x8 pixels), trap family k with fixed emission time tau_k:
  * f_k(t) in [0, 1] is the filled fraction of family k; N_k[b] is its charge capacity.
  * While a pixel integrates light, S(t) is its collected charge (ADU) since reset.
    Traps fill toward g(S) = 1 - exp(-(S/S0)^p) with capture time tau_c:
        f_k += (g(S) - f_k) * (1 - exp(-dt/tau_c))      if f_k < g(S)
  * Always, traps empty with tau_k; the charge they release during a read interval
    is collected (persistence):  e_k = f_k * (1 - exp(-dt/tau_k)),  f_k -= e_k.
  * Between exposures the pixel is not integrating: the traps keep emptying and that
    charge is lost.
  * Measured dark-read increment = sum_k N_k[b] * e_k(t) + c[b].

Given the shared parameters theta = (S0, p, tau_c), the f_k histories do not depend on
N_k, so the increments are linear in N_k: per bin, N_k >= 0 and c come from a
non-negative least-squares fit.  theta is found by a Nelder-Mead search on a subset of
bins.  tau_c is the key number:
  * tau_c >> exposure time: the traps fill slowly and never get near g(S), so the
    response to several stimuli is (nearly) the SUM of single-stimulus responses;
  * tau_c << exposure time: the traps reach g(S) quickly, a fainter exposure cannot
    add to traps a brighter one already filled, and stimuli do NOT add.

Steps:
  1. Load the night(s) and build one time-ordered list of exposures.
  2. Select bins (region from the old apPersist mask) and the fit reads (DARK reads,
     skipping the first two increments of each exposure, which carry a reset transient).
  3. simulate(): the f_k histories for given theta, vectorised over bins.
  4. fit_linear(): N_k and c per bin by NNLS, with one 5-sigma clipping pass (cosmic rays).
  5. Search theta (free tau_c, and tau_c fixed fast / slow for the two limits).
  6. Apply to other nights with N_k held fixed (pure prediction) and write the summary.

Usage:
    persist_fit.py --fit "out/56038/apR-c-*_inc.npz" --predict "out/56040/apR-c-*_inc.npz" \
        --predict "out/56030/apR-c-*_inc.npz" --persist cal/apPersist-c-04680019.fits \
        --out results/fit_c
"""

import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np
from astropy.io import fits
from scipy.optimize import lsq_linear, minimize, nnls

TAUS = np.array([30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0])
LIT = ("INTERNALFLAT", "QUARTZFLAT", "DOMEFLAT", "ARCLAMP", "OBJECT")


def tsec(s):
    return datetime.strptime(s[:23], "%Y-%m-%dT%H:%M:%S.%f").timestamp()


def common_mode(cube, persist_file, normal_file=None):
    """Subtract, per read and per amplifier, the median increment of normal bins.

    Normal bins: no persistence flag, pixel rows 320-1280 (far from the superpersistence
    rows > 1400).  Removes the per-read offset left by the reference correction.  It also
    removes the (weak) persistence of the normal region, a few percent of the
    superpersistence signal, which biases the super-region rates slightly low.

    normal_file (optional): a 2048x2048 image, nonzero where a pixel is "normal" (e.g. chip b:
    |persistence| < 15 ADU after the internal flats); used instead of the mask, any rows.
    An amplifier with no normal bin falls back to the median of all its bins.
    """
    nr, nb, _ = cube.shape
    b = 2048 // nb
    if normal_file:
        n = fits.getdata(normal_file, 0) > 0
        normal = n.reshape(nb, b, nb, b).mean(axis=(1, 3)) > 0.9
    else:
        m = fits.getdata(persist_file, 0).astype(int)
        normal = (m == 0).reshape(nb, b, nb, b).mean(axis=(1, 3)) > 0.99
        rows = np.zeros(nb, bool)
        rows[320 // b:1280 // b] = True
        normal &= rows[:, None]
    w = 512 // b
    out = cube.copy()
    for a in range(4):
        cols = slice(a * w, (a + 1) * w)
        sel = normal[:, cols]
        if not sel.any():
            sel = np.ones_like(sel)
        cm = np.array([np.nanmedian(c[:, cols][sel]) for c in cube])
        out[:, :, cols] -= cm[:, None, None]
    return out


def load_night(pattern, persist_file=None):
    """1. All exposures of one night, time ordered, with their binned increment cubes."""
    exps = []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        exps.append(dict(name=os.path.basename(f)[:14], exptype=str(d["EXPTYPE"]).strip().upper(),
                         nread=int(d["nread"]), t0=tsec(str(d["DATE_OBS"])),
                         dt=float(d["readtime"]), inc=d["binned"].astype(np.float32)))
        if persist_file and exps[-1]["exptype"] == "DARK":  # lit frames light the normal region too
            exps[-1]["inc"] = common_mode(exps[-1]["inc"], persist_file)
    exps.sort(key=lambda e: e["t0"])
    return exps


def bins_for(persist_file, nb, region, stride=1):
    """2. Flat indices of the bins in a region (>90% of pixels in it)."""
    m = fits.getdata(persist_file, 0).astype(int)
    b = 2048 // nb
    sel = (m & 1) > 0 if region == "super" else (m == 0)
    frac = sel.reshape(nb, b, nb, b).mean(axis=(1, 3))
    edge = np.zeros((nb, nb), bool)
    e = 64 // b
    edge[:e] = edge[-e:] = edge[:, :e] = edge[:, -e:] = True
    idx = np.flatnonzero((frac > 0.9) & ~edge)
    return idx[::stride]


def simulate(exps, bins, theta):
    """3. Per-family emission per dark read, for N_k = 1.

    ``theta`` is one population (S0, p, tau_c) or a list of them.  Each population has
    its own filled fractions f_k; the emission columns are concatenated, so E has
    K * npop columns.

    Returns E (nfit, K*npop, nbin), data D (nfit, nbin), and a per-read table of
    (exposure index, increment number) for the fit reads.
    """
    pops = [theta] if np.isscalar(theta[0]) else list(theta)
    K, nbin, P = len(TAUS), len(bins), len(pops)
    f = np.zeros((P, K, nbin))
    S0 = np.array([q[0] for q in pops])[:, None, None]
    pp = np.array([q[1] for q in pops])[:, None, None]
    tauc = np.array([q[2] for q in pops])[:, None, None]
    E, D, rows = [], [], []
    tprev = None
    for ie, e in enumerate(exps):
        dt = e["dt"]
        if tprev is not None:  # 3a. idle gap: emptying, charge lost
            gap = max(e["t0"] - tprev, 0.0)
            f *= np.exp(-gap / TAUS)[None, :, None]
        inc = e["inc"].reshape(e["inc"].shape[0], -1)[:, bins]  # (nread-1, nbin)
        lit = e["exptype"] in LIT
        decay = (1 - np.exp(-dt / TAUS))[None, :, None]
        cap = 1 - np.exp(-dt / tauc)
        S = np.zeros(nbin)
        nsteps = e["nread"]  # the reset -> read 1 interval is treated like increment 2
        for j in range(nsteps):
            x = inc[max(j - 1, 0)]
            if lit:
                S = S + np.where(np.isfinite(x), np.maximum(x, 0), 0)
                with np.errstate(over="ignore"):
                    g = 1 - np.exp(-np.power(np.maximum(S, 0)[None, None, :] / S0, pp))
                f = np.where(f < g, f + (g - f) * cap, f)
            em = f * decay
            f = f - em
            if (not lit) and j >= 3:  # increments 3..nread (skip reset transient)
                E.append(em.reshape(P * K, nbin).copy())
                D.append(inc[j - 1])
                rows.append((ie, j + 1))
        tprev = e["t0"] + dt * nsteps
    return np.array(E), np.array(D), np.array(rows)


def fit_linear(E, D, N=None, c_fixed=None):
    """4. Per bin: N_k >= 0 and offset c by NNLS (or only c if N is given); 1 clip pass.

    Returns N (K, nbin), c (nbin), model (nfit, nbin), chi2-like sum of squares.
    """
    nfit, K, nbin = E.shape
    Nout = np.zeros((K, nbin)) if N is None else N.copy()  # K here = columns of E
    c = np.zeros(nbin)
    model = np.zeros_like(D)
    for b in range(nbin):
        y = D[:, b]
        good = np.isfinite(y)
        for _ in range(2):
            if N is None:
                A = np.column_stack([E[good, :, b], np.ones(good.sum()), -np.ones(good.sum())])
                try:
                    sol, _ = nnls(A, y[good], maxiter=50 * A.shape[1])
                except RuntimeError:  # nearly collinear columns (two populations)
                    sol = lsq_linear(A, y[good], bounds=(0, np.inf), method="bvls").x
                Nout[:, b] = sol[:K]
                c[b] = sol[K] - sol[K + 1]
            elif c_fixed is not None:
                c[b] = c_fixed[b]
            else:
                c[b] = np.median(y[good] - E[good, :, b] @ Nout[:, b])
            m = E[:, :, b] @ Nout[:, b] + c[b]
            r = y - m
            s = 1.4826 * np.nanmedian(np.abs(r[good] - np.nanmedian(r[good])))
            good = np.isfinite(y) & (np.abs(r) < 5 * max(s, 1e-3))
        model[:, b] = m
    resid = np.where(np.isfinite(D), D - model, 0)
    return Nout, c, model, float(np.sum(resid ** 2))


def theta_from(x, variant):
    """Map search parameters to population tuples for each model variant."""
    e = np.exp(x)
    if variant == "free":
        return (e[0], e[1], e[2])
    if variant == "fast":
        return (e[0], e[1], 1.0)
    if variant == "slow":
        return (e[0], e[1], 1e6)
    if variant == "two":  # saturating fast-capture population + additive slow one
        return [(e[0], e[1], 1.0), (e[2], e[3], 1e6)]
    if variant == "twof":  # fast population + a second one with a free capture time
        return [(e[0], e[1], 1.0), (e[2], e[3], e[4])]
    raise ValueError(variant)


# Start log p at log 2, not 0: Nelder-Mead's first simplex steps a zero entry by only
# 0.00025, which left p pinned at 1 in earlier runs.
X0 = {"free": [np.log(2000.0), np.log(2.0), np.log(100.0)], "fast": [np.log(4000.0), np.log(2.0)],
      "slow": [np.log(1500.0), np.log(2.0)],
      "two": [np.log(4000.0), np.log(2.0), np.log(1500.0), np.log(2.0)],
      "twof": [np.log(200.0), np.log(2.0), np.log(1800.0), np.log(2.0), np.log(300.0)]}


def objective(x, exps, bins, variant):
    E, D, _ = simulate(exps, bins, theta_from(x, variant))
    return fit_linear(E, D)[3]


def search(exps, bins, variant):
    """5. Nelder-Mead over the log parameters of one variant."""
    res = minimize(objective, X0[variant], args=(exps, bins, variant), method="Nelder-Mead",
                   options=dict(maxiter=60 * len(X0[variant]), xatol=0.02, fatol=1e-4))
    return theta_from(res.x, variant), float(res.fun)


def theta_json(th):
    pops = [th] if np.isscalar(th[0]) else th
    return [dict(S0=float(a), p=float(b), tau_c=float(c)) for a, b, c in pops]


def summary_stats(D, model, rows, exps):
    """Per dark exposure: median over bins of the measured and model persistence."""
    out = []
    for ie in np.unique(rows[:, 0]):
        s = rows[:, 0] == ie
        out.append(dict(exp=exps[ie]["name"], nfit=int(s.sum()),
                        data=float(np.nanmedian(np.nansum(D[s], axis=0))),
                        model=float(np.nanmedian(np.nansum(model[s], axis=0)))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", action="append", required=True,
                    help="night pattern; repeat to fit several nights jointly")
    ap.add_argument("--taus", default=None, help="comma list of trap emission times (s)")
    ap.add_argument("--predict", action="append", default=[])
    ap.add_argument("--persist", required=True)
    ap.add_argument("--region", default="super")
    ap.add_argument("--stride", type=int, default=25, help="bin subsample for the theta search")
    ap.add_argument("--variants", default="free,fast,slow,two")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    global TAUS
    if args.taus:
        TAUS = np.array([float(x) for x in args.taus.split(",")])
    fit_exps = sorted(sum((load_night(f, args.persist) for f in args.fit), []),
                      key=lambda e: e["t0"])
    nb = fit_exps[0]["inc"].shape[1]
    sub = bins_for(args.persist, nb, args.region, args.stride)
    allb = bins_for(args.persist, nb, args.region, 1)
    print(f"{len(sub)} bins for the search, {len(allb)} bins in the region", flush=True)

    results = {}
    # 5. three variants: free tau_c, fast-capture limit, slow-capture (additive) limit
    for label in args.variants.split(","):
        th, cost = search(fit_exps, sub, label)
        E, D, rows = simulate(fit_exps, allb, th)
        N, c, model, ss = fit_linear(E, D)
        r = dict(theta=theta_json(th), fit_ss=ss,
                 fit_rms=float(np.sqrt(ss / np.isfinite(D).sum())),
                 fit_exposures=summary_stats(D, model, rows, fit_exps), predict={})
        np.savez_compressed(os.path.join(args.out, f"N_{label}.npz"), N=N, c=c, bins=allb,
                            taus=TAUS, nb=nb)
        # 6. pure prediction on other nights: N_k fixed, only the offset per bin refit
        for pat in args.predict:
            pex = load_night(pat, args.persist)
            Ep, Dp, rp = simulate(pex, allb, th)
            _, _, mp, ssp = fit_linear(Ep, Dp, N=N, c_fixed=c)
            night = os.path.basename(os.path.dirname(pat))
            r["predict"][night] = dict(ss=ssp, rms=float(np.sqrt(ssp / np.isfinite(Dp).sum())),
                                       exposures=summary_stats(Dp, mp, rp, pex))
            np.savez_compressed(os.path.join(args.out, f"pred_{label}_{night}.npz"),
                                D=np.nanmedian(Dp, axis=1), M=np.nanmedian(mp, axis=1),
                                rows=rp, names=[e["name"] for e in pex],
                                t0=[e["t0"] for e in pex])
        np.savez_compressed(os.path.join(args.out, f"fitcurve_{label}.npz"),
                            D=np.nanmedian(D, axis=1), M=np.nanmedian(model, axis=1), rows=rows,
                            names=[e["name"] for e in fit_exps], t0=[e["t0"] for e in fit_exps])
        results[label] = r
        print(label, json.dumps(r["theta"]), "fit rms", r["fit_rms"],
              {k: v["rms"] for k, v in r["predict"].items()}, flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
