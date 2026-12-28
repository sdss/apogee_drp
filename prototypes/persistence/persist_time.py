#!/usr/bin/env python
"""Persistence amplitude per night, against a fixed per-pixel trap model.

Prototype for docs/design/persistence.md, section 7.2 (persistence over time).

The per-pixel "two"-population model (persist_pixfit.py: theta fixed, N_k per pixel) was
fit on 55802 and 56037-56040.  If the detector's traps did not change, that one model
should predict the darks of any APOGEE-1 night from the night's own lit exposures, with
an amplitude A = 1.  This script measures A night by night.

Steps:
  1. Pixels: HIGH-flag pixels of old chip c in rows 1280-2048 (8 px trimmed at the edges),
     every --pixstride-th one; their N_k from N_pixel.fits.
  2. For each night: load the reduced exposures (persist_pixfit.load), simulate the
     emission columns E from the night's lit exposures, and the model M = E . N.
  3. Per pixel, a constant offset per increment (dark current left after the dark
     subtraction) is projected out of the data D and the model M, over all of the night's
     dark blocks at once.  Then A = sum(D' M') / sum(M'^2), for the night and for each dark.
  4. Also the model-free numbers: the median over pixels of each dark's charge, and the
     robust scatter over pixels of D' (no correction), D' - M' and D' - A M'.
  5. Write time.md (one row per dark) and time.json.

Usage:
    persist_time.py --night "out3/55900/apR-c-*_inc.npz" [--night ...] \
        --N results/pix2_c_two/N_pixel.fits --theta results/psearch_c/theta_two.json \
        --persist cal/apPersist-c-04680019.fits --out results/time_c
"""

import argparse
import glob
import json
import os
from datetime import datetime, timezone

import numpy as np
from astropy.io import fits

import persist_pixfit
from persist_pixfit import ROW0, ROW1, load, simulate

TAUS = np.array([30, 100, 300, 1000, 3000, 10000, 30000], float)


def rrms(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--night", action="append", required=True)
    ap.add_argument("--N", required=True)
    ap.add_argument("--theta", required=True)
    ap.add_argument("--variant", default="two")
    ap.add_argument("--persist", required=True)
    ap.add_argument("--pixstride", type=int, default=4)
    ap.add_argument("--maxinc", type=int, default=0, help="use only dark blocks ending at or before this increment (0: all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--idle", type=float, default=1.0, help="emission rate during idle gaps relative to during "
                    "reads, as in persist_pixfit.py (use the value the N were fit with)")
    a = ap.parse_args()
    persist_pixfit.IDLE = a.idle  # simulate() reads the module's IDLE
    os.makedirs(a.out, exist_ok=True)

    # 1. pixels and their trap amounts
    m = fits.getdata(a.persist, 0).astype(int)[ROW0:ROW1]
    sel = (m & 1) > 0
    sel[:, :8] = sel[:, -8:] = False
    keep = np.zeros(sel.size, bool)
    keep[np.flatnonzero(sel)[::a.pixstride]] = True
    sel = keep.reshape(sel.shape)
    Nimg = fits.getdata(a.N)
    N = Nimg[:, sel].astype(np.float32)
    good = np.all(np.isfinite(N), axis=0)
    pops = json.load(open(a.theta))[a.variant]["theta"]
    npix = int(sel.sum())
    print(f"{npix} pixels", flush=True)

    rows_md = ["| night | dark | start (UT) | min since last lit | nread | data | model | A (dark) | "
               "rms none | rms model | rms A*model |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for pat in a.night:
        night = os.path.basename(os.path.dirname(pat))
        exps = load(pat, a.persist, sel)
        if not any(e["typ"] == "DARK" for e in exps):
            continue
        # 2. model
        E, D, nin, rr = simulate(exps, pops, TAUS, npix)
        if a.maxinc and len(D):
            k = np.array([exps[ie]["edges"][b + 1] - 1 <= a.maxinc for ie, b, *_ in rr])
            E, D, nin, rr = E[k], D[k], nin[k], rr[k]
        if len(D) == 0:
            continue
        M = np.einsum("rkp,kp->rp", E, N)
        D = np.where(good[None, :], D, np.nan)
        # 3. project out a per-pixel offset c * nin over the night's dark blocks
        w = nin[:, None]
        ok = np.isfinite(D)
        Dz, Mz = np.where(ok, D, 0.0), np.where(ok, M, 0.0)
        nn = (w ** 2 * ok).sum(0)
        cD, cM = (w * Dz).sum(0) / np.maximum(nn, 1), (w * Mz).sum(0) / np.maximum(nn, 1)
        Dp, Mp = np.where(ok, D - w * cD, np.nan), np.where(ok, M - w * cM, np.nan)
        A = float(np.nansum(Dp * Mp) / np.nansum(Mp ** 2))
        res = dict(A=A, darks=[])
        # 4. per dark
        last_lit = None
        for ie, e in enumerate(exps):
            if e["typ"] != "DARK":
                last_lit = e["t0"] + e["dt"] * e["nread"]
                continue
            s = rr[:, 0] == ie
            if not s.any():
                continue
            d = np.nansum(D[s] - w[s] * cD, axis=0)
            mo = np.nansum(M[s] - w[s] * cM, axis=0)
            Ad = float(np.nansum(Dp[s] * Mp[s]) / max(np.nansum(Mp[s] ** 2), 1e-9))
            since = (e["t0"] - last_lit) / 60 if last_lit is not None else np.nan
            r = dict(name=e["name"], nread=e["nread"], since_min=since, data=float(np.nanmedian(d)),
                     model=float(np.nanmedian(mo)), A=Ad, rms_none=rrms(d), rms_model=rrms(d - mo),
                     rms_Amodel=rrms(d - A * mo))
            res["darks"].append(r)
            ut = exps[ie]["t0"]
            rows_md.append(f"| {night} | {e['name']} | {datetime.fromtimestamp(ut, timezone.utc):%H:%M} | "
                           f"{since:.0f} | {e['nread']} | {r['data']:.0f} | {r['model']:.0f} | {Ad:.2f} | "
                           f"{r['rms_none']:.1f} | {r['rms_model']:.1f} | {r['rms_Amodel']:.1f} |")
        res["lit"] = [(e["name"], e["typ"], e["nread"]) for e in exps if e["typ"] != "DARK"]
        out[night] = res
        print(night, f"A={A:.3f}", len(res["darks"]), "darks", flush=True)
        # 5. write as we go (restartable runs read nothing back; rerun is cheap)
        with open(os.path.join(a.out, "time.md"), "w") as fh:
            fh.write("Per dark: medians over pixels of the dark's charge (offset projected out), the fixed "
                     "per-pixel model's prediction, the amplitude A fitted to that dark, and robust rms "
                     "over pixels.  Night amplitudes in time.json.\n\n" + "\n".join(rows_md) + "\n")
        json.dump(out, open(os.path.join(a.out, "time.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
