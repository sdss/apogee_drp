#!/usr/bin/env python
"""Benchmark: the 2015 apPersistModel (production, chip c, MJD <= 56860) on the test darks.

Prototype for docs/design/persistence.md, section 7, item 4.

The 2015 model (pro/apogeereduce/persist/apcalcpersist*.pro) gives, per pixel, the
cumulative persistence P(t) = c0 + c1 exp(c2 t) + c3 exp(c4 t) at t reads after the end
of ONE stimulus of fluence F (ADU), where c0, c1 and c3 are a + b exp(c F) F^d and c2,
c4 are constants.  The charge collected in a dark between t1 and t2 is P(t2) - P(t1).
Several stimuli are simply added (as appersistmodel.pro does for its OBJECT and
DOMEFLAT stimuli).

Steps:
  1. Load the model cube (apcalcpersist_loadtable layout) and the night's exposures.
  2. For each DARK, take the previous illuminated exposures (within 3 h) as stimuli,
     with F = their full-resolution "total" (charge from read 1 to the end).
  3. Predict each dark's charge over increments 3..nread, per pixel, as the sum over
     stimuli; bin 8x8; median over the superpersistence bins.
  4. Compare with the measured sum (same reads, common-mode corrected), and write a table.

Usage:
    persist_2015.py "out2/56038/apR-c-*_inc.npz" --model cal/apPersistModel-c-57184.fits \
        --persist cal/apPersist-c-04680019.fits --out results/model2015_c_56038
"""

import argparse
import glob
import os

import numpy as np
from astropy.io import fits

from persist_fit import LIT, bins_for, common_mode, tsec

READ = 10.6


def load_model(f):
    """1. apcalcpersist_loadtable: mask + coefficient tables (HDU -> table index)."""
    h = fits.open(f)
    g = lambda i: h[i].data.astype(np.float64)
    return dict(mask=g(0), c0=[g(1), g(2), g(3), g(4)], c1=[g(5), g(6), g(7), g(8)],
                c2=g(9), c3=[g(10), g(11), g(12), g(13)], c4=g(14))


def coeffs(m, F):
    """apcalcpersist_coeffs with /domask: per-pixel double-exponential parameters."""
    F = np.clip(F, 0, None)
    ep = lambda t: t[0] + t[1] * np.exp(t[2] * F) * np.power(F, t[3])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c = [ep(m["c0"]), ep(m["c1"]), m["c2"], ep(m["c3"]), m["c4"]]
    return [np.nan_to_num(x * m["mask"]) for x in c]


def P(c, t_reads):
    """apcalcpersist: cumulative persistence at t (reads) after the stimulus."""
    return c[0] + c[1] * np.exp(c[2] * t_reads) + c[3] * np.exp(c[4] * t_reads)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files")
    ap.add_argument("--model", required=True)
    ap.add_argument("--persist", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = load_model(a.model)
    exps = []
    for f in glob.glob(a.files):
        d = np.load(f)
        exps.append(dict(f=f, name=os.path.basename(f)[:14],
                         typ=str(d["EXPTYPE"]).strip().upper(), nread=int(d["nread"]),
                         t0=tsec(str(d["DATE_OBS"]))))
    exps.sort(key=lambda e: e["t0"])
    nb = 256
    sup = bins_for(a.persist, nb, "super")
    rows = []
    for i, e in enumerate(exps):
        if e["typ"] != "DARK":
            continue
        # 2. stimuli: illuminated exposures within 3 h before this dark
        stim = [s for s in exps[:i] if s["typ"] in LIT and e["t0"] - s["t0"] < 3 * 3600]
        if not stim:
            continue
        pred = np.zeros((2048, 2048))
        t1 = e["t0"] + READ * 2  # increments 3..nread: from read 2 to the last read
        t2 = e["t0"] + READ * e["nread"]
        for s in stim:
            tend = s["t0"] + READ * s["nread"]
            c = coeffs(m, np.load(s["f"])["total"].astype(np.float64))
            pred += P(c, (t2 - tend) / READ) - P(c, (t1 - tend) / READ)
        # 3. bin and take the super-region median
        pb = pred.reshape(nb, 8, nb, 8).mean(axis=(1, 3)).ravel()[sup]
        # 4. measured sum over the same reads (binned increments 3..nread)
        cube = common_mode(np.load(e["f"])["binned"], a.persist)
        meas = np.nansum(cube[1:], axis=0).ravel()[sup]
        rows.append((e["name"], e["nread"], len(stim), stim[-1]["name"],
                     float(np.nanmedian(meas)), float(np.nanmedian(pb))))
        print(rows[-1], flush=True)
    with open(os.path.join(a.out, "model2015.md"), "w") as fh:
        fh.write("| dark | nread | nstim | last stimulus | measured | 2015 model |\n|---|---|---|---|---|---|\n")
        for r in rows:
            fh.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.0f} | {r[5]:.0f} |\n")


if __name__ == "__main__":
    main()
