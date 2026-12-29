#!/usr/bin/env python
"""Check an apPersistModel against the prototype fit it was made from, on real nights.

Prototype for docs/design/persistence.md, section 5.3.  persist_tomodel.py writes
the file; this predicts the dark-block persistence of whole nights twice, on a
sample of the file's pixels:
  (a) the pipeline way: the file read through the datamodel, and the state advanced
      with apogee_drp.apred.cal.persisttrap (idle, read_lit, read_dark), the
      charge in each dark block from emission_amplitudes + read_model;
  (b) the prototype way: persist_pixfit.simulate with theta and N_pixel.fits.
They should agree to float32 rounding.  A mismatch means a pixel, plane or
parameter mix-up in the file, or a difference between the two codes.

Steps:
  1. Read the file and pick every --stride-th covered pixel in the given rows.
  2. Load each night's exposures for those pixels (persist_pixfit.load).
  3. (a) persisttrap through the night; (b) simulate; compare per dark block.

Usage:
    persist_modelcheck.py --model models/.../apPersistModel-c-56804.fits \
        --N results/pix3_c_free/N_pixel.fits:1280 --rows 1280,2048 \
        --theta results/psearch_c3/theta_free.json --variant free --idle 1 \
        --persist cal/apPersist-c-04680019.fits --night "out2/56030/apR-c-*_inc.npz"
"""

import argparse
import json

import numpy as np
from astropy.io import fits

import persist_pixfit as pf
from apogee_drp import datamodel as dm
from apogee_drp.apred.cal import persisttrap as pt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--N", required=True, help="N_pixel.fits:first row")
    ap.add_argument("--rows", required=True, help="first,last+1 rows of the sample")
    ap.add_argument("--theta", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--idle", type=float, required=True)
    ap.add_argument("--persist", required=True)
    ap.add_argument("--cmmask")
    ap.add_argument("--night", action="append", required=True)
    ap.add_argument("--stride", type=int, default=500)
    a = ap.parse_args()

    # 1. The file, and a sample of its pixels in the rows
    model = pt.model_from_file(dm.read_files("PersistModel", a.model))
    r0, r1 = (int(x) for x in a.rows.split(","))
    pf.ROW0, pf.ROW1, pf.CMMASK, pf.IDLE = r0, r1, a.cmmask, a.idle
    idx = np.flatnonzero((model.yy >= r0) & (model.yy < r1))[::a.stride]
    sub = pt.TrapModel(model.taus, model.pops, model.N[:, :, idx], model.yy[idx],
                       model.xx[idx], model.idle_rate)
    sel = np.zeros((r1 - r0, 2048), bool)
    sel[sub.yy - r0, sub.xx] = True
    order = np.argsort((sub.yy - r0) * 2048 + sub.xx)  # load() returns pixels in row-major order
    sub = pt.TrapModel(sub.taus, sub.pops, sub.N[:, :, order], sub.yy[order], sub.xx[order],
                       sub.idle_rate)
    pops = json.load(open(a.theta))[a.variant]["theta"]
    path, nrow0 = (a.N.split(":") + ["0"])[:2]
    Nimg = fits.getdata(path)[:, sub.yy - int(nrow0), sub.xx]  # (P*K, npix)
    print(f"{sub.npix} pixels; idle rate in file {model.idle_rate}")

    worst = 0.0
    for pattern in a.night:
        # 2. Exposures of the night
        exps = pf.load(pattern, a.persist, sel)
        # 3a. Pipeline code
        state = pt.TrapState.empty(sub, exps[0]["t0"])
        got = []
        for e in exps:
            state = pt.idle(state, sub, e["t0"] - state.t)
            state.t = e["t0"]
            if "total" in e:
                rate = np.maximum(np.nan_to_num(e["total"]), 0) / max(e["nread"] - 1, 1)
                state = pt.read_lit(state, sub, rate, e["nread"], e["dt"])
            else:
                C = pt.read_model(pt.emission_amplitudes(state, sub), sub, e["nread"], e["dt"])
                ed = e["edges"]
                for b in range(1, len(ed) - 1):
                    # increments [a, b): increment n is read n minus read n-1 (rows n-1, n-2)
                    got.append(C[ed[b + 1] - 2] - C[ed[b] - 2])
                state = pt.read_dark(state, sub, e["nread"], e["dt"])
        got = np.array(got)
        # 3b. Prototype
        E, D, nin, rows = pf.simulate(exps, pops, sub.taus, sub.npix)
        want = np.einsum("rkp,kp->rp", E, np.nan_to_num(Nimg))
        diff = np.abs(got - want)
        scale = np.maximum(np.abs(want).max(), 1.0)
        worst = max(worst, diff.max() / scale)
        print(f"{pattern}: {len(exps)} exposures, {len(got)} dark blocks; "
              f"max model {want.max():.1f} ADU, max |pipeline - prototype| {diff.max():.3g} ADU "
              f"({diff.max() / scale:.2g} of the max)")
    print("OK" if worst < 1e-3 else "MISMATCH")


if __name__ == "__main__":
    main()
