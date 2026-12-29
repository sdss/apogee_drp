#!/usr/bin/env python
"""Write an apPersistModel (trap format) from the prototype's per-pixel fit.

Prototype for docs/design/persistence.md, section 5.3: the first trap-model
calibration files, made from persist_pixfit.py output until the pipeline has
its own fitting builder.

persist_pixfit.py writes N_pixel.fits, a (P*K, nrow, 2048) image of the trap
amounts N_pk (population-major: plane p*K + k) for detector rows row0..row0+nrow,
NaN where a pixel was not fit.  The trap populations (S0, p, tau_c) are in the
theta JSON the fit was run with.  This script gathers one or more such images
(e.g. the row bands of a split run), keeps the pixels that have any trapped
charge, and writes them with persisttrap.model_to_file through the datamodel,
so the file is exactly what ap3d and makehist read.

Steps:
  1. Read the theta JSON and the release times.
  2. Read each N_pixel.fits, place it at its detector rows, and keep the
     pixels with a finite, non-zero N.
  3. Build the TrapModel (with the idle rate the fit used) and write it.
  4. Read the file back and check it against the inputs.

Usage:
    persist_tomodel.py --N results/pix3_c_free/N_pixel.fits:1280 \
        --theta results/psearch_c3/theta_free.json --variant free --idle 1 \
        --chip c --mjdstart 55600 --mjdend 56860 --source pix3_c_free \
        --out models/apPersistModel-c-56804.fits
"""

import argparse
import json

import numpy as np
from astropy.io import fits

from apogee_drp import datamodel as dm
from apogee_drp.apred.cal import persisttrap


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--N", action="append", required=True,
                    help="N_pixel.fits[:first detector row] (repeat for row bands; default row 0)")
    ap.add_argument("--theta", required=True, help="theta JSON the fit was run with")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--taus", default="30,100,300,1000,3000,10000,30000")
    ap.add_argument("--idle", type=float, required=True, help="idle rate the fit used")
    ap.add_argument("--chip", required=True)
    ap.add_argument("--mjdstart", type=int, required=True)
    ap.add_argument("--mjdend", type=int, required=True)
    ap.add_argument("--source", default="", help="name of the fit run, for the header")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # 1. Trap populations and families
    theta = json.load(open(a.theta))[a.variant]["theta"]
    pops = [(t["S0"], t["p"], t["tau_c"]) for t in theta]
    taus = np.array([float(x) for x in a.taus.split(",")])
    P, K = len(pops), len(taus)

    # 2. Trap amounts on the full detector, then the covered pixels
    full = np.full((P * K, 2048, 2048), np.nan, np.float32)
    for spec in a.N:
        path, row0 = (spec.split(":") + ["0"])[:2]
        img = fits.getdata(path).astype(np.float32)
        if img.shape[0] != P * K:
            raise SystemExit(f"{path} has {img.shape[0]} planes, expected {P}x{K}")
        row0 = int(row0)
        band = full[:, row0:row0 + img.shape[1]]
        fill = np.isfinite(img)
        if np.any(fill & np.isfinite(band)):
            raise SystemExit(f"{path} overlaps another band")
        band[fill] = img[fill]
    fit = np.all(np.isfinite(full), axis=0)
    keep = fit & (np.nansum(full, axis=0) > 0)
    yy, xx = np.nonzero(keep)
    N = full[:, yy, xx].reshape(P, K, len(yy))
    print(f"{fit.sum()} pixels fit, {len(yy)} with trapped charge; "
          f"median total N {np.median(N.sum(axis=(0, 1))):.1f} ADU")

    # 3. The calibration file
    model = persisttrap.TrapModel(taus=taus, pops=pops, N=N, yy=yy, xx=xx, idle_rate=a.idle,
                                  meta=dict(CHIP=a.chip, MJDSTART=a.mjdstart, MJDEND=a.mjdend))
    pm = persisttrap.model_to_file(model)
    pm.header["VARIANT"] = (a.variant, "trap-population variant of the fit")
    if a.source:
        pm.header["SOURCE"] = (a.source, "prototype fit run")
    pm.header["NFIT"] = (int(fit.sum()), "pixels fit (covered pixels have N > 0)")
    dm.write_files(pm, "PersistModel", a.out)

    # 4. Check the file
    back = persisttrap.model_from_file(dm.read_files("PersistModel", a.out))
    assert np.array_equal(back.yy, yy) and np.array_equal(back.xx, xx)
    assert np.array_equal(back.N, N), "trap amounts differ after the round trip"
    assert np.allclose(back.taus, taus) and back.idle_rate == a.idle
    assert np.allclose(np.array(back.pops), np.array(pops))
    print(f"wrote {a.out}: {P} populations x {K} families x {len(yy)} pixels, "
          f"idle rate {a.idle}")


if __name__ == "__main__":
    main()
