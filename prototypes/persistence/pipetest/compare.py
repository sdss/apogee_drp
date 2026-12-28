"""Pipeline test, step 3: ap2D with the trap-model correction (persiston) vs without (persistoff).

For each exposure: the persistence ap3d removed in the covered pixels (off - on), and for darks
how far the covered pixels sit above the uncovered ones, before and after.
"""
import sys
import numpy as np
ON = sys.argv[2] if len(sys.argv) > 2 else "persiston"  # the test reduction with the correction on
from astropy.io import fits
from apogee_drp import datamodel as dm
from apogee_drp.apred.cal import persisttrap as pt

R = "/home/group/davidnidever/apogee_tempest/persist/devtest/redux"
E = "exposures/apogee-n/60700"
model = pt.model_from_file(dm.read_files("PersistModel", f"{R}/{ON}/cal/apogee-n/persist/apPersistModel-b-60840.fits"))
hist = dm.read_files("Hist", f"{R}/{ON}/{E}/apHist-b-60700.fits", fields=("exposures",))
typ = {int(r["num"]): str(r["imagetyp"]).strip() for r in hist.exposures}
cov = np.zeros((2048, 2048), bool); cov[model.yy, model.xx] = True
# the strongly persistent pixels: total trap charge at saturation in the 30-300 s families
strong = np.zeros((2048, 2048), bool)
tot = model.N.sum(axis=0)[:3].sum(axis=0)
strong[model.yy[tot > np.percentile(tot, 75)], model.xx[tot > np.percentile(tot, 75)]] = True
edge = np.zeros((2048, 2048), bool); edge[8:-8, 8:-8] = True
print("| num | type | nread | removed, covered median (ADU/read) | removed, strong p90 | dark: strong − uncovered, off | on |")
print("|---|---|---|---|---|---|---|")
for num in [int(x) for x in open(sys.argv[1]).read().split()]:
    try:
        on = fits.getdata(f"{R}/{ON}/{E}/ap2D-b-{num:08d}.fits", 1)
        off = fits.getdata(f"{R}/persistoff/{E}/ap2D-b-{num:08d}.fits", 1)
        nread = fits.getheader(f"{R}/{ON}/{E}/ap2D-b-{num:08d}.fits", 0).get("NFRAMES")
    except FileNotFoundError:
        print(f"| {num} | missing |"); continue
    d = off - on
    row = f"| {num} | {typ.get(num, '?')} | {nread} | {np.nanmedian(d[cov & edge]):.3f} | {np.nanpercentile(d[strong & edge], 90):.3f} |"
    if typ.get(num) == "DARK":
        un = (~cov) & edge
        f = lambda im: np.nanmedian(im[strong & edge]) - np.nanmedian(im[un])
        row += f" {f(off):.3f} | {f(on):.3f} |"
    else:
        row += " | |"
    print(row)
