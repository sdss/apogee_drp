"""Compare the restacked chip b darks with the original apDark-b-39860002.

off: same frames, no persistence removed -- should match the original (a check of the
stacking code); on: persistence removed from each frame.  For each, the excess of the
strongly persistent pixels over the uncovered ones by read.  Then, from ap3d on the
60700 darks reduced with the "on" dark and the correction (redux persistdk), the same
excess in the ap2D images, next to the earlier persiston/persistoff runs.
"""
import glob, os
import numpy as np
from astropy.io import fits
from apogee_drp import datamodel as dm
from apogee_drp.apred.cal import persisttrap as pt
D = "/home/group/davidnidever/apogee_tempest/persist/devtest"
R = f"{D}/redux"
model = pt.model_from_file(dm.read_files("PersistModel", f"{R}/persiston/cal/apogee-n/persist/apPersistModel-b-60840.fits"))
cov = np.zeros((2048, 2048), bool); cov[model.yy, model.xx] = True
tot = model.N.sum(axis=0)[:3].sum(axis=0); s = tot > np.percentile(tot, 75)
edge = np.zeros((2048, 2048), bool); edge[8:-8, 8:-8] = True
strong = np.zeros((2048, 2048), bool); strong[model.yy[s], model.xx[s]] = True
strong &= edge; un = (~cov) & edge
orig = fits.getdata(f"{R}/persiston/cal/apogee-n/dark/apDark-b-39860002.fits", 1)
cubes = {"original": orig}
for m in ("off", "on"):
    f = f"{D}/darks/apDark-b-39860002-{m}.fits"
    if os.path.exists(f):
        cubes[m] = fits.getdata(f, 1)
print("| apDark | " + " | ".join(f"read {j}" for j in (10, 30, 60, 99)) + " |")
print("|---|---|---|---|---|")
for name, c in cubes.items():
    ex = [np.nanmedian(c[j][strong] - c[1][strong]) - np.nanmedian(c[j][un] - c[1][un]) for j in (10, 30, 60, 99)]
    print(f"| {name} | " + " | ".join(f"{e:.2f}" for e in ex) + " |")
if "off" in cubes:
    d = cubes["off"] - orig
    print("off - original: median |diff| %.4f, p99 %.3f, max %.3f" % (
        np.nanmedian(np.abs(d)), np.nanpercentile(np.abs(d), 99), np.nanmax(np.abs(d))))
if "on" in cubes:
    d = (orig - cubes["on"])[60]
    print("persistence in the original apDark at read 60, strong pixels: median %.2f p90 %.2f; covered median %.2f" % (
        np.nanmedian(d[strong]), np.nanpercentile(d[strong], 90), np.nanmedian(d[cov & edge])))
E = "exposures/apogee-n/60700"
print("\n| dark | off (old dark, no corr.) | on (old dark) | new dark + corr. |")
print("|---|---|---|---|")
f = lambda im: np.nanmedian(im[strong]) - np.nanmedian(im[un])
for path in sorted(glob.glob(f"{R}/persistdk/{E}/ap2D-b-*.fits")):
    num = os.path.basename(path)[7:15]
    vals = []
    for red in ("persistoff", "persiston", "persistdk"):
        p = f"{R}/{red}/{E}/ap2D-b-{num}.fits"
        vals.append(f"{f(fits.getdata(p, 1)):.2f}" if os.path.exists(p) else "-")
    print(f"| {num} | " + " | ".join(vals) + " |")
