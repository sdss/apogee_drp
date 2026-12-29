"""Does the apDark (39860002) carry persistence in the trap-model pixels?

Compare the apDark's last-read level (and the per-read slope) in the strongly persistent pixels
with the uncovered pixels, and print the ap2D flux units.
"""
import numpy as np
from astropy.io import fits
from apogee_drp import datamodel as dm
from apogee_drp.apred.cal import persisttrap as pt
R = "/home/group/davidnidever/apogee_tempest/persist/devtest/redux/persiston"
model = pt.model_from_file(dm.read_files("PersistModel", f"{R}/cal/apogee-n/persist/apPersistModel-b-60840.fits"))
cov = np.zeros((2048, 2048), bool); cov[model.yy, model.xx] = True
tot = model.N.sum(axis=0)[:3].sum(axis=0); s = tot > np.percentile(tot, 75)
strong = np.zeros((2048, 2048), bool); strong[model.yy[s], model.xx[s]] = True
edge = np.zeros((2048, 2048), bool); edge[8:-8, 8:-8] = True
un = (~cov) & edge; strong &= edge
d = fits.open(f"{R}/cal/apogee-n/dark/apDark-b-39860002.fits")
d.info()
cube = d[1].data
print("apDark shape", cube.shape, d[1].header.get("BUNIT"))
for j in (1, 10, 30, 59):
    if j < cube.shape[0]:
        im = cube[j] - cube[0]
        print(f"read {j}: strong - uncovered = {np.nanmedian(im[strong]) - np.nanmedian(im[un]):.2f}")
h = fits.getheader(f"{R}/exposures/apogee-n/60700/ap2D-b-51380077.fits", 1)
print("ap2D HDU1 BUNIT", h.get("BUNIT"), h.get("EXTNAME"))
