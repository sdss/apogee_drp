"""Does the trap model's slowest family (tau 3e4 s, slow idle drain) hold real charge
after six idle days?  Night 59548, the 30 darks of apDark 39860002.

Pixel sets (inside the 8-pixel edge): "slow" = the 1% of covered pixels with the most
predicted charge by read 99 in the first frame (from its apTrapState); "strong" = as in
darkframes.py (top 25% of the fast-family trap density); uncovered pixels are the zero.
For each frame and set: measured (read r - read 1) minus the uncovered pixels (trimmed
mean, central 80%), and the model's prediction for the same reads.

Usage: darkslow.py APRED NUM [NUM ...]
"""
import sys
import numpy as np
from scipy.stats import trim_mean
from apogee_drp import datamodel as dm
from apogee_drp.apred import ap3d
from apogee_drp.apred.cal import persisttrap as pt
from apogee_drp.utils.apload import ApLoad

load = ApLoad(apred=sys.argv[1], telescope="apo25m")
READS = (30, 99)
model = pt.model_from_file(dm.read_files("PersistModel", load.filename("PersistModel", mjd=60840, chip="b")))
inside = (model.yy >= 8) & (model.yy < 2040) & (model.xx >= 8) & (model.xx < 2040)
cov = np.zeros((2048, 2048), bool); cov[model.yy, model.xx] = True
edge = np.zeros((2048, 2048), bool); edge[8:-8, 8:-8] = True
un = (~cov) & edge
tot = model.N.sum(axis=0)[:3].sum(axis=0)
sets = {"strong": np.flatnonzero(inside & (tot > np.percentile(tot, 75)))}
A0 = np.asarray(dm.read_files("TrapState", load.filename("TrapState", num=39860002, chip="b")).amplitudes)
P0 = pt.read_model(A0, model, 100, pt.READTIME)
c0 = P0[99] - P0[1]
sets["slow"] = np.flatnonzero(inside & (c0 >= np.percentile(c0[inside], 99)))
tm = lambda v: trim_mean(v, 0.1)
for num in [int(x) for x in sys.argv[2:]]:
    cube, header = ap3d.load_raw_ramp(load.filename("R", num=num, chip="b"))
    ramp = ap3d.reference_correct(cube, header, indiv=3, float_cube=True)[0]
    del cube
    A = np.asarray(dm.read_files("TrapState", load.filename("TrapState", num=num, chip="b")).amplitudes)
    P = pt.read_model(A, model, ramp.shape[0], pt.READTIME)
    out = [str(num), header.get("DATE-OBS")[11:16]]
    for name, idx in sets.items():
        yy, xx = model.yy[idx], model.xx[idx]
        for r in READS:
            zero = tm((ramp[r] - ramp[1])[un])
            out.append(f"{name}{r} {tm(ramp[r][yy, xx] - ramp[1][yy, xx]) - zero:6.2f}/{np.mean(P[r, idx] - P[1, idx]):6.2f}")
    print("  ".join(out), flush=True)
    del ramp
