"""Night 60700 darks: measured persistence against the trap model's prediction.

For each dark: the raw ramp (reference-corrected) minus apDark-b-39860002, last read minus
read 1 (index 1), relative to the uncovered pixels (trimmed mean, central 80%); and the
model's prediction from the dark's apTrapState for the same reads.  Covered pixels are
binned by predicted charge (deciles over all darks' covered pixels inside the edge).
measured = a + b * predicted per dark: b ~ 1 with a < 0 means the model is right and the
dark floor of these pixels has changed since the apDark (2021); b < 1 means the model
over-predicts.

Usage: dk60700.py APRED NUM [NUM ...]
"""
import sys
import numpy as np
from scipy.stats import trim_mean
from astropy.io import fits
from apogee_drp import datamodel as dm
from apogee_drp.apred import ap3d
from apogee_drp.apred.cal import persisttrap as pt
from apogee_drp.utils.apload import ApLoad

load = ApLoad(apred=sys.argv[1], telescope="apo25m")
model = pt.model_from_file(dm.read_files("PersistModel", load.filename("PersistModel", mjd=60840, chip="b")))
inside = (model.yy >= 8) & (model.yy < 2040) & (model.xx >= 8) & (model.xx < 2040)
cov = np.zeros((2048, 2048), bool); cov[model.yy, model.xx] = True
edge = np.zeros((2048, 2048), bool); edge[8:-8, 8:-8] = True
un = (~cov) & edge
dark = fits.getdata(load.filename("Dark", num=39860002, chip="b"), 1)
tm = lambda v: trim_mean(v, 0.1)
for num in [int(x) for x in sys.argv[2:]]:
    try:
        cube, header = ap3d.load_raw_ramp(load.filename("R", num=num, chip="b"))
    except Exception as e:
        print(num, "unreadable", e); continue
    ramp = ap3d.reference_correct(cube, header, indiv=3, float_cube=True)[0]
    del cube
    n = ramp.shape[0]; last = n - 1
    d = (ramp[last] - ramp[1]) - (dark[last] - dark[1])
    del ramp
    zero = tm(d[un])
    A = np.asarray(dm.read_files("TrapState", load.filename("TrapState", num=num, chip="b")).amplitudes)
    P = pt.read_model(A, model, n, pt.READTIME)
    pred = (P[last] - P[1])[inside]
    meas = d[model.yy[inside], model.xx[inside]] - zero
    edges = np.unique(np.percentile(pred, np.arange(0, 101, 10)))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (pred >= lo) & (pred <= hi)
        rows.append((np.mean(pred[s]), tm(meas[s])))
    rows = np.array(rows).reshape(-1, 2)
    if len(rows) < 2:  # no predicted persistence (e.g. the first exposure of the night)
        print(f"{num} {header.get('IMAGETYP','?'):>5} nread {n:3d} | uncovered-zero {zero:7.2f} | "
              f"prediction ~0 (max {pred.max():.2f}); covered - uncovered {tm(meas):.2f}", flush=True)
        continue
    b, a = np.polyfit(rows[:, 0], rows[:, 1], 1)
    print(f"{num} {header.get('IMAGETYP','?'):>5} nread {n:3d} | uncovered-zero {zero:7.2f} | "
          f"bins (pred/meas): " + " ".join(f"{p:.1f}/{m:.1f}" for p, m in rows) +
          f" | fit meas = {a:.2f} + {b:.2f} pred", flush=True)
