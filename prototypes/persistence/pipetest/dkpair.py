"""Night 60700: persistence decay between two darks of the same length, against the model.

(dark A - dark B), last read minus read 1, relative to the uncovered pixels: the dark
current and any change of it since the apDark cancel, so this does not depend on the
apDark or a per-pixel offset.  Covered pixels binned by the predicted difference
(deciles); measured = a + b * predicted.

Usage: dkpair.py APRED A B [A B ...]
"""
import sys
import numpy as np
from scipy.stats import trim_mean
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
tm = lambda v: trim_mean(v, 0.1)


def one(num):
    cube, header = ap3d.load_raw_ramp(load.filename("R", num=num, chip="b"))
    ramp = ap3d.reference_correct(cube, header, indiv=3, float_cube=True)[0]
    n = ramp.shape[0]
    d = ramp[n - 1] - ramp[1]
    A = np.asarray(dm.read_files("TrapState", load.filename("TrapState", num=num, chip="b")).amplitudes)
    P = pt.read_model(A, model, n, pt.READTIME)
    return d, P[n - 1] - P[1], n


nums = [int(x) for x in sys.argv[2:]]
cache = {}
for a, b in zip(nums[::2], nums[1::2]):
    for x in (a, b):
        if x not in cache:
            cache[x] = one(x)
    (da, pa, na), (db, pb, nb) = cache[a], cache[b]
    assert na == nb, (a, b, na, nb)
    d = da - db
    meas = d[model.yy[inside], model.xx[inside]] - tm(d[un])
    pred = (pa - pb)[inside]
    edges = np.unique(np.percentile(pred, np.arange(0, 101, 10)))
    rows = np.array([(np.mean(pred[s]), tm(meas[s])) for s in
                     [(pred >= lo) & (pred <= hi) for lo, hi in zip(edges[:-1], edges[1:])]]).reshape(-1, 2)
    hi = pred >= np.percentile(pred, 99)
    k, c = np.polyfit(rows[:, 0], rows[:, 1], 1) if len(rows) > 1 else (np.nan, np.nan)
    print(f"{a} - {b} ({na} reads) | bins (pred/meas): " + " ".join(f"{p:.1f}/{m:.1f}" for p, m in rows) +
          f" | top 1%: {np.mean(pred[hi]):.1f}/{tm(meas[hi]):.1f} | fit meas = {c:.2f} + {k:.2f} pred", flush=True)
