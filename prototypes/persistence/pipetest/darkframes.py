"""Persistence in the frames of apDark 39860002 (night 59548, 30 x 100-read darks)?

For each frame: (read r - read 1) in the strongly persistent pixels minus the uncovered
pixels (median), measured from the raw ramp, and the same for the trap model's prediction
from the frame's apTrapState (makehist chain 59536-59541, 59548).  If the measured excess
fades through the 9 hours of darks like the prediction, it is persistence; if it stays
the same, it is extra dark current in those pixels.

Usage: darkframes.py APRED NUM [NUM ...]   (prints one table row per frame)
"""
import sys
import numpy as np
from apogee_drp import datamodel as dm
from apogee_drp.apred import ap3d
from apogee_drp.apred.cal import persisttrap as pt
from apogee_drp.utils.apload import ApLoad

load = ApLoad(apred=sys.argv[1], telescope="apo25m")
READS = (10, 30, 60, 99)  # cube index (ramp zero at index 1, as in mkdark)
pmfile = load.filename("PersistModel", mjd=60840, chip="b")
model = pt.model_from_file(dm.read_files("PersistModel", pmfile))
cov = np.zeros((2048, 2048), bool); cov[model.yy, model.xx] = True
tot = model.N.sum(axis=0)[:3].sum(axis=0); s = tot > np.percentile(tot, 75)
edge = np.zeros((2048, 2048), bool); edge[8:-8, 8:-8] = True
strong = np.zeros((2048, 2048), bool); strong[model.yy[s], model.xx[s]] = True
strong &= edge; un = (~cov) & edge
sidx = np.flatnonzero(strong[model.yy, model.xx])
for num in [int(x) for x in sys.argv[2:]]:
    raw = load.filename("R", num=num, chip="b")
    cube, header = ap3d.load_raw_ramp(raw)
    ramp = ap3d.reference_correct(cube, header, indiv=3, float_cube=True)[0]
    del cube
    nread = ramp.shape[0]
    meas = [np.nanmedian(ramp[r][strong] - ramp[1][strong]) - np.nanmedian(ramp[r][un] - ramp[1][un])
            for r in READS if r < nread]
    st = dm.read_files("TrapState", load.filename("TrapState", num=num, chip="b"))
    P = pt.read_model(np.asarray(st.amplitudes, np.float32), model, nread, pt.READTIME)
    pred = [np.median(P[r, sidx] - P[1, sidx]) for r in READS if r < nread]
    print(num, header.get("DATE-OBS"), nread, " ".join(f"{m:7.2f}" for m in meas), "|",
          " ".join(f"{p:7.2f}" for p in pred), flush=True)
    del ramp
