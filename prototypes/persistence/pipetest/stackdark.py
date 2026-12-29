"""Chip b superdark from the 39860002 frames, with (on) or without (off) the trap-model
persistence removed from each frame: the same code as build_dark (dark._trap_inputs,
dark._load_ramps, dark.combine_dark_ramps), for one chip only.

Usage: stackdark.py APRED on|off OUTFILE
"""
import sys, tempfile, shutil
import numpy as np
from apogee_drp import datamodel as dm
from apogee_drp.datamodel.calibration import DarkCal
from apogee_drp.apred.cal import dark
from apogee_drp.utils.apload import ApLoad

apred, mode, out = sys.argv[1:4]
load = ApLoad(apred=apred, telescope="apo25m")
images = np.arange(39860002, 39860032)
traps = dark._trap_inputs(load, images, "b", 60840) if mode == "on" else None
print("frames", len(images), "traps", None if traps is None else len(traps), flush=True)
work = tempfile.mkdtemp(prefix="stack-", dir=sys.argv[4] if len(sys.argv) > 4 else None)
try:
    ramps, header, masks = dark._load_ramps(load, images, "b", work, verbose=True,
                                            nproc=4, traps=traps)
    d, chi2, mask, rate, stats = dark.combine_dark_ramps(ramps, read_masks=masks)
    dark._close_memmap(ramps)
finally:
    shutil.rmtree(work, ignore_errors=True)
header["PERSMOD"] = (60840 if traps is not None else -1, "apPersistModel removed (-1 none)")
dm.write_files(DarkCal(dark=d, chisq=chi2, mask=mask, header=header), "Dark", out)
print(stats)
