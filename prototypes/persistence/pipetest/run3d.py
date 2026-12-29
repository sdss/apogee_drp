"""Pipeline test, step 2: ap3d (process_exposures) on chip b exposures of 60700.

Usage: run3d.py APRED NUMSFILE [PERSISTMODELID]
With PERSISTMODELID the trap-model persistence correction is on (needs the
apTrapState files from makehist); without it, it is off.
"""
import sys
from apogee_drp.apred import ap3d
from apogee_drp.utils import apload

apred, numsfile = sys.argv[1], sys.argv[2]
pmid = int(sys.argv[3]) if len(sys.argv) > 3 else None
nums = [int(x) for x in open(numsfile).read().split()]
load = apload.ApLoad(apred=apred, telescope="apo25m")
recs = ap3d.process_exposures(nums, load=load, chips=("b",), detectorid=13390003,
                              darkid=39860002, bpmid=39860002, persistid=13400061,
                              persistmodelid=pmid, continue_on_error=True)
for r in recs:
    print(r.exposure, r.chip, r.status, f"{r.elapsed_seconds:.0f}s", r.error or "")
print("ALLDONE")
