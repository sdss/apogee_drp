#!/bin/bash
#SBATCH --account=sdss-np --partition=sdss-np --qos=sdss-np
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --time=6:00:00 --mem=96G
#SBATCH --job-name=skymix --output=/scratch/general/nfs1/u0914350/skysub/runs/run7_%j.out
source /scratch/general/nfs1/u0914350/skysub/env.sh
export PYTHONPATH=/scratch/general/nfs1/u0914350/skysub/code2/python:$PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/general/nfs1/u0914350/skysub
mkdir -p runs/mix
A=$SDSSCORE_DIR/apo/summary_files; L=$SDSSCORE_DIR/lco/summary_files
r() { n=$1; shift; python mixfit.py $n "$@" > runs/mix/$n.log 2>&1 & }
r moon_apo1 apogee-n 61370 58080054 53780015 $A/028XXX/0285XX/confSummary-28549.par
r moon_apo2 apogee-n 61369 58070028 53780015 $A/028XXX/0285XX/confSummary-28509.par
r moon_lco  apogee-s 61369 58070045 49060033 $L/10024XXX/100242XX/confSummary-10024244.par
r mid_12712 apogee-n 60342 47800013 53780015 $A/012XXX/0127XX/confSummary-12712.par
r mid_10798 apogee-n 60219 46570013 53780015 $A/010XXX/0107XX/confSummary-10798.par
r dark_apo  apogee-n 61381 58190030 53780015 allsky
r dark_lco  apogee-s 61376 58140029 49060033 allsky
r inj_sun2500 apogee-n 61381 58190030 53780015 allsky sun 2500
r inj_mg500   apogee-n 61381 58190030 53780015 allsky mgiant 500
wait
