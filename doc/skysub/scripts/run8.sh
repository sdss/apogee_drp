#!/bin/bash
#SBATCH --account=sdss-np --partition=sdss-np --qos=sdss-np
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --time=4:00:00 --mem=96G
#SBATCH --job-name=skymix2 --output=/scratch/general/nfs1/u0914350/skysub/runs/run8_%j.out
source /scratch/general/nfs1/u0914350/skysub/env.sh
export PYTHONPATH=/scratch/general/nfs1/u0914350/skysub/code2/python:$PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /scratch/general/nfs1/u0914350/skysub
A=$SDSSCORE_DIR/apo/summary_files; L=$SDSSCORE_DIR/lco/summary_files
r() { n=$1; shift; python mixfit.py $n "$@" > runs/mix/$n.log 2>&1 & }
r gc_lco_l355   apogee-s 60774 52120053 49060033 $L/10013XXX/100136XX/confSummary-10013634.par
r gc_lco_l360   apogee-s 60823 52610077 49060033 $L/10014XXX/100148XX/confSummary-10014816.par
r gc_lco_l355b  apogee-s 60803 52410059 49060033 $L/10014XXX/100143XX/confSummary-10014376.par
r gc_lco_l12moon apogee-s 60807 52450044 49060033 $L/10014XXX/100144XX/confSummary-10014467.par
r gc_lco_l331   apogee-s 60409 48470050 49060033 $L/10007XXX/100072XX/confSummary-10007283.par
r gc_apo_l18    apogee-n 61178 56160043 53780015 $A/026XXX/0265XX/confSummary-26572.par
r gc_apo_l20    apogee-n 60802 52400042 53780015 $A/020XXX/0207XX/confSummary-20775.par
r gc_apo_l27    apogee-n 61213 56510050 53780015 $A/027XXX/0270XX/confSummary-27024.par
wait
