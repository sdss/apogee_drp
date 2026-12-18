#!/bin/bash
#SBATCH --account=sdss-np --partition=sdss-np --qos=sdss-np
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --time=10:00:00 --mem=96G
#SBATCH --job-name=skycont --output=/scratch/general/nfs1/u0914350/skysub/runs/run6_%j.out
source /scratch/general/nfs1/u0914350/skysub/env.sh
export PYTHONPATH=/scratch/general/nfs1/u0914350/skysub/code2/python:$PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LL=data+/scratch/general/nfs1/u0914350/skysub/code2/data/skylines/airglow.txt
M="production empirical_row10_all emp10_resampcorr emp10_lsfcorr hyb_tmpl hyb_tmpl_resamp"
APOCS=$SDSSCORE_DIR/apo/summary_files/028XXX/0287XX
LCOCS=$SDSSCORE_DIR/lco/summary_files/10024XXX/100243XX
C1=$SDSSCORE_DIR/apo/summary_files/012XXX/0127XX/confSummary-12712.par
O=runs/cont
mkdir -p $O
for INJ in none sun:2500 mgiant:500 mgiant:2500; do
  if [ $INJ = none ]; then IA=""; else IA="--inject-continuum ${INJ%:*} ${INJ#*:}"; fi
  T=${INJ/:/_}
  python -m apogee_drp.apred.visit.skyeval apogee-n 61381 58190030 --lsfid 53780015 --confsummary $APOCS/confSummary-28747.par --real $(ls $APOCS/confSummary-287[0-4]*.par) --nreal 3 --random --max-targets 100 --methods $M --linelist $LL $IA --output $O/apo_$T > $O/apo_$T.log 2>&1 &
  python -m apogee_drp.apred.visit.skyeval apogee-s 61376 58140029 --lsfid 49060033 --confsummary $LCOCS/confSummary-10024384.par --real $(ls $LCOCS/confSummary-100243[0-7]*.par) --nreal 3 --random --max-targets 100 --methods $M --linelist $LL $IA --output $O/lco_$T > $O/lco_$T.log 2>&1 &
  python -m apogee_drp.apred.visit.skyeval apogee-n 60342 47800013 --lsfid 53780015 --confsummary $C1 --sky-and-unassigned --real $C1 --nreal 1 --random 35 --nrandom 2 --methods $M --linelist $LL $IA --output $O/mid_$T > $O/mid_$T.log 2>&1 &
done
wait
