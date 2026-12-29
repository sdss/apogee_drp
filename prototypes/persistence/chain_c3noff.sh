#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 72:00:00
#SBATCH -o logs/chain_c3noff_%x_%j.log
# chain_c3 WITHOUT the per-pixel offset (2026-12-28: on chip b the offset was degenerate with the slow tail), idle rate $2. Old chip c (APOGEE-1): refit the trap model with the routine afternoon sequences in the fit.
# The first model was fit only on 5 special persistence-test nights and over-predicts a lone
# quartz flat by ~35%.  Fit nights now: those 5 + 6 single-quartz + 2 three-quartz routine
# nights (time/fit_c3.txt).  Variant $1.  Steps, each skipped if its output exists:
#   1. theta search on every 1000th HIGH pixel -> results/psearch_c3noff_i$2/theta_$1.json
#   2. per-pixel N_k on all HIGH pixels in rows 1280-2048 -> results/pix3noff_c_$1_i$2
#   3. night amplitudes on all 46 nights (5 test + 41 routine) -> results/time3noff_c_$1_i$2
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
cd /home/group/davidnidever/apogee_tempest/persist
PY=/home/group/davidnidever/doppler_validation/env/bin/python
P=cal/apPersist-c-04680019.fits
fit=(); for n in $(cat time/fit_c3.txt); do fit+=(--fit "out2/$n/apR-c-*_inc.npz"); done
mkdir -p results/psearch_c3noff_i$2
[ -s results/psearch_c3noff_i$2/theta_$1.json ] || $PY persist_pixfit.py "${fit[@]}" --search $1 \
  --persist $P --no-offset --idle $2 --pixstride 1000 --chunk 100000 --out results/psearch_c3noff_i$2 || exit 1
pred=(); for n in 55815 55834 56030 56041; do pred+=(--predict "out2/$n/apR-c-*_inc.npz"); done
[ -s results/pix3noff_c_$1_i$2/summary.json ] || $PY persist_pixfit.py "${fit[@]}" "${pred[@]}" \
  --theta results/psearch_c3noff_i$2/theta_$1.json --variant $1 --persist $P --no-offset --idle $2 --out results/pix3noff_c_$1_i$2 || exit 1
nights=(); for n in 55802 55815 55834 56030 56037 56038 56039 56040 56041 $(cat time/nights_time.txt); do nights+=(--night "out2/$n/apR-c-*_inc.npz"); done
[ -s results/time3noff_c_$1_i$2/time.json ] || $PY persist_time.py "${nights[@]}" --N results/pix3noff_c_$1_i$2/N_pixel.fits \
  --theta results/psearch_c3noff_i$2/theta_$1.json --variant $1 --persist $P --idle $2 --out results/time3noff_c_$1_i$2 || exit 1
echo ALLDONE
