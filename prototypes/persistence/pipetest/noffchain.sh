#!/bin/bash
# The chip b trap model refit without the per-pixel offset (pix_b_full_noff), through the
# pipeline (test reduction redux/persistnoff), on Tempest:
# 1. build apPersistModel-b-60840 (models_noff/) and check it against the prototype;
# 2. makehist 60700, and 59536-59541 + 59548;
# 3. the dark tests: dk60700.py, dkpair.py (60700), darkslow.py (59548, every 3rd frame);
# 4. ap3d on nums.txt and compare with persistoff.
# Usage: noffchain.sh AFTERJOB
cd /home/group/davidnidever/apogee_tempest/persist/devtest
P=/home/group/davidnidever/apogee_tempest/persist
S="-A group-davidnidever -p unsafe --requeue --parsable"
M=$P/models_noff/cal/apogee-n/persist/apPersistModel-b-60840.fits
# test reduction: persiston's cals, but this model
R=redux/persistnoff/cal/apogee-n; mkdir -p $R/dark $R/bpm $R/detector $R/persist $P/models_noff/cal/apogee-n/persist
for d in dark bpm detector; do for f in redux/persiston/cal/apogee-n/$d/*; do ln -sfn $(readlink -f $f) $R/$d/$(basename $f); done; done
ln -sfn $(readlink -f redux/persiston/cal/apogee-n/persist/apPersist-b-13400061.fits) $R/persist/apPersist-b-13400061.fits
ln -sfn $M $R/persist/apPersistModel-b-60840.fits
j1=$(sbatch $S ${1:+--dependency=afterok:$1} -J noffmodel -c 2 --mem=24G -t 2:00:00 -o logs/noffmodel_%j.log --wrap "
export PYTHONNOUSERSITE=1 PYTHONPATH=$P/code/tmpkg; cd $P; PY=/home/group/davidnidever/doppler_validation/env/bin/python
Ns=(); for i in \$(seq 0 15); do Ns+=(--N results/pix_b_full_noff/band_\$i/N_pixel.fits:\$((i*128))); done
[ -s $M ] || \$PY code/tmpkg/persist_tomodel.py \"\${Ns[@]}\" --theta results/psearch_bf/theta_two.json --variant two --idle 0.1 --chip b --mjdstart 56861 --mjdend 99999 --source pix_b_full_noff --out $M || exit 1
\$PY persist_modelcheck.py --model $M --N results/pix_b_full_noff/band_9/N_pixel.fits:1152 --rows 1152,1280 --theta results/psearch_bf/theta_two.json --variant two --idle 0.1 --cmmask cal/apNormal-b-sdss5.fits --persist cal/apPersist-b-13400061.fits --stride 50 --night 'out5/60700/apR-b-*_inc.npz' || exit 1
echo ALLDONE")
H='. ./env.sh; /usr/bin/time -v $PY drp_branch/bin/makehist'
O='--apred persistnoff --telescope apo25m --persistmodel 60840 --darkid 39860002 --chips b -v; rc=$?; echo EXIT $rc; exit $rc'
j2=$(sbatch $S --dependency=afterok:$j1 -J noffh60700 -c 4 --mem=48G -t 4:00:00 -o logs/noffh60700_%j.log --wrap "$H 60700 $O")
j3=$(sbatch $S --dependency=afterok:$j1 -J noffh59548 -c 4 --mem=48G -t 4:00:00 -o logs/noffh59548_%j.log --wrap "$H 59536 59537 59538 59539 59540 59541 59548 $O")
j4=$(sbatch $S --dependency=afterok:$j2 -J noffdk -c 2 --mem=32G -t 3:00:00 -o logs/noffdk_%j.log --wrap '. ./env.sh; $PY dk60700.py persistnoff 51380008 51380077 51380078 51380079 51380087 51380091; $PY dkpair.py persistnoff 51380077 51380079 51380008 51380077')
j5=$(sbatch $S --dependency=afterok:$j3 -J noffslow -c 2 --mem=24G -t 3:00:00 -o logs/noffslow_%j.log --wrap '. ./env.sh; $PY darkslow.py persistnoff $(seq 39860002 3 39860031)')
j6=$(sbatch $S --dependency=afterok:$j2 -J noffap3d -c 4 --mem=48G -t 6:00:00 -o logs/noffap3d_%j.log --wrap '. ./env.sh; $PY run3d.py persistnoff nums.txt 60840; $PY compare.py nums.txt persistnoff > compare_noff.md; cat compare_noff.md')
echo $j1 $j2 $j3 $j4 $j5 $j6
