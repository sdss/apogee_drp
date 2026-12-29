#!/bin/bash
# Persistence-free dark test (chip b, apDark 39860002 from night 59548), on Tempest.
# 1. makehist 59536-59541, 59548 (persiston); 2. per-frame check; 3. stack on/off;
# 4. ap3d on the 60700 darks with the "on" dark (persistdk); 5. compare.
# Each step is restartable (skips outputs that exist).
cd /home/group/davidnidever/apogee_tempest/persist/devtest
S="-A group-davidnidever -p unsafe --requeue --parsable"
# Usage: dkchain.sh [AFTERJOB] [NIGHTS]  (NIGHTS default: the whole chain)
dep=${1:+--dependency=afterok:$1}
NIGHTS=${2:-"59536 59537 59538 59539 59540 59541 59548"}
j1=$(sbatch $S $dep -J dkhist -c 4 --mem=48G -t 6:00:00 -o logs/dkhist_%j.log --wrap '. ./env.sh; /usr/bin/time -v $PY drp_branch/bin/makehist '"$NIGHTS"' --apred persiston --telescope apo25m --persistmodel 60840 --darkid 39860002 --chips b -v; rc=$?; echo EXIT $rc; exit $rc')
j2=$(sbatch $S --dependency=afterok:$j1 -J dkframes -c 2 --mem=24G -t 4:00:00 --array=0-2 -o logs/dkframes_%a_%j.log --wrap '. ./env.sh; n0=$((39860002+SLURM_ARRAY_TASK_ID*10)); $PY darkframes.py persiston $(seq $n0 $((n0+9))); rc=$?; echo EXIT $rc; exit $rc')
j3=$(sbatch $S --dependency=afterok:$j1 -J dkstack -c 4 --mem=40G -t 8:00:00 --array=${STACKS:-0-1} -o logs/dkstack_%a_%j.log --wrap '. ./env.sh; m=$([ $SLURM_ARRAY_TASK_ID = 0 ] && echo on || echo off); f=darks/apDark-b-39860002-$m.fits; mkdir -p darks local/stack; [ -e $f ] || /usr/bin/time -v $PY stackdark.py persiston $m $f local/stack; rc=$?; echo EXIT $rc; exit $rc')
j4=$(sbatch $S --dependency=afterok:$j3 -J dkap3d -c 4 --mem=48G -t 6:00:00 -o logs/dkap3d_%j.log --wrap '. ./env.sh; $PY run3d.py persistdk numsdk.txt 60840; $PY dkcompare.py > dkcompare.txt; rc=$?; echo EXIT $rc; exit $rc')
echo $j1 $j2 $j3 $j4
