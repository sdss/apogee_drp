#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o logs/hist_%j.log
# Pipeline test, step 1: makehist on 60700 (chip b) in the persiston test reduction.
# Skipped if the apHist exists (makehist's own check).
cd /home/group/davidnidever/apogee_tempest/persist/devtest; . ./env.sh
/usr/bin/time -v $PY drp_branch/bin/makehist 60700 --apred persiston --telescope apo25m -v
echo EXIT $?
