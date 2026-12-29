#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH --array=0-1
#SBATCH -o logs/ap3d_%a_%j.log
# Pipeline test, step 2: ap3d on nums.txt (chip b, 60700), correction on (task 0) and off (task 1).
# Restartable: process_exposures skips ap2D files that exist.
cd /home/group/davidnidever/apogee_tempest/persist/devtest; . ./env.sh
if [ $SLURM_ARRAY_TASK_ID -eq 0 ]; then $PY run3d.py persiston nums.txt 60840; else $PY run3d.py persistoff nums.txt; fi
