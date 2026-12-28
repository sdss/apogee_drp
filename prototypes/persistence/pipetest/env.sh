# Environment for the persistence pipeline test (branch code, test reductions under devtest/redux).
D=/home/group/davidnidever/apogee_tempest/persist/devtest
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export PYTHONPATH=$D/stubs:$D/drp_branch/python
export SAS_BASE_DIR=$D/sas APOGEE_REDUX=$D/redux APOGEE_DATA_N=$D/data APOGEE_DRP_DIR=$D/drp_branch
export APOGEE_LOCALDIR=$D/local
PY=/home/group/davidnidever/apogee_tempest/persist/env/bin/python
