#!/usr/bin/env bash
# design_readout O1: Steinhardt / LOCAL_Q PLUMED comparisons on 183 (plumed4dev runs there since lapack, 2026-11-20), NFS openmm_dev.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_readout
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
export PYTHONPATH=src:/home/ruigengji/molink OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 LD_LIBRARY_PATH=$PWD/plumed4dev/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
for f in tests/plumed_driver/test_steinhardt_plumed.py tests/plumed_driver/test_local_q_plumed.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$E/test_out_183_$n python -m pytest $f -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/183_$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/183_$n.log)"
done
echo ALL_DONE
