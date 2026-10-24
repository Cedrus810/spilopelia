#!/bin/bash
# Regression + new backpressure tests on 180 (2080 Ti), 2026-10-18. Run from the project root.
set -eo pipefail
cd /home/ruigengji/openmm-ES
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src
E=experiments/2026-10-17_phase3_backpressure
date; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
for t in tests/sidecar tests/metad/test_metad_runner.py tests/metad/test_metad_multiwalker.py; do
  n=$(basename "$t" .py)
  echo "== $t $(date +%T)"
  python -m pytest "$t" -s -p no:cacheprovider > "$E/test_${n}_180.log" 2>&1 && echo "rc=0" || echo "rc=$?"
  tail -1 "$E/test_${n}_180.log"
done
date
ls /dev/shm | grep om_es || echo "shm clean"
