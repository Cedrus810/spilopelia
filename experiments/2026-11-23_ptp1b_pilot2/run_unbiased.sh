#!/bin/bash
# PLAN.md step 0: unbiased 2 ns from each equilibrated start, serially on one GPU (183). Re-running resumes.
set -euo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
cd /home/ruigengji/openmm-ES/experiments/2026-11-23_ptp1b_pilot2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
for s in closed open; do
  echo "=== $s start $(date '+%F %T')"
  $P -u unbiased.py $s 1 1000000
  echo "=== $s done $(date '+%F %T')"
done
