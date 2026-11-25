#!/bin/bash
# 183 (2080 Ti): tests/opes/test_opes_multiwalker_runner.py (2 ala2 walker processes, CUDA mixed). Writes its own PID.
set -euo pipefail
D=/home/ruigengji/openmm-ES/experiments/2026-11-23_opes_multiwalker
echo "$$ $(hostname) $(date '+%F %T') run_runner_test.sh" >> $D/pids.txt
cd /home/ruigengji/openmm-ES
export PYTHONPATH=src:/home/ruigengji/molink OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
echo "=== start $(date '+%F %T')"
$P -m pytest tests/opes/test_opes_multiwalker_runner.py -s -p no:cacheprovider -q
echo "=== done rc $? $(date '+%F %T')"
