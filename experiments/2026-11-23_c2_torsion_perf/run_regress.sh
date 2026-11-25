#!/bin/bash
# 181: tests/molink (default path, all files) with the 0.8.16 candidate (build_v4). Writes its own PID.
set -uo pipefail
E=/home/ruigengji/openmm-ES/experiments/2026-11-23_c2_torsion_perf
echo "$$ $(hostname) $(date '+%F %T') run_regress.sh" >> $E/pids.txt
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$E/build_v4 PYTHONPATH=$B/python:src:/home/ruigengji/molink
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
echo "=== start $(date '+%F %T')"
$P -m pytest tests/molink -p no:cacheprovider -q
echo "=== done rc $? $(date '+%F %T')"
