#!/bin/bash
# 183 (2080 Ti): tests/molink/test_molink_composite.py (composite on the MOLINK leg + Job on both backends). Writes its PID.
set -euo pipefail
D=/home/ruigengji/openmm-ES/experiments/2026-11-23_opes_multiwalker
echo "$$ $(hostname) $(date '+%F %T') run_molink_composite_job.sh" >> $D/pids.txt
cd /home/ruigengji/openmm-ES
R=/home/ruigengji/openmm-ES; B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$R/build/molink PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
echo "=== start $(date '+%F %T')"
$P -m pytest tests/molink/test_molink_composite.py -k job -s -p no:cacheprovider -q
echo "=== done rc $? $(date '+%F %T')"
