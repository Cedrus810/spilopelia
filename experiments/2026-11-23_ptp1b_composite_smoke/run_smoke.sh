#!/bin/bash
# 181 (2080 Ti) smoke: PTP1B closed start, composite OPES(dwpd, rwpd) [pace 500] + OPES(spdfg) [pace 1000] + dwpd upper wall,
# MOLINK leg, 50,000 steps; per-step time from the log. Writes its own PID.
set -euo pipefail
D=/home/ruigengji/openmm-ES/experiments/2026-11-23_ptp1b_composite_smoke
echo "$$ $(hostname) $(date '+%F %T') run_smoke.sh" >> $D/pids.txt
cd $D
R=/home/ruigengji/openmm-ES; B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$R/build/molink PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
echo "=== start $(date '+%F %T')"
$P -m om_sampling.runtime.api composite_closed.yaml --outdir run --steps 50000
echo "=== done rc $? $(date '+%F %T')"
