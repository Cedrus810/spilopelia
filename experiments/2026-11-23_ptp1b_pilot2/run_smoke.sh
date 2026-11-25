#!/bin/bash
# PLAN.md step 1 smoke on 183 (2080 Ti): A and B with the wall, 100,000 steps each, serially; single-step time from the log.
set -euo pipefail
cd /home/ruigengji/openmm-ES/experiments/2026-11-23_ptp1b_pilot2
R=/home/ruigengji/openmm-ES; B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$R/build/molink PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
for g in A B; do
  echo "=== $g start $(date '+%F %T')"
  $P -m om_sampling.runtime.api smoke/$g.yaml --outdir smoke/$g --steps 100000 >> smoke/$g.log 2>&1
  echo "=== $g done $(date '+%F %T')"
done
