#!/bin/bash
# smoke on 183 (2080 Ti): replay.py from B_closed_s1 checkpoint 6150000, 2,000 logged steps; per-step time from the log.
set -euo pipefail
cd /home/ruigengji/openmm-ES/experiments/2026-11-23_ptp1b_pilot2
R=/home/ruigengji/openmm-ES; B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$R/build/molink PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
N=$R/experiments/2026-11-23_ptp1b_nan
echo "=== start $(date '+%F %T')"
$P $N/replay.py opes/B_closed_s1.yaml --outdir $N/smoke/B_closed_s1 --steps 6152000
echo "=== done $(date '+%F %T')"
