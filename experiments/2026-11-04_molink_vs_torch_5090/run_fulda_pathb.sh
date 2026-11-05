#!/bin/bash
# compare.py --pathb on fulda (RTX 5090; prepared 2026-11-05, smoke-passed on 181 the same day, smoke_pathb_181/):
# path A + path B (native / TorchForce / MOLINK 2D tables) per-step overhead and table commit time, 10 rounds x 2000
# steps. Short (minutes), not resumable (rerun from scratch). Output runs/<stamp>_pathb/. Waits for the user's go.
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
D=experiments/2026-11-04_molink_vs_torch_5090
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src:tests
OUT=$D/runs/$(date +%Y%m%dT%H%M%S)_pathb; mkdir -p $OUT
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
python $D/compare.py --out $OUT --pathb > $OUT/console.log 2>&1 || echo "exit=$?" >> $OUT/env.txt
