#!/bin/bash
# compare.py on fulda (RTX 5090). Short (~ a few minutes), not resumable (rerun from scratch). Output runs/<stamp>/.
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859
D=experiments/2026-11-04_molink_vs_torch_5090
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENMM_KOKKOS_PLUGIN_DIR=$B/cuda/plugins PYTHONPATH=$B/cuda/python:src:tests
OUT=$D/runs/$(date +%Y%m%dT%H%M%S); mkdir -p $OUT
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
python $D/compare.py --out $OUT > $OUT/console.log 2>&1
echo "exit=$?" >> $OUT/env.txt
