#!/bin/bash
# breakdown.py on 181 (2080 Ti). Minutes, rerun from scratch. Output smoke_181/.
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
D=experiments/2026-11-05_molink_table_commit
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src:tests
OUT=$D/${1:-smoke_181}; mkdir -p $OUT
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
python $D/breakdown.py --out $OUT > $OUT/console.log 2>&1
