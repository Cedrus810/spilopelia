#!/bin/bash
# compare.py --plumed on fulda (RTX 5090; user 2026-11-04 "然后可以加 openmm-plumed 的水平吧"): one full run per PLUMED
# thread count (1, 8; fulda has 24 physical cores). Short, not resumable. Output runs/<stamp>_plumed_t<T>/.
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859
P=experiments/2026-10-30_openmm_plumed
D=experiments/2026-11-04_molink_vs_torch_5090
export OPENMM_KOKKOS_PLUGIN_DIR=$B/cuda/plugins PYTHONPATH=$B/cuda/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
for T in 1 8; do
  export PLUMED_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
  OUT=$D/runs/$(date +%Y%m%dT%H%M%S)_plumed_t$T; mkdir -p $OUT
  { date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
  python $D/compare.py --out $OUT --plumed > $OUT/console.log 2>&1 || echo "exit=$?" >> $OUT/env.txt
done
