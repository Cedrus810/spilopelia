#!/bin/bash
# fulda (RTX 5090), 2026-11-06 (user: "fulda 空的 你 看看 fulda 上对比我们的和openmm-plumed 性能差别"). One GPU, in order:
#  1. compare.py --pathb --plumed --plumed-metad, PLUMED threads 1 and 8 (same-process paired per-step overheads,
#     incl. a real WT-MetaD inside PLUMED);
#  2. plumed_e2e.py, PLUMED threads 1 and 8 (end-to-end WT-MetaD in openmm-plumed, base alternating);
#  3. profile_run.py (ours, strict + Sidecar): molink / torch x checkpoint_every 1000 and 20 (20 = the async
#     checkpoint check V5).
# Smoke-passed on 181 (smoke_plumed_181/; profile_run earlier). Minutes; not resumable (rerun from scratch).
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859
P=experiments/2026-10-30_openmm_plumed
D=experiments/2026-11-05_metad_profile
C=experiments/2026-11-04_molink_vs_torch_5090
export OPENMM_KOKKOS_PLUGIN_DIR=$B/cuda/plugins OM_ES_MOLINK_BUILD=$B/cuda
export PYTHONPATH=$B/cuda/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
OUT=$D/runs/$(date +%Y%m%dT%H%M%S)_vs_plumed; mkdir -p $OUT
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
for T in 1 8; do
  export PLUMED_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
  python $C/compare.py --out $OUT/compare_t$T --pathb --plumed --plumed-metad > $OUT/compare_t$T.console 2>&1; echo "compare t$T exit=$? $(date -Is)" >> $OUT/env.txt
  python $D/plumed_e2e.py $OUT/plumed_e2e_t$T > $OUT/plumed_e2e_t$T.console 2>&1; echo "plumed_e2e t$T exit=$? $(date -Is)" >> $OUT/env.txt
done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OM_ES_TIMING=1
unset PLUMED_NUM_THREADS
for ck in 1000 20; do
  for be in molink torch; do
    python $D/profile_run.py $be 100000 $OUT/ours_${be}_ck$ck $ck > $OUT/ours_${be}_ck$ck.log 2>&1; echo "ours $be ck$ck exit=$? $(date -Is)" >> $OUT/env.txt
    python $D/analyze_timing.py $OUT/ours_${be}_ck$ck > $OUT/ours_${be}_ck$ck.timing.log 2>&1 || true
  done
done
date -Is >> $OUT/env.txt
