#!/bin/bash
# fulda (user 2026-11-14 "可以"): compare_lq.py, MOLINK 0.8.4 (build_v7) vs TorchForce path A for local_q6, plus MOLINK q6
# for reference. Resumable: compare_t1.json present -> skipped. Usage: run_timing.sh OUTDIR
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
P=experiments/2026-10-30_openmm_plumed
E=experiments/2026-11-14_local_q
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-13_steinhardt/build_v7
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
O=$1; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
if [[ -f $O/compare_t1.json ]]; then echo "skip" >> $O/env.txt; exit 0; fi
PLUMED_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u $E/compare_lq.py --out $O --rounds 10 --steps 2000 \
  --only molinkA_lq6w500 torchA_lq6w500_g1 molinkA_lq6w2000 torchA_lq6w2000_g1 molinkA_q6w500 molinkA_q6w2000 > $O/t1.out 2>&1
echo "t1 exit=$? $(date -Is)" >> $O/env.txt
echo "done $(date -Is)" >> $O/env.txt
