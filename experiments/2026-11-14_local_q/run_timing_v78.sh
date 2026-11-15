#!/bin/bash
# fulda (user 2026-11-14 "可以跑"): compare_lq.py, MOLINK legs only, module build_v7 (0.8.4) then build_v8 (0.8.5): all pairs
# (molinkA) and neighbour list (molinkL) for q6w500 / q6w2000 / q4wp / lq6w500 / lq6w2000 / lq6wall.
# Resumable: OUT/timing_<tag>/compare_t1.json present -> skipped.
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
P=experiments/2026-10-30_openmm_plumed
E=experiments/2026-11-14_local_q
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
ONLY=""
for c in q6w500 q6w2000 q4wp lq6w500 lq6w2000 lq6wall; do ONLY="$ONLY molinkA_$c molinkL_$c"; done
for tag in v7 v8; do
  O=$E/timing_$tag; mkdir -p $O
  { date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
  if [[ -f $O/compare_t1.json ]]; then echo "skip" >> $O/env.txt; continue; fi
  OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-13_steinhardt/build_$tag PLUMED_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -u $E/compare_lq.py --out $O --rounds 10 --steps 2000 --only $ONLY > $O/t1.out 2>&1
  echo "t1 exit=$? $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" > $E/timing_v78.done
