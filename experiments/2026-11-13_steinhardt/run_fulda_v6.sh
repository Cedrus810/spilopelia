#!/bin/bash
# fulda (user 2026-11-13 "fulda 跑起来"): v6 (0.8.3, one centre / row per warp) — whole tests/molink, diag_v6 (bitwise vs
# x4_4_u4), 5090 timing v4 then v6 (MOLINK legs only). Resumable: finished steps skipped.
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-13_steinhardt; O=$E/run_fulda_v6; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
if ! grep -q "pytest exit=0" $O/tests_molink_all.log 2>/dev/null; then
  bash $E/run_tests_181.sh v6 tests/molink > $O/tests_molink_all.log 2>&1
fi
echo "tests $(tail -1 $O/tests_molink_all.log) $(date -Is)" >> $O/env.txt
if ! grep -q "q4wp     v6 list vs all" $O/diag_v6.log 2>/dev/null; then
  ( export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
    source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
    B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
    python $E/diag_v6.py ) > $O/diag_v6.log 2>&1
fi
echo "diag exit=$? $(date -Is)" >> $O/env.txt
ONLY="molinkA_q6w500 molinkL_q6w500 molinkA_q6w2000 molinkL_q6w2000 molinkA_q4wp molinkL_q4wp"
for b in v4 v6; do
  ST_BUILD=$b bash $E/run_compare.sh $O/timing_$b --rounds 10 --steps 2000 --only $ONLY
  echo "timing $b done $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" >> $O/env.txt
