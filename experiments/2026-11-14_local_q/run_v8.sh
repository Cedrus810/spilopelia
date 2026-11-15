#!/bin/bash
# fulda (user 2026-11-14 "可以都做一做"): v8 (0.8.5) — Steinhardt / LOCAL / neighbour-list tests, diag_v8 (vs v7), whole tests/molink.
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-14_local_q
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $E/env_v8.txt
ST_BUILD=build_v8 bash $E/run_tests.sh tests_st_v8.log tests/molink/test_molink_steinhardt.py \
  tests/molink/test_molink_steinhardt_nlist.py tests/molink/test_molink_local_q.py
echo "st tests $(tail -1 $E/tests_st_v8.log) $(date -Is)" >> $E/env_v8.txt
( export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
  source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
  B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
  python $E/diag_v8.py ) > $E/diag_v8.log 2>&1
echo "diag exit=$? $(date -Is)" >> $E/env_v8.txt
ST_BUILD=build_v8 bash $E/run_tests.sh tests_molink_all_v8.log tests/molink
echo "all tests $(tail -1 $E/tests_molink_all_v8.log) $(date -Is)" >> $E/env_v8.txt
echo "done $(date -Is)" >> $E/env_v8.txt
