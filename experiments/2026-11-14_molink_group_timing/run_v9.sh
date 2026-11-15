#!/bin/bash
# fulda (user 2026-11-15 "A": groups made whole by chaining, module 0.8.6 = build_v9): tests/torch_backend, whole
# tests/molink on build_v9, then compare_grp.py again (energies at crd of the three legs) into timing_v9/.
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-14_molink_group_timing; L=experiments/2026-11-14_local_q
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $E/env_v9.txt
bash $L/run_tests.sh ../2026-11-14_molink_group_timing/tests_torch_backend_v9.log tests/torch_backend
echo "torch_backend $(tail -1 $E/tests_torch_backend_v9.log) $(date -Is)" >> $E/env_v9.txt
ST_BUILD=build_v9 bash $L/run_tests.sh ../2026-11-14_molink_group_timing/tests_molink_all_v9.log tests/molink
echo "molink $(tail -1 $E/tests_molink_all_v9.log) $(date -Is)" >> $E/env_v9.txt
( export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
  source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
  B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda; P=experiments/2026-10-30_openmm_plumed
  export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-13_steinhardt/build_v9
  export PYTHONPATH=$B/python:src:tests:$P/build_portable/python LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
  mkdir -p $E/timing_v9
  PLUMED_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python -u $E/compare_grp.py --out $E/timing_v9 --rounds 10 --steps 2000 ) > $E/timing_v9.out 2>&1
echo "timing exit=$? $(date -Is)" >> $E/env_v9.txt
echo "done $(date -Is)" >> $E/env_v9.txt
