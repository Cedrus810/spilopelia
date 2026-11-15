#!/bin/bash
# fulda (user 2026-11-14 "5090 现在正好空的 你就进去用"): compare_grp.py, TorchForce path A (graphs) / MOLINK (build/molink =
# 0.8.5) / openmm-plumed (plumed_portable, PLUMED_NUM_THREADS=16). Resumable: OUT/compare_t16.json present -> skipped.
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
P=experiments/2026-10-30_openmm_plumed
E=experiments/2026-11-14_molink_group_timing
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
unset OM_ES_MOLINK_MODULES
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
O=$E/timing; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
if [[ ! -f $O/compare_t16.json ]]; then
  PLUMED_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python -u $E/compare_grp.py --out $O --rounds 10 --steps 2000 > $O/t16.out 2>&1
  echo "t16 exit=$? $(date -Is)" >> $O/env.txt
fi
echo "done $(date -Is)" > $E/timing.done
