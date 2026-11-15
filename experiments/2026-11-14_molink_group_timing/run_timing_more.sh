#!/bin/bash
# fulda (user 2026-11-15 "还有哪里 没做完"): compare_grp.py, new cases ag / tg / comb only; build/molink = 0.8.6; PLUMED 16 threads.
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
O=$E/timing_more; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
[[ -f $O/compare_t16.json ]] || PLUMED_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python -u $E/compare_grp.py --out $O \
  --rounds 10 --steps 2000 --only torchA_ag_g1 molinkA_ag plumed_ag torchA_tg_g1 molinkA_tg plumed_tg torchA_comb_g1 molinkA_comb plumed_comb > $O/t16.out 2>&1
echo "t16 exit=$? $(date -Is)" >> $O/env.txt
