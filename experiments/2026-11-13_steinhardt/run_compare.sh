#!/bin/bash
# compare_st.py (no PLUMED leg; $THREADS default "1"), output dir $1; resumable per thread count
# (compare_t<T>.json exists -> skipped). Usage: [ST_BUILD=v6] run_compare.sh OUTDIR [extra compare_st.py args]
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
P=experiments/2026-10-30_openmm_plumed
E=experiments/2026-11-13_steinhardt
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$PWD/$E/build_${ST_BUILD:-v3}   # ST_BUILD=v6 etc. (not BUILD: conda's compiler activation sets $BUILD)
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
O=$1; shift; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
for T in ${THREADS:-1}; do   # no PLUMED leg here: one pass
  if [[ -f $O/compare_t$T.json ]]; then echo "skip t$T" >> $O/env.txt; continue; fi
  PLUMED_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T python -u $E/compare_st.py --out $O "$@" > $O/t$T.out 2>&1
  echo "t$T exit=$? $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" >> $O/env.txt
