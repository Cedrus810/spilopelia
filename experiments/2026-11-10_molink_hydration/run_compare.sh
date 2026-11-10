#!/bin/bash
# compare_hyd.py on one node, PLUMED thread counts from $THREADS (default "1 8 16"), output dir $1; resumable per thread
# count (compare_t<T>.json exists -> skipped). env.txt records host / GPU / load. Usage: run_compare.sh OUTDIR [args]
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
P=experiments/2026-10-30_openmm_plumed
E=experiments/2026-11-10_molink_hydration
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$PWD/$E/build_v1
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
O=$1; shift; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
for T in ${THREADS:-1 8 16}; do
  if [[ -f $O/compare_t$T.json ]]; then echo "skip t$T" >> $O/env.txt; continue; fi
  PLUMED_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T python -u $E/compare_hyd.py --out $O "$@" > $O/t$T.out 2>&1
  echo "t$T exit=$? $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" >> $O/env.txt
