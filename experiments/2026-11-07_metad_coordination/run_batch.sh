#!/bin/bash
# MetaD on coordination (1e5 pairs) end-to-end: R rounds, each one run of M T P (order rotated per round), then one P1.
#   M / T = metad_coord_run.py molink / torch (strict + Sidecar, checkpoint every 20 segments, async), STEPS steps
#   P     = plumed_coord_e2e.py, PLUMED 16 threads (PROUNDS x PSTEPS per Context);  P1 = the same with 1 thread
# Usage: run_batch.sh OUTDIR  (env R, STEPS, PROUNDS, PSTEPS). Resumable: runs with times.json / result.json are skipped.
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
P=experiments/2026-10-30_openmm_plumed
E=experiments/2026-11-07_metad_coordination
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
OUT=$1; mkdir -p $OUT
R=${R:-3}; STEPS=${STEPS:-100000}; PROUNDS=${PROUNDS:-10}; PSTEPS=${PSTEPS:-10000}
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $OUT/env.txt
ours() {  # backend tag
  if [[ -f $OUT/$2/times.json ]]; then echo "skip $2" >> $OUT/env.txt; return; fi
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OM_ES_TIMING=1 python $E/metad_coord_run.py $1 $STEPS $OUT/$2 > $OUT/$2.log 2>&1
  echo "$2 exit=$? $(date -Is)" >> $OUT/env.txt
}
plumed() {  # threads tag
  if [[ -f $OUT/$2/result.json ]]; then echo "skip $2" >> $OUT/env.txt; return; fi
  rm -rf $OUT/$2
  PLUMED_NUM_THREADS=$1 OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python $E/plumed_coord_e2e.py $OUT/$2 $PROUNDS $PSTEPS > $OUT/$2.console 2>&1
  echo "$2 exit=$? $(date -Is)" >> $OUT/env.txt
}
orders=("M T P" "T P M" "P M T")
for r in $(seq 1 $R); do
  for c in ${orders[$(( (r - 1) % 3 ))]}; do
    case $c in
      M) ours molink r${r}_molink ;;
      T) ours torch r${r}_torch ;;
      P) plumed 16 r${r}_plumed_t16 ;;
    esac
  done
done
plumed 1 plumed_t1
echo "done $(date -Is)" >> $OUT/env.txt
