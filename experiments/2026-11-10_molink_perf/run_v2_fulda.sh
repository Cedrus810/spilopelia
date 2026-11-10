#!/bin/bash
# v2 (0.6.1) on fulda: nsys per case (run_nsys.sh) and a paired timing (compare_hyd.py, MOLINK legs only) with the
# module build_<tag>. Usage: run_v2_fulda.sh TAG OUTDIR
set -o pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-10_molink_perf
TAG=$1; O=$2; mkdir -p $O
export OM_ES_MOLINK_MODULES=$PWD/$E/build_$TAG
[[ -n "${SKIP_NSYS:-}" ]] || $E/run_nsys.sh $O/nsys h25 h64 h256 rmsd159s
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u                                      # after activate: conda's activate.d scripts use unset variables
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src:tests OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $O/compare
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; uptime; echo "modules $OM_ES_MOLINK_MODULES"; } >> $O/compare/env.txt
PLUMED_NUM_THREADS=none python -u experiments/2026-11-10_molink_hydration/compare_hyd.py --out $O/compare \
  --only molinkA_h25 molinkA_h64 molinkA_h256 > $O/compare/run.out 2>&1
echo "compare exit=$? $(date -Is)" >> $O/compare/env.txt
echo "done $(date -Is)" >> $O/env.txt
