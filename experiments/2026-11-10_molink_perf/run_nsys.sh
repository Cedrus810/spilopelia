#!/bin/bash
# nsys over prof_case.py for each case; output dir $1 (resumable: a case whose <case>_kern.csv exists is skipped).
# Usage: run_nsys.sh OUTDIR [cases...]   (default: base h25 h64 h256 rmsd159 rmsd1268)
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
E=experiments/2026-11-10_molink_perf
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=${OM_ES_MOLINK_MODULES:-$PWD/build/molink}
export PYTHONPATH=$B/python:src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=$1; shift; mkdir -p $O
CASES=${@:-base h25 h64 h256 rmsd159 rmsd1268}
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; which nsys; echo "modules $OM_ES_MOLINK_MODULES"; } >> $O/env.txt
for c in $CASES; do
  if [[ -f $O/${c}_kern.csv ]]; then echo "skip $c" >> $O/env.txt; continue; fi
  nsys profile -t cuda -o $O/$c --force-overwrite true python -u $E/prof_case.py $c > $O/$c.out 2>&1
  echo "$c profile exit=$? $(date -Is)" >> $O/env.txt
  nsys stats --report cuda_gpu_kern_sum --format csv --output $O/${c} $O/$c.nsys-rep > $O/${c}_stats.log 2>&1
  mv $O/${c}_cuda_gpu_kern_sum.csv $O/${c}_kern.csv 2>/dev/null
  echo "$c stats exit=$? $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" >> $O/env.txt
