#!/usr/bin/env bash
# 181 (2080 Ti): nsys per variant, MOLINK leg only, 3000 steps (300 warm-up skipped); per-kernel us/step via molink's analyze_profile.py.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-23_c2_torsion_perf
echo "$$ $(hostname) $(date '+%F %T') run_nsys.sh ${1:-base}" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=${MODULES:-$PWD/build/molink}
TAG=${1:-base}
for v in t8 c2_20; do
  d=$E/$TAG/$v; mkdir -p $d
  /usr/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$E/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0})))" > $d/run.log 2>&1
  $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
  echo "$v: $(head -1 $d/kernels.txt)"
done
echo ALL_DONE
