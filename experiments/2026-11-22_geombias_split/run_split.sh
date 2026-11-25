#!/usr/bin/env bash
# nsys per variant (MOLINK leg only, 3000 steps), geomBiasKernel us/step from molink's analyze_profile.py.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_geombias_split
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=${MODULES:-$PWD/experiments/2026-11-22_ptp1b_base/build_v2}
TAG=${1:-base}
for v in v1_C1 v2_tor v3_trig v4_C2 v5_C3 v6_C3_cvpath v7_C3_pathmsd v8_C5; do
  d=$E/$TAG/$v; mkdir -p $d
  /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$E/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0})))" > $d/run.log 2>&1
  $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
  echo "$v $(grep geomBiasKernel $d/kernels.txt | awk '{print $3}') us geomBias; $(head -1 $d/kernels.txt | grep -o 'wall/step median [0-9.]* us')"
done
echo ALL_DONE
