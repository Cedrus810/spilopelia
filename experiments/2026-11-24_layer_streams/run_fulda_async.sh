#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-24 evening, user "跑"): MOLINKForce async execution (molink build async-20261124T174236) with
# module build_v5, PTP1B layers, async off vs on (bench spec molink_async), nsys 3000 steps (300 skipped). Writes PID.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_fulda_async.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T174236/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_v5
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for v in v1_C1 v4_C2 v5_C3 v6_C3_cvpath v7_C3_pathmsd v8_C5; do
  for a in 0 1; do
    d=$E/nsys_async/async$a/$v; mkdir -p $d
    /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0,
                               'molink_async': bool($a)})))" > $d/run.log 2>&1
    $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
    echo "async$a $v: $(head -1 $d/kernels.txt)"
  done
done
echo "=== done $(date '+%F %T')"
