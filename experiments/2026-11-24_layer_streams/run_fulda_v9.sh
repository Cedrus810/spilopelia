#!/usr/bin/env bash
# fulda RTX 5090: v8 (0.8.18) vs v9 (0.8.19: geomBias thread-0 work spread, bitwise), molink build async-20261124T204854;
# C2 / C3 / C5 synchronous and C5 async; nsys 3000 steps (300 skipped). Writes PID. Skips finished runs.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_fulda_v9.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for va in v4_C2:0 v5_C3:0 v8_C5:0 v8_C5:1; do
  v=${va%%:*}; a=${va#*:}
  for t in v8 v9; do
    d=$E/nsys_v9/${t}_async$a/$v; mkdir -p $d
    grep -q "wall/step" $d/kernels.txt 2>/dev/null && { echo "$t async$a $v (done): $(head -1 $d/kernels.txt)"; continue; }
    OM_ES_MOLINK_MODULES=$E/build_$t /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0,
                               'molink_async': bool($a)})))" > $d/run.log 2>&1
    $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
    echo "$t async$a $v: $(head -1 $d/kernels.txt | cut -c1-90) | $(grep -E '^geomBias' $d/kernels.txt | awk '{printf "geomBias %s", $3}')"
  done
done
echo "=== done $(date '+%F %T')"
