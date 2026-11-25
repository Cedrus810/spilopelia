#!/usr/bin/env bash
# fulda RTX 5090: async execution with molink build async-20261124T204854 (no private-buffer memset on the side stream),
# side stream normal priority; module v5 vs v8 (0.8.18: force clear right after the fork), two rounds (v5r, v8r = repeats);
# C3 and C5; nsys 3000 steps (300 skipped). Writes PID. Skips a run whose kernels.txt already has a result.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_fulda_v8.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for v in v5_C3 v8_C5; do
  for h in 0; do
    for t in v5 v8 v5r v8r; do
      d=$E/nsys_v8/${t}_hp$h/$v; mkdir -p $d
      grep -q "wall/step" $d/kernels.txt 2>/dev/null && { echo "$t hp$h $v (done): $(head -1 $d/kernels.txt)"; continue; }
      OM_ES_MOLINK_MODULES=$E/build_${t%r} /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0,
                               'molink_async': True, 'molink_async_high_priority': bool($h)})))" > $d/run.log 2>&1
      $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
      echo "$t hp$h $v: $(head -1 $d/kernels.txt)"
    done
  done
done
echo "=== done $(date '+%F %T')"
