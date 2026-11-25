#!/usr/bin/env bash
# fulda RTX 5090: module 0.8.17 candidate (build_v1, branch streams) vs 0.8.16 (build/molink).
#  1. bitwise: 10 PTP1B variants x 5 frames (bitwise.py: 11-22 v1..v8; bitwise_extra.py: walls, nested combine)
#  2. nsys per layer (11-22 variants v1_C1, v4_C2, v5_C3, v6_C3_cvpath, v7_C3_pathmsd, v8_C5), MOLINK leg, 3000 steps
#     (300 warm-up skipped), for each module; per-kernel us/step and wall/step via molink's analyze_profile.py.
# Writes its own PID. Re-running redoes everything (short).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_fulda.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
declare -A MOD=([m0816]=$PWD/build/molink [m0817]=$E/build_v1)
echo "=== bitwise $(date '+%T')"
for t in m0816 m0817; do
  OM_ES_MOLINK_MODULES=${MOD[$t]} $PY $E/bitwise.py $E/bw_$t.npz > $E/bw_$t.log 2>&1
  OM_ES_MOLINK_MODULES=${MOD[$t]} $PY $E/bitwise_extra.py $E/bwx_$t.npz > $E/bwx_$t.log 2>&1
done
$PY $E/bitwise.py --compare $E/bw_m0816.npz $E/bw_m0817.npz
$PY $E/bitwise.py --compare $E/bwx_m0816.npz $E/bwx_m0817.npz
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for v in v1_C1 v4_C2 v5_C3 v6_C3_cvpath v7_C3_pathmsd v8_C5; do
  for t in m0816 m0817; do
    d=$E/nsys/$t/$v; mkdir -p $d
    OM_ES_MOLINK_MODULES=${MOD[$t]} /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0})))" > $d/run.log 2>&1
    $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
    echo "$t $v: $(head -1 $d/kernels.txt)"
  done
done
echo "=== done $(date '+%F %T')"
