#!/usr/bin/env bash
# 181 (2080 Ti): bitwise of build_v2 (0.8.17 + hydKernel prefilter / skips) vs build/molink (0.8.16), then nsys of
# v8_C5 for 0.8.16 / build_v1 / build_v2 (kernel times; 2080 Ti whole-step numbers are not used for conclusions).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_181.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
declare -A MOD=([m0816]=$PWD/build/molink [m0817v1]=$E/build_v1 [m0817v2]=$E/build_v2)
for t in m0816 m0817v2; do
  OM_ES_MOLINK_MODULES=${MOD[$t]} $PY $E/bitwise.py $E/bw181_$t.npz > $E/bw181_$t.log 2>&1
  OM_ES_MOLINK_MODULES=${MOD[$t]} $PY $E/bitwise_extra.py $E/bwx181_$t.npz > $E/bwx181_$t.log 2>&1
done
$PY $E/bitwise.py --compare $E/bw181_m0816.npz $E/bw181_m0817v2.npz
$PY $E/bitwise.py --compare $E/bwx181_m0816.npz $E/bwx181_m0817v2.npz
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for t in m0816 m0817v1 m0817v2; do
  d=$E/nsys181/$t/v8_C5; mkdir -p $d
  OM_ES_MOLINK_MODULES=${MOD[$t]} /usr/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/v8_C5.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0})))" > $d/run.log 2>&1
  $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
  echo "$t: $(head -1 $d/kernels.txt) | hyd $(grep -E '^hydKernel' $d/kernels.txt | awk '{print $3}')"
done
echo "=== done $(date '+%F %T')"
