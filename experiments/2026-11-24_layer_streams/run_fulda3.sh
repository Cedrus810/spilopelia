#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-24): v3 (0.8.17 + hydKernel + pairForce row split) — bitwise vs 0.8.16 (10 variants, same
# card), then nsys of v5_C3 and v8_C5 for v3 (v2 / 0.8.16 numbers from run_fulda2.sh). Writes its PID.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_fulda3.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
for t in m0816:$PWD/build/molink m0817v3:$E/build_v3; do
  n=${t%%:*}; m=${t#*:}
  OM_ES_MOLINK_MODULES=$m $PY $E/bitwise.py $E/bwf3_$n.npz > $E/bwf3_$n.log 2>&1
  OM_ES_MOLINK_MODULES=$m $PY $E/bitwise_extra.py $E/bwxf3_$n.npz > $E/bwxf3_$n.log 2>&1
done
$PY $E/bitwise.py --compare $E/bwf3_m0816.npz $E/bwf3_m0817v3.npz
$PY $E/bitwise.py --compare $E/bwxf3_m0816.npz $E/bwxf3_m0817v3.npz
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for v in v5_C3 v8_C5; do
  d=$E/nsys3/m0817v3/$v; mkdir -p $d
  OM_ES_MOLINK_MODULES=$E/build_v3 /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0})))" > $d/run.log 2>&1
  $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
  echo "m0817v3 $v: $(head -1 $d/kernels.txt) | $(grep -E '^pairForce' $d/kernels.txt | awk '{printf "%s %s  ", $1, $3}')"
done
echo "=== done $(date '+%F %T')"
