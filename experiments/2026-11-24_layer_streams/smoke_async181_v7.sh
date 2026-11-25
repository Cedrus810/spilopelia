#!/usr/bin/env bash
# 181 smoke: bench parity of v8_C5 with molink's async build + build_v7, async off vs on; forces / energy compared.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') smoke_async181_v7.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_v7
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for a in 0 1; do
  d=$E/async181_v7/C5_async$a; mkdir -p $d
  $PY -c "
import json
from om_sampling import bench
r = bench.worker({'config': '$V/v8_C5.yaml', 'mode': 'parity', 'leg': 'molink', 'precision': 'mixed',
                  'legdir': '$d', 'steps': 0, 'warmup': 0, 'chunk': 1, 'round': 0, 'molink_async': bool($a)})
print('ENERGY', repr(r['energy']))" > $d/run.log 2>&1
  echo "async=$a rc=$? $(grep -E 'ENERGY|Error|error' $d/run.log | tail -2)"
done
$PY -c "
import numpy as np
a=np.load('$E/async181_v7/C5_async0/forces.npy'); b=np.load('$E/async181_v7/C5_async1/forces.npy')
print('forces bitwise', np.array_equal(a,b), 'max|dF|', np.abs(a-b).max())"
