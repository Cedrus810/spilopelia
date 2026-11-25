#!/usr/bin/env bash
# fulda RTX 5090: msdKernel section timing (clock64 on thread 0 of every block, calls 1000 and 2000) with the
# diagnostic copy ost_geom_bias_clock.cu (= src 0.8.17 v4 + MSDCLK probes; not a candidate). Writes its PID.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams/msd_clock
echo "$$ $(hostname) $(date '+%F %T') msd_clock/run_clock.sh" >> $E/../pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for v in v1_C1 v7_C3_pathmsd v8_C5; do
  d=$E/$v; mkdir -p $d
  $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 2500, 'warmup': 300, 'chunk': 2500, 'round': 0})))" > $d/run.log 2>&1
  echo "== $v"; grep MSDCLK $d/run.log
done
echo "=== done $(date '+%F %T')"
