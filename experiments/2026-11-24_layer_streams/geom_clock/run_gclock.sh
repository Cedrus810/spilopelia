#!/usr/bin/env bash
# fulda RTX 5090: geomBiasKernel section clocks (diagnostic copy ost_geom_bias_gclock.cu = 0.8.18 + GEOMCLK probes, not a
# candidate), calls 1000 / 2000; C2, C3, C5 synchronous and C5 async (molink build async-20261124T204854). Writes PID.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams/geom_clock
echo "$$ $(hostname) $(date '+%F %T') geom_clock/run_gclock.sh" >> $E/../pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for va in v4_C2:0 v5_C3:0 v8_C5:0 v8_C5:1; do
  v=${va%%:*}; a=${va#*:}
  d=$E/${v}_async$a; mkdir -p $d
  $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 2500, 'warmup': 300, 'chunk': 2500, 'round': 0,
                               'molink_async': bool($a)})))" > $d/run.log 2>&1
  echo "== $v async$a"; grep GEOMCLK $d/run.log
done
echo "=== done $(date '+%F %T')"
