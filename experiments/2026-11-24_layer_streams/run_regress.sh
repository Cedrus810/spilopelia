#!/bin/bash
# tests/molink (default path, all files) with the 0.8.17 candidate build_v3 (streams + hydKernel + pairForce rows; switched from build_v2 at 12:40). Arg: 181 | fulda (python env). Writes its PID.
set -uo pipefail
E=/home/ruigengji/openmm-ES/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_regress.sh $1" >> $E/pids.txt
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$E/build_v3 PYTHONPATH=$B/python:src:/home/ruigengji/molink
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
if [ "$1" = fulda ]; then P=/home/canna/miniforge3/envs/openmm_dev/bin/python; else P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python; fi
if [ "$1" = fulda ]; then   # 12:42: molink-bb asked not to start on fulda while their job runs: wait for an idle GPU
  for i in $(seq 1 120); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 30; done
  echo "fulda GPU idle check: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) compute processes at $(date '+%T')"
fi
echo "=== start $(date '+%F %T') on $(hostname)"
$P -m pytest tests/molink -p no:cacheprovider -q
echo "=== done rc $? $(date '+%F %T')"
