#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-25, user "直接 fulda 验收吧"): 1120-08 multi-walker composite acceptance (design_multibias §3a)
# + the async tests skipped in the regression; module = build/molink (0.8.19), molink async build 204854. Writes PID.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-25_composite_mw_accept
echo "$$ $(hostname) $(date '+%F %T') run_accept.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
echo "=== start $(date '+%F %T') on $(hostname); module $(strings build/molink/libost_geom_bias.so | grep -o '"version":"[0-9.]*"' | head -1)"
$PY -m pytest tests/opes/test_composite_multiwalker_runner.py -m "not plumed" -s -p no:cacheprovider -q -W ignore 2>&1 \
  | grep -E "composite,|async composite|walker crash|frozen|walker 1 crashed|passed|failed|Error|assert"
$PY -m pytest tests/molink/test_molink_async.py tests/molink/test_molink_composite.py \
  "tests/api/test_api.py::test_multiwalker_composite_via_system_loader" -s -p no:cacheprovider -q -W ignore -rs 2>&1 \
  | grep -E "async ==|composite async|MOLINK composite|api composite|SKIP|passed|failed|Error|assert"
echo "=== done $(date '+%F %T')"
