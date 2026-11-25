#!/usr/bin/env bash
# B1 / B2 / B3 GPU smoke on fulda (5090): module 0.8.14 (build_v2: trig + cvpath rows) -> new MOLINK tests + the whole
# tests/molink default-path regression (4 files at a time), then the bench smoke (ala2, CUDA mixed).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_ptp1b_base
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_v2
mkdir -p $E/tests
ls tests/molink/test_molink_*.py | xargs -P 4 -I{} bash -c '
  n=$(basename {} .py)
  OM_ES_TEST_OUT='$E'/tests/out_$n '$PY' -m pytest {} -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q -s > '$E'/tests/$n.log 2>&1
  echo "$(date +%T) rc=$? {}: $(tail -1 '$E'/tests/$n.log)"'
echo TESTS_DONE
$PY -m om_sampling.bench experiments/2026-11-22_bench/ala2_cuda.yaml --outdir experiments/2026-11-22_bench/smoke_fulda > $E/bench_fulda.log 2>&1
echo "bench rc=$?"
tail -25 $E/bench_fulda.log
echo ALL_DONE
