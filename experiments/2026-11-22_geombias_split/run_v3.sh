#!/usr/bin/env bash
# 0.8.15 (build_v3) checks on fulda: bitwise vs 0.8.14 (build_v2) on the 8 variants; tests/molink (default path, 4 files
# at a time); nsys split with 0.8.15.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_geombias_split
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-22_ptp1b_base/build_v2 $PY $E/bitwise.py $E/bw_0814.npz > $E/bw_0814.log 2>&1
OM_ES_MOLINK_MODULES=$E/build_v3 $PY $E/bitwise.py $E/bw_0815.npz > $E/bw_0815.log 2>&1
$PY $E/bitwise.py --compare $E/bw_0814.npz $E/bw_0815.npz
export OM_ES_MOLINK_MODULES=$E/build_v3
mkdir -p $E/tests
ls tests/molink/test_molink_*.py | xargs -P 4 -I{} bash -c '
  n=$(basename {} .py)
  OM_ES_TEST_OUT='$E'/tests/out_$n '$PY' -m pytest {} -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > '$E'/tests/$n.log 2>&1
  echo "$(date +%T) rc=$? {}: $(tail -1 '$E'/tests/$n.log)"'
MODULES=$E/build_v3 bash $E/run_split.sh v3
echo ALL_DONE
