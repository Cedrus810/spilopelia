#!/usr/bin/env bash
# After swapping build/molink to 0.8.13 (user 2026-11-22 "可以 换", 09:45): the whole tests/molink on the default module path
# (no OM_ES_MOLINK_MODULES), fulda RTX 5090, canna python; one pytest process per file, 6 at a time, own OM_ES_TEST_OUT.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_geombias/default_molink_0813; mkdir -p $E
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink PY=/home/canna/miniforge3/envs/openmm_dev/bin/python E
unset OM_ES_MOLINK_MODULES
one() { f=$1; n=$(basename $f .py); OM_ES_TEST_OUT=$E/out_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/$n.log 2>&1; echo "$(date +%T) rc=$? $f: $(tail -1 $E/$n.log)"; }
export -f one
ls tests/molink/test_*.py | xargs -P 6 -I{} bash -c 'one {}'
echo ALL_DONE
