#!/usr/bin/env bash
# 0.8.13 final (fill grid 1024), full-arch build: bitwise vs 0.8.12, Steinhardt / LOCAL_Q / geom / api tests.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_geombias
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_v2
(cd $E && $PY diag_bitwise.py $E/bw_v2.npz > bw_v2.log 2>&1; $PY -c "
import numpy as np
a, b = np.load('bw_0812.npz'), np.load('bw_v2.npz')
print('0.8.13 final vs 0.8.12: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()))
")
for f in tests/molink/test_molink_steinhardt.py tests/molink/test_molink_steinhardt_nlist.py tests/molink/test_molink_local_q.py tests/molink/test_molink_geom.py tests/molink/test_molink_api_nlist.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$E/test_out_v2_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/v2_$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/v2_$n.log)"
done
echo ALL_DONE
