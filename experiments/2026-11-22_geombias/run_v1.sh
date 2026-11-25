#!/usr/bin/env bash
# 0.8.13 (powi_fast + CSR staging) on fulda RTX 5090, canna python: bitwise vs 0.8.12 (hyd_path/build_v5) on the complex
# workload's CVs; the whole tests/molink (6 files at a time, own OM_ES_TEST_OUT); nsys of the complex workload.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_geombias
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink PY E
(cd $E && OM_ES_MOLINK_MODULES=$E/build_v1 $PY diag_bitwise.py $E/bw_v1.npz > bw_v1.log 2>&1; $PY -c "
import numpy as np
a, b = np.load('bw_0812.npz'), np.load('bw_v1.npz')
print('0.8.13 vs 0.8.12: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()), ' max|dE|', float(np.abs(a['E'] - b['E']).max()), ' max|dF|', float(np.abs(a['F'] - b['F']).max()))
")
export OM_ES_MOLINK_MODULES=$E/build_v1
one() { f=$1; n=$(basename $f .py); OM_ES_TEST_OUT=$E/test_out_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/$n.log 2>&1; echo "$(date +%T) rc=$? $f: $(tail -1 $E/$n.log)"; }
export -f one
ls tests/molink/test_*.py | xargs -P 6 -I{} bash -c 'one {}'
OUT=$E/nsys_v1; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
head -1 $OUT/kernels.txt; grep -E "^(geomBias|stCsr|stForce|stCentre)" $OUT/kernels.txt
echo ALL_DONE
