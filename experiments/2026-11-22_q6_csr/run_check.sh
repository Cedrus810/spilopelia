#!/usr/bin/env bash
# usage: run_check.sh <tag>   (module dir = build_<tag>): Steinhardt tests, bitwise vs 0.8.8 (build_v12), nsys of the
# complex workload (--no-metad --neighbor, 3000 steps). fulda RTX 5090, canna python. Logs: <tag>_*.log, nsys_<tag>/.
set -o pipefail
T=$1
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_q6_csr
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_$T
for f in tests/molink/test_molink_steinhardt_nlist.py tests/molink/test_molink_steinhardt.py tests/molink/test_molink_local_q.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$E/test_out_${T}_$n $PY -m pytest $f -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/${T}_$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/${T}_$n.log)"
done
cd $E
$PY diag_bitwise.py $E/bw_$T.npz > bw_$T.log 2>&1; echo "bitwise run rc=$?"
$PY -c "
import numpy as np
a, b = np.load('bw_088.npz'), np.load('bw_$T.npz')
print('vs 0.8.8: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()),
      ' max|dE|', float(np.abs(a['E'] - b['E']).max()), ' max|dF|', float(np.abs(a['F'] - b['F']).max()))
"
cd /home/ruigengji/openmm-ES
OUT=$E/nsys_$T; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
echo "$(date +%T) nsys rc=$?"
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
head -1 $OUT/kernels.txt; grep -E "^st" $OUT/kernels.txt
echo ALL_DONE
