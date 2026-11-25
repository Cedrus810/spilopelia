#!/usr/bin/env bash
# 0.8.11 (pathKernel warp, hydration atom/block kernels) on fulda RTX 5090, canna python: bitwise vs 0.8.10 (build/molink)
# on the complex workload's CVs (all families, neighbor lists), the hydration / PATHMSD / cvgraph / api tests with
# build_v3, and the nsys of the complex workload (--no-metad --neighbor, 3000 steps).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_hyd_path
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
unset OM_ES_MOLINK_MODULES
(cd $E && $PY diag_bitwise.py $E/bw_0810c.npz > bw_0810c.log 2>&1); echo "0810 rc=$?"
(cd $E && OM_ES_MOLINK_MODULES=$E/build_v3 $PY diag_bitwise.py $E/bw_v3.npz > bw_v3.log 2>&1); echo "v1 rc=$?"
(cd $E && $PY -c "
import numpy as np
a, b = np.load('bw_0810c.npz'), np.load('bw_v3.npz')
print('E', a['E'].tolist(), b['E'].tolist())
print('v3 vs 0.8.10: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()), ' max|dF|', float(np.abs(a['F'] - b['F']).max()), ' max|F|', float(np.abs(a['F']).max()))
")
export OM_ES_MOLINK_MODULES=$E/build_v3
for f in tests/molink/test_molink_hydration.py tests/molink/test_molink_hydration_nlist.py tests/molink/test_molink_pathmsd.py \
         tests/molink/test_molink_cvgraph.py tests/molink/test_molink_api_nlist.py tests/molink/test_molink_rmsd.py tests/molink/test_molink_gyrate.py tests/molink/test_molink_secondary.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$E/test_out_v3_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/v3_$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/v3_$n.log)"
done
OUT=$E/nsys_v3; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
echo "nsys rc=$?"
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
head -1 $OUT/kernels.txt; grep -E "^(hyd|msd|path)" $OUT/kernels.txt
echo ALL_DONE
