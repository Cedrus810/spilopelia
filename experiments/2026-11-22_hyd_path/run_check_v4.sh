#!/usr/bin/env bash
# 0.8.12 (QCP + pathKernel warp + jacobi4 registers; hydration back to 0.8.10) on fulda RTX 5090, canna python:
# per-family comparison with 0.8.10 (build/molink): hyd only (expected bitwise), path only (QCP: rounding level),
# all families; tests; nsys of the complex workload.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_hyd_path
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
cd $E
for fam in hyd path hyd,q6w,path,coord,combine; do
  tag=$(echo $fam | tr ',' '_')
  (unset OM_ES_MOLINK_MODULES; $PY diag_bitwise.py $E/c4_0810_$tag.npz --cvs $fam > c4_0810_$tag.log 2>&1)
  OM_ES_MOLINK_MODULES=$E/build_v4 $PY diag_bitwise.py $E/c4_v4_$tag.npz --cvs $fam > c4_v4_$tag.log 2>&1
  $PY -c "
import numpy as np
a, b = np.load('c4_0810_$tag.npz'), np.load('c4_v4_$tag.npz')
dF = np.abs(a['F'] - b['F']); Fm = np.abs(a['F']).max()
print('$fam: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()),
      ' max|dE|/|E|', float((np.abs(a['E'] - b['E']) / np.abs(a['E'])).max()), ' max|dF|', float(dF.max()), ' max|F|', float(Fm), ' max|dF|/max|F|', float(dF.max() / Fm))
"
done
cd /home/ruigengji/openmm-ES
export OM_ES_MOLINK_MODULES=$E/build_v4
for f in tests/molink/test_molink_rmsd.py tests/molink/test_molink_pathmsd.py tests/molink/test_molink_secondary.py tests/molink/test_molink_gyrate.py \
         tests/molink/test_molink_hydration.py tests/molink/test_molink_hydration_nlist.py tests/molink/test_molink_cvgraph.py tests/molink/test_molink_api_nlist.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$E/test_out_v4_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/v4_$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/v4_$n.log)"
done
OUT=$E/nsys_v4; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
echo "nsys rc=$?"
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
head -1 $OUT/kernels.txt; grep -E "^(hyd|msd|path)" $OUT/kernels.txt
echo ALL_DONE
