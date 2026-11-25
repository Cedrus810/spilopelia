#!/usr/bin/env bash
# Module 0.8.9 (Steinhardt list-mode CSR) on fulda RTX 5090, canna python (user 2026-11-20 "做起来"):
#  1. tests/molink Steinhardt files (list == all bitwise, vs TorchForce, FD, LOCAL_Q) with build_v2, own OM_ES_TEST_OUT;
#  2. nsys of the complex workload (--no-metad --neighbor, 3000 steps, as profile_neighbor/run_profile.sh) with build_v2.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_q6_csr
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_v2
for f in tests/molink/test_molink_steinhardt_nlist.py tests/molink/test_molink_steinhardt.py tests/molink/test_molink_local_q.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$E/test_out_v2_$n $PY -m pytest $f -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/v2_$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/v2_$n.log)"
done
OUT=$E/nsys_v2; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
echo "$(date +%T) nsys rc=$?"
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
echo "$(date +%T) analysis rc=$?"
echo ALL_DONE
