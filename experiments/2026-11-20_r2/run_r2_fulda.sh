#!/usr/bin/env bash
# R2 acceptance on fulda (RTX 5090), python = /home/canna/miniforge3/envs/openmm_dev (180 local copy, read-only; user
# 2026-11-20 "走 canna"). One pytest process per test file (own OM_ES_TEST_OUT, so files never share output dirs),
# 10 at a time x OMP 2 threads (24 cores). -m "not plumed" (plumed4dev runs on 181 only). Module dir 0.8.8 build_v12
# (as the R1 run). Logs: experiments/2026-11-20_r2/fulda/<file>.log, summary at the end of run.log.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-20_r2/fulda
mkdir -p $E
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
export OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/build_v12
export PY=/home/canna/miniforge3/envs/openmm_dev/bin/python E
one() {
  f=$1; n=$(echo $f | sed 's#tests/##; s#/#_#g; s#\.py##')
  t0=$(date +%s)
  OM_ES_TEST_OUT=$E/out_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/$n.log 2>&1
  echo "$(date +%T) rc=$? $(( $(date +%s) - t0 ))s $f: $(tail -1 $E/$n.log)"
}
export -f one
ls tests/protocol/test_*.py tests/restart/test_*.py tests/sidecar/test_*.py tests/metad/test_*.py tests/eabf/test_*.py \
   tests/opes/test_opes_runner.py tests/opes_explore/test_opes_explore_runner.py tests/ves/test_ves_runner.py \
   tests/opes_expanded/test_opes_expanded_runner.py tests/pbmetad/test_pbmetad_runner.py tests/string/test_*.py \
   tests/api/test_*.py tests/ensemble/test_umbrella_analytic.py tests/molink/test_*.py \
 | xargs -P 10 -I{} bash -c 'one {}'
echo R2_DONE
