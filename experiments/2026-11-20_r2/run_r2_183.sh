#!/usr/bin/env bash
# R2 acceptance on 183 (kasuga02, RTX 2080 Ti, 40 physical cores; user 2026-11-20 "183 带 torch  我不管了 你丢上去").
# NFS openmm_dev (183 has no /home/canna). One pytest process per test file (own OM_ES_TEST_OUT), 8 at a time x OMP 4
# threads; -m "not plumed" (plumed4dev runs on 181 only). Module dir 0.8.8 build_v12 (as the R1 run).
# Logs: experiments/2026-11-20_r2/h183/<file>.log; one summary line per file in run_183.log.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-20_r2/h183
mkdir -p $E
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
export OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/build_v12
export PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python E
one() {
  f=$1; n=$(echo $f | sed 's#tests/##; s#/#_#g; s#\.py##')
  t0=$(date +%s)
  OM_ES_TEST_OUT=$E/out_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/$n.log 2>&1
  echo "$(date +%T) rc=$? $(( $(date +%s) - t0 ))s $f: $(tail -1 $E/$n.log)"
}
export -f one
ls tests/protocol/test_*.py tests/restart/test_*.py tests/sidecar/test_*.py tests/metad/test_metad_runner.py \
   tests/metad/test_metad_multiwalker.py tests/eabf/test_eabf_runner.py tests/eabf/test_eabf_2d.py \
   tests/opes/test_opes_runner.py tests/opes_explore/test_opes_explore_runner.py tests/ves/test_ves_runner.py \
   tests/opes_expanded/test_opes_expanded_runner.py tests/pbmetad/test_pbmetad_runner.py tests/string/test_string_md.py \
   tests/api/test_api.py tests/molink/test_*.py \
 | xargs -P 8 -I{} bash -c 'one {}'
echo R2_DONE
