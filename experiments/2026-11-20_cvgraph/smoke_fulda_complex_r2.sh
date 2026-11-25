#!/usr/bin/env bash
# fulda (RTX 5090), after R2: complex_workload.py smoke for the molink window (A: --no-metad, MOLINK path A only, 3000 steps,
# progress every 500 steps; B: + MetaD table through the R2 Sidecar, 2000 steps), alone on the GPU; then the two
# multi-walker tests whose walker PYTHONPATH was fixed (R5-1), own OM_ES_TEST_OUT. python = canna copy.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-20_cvgraph
O=$E/smoke_fulda_complex_r2
mkdir -p $O
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
$PY $E/complex_workload.py --outdir $O/A_nometad --no-metad --steps 3000 --checkpoint-every 1 > $O/A_nometad.log 2>&1
echo "$(date +%T) A rc=$?"
$PY $E/complex_workload.py --outdir $O/B_metad --steps 2000 --checkpoint-every 1 > $O/B_metad.log 2>&1
echo "$(date +%T) B rc=$?"
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_BUILD=$B
R=experiments/2026-11-20_r2/fulda3
mkdir -p $R
for f in tests/metad/test_metad_multiwalker.py tests/string/test_string_md.py; do
  n=$(basename $f .py)
  OM_ES_TEST_OUT=$PWD/$R/out_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $R/$n.log 2>&1 &
done
wait
for f in $R/*.log; do echo "$(date +%T) $f: $(tail -1 $f)"; done
echo ALL_DONE
