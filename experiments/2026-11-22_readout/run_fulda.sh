#!/usr/bin/env bash
# design_readout O1 (SteinhardtBlock value-only filter), fulda RTX 5090, canna python: RV2 + RV4 (readout_bench --compare
# on the DHFR complex workload: per-family timing, filtered vs dense values on crd + 3 perturbed frames), tests/torch_backend,
# tests/molink Steinhardt / LOCAL_Q / api, and the complex workload smoke (--no-metad --neighbor, 3000 steps, timing).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_readout
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
(cd $E && $PY readout_bench.py rv24_filtered.json --compare > rv24.log 2>&1); echo "$(date +%T) bench rc=$?"
for f in tests/torch_backend/test_steinhardt.py tests/torch_backend/test_cvset.py tests/molink/test_molink_steinhardt.py \
         tests/molink/test_molink_steinhardt_nlist.py tests/molink/test_molink_local_q.py tests/molink/test_molink_api_nlist.py; do
  n=$(echo $f | sed 's#tests/##; s#/#_#g; s#\.py##')
  OM_ES_TEST_OUT=$E/test_out_$n $PY -m pytest $f -m "not plumed" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/$n.log 2>&1
  echo "$(date +%T) rc=$? $f: $(tail -1 $E/$n.log)"
done
$PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $E/smoke_A --no-metad --neighbor --steps 3000 --checkpoint-every 1 > $E/smoke_A.log 2>&1
echo "$(date +%T) smoke rc=$? $(tail -1 $E/smoke_A.log)"
echo ALL_DONE
