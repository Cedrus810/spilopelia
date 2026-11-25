#!/usr/bin/env bash
# rerun after fixes: tests/molink/test_molink_cvpath.py (test case moved onto the start frame) + bench smoke (result file)
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_ptp1b_base
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$E/build_v2
rm -rf experiments/2026-11-22_bench/smoke_fulda
$PY -m om_sampling.bench experiments/2026-11-22_bench/ala2_cuda.yaml --outdir experiments/2026-11-22_bench/smoke_fulda > $E/bench_fulda.log 2>&1
echo "bench rc=$?"
tail -25 $E/bench_fulda.log
echo ALL_DONE
