#!/usr/bin/env bash
# PTP1B CV layers C1..C5 (closed start): bench parity (TorchForce double = reference; MOLINK mixed; PLUMED where
# plumed_input can express the layer) and a short rotated timing (2000 steps, 1 round). Module 0.8.14 candidate.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_ptp1b_cv
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-22_ptp1b_base/build_v2
for L in C1 C2 C3 C4 C5; do
  $PY -m om_sampling.bench $E/layer_$L.yaml --outdir $E/bench_$L --backends openmm,torch,molink,plumed \
      --steps 2000 --warmup 200 --rounds 1 --chunk 500 --plumed-threads 4 > $E/bench_$L.log 2>&1
  echo "$(date +%T) $L rc=$?"; grep "parity \|time \|failed" $E/bench_$L.log | sed 's/^/   /'
done
echo ALL_DONE
