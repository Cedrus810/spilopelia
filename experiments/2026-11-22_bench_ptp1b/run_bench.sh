#!/usr/bin/env bash
# TODOLIST 1120-04 formal benchmark (design_ptp1b_base.md §3 / B3; user 2026-11-22 "是的 带上"): PTP1B closed start,
# layers C1..C5 (../2026-11-22_ptp1b_cv/layer_C*.yaml, frozen harmonic biases), backends OpenMM / TorchForce / MOLINK
# (0.8.14 candidate) / openmm-plumed (plumed_all build; threads 1, 4, 8, 16, 24 = fulda's 24 cores), parity first, then
# 3 rounds x 10000 steps rotated (warm-up 1000). Waits for the ablation run (PID given) to finish first. Rerunning
# skips layers whose bench.json has "finished".
set -o pipefail
WAIT_PID=${1:-}
cd /home/ruigengji/openmm-ES
if [ -n "$WAIT_PID" ]; then while kill -0 $WAIT_PID 2>/dev/null; do sleep 30; done; fi
echo "$(date +%T) start (GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader))"
E=$PWD/experiments/2026-11-22_bench_ptp1b
C=$PWD/experiments/2026-11-22_ptp1b_cv
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-22_ptp1b_base/build_v2
for L in C1 C2 C3 C4 C5; do
  d=$E/bench_$L
  if grep -q '"finished"' $d/bench.json 2>/dev/null; then echo "skip $L"; continue; fi
  OMP_NUM_THREADS=4 $PY -m om_sampling.bench $C/layer_$L.yaml --outdir $d --backends openmm,torch,molink,plumed \
      --steps 10000 --warmup 1000 --rounds 3 --chunk 1000 --plumed-threads 1,4,8,16,24 > $d.log 2>&1
  echo "$(date +%T) $L rc=$?"; grep "parity .*->\|failed" $d.log | sed 's/^/   /'
done
echo ALL_DONE
