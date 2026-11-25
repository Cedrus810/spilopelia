#!/usr/bin/env bash
# PLAN.md #1-#3 on fulda (user 2026-11-22 "现在先把 当前 眼前做了 跑"). build/molink = 0.8.15.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_bench_ptp1b_v2
C=$PWD/experiments/2026-11-22_ptp1b_cv
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
PL=$PWD/experiments/2026-11-16_plumed_all/build_all/python
export MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
unset OM_ES_MOLINK_MODULES
echo "$(date +%T) start; GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
# 1. benchmark C1-C5
for L in C1 C2 C3 C4 C5; do
  d=$E/bench_$L
  if grep -q '"finished"' $d/bench.json 2>/dev/null; then echo "skip $L"; continue; fi
  OMP_NUM_THREADS=4 $PY -m om_sampling.bench $C/layer_$L.yaml --outdir $d --backends openmm,torch,molink,plumed \
      --steps 10000 --warmup 1000 --rounds 3 --chunk 1000 --plumed-threads 1,4,8,16,24 > $d.log 2>&1
  echo "$(date +%T) bench $L rc=$?"; grep "parity .*->\|failed" $d.log | sed 's/^/   /'
done
# 2. adaptive job, 5,000 and 55,000 steps per backend (slope = per-step cost incl. Sidecar / checkpoint / readout)
for be in molink torch; do
  for n in 5000 55000; do
    d=$E/job_${be}_$n; rm -rf $d
    t0=$(date +%s.%N)
    OMP_NUM_THREADS=4 $PY -m om_sampling.runtime.api $E/job_$be.yaml --outdir $d --steps $n > $d.log 2>&1
    rc=$?; t1=$(date +%s.%N)
    echo "$(date +%T) job $be $n rc=$rc wall $(awk "BEGIN{print $t1 - $t0}") s; $(tail -1 $d.log | cut -c1-120)"
  done
done
for n in 5000 55000; do
  d=$E/plumed_$n; rm -rf $d
  t0=$(date +%s.%N)
  PLUMED_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=$PL:$PYTHONPATH $PY $E/plumed_opes.py $n $d > $d.log 2>&1
  rc=$?; t1=$(date +%s.%N)
  echo "$(date +%T) plumed $n rc=$rc wall $(awk "BEGIN{print $t1 - $t0}") s; $(tail -1 $d.log | cut -c1-160)"
done
# 3. equilibration
for s in closed open; do
  OMP_NUM_THREADS=4 $PY $E/equil.py $s > $E/equil_$s.log 2>&1
  echo "$(date +%T) equil $s rc=$?; $(tail -2 $PWD/experiments/2026-11-22_ptp1b_system/$s/equil.log | tr '\n' ' ')"
done
echo ALL_DONE
