#!/usr/bin/env bash
# PLAN.md #2 / #3 again with every input and output on fulda's local disk (user 2026-11-22 "直接拷贝过去 重新测";
# the first try's job timings were dominated by NFS write stalls - someone was computing on the login node).
# Code, Python env and builds stay on NFS (read once at start-up). Run from the local copy of this directory.
set -o pipefail
E=$(cd "$(dirname "$0")" && pwd)
R=/home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
PL=$R/experiments/2026-11-16_plumed_all/build_all/python
export MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink
export OM_ES_MOLINK_MODULES=$R/build/molink
cd $E
echo "$(date +%T) start; GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
for be in molink torch; do
  for n in 5000 55000; do
    d=$E/job_${be}_$n; rm -rf $d
    t0=$(date +%s.%N)
    OMP_NUM_THREADS=4 $PY -m om_sampling.runtime.api $E/job_$be.yaml --outdir $d --steps $n > $d.log 2>&1
    rc=$?; t1=$(date +%s.%N)
    echo "$(date +%T) job $be $n rc=$rc wall $(awk "BEGIN{print $t1 - $t0}") s; $(grep 'steps/s\|sidecar summary' $d.log | tr '\n' ' ' | cut -c1-400)"
  done
done
for n in 5000 55000; do
  d=$E/plumed_$n; rm -rf $d
  t0=$(date +%s.%N)
  PLUMED_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PL:$PYTHONPATH $PY $E/plumed_opes.py $n $d > $d.log 2>&1
  rc=$?; t1=$(date +%s.%N)
  echo "$(date +%T) plumed $n rc=$rc wall $(awk "BEGIN{print $t1 - $t0}") s; $(tail -1 $d.log | cut -c1-160)"
done
for s in closed open; do
  OMP_NUM_THREADS=4 $PY $E/equil.py $s > $E/equil_$s.log 2>&1
  echo "$(date +%T) equil $s rc=$?; $(tail -2 $E/../2026-11-22_ptp1b_system/$s/equil.log | tr '\n' ' ')"
done
echo ALL_DONE
