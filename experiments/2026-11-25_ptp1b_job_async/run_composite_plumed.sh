#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-25, user "可以 然乎 整体最后再和 plumed  对一遍看看速度啊？"):
#  1. PTP1B composite job (OPES(dwpd, rwpd) pace 500 + OPES(spdfg) pace 1000 + upper wall; the 11-23 composite smoke
#     config with the fulda-local System) on MOLINK, run.molink_async false / true alternating, 3 rounds, 55,000 steps;
#  2. PLUMED (openmm-plumed, plumed_all build) on the same C3 + OPES job and the composite job, 55,000 steps,
#     PLUMED_NUM_THREADS 1 and 8.
# Module build/molink (0.8.19), molink async build 204854; all inputs / outputs on fulda's local disk. Resumable (a
# job with a timing line is skipped). Writes its PID.
set -o pipefail
R=/home/ruigengji/openmm-ES
N=$R/experiments/2026-11-25_ptp1b_job_async
L=/home/cyanus/openmm-ES_local/experiments/2026-11-25_ptp1b_job_async
echo "$$ $(hostname) $(date '+%F %T') run_composite_plumed.sh" >> $N/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
PL=$R/experiments/2026-11-16_plumed_all/build_all/python
export MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$R/build/molink
SYS=/home/cyanus/openmm-ES_local/experiments/2026-11-22_ptp1b_system/closed
for m in sync async; do
  [ -f $L/comp_$m.yaml ] || sed -e "s|/home/ruigengji/openmm-ES/experiments/2026-11-22_ptp1b_system/closed|$SYS|" \
    -e "s/^  force_backend: molink$/  force_backend: molink\n  molink_async: $([ $m = async ] && echo true || echo false)/" \
    $R/experiments/2026-11-23_ptp1b_composite_smoke/composite_closed.yaml > $L/comp_$m.yaml
done
grep -c "molink_async\|$SYS" $L/comp_sync.yaml $L/comp_async.yaml
echo "=== start $(date '+%F %T'); module $(strings $R/build/molink/libost_geom_bias.so | grep -o '"version":"[0-9.]*"' | head -1); GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
for rep in 1 2 3; do
  for m in sync async; do
    d=$L/comp_${m}_55000_r$rep
    if grep -q '^TIMING' $d.log 2>/dev/null; then echo "skip $d"; continue; fi
    rm -rf $d
    OMP_NUM_THREADS=8 $PY $N/job_timed.py $L/comp_$m.yaml $d 55000 > $d.log 2>&1
    echo "$(date +%T) composite $m r$rep: $(grep '^TIMING' $d.log) | $(grep -E 'steps/s' $d.log | tail -1 | cut -c1-120)"
  done
done
for job in job_sync comp_sync; do
  for th in 1 8; do
    d=$L/plumed_${job%_sync}_t$th
    if grep -q '^TIMING' $d.log 2>/dev/null; then echo "skip $d"; continue; fi
    rm -rf $d
    PLUMED_NUM_THREADS=$th OMP_NUM_THREADS=$th PYTHONPATH=$PL:$PYTHONPATH $PY $N/plumed_job.py $L/$job.yaml 55000 $d > $d.log 2>&1
    echo "$(date +%T) plumed ${job%_sync} threads $th: $(grep '^TIMING' $d.log | cut -c1-220) $(grep -i 'error' $d.log | tail -1 | cut -c1-200)"
  done
done
for f in $L/comp_*_r[123].log $L/plumed_*.log; do echo "$(basename $f .log) $(grep '^TIMING' $f)"; done > $N/timings_composite_plumed.txt
cp $L/comp_sync.yaml $L/comp_async.yaml $N/
echo "=== done $(date '+%F %T')"
