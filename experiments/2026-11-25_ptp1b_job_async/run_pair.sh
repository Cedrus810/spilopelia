#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-25, user "好的 跑"): PTP1B C3 + frozen harmonic + OPES(dwpd, rwpd) full api.Job, MOLINK leg,
# module build/molink (0.8.19), molink async build 204854; run.molink_async false vs true, alternating, 3 rounds,
# 5,000 and 55,000 steps. All inputs / outputs on fulda's local disk (the 11-22 local copy of the PTP1B system).
# Resumable: a job whose timing line exists is skipped. Writes its PID.
set -o pipefail
R=/home/ruigengji/openmm-ES
N=$R/experiments/2026-11-25_ptp1b_job_async          # NFS copy (scripts, results copied back)
L=/home/cyanus/openmm-ES_local/experiments/2026-11-25_ptp1b_job_async
mkdir -p $L
echo "$$ $(hostname) $(date '+%F %T') run_pair.sh" >> $N/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$R/build/molink
BASE=/home/cyanus/openmm-ES_local/experiments/2026-11-22_bench_ptp1b_v2/job_molink.yaml
for m in sync async; do
  [ -f $L/job_$m.yaml ] || sed "s/^  cv_sharing: true$/  cv_sharing: true\n  molink_async: $([ $m = async ] && echo true || echo false)/" $BASE > $L/job_$m.yaml
done
grep -c "molink_async" $L/job_sync.yaml $L/job_async.yaml
echo "=== start $(date '+%F %T'); module $(strings $R/build/molink/libost_geom_bias.so | grep -o '"version":"[0-9.]*"' | head -1); GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
for rep in 1 2 3; do
  for m in sync async; do
    for n in 5000 55000; do
      d=$L/${m}_${n}_r$rep
      if grep -q '^TIMING' $d.log 2>/dev/null; then echo "skip $d"; continue; fi
      rm -rf $d
      $PY $N/job_timed.py $L/job_$m.yaml $d $n > $d.log 2>&1
      echo "$(date +%T) $m $n r$rep: $(grep '^TIMING' $d.log) | $(grep -E 'steps/s' $d.log | tail -1 | cut -c1-120)"
    done
  done
done
grep -h '^TIMING' /dev/null
for f in $L/*_r[123].log; do echo "$(basename $f .log) $(grep '^TIMING' $f)"; done > $N/timings.txt
cp $L/job_sync.yaml $L/job_async.yaml $N/
echo "=== done $(date '+%F %T')"
