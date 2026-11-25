#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-25, user "可以"): nsys of the full api.Job, composite (sync / async) and C3 + OPES (sync /
# async), 11,000 steps each (first 1,000 skipped in the analysis), to see where the composite job's extra ~44 us/step go
# (several MOLINKForces). Same configs / builds as run_pair.sh / run_composite_plumed.sh. Writes its PID.
set -o pipefail
R=/home/ruigengji/openmm-ES
N=$R/experiments/2026-11-25_ptp1b_job_async
L=/home/cyanus/openmm-ES_local/experiments/2026-11-25_ptp1b_job_async
echo "$$ $(hostname) $(date '+%F %T') run_nsys_jobs.sh" >> $N/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/async-20261124T204854/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$R/build/molink
for c in comp_sync comp_async job_sync job_async; do
  d=$L/nsys_$c; rm -rf $d; mkdir -p $d
  /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite \
    $PY $N/job_timed.py $L/$c.yaml $d/run 11000 > $d/run.log 2>&1
  $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 1000 > $d/kernels.txt 2>&1
  $PY $N/../2026-11-24_layer_streams/nsys_async/timeline.py $d/prof.sqlite > $d/timeline.txt 2>&1
  mkdir -p $N/nsys_jobs/$c && cp $d/kernels.txt $d/timeline.txt $N/nsys_jobs/$c/
  echo "$(date +%T) $c: $(head -1 $d/kernels.txt)"
done
echo "=== done $(date '+%F %T')"
