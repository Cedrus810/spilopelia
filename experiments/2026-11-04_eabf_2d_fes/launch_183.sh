#!/bin/bash
# B-V6 launch on 183 (PLAN.md; waits for the user's "跑"). Rerunning the same script resumes every replica
# (pass a larger STEPS to extend, e.g. STEPS=24000000 ./launch_183.sh).
set -euo pipefail
cd /home/ruigengji/openmm-ES
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
D=experiments/2026-11-04_eabf_2d_fes
STEPS=${STEPS:-4000000}
mkdir -p "$D/runs"
for k in $(seq 0 31); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src setsid nohup "$PY" "$D/bv6_run.py" --replica "$k" \
      --steps "$STEPS" >> "$D/runs/r$k.log" 2>&1 < /dev/null &
  echo "$k $! $(hostname) $(date +%F_%T) steps=$STEPS" >> "$D/pids.txt"
done
