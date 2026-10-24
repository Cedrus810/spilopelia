#!/bin/bash
# O-V4 launch on 183 (PLAN.md; user "丢给183 ... 同意", 2026-10-20). Rerunning the same script resumes every replica.
set -euo pipefail
cd /home/ruigengji/openmm-ES
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
D=experiments/2026-10-20_opes_fes
for k in $(seq 0 31); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src setsid nohup "$PY" "$D/o_v4_run.py" --replica "$k" \
      --steps 4000000 > "$D/runs/r$k.log" 2>&1 < /dev/null &
  echo "$k $! $(hostname) $(date +%F_%T)" >> "$D/pids.txt"
done
