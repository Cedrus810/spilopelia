#!/bin/bash
# B-V6 v2 launch on 181 (PLAN.md; user 2026-11-04 "那么你用它。。。 但是 你给181 资源拉满": 38 replicas = 40 physical cores minus 2). Rerunning the same script resumes every replica
# (STEPS=... to extend).
set -euo pipefail
cd /home/ruigengji/openmm-ES
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
D=experiments/2026-11-04_eabf_2d_fes_v2
STEPS=${STEPS:-4000000}
mkdir -p "$D/runs"
NREP=${NREP:-38}
for k in $(seq 0 $((NREP - 1))); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src setsid nohup "$PY" "$D/bv6v2_run.py" --replica "$k" \
      --steps "$STEPS" >> "$D/runs/r$k.log" 2>&1 < /dev/null &
  echo "$k $! $(hostname) $(date +%F_%T) steps=$STEPS" >> "$D/pids.txt"
done
