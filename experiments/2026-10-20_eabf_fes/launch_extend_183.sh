#!/bin/bash
# A-V4 extension to 48 ns on 183 (user 2026-10-20 evening: "丢到183"). Resumes each replica from its checkpoint; rerun to resume again.
set -euo pipefail
cd /home/ruigengji/openmm-ES
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
D=experiments/2026-10-20_eabf_fes
for k in $(seq 0 31); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src setsid nohup "$PY" "$D/av4_run.py" --replica "$k" \
      --steps 24000000 > "$D/runs/r$k.ext.log" 2>&1 < /dev/null &
  echo "$k $! $(hostname) $(date +%F_%T)" >> "$D/pids.txt"
done
