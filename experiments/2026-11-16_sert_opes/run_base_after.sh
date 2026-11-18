#!/usr/bin/env bash
# fulda: after run_1ns.sh (PID given) exits, plain MD 1 ns on the same card (user 2026-11-16: "加一个 正常 md 运行速度").
# Waits instead of running now so the three timed legs are not disturbed. Output run_fulda/base_H/, log run_fulda/base.log.
set -euo pipefail
WAIT_PID=$1
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-16_sert_opes
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src:$E /home/ruigengji/miniforge3/envs/openmm_dev/bin/python \
  $E/sert_base.py H 500000 $E/run_fulda/base_H 10000 >> $E/run_fulda/base.log 2>&1
echo "base done $(date -Is)" >> $E/run_fulda/progress.txt
