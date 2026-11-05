#!/bin/bash
# B-V6 smoke on 183: one replica, segment 50 and segment 10, 20000 steps each; steps/s (no plan needed: smoke, §4.2).
set -euo pipefail
cd /home/ruigengji/openmm-ES
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
D=experiments/2026-11-04_eabf_2d_fes
for seg in 50 10; do
  rm -rf "$D/smoke/seg$seg"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src "$PY" "$D/bv6_run.py" --replica 0 --steps 20000 --seg "$seg" \
      --outdir "$D/smoke/seg$seg" > "$D/smoke_seg$seg.log" 2>&1
done
echo smoke done
