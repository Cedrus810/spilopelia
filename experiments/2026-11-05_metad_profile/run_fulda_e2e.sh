#!/bin/bash
# End-to-end strict WT-MetaD on DHFR (profile_run.py), RTX 5090 (fulda). Prepared 2026-11-05; the same script ran on
# 181 (run_molink*, run_torch). Backends molink / torch x checkpoint_every 20 / 1000 segments, 100,000 steps each
# (200 updates), one after the other on the one GPU. Minutes; not resumable (rerun from scratch). Output runs/<stamp>/.
# Waits for the user's go (fulda only with explicit consent).
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
D=experiments/2026-11-05_metad_profile
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OM_ES_TIMING=1
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
OUT=$D/runs/$(date +%Y%m%dT%H%M%S); mkdir -p $OUT
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
for ck in 20 1000; do
  for be in molink torch; do
    python $D/profile_run.py $be 100000 $OUT/${be}_ck$ck $ck > $OUT/${be}_ck$ck.log 2>&1 || echo "$be ck$ck exit=$?" >> $OUT/env.txt
    python $D/analyze_timing.py $OUT/${be}_ck$ck > $OUT/${be}_ck$ck.timing.log 2>&1 || true
  done
done
date -Is >> $OUT/env.txt
