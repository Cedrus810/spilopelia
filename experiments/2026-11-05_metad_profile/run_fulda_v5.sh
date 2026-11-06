#!/bin/bash
# fulda (RTX 5090), 2026-11-06: V5 of docs/design_async_checkpoint.md, clean rerun (the 02:12 one overlapped a 181
# regression on NFS). Strict WT-MetaD on DHFR (profile_run.py, no cProfile), checkpoint every 20 segments, background vs
# synchronous checkpoint writing, molink and torch, interleaved; plus molink ck1000 as the steady-state reference.
# 100,000 steps each. Minutes; not resumable. Nothing else may run on 181 / NFS meanwhile.
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
D=experiments/2026-11-05_metad_profile
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OM_ES_TIMING=1
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
OUT=$D/runs/$(date +%Y%m%dT%H%M%S)_v5; mkdir -p $OUT
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $OUT/env.txt
for spec in "molink 20 async" "molink 20 sync" "torch 20 async" "torch 20 sync" "molink 20 sync" "molink 20 async" "molink 1000 async"; do
  set -- $spec
  tag=${1}_ck${2}_${3}_$(date +%H%M%S)
  python $D/profile_run.py $1 100000 $OUT/$tag $2 $3 noprofile > $OUT/$tag.log 2>&1; echo "$tag exit=$? $(date -Is)" >> $OUT/env.txt
done
date -Is >> $OUT/env.txt
