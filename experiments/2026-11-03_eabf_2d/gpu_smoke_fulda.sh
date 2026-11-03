#!/bin/bash
# B-V5 on fulda (RTX 5090, sm_120; user 2026-11-04 "5090 的 fulda空出来了 你可以赶紧去试验"): the same 2D eABF GPU smoke,
# outputs with suffix _fulda.
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 SMOKE_TAG=_fulda
{ hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; date -Is; } > experiments/2026-11-03_eabf_2d/gpu_smoke_fulda_env.txt
PYTHONPATH=src:tests python experiments/2026-11-03_eabf_2d/gpu_smoke_eabf2d.py
