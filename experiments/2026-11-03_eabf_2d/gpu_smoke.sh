#!/bin/bash
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PYTHONPATH=src:tests python experiments/2026-11-03_eabf_2d/gpu_smoke_eabf2d.py
