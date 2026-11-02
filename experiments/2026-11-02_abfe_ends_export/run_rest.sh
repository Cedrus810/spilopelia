#!/usr/bin/env bash
set -eo pipefail
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/ABFE_IBS/ABFE_IBS/experiments/2026-11-01_hsp90_25_w3_hydration_opes
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh; mamba activate openmm_dev
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src:$B
python experiments/2026-11-02_abfe_ends_export/export_ends.py $B prod/rep3_s0 prod/rep1_s5 prod/rep3_s5 \
  prod_ms/rep1H_rep1_w2_s0 prod_ms/rep1H_rep1_w4_s0 prod_ms/rep1H_rep2_w2_s0 prod_ms/rep1H_rep2_w3_s0 \
  prod_ms/rep1H_rep2_w4_s0 prod_ms/rep1H_rep3_w2_s0 prod_ms/rep1H_rep3_w3_s0 prod_ms/rep1H_rep3_w4_s0 \
  prod_ms/rep3H_rep1_w3_s0
