#!/bin/bash
# compare_nl.py on one node; output dir $1 (env.txt: host / GPU / load). Usage: run_compare.sh OUTDIR [args]
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u                                      # after activate (conda's activate.d scripts use unset variables)
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
E=experiments/2026-11-11_molink_neighbor_hydration
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$PWD/$E/build_v1
export PYTHONPATH=$B/python:src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
O=$1; shift; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
python -u $E/compare_nl.py --out $O "$@" > $O/run.out 2>&1
echo "exit=$? $(date -Is)" >> $O/env.txt
