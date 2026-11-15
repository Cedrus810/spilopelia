#!/bin/bash
# LOCAL_Q (A6 step 2, docs/design_steinhardt.md §6): pytest on this host (fulda: user 2026-11-13 "181 再干别的。。。直接 fulda").
# usage: run_tests.sh <log name> <pytest args...>    [ST_BUILD=<module dir under experiments/2026-11-13_steinhardt>]
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
LOG=experiments/2026-11-14_local_q/$1; shift
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
[[ -n "${ST_BUILD:-}" ]] && export OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-13_steinhardt/$ST_BUILD
python -m pytest "$@" -s -p no:cacheprovider -q > $LOG 2>&1
echo "pytest exit=$?" >> $LOG
