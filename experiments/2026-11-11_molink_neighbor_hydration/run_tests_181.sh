#!/bin/bash
# Tests on 181 against the module in build_<tag> here and molink's neighbor-list build np-20261110T155946.
# usage: run_tests_181.sh <tag> [pytest args]
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
E=experiments/2026-11-11_molink_neighbor_hydration
TAG=${1:-v1}; shift || true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src \
  OM_ES_MOLINK_MODULES=$PWD/$E/build_$TAG
python -m pytest ${@:-tests/molink/test_molink_hydration_nlist.py} -s -p no:cacheprovider -q
echo "pytest exit=$?"
