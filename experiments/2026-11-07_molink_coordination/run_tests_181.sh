#!/bin/bash
# M3 coordination tests on 181 against the module built into this directory (build/molink/ untouched)
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
E=experiments/2026-11-07_molink_coordination
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src \
  OM_ES_MOLINK_MODULES=$PWD/$E/build_v2
python -m pytest ${@:-tests/molink/test_molink_pairs.py} -s -p no:cacheprovider -q
echo "pytest exit=$?"
