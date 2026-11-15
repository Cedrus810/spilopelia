#!/bin/bash
# tests/molink (fulda) against the default module directory build/molink/ (after the 0.8.3 = build_v6 swap, 2026-11-13 23:52, user "可以"; molink ldr build)
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
unset OM_ES_MOLINK_MODULES
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
python -m pytest ${@:-tests/molink} -s -p no:cacheprovider -q
echo "pytest exit=$?"
