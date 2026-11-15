#!/bin/bash
# tests/molink (fulda) against the default module directory build/molink/ (after the swap to the newest build (0.8.4 = build_v7 at 18:42, 0.8.5 = build_v8 at 19:36, user "可以" / "换到最新的"); molink ldr build)
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
unset OM_ES_MOLINK_MODULES
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
python -m pytest ${@:-tests/molink} -s -p no:cacheprovider -q
echo "pytest exit=$?"
