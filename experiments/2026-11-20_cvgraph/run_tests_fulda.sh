#!/usr/bin/env bash
# fulda (RTX 5090; user 2026-11-20 "就避开 181"): CVGraph tests with module 0.8.8 (default build_v12).
set -euo pipefail
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
# module directory: the caller's OM_ES_MOLINK_MODULES, default build_v12 (0.8.8 = S6 + S2; build_v11 had S6 only)
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=${OM_ES_MOLINK_MODULES:-/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/build_v12}
echo "modules: $OM_ES_MOLINK_MODULES"
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest ${TESTS:-tests/molink/test_molink_cvgraph.py} -s -p no:cacheprovider -W ignore::DeprecationWarning ${PYTEST_ARGS:-}
echo TESTS_DONE
