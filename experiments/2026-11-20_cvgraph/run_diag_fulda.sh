#!/usr/bin/env bash
set -euo pipefail
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:tests OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/build_v11
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python experiments/2026-11-20_cvgraph/diag_resume.py
