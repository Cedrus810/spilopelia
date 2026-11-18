#!/usr/bin/env bash
# Smoke (183, 2080 Ti): our leg, MOLINK + hydration neighbour list, start H: 3000 steps, then the same command to 5000
# (resume). Output smoke_183/molink_H/, log smoke_183/molink_H.log.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-16_sert_opes
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:$E
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
mkdir -p $E/smoke_183
OUT=$E/smoke_183/molink_H
$PY $E/sert_ours.py molink H 3000 $OUT 2
$PY $E/sert_ours.py molink H 5000 $OUT 2
echo SMOKE_DONE
