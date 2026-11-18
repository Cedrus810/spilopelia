#!/usr/bin/env bash
# Smoke (183, 2080 Ti): PLUMED leg (openmm-plumed + PLUMED 2.10.1 all modules, experiments/2026-11-16_plumed_all),
# start H: 3000 steps in chunks of 1000, then the same command to 5000 (resume). PLUMED threads 8.
# Output smoke_183/plumed_H/, log smoke_183/plumed_H.log.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-16_sert_opes
P=experiments/2026-11-16_plumed_all
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PLUMED_NUM_THREADS=8
export PYTHONPATH=$P/build_all/python:src:$E
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
OUT=$E/smoke_183/plumed_H
$PY $E/sert_plumed.py H 3000 $OUT 1000
$PY $E/sert_plumed.py H 5000 $OUT 1000
echo SMOKE_DONE
