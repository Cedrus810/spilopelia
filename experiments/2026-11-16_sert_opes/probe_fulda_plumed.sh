#!/usr/bin/env bash
# fulda: PLUMED leg speed only (user 2026-11-16: "fulda PLUMED 到底多块 你看看 我心里有个数"): start H, 1000 steps in
# chunks of 500, PLUMED 16 threads (as planned for run_1ns.sh). Output probe_fulda/plumed_H_t16/.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-16_sert_opes
P=experiments/2026-11-16_plumed_all
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PLUMED_NUM_THREADS=16 PYTHONPATH=$P/build_all/python:src:$E
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python $E/sert_plumed.py H 1000 $E/probe_fulda/plumed_H_t16 500
echo PROBE_DONE
