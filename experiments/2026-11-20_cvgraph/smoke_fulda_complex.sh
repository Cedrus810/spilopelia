#!/usr/bin/env bash
# Smoke (fulda, RTX 5090): complex_workload.py, MOLINK 0.8.8 (build_v11: nested combine; 0.8.7 refuses it), 2000 steps, then the same command to 3000
# (resume). Output smoke_fulda_complex/. Launched with setsid nohup; PID in pids_fulda.txt.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-20_cvgraph
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/$E/build_v11
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
$PY $E/complex_workload.py --outdir $E/smoke_fulda_complex_v2 --steps 2000
$PY $E/complex_workload.py --outdir $E/smoke_fulda_complex_v2 --steps 3000
echo SMOKE_DONE
