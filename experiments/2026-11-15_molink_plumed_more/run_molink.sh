#!/bin/bash
# fulda: MOLINK phase of parity2.py for both cases; module = build/molink (default path, 0.8.6 since 2026-11-15 15:55).
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src
for c in protein dhfr; do python experiments/2026-11-15_molink_plumed_more/parity2.py molink $c; echo "$c exit=$?"; done
