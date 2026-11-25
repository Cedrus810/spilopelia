#!/bin/bash
# 183 (2080 Ti): B_open_s3 from checkpoint 4430000, 12,000 logged steps; finite-difference check of the MOLINK force
# whenever its max |F| > 5000 kJ/mol/nm (at most 200 checks). Fresh copy of the pilot2 outdir in fd/.
set -euo pipefail
cd /home/ruigengji/openmm-ES/experiments/2026-11-23_ptp1b_pilot2
R=/home/ruigengji/openmm-ES; B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B OM_ES_MOLINK_MODULES=$R/build/molink PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
P=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
N=$R/experiments/2026-11-23_ptp1b_nan
mkdir -p $N/fd
[ -d $N/fd/B_open_s3 ] || cp -r opes/B_open_s3 $N/fd/
echo "=== start $(date '+%F %T')"
$P -u $N/replay.py opes/B_open_s3.yaml --outdir $N/fd/B_open_s3 --steps 4442000 --fd-threshold 5000
echo "=== done $(date '+%F %T')"
