#!/usr/bin/env bash
# 181: bitwise of build_v9 (v4 + block_reduce compile-time value count) vs build/molink (0.8.16) on the same card;
# the 0.8.16 references bw181_m0816.npz / bwx181_m0816.npz are from run_bw181.sh (12:23, build/molink unchanged since).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_bw181_v9.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
OM_ES_MOLINK_MODULES=$E/build_v9 $PY $E/bitwise.py $E/bw181_m0819v9.npz > $E/bw181_m0819v9.log 2>&1
OM_ES_MOLINK_MODULES=$E/build_v9 $PY $E/bitwise_extra.py $E/bwx181_m0819v9.npz > $E/bwx181_m0819v9.log 2>&1
$PY $E/bitwise.py --compare $E/bw181_m0816.npz $E/bw181_m0819v9.npz
$PY $E/bitwise.py --compare $E/bwx181_m0816.npz $E/bwx181_m0819v9.npz
echo "=== done $(date '+%F %T')"
