#!/usr/bin/env bash
# fulda: bitwise_extra (walls, nested combine) of build_v2 vs build/molink (0.8.16) on the same card (181 was busy).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_bwx_fulda.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
OM_ES_MOLINK_MODULES=$PWD/build/molink $PY $E/bitwise_extra.py $E/bwxf_m0816.npz > $E/bwxf_m0816.log 2>&1
OM_ES_MOLINK_MODULES=$E/build_v2 $PY $E/bitwise_extra.py $E/bwxf_m0817v2.npz > $E/bwxf_m0817v2.log 2>&1
$PY $E/bitwise.py --compare $E/bwxf_m0816.npz $E/bwxf_m0817v2.npz
echo "=== done $(date '+%F %T')"
