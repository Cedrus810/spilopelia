#!/usr/bin/env bash
# 181: bitwise of build_v2 (0.8.17 + hydKernel prefilter / skips) vs build/molink (0.8.16); no timing here.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_bw181.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
declare -A MOD=([m0816]=$PWD/build/molink [m0817v2]=$E/build_v2)
for t in m0816 m0817v2; do
  OM_ES_MOLINK_MODULES=${MOD[$t]} $PY $E/bitwise.py $E/bw181_$t.npz > $E/bw181_$t.log 2>&1
  OM_ES_MOLINK_MODULES=${MOD[$t]} $PY $E/bitwise_extra.py $E/bwx181_$t.npz > $E/bwx181_$t.log 2>&1
done
$PY $E/bitwise.py --compare $E/bw181_m0816.npz $E/bw181_m0817v2.npz
$PY $E/bitwise.py --compare $E/bwx181_m0816.npz $E/bwx181_m0817v2.npz
echo "=== done $(date '+%F %T')"
