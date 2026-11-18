#!/usr/bin/env bash
# One GPU node (PBS or fulda): the same SERT 2D OPES, start H, 1 ns (500,000 steps) on each leg, one
# after the other on the same card (user 2026-11-16: "公平起见。。。 就要大家一人都要 1ns"):
#   1. MOLINK + hydration neighbour list   2. TorchForce   3. openmm-plumed (PLUMED 2.10.1 all modules, 16 threads)
# TorchForce kept (user 2026-11-16: first "2  完全没必要啊。。。", then "留着  ② TorchForce"). Run on a PBS node once the user's node is free (user: "等我那面节点跑完东西丢pbs上吧").
# Re-running the same command resumes each leg from its checkpoint and skips finished legs. Logs <subdir>/<leg>.log.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-16_sert_opes
P=experiments/2026-11-16_plumed_all
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
STEPS=500000
O=$E/${1:?usage: run_1ns.sh <output subdir, e.g. run_yayoi30>}
mkdir -p $O
echo "start $(date -Is) $(hostname)" >> $O/progress.txt
for leg in molink torch; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B \
    PYTHONPATH=$B/python:src:$E $PY $E/sert_ours.py $leg H $STEPS $O/${leg}_H 20 >> $O/${leg}.log 2>&1
  echo "$leg done $(date -Is)" >> $O/progress.txt
done
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PLUMED_NUM_THREADS=16 PYTHONPATH=$P/build_all/python:src:$E \
  $PY $E/sert_plumed.py H $STEPS $O/plumed_H 5000 >> $O/plumed.log 2>&1
echo "plumed done $(date -Is)" >> $O/progress.txt
