#!/usr/bin/env bash
# fulda: MOLINK production, SERT 2D OPES (OuterUS round-1 input), starts H then L, 50 ns each (25,000,000 steps, as
# OuterUS round 1 with TorchForce), to compare Leu434 dF(trans - g-) with OuterUS (+3.23 / +2.42 kT). User 2026-11-17: "那就跑".
# Re-running the same command resumes (api.Job checkpoints every 20 segments) and skips a finished start. Logs prod_fulda/<start>.log.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-16_sert_opes
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
O=$E/prod_fulda
mkdir -p $O
for s in H L; do
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src:$E \
    /home/ruigengji/miniforge3/envs/openmm_dev/bin/python $E/sert_ours.py molink $s 25000000 $O/molink_$s 20 >> $O/$s.log 2>&1
  echo "$s done $(date -Is)" >> $O/progress.txt
done
