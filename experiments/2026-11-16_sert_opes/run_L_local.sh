#!/usr/bin/env bash
# fulda: continue the L production on fulda local disk (user 2026-11-17: "继续继续", after NFS made the background
# checkpoint rename fail at step 12,700,000). First call copies prod_fulda/molink_L (~60 MB) to $LOCAL once; every call
# runs the same api.Job command there (resumes from its newest checkpoint). Copy back to the project when finished:
#   cp -a $LOCAL/. <project>/experiments/2026-11-16_sert_opes/prod_fulda/molink_L_local/
set -euo pipefail
E=/home/ruigengji/openmm-ES/experiments/2026-11-16_sert_opes
LOCAL=/home/cyanus/openmm-ES_local/sert_opes/molink_L
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
if [ ! -d "$LOCAL" ]; then
  mkdir -p "$(dirname "$LOCAL")"
  cp -a "$E/prod_fulda/molink_L" "$LOCAL.copying"
  mv "$LOCAL.copying" "$LOCAL"
  echo "copied $(date -Is)" >> "$LOCAL/../progress_local.txt"
fi
cd /home/ruigengji/openmm-ES
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src:$E \
  /home/ruigengji/miniforge3/envs/openmm_dev/bin/python $E/sert_ours.py molink L 25000000 "$LOCAL" 20 >> "$LOCAL/../L_local.log" 2>&1
echo "L done $(date -Is)" >> "$LOCAL/../progress_local.txt"
