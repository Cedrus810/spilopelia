#!/bin/bash
# ncu of the hydration kernels (hydKernel, hydMaskKernel, hydSoluteKernel), module 0.8.13 (build/molink), list mode,
# DHFR hydration CV only (7023 water O x 256 solute heavy atoms, r_on 0.325 / r_off 0.375 nm), 600 steps.
# GPU counters need admin on fulda (RmProfilingAdminOnly 1):   sudo bash run_ncu.sh   on fulda.
# Python = the NFS openmm_dev (root cannot enter /home/canna, 2026-11-20). Writes /dev/shm/om_es-ncu-hyd/; the Claude
# window copies the report into this directory.
set -euo pipefail
NCU=/opt/nvidia/nsight-compute/2026.3.1/ncu
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
WL=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/complex_workload.py
O=/dev/shm/om_es-ncu-hyd
rm -rf "$O"; mkdir -p "$O"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
"$NCU" --target-processes all --kernel-name regex:"hydKernel|hydMaskKernel|hydSoluteKernel" --launch-skip 60 --launch-count 6 \
    --set full -o "$O/hyd" -f \
    "$PY" "$WL" --outdir "$O/job" --cvs hyd --no-metad --neighbor --steps 600 --checkpoint-every 20 > "$O/console.log" 2>&1
REP=$(ls "$O"/hyd.ncu-rep* 2>/dev/null | head -1)
[ -n "$REP" ] && { "$NCU" --import "$REP" --page details --csv > "$O/hyd_details.csv" 2>&1 || true; "$NCU" --import "$REP" --page raw --csv > "$O/hyd_raw.csv" 2>&1 || true; }
chmod -R a+rX "$O"
echo "done: $O"
