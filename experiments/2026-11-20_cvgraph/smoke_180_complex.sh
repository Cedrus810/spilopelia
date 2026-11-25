#!/usr/bin/env bash
# Smoke of complex_workload.py after R2 (180 = kasuga, RTX 2080 Ti, python /home/canna/... local copy; molink window's
# request 2026-11-20 evening). A: --no-metad (MOLINK path A only, no Sidecar), 3000 steps, progress/checkpoint every
# segment (500 steps). B: with the MetaD table (strict Sidecar through the R2 runner / molink worker), 2000 steps.
# Outputs smoke_180_complex/{A_nometad,B_metad}/ ; one launch, PID in pids_180.txt.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-20_cvgraph
O=$E/smoke_180_complex
mkdir -p $O
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
$PY $E/complex_workload.py --outdir $O/A_nometad --no-metad --steps 3000 --checkpoint-every 1 > $O/A_nometad.log 2>&1
echo "A rc=$?"
$PY $E/complex_workload.py --outdir $O/B_metad --steps 2000 --checkpoint-every 1 > $O/B_metad.log 2>&1
echo "B rc=$?"
echo SMOKE_DONE
