#!/bin/bash
# V-T2/V-T3 ala2 part (docs/DELIVERY_2026-10-27_v1_tool.md §6), 181 CUDA. Re-running resumes/skips (api resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
E=experiments/2026-10-28_v1_validation
export PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "== umbrella --windows 0 --steps 2000"
$PY examples/ala2_phi_psi/umbrella.py configs/ala2_umbrella.yaml --outdir $E/ala2_us --windows 0 --steps 2000
echo "== wtmetad --steps 600 --walkers 3"
$PY examples/wtmetad_single_walker/wtmetad.py configs/ala2_wtmetad.yaml --outdir $E/ala2_wtmetad_w3 --steps 600 --walkers 3
echo "== ALL DONE"
