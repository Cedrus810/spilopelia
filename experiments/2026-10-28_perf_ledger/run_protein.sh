#!/bin/bash
# Protein ledgers on fulda (RTX 5090), DHFR then Src; 10 rounds x 2000 steps. Not resumable (short).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:tests OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for s in dhfr src; do
  /home/ruigengji/miniforge3/envs/openmm_dev/bin/python experiments/2026-10-28_perf_ledger/ledger_protein.py \
    --system $s --out experiments/2026-10-28_perf_ledger/run1 --rounds 10 --steps 2000 --warmup 500
done
echo "ALL DONE"
