#!/bin/bash
# Validation-matrix runner (docs/design_v1_tool.md §4, decision T11; the per-item pass table: docs/VALIDATION.md).
#
#   tests/run_matrix.sh {cpu|plumed|gpu|crash|all} [extra pytest args...]
#
# Groups (every test file carries its group(s) as module-level pytest marks; adding a mark adds the file):
#   cpu   — quick CPU-only correctness (Reference platform; no plumed4dev, no GPU) — runs on any node
#   plumed— PLUMED oracle comparisons (plumed4dev + mpirun; 181 only, GLIBC 2.43+)
#   gpu   — CUDA GPU + CUDA Graphs (181)
#   crash — crash-recovery / fault injection
#   all   — every test, no marker filter
# Run inside an environment with openmm + openmm-torch (openmm_dev), or point PYTHON at it:
#   PYTHON=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python tests/run_matrix.sh cpu
# The run log lands in tests/_out/matrix_<date>_<group>.log. The plumed group needs
# LD_LIBRARY_PATH=<repo>/plumed4dev/lib (set here, appended to what the caller had).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 ]]; then
  echo "usage: tests/run_matrix.sh {cpu|plumed|gpu|crash|all} [extra pytest args...]" >&2
  exit 2
fi
GROUP="$1"
shift
export LD_LIBRARY_PATH="$PWD/plumed4dev/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY="${PYTHON:-python}"
mkdir -p tests/_out
LOG="tests/_out/matrix_$(date +%Y-%m-%d_%H%M%S)_${GROUP}.log"
if [[ "$GROUP" == "all" ]]; then
  CMD=("$PY" -m pytest tests -s -p no:cacheprovider "$@")
else
  CMD=("$PY" -m pytest tests -m "$GROUP" -s -p no:cacheprovider "$@")
fi
echo "run_matrix ${GROUP}: ${CMD[*]}"
echo "log: $LOG"
"${CMD[@]}" 2>&1 | tee "$LOG"
