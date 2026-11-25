#!/usr/bin/env bash
# fulda, CPU only (Reference platform): tests/api after the CVGraph api changes (run.cv_sharing, run.json cvgraph record).
set -euo pipefail
cd /home/ruigengji/openmm-ES
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=src:/home/ruigengji/molink CUDA_VISIBLE_DEVICES=""
/home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest tests/api -q -p no:cacheprovider -W ignore::DeprecationWarning
echo TESTS_DONE
