#!/usr/bin/env bash
# RV4: nsys of the complex workload after O1 (same settings as 2026-11-22_q6_csr/nsys_v5: --no-metad --neighbor, 3000 steps,
# --checkpoint-every 20), fulda RTX 5090, canna python; molink's analyze_profile.py (skip 500).
set -o pipefail
unset OM_ES_MOLINK_MODULES
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_readout
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT=$E/nsys_o1b; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
echo "nsys rc=$?"
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
head -1 $OUT/kernels.txt
echo ALL_DONE
