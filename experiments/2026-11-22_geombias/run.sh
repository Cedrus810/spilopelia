#!/usr/bin/env bash
# geomBiasKernel pow fast path (candidate, sm_120 build) vs 0.8.12 (hyd_path/build_v5): bitwise on the complex workload's
# CVs (diag_bitwise.py, all families) and the nsys of the complex workload (--no-metad --neighbor, 3000 steps).
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_geombias
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
cd $E
OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/experiments/2026-11-22_hyd_path/build_v5 $PY diag_bitwise.py $E/bw_0812.npz > bw_0812.log 2>&1; echo "0812 rc=$?"
OM_ES_MOLINK_MODULES=$E/build_powfast $PY diag_bitwise.py $E/bw_powfast.npz > bw_powfast.log 2>&1; echo "powfast rc=$?"
$PY -c "
import numpy as np
a, b = np.load('bw_0812.npz'), np.load('bw_powfast.npz')
print('powfast vs 0.8.12: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()), ' max|dE|', float(np.abs(a['E'] - b['E']).max()), ' max|dF|', float(np.abs(a['F'] - b['F']).max()))
"
cd /home/ruigengji/openmm-ES
export OM_ES_MOLINK_MODULES=$E/build_powfast
OUT=$E/nsys_powfast; mkdir -p $OUT
/usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
  $PY experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
$PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
head -1 $OUT/kernels.txt; grep -E "^geomBias" $OUT/kernels.txt
echo ALL_DONE
