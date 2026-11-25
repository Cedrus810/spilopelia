#!/usr/bin/env bash
# fulda: diag_bitwise.py with 0.8.8 (cvgraph build_v12) and 0.8.9 (build_v2), then the comparison.
set -o pipefail
cd /home/ruigengji/openmm-ES/experiments/2026-11-22_q6_csr
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4
OM_ES_MOLINK_MODULES=/home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/build_v12 $PY diag_bitwise.py $PWD/bw_088.npz > bw_088.log 2>&1; echo "088 rc=$?"
OM_ES_MOLINK_MODULES=$PWD/build_v2 $PY diag_bitwise.py $PWD/bw_089.npz > bw_089.log 2>&1; echo "089 rc=$?"
$PY -c "
import numpy as np
a, b = np.load('bw_088.npz'), np.load('bw_089.npz')
print('E 088', a['E'].tolist()); print('E 089', b['E'].tolist())
print('E bitwise equal:', bool((a['E'] == b['E']).all()), ' F bitwise equal:', bool((a['F'] == b['F']).all()),
      ' max|dF|:', float(np.abs(a['F'] - b['F']).max()), ' max|F|:', float(np.abs(a['F']).max()),
      ' nonzero force rows:', int((np.abs(a['F']).sum(-1) > 0).sum()))
"
echo BW_DONE
