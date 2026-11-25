#!/usr/bin/env bash
# fulda RTX 5090: for each v4 variant, bitwise vs 0.8.8 (diag_bitwise.py) and the nsys of the complex workload
# (--no-metad --neighbor, 3000 steps); one at a time (timing alone on the GPU).
set -o pipefail
cd /home/ruigengji/openmm-ES/experiments/2026-11-22_q6_csr
E=$PWD
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:/home/ruigengji/openmm-ES/src:/home/ruigengji/molink
for T in v4_f1c1 v4_f2c2 v4_f4c4 v4_f8c8; do
  export OM_ES_MOLINK_MODULES=$E/build_$T
  $PY diag_bitwise.py $E/bw_$T.npz > bw_$T.log 2>&1
  $PY -c "
import numpy as np
a, b = np.load('bw_088.npz'), np.load('bw_$T.npz')
print('$T vs 0.8.8: E bitwise', bool((a['E'] == b['E']).all()), ' F bitwise', bool((a['F'] == b['F']).all()), ' max|dF|', float(np.abs(a['F'] - b['F']).max()))
"
  OUT=$E/nsys_$T; mkdir -p $OUT
  /usr/local/bin/nsys profile -t cuda -o $OUT/complex --force-overwrite true --export sqlite \
    $PY /home/ruigengji/openmm-ES/experiments/2026-11-20_cvgraph/complex_workload.py --outdir $OUT/job --no-metad --neighbor --steps 3000 --checkpoint-every 20 > $OUT/console.log 2>&1
  $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $OUT/complex.sqlite --skip 500 > $OUT/kernels.txt 2>&1
  echo "$T: $(head -1 $OUT/kernels.txt)"; grep -E "^st(Force|Centre)Kernel" $OUT/kernels.txt
done
echo ALL_DONE
