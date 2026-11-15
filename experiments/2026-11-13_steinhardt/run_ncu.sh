#!/bin/bash
# ncu on the two Steinhardt kernels of build_v4 (q6 over 2000 water O, DHFR mixed; list mode), 2 launches each after
# skipping the warm-up. Needs GPU performance counters: RmProfilingAdminOnly=1 on 181 / fulda, so run it as root:
#   sudo bash experiments/2026-11-13_steinhardt/run_ncu.sh [list|all]
# Output: experiments/2026-11-13_steinhardt/ncu_181/q6w2000_<mode>.ncu-rep (+ _details.csv); owned by root.
set -euo pipefail
cd /home/ruigengji/openmm-ES
MODE=${1:-list}
E=experiments/2026-11-13_steinhardt
PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
export OMP_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src \
  OM_ES_MOLINK_MODULES=$PWD/$E/build_v4 LD_LIBRARY_PATH=/home/ruigengji/miniforge3/envs/openmm_dev/lib:${LD_LIBRARY_PATH:-}
O=$E/ncu_181; mkdir -p $O
/usr/bin/ncu --kernel-name regex:"stCentreKernel|stForceKernel" --launch-skip 60 --launch-count 2 \
  --set full -o $O/q6w2000_${MODE} -f $PY $E/prof_st.py $MODE
/usr/bin/ncu --import $O/q6w2000_${MODE}.ncu-rep --page details --csv > $O/q6w2000_${MODE}_details.csv
echo "done: $O/q6w2000_${MODE}.ncu-rep"
