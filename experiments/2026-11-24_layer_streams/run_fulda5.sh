#!/usr/bin/env bash
# fulda RTX 5090 (2026-11-24 pm): v5 (v4 + block_reduce compile-time value count). Bitwise vs 0.8.16 on this card
# (references bwf3_m0816*.npz from run_fulda3.sh, build/molink unchanged since), then nsys of v4 and v5 in the same
# session on v1_C1 (6-atom RMSD), v7_C3_pathmsd, v8_C5. Writes its PID.
set -o pipefail
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') run_fulda5.sh" >> $E/pids.txt
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$B/python:src:/home/ruigengji/molink
echo "=== bitwise $(date '+%T')"
OM_ES_MOLINK_MODULES=$E/build_v5 $PY $E/bitwise.py $E/bwf5_m0817v5.npz > $E/bwf5_m0817v5.log 2>&1
OM_ES_MOLINK_MODULES=$E/build_v5 $PY $E/bitwise_extra.py $E/bwxf5_m0817v5.npz > $E/bwxf5_m0817v5.log 2>&1
$PY $E/bitwise.py --compare $E/bwf3_m0816.npz $E/bwf5_m0817v5.npz
$PY $E/bitwise.py --compare $E/bwxf3_m0816.npz $E/bwxf5_m0817v5.npz
V=/home/ruigengji/openmm-ES/experiments/2026-11-22_geombias_split
for v in v1_C1 v7_C3_pathmsd v8_C5; do
  for t in m0817v4:$E/build_v4 m0817v5:$E/build_v5; do
    n=${t%%:*}; m=${t#*:}
    d=$E/nsys5/$n/$v; mkdir -p $d
    OM_ES_MOLINK_MODULES=$m /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite $PY -c "
import json
from om_sampling import bench
print(json.dumps(bench.worker({'config': '$V/$v.yaml', 'mode': 'time', 'leg': 'molink', 'precision': 'mixed',
                               'legdir': '$d', 'steps': 3000, 'warmup': 300, 'chunk': 3000, 'round': 0})))" > $d/run.log 2>&1
    $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 300 > $d/kernels.txt 2>&1
    echo "$n $v: $(head -1 $d/kernels.txt) | $(grep -E '^msd' $d/kernels.txt | awk '{printf "%s %s  ", $1, $3}')"
  done
done
echo "=== done $(date '+%F %T')"
