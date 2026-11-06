#!/bin/bash
# fulda (RTX 5090), 2026-11-07 (user: "可以 看一眼"): locate the +8-13 s before the MD loop seen in 3 of 10 runs of
# runs/20261107_rep. Same rotation as run_fulda_rep.sh (M T P / T P M / P M T) so the neighbouring-process pattern is kept,
# but shorter: ours 20,000 steps via prestart_timing.py (stage timestamps -> <run>/prestart.json); PLUMED plumed_e2e.py
# 3 x 5,000 steps (only there as the neighbour). Smoke: smoke_prestart_181/ (181). Resumable (skips finished runs).
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261104T163859/cuda
P=experiments/2026-10-30_openmm_plumed
D=experiments/2026-11-05_metad_profile
export OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:tests:$P/build_portable/python
export LD_LIBRARY_PATH=$PWD/$P/plumed_portable/lib:${LD_LIBRARY_PATH:-}
OUT=$D/runs/20261107_prestart; mkdir -p $OUT
R=${R:-8}
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $OUT/env.txt
orders=("M T P" "T P M" "P M T")
for r in $(seq 1 $R); do
  for c in ${orders[$(( (r - 1) % 3 ))]}; do
    case $c in
      M|T)
        be=$([ $c = M ] && echo molink || echo torch); tag=r${r}_${be}
        if [[ -f $OUT/$tag/prestart.json && -f $OUT/$tag/times.json ]]; then echo "skip $tag" >> $OUT/env.txt; continue; fi
        rm -rf $OUT/$tag
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OM_ES_TIMING=1 \
          python $D/prestart_timing.py $be 20000 $OUT/$tag 20 async noprofile > $OUT/$tag.log 2>&1
        echo "$tag exit=$? $(date -Is)" >> $OUT/env.txt ;;
      P)
        tag=r${r}_plumed_t8
        if [[ -f $OUT/$tag/result.json ]]; then echo "skip $tag" >> $OUT/env.txt; continue; fi
        rm -rf $OUT/$tag
        PLUMED_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
          python $D/plumed_e2e.py $OUT/$tag 3 5000 > $OUT/$tag.console 2>&1
        echo "$tag exit=$? $(date -Is)" >> $OUT/env.txt ;;
    esac
  done
done
echo "done $(date -Is)" >> $OUT/env.txt
