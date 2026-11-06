#!/bin/bash
# fulda (RTX 5090), 2026-11-07 (user: "继续做性能测试" / "写完 commit 草稿然后 继续"). Repeated end-to-end MetaD:
# the 11-06 numbers are one run each (01:44 steady state, V5 two molink async runs 33.6 / 22.9 s), so repeat them.
# R rounds; in each round one run of each configuration, order rotated per round:
#   M = ours, molink, strict + Sidecar, checkpoint_every 20, async checkpoint (production default), noprofile
#   T = ours, torch,  same
#   P = plumed_e2e.py, PLUMED 8 threads (base and PLUMED MetaD Contexts alternating in-process, 10 x 10,000 steps)
# Same scripts as runs/20261106T022558_v5 and runs/20261106T020617_vs_plumed (smoke-passed, ran on fulda).
# Resumable: rerunning the same command skips runs whose times.json / result.json exists.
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
OUT=$D/runs/20261107_rep; mkdir -p $OUT
R=${R:-5}
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $OUT/env.txt
orders=("M T P" "T P M" "P M T")
for r in $(seq 1 $R); do
  for c in ${orders[$(( (r - 1) % 3 ))]}; do
    case $c in
      M|T)
        be=$([ $c = M ] && echo molink || echo torch); tag=r${r}_${be}_ck20_async
        if [[ -f $OUT/$tag/times.json ]]; then echo "skip $tag" >> $OUT/env.txt; continue; fi
        rm -rf $OUT/$tag
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OM_ES_TIMING=1 \
          python $D/profile_run.py $be 100000 $OUT/$tag 20 async noprofile > $OUT/$tag.log 2>&1
        echo "$tag exit=$? $(date -Is)" >> $OUT/env.txt ;;
      P)
        tag=r${r}_plumed_t8
        if [[ -f $OUT/$tag/result.json ]]; then echo "skip $tag" >> $OUT/env.txt; continue; fi
        rm -rf $OUT/$tag
        PLUMED_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
          python $D/plumed_e2e.py $OUT/$tag > $OUT/$tag.console 2>&1
        echo "$tag exit=$? $(date -Is)" >> $OUT/env.txt ;;
    esac
  done
done
echo "done $(date -Is)" >> $OUT/env.txt
