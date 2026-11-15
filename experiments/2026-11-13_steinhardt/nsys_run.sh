#!/bin/bash
# nsys kernel table of prof_st.py (q6w2000, DHFR mixed, 100 + 300 steps) on this host for build_<tag>, modes list / all.
# usage: [HOSTTAG=fulda] nsys_run.sh <tag>   -> nsys_<HOSTTAG>_<tag>/q6w2000_{list,all}{.out,_kern.csv}
set -eo pipefail
cd /home/ruigengji/openmm-ES && export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
set -u
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
E=experiments/2026-11-13_steinhardt
TAG=$1; O=$E/nsys_${HOSTTAG:-181}_$TAG; mkdir -p $O
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B PYTHONPATH=$B/python:src \
  OM_ES_MOLINK_MODULES=$PWD/$E/build_$TAG
for m in list all; do
  nsys profile -t cuda -o $O/q6w2000_$m -f true python $E/prof_st.py $m > $O/q6w2000_$m.out 2>&1
  nsys stats -r cuda_gpu_kern_sum -f csv -o $O/q6w2000_${m}_kern $O/q6w2000_$m.nsys-rep >> $O/q6w2000_$m.out 2>&1 || true
  mv -f $O/q6w2000_${m}_kern_cuda_gpu_kern_sum.csv $O/q6w2000_${m}_kern.csv 2>/dev/null || true
done
echo nsys_done
