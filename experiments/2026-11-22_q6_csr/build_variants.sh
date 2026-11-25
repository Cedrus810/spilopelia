#!/usr/bin/env bash
# 0.8.9 v4 tuning builds (sm_120 only, timing on the RTX 5090): centres per warp in stForceKernel (OST_ST_FPW) and
# stCentreKernel (OST_ST_CPW). Same flags as build.sh otherwise; libost_spline_host.so copied from build_v3.
set -euo pipefail
cd /home/ruigengji/openmm-ES
E=/home/ruigengji/miniforge3/envs/openmm_dev
D=experiments/2026-11-22_q6_csr
for v in "1 1" "2 2" "4 4" "8 8"; do
  set -- $v; o=$D/build_v4_f$1c$2; mkdir -p $o
  "$E/bin/nvcc" -O3 -std=c++17 -shared -Xcompiler -fPIC -ccbin "$E/bin/x86_64-conda-linux-gnu-g++" -DOST_ST_FPW=$1 -DOST_ST_CPW=$2 \
    -gencode arch=compute_120,code=sm_120 -I/home/ruigengji/molink/sdk/include -o $o/libost_geom_bias.so \
    src/om_sampling/backends/molink/ost_geom_bias.cu -L"$E/lib" -lcudart -Xlinker -rpath -Xlinker "$E/lib" &
  cp $D/build_v3/libost_spline_host.so $o/
done
wait
ls -la $D/build_v4_*/libost_geom_bias.so
