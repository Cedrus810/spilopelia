#!/usr/bin/env bash
# Exploration build (one arch: ARCH, default 75; suffix _sm<ARCH> otherwise): build_x<CPW>_<RPW>_u<UNROLL>/ with OST_ST_CPW / _RPW / _UNROLL overridden. Not for release.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
C=$1; R=$2; U=${3:-1}; A=${ARCH:-75}; OUT=$HERE/build_x${C}_${R}_u${U}$([[ $A == 75 ]] || echo _sm$A)
E=/home/ruigengji/miniforge3/envs/openmm_dev
mkdir -p "$OUT"
"$E/bin/nvcc" -O3 -std=c++17 -shared -Xcompiler -fPIC -ccbin "$E/bin/x86_64-conda-linux-gnu-g++" -DOST_ST_CPW=$C -DOST_ST_RPW=$R -DOST_ST_UNROLL=$U \
  -gencode arch=compute_$A,code=sm_$A -I/home/ruigengji/molink/sdk/include -o "$OUT/libost_geom_bias.so" \
  "$ROOT/src/om_sampling/backends/molink/ost_geom_bias.cu" -L"$E/lib" -lcudart -Xlinker -rpath -Xlinker "$E/lib"
cp "$ROOT/build/molink/libost_spline_host.so" "$OUT/"
