#!/usr/bin/env bash
# Build ost_geom_bias 0.8.3 (A6 Steinhardt q4 / q6 + neighbor lists) into ./build_<tag>/ (build/molink/ untouched; same flags as
# src/om_sampling/backends/molink/build.sh); libost_spline_host.so copied from build/molink (source unchanged).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=$HERE/build_${1:-v1}
E=/home/ruigengji/miniforge3/envs/openmm_dev
ABI=${MOLINK_SDK_INCLUDE:-/home/ruigengji/molink/sdk/include}
mkdir -p "$OUT"
"$E/bin/nvcc" -O3 -std=c++17 -shared -Xcompiler -fPIC -ccbin "$E/bin/x86_64-conda-linux-gnu-g++" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 \
  -I"$ABI" -o "$OUT/libost_geom_bias.so" "$ROOT/src/om_sampling/backends/molink/ost_geom_bias.cu" \
  -L"$E/lib" -lcudart -Xlinker -rpath -Xlinker "$E/lib"
cp "$ROOT/build/molink/libost_spline_host.so" "$OUT/"
ls -la "$OUT"
