#!/usr/bin/env bash
# Build the MOLINK-leg modules (docs/design_molink_leg.md) into <project>/build/molink/ with openmm_dev's nvcc 12.9 and
# conda g++ (host compiler); abi.h from molink/sdk/include (not copied); nothing is installed.
# sm_75/86/89/120 + compute_120 PTX, as experiments/2026-11-03_molink_abi_align/build.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
OUT=${OM_ES_MOLINK_BUILD_OUT:-$ROOT/build/molink}   # OM_ES_MOLINK_BUILD_OUT: build elsewhere (e.g. an experiment dir) before swapping
E=/home/ruigengji/miniforge3/envs/openmm_dev
ABI=${MOLINK_SDK_INCLUDE:-/home/ruigengji/molink/sdk/include}
mkdir -p "$OUT"
for m in ost_geom_bias; do
  "$E/bin/nvcc" -O3 -std=c++17 -shared -Xcompiler -fPIC -ccbin "$E/bin/x86_64-conda-linux-gnu-g++" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 \
    -I"$ABI" -o "$OUT/lib$m.so" "$HERE/$m.cu" -L"$E/lib" -lcudart -Xlinker -rpath -Xlinker "$E/lib"
  ls -la "$OUT/lib$m.so"
done
# host-only: OpenMM's SplineFitter coefficients for the table modules (M2, decision K2 (a))
# -ffp-contract=off: no FMA contraction, so ost_spline2d_mt does OpenMM's arithmetic exactly (libOpenMM has no FMA there)
"$E/bin/x86_64-conda-linux-gnu-g++" -O3 -std=c++17 -ffp-contract=off -pthread -shared -fPIC -I"$E/include" -o "$OUT/libost_spline_host.so" \
  "$HERE/ost_spline_host.cpp" -L"$E/lib" -lOpenMM -Wl,-rpath,"$E/lib"
ls -la "$OUT/libost_spline_host.so"
