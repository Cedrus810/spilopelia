#!/usr/bin/env bash
# Build libost_torsion_umbrella.so (compute core + MOLINK ABI 0.1 layer aligned with molink's abi.module loader) with
# openmm_dev's nvcc 12.9 + conda g++ 14.3 (host compiler). The core is compiled from ../2026-11-02_molink_abi_torsion
# (unchanged, not copied); abi.h is read from molink/sdk/include (not copied); no install.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CORE=$HERE/../2026-11-02_molink_abi_torsion/torsion_umbrella.cu
E=/home/ruigengji/miniforge3/envs/openmm_dev
$E/bin/nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -ccbin $E/bin/x86_64-conda-linux-gnu-g++ \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 \
  -I/home/ruigengji/molink/sdk/include \
  -o $HERE/libost_torsion_umbrella.so $CORE $HERE/ost_torsion_abi.cu -L$E/lib -lcudart -Xlinker -rpath -Xlinker $E/lib
ls -la $HERE/libost_torsion_umbrella.so
