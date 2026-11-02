#!/usr/bin/env bash
# Build libOpenMMTorchCUDA.so from openmm-torch v1.5.1 (upstream_v1.5.1/) against openmm_dev, WITHOUT installing:
#   U = unmodified source (control: our build vs the conda-forge build), P = patched (patch_P.py).
# Output: build/{U,P}/libOpenMMTorchCUDA.so and plugins_{U,P}/ (symlinks to openmm_dev/lib/plugins, the torch CUDA
# plugin replaced). Use with OPENMM_PLUGIN_DIR=plugins_X. openmm_dev is not modified.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
E=/home/ruigengji/miniforge3/envs/openmm_dev
SRC=$HERE/upstream_v1.5.1/platforms/cuda
CXX=$E/bin/x86_64-conda-linux-gnu-g++
for V in U P; do
  B=$HERE/build/$V; mkdir -p $B
  python3 $HERE/gen_sources.py $SRC $B
  cp $SRC/src/CudaTorchKernels.cpp $B/CudaTorchKernels.cpp
  if [ $V = P ]; then python3 $HERE/patch_P.py $B/CudaTorchKernels.cpp; fi
  OBJS=()
  for f in $B/CudaTorchKernels.cpp $SRC/src/CudaTorchKernelFactory.cpp $B/CudaTorchKernelSources.cpp; do
    o=$B/$(basename ${f%.cpp}).o
    $CXX -O3 -fPIC -std=c++20 -DOPENMM_BUILDING_SHARED_LIBRARY -DNDEBUG \
      -I$B -I$SRC/include -I$SRC/src -I$E/include -I$E/include/torch/csrc/api/include -I$E/targets/x86_64-linux/include \
      -c $f -o $o
    OBJS+=($o)
  done
  $CXX -shared -o $B/libOpenMMTorchCUDA.so "${OBJS[@]}" \
    -L$E/lib -L$E/lib/plugins -L$E/targets/x86_64-linux/lib -L$E/targets/x86_64-linux/lib/stubs \
    -lOpenMMCUDA -lOpenMMTorch -lOpenMM -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart -lcuda \
    -Wl,-rpath,$E/lib -Wl,-rpath,$E/lib/plugins -Wl,--no-as-needed
  P=$HERE/plugins_$V; rm -rf $P; mkdir -p $P
  for f in $E/lib/plugins/*; do ln -s $f $P/$(basename $f); done
  rm $P/libOpenMMTorchCUDA.so; ln -s $B/libOpenMMTorchCUDA.so $P/libOpenMMTorchCUDA.so
  echo "built $V: $(ls -la $B/libOpenMMTorchCUDA.so)"
done
