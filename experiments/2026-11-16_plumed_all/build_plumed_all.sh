#!/usr/bin/env bash
# PLUMED 2.10.1 with ALL modules (opes, adjmat, symfunc, ...), portable like experiments/2026-10-30_openmm_plumed/plumed_portable
# (same conda gcc 14.3 of openmm_dev, same configure flags; the only addition is --enable-modules=all).
# User 2026-11-16: "那就是给他补上 。。。补上all". Nothing is installed into any conda env; outputs stay in this directory.
#   bash build_plumed_all.sh plumed     # configure + make + make install  -> plumed_all/
#   bash build_plumed_all.sh plugin     # openmm-plumed (cmake) + python wrapper against plumed_all -> build_all/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=/home/ruigengji/miniforge3/envs/openmm_dev
SRC=/home/ruigengji/plumed-2.10.1
OLD=/home/ruigengji/openmm-ES/experiments/2026-10-30_openmm_plumed
PREFIX=$HERE/plumed_all
BUILD=$HERE/build_all
CC=$ENV/bin/x86_64-conda-linux-gnu-gcc
CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
LINK="-L$ENV/lib -Wl,-rpath,$ENV/lib -Wl,-rpath-link,$ENV/lib"
J=${J:-32}

case "$1" in
plumed)
  cd "$SRC"
  /usr/bin/make clean > "$HERE/plumed_clean.log" 2>&1 || true
  CC=$CC CXX=$CXX CXXFLAGS=-O3 LDFLAGS="$LINK" LIBS="$LINK" \
    ./configure --prefix="$PREFIX" --disable-mpi --disable-external-blas --disable-external-lapack \
      --disable-libsearch --disable-python --enable-modules=all > "$HERE/plumed_configure.log" 2>&1
  /usr/bin/make -j"$J" LIBS="-ldl $LINK" > "$HERE/plumed_make.log" 2>&1
  /usr/bin/make install > "$HERE/plumed_install.log" 2>&1
  ;;
plugin)
  mkdir -p "$BUILD"
  cd "$BUILD"
  /usr/bin/cmake "$OLD/src/openmm-plumed-master" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX" \
    -DOPENMM_DIR="$ENV" -DPLUMED_INCLUDE_DIR="$PREFIX/include/plumed" -DPLUMED_LIBRARY_DIR="$PREFIX/lib" \
    -DPLUMED_BUILD_PYTHON_WRAPPERS=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_INSTALL_PREFIX="$HERE/install_unused" > cmake.log 2>&1
  /usr/bin/make -j"$J" OpenMMPlumed > make.log 2>&1
  mkdir -p python
  cp "$OLD/build_portable/python/openmmplumed.py" "$OLD/build_portable/python/PlumedPluginWrapper.cpp" python/
  "$CXX" -O2 -fPIC -shared python/PlumedPluginWrapper.cpp -o python/_openmmplumed.cpython-312-x86_64-linux-gnu.so \
    -I"$ENV/include" -I"$ENV/include/python3.12" -I"/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/numpy/_core/include" -I"$OLD/src/openmm-plumed-master/openmmapi/include" \
    -L"$BUILD" -lOpenMMPlumed -L"$ENV/lib" -lOpenMM \
    -Wl,-rpath,"$BUILD" -Wl,-rpath,"$ENV/lib" -Wl,-rpath,"$PREFIX/lib" > python/gxx.log 2>&1
  ;;
*) echo "usage: $0 plumed|plugin" >&2; exit 2 ;;
esac
echo "done: $1"
