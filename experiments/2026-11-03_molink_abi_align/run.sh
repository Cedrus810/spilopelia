#!/usr/bin/env bash
# Smoke on 181: ctypes ABI smoke (abi_smoke.py), then the end-to-end OpenMM run through molink's SWIG wrapper
# (e2e_openmm.py). molink build: the loader build of 2026-11-03 16:21, with molink_module_create_error (molink/experiments/2026-11-03_abi_module_loader).
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MB=/home/ruigengji/molink/projects/openmm-kokkos/build/ldr-20261103T162122/cuda
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$HERE"
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; ls -l "$MB/python/_molinkforce.so" "$MB/plugins/libOpenMMMOLINKCuda.so"; } > run_env.txt
python abi_smoke.py > abi_smoke.log 2>&1
PYTHONPATH="$MB/python" OPENMM_KOKKOS_PLUGIN_DIR="$MB/plugins" python e2e_openmm.py > e2e_openmm.log 2>&1
echo done >> run_env.txt
