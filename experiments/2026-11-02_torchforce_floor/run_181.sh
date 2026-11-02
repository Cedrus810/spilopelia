#!/usr/bin/env bash
# For each plugin build (I = installed conda-forge, U = our unmodified build, P = patched): trajectory check, then
# the 10-28 ledger script on DHFR (base, trivial TorchForce, path A phi/psi; graphs on), 5 rounds x 2000 steps.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd $HERE/../.. && pwd)
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
set +u; source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh; mamba activate openmm_dev; set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=$ROOT/src:$ROOT/tests
export LD_LIBRARY_PATH=/home/ruigengji/miniforge3/envs/openmm_dev/lib:${LD_LIBRARY_PATH:-}
cd $ROOT
for V in I U P; do
  if [ $V = I ]; then unset OPENMM_PLUGIN_DIR; else export OPENMM_PLUGIN_DIR=$HERE/plugins_$V; fi
  python $HERE/check_traj.py $V
  python experiments/2026-10-28_perf_ledger/ledger_protein.py --system dhfr --out $HERE/ledger_$V \
    --rounds 5 --steps 2000 --only torchA_trivial_g1 torchA_pp_g1
done
