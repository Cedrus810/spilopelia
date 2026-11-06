#!/bin/bash
# fulda (RTX 5090, Core Ultra 9 285K 24 cores), 2026-11-07 (user: "看  handoff 然后继续做性能测试").
# Heavy-CV comparison not yet run on a 5090 (STATUS "PLUMED comparison": "5090 not run yet"): same compare.py as
# run_yayoi29 / run_2080ti (17 configurations: base, pp, OPTIMAL RMSD all CA, ALPHARMSD, coordination 900/1e4/1e5
# pairs; native / TorchForce path A graphs on / openmm-plumed portable build), 10 shuffled rounds x 1000 steps.
# PLUMED threads 1/4/8/16, one full set each. Resumable: a thread count whose compare_t<T>.json exists is skipped.
set -o pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
E=experiments/2026-10-30_openmm_plumed
O=$E/run_fulda
mkdir -p $O
export LD_LIBRARY_PATH=$PWD/$E/plumed_portable/lib:${LD_LIBRARY_PATH:-} PYTHONPATH=src:tests:$E/build_portable/python
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
for T in 1 4 8 16; do
  if [[ -f $O/compare_t$T.json ]]; then echo "skip t$T (done)" >> $O/env.txt; continue; fi
  PLUMED_NUM_THREADS=$T OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T python -u $E/compare.py --out $O --rounds 10 > $O/t$T.out 2>&1
  echo "t$T exit=$? $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" >> $O/env.txt
