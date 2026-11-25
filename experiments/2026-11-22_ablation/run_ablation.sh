#!/usr/bin/env bash
# 1120-07 ablation (PLAN.md). MODE=quick: 2000 steps, 1 round, no nsys, Job 2000 steps (speed check);
# MODE=full: 3 rounds x 10000 steps, nsys 5000 steps per arm, Job 20000 steps. Every workload / arm in its own dir;
# rerunning skips a bench dir whose bench.json has "finished" and a job dir at its target step (api.Job resume).
set -o pipefail
MODE=${1:-quick}
cd /home/ruigengji/openmm-ES
E=$PWD/experiments/2026-11-22_ablation
C=$PWD/experiments/2026-11-22_ptp1b_cv
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$PWD/experiments/2026-11-22_ptp1b_base/build_v2
if [ "$MODE" = quick ]; then STEPS=2000; ROUNDS=1; JSTEPS=2000; else STEPS=10000; ROUNDS=3; JSTEPS=20000; fi
O=$E/$MODE; mkdir -p $O
declare -A CFG=([C2]=$C/layer_C2.yaml [C3]=$C/layer_C3.yaml [C5]=$C/layer_C5.yaml [SHARE]=$E/layer_SHARE.yaml)
for W in SHARE C3 C2 C5; do
  d=$O/bench_$W
  if grep -q '"finished"' $d/bench.json 2>/dev/null; then echo "skip $d"; continue; fi
  $PY -m om_sampling.bench ${CFG[$W]} --outdir $d --backends openmm,torch,molink_noshare,molink \
      --steps $STEPS --warmup 500 --rounds $ROUNDS --chunk 1000 > $d.log 2>&1
  echo "$(date +%T) bench $W rc=$?"; grep "parity \|time \|failed" $d.log | sed 's/^/   /'
done
if [ "$MODE" = full ]; then
  for W in SHARE C3 C5; do
    for arm in molink_noshare molink; do
      d=$O/nsys_${W}_$arm; mkdir -p $d
      /usr/local/bin/nsys profile -t cuda -o $d/prof --force-overwrite true --export sqlite \
          $PY -c "
import json, sys
from om_sampling import bench
spec = {'config': '${CFG[$W]}', 'mode': 'time', 'leg': '$arm', 'precision': 'mixed', 'legdir': '$d', 'steps': 5000,
        'warmup': 500, 'chunk': 5000, 'round': 0}
print(json.dumps(bench.worker(spec)))" > $d/nsys.log 2>&1
      $PY /home/ruigengji/molink/experiments/2026-11-20_md_cv_profile/analyze_profile.py $d/prof.sqlite --skip 500 > $d/kernels.txt 2>&1
      echo "$(date +%T) nsys $W $arm: $(grep -i 'median' $d/kernels.txt | head -1)"
    done
  done
fi
for s in 1 0; do
  d=$O/job_C3_opes_share$s
  t0=$(date +%s.%N)
  $PY -m om_sampling.runtime.api $E/job_C3_opes_share$s.yaml --outdir $d --steps $JSTEPS > $d.log 2>&1
  rc=$?; t1=$(date +%s.%N)
  echo "$(date +%T) job share=$s rc=$rc wall $(awk "BEGIN{print $t1 - $t0}") s for $JSTEPS steps; $(tail -1 $d.log | cut -c1-150)"
done
echo ALL_DONE
