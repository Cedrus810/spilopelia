#!/usr/bin/env bash
# 1120-05 short trial: MOLINK OPES_METAD(dwpd, rwpd) from the equilibrated closed / open starts, 5 ns each, both at once.
E=$(cd "$(dirname "$0")" && pwd)
R=/home/ruigengji/openmm-ES
B=/home/ruigengji/molink/projects/openmm-kokkos/build/np-20261110T155946/cuda
PY=/home/canna/miniforge3/envs/openmm_dev/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENMM_KOKKOS_PLUGIN_DIR=$B/plugins OM_ES_MOLINK_BUILD=$B
export PYTHONPATH=$B/python:$R/src:/home/ruigengji/molink OM_ES_MOLINK_MODULES=$R/build/molink
cd $E
for s in closed open; do
  $PY -m om_sampling.runtime.api $E/opes_$s.yaml --outdir $E/opes_$s --steps 2500000 > $E/opes_$s.log 2>&1 &
  echo "$s pid $!"
done
wait
echo ALL_DONE
