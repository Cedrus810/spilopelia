#!/bin/bash
# Until every replica PID in pids.txt has exited: every 120 s, the time to read a 50 KB file from NFS (ms) and the
# number of replicas still alive, appended to nfs_watch.log. Read-only.
cd /home/ruigengji/openmm-ES/experiments/2026-11-04_eabf_2d_fes_v2
while :; do
  alive=0
  for p in $(awk '{print $2}' pids.txt); do kill -0 "$p" 2>/dev/null && alive=$((alive+1)); done
  s=$(date +%s%N); cat /home/ruigengji/openmm-ES/OpenMM_ES_Plan_v0.3.md > /dev/null; e=$(date +%s%N)
  echo "$(date +%T) alive $alive nfs_read_ms $(( (e - s) / 1000000 ))" >> nfs_watch.log
  [ "$alive" -eq 0 ] && break
  t0=$(date +%s); until [ $(( $(date +%s) - t0 )) -ge 120 ]; do sleep 5; done
done
