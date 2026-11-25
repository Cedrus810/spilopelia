#!/bin/bash
# Waits until 13:00 (user 2026-11-24: run the full regression around 1 pm), then runs run_regress.sh on 181 if its GPU
# has no compute process, otherwise on fulda (molink told in advance). Writes its PID and the choice.
E=/home/ruigengji/openmm-ES/experiments/2026-11-24_layer_streams
echo "$$ $(hostname) $(date '+%F %T') at13.sh" >> $E/pids.txt
while [ "$(date +%H%M)" -lt 1300 ]; do sleep 30; done
if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "$(date '+%F %T') 181 GPU idle: regression on 181" >> $E/at13.log
  $E/run_regress.sh 181 > $E/regress_181.log 2>&1
else
  echo "$(date '+%F %T') 181 GPU busy ($(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) processes): regression on fulda" >> $E/at13.log
  ssh -o ConnectTimeout=20 cyanus@192.168.4.199 "$E/run_regress.sh fulda > $E/regress_fulda.log 2>&1"
fi
echo "$(date '+%F %T') at13 finished" >> $E/at13.log
