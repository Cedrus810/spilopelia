#!/bin/bash
# fulda smoke (user 2026-11-13 "181 再干别的。。。直接 fulda 直接 冒烟跑。。。"): sm_120 builds of the v5 variants, the 25
# Steinhardt tests on x4_4_u4, nsys q6w2000 list / all for v4 and the variants. Resumable: finished builds / nsys dirs skipped.
cd /home/ruigengji/openmm-ES/experiments/2026-11-13_steinhardt
O=run_fulda_v5; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $O/env.txt
V="1:1:1 4:4:1 2:2:4 4:4:4 8:8:4"
for v in $V; do IFS=: read c r u <<< "$v"
  [[ -f build_x${c}_${r}_u${u}_sm120/libost_geom_bias.so ]] || ARCH=120 bash build_explore.sh $c $r $u > $O/build_x${c}_${r}_u${u}.log 2>&1 &
done; wait; echo "builds done $(date -Is)" >> $O/env.txt
[[ -f $O/tests_x4_4_u4.log ]] || bash run_tests_181.sh x4_4_u4_sm120 tests/molink/test_molink_steinhardt.py tests/molink/test_molink_steinhardt_nlist.py > $O/tests_x4_4_u4.log 2>&1
echo "tests done $(date -Is) $(tail -1 $O/tests_x4_4_u4.log)" >> $O/env.txt
for t in v4 x1_1_u1_sm120 x4_4_u1_sm120 x2_2_u4_sm120 x4_4_u4_sm120 x8_8_u4_sm120; do
  [[ -f nsys_fulda_$t/q6w2000_all_kern.csv ]] && continue
  HOSTTAG=fulda bash nsys_run.sh $t > $O/nsys_$t.console 2>&1; echo "nsys $t exit=$? $(date -Is)" >> $O/env.txt
done
echo "done $(date -Is)" >> $O/env.txt
