#!/bin/bash
# fulda: the whole tests/molink on build_v1 (0.8.2) + molink np build (user 2026-11-13 "5090跑": 181's GPU was busy with
# another window's benchmark). Usage: run_fulda_tests.sh OUTDIR
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-13_steinhardt
O=$1; mkdir -p $O
{ date -Is; hostname; nvidia-smi --query-gpu=name,driver_version,utilization.gpu,memory.used --format=csv,noheader; uptime; } > $O/env.txt
$E/run_tests_181.sh v1 tests/molink > $O/tests_molink_all_fulda_v1.log 2>&1
echo "tests exit=$? $(date -Is)" >> $O/env.txt
echo "done $(date -Is)" >> $O/env.txt
