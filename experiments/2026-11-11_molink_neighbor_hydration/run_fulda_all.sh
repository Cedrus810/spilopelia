#!/bin/bash
# fulda, in order (no overlap): smoke of compare_nl.py, the full timing, then tests/molink (0.7.0 + molink np build).
# Usage: run_fulda_all.sh OUTDIR
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-11_molink_neighbor_hydration
O=$1; mkdir -p $O
$E/run_compare.sh $O/smoke --rounds 2 --steps 200 --warmup 50
echo "smoke done $(date -Is)" >> $O/steps.txt
grep -q '^exit=0' $O/smoke/env.txt && $E/run_compare.sh $O/compare
echo "compare done $(date -Is)" >> $O/steps.txt
$E/run_tests_181.sh v1 tests/molink > $O/tests_molink_all_fulda_v1.log 2>&1
echo "tests done $(date -Is)" >> $O/steps.txt
echo "done $(date -Is)" >> $O/steps.txt
