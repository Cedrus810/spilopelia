#!/bin/bash
# fulda, 2026-11-15 (user "你看一眼 应该 空了"): regression after 0.8.6 (group chaining), the parity work and the api
# neighbour-list keys. build/molink = 0.8.6. (1) tests/molink on molink's np- build, (2) tests/molink on the default
# (ldr) build, (3) tests/torch_backend.
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-15_regression; L=experiments/2026-11-14_local_q
{ date -Is; hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader; uptime; } >> $E/env.txt
rm -f tests/molink/__pycache__/*.pyc tests/torch_backend/__pycache__/*.pyc tests/api/__pycache__/*.pyc
bash $L/run_tests.sh ../2026-11-15_regression/tests_molink_np.log tests/molink
echo "molink np $(tail -1 $E/tests_molink_np.log) $(date -Is)" >> $E/env.txt
bash $L/run_tests_default.sh > $E/tests_molink_default.log 2>&1
echo "molink default $(tail -1 $E/tests_molink_default.log) $(date -Is)" >> $E/env.txt
bash $L/run_tests.sh ../2026-11-15_regression/tests_torch_backend.log tests/torch_backend
echo "torch_backend $(tail -1 $E/tests_torch_backend.log) $(date -Is)" >> $E/env.txt
echo "done $(date -Is)" >> $E/env.txt
