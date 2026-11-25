#!/usr/bin/env bash
# R2 acceptance, CPU part (Reference platform, -m "not gpu"; 181 CPU only, no GPU): one pytest process per file, own
# OM_ES_TEST_OUT, OMP 2 threads each. Logs: experiments/2026-11-20_r2/ref_<name>.log
set -o pipefail
cd /home/ruigengji/openmm-ES
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh && mamba activate openmm_dev
export PYTHONPATH=src:/home/ruigengji/molink OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
export LD_LIBRARY_PATH=$PWD/plumed4dev/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
E=experiments/2026-11-20_r2
FILES="tests/metad/test_metad_nonperiodic.py tests/eabf/test_eabf_runner.py tests/eabf/test_eabf_2d.py tests/opes/test_opes_runner.py
tests/opes_explore/test_opes_explore_runner.py tests/ves/test_ves_runner.py tests/opes_expanded/test_opes_expanded_runner.py
tests/pbmetad/test_pbmetad_runner.py tests/string/test_string_md.py tests/api tests/restart tests/ensemble/test_umbrella_analytic.py"
for f in $FILES; do
  n=$(echo $f | sed 's#tests/##; s#/#_#g; s#\.py##')
  OM_ES_TEST_OUT=$PWD/$E/test_out_$n python -m pytest $f -m "not gpu" -p no:cacheprovider -W ignore::DeprecationWarning -q > $E/ref_$n.log 2>&1 &
done
wait
for f in $E/ref_*.log; do echo "== $f: $(tail -1 $f)"; done
