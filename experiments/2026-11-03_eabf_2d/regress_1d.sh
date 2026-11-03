#!/bin/bash
# Runs regress_1d.py with the code before (src_before) and after (src) the 2D change and compares the outputs.
set -eo pipefail
export MAMBA_EXE=/home/ruigengji/miniforge3/bin/mamba MAMBA_ROOT_PREFIX=/home/ruigengji/miniforge3
source /home/ruigengji/miniforge3/etc/profile.d/mamba.sh
mamba activate openmm_dev
set -u
cd /home/ruigengji/openmm-ES
E=experiments/2026-11-03_eabf_2d
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for v in before after; do
  src=src; [ $v = before ] && src=$E/src_before
  OM_SRC=$src PYTHONPATH=tests:tests/eabf:tests/metad python $E/regress_1d.py $E/regress_1d_$v > $E/regress_1d_$v.log 2>&1
done
python - <<'PY'
import json, numpy as np, os
E = "experiments/2026-11-03_eabf_2d"
a, b = (os.path.join(E, f"regress_1d_{v}") for v in ("before", "after"))
same_colvar = open(os.path.join(a, "colvar.dat")).read() == open(os.path.join(b, "colvar.dat")).read()
rd = lambda d: [(r["version"], r["step"]) for r in map(json.loads, open(os.path.join(d, "bias_versions.jsonl")))]
fa, fb = np.load(os.path.join(a, "final.npz")), np.load(os.path.join(b, "final.npz"))
st = lambda d: json.load(open(os.path.join(d, "state.json")))["sidecar"]["state"]["lanes"]["method"]["method"]
print(f"1D before vs after: colvar.dat identical {same_colvar}; versions identical {rd(a) == rd(b)} ({len(rd(a)) - 1} commits); "
      f"positions identical {np.array_equal(fa['pos'], fb['pos'])}, velocities identical {np.array_equal(fa['vel'], fb['vel'])}; "
      f"Sidecar state identical {st(a) == st(b)}")
PY
grep -h "om_sampling from" $E/regress_1d_before.log $E/regress_1d_after.log
