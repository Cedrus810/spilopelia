"""Discriminating check of the naive-ABF deviation (A-V4, 48 ns): naive ABF over lambda estimates the free energy of
the extended variable, A_lambda(l) = -kT ln int exp(-beta F(x)) exp(-beta kappa (x - l)^2 / 2) dx (F convolved with the
spring's Gaussian, width sqrt(kT / kappa) = 0.025 nm here), not F. If that is the cause, the naive ABF PMF must equal
A_lambda within its SE, while it differs from F by up to ~5 kJ/mol. Same region, alignment and replicas as av4_analyze.
Run: PYTHONPATH=src python experiments/2026-10-20_eabf_fes/av4_naive_check.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import av4_analyze as A  # noqa: E402
from av4_run import config  # noqa: E402
from om_sampling.models import DoubleWell2D  # noqa: E402

runs = os.path.join(HERE, "runs")
dirs = sorted((os.path.join(runs, d) for d in os.listdir(runs) if d.startswith("r") and os.path.isdir(os.path.join(runs, d))),
              key=lambda p: int(p.split("r")[-1]))
reps = [A.replica(d, 50) for d in dirs]
model = DoubleWell2D(barrier=A.BARRIER)
kbt = reps[0]["kbt"]
from om_sampling.sidecar.methods.eabf import EABFMethod  # noqa: E402
kappa = EABFMethod(config(50), {}).kappa
xs = np.linspace(-1.6, 1.6, 64001)
fx = model.exact_fes_x(xs)
a_lam = np.array([-kbt * np.log(np.trapezoid(np.exp(-(fx - fx.min()) / kbt - kappa * (xs - l) ** 2 / (2 * kbt)), xs))
                  for l in A.EDGES])
exact = model.exact_fes_x(A.EDGES)
zc = np.array([r["zc"] for r in reps])
sb = np.all(zc > 0, axis=0)
se_ = np.zeros(len(A.EDGES), bool)
se_[1:-1] = sb[:-1] & sb[1:]
region = (exact <= A.UMAX) & se_
naive = np.array([r["abf_pmf"] for r in reps])
vs_F = A.compare(naive, exact, region)
vs_A = A.compare(naive, a_lam, region)
out = {"kappa": kappa, "spring_width_nm": float(np.sqrt(kbt / kappa)), "naive_vs_F": vs_F, "naive_vs_A_lambda": vs_A}
json.dump(out, open(os.path.join(HERE, "naive_check.json"), "w"), indent=1)
for k in ("naive_vs_F", "naive_vs_A_lambda"):
    v = out[k]
    print(f"{k}: points {v['points']}, RMSE {v['rmse_kJmol']:.3f}, max |dev| {v['max_abs_dev_kJmol']:.3f} "
          f"(x {v['x_of_max_abs_dev']:+.3f}), median SE {v['median_se_kJmol']:.3f}, rms z {v['rms_z']:.2f}, max |z| "
          f"{v['max_abs_z']:.2f} (x {v['x_of_max_abs_z']:+.3f})")
