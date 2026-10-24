"""Where the O-V2 differences sit: binned by q = P/Z + eps (q ~ eps: unexplored tail, V ~ -barrier; q >~ 1: sampled
region). Default grid (80 bins), same state as o_v2_diag.py. Table = natural spline of V at the nodes; PLUMED force =
its shifted-kernel formula; exact = analytic dV/dx."""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/opes"); sys.path.insert(0, "experiments/2026-10-20_opes")
import test_opes_runner as T
from o_v2_conv import exact  # noqa: E402  (its table prints on import)
from om_sampling.sidecar.methods.opes import OPESMethod

cfg = T._cfg()
m = OPESMethod(cfg, {})
rng = np.random.default_rng(7)
for k, x in enumerate(np.clip(np.cumsum(rng.normal(0, 0.08, 150)) * 0.5 - 0.3, -0.95, 0.95)):
    m.on_sample({"step": k * 50, "sim_time_ps": 0.0, "cv": [0.0, 0.0, float(x)], "update": True, "initial": k == 0})
spl = CubicSpline(m.grid.axes[0], m.prepare(0)["op"], bc_type="natural")
xs = np.random.default_rng(3).uniform(-0.95, 0.95, 4000)
ex = np.array([exact(m, x) for x in xs])
gp = np.array([m.bias_and_derivatives([x])[1][0] for x in xs])
q = np.array([m.prob_and_derivatives([x])[0] / m.zed + m.epsilon for x in xs])
print(f"\nwhere (80 bins, eps {m.epsilon:.2e}, max |dV/dx| {np.abs(ex[:, 1]).max():.0f} kJ/mol/nm):")
for lo, hi, name in ((0, 10, "q < 10 eps (unexplored tail)"), (10, 1e3, "10..1e3 eps"), (1e3, 1e30, "q > 1e3 eps (sampled)")):
    sel = (q >= lo * m.epsilon) & (q < hi * m.epsilon)
    if not sel.any():
        continue
    print(f"  {name:30s} {sel.sum():4d} pts: table dV/dx - exact max {np.abs(spl(xs[sel], 1) - ex[sel, 1]).max():.2e}, "
          f"PLUMED force - exact max {np.abs(gp[sel] - ex[sel, 1]).max():.2e}, table V - exact max "
          f"{np.abs(spl(xs[sel]) - ex[sel, 0]).max():.2e}")
