"""O-V2 diagnosis: split table-vs-direct differences into (i) PLUMED's force vs the exact derivative of its own V,
(ii) the table (OpenMM natural spline of V at the nodes) vs the exact V and dV/dx. Same OPES state as
tests/opes/test_opes_runner.py::test_table_vs_direct_sum (150 deposits, sigma0 0.05, grid [-1, 1]/80)."""
import math
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/opes")
import test_opes_runner as T
from om_sampling.sidecar.methods.opes import OPESMethod


def state(dx_bins):
    cfg = T._cfg(grid=(-1.0, 1.0, dx_bins))
    m = OPESMethod(cfg, {})
    rng = np.random.default_rng(7)
    for k, x in enumerate(np.clip(np.cumsum(rng.normal(0, 0.08, 150)) * 0.5 - 0.3, -0.95, 0.95)):
        m.on_sample({"step": k * 50, "sim_time_ps": 0.0, "cv": [0.0, 0.0, float(x)], "update": True, "initial": k == 0})
    return m


for nb in (80, 160, 320, 640):
    m = state(nb)
    dx = 2.0 / nb
    vals = m.prepare(0)["op"]
    spl = CubicSpline(m.grid.axes[0], vals, bc_type="natural")
    xs = np.random.default_rng(3).uniform(-1 + 2 * dx, 1 - 2 * dx, 4000)
    V = np.array([m.bias_and_derivatives([x])[0] for x in xs])
    Gp = np.array([m.bias_and_derivatives([x])[1][0] for x in xs])        # PLUMED's force formula
    h = 1e-6
    Gx = np.array([(m.bias_and_derivatives([x + h])[0] - m.bias_and_derivatives([x - h])[0]) / (2 * h) for x in xs])
    sig = [k[2][0] for k in m.kernels]
    print(f"grid {nb} bins (dx {dx:.4f}): {len(m.kernels)} kernels, sigma {min(sig):.4f}..{max(sig):.4f}, "
          f"max|dV/dx| {np.abs(Gx).max():.1f}")
    print(f"   (i) PLUMED force - exact dV/dx: max {np.abs(Gp - Gx).max():.2e}, rms {np.sqrt(np.mean((Gp - Gx) ** 2)):.2e}")
    print(f"  (ii) spline V - exact V: max {np.abs(spl(xs) - V).max():.2e}; spline dV/dx - exact: max "
          f"{np.abs(spl(xs, 1) - Gx).max():.2e}, rms {np.sqrt(np.mean((spl(xs, 1) - Gx) ** 2)):.2e}")
