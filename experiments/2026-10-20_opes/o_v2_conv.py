"""(ii) of O-V2: the table (natural spline of V at the nodes) vs the exact V and dV/dx, split into points within 2 dx
of a kernel cutoff (V has a derivative jump there) and the rest (V smooth: the spline error must fall with dx)."""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/opes"); sys.path.insert(0, "experiments/2026-10-20_opes")
import test_opes_runner as T
from om_sampling.sidecar.methods.opes import OPESMethod


def exact(m, x):
    p, dp = 0.0, 0.0
    for hh, c, sg in m.kernels:
        dd = (x - c[0]) / sg[0]
        if dd * dd < m.cutoff2:
            e = np.exp(-0.5 * dd * dd)
            p += hh * (e - m.val_at_cutoff)
            dp -= dd / sg[0] * hh * e
    q = p / m.kdenorm / m.zed + m.epsilon
    return m.kbt * m.prefactor * np.log(q), m.kbt * m.prefactor / q * dp / m.kdenorm / m.zed


for nb in (80, 160, 320, 640, 1280):
    cfg = T._cfg(grid=(-1.0, 1.0, nb))
    m = OPESMethod(cfg, {})
    rng = np.random.default_rng(7)
    for k, x in enumerate(np.clip(np.cumsum(rng.normal(0, 0.08, 150)) * 0.5 - 0.3, -0.95, 0.95)):
        m.on_sample({"step": k * 50, "sim_time_ps": 0.0, "cv": [0.0, 0.0, float(x)], "update": True, "initial": k == 0})
    dx = 2.0 / nb
    spl = CubicSpline(m.grid.axes[0], m.prepare(0)["op"], bc_type="natural")
    xs = np.random.default_rng(3).uniform(-0.95, 0.95, 4000)
    ex = np.array([exact(m, x) for x in xs])
    cut = np.sqrt(m.cutoff2)
    cuts = np.array([c[0] + s * cut * k[2][0] for k in m.kernels for c in [k[1]] for s in (-1, 1)])
    near = np.min(np.abs(xs[:, None] - cuts[None, :]), axis=1) < 2 * dx
    ev, eg = np.abs(spl(xs) - ex[:, 0]), np.abs(spl(xs, 1) - ex[:, 1])
    print(f"{nb:5d} bins dx {dx:.5f}: smooth part ({(~near).sum()} pts) V {ev[~near].max():.2e} dV/dx "
          f"{eg[~near].max():.2e} | within 2 dx of a cutoff ({near.sum()} pts) V {ev[near].max():.2e} dV/dx "
          f"{eg[near].max():.2e}")
