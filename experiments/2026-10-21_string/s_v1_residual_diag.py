"""S-V1 diagnosis: where is the (grad U)_perp residual of the converged zero-T string, and does it depend on the
evolution step h (a fixed point of evolve + linear-interpolation reparametrization may depend on h)?"""
import sys

import numpy as np

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/string")
import test_string_core as T
from om_sampling.sidecar.methods import string_method as S


def run(n, hfac, iters):
    a, b = T._minimum([-0.279, 0.721]), T._minimum([0.3115, 0.014])
    z = S.linear_string([a, b], n, [1, 1], [0, 0])
    h = 0.2 / 4.0e4 * hfac  # roughly 0.2 / lam_max (lam_max ~ 4e4 on the grid) times hfac
    m = np.array([np.eye(2)] * n)
    for _ in range(iters):
        z = S.iterate(z, T._grad(z), m, h, [1, 1], [0, 0])
    g = T._grad(z)
    t = np.zeros_like(z); t[1:-1] = z[2:] - z[:-2]; t[0], t[-1] = z[1] - z[0], z[-1] - z[-2]
    t /= np.linalg.norm(t, axis=1)[:, None]
    gp = np.linalg.norm(g - (g * t).sum(1)[:, None] * t, axis=1)
    k = int(np.argmax(gp[1:-1])) + 1
    gpar = float(abs((g[k] * t[k]).sum()))
    print(f"N {n} h x{hfac}: max |g_perp| {gp[1:-1].max():.3e} at image {k} (|g_par| there {gpar:.2f}, "
          f"|g| max {np.linalg.norm(g, axis=1).max():.1f}); median |g_perp| {np.median(gp[1:-1]):.3e}")


for n in (31, 61, 121):
    for hfac, iters in ((1.0, 40000), (0.25, 160000)):
        run(n, hfac, iters)
