"""Second check of the S-V1 residual model with the exact chord factor: the fraction of a segment an image moves per
iteration is f = h |g_par| / ds, and the chord's inward offset at that fraction is 0.5 k f (1 - f) ds^2, so
g_perp = 0.5 k |g_par| ds (1 - f). The f term (= 0.5 k h g_par^2) does not depend on ds: it is why the remainder after
removing only 0.5 k |g_par| ds stayed flat with N. Checked for N = 31, 61, 121 and for h and h / 4."""
import sys

import numpy as np

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/string")
import test_string_core as T
from om_sampling.sidecar.methods import string_method as S


def run(n, hfac, iters):
    a, b = T._minimum([-0.279, 0.721]), T._minimum([0.3115, 0.014])
    z = S.linear_string([a, b], n, [1, 1], [0, 0])
    h = 0.2 / 4.0e4 * hfac
    m = np.array([np.eye(2)] * n)
    for _ in range(iters):
        z = S.iterate(z, T._grad(z), m, h, [1, 1], [0, 0])
    g = T._grad(z)
    t = z[2:] - z[:-2]
    t /= np.linalg.norm(t, axis=1)[:, None]
    gi = g[1:-1]
    gperp = (gi * np.stack([-t[:, 1], t[:, 0]], axis=1)).sum(1)
    gpar = np.abs((gi * t).sum(1))
    p0, p1, p2 = z[:-2], z[1:-1], z[2:]
    cross = (p1 - p0)[:, 0] * (p2 - p1)[:, 1] - (p1 - p0)[:, 1] * (p2 - p1)[:, 0]
    k = 2 * cross / (np.linalg.norm(p1 - p0, axis=1) * np.linalg.norm(p2 - p1, axis=1) * np.linalg.norm(p2 - p0, axis=1))
    ds = np.linalg.norm(z[1:] - z[:-1], axis=1).mean()
    f = h * gpar / ds
    gmax = np.linalg.norm(g, axis=1).max()
    r1 = np.abs(gperp - 0.5 * k * gpar * ds).max() / gmax
    r2 = np.abs(gperp - 0.5 * k * gpar * ds * (1 - f)).max() / gmax
    print(f"N {n:3d} h x{hfac}: raw {np.abs(gperp).max() / gmax:.2e}; minus 0.5 k |g_par| ds: {r1:.2e}; "
          f"minus 0.5 k |g_par| ds (1 - f): {r2:.2e}; f max {f.max():.3f}")
    return r2


r = {n: run(n, 1.0, 40000) for n in (31, 61, 121)}
print(f"order of the remainder (N 31 -> 121): {np.log(r[31] / r[121]) / np.log(4):.2f}")
run(121, 0.25, 160000)
