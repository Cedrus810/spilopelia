"""Discriminating check of the S-V1 residual mechanism. Hypothesis: at the fixed point of evolve (tangential step
h g_par) + linear-interpolation reparametrization (new images on chords, which lie inside a curve of curvature k by a
sagitta), h g_perp balances the inward pull: g_perp ~= 0.5 k |g_par| ds (signed with the curvature; first version used g_par with its sign, which was wrong), independent of h and first order in ds.
Prediction checked image by image on the converged N = 121 string (discrete curvature from three consecutive images)."""
import sys

import numpy as np

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/string")
import test_string_core as T
from om_sampling.sidecar.methods import string_method as S

n = 121
a, b = T._minimum([-0.279, 0.721]), T._minimum([0.3115, 0.014])
z = S.linear_string([a, b], n, [1, 1], [0, 0])
h = 0.2 / 4.0e4
m = np.array([np.eye(2)] * n)
for _ in range(60000):
    z = S.iterate(z, T._grad(z), m, h, [1, 1], [0, 0])
g = T._grad(z)
t = z[2:] - z[:-2]
t /= np.linalg.norm(t, axis=1)[:, None]
gi = g[1:-1]
gpar = (gi * t).sum(1)
nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
gperp = (gi * nrm).sum(1)                                    # signed
ds = np.linalg.norm(z[1:] - z[:-1], axis=1).mean()
# signed discrete curvature (Menger) at each interior image
p0, p1, p2 = z[:-2], z[1:-1], z[2:]
cross = (p1 - p0)[:, 0] * (p2 - p1)[:, 1] - (p1 - p0)[:, 1] * (p2 - p1)[:, 0]
k = 2 * cross / (np.linalg.norm(p1 - p0, axis=1) * np.linalg.norm(p2 - p1, axis=1) * np.linalg.norm(p2 - p0, axis=1))
pred = 0.5 * k * np.abs(gpar) * ds        # the chord's sagitta points to the centre of curvature whatever the direction of the tangential step
sel = np.abs(gperp) > 0.2 * np.abs(gperp).max()
ratio = gperp[sel] / pred[sel]
print(f"N {n}, ds {ds:.4e} nm: images with |g_perp| > 20% of max: {sel.sum()}; g_perp / (0.5 k |g_par| ds): "
      f"median {np.median(ratio):+.3f}, range {ratio.min():+.3f}..{ratio.max():+.3f}")
print(f"max |g_perp| {np.abs(gperp).max():.3f}; max |g_perp - pred| {np.abs(gperp - pred).max():.3f}; "
      f"corr(g_perp, pred) {np.corrcoef(gperp, pred)[0, 1]:.4f}")
