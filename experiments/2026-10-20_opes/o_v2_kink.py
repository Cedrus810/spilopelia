"""Check of the O-V2 hypothesis: the large differences sit at kernel cutoffs (|x - c|/sigma = cutoff), where the
shifted kernel has a derivative jump h e^{-c^2/2} c/sigma that V = kT p log(P/Z + eps) amplifies by 1/(P/Z + eps);
with the default cutoff e^{-c^2/2} = eps. Same state as o_v2_diag.py (80 bins)."""
import sys

import numpy as np

sys.path.insert(0, "tests"); sys.path.insert(0, "tests/opes")
sys.path.insert(0, "experiments/2026-10-20_opes")
from o_v2_diag import state  # noqa: E402  (prints its table on import; ignored)

m = state(80)
cut = np.sqrt(m.cutoff2)
print(f"\nkink check: cutoff {cut:.4f}, exp(-cutoff^2/2) = {m.val_at_cutoff:.4e}, epsilon = {m.epsilon:.4e}")
xs = np.random.default_rng(3).uniform(-0.95, 0.95, 4000)
h = 1e-6
Gp = np.array([m.bias_and_derivatives([x])[1][0] for x in xs])
Gx = np.array([(m.bias_and_derivatives([x + h])[0] - m.bias_and_derivatives([x - h])[0]) / (2 * h) for x in xs])
dist = np.array([min(abs(abs(x - k[1][0]) / k[2][0] - cut) for k in m.kernels) for x in xs])  # in sigma units
q = np.array([m.prob_and_derivatives([x])[0] / m.zed + m.epsilon for x in xs])
err = np.abs(Gp - Gx)
for lo, hi in ((0, 0.05), (0.05, 0.5), (0.5, 1e9)):
    sel = (dist >= lo) & (dist < hi)
    print(f"  points {lo}..{hi} sigma from a cutoff: {sel.sum():4d}, max |PLUMED force - dV/dx| "
          f"{err[sel].max() if sel.any() else 0:.2e}")
top = np.argsort(err)[-5:]
for i in top:
    print(f"  x {xs[i]:+.4f}: |d| {err[i]:.1f}, distance to a cutoff {dist[i]:.3f} sigma, P/Z + eps {q[i]:.2e}")
# the jump the hypothesis predicts at one cutoff in an empty region: kT p / (P/Z + eps) / Zed / KDEnorm * h e^{-c^2/2} c/sigma
k = m.kernels[int(np.argmax([kk[0] for kk in m.kernels]))]
pred = m.kbt * m.prefactor / m.epsilon / m.zed / m.kdenorm * k[0] * m.val_at_cutoff * cut / k[2][0]
print(f"  predicted derivative jump at an isolated cutoff of the highest kernel (P ~ 0): {pred:.1f} kJ/mol/nm")

# discriminating check: PLUMED force - exact dV/dx should equal, point by point,
#   kT p / (q Zed KDEnorm) * sum_k [inside cutoff] h_k e^{-c^2/2} (x - c_k) / sigma_k^2
# (PLUMED differentiates the shifted kernel h (e^{-d^2/2} - e^{-c^2/2}) as -d/sigma * (shifted value), the exact
# derivative is -d/sigma * h e^{-d^2/2}). Compared with the exact derivative computed analytically (no FD noise).
pred, exact_an = [], []
for x in xs:
    s = 0.0
    dp_exact = 0.0
    for hh, c, sg in m.kernels:
        dd = (x - c[0]) / sg[0]
        if dd * dd < m.cutoff2:
            s += hh * m.val_at_cutoff * dd / sg[0]
            dp_exact -= dd / sg[0] * hh * np.exp(-0.5 * dd * dd)
    qq = m.prob_and_derivatives([x])[0] / m.zed + m.epsilon
    pred.append(m.kbt * m.prefactor / (qq * m.zed * m.kdenorm) * s)
    exact_an.append(m.kbt * m.prefactor / qq * dp_exact / m.kdenorm / m.zed)
pred, exact_an = np.array(pred), np.array(exact_an)
print(f"  closed form vs measured (PLUMED force - analytic exact dV/dx): max |d| "
      f"{np.abs((Gp - exact_an) - pred).max():.1e} (max |closed form| {np.abs(pred).max():.1f}); "
      f"analytic vs FD exact derivative: max |d| {np.abs(exact_an - Gx).max():.1e}")
