"""S2: near d = 0 our RMSD forces differ from PLUMED's by up to 1.3e-7 kJ/mol/nm (frame 0: d = 4.3e-5 nm, the
reference is that frame rounded). Hypothesis: PLUMED's OPTIMAL (safe, align == displace) derivative is
2 * 0.5/sqrt(dist_eig) * w_i * d_i with dist_eig = lambda_0 + rr00 + rr11 (the eigenvalue form, before its "safe"
recomputation of the value), which cancels catastrophically for small d; we normalise with the exact MSD. Check: rebuild
PLUMED's force from that formula in numpy and compare with PLUMED's dump (it should match to rounding) and with ours."""
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "plumed_driver")]
import ala2_case  # noqa: E402
from test_rmsd_plumed import _cases  # noqa: E402
from om_sampling.diagnostics.plumed_driver import run_driver  # noqa: E402
from om_sampling.runtime.openmm_torchforce import PathABias  # noqa: E402

ala2 = ala2_case.load()
cvs, biases, _ = _cases(ala2)
cv, b = cvs[0], biases[0]                                # "ro": OPTIMAL, uniform weights (align == displace)
pl = run_driver(os.path.join(os.path.dirname(__file__), "s2_driver"), ala2.frames, ala2.box, ala2.masses, [cv], [b])
pa = PathABias([cv], [b], ala2.make_system(), ala2.topology, cuda_graphs=False)
k, at = b.parameters["kappa"][0], b.parameters["at"][0]
ref = np.array(cv.parameters["reference"])
n = len(ref)
w = np.full(n, 1.0 / n)
yref = ref - w @ ref
print("frame  d (nm)      dist_exact     dist_eig - dist_exact   |F_ours-F_PLUMED|  |F_PLUMEDformula-F_PLUMED|")
for f in (0, 1, 7):
    x = pl["frames"][f][:n]
    X = x - w @ x
    rr00, rr11 = w @ (X * X).sum(1), w @ (yref * yref).sum(1)
    rr01 = (w[:, None, None] * X[:, :, None] * yref[:, None, :]).sum(0)
    r = rr01
    m = 2 * np.array([[-r[0, 0] - r[1, 1] - r[2, 2], -r[1, 2] + r[2, 1], r[0, 2] - r[2, 0], -r[0, 1] + r[1, 0]],
                      [0, -r[0, 0] + r[1, 1] + r[2, 2], -r[0, 1] - r[1, 0], -r[0, 2] - r[2, 0]],
                      [0, 0, r[0, 0] - r[1, 1] + r[2, 2], -r[1, 2] - r[2, 1]],
                      [0, 0, 0, r[0, 0] + r[1, 1] - r[2, 2]]])
    m = np.triu(m) + np.triu(m, 1).T
    lam, vec = np.linalg.eigh(m)
    q = vec[:, 0]
    R = np.array([[q[0]**2 + q[1]**2 - q[2]**2 - q[3]**2, 2 * (q[0] * q[3] + q[1] * q[2]), 2 * (-q[0] * q[2] + q[1] * q[3])],
                  [2 * (-q[0] * q[3] + q[1] * q[2]), q[0]**2 - q[1]**2 + q[2]**2 - q[3]**2, 2 * (q[0] * q[1] + q[2] * q[3])],
                  [2 * (q[0] * q[2] + q[1] * q[3]), 2 * (-q[0] * q[1] + q[2] * q[3]), q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2]])
    d = X - yref @ R.T
    dist_exact = w @ (d * d).sum(1)
    dist_eig = lam[0] + rr00 + rr11
    rmsd = np.sqrt(dist_exact)
    grad_plumed = 2 * 0.5 / np.sqrt(dist_eig) * w[:, None] * d          # PLUMED's derivative (prefactor from dist_eig)
    F_formula = -k * (rmsd - at) * grad_plumed
    xt = torch.tensor(pl["frames"][f], requires_grad=True)
    e = pa.module(xt, torch.tensor(ala2.box), *[torch.tensor([pa.initial_parameters[g]], dtype=torch.float64) for g in pa.param_names])
    F_ours = -torch.autograd.grad(e, xt)[0].numpy()[:n]
    print(f"{f:5d}  {rmsd:.3e}  {dist_exact:.6e}  {dist_eig - dist_exact:+.3e}             "
          f"{np.abs(F_ours - pl['forces'][f][:n]).max():.1e}            {np.abs(F_formula - pl['forces'][f][:n]).max():.1e}")
