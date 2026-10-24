"""S-V2 reference (docs/design_string.md §3, [MRV14] Eq. 25): the MEP of the kappa-smoothed free energy W_kappa of the
Mueller-Brown particle (CVs x, y exact; F = U up to a constant), which a restrained string with spring kappa converges
to at finite temperature:
  exp(-beta W_k(z)) = int exp(-beta U(x)) exp(-beta kappa |x - z|^2 / 2) dx,  grad W_k(z) = kappa (z - <x>_z),
<x>_z by 2D quadrature on +-6 sigma (sigma = sqrt(kT / kappa)), then a zero-temperature string on grad W_k (M = I / m is
constant, so it only rescales the step). Writes sv2_reference_k<kappa>.json (string, W_k along it, saddle, barrier).
Run: PYTHONPATH=src python experiments/2026-10-21_string/sv2_reference.py [kappa] [n_images]"""
import json
import os
import sys

import numpy as np

from om_sampling.models import MullerBrown2D
from om_sampling.sidecar.methods import string_method as S

HERE = os.path.dirname(os.path.abspath(__file__))
KT = 0.0083144621 * 300.0
MB = MullerBrown2D()


def grad_wk(z, kappa, npts=61):
    sig = np.sqrt(KT / kappa)
    u = np.linspace(-6 * sig, 6 * sig, npts)
    gx, gy = np.meshgrid(u, u, indexing="ij")
    out = np.empty_like(z)
    for i, (zx, zy) in enumerate(z):
        x, y = zx + gx, zy + gy
        e = MB.energy_xy(x, y)
        lw = -(e - e.min()) / KT - (gx ** 2 + gy ** 2) / (2 * sig ** 2)
        w = np.exp(lw - lw.max())
        out[i] = kappa * (np.array([zx, zy]) - np.array([(w * x).sum(), (w * y).sum()]) / w.sum())
    return out


def main():
    kappa = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    z = S.linear_string([[-0.279, 0.721], [0.3115, 0.014]], n, [1, 1], [0, 0])
    h = 0.3 / kappa   # the run's effective step (step fraction 0.3 with M = I / m): the fixed point of evolve +
                      # linear reparametrization depends on h at O(h) (S-V1), so the reference uses the same one
    m = np.array([np.eye(2)] * n)
    disp = []
    for it in range(6000):
        g = grad_wk(z, kappa)
        zn = S.iterate(z, g, m, h, [1, 1], [0, 0])
        disp.append(float(np.abs(zn - z).max()))
        z = zn
    g = grad_wk(z, kappa)
    prof = S.profile(z, g)
    # dense reference on a finer string for the comparison of the finite-T string (distance to the polyline)
    out = {"kappa": kappa, "sigma_nm": float(np.sqrt(KT / kappa)), "n_images": n, "string": z.tolist(),
           "free_energy": prof.tolist(), "barrier": float(prof.max()), "last_displacement": disp[-1]}
    json.dump(out, open(os.path.join(HERE, f"sv2_reference_k{int(kappa)}_n{n}.json"), "w"), indent=1)
    print(f"kappa {kappa}, sigma {out['sigma_nm']:.4f} nm, {n} images: last displacement {disp[-1]:.1e} nm; W_k barrier "
          f"along the string {out['barrier']:.2f} kJ/mol; U barrier (zero-T string, test_string_core) for comparison")


if __name__ == "__main__":
    main()
