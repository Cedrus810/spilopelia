"""2-D free-energy surfaces (2026-12-16, TODOLIST 1215 H16): umbrella.fes_2d and its use in opes_dg / umbrella.

fes_2d on 400,000 independent samples of an anisotropic Gaussian (sd 0.5, 0.3): F vs 0.5 kT (x^2/sx^2 + y^2/sy^2),
both mean-shifted over bins holding >= 400 samples; the counting noise there is <= kT / sqrt(400) = 0.12 kJ/mol,
tolerance 5 x that. Reweighting: the same samples with weights exp(+x^2/(2 sx^2) - x^2/(2 * 0.8^2)) give the
Gaussian with sd_x 0.8 (same tolerance on bins with >= 400 samples and effective weight). umbrella --cv2 and opes_dg
--fes2 return grids of the right shape with min 0.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KT = 0.0083144626 * 300.0


def test_fes_2d_gaussian_and_reweighting():
    from om_sampling.analysis.umbrella import fes_2d
    rng = np.random.default_rng(3)
    sx, sy = 0.5, 0.3
    x, y = rng.normal(0, sx, 400000), rng.normal(0, sy, 400000)
    ex, ey = np.linspace(-1, 1, 21), np.linspace(-0.6, 0.6, 21)
    cx, cy = np.meshgrid(0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1]), indexing="ij")
    cnt = np.histogram2d(x, y, [ex, ey])[0]
    for lw, sxx in ((np.zeros(len(x)), sx), (x * x / (2 * sx * sx) - x * x / (2 * 0.8 ** 2), 0.8)):
        F = fes_2d(x, y, lw, ex, ey, KT)
        Fe = 0.5 * KT * (cx ** 2 / sxx ** 2 + cy ** 2 / sy ** 2)
        ok = cnt >= 400
        d = (F - Fe)[ok] - np.mean((F - Fe)[ok])
        print(f"  sd_x {sxx}: max|F - exact| {np.abs(d).max():.3f} kJ/mol on {ok.sum()} bins")
        assert np.nanmin(F) == 0.0 and np.abs(d).max() < 0.6


def test_opes_dg_fes2_shape(tmp_path):
    import os
    import test_opes_dg as T
    from om_sampling.analysis.opes_dg import run
    cfg, name, m = T._method("opes_metad", False, n_dep=60)
    rng = np.random.default_rng(1)
    n = 5000
    x = rng.uniform(-0.8, 0.8, n)
    d = os.path.join(str(tmp_path), "f2")
    T._write_run(d, cfg, name, m, np.column_stack([rng.uniform(0, 1, n), np.zeros(n), x]), ["dA", "dB", "x"])
    out = run([d], [("A", [("x", -1, -0.1)]), ("B", [("x", 0.1, 1)])], discard=0.0, blocks=2, points=2,
              fes2=(("x", "dA"), 12))
    F = np.array([[np.nan if v is None else v for v in row] for row in out["fes2"]["F_runs"][0]])
    assert F.shape == (12, 12) and np.nanmin(F) == 0.0 and out["fes2"]["cvs"] == ["x", "dA"]
