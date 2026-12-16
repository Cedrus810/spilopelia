"""analysis.umbrella (2026-12-15, TODOLIST 1215 H4): MBAR on umbrella windows.

Exact check: double well U = EB (x^2 - 1)^2 (EB 10 kJ/mol, 300 K), 17 harmonic windows (kappa 100, centres -1.6..1.6 every 0.2),
2000 independent samples per window drawn from the exact biased densities (inverse CDF on a 2e5-point grid), six
independent seeds. MBAR f_k vs quadrature f_k, and the shape of F(x) vs U(x) on 24 bins in [-1.2, 1.2]: the seed-mean
error must lie within 4 standard errors measured over the seeds (+0.02 kJ/mol for the bin-width discretisation), i.e.
the test checks for bias at the level of the sampling noise, not tighter. End to end: three api windows on the analytic harmonic model
(Reference, short) through the CLI; checks structure only (finite F with min 0, f_k of window 0 = 0).
"""
import json
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KT = 0.0083144626 * 300.0
EB, KAPPA = 10.0, 100.0
CENTRES = np.linspace(-1.6, 1.6, 17)    # spacing 0.2 ~ 1.5 window widths: neighbours overlap


def _u(x):
    return EB * (x * x - 1) ** 2


def _one(seed, g, cdfs):
    from om_sampling.analysis.umbrella import fes_1d, mbar
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.interp(rng.random(2000), cdf, g) for cdf in cdfs])
    u = np.array([0.5 * KAPPA * (x - c) ** 2 / KT for c in CENTRES])   # bias only: U is common to every window
    f, logw, it = mbar(u, np.full(len(CENTRES), 2000))
    edges = np.linspace(-1.2, 1.2, 25)
    return f * KT, fes_1d(x, logw, edges, KT), edges, it


def test_mbar_vs_exact():
    g = np.linspace(-2.6, 2.6, 200001)
    cdfs, f_exact = [], []
    for c in CENTRES:
        p = np.exp(-(_u(g) + 0.5 * KAPPA * (g - c) ** 2) / KT)
        f_exact.append(-KT * math.log(p.sum()))
        cdfs.append(np.cumsum(p) / p.sum())
    f_exact = np.array(f_exact) - f_exact[0]
    runs = [_one(s, g, cdfs) for s in range(1, 7)]
    edges = runs[0][2]
    mid = 0.5 * (edges[1:] + edges[:-1])
    Fe = _u(mid) - _u(mid).min()
    df = np.array([r[0] - f_exact for r in runs])                   # (seeds, K)
    dF = np.array([r[1] - Fe for r in runs])                        # (seeds, bins); both min-shifted
    dF -= dF.mean(axis=1, keepdims=True)                            # the shift is arbitrary: compare shapes
    for name, d in (("f_k", df), ("F", dF)):
        se = d.std(axis=0, ddof=1) / np.sqrt(len(d))
        z = np.abs(d.mean(axis=0)) / np.maximum(se, 1e-12)
        print(f"  {name}: max|mean error| {np.abs(d.mean(0)).max():.3f} kJ/mol, max se {se.max():.3f}, max z {z.max():.2f}")
        assert np.all(np.abs(d.mean(axis=0)) < 4 * se + 0.02)       # no bias beyond 4 s.e. (0.02: bin discretisation)
    print(f"  MBAR iterations {runs[0][3]}")


def test_wham_vs_exact():
    """--method wham (TODOLIST 1215 H32) on the same synthetic windows: 48 bins on [-2.4, 2.4] (every window's frames
    inside), F compared with U on the 24 central bins and f_k with quadrature, as for MBAR. Extra allowance for the
    bias taken at the bin centre: at most 0.5 kappa (h/2)^2 = 0.125 kJ/mol (h = 0.1 nm) per bin."""
    from om_sampling.analysis.umbrella import wham
    g = np.linspace(-2.6, 2.6, 200001)
    cdfs, f_exact = [], []
    for c in CENTRES:
        p = np.exp(-(_u(g) + 0.5 * KAPPA * (g - c) ** 2) / KT)
        f_exact.append(-KT * math.log(p.sum()))
        cdfs.append(np.cumsum(p) / p.sum())
    f_exact = np.array(f_exact) - f_exact[0]
    edges = np.linspace(-2.4, 2.4, 49)
    mid = 0.5 * (edges[1:] + edges[:-1])
    central = np.abs(mid) < 1.2
    Fe = _u(mid[central]) - _u(mid[central]).min()
    u = np.array([0.5 * KAPPA * (mid - c) ** 2 / KT for c in CENTRES])
    df, dF = [], []
    for seed in range(1, 7):
        rng = np.random.default_rng(seed)
        n = np.array([np.histogram(np.interp(rng.random(2000), cdf, g), edges)[0] for cdf in cdfs])
        assert n.sum() == 2000 * len(CENTRES)
        f, lp, it = wham(u, n)
        F = -KT * lp[central]
        df.append(f * KT - f_exact)
        dF.append(F - F.min() - Fe)
    df, dF = np.array(df), np.array(dF)
    dF -= dF.mean(axis=1, keepdims=True)
    allow = 0.5 * KAPPA * 0.05 ** 2
    for name, d in (("f_k", df), ("F", dF)):
        se = d.std(axis=0, ddof=1) / np.sqrt(len(d))
        print(f"  WHAM {name}: max|mean error| {np.abs(d.mean(0)).max():.3f} kJ/mol, max se {se.max():.3f}")
        assert np.all(np.abs(d.mean(axis=0)) < 4 * se + 0.02 + allow)
    print(f"  WHAM iterations {it}")


def test_cli_on_api_windows(tmp_path):
    from om_sampling.analysis.umbrella import main
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    dirs = []
    for k, c in enumerate((-0.15, 0.0, 0.15)):
        raw = {"system": {"loader": "analytic", "model": "harmonic", "positions": [[c, 0.0, 0.0]]},
               "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
               "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": 300.0, "at": c}],
               "run": {"steps": 2000, "segment_steps": 10, "checkpoint_every": 100, "platform": "Reference",
                       "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261215 + k}}
        d = tmp_path / f"w{k}"
        Job.from_config(config_from_dict(raw), outdir=str(d)).run()
        dirs.append(str(d))
    out = tmp_path / "fes.json"
    assert main(dirs + ["--cv", "x", "--bins", "20", "--out", str(out)]) == 0
    r = json.load(open(out))
    F = np.array([np.nan if v is None else v for v in r["F"]])
    assert r["f_k"][0] == 0.0 and len(r["f_k"]) == 3 and r["n_frames"] == [181, 181, 181]   # 201 rows (step 0 included), 20 discarded
    assert np.nanmin(F) == 0.0 and np.isfinite(F).sum() >= 15
    assert len(r["f_k_err"]) == 3 and r["f_k_err"][0] == 0.0 and all(e > 0 for e in r["f_k_err"][1:])   # H62
    out2 = tmp_path / "fes2.json"                                    # --cv2 (2026-12-16): the 2-D grid
    assert main(dirs + ["--cv", "x", "--cv2", "x", "--bins", "8", "--out", str(out2)]) == 0
    F2 = np.array([[np.nan if v is None else v for v in row] for row in json.load(open(out2))["fes2"]["F"]])
    assert F2.shape == (8, 8) and np.nanmin(F2) == 0.0 and np.isfinite(np.diag(F2)).all()
    out3 = tmp_path / "wham.json"                                    # --method wham (TODOLIST 1215 H32)
    assert main(dirs + ["--cv", "x", "--bins", "20", "--method", "wham", "--out", str(out3)]) == 0
    r3 = json.load(open(out3))
    F3 = np.array([np.nan if v is None else v for v in r3["F"]])
    assert r3["method"] == "wham" and r3["f_k"][0] == 0.0 and np.nanmin(F3) == 0.0 and np.isfinite(F3).sum() >= 15
    out6 = tmp_path / "conv.json"                                    # --convergence (TODOLIST 1215 H66)
    assert main(dirs + ["--cv", "x", "--bins", "10", "--range=-0.3,0.3", "--convergence", "3", "--out", str(out6)]) == 0
    cv = json.load(open(out6))["convergence"]
    assert [c["fraction"] for c in cv] == [1 / 3, 2 / 3, 1.0] and cv[-1]["max_abs_diff"] < 1e-9
    out5 = tmp_path / "dg.json"                                      # --state (TODOLIST 1215 H59)
    assert main(dirs + ["--cv", "x", "--bins", "10", "--state", "A:x=-0.3,0", "--state", "B:x=0,0.3",
                        "--out", str(out5)]) == 0
    g = json.load(open(out5))["dG"]
    assert g["states"] == ["A", "B"] and np.isfinite(g["dG"]) and g["dG_err"] is not None
    out4 = tmp_path / "sub.json"                                     # --subsample (TODOLIST 1215 H55)
    assert main(dirs + ["--cv", "x", "--bins", "10", "--subsample", "--out", str(out4)]) == 0
    r4 = json.load(open(out4))
    assert len(r4["g"]) == 3 and all(g >= 1 for g in r4["g"])
    assert all(n <= 181 for n in r4["n_frames"]) and sum(r4["n_frames"]) < 3 * 181


def test_statistical_inefficiency_ar1():
    """--subsample (TODOLIST 1215 H55): an AR(1) series x_t = phi x_{t-1} + noise has g = (1 + phi) / (1 - phi);
    phi 0.9 -> 19. Eight series of 20,000: the mean estimate within 4 standard errors over the series of 19."""
    from om_sampling.analysis.umbrella import statistical_inefficiency
    phi, gs = 0.9, []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        e = rng.normal(size=20000)
        x = np.zeros(20000)
        for t in range(1, 20000):
            x[t] = phi * x[t - 1] + e[t]
        gs.append(statistical_inefficiency(x))
    se = np.std(gs, ddof=1) / np.sqrt(len(gs))
    print(f"  g: {np.mean(gs):.2f} +- {se:.2f} (exact 19)")
    assert abs(np.mean(gs) - 19.0) < 4 * se
    assert statistical_inefficiency(np.random.default_rng(1).normal(size=5000)) < 1.2


def test_kish():
    """Kish effective sample size (TODOLIST 1215 H57): equal weights -> N; weights 1, 1, 2 -> 16 / 6."""
    from om_sampling.analysis.umbrella import kish
    assert abs(kish(np.zeros(50)) - 50) < 1e-12
    assert abs(kish(np.log([1.0, 1.0, 2.0])) - 16 / 6) < 1e-12
