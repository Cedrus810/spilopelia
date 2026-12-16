"""analysis.remd (2026-12-16, TODOLIST 1215 H36): MBAR over T-REMD temperature slots.

Exact check: 1-D harmonic U = 0.5 k x^2 (k 40), slots 300 / 400 / 533 K, 3000 iid samples per slot from the exact
Boltzmann densities, six seeds. f_k vs the exact -0.5 ln(T_k / T_0) (1-D Gaussian partition functions), and F(x) at
T = 350 K (not a slot) vs 0.5 k x^2 on 20 central bins: seed-mean error within 4 standard errors over the seeds
(+0.02 kJ/mol for the bin width), the umbrella test's rule. End to end: a short runtime.remd run read by the CLI
(structure only).
"""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
KB = 0.0083144626
K = 40.0
T = np.array([300.0, 400.0, 533.0])


def test_mbar_over_temperatures_vs_exact():
    from om_sampling.analysis.remd import analyse
    df, dF = [], []
    for seed in range(1, 7):
        rng = np.random.default_rng(seed)
        slots = []
        for t in T:
            x = rng.normal(0.0, np.sqrt(KB * t / K), 3000)
            slots.append((t, ["step", "epot_kJmol", "x"], np.c_[np.arange(3000), 0.5 * K * x * x, x]))
        r = analyse(slots, "x", 350.0, bins=20, rng=(-0.5, 0.5), blocks=1)
        df.append(np.array(r["f_k"]) + 0.5 * np.log(T / T[0]))
        mid = np.array(r["bins"])
        F = np.array([np.nan if v is None else v for v in r["F"]])
        d = F - 0.5 * K * mid * mid
        dF.append(d - np.nanmean(d))
    for name, d in (("f_k", np.array(df)), ("F", np.array(dF))):
        se = d.std(axis=0, ddof=1) / np.sqrt(len(d))
        print(f"  remd MBAR {name}: max|mean error| {np.abs(d.mean(0)).max():.4f}, max se {se.max():.4f}")
        assert np.all(np.abs(d.mean(axis=0)) <= 4 * se + 0.02)


def test_cli_on_remd_run(tmp_path):
    from om_sampling.analysis.remd import main
    from om_sampling.runtime.remd import REMD
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": K, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "remd": {"temperatures": T.tolist(), "exchange_every": 50, "seed": 3},
           "run": {"steps": 4000, "segment_steps": 10, "checkpoint_every": 10, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    p = tmp_path / "remd.yaml"
    p.write_text(yaml.safe_dump(raw))
    REMD(str(p), str(tmp_path / "r")).run()
    out = tmp_path / "fes.json"
    assert main([str(tmp_path / "r"), "--cv", "x", "--bins", "12", "--out", str(out)]) == 0
    r = json.load(open(out))
    F = np.array([np.nan if v is None else v for v in r["F"]])
    assert len(r["f_k_err"]) == 3 and r["f_k_err"][0] == 0.0                         # H62
    assert r["T"] == 300.0 and r["f_k"][0] == 0.0 and np.nanmin(F) == 0.0 and np.isfinite(F).sum() >= 8


def test_cli_on_st_run(tmp_path):
    """runtime.st output (TODOLIST 1215 H39): structure only."""
    from om_sampling.analysis.remd import main
    from om_sampling.runtime.st import ST
    raw = {"system": {"loader": "analytic", "model": "harmonic", "kx": K, "positions": [[0.0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "st": {"temperatures": T.tolist(), "move_every": 50, "seed": 5},
           "run": {"steps": 20000, "segment_steps": 10, "checkpoint_every": 10, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    p = tmp_path / "st.yaml"
    p.write_text(yaml.safe_dump(raw))
    ST(str(p), str(tmp_path / "s")).run()
    out = tmp_path / "fes.json"
    assert main([str(tmp_path / "s"), "--cv", "x", "--bins", "12", "--temperature", "350", "--out", str(out)]) == 0
    r = json.load(open(out))
    F = np.array([np.nan if v is None else v for v in r["F"]])
    assert r["temperatures"] == T.tolist() and r["T"] == 350.0 and np.nanmin(F) == 0.0 and np.isfinite(F).sum() >= 8


def test_state_dg_vs_exact():
    """--state (TODOLIST 1215 H59): dG between x in [0, 0.1] and x in [0.1, 0.5] at 350 K for the exact harmonic
    samples of test_mbar_over_temperatures_vs_exact vs the Gaussian integrals (erf); seed-mean within 4 s.e."""
    from math import erf, sqrt
    from om_sampling.analysis.remd import analyse
    kt = KB * 350.0
    sd = sqrt(kt / K)
    P = lambda a, b: 0.5 * (erf(b / (sd * sqrt(2))) - erf(a / (sd * sqrt(2))))       # noqa: E731
    exact = -kt * np.log(P(0.1, 0.5) / P(0.0, 0.1))
    st = [("A", [("x", 0.0, 0.1)]), ("B", [("x", 0.1, 0.5)])]
    est, errs = [], []
    for seed in range(1, 7):
        rng = np.random.default_rng(seed)
        slots = []
        for t in T:
            x = rng.normal(0.0, np.sqrt(KB * t / K), 3000)
            slots.append((t, ["step", "epot_kJmol", "x"], np.c_[np.arange(3000), 0.5 * K * x * x, x]))
        r = analyse(slots, "x", 350.0, bins=10, rng=(-0.5, 0.5), blocks=4, states=st)
        est.append(r["dG"]["dG"])
        errs.append(r["dG"]["dG_err"])
    se = np.std(est, ddof=1) / np.sqrt(len(est))
    print(f"  dG: {np.mean(est):.3f} +- {se:.3f} (exact {exact:.3f}); block err {np.mean(errs):.3f}")
    assert abs(np.mean(est) - exact) < 4 * se and all(e is not None and e > 0 for e in errs)


def test_cv2_marginal():
    """--cv2 (TODOLIST 1215 H72): the 2-D F(x, y) marginalised over y equals the 1-D F(x) (same weights and x bins;
    exact up to round-off, 1e-9 kJ/mol)."""
    from om_sampling.analysis.remd import analyse
    rng = np.random.default_rng(2)
    slots = []
    for t in T:
        x = rng.normal(0.0, np.sqrt(KB * t / K), 2000)
        y = rng.normal(0.0, 0.1, 2000)
        slots.append((t, ["step", "epot_kJmol", "x", "y"], np.c_[np.arange(2000), 0.5 * K * x * x, x, y]))
    r = analyse(slots, "x", 350.0, bins=8, rng=(-0.4, 0.4), blocks=1, cv2="y")
    kt = KB * 350.0
    F2 = np.array([[np.nan if v is None else v for v in row] for row in r["fes2"]["F"]])
    with np.errstate(divide="ignore"):
        m = -kt * np.log(np.nansum(np.exp(-F2 / kt), axis=1))
    F = np.array([np.nan if v is None else v for v in r["F"]])
    ok = np.isfinite(F) & np.isfinite(m)
    d = (m - F)[ok]
    assert ok.sum() >= 6 and np.abs(d - d.mean()).max() < 1e-9
