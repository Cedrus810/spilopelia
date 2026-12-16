"""analysis.smd_work (2026-12-16, TODOLIST 1215 H12): steered-MD work and Jarzynski.

Exact: dragging a harmonic trap (kappa) on a harmonic potential (kx) from 0 to L has dF = 0.5 k_eff L^2,
k_eff = kx kappa / (kx + kappa) (both ensembles Gaussian). api: Harmonic2D (kx 40) + harmonic bias on x (kappa 500)
whose "at" moves 0 -> 0.3 nm over 4000 steps (update_schedule, applied every 20-step segment), 8 runs (Reference):
the final Jarzynski dF within 4 bootstrap standard errors (+0.1 kJ/mol) of 0.5 * 37.04 * 0.09 = 1.667 kJ/mol, and
<W> >= dF - 4 se (second law, up to noise). Bookkeeping: W on a hand-made colvar equals the formula row by row.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KX, KAPPA, L = 40.0, 500.0, 0.3


def _raw(seed):
    return {"system": {"loader": "analytic", "model": "harmonic", "kx": KX, "positions": [[0.0, 0.0, 0.0]]},
            "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
            "biases": [{"name": "us", "kind": "harmonic", "cvs": ["x"], "kappa": KAPPA, "at": 0.0,
                        "update_schedule": [{"step": 0, "at": [0.0]}, {"step": 4000, "at": [L]}]}],
            "run": {"steps": 4000, "segment_steps": 20, "checkpoint_every": 50, "platform": "Reference",
                    "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": seed}}


def test_bookkeeping():
    from om_sampling.analysis.smd_work import work_series
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict(_raw(1))
    x = np.array([0.0, 0.01, 0.03, 0.02])
    steps = np.array([0, 20, 40, 60])
    data = np.column_stack([steps, steps * 0.002, np.zeros(4), x])
    st, W = work_series(cfg, ["step", "time_ps", "bias_version", "x"], data)
    at = lambda s: L * s / 4000                                         # noqa: E731
    exp = np.cumsum([0] + [0.5 * KAPPA * ((x[i] - at(steps[i])) ** 2 - (x[i] - at(steps[i] - 20)) ** 2)
                           for i in range(1, 4)])
    assert np.allclose(W, exp, rtol=0, atol=1e-12)


def test_jarzynski_dragged_trap(tmp_path):
    from om_sampling.analysis.smd_work import run
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    dirs = []
    for seed in range(1, 9):
        d = tmp_path / f"p{seed}"
        Job.from_config(config_from_dict(_raw(seed)), outdir=str(d)).run()
        dirs.append(str(d))
    r = run(dirs, bootstrap=300)
    last = r["series"][-1]
    exact = 0.5 * KX * KAPPA / (KX + KAPPA) * L * L
    print(f"  dF Jarzynski {last['dF_jarzynski']:.3f} +- {last['dF_jarzynski_se']:.3f}, cumulant {last['dF_cumulant2']:.3f}, "
          f"<W> {last['W_mean']:.3f} +- sd {last['W_sd']:.3f}; exact {exact:.3f} kJ/mol")
    assert last["step"] == 4000 and r["boundaries"] == 201
    assert abs(last["dF_jarzynski"] - exact) < 4 * last["dF_jarzynski_se"] + 0.1
    assert last["W_mean"] >= last["dF_jarzynski"] - 4 * last["dF_jarzynski_se"]


def test_bar_gaussian_crooks():
    """Crooks-BAR (TODOLIST 1215 H45): Gaussian work distributions that satisfy Crooks exactly (W_F ~ N(dF + s^2/2kT,
    s^2), W_R ~ N(-dF + s^2/2kT, s^2)); 8 seeds x 200 + 150 works, s = 2 kT: the seed-mean estimate within 4 standard
    errors over the seeds of the true dF."""
    from om_sampling.analysis.smd_work import bar
    kt, dF, sd = 2.494, 5.0, 2 * 2.494
    est = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        wf = rng.normal(dF + sd * sd / (2 * kt), sd, 200)
        wr = rng.normal(-dF + sd * sd / (2 * kt), sd, 150)
        est.append(bar(wf, wr, kt))
    se = np.std(est, ddof=1) / np.sqrt(len(est))
    print(f"  BAR: {np.mean(est):.3f} +- {se:.3f} (exact {dF})")
    assert abs(np.mean(est) - dF) < 4 * se


def test_bar_cli_dragged_trap(tmp_path):
    """End to end: 6 forward and 6 reverse drags of the trap; BAR within 4 bootstrap s.e. (+0.1) of the exact dF."""
    import json
    from om_sampling.analysis.smd_work import main
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    fw, rv = [], []
    for seed in range(1, 7):
        d = tmp_path / f"f{seed}"
        Job.from_config(config_from_dict(_raw(seed)), outdir=str(d)).run()
        fw.append(str(d))
        r = _raw(100 + seed)
        r["system"]["positions"] = [[L * KAPPA / (KX + KAPPA), 0.0, 0.0]]
        r["biases"][0]["at"] = L
        r["biases"][0]["update_schedule"] = [{"step": 0, "at": [L]}, {"step": 4000, "at": [0.0]}]
        d = tmp_path / f"r{seed}"
        Job.from_config(config_from_dict(r), outdir=str(d)).run()
        rv.append(str(d))
    out = tmp_path / "w.json"
    assert main(fw + ["--reverse"] + rv + ["--bootstrap", "200", "--out", str(out)]) == 0
    b = json.load(open(out))["bar"]
    exact = 0.5 * KX * KAPPA / (KX + KAPPA) * L * L
    print(f"  BAR dragged trap: {b['dF']:.3f} +- {b['dF_se']:.3f}, exact {exact:.3f}")
    assert b["n_F"] == 6 and b["n_R"] == 6 and abs(b["dF"] - exact) < 4 * b["dF_se"] + 0.1


def test_hummer_szabo_pmf(tmp_path):
    """Hummer-Szabo PMF (TODOLIST 1215 H46) from 8 forward drags: G(x) on 10 bins in [0, 0.3] vs the bin-integrated
    exact 0.5 kx x^2 (shapes, mean removed) within 4 bootstrap standard errors per bin."""
    import json
    from om_sampling.analysis.smd_work import main
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    dirs = []
    for seed in range(1, 9):
        d = tmp_path / f"p{seed}"
        Job.from_config(config_from_dict(_raw(seed)), outdir=str(d)).run()
        dirs.append(str(d))
    out = tmp_path / "hs.json"
    assert main(dirs + ["--pmf", "x", "--bins", "10", "--range=0,0.3", "--bootstrap", "200", "--out", str(out)]) == 0
    p = json.load(open(out))["pmf"]
    G = np.array([np.nan if v is None else v for v in p["G"]])
    se = np.array([np.nan if v is None else v for v in p["G_se"]])
    kt = 0.0083144626 * 300
    edges = np.linspace(0, 0.3, 11)
    ex = np.array([-kt * np.log(np.mean(np.exp(-0.5 * KX * g * g / kt)))
                   for g in (np.linspace(a, b, 1001) for a, b in zip(edges[:-1], edges[1:]))])
    ok = np.isfinite(G) & np.isfinite(se)
    d = (G - ex)[ok]
    d -= d.mean()
    print(f"  Hummer-Szabo: bins {ok.sum()}, max|G - exact| {np.abs(d).max():.3f}, max se {se[ok].max():.3f}")
    assert ok.sum() >= 8 and np.all(np.abs(d) < 4 * se[ok])
