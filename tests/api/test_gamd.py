"""runtime.gamd + analysis.gamd (2026-12-16, TODOLIST 1215 H44): Gaussian-accelerated MD.

gamd_parameters against the paper's formulas on hand numbers. Analytic DoubleWell2D (barrier 8 kJ/mol), total boost,
Reference: after the conventional stage the boost is on (k > 0, dV > 0 on some rows, never on stage-1 rows); the
exp-reweighted F(x) over 16 bins in [-0.8, 0.8] matches the exact bin free energies -kT ln of the integral of
exp(-barrier ((x/0.5)^2 - 1)^2 / kT) over each bin (quadrature: the histogram estimates bin integrals, not centre values)
within 4 block standard errors (4 blocks of the stage-2 rows). A run of N steps equals one stopped and resumed. Dihedral
boost on ala2 (Reference, short): runs, boosts only the torsion group (dV > 0 rows exist).
"""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def test_parameters():
    from om_sampling.runtime.gamd import gamd_parameters
    E, k0, k = gamd_parameters(10.0, 0.0, 6.0, 2.0, 25.0, "lower")
    assert E == 10.0 and k0 == 1.0 and k == 0.1                       # k0 = min(1, 25/2 * 10/4)
    E, k0, k = gamd_parameters(10.0, 0.0, 6.0, 100.0, 25.0, "lower")
    assert abs(k0 - 25.0 / 100.0 * 10.0 / 4.0) < 1e-15 and E == 10.0
    E, k0, k = gamd_parameters(10.0, 0.0, 6.0, 50.0, 25.0, "upper")  # k0 = (1 - 0.5) * 10 / 6 = 0.833
    assert abs(k0 - 0.5 * 10 / 6) < 1e-15 and abs(E - 10.0 / k0) < 1e-12


def _cfg(tmp_path, steps, name="dw"):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "gamd": {"boost": "total", "cmd_steps": 20000, "sigma0": 25.104},
           "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 50, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    p = tmp_path / f"{name}_{steps}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_gamd_doublewell_reweighting(tmp_path):
    from om_sampling.analysis.gamd import analyse
    from om_sampling.analysis.opes_dg import read_colvar
    from om_sampling.runtime.gamd import GaMD
    d = tmp_path / "dw"
    r = GaMD(_cfg(tmp_path, 400000), str(d)).run()
    par = r["parameters"]
    names, data = read_colvar(str(d / "colvar.dat"))
    stage, dv = data[:, names.index("stage")], data[:, names.index("dV_kJmol")]
    assert par["k"] > 0 and (dv[stage == 2] > 0).any() and (dv[stage == 1] == 0).all()
    s2 = data[stage == 2]
    Fs = []
    for blk in np.array_split(np.arange(len(s2)), 4):
        sub = np.vstack([data[stage == 1], s2[blk]])
        Fs.append(analyse(names, sub, "x", 0.0083144626 * 300, bins=16, rng=(-0.8, 0.8), discard=0.0)["F"])
    full = analyse(names, data, "x", 0.0083144626 * 300, bins=16, rng=(-0.8, 0.8), discard=0.0)
    F = np.array([np.nan if v is None else v for v in full["F"]])
    Fb = np.array([[np.nan if v is None else v for v in f] for f in Fs])
    mid = np.array(full["bins"])
    kt = 0.0083144626 * 300
    edges = np.linspace(-0.8, 0.8, 17)
    ex = np.array([-kt * np.log(np.mean(np.exp(-8.0 * ((g / 0.5) ** 2 - 1) ** 2 / kt)))
                   for g in (np.linspace(a, b, 2001) for a, b in zip(edges[:-1], edges[1:]))])
    ok = np.isfinite(F) & np.all(np.isfinite(Fb), axis=0)
    dF = (F - ex)[ok]
    dF -= dF.mean()
    Fb = Fb[:, ok] - ex[ok]
    Fb -= Fb.mean(axis=1, keepdims=True)
    se = Fb.std(axis=0, ddof=1) / 2.0
    print(f"  gamd: k0 {par['k0']:.3f}, <dV> {full['dV_mean']:.2f} kJ/mol (sd {full['dV_std']:.2f}); "
          f"max|F - exact| {np.abs(dF).max():.2f}, max se {se.max():.2f}, bins {ok.sum()}")
    assert ok.sum() >= 12 and np.all(np.abs(dF) < 4 * se)


def test_gamd_resume(tmp_path):
    from om_sampling.runtime.gamd import GaMD
    a, b = tmp_path / "a", tmp_path / "b"
    cfg = _cfg(tmp_path, 30000, "r")
    GaMD(cfg, str(a)).run()
    GaMD(cfg, str(b)).run(15000)
    GaMD(cfg, str(b)).run(30000)
    assert open(a / "colvar.dat").read() == open(b / "colvar.dat").read()
    assert json.load(open(a / "gamd.json"))["parameters"] == json.load(open(b / "gamd.json"))["parameters"]


def test_gamd_dihedral_ala2(tmp_path):
    from om_sampling.analysis.opes_dg import read_colvar
    from om_sampling.runtime.gamd import GaMD
    raw = {"system": {"loader": "ala2"}, "cvs": [{"name": "phi", "kind": "torsion", "atoms": "phi:1"}],
           "gamd": {"boost": "dihedral", "cmd_steps": 100},
           "run": {"steps": 200, "segment_steps": 10, "checkpoint_every": 100, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 1.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "ala2.yaml"
    p.write_text(yaml.safe_dump(raw))
    r = GaMD(str(p), str(tmp_path / "g")).run()
    names, data = read_colvar(str(tmp_path / "g" / "colvar.dat"))
    dv = data[data[:, names.index("stage")] == 2, names.index("dV_kJmol")]
    assert r["parameters"]["k"] > 0 and (dv > 0).any()
