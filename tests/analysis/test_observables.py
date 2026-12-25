"""observables and maxent (2026-12-23, TODOLIST 24, 25)."""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _two_state(n=1000, f=0.3):
    """atoms 0-1 at 0.2 or 0.6 nm, torsion 2-3-4-5 at -60 or 120 degrees, state 2 in the fraction f"""
    k = np.arange(n) % 10 < round(10 * f)
    x = np.zeros((n, 6, 3))
    x[:, 1, 0] = np.where(k, 0.6, 0.2)
    phi = np.radians(np.where(k, 120.0, -60.0))
    x[:, 2] = [0.1, 1.0, 0]
    x[:, 4] = [0, 1.0, 0.1]
    x[:, 3] = [0, 1.0, 0]
    x[:, 5] = np.stack([0.1 * np.cos(phi), 1.0 + 0.1 * np.sin(phi), np.full(n, 0.1)], -1)
    return x, k, phi


def test_two_state_averages():
    from om_sampling.analysis.observables import analyse, matrix, parse
    x, k, phi = _two_state()
    r = np.where(k, 0.6, 0.2)
    obs = parse([dict(name="n", kind="noe", pairs=[[0, 1]], unit="A", exp=2.5, sigma=0.2), dict(name="nn", kind="noe", pairs=[[0, 1]], unit="nm"),
                 dict(name="n2", kind="noe", pairs=[[0, 1], [1, 0]], unit="nm"), dict(name="na", kind="noe", pairs=[[0, 1], [1, 0]], unit="nm", average=True),
                 dict(name="e", kind="fret", atoms=[0, 1], r0=5.0, unit="A", exp=0.7, sigma=0.05), dict(name="enm", kind="fret", atoms=[0, 1], r0=0.5, unit="nm"),
                 dict(name="j", kind="karplus", atoms=[2, 3, 4, 5], set="HNHA")])
    G = matrix(obs, ((i, y, None) for i, y in enumerate(x)))
    v = {o["name"]: o for o in analyse(obs, G)["observables"]}
    noe = (0.7 * 0.2 ** -6 + 0.3 * 0.6 ** -6) ** (-1 / 6)
    from om_sampling.cv.reference import _tors
    t = np.array([_tors(y[3] - y[2], y[4] - y[3], y[5] - y[4]) for y in x[:10]]) - np.pi / 3
    J = np.mean(6.51 * np.cos(t) ** 2 - 1.76 * np.cos(t) + 1.60)
    fret = 0.7 / (1 + 0.4 ** 6) + 0.3 / (1 + 1.2 ** 6)
    assert abs(v["n"]["calc"] - 10 * noe) < 1e-12 and abs(v["nn"]["calc"] - noe) < 1e-12 and abs(v["n2"]["calc"] - noe * 2 ** (-1 / 6)) < 1e-12
    assert abs(v["na"]["calc"] - noe) < 1e-12 and abs(v["e"]["calc"] - fret) < 1e-12 and abs(v["enm"]["calc"] - fret) < 1e-12 and abs(v["j"]["calc"] - J) < 1e-12
    assert abs(v["n"]["z"] - (10 * noe - 2.5) / 0.2) < 1e-10 and v["n"]["calc_se"] < 1e-12               # every block holds the same mix
    w = np.where(k, 0.5 / k.sum(), 0.5 / (~k).sum())
    assert abs(analyse(obs, G, w)["observables"][4]["calc"] - 0.5 * (1 / (1 + 0.4 ** 6) + 1 / (1 + 1.2 ** 6))) < 1e-12


def test_refusals():
    from om_sampling.analysis.observables import parse
    ok = dict(name="n", kind="noe", pairs=[[0, 1]], unit="A")
    for bad in (dict(ok, unit="pm"), dict(ok, exp=1.0), dict(ok, foo=1), dict(ok, pairs=[[0, 1, 2]]), dict(name="j", kind="karplus", atoms=[0, 1, 2, 3], A=1),
                dict(name="f", kind="fret", atoms=[0, 1], unit="nm")):
        with pytest.raises(ValueError):
            parse([bad])
    with pytest.raises(ValueError):
        parse([ok, ok])


def test_block_error_matches_the_spread():
    """correlated two-state series: block errors of 200 independent runs agree with the spread of their means"""
    from om_sampling.analysis.observables import analyse
    rng = np.random.default_rng(0)
    m, e = [], []
    for _ in range(200):
        s = np.cumsum(rng.random(4000) < 0.05) % 2
        r = analyse([dict(name="e", kind="fret", unit="nm")], s[:, None].astype(float), blocks=10)["observables"][0]
        m.append(r["calc"])
        e.append(r["calc_se"])
    print(f"  spread {np.std(m):.4f}, block error {np.sqrt(np.mean(np.square(e))):.4f}")
    assert 0.8 < np.sqrt(np.mean(np.square(e))) / np.std(m) < 1.2


# ---------------------------------------------------------------------------------------------------- 25
def test_two_state_closed_form():
    """one observable, two states: weights solve <z> = theta l; theta -> 0 hits the target, theta -> infinity keeps the prior"""
    from scipy.optimize import brentq

    from om_sampling.analysis.maxent import analyse
    g = np.repeat([0.0, 1.0], [70, 30])[:, None]
    for th in (1e-6, 0.5, 10.0, 1e7):
        r = analyse(g, [0.6], [0.1], thetas=[th])
        l = brentq(lambda l: (0.3 * np.exp(-4 * l) * 4 - 0.7 * np.exp(6 * l) * 6) / (0.3 * np.exp(-4 * l) + 0.7 * np.exp(6 * l)) - th * l, -50, 50, xtol=1e-15)
        p = 0.3 * np.exp(-4 * l) / (0.3 * np.exp(-4 * l) + 0.7 * np.exp(6 * l))
        assert abs(r["scan"][0]["calc"][0] - p) < 1e-9
    assert abs(analyse(g, [0.6], [0.1], thetas=[1e-6])["scan"][0]["calc"][0] - 0.6) < 1e-5 and abs(p - 0.3) < 1e-5


def test_against_direct_minimisation():
    """primal function minimised over all weights by scipy = the dual solution"""
    from scipy.optimize import minimize

    from om_sampling.analysis.maxent import analyse
    rng = np.random.default_rng(1)
    g, w0 = rng.normal(size=(25, 3)), rng.random(25)
    e, s, th = np.array([0.4, -0.3, 0.2]), np.array([0.1, 0.2, 0.15]), 3.0
    p0 = w0 / w0.sum()

    def prim(a):
        w = np.exp(a - a.max())
        w /= w.sum()
        return 0.5 * (((w @ g - e) / s) ** 2).sum() + th * (w @ np.log(w / p0))
    m = minimize(prim, np.log(p0), method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
    r = analyse(g, e, s, w0, [th])
    q = r["scan"][0]
    w = np.exp(r["logweights"][th])
    assert abs(prim(np.log(w)) - m.fun) < 1e-7 and prim(np.log(w)) <= m.fun + 1e-12
    assert abs(w.sum() - 1) < 1e-12 and abs(q["KL"] - w @ np.log(w / p0)) < 1e-12


def test_recovers_a_perturbed_ensemble():
    """data from a reweighted Gaussian; zero-weight frames stay out; held-out error; target out of reach is flagged"""
    from om_sampling.analysis.maxent import analyse
    rng = np.random.default_rng(2)
    x = rng.normal(size=20000)
    f = np.column_stack([np.tanh(x - c) for c in np.linspace(-2, 2, 12)])
    true = np.exp(0.7 * x)
    true /= true.sum()
    sig = np.full(12, 0.02)
    exp = true @ f + rng.normal(size=12) * sig
    w0 = np.ones(len(x))
    w0[:100] = 0
    r = analyse(f, exp, sig, w0, [0.1, 1, 10, 1000, 1e5], folds=4)
    s = {q["theta"]: q for q in r["scan"]}
    print("  theta, chi2, held out, phi:", [(t, round(q["chi2"], 2), round(q["chi2_held_out"], 2), round(q["phi"], 2)) for t, q in s.items()], "prior", round(r["chi2_prior"], 1))
    assert s[1.0]["chi2"] < 2 and s[1.0]["chi2_held_out"] < 0.05 * r["chi2_prior"] and s[1e5]["chi2"] > 0.5 * r["chi2_prior"]
    assert all(a["chi2"] <= b["chi2"] + 1e-9 for a, b in zip(r["scan"][1:], r["scan"])) and np.isneginf(r["logweights"][1.0][:100]).all() and not r["outside"]
    w = np.exp(r["logweights"][1.0])
    assert abs(w @ x - true @ x) < 0.1 < abs(x.mean() - true @ x)
    out = analyse(f, np.r_[1.5, exp[1:]], sig, None, [1.0])["outside"]
    assert [o["name"] for o in out] == ["0"]


def test_yaml_to_weights(tmp_path, capsys):
    import mdtraj as md

    from om_sampling.analysis import maxent, observables
    x, k, _ = _two_state()
    top = md.Topology()
    r = top.add_residue("LIG", top.add_chain())
    for i in range(6):
        top.add_atom(f"C{i}", md.element.carbon, r)
    md.Trajectory(x[:1].astype(np.float32), top).save_pdb(str(tmp_path / "t.pdb"))
    md.Trajectory(x.astype(np.float32), top).save_dcd(str(tmp_path / "t.dcd"))
    e = 0.5 / (1 + 0.4 ** 6) + 0.5 / (1 + 1.2 ** 6)                       # the FRET value of a 50 : 50 mixture
    (tmp_path / "o.yaml").write_text(f"observables:\n- {{name: e, kind: fret, atoms: ['0:C0', '0:C1'], r0: 5.0, unit: A, exp: {e}, sigma: 0.001}}\n"
                                     "- {name: far, kind: noe, pairs: [[0, 1]], unit: A, exp: 1.0, sigma: 0.1}\n")
    observables.main([str(tmp_path / "o.yaml"), str(tmp_path / "t.dcd"), "--top", str(tmp_path / "t.pdb"), "--matrix", str(tmp_path / "m.npz"), "--out", str(tmp_path / "o.json")])
    d = dict(np.load(tmp_path / "m.npz"))
    assert abs(d["exp"][1] - 0.1 ** -6) < 1e-3 and abs(d["sigma"][1] - 6 * 0.1 ** -7 * 0.01) < 1e-2
    maxent.main([str(tmp_path / "m.npz"), "--theta", "1", "--out", str(tmp_path / "w.json")])
    assert "far" in capsys.readouterr().err
    d["exp"][1] = np.nan
    np.savez(tmp_path / "m2.npz", **d)
    maxent.main([str(tmp_path / "m2.npz"), "--theta", "1", "--save-weights", "0.01", str(tmp_path / "w.npy"), "--out", str(tmp_path / "w.json")])
    w = np.load(tmp_path / "w.npy")
    assert abs(w[k].sum() - 0.5) < 1e-3 and json.load(open(tmp_path / "w.json"))["scan"]
