"""tpt (2026-12-23, TODOLIST 20): birth-death chain in closed form, random reversible chain against simulation, splitting into pathways."""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _chain(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.random((n, n)) ** 3 + np.diag(np.full(n, 0.5 * n))
    x = x + x.T
    return x / x.sum(1, keepdims=True), x.sum(1) / x.sum()


def test_birth_death_chain():
    """q+ from the resistances 1 / (pi_i T_i,i+1), all flux in every edge"""
    from om_sampling.analysis.tpt import analyse
    F = np.array([0.0, 2.0, 4.0, 3.0, 5.0, 1.0, 0.5])
    pi = np.exp(-F) / np.exp(-F).sum()
    n = len(F)
    T = np.zeros((n, n))
    for i in range(n - 1):
        c = 0.3 * min(pi[i], pi[i + 1])
        T[i, i + 1], T[i + 1, i] = c / pi[i], c / pi[i + 1]
    np.fill_diagonal(T, 1 - T.sum(1))
    R = np.array([1 / (pi[i] * T[i, i + 1]) for i in range(n - 1)])
    a, b = np.arange(n) == 0, np.arange(n) == n - 1
    r = analyse(T, pi, a, b, 2.0)
    assert np.allclose(r["q_plus"], np.concatenate([[0], np.cumsum(R)]) / R.sum(), atol=1e-12)
    assert np.allclose(r["flux_total"], 1 / R.sum() / 2.0, rtol=1e-12) and r["conservation"] < 1e-12
    p = r["paths"]
    assert len(p) == 1 and p[0]["states"] == list(range(n)) and abs(p[0]["fraction"] - 1) < 1e-12


def test_against_simulation():
    """rate and committor of a 6-state chain counted in one long simulated trajectory; conservation at every middle state"""
    from om_sampling.analysis.tpt import analyse, committors, flux
    T, pi = _chain(6, 4)
    a, b = np.array([1, 0, 0, 0, 0, 0], bool), np.array([0, 0, 0, 0, 1, 1], bool)
    qp, qm = committors(T, pi, a, b)
    assert np.allclose(qm, 1 - qp, atol=1e-12)
    f = flux(T, pi, qp, qm)
    assert np.abs(f.sum(1) - f.sum(0))[1:4].max() < 1e-15 and abs(f[a].sum() - f[:, b].sum()) < 1e-15
    r = analyse(T, pi, a, b)
    rng, cum, N = np.random.default_rng(0), np.cumsum(T, axis=1), 400000
    s, u = np.zeros(N, dtype=int), rng.random(N)
    for t in range(1, N):
        s[t] = min(int(np.searchsorted(cum[s[t - 1]], u[t])), 5)
    core = np.where(a[s], 1, np.where(b[s], 2, 0))
    last, seen, n_ab, t_a, when, runs = 0, None, 0, 0, None, []
    for t in range(N):
        if core[t]:
            if core[t] == 2 and last == 1:
                n_ab += 1
                runs.append(t - when)
            if core[t] == 1 and last == 2:
                when = t
            if when is None:
                when = t
            last = core[t]
    t_mean, se = np.mean(runs), np.std(runs, ddof=1) / len(runs) ** 0.5
    print(f"  mfpt {r['mfpt']:.3f}, simulated {t_mean:.3f} +- {se:.3f} ({n_ab} passages)")
    assert abs(r["mfpt"] - t_mean) < 4 * se
    nxt = np.zeros(N, dtype=int)
    for t in range(N - 1, -1, -1):
        nxt[t] = core[t] if core[t] else (nxt[t + 1] if t + 1 < N else 0)
    for i in (1, 2, 3):
        m = (s == i) & (nxt > 0)
        assert abs((nxt[m] == 2).mean() - qp[i]) < 0.02


def test_two_channels_and_sets():
    """A - 1 - B and A - 2 - B with 3 : 1 of the flux: the pathways separate them"""
    from om_sampling.analysis.tpt import analyse
    x = np.zeros((4, 4))
    for i, j, c in ((0, 1, 3.0), (1, 3, 3.0), (0, 2, 1.0), (2, 3, 1.0)):
        x[i, j] = x[j, i] = c
    x += np.diag([50.0, 5, 5, 50])
    T, pi = x / x.sum(1, keepdims=True), x.sum(1) / x.sum()
    r = analyse(T, pi, np.arange(4) == 0, np.arange(4) == 3, sets=["A", "m0", "m0", "B"])
    assert [p["states"] for p in r["paths"]] == [[0, 1, 3], [0, 2, 3]] and np.allclose([p["fraction"] for p in r["paths"]], [0.75, 0.25])
    assert r["sets"]["paths"][0]["states"] == ["A", "m0", "B"] and abs(r["sets"]["paths"][0]["fraction"] - 1) < 1e-12
    with pytest.raises(ValueError):
        analyse(T, pi, np.arange(4) == 0, np.arange(4) == 0)


def test_cli_on_colvar(tmp_path):
    from om_sampling.analysis.tpt import main
    rng = np.random.default_rng(5)
    x, y = np.zeros(60000), -1.0
    for t in range(len(x)):
        y += 0.02 * -4 * 2.0 * y * (y * y - 1) + np.sqrt(2 * 0.02) * rng.normal()
        x[t] = y
    d = tmp_path / "r"
    d.mkdir()
    np.savetxt(d / "colvar.dat", np.column_stack([np.arange(len(x)), 0.1 * np.arange(len(x)), x]), header="! FIELDS step time_ps x", comments="#")
    assert main([str(d), "--cvs", "x", "--states", "24", "--grid", "--lag", "5", "--A", "A:x=-9,-0.9", "--B", "B:x=0.9,9", "--macro", "2", "--out", str(tmp_path / "o.json")]) == 0
    r = json.load(open(tmp_path / "o.json"))
    q, c = np.array(r["q_plus"]), np.array(r["centres"])[:, 0]
    assert r["conservation"] < 1e-8 and (np.diff(q) > -0.02).all() and abs(np.interp(0.0, c, q) - 0.5) < 0.08 and r["biased_runs"] == []


def test_state_across_the_periodic_boundary(tmp_path):
    """a state around +-pi has its centre there, not at 0 (msm.run's plain mean), and so belongs to the right box"""
    from om_sampling.analysis.tpt import model
    from om_sampling.spec.config import config_from_dict, dump_config
    rng, d = np.random.default_rng(1), tmp_path / "r"
    d.mkdir()
    s = np.cumsum(rng.random(6000) < 0.05) % 2
    x = np.where(s, 0.3, np.pi) + rng.normal(0, 0.15, 6000)
    x = np.remainder(x + np.pi, 2 * np.pi) - np.pi
    np.savetxt(d / "colvar.dat", np.column_stack([np.arange(6000), 0.1 * np.arange(6000), x]), header="! FIELDS step time_ps t", comments="#")
    dump_config(config_from_dict({"cvs": [{"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3]}]}), d / "config.resolved.yaml")
    m = model([str(d)], ["t"], 2, 5, [("t", 2.8, 3.3)], [("t", -0.2, 0.8)], discard=0.0)
    c = np.sort(np.abs(m["centres"][:, 0]))
    assert abs(c[0] - 0.3) < 0.05 and c[1] > 3.1 and m["b"].sum() == 1
