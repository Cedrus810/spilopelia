"""adaptive, milestoning, ts_shoot (2026-12-23, TODOLIST 21-23) on one particle in analytic potentials, Reference platform."""
import json
import os

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
KT = 0.0083144626 * 300


def _config(path, system, run=None, **extra):
    import yaml
    cfg = {"system": {"loader": "analytic", **system}, "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False},
                                                              {"name": "y", "kind": "position", "atoms": [0], "component": "y", "pbc": False}], "biases": [],
           "run": {"platform": "Reference", "temperature_K": 300.0, "friction_per_ps": 20.0, "timestep_ps": 0.005, "seed": 7, "segment_steps": 10, **(run or {})}, **extra}
    with open(path, "w") as fh:
        yaml.safe_dump(cfg, fh)
    return str(path)


WELL = {"model": "doublewell", "barrier": 6.0, "mass": 12.0}


# ---------------------------------------------------------------------------------------------------- 23, analysis
def _exact_mfpt(F, a, b, D, lo):
    """overdamped, from a to b, reflecting far below: integral_a^b dy e^{F(y)} / D integral_lo^y dz e^{-F(z)} (F in kT)"""
    z = np.linspace(lo, b, 20001)
    h = z[1] - z[0]
    inner = np.cumsum(np.exp(-F(z))) * h - 0.5 * h * (np.exp(-F(lo)) + np.exp(-F(z)))
    g = np.exp(F(z)) * inner / D
    m = z >= a - 1e-12
    return float(np.trapezoid(g[m], z[m]))


def test_series_against_the_integral():
    """overdamped walkers in a tilted double well: mean first passage time from milestones = the closed integral"""
    from om_sampling.analysis.milestoning import analyse, passages
    F = lambda x: 3.0 * (x * x - 1) ** 2 + 0.5 * x                                       # noqa: E731
    dF = lambda x: 12.0 * x * (x * x - 1) + 0.5                                          # noqa: E731
    rng, D, dt, n = np.random.default_rng(0), 1.0, 2e-4, 400
    x = np.full(n, -1.0)
    S = np.empty((60000, n), dtype=np.float32)
    for k in range(len(S)):
        S[k] = x
        x = x - D * dF(x) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n)
    M = [-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2]
    ev, multi = [], 0
    for j in range(n):
        e, c = passages(np.arange(len(S)) * dt, S[:, j], M)
        ev += e
        multi += c["multi"]
    r = analyse(ev, M, start=1, target=5, kt=1.0)
    want = _exact_mfpt(F, -0.8, 0.8, D, -4.0)
    print(f"  mfpt {r['mfpt_from']:.3f} +- {r['mfpt_se'][1]:.3f}, integral {want:.3f}; {len(ev)} passages, {multi} double crossings")
    assert abs(r["mfpt_from"] - want) < 4 * r["mfpt_se"][1] + 0.03 * want                 # 3 %: crossings hidden between steps, ~ sqrt(2 D dt) / spacing
    back = analyse(ev, M, start=5, target=1)
    w2 = _exact_mfpt(lambda z: F(-z), -0.8, 0.8, D, -4.0)
    assert abs(back["mfpt_from"] - w2) < 4 * back["mfpt_se"][5] + 0.03 * w2
    assert r["passages"][0] > 0 and r["K"][0][1] == 1.0 and abs(sum(r["p"]) - 1) < 1e-12


def test_passages_by_hand():
    from om_sampling.analysis.milestoning import analyse, mfpt, passages
    t = np.arange(9.0)
    ev, c = passages(t, [0.5, 1.5, 0.5, 1.5, 2.5, 0.5, 1.5, 1.5, 2.5], [1.0, 2.0])
    #  hits: 0.5 at 1, 1.5 at 1, 2.5 at 1, 3.5 at 2, 4.25 at 2, 4.75 at 1, 5.5 at 1, 7.5 at 2
    assert ev == [(1, 0, 1.25, 0), (0, 1, 2.75, 1)] and c == {"cut": 2, "multi": 1}
    r = analyse([(0, 1, 2.0), (1, 0, 1.0), (1, 2, 3.0)], [0, 1, 2])
    assert np.allclose(r["mfpt"], [8.0, 6.0, 0.0]) and r["F"] is None                     # m1 = 2 + m0 / 2, m0 = 2 + m1
    K = np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    m = mfpt(K, np.ones(3), 2)
    assert np.isnan(m[0]) and np.isnan(m[1])


# ---------------------------------------------------------------------------------------------------- 23, runtime
def _long(barrier, gamma, dt, T=40000, n=600, mass=12.0):
    """x (T, n) of free Langevin-middle walkers in the double well"""
    from om_sampling.models import DoubleWell2D
    w, rng = DoubleWell2D(barrier=barrier), np.random.default_rng(3)
    x, v = np.where(np.arange(n) % 2, 0.5, -0.5), rng.normal(size=n) * np.sqrt(KT / mass)
    c, s = np.exp(-gamma * dt), np.sqrt(KT / mass * (1 - np.exp(-2 * gamma * dt)))
    X = np.empty((T, n), dtype=np.float32)
    for k in range(T):
        v = v - dt * w.derivative_x(x) / mass
        x = x + 0.5 * dt * v
        v = c * v + s * rng.normal(size=n)
        x = x + 0.5 * dt * v
        X[k] = x
    return X


def test_shots_against_long_runs(tmp_path):
    """exit probabilities, durations and the first passage time from restrained points = those of the passages in long free runs"""
    from om_sampling.analysis.milestoning import analyse, passages
    from om_sampling.runtime.milestoning import run
    c = _config(tmp_path / "c.yaml", {**WELL, "barrier": 3.0}, {"friction_per_ps": 10.0, "timestep_ps": 0.01})
    M = [-0.5, -0.25, 0.0, 0.25, 0.5]
    kw = dict(check=1, equil=500, max_steps=20000)
    r = run(c, str(tmp_path / "o"), "x", M, 500, 20000.0, 30, **kw)
    a = analyse(r["passages"], M, r["weights"], kt=KT)
    X = _long(3.0, 10.0, 0.01)
    ev = [e for j in range(X.shape[1]) for e in passages(np.arange(len(X)) * 0.01, X[:, j], M)[0]]
    b = analyse(ev, M, kt=KT, bootstrap=50)
    p, w = np.array(r["passages"]), np.array(r["weights"])
    chi = []
    for i in range(5):
        m = p[:, 0] == i
        for v, want in [(p[m, 2], b["t"][i])] + ([((p[m, 1] > i).astype(float), b["K"][i][i + 1])] if 0 < i < 4 else []):
            mean = np.average(v, weights=w[m])
            se = np.sqrt((w[m] ** 2 * (v - mean) ** 2).sum()) / w[m].sum()
            chi.append((mean - want) / se)
    print(f"  mfpt {a['mfpt_from']:.1f} +- {a['mfpt_se'][0]:.1f} ps, passages of long runs {b['mfpt_from']:.1f} +- {b['mfpt_se'][0]:.1f} ps; accepted {a['passages']} of 500;"
          f" deviations / error {np.round(chi, 1)}; up after below, above at 0: {np.round([q[0] for q in a['up_after_below_above'][2]], 2)}, long {np.round([q[0] for q in b['up_after_below_above'][2]], 2)}")
    assert np.square(chi).sum() < 26.1                                                     # chi2 of 8 numbers, 0.1 %
    assert abs(a["mfpt_from"] - b["mfpt_from"]) < 3 * np.hypot(a["mfpt_se"][0], b["mfpt_se"][0]) and a["mfpt_se"][0] < 0.35 * b["mfpt_from"]
    assert sum(q["missed"] + q["missed_back"] for q in r["shots"]) == 0
    before = os.path.getmtime(tmp_path / "o" / "m3.json")
    r2 = run(c, str(tmp_path / "o"), "x", M, 500, 20000.0, 30, **kw)
    assert r2["passages"] == r["passages"] and os.path.getmtime(tmp_path / "o" / "m3.json") == before


# ---------------------------------------------------------------------------------------------------- 22
def _adaptive(tmp_path, name, policy, seed, rounds=10, system=None, steps=200, **kw):
    from om_sampling.runtime.adaptive import run
    opts = {"cvs": ["x", "y"], "rounds": rounds, "per_round": 4, "steps": steps, "frame_every": 10, "policy": policy, "states": 20, "lag": 2, "seed": seed,
            "coverage": {"x": [-0.8, 0.7, 30], "y": [-0.3, 1.1, 28]}, **kw}
    c = _config(tmp_path / f"{name}.yaml", system or {"model": "muller_brown", "mass": 12.0, "positions": [[-0.28, 0.72, 0.0]]}, {"seed": 1000 * seed},
                adaptive=opts)
    return run(c, str(tmp_path / name))


def test_adaptive_covers_more_than_random(tmp_path):
    """a barrier of 8 kT: chosen starts climb it, random restarts stay in the well"""
    kw = dict(rounds=12, system={"model": "doublewell", "barrier": 20.0, "mass": 12.0, "positions": [[-0.5, 0, 0]]}, steps=100, coverage={"x": [-0.7, 0.7, 56]})
    a = [_adaptive(tmp_path, f"a{s}", "counts", s, **kw)["rounds"][-1]["coverage"] for s in range(1, 7)]
    b = [_adaptive(tmp_path, f"b{s}", "random", s, **kw)["rounds"][-1]["coverage"] for s in range(1, 7)]
    print(f"  bins visited, same budget: counts {np.round(a, 3)}, random {np.round(b, 3)}")
    assert np.mean(a) - np.mean(b) > 2 * np.hypot(np.std(a, ddof=1), np.std(b, ddof=1)) / 6 ** 0.5


@pytest.mark.parametrize("policy", ["counts", "msm"])
def test_adaptive_records_and_continues(tmp_path, policy):
    r = _adaptive(tmp_path, "one", policy, 3, rounds=4)
    _adaptive(tmp_path, "two", policy, 3, rounds=2)
    os.remove(tmp_path / "two" / "r1_2" / "start.json")                                  # as if killed in the middle of this one
    q = _adaptive(tmp_path, "two", policy, 3, rounds=4)
    assert q["rounds"] == r["rounds"]
    for k in range(4):
        for i in range(4):
            one, two = (np.load(tmp_path / d / f"r{k}_{i}" / "frames.npy") for d in ("one", "two"))
            s = json.load(open(tmp_path / "one" / f"r{k}_{i}" / "start.json"))
            assert np.array_equal(one, two) and len(one) == 21
            if k:
                assert np.array_equal(one[0], np.load(tmp_path / "one" / s["parent"] / "frames.npy")[s["parent_row"]]) and int(s["parent"][1]) < k
    from om_sampling.analysis.msm import run as msm
    assert msm([str(tmp_path / "one" / f"r{k}_{i}") for k in range(4) for i in range(4)], ["x", "y"], 5, 2, discard=0.0)["connected"] >= 1


def test_eigenvalue_shares():
    """the shares predict the variance of the second eigenvalue over Dirichlet samples of the rows, row by row"""
    from om_sampling.runtime.adaptive import eigenvalue_shares
    C = np.array([[400.0, 40, 0], [40, 300, 6], [0, 6, 90]])
    a, rng = C + 1 / 3, np.random.default_rng(0)
    P = a / a.sum(1, keepdims=True)
    v = []
    for i in range(3):
        l = []
        for _ in range(4000):
            Q = P.copy()
            Q[i] = rng.dirichlet(a[i])
            l.append(np.sort(np.real(np.linalg.eigvals(Q)))[1])
        v.append(np.var(l))
    s = eigenvalue_shares(C)
    print("  predicted", s, "sampled", np.array(v))
    assert np.allclose(s, v, rtol=0.15)


# ---------------------------------------------------------------------------------------------------- 21
def test_candidates_and_committors(tmp_path):
    """frames from adaptive runs over a barrier -> microstates near q+ = 0.5 -> shots: the candidates sit on the barrier and p_B agrees"""
    from om_sampling.runtime.ts_shoot import run
    _adaptive(tmp_path, "w", "counts", 1, rounds=16, system={**WELL, "positions": [[-0.5, 0, 0]]}, steps=2000, coverage={})
    runs = [str(tmp_path / "w" / f"r{k}_{i}") for k in range(16) for i in range(4)]
    c = _config(tmp_path / "c.yaml", WELL)
    A, B = [("x", -9.0, -0.4)], [("x", 0.4, 9.0)]
    kw = dict(points=8, window=0.15, states=15, grid=True, discard=0.0, separate=5)
    r = run(c, str(tmp_path / "ts"), runs, ["x"], 5, A, B, 40, check_every=20, **kw)
    x = np.load(tmp_path / "ts" / "candidates.npy")[:, 0, 0]
    pb = np.array([q["p_B"] for q in r["candidates"]])
    print("  x", np.round(x, 3), "q", [round(q["q_model"], 2) for q in r["candidates"]], "p_B", np.round(pb, 2), f"chi2 {r['chi2']:.2f}")
    assert len(pb) == r["decided"] >= 5 and not r["failed"] and np.abs(x).max() < 0.2 and abs(pb.mean() - np.mean([q["q_model"] for q in r["candidates"]])) < 0.15
    assert r["transition_states"] >= 0.6 * len(pb) and all(q["p_B_95"][0] <= q["p_B"] <= q["p_B_95"][1] for q in r["candidates"])
    seeds = [s["velocity_seed"] for k in range(len(x)) for s in json.load(open(tmp_path / "ts" / f"point{k}" / "committor.json"))["per_shot"]]
    assert len(set(seeds)) == 40 * len(x)
    import shutil
    np.save(tmp_path / "ts" / "candidates.npy", np.where(np.arange(len(x))[:, None, None] == 0, np.nan, np.load(tmp_path / "ts" / "candidates.npy")))
    shutil.rmtree(tmp_path / "ts" / "point0")
    r2 = run(c, str(tmp_path / "ts"), runs, ["x"], 5, A, B, 40, check_every=20, **kw)      # a broken structure stays in the list, the others are kept
    assert len(r2["candidates"]) == len(pb) and [q["p_B"] for q in r2["candidates"][1:]] == pb[1:].tolist()
    assert r2["candidates"][0]["p_B"] is None and r2["candidates"][0]["transition_state"] is None
    with pytest.raises(ValueError, match="q\\+ closest"):
        run(c, str(tmp_path / "t2"), runs, ["x"], 5, A, B, 4, **{**kw, "window": 1e-9})


def test_wilson():
    from scipy.stats import binomtest

    from om_sampling.runtime.ts_shoot import wilson
    for k, n in ((0, 10), (3, 10), (32, 32), (50, 100)):
        c = binomtest(k, n).proportion_ci(method="wilson")
        assert np.allclose(wilson(k, n), [c.low, c.high], atol=1e-12)


# ---------------------------------------------------------------------------------------------------- 19 -> reus
def test_reus_from_planned_windows(tmp_path):
    """surface -> path -> windows with their own starting frames -> REUS -> overlap check and barrier"""
    from om_sampling.analysis.fes_path import analyse as path_of
    from om_sampling.analysis.umbrella import analyse, load_windows
    from om_sampling.analysis.umbrella_windows import check, plan, reus_config, write_starts
    from om_sampling.models import DoubleWell2D
    from om_sampling.runtime.reus import REUS
    from om_sampling.spec.config import dump_config, load_config
    ax = np.linspace(-0.8, 0.8, 41)
    F = DoubleWell2D(barrier=6.0).exact_fes_x(ax)
    d = tmp_path / "run"
    d.mkdir()
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.75, 0.75, 500)
    np.savetxt(d / "colvar.dat", np.column_stack([np.arange(500), X]), header="! FIELDS step x", comments="#")
    np.save(tmp_path / "x.npy", np.column_stack([X, 0 * X, 0 * X])[:, None])
    r = plan(path_of(["x"], [ax], F, KT, sources=[str(d)]), windows=9, overlap=0.35)
    assert not r["without_start"]
    write_starts(r, {str(d): str(tmp_path / "x.npy")}, None, str(tmp_path))
    c = _config(tmp_path / "c.yaml", WELL, {"segment_steps": 20, "steps": 12000, "checkpoint_every": 1000})
    dump_config(reus_config(load_config(c), r, 100, str(tmp_path / "starts.npy")), tmp_path / "reus.yaml")
    u = REUS(str(tmp_path / "reus.yaml"), str(tmp_path / "o"))
    u._contexts()
    assert np.allclose([u.pa.cv_values(q)[0] for q in u.ctx], np.load(tmp_path / "starts.npy")[:, 0, 0], atol=1e-6)
    u = REUS(str(tmp_path / "reus.yaml"), str(tmp_path / "o"))
    u.run()
    w = [str(tmp_path / "o" / f"win{k}") for k in range(9)]
    k = check(w)
    res = analyse(load_windows(w, 0.1), "x", KT, bins=40, rng=(-0.6, 0.6))
    f, b = np.array(res["F"], dtype=float), np.array(res["bins"])
    top = f[np.abs(b) < 0.05].mean() - min(f)
    print(f"  overlaps {[round(p['overlap'], 3) for p in k['neighbours']]}, barrier {top:.2f} kJ/mol (6)")
    assert not k["insert"] and abs(top - 6.0) < 1.0
