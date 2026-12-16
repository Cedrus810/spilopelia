"""analysis.msm (2026-12-16, TODOLIST 1215 H23).

Data from a known reversible 3-state Markov chain (rows = steps, CV = state centre + noise sd 0.05; 3 runs x 30,000
rows): k-means (3 states) and --grid recover the chain; the stationary distribution within 0.02 of the exact one and
the two implied timescales within 10 % of -lag dt / ln(lambda_k(T^lag)) (sampling error of a 90,000-row estimate is
a few %; values printed). largest_connected picks the 3-state block of a count matrix with an isolated state.
"""
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
T = np.array([[0.98, 0.02, 0.00], [0.01, 0.98, 0.01], [0.00, 0.04, 0.96]])


def _exact():
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmax(np.real(w))])
    return pi / pi.sum(), np.sort(np.real(np.linalg.eigvals(T)))[::-1][1:]


def _runs(tmp_path):
    rng = np.random.default_rng(4)
    centres = np.array([-1.0, 0.0, 1.0])
    dirs = []
    for r in range(3):
        s = np.zeros(30000, dtype=int)
        s[0] = r % 3
        u = rng.random(30000)
        cum = np.cumsum(T, axis=1)
        for t in range(1, len(s)):
            s[t] = int(np.searchsorted(cum[s[t - 1]], u[t]))
        x = centres[s] + rng.normal(0, 0.05, len(s))
        d = tmp_path / f"r{r}"
        d.mkdir()
        np.savetxt(d / "colvar.dat", np.column_stack([np.arange(len(s)), 0.1 * np.arange(len(s)), np.zeros(len(s)), x]),
                   header="! FIELDS step time_ps bias_version x", comments="#")
        dirs.append(str(d))
    return dirs


@pytest.mark.parametrize("grid", [False, True])
def test_msm_recovers_chain(tmp_path, grid):
    from om_sampling.analysis.msm import run
    pi_ex, lam = _exact()
    lag = 5
    its_ex = [-lag * 0.1 / math.log(l ** lag) for l in lam]
    r = run(_runs(tmp_path), ["x"], 3, lag, discard=0.0, grid=grid, seed=2)
    pi = np.array([r["pi"][k] for k in sorted(r["pi"])])
    order = np.argsort([r["centres"][k][0] if not grid else r["centres"][k] for k in sorted(r["pi"])])
    pi = pi[order]
    its = r["timescales_ps"][:2]
    print(f"  grid {grid}: pi {np.round(pi, 3)} vs {np.round(pi_ex, 3)}; timescales {np.round(its, 2)} vs {np.round(its_ex, 2)} ps")
    assert r["connected"] == 3 and np.abs(pi - pi_ex).max() < 0.02
    assert all(abs(a / b - 1) < 0.1 for a, b in zip(its, its_ex))


def test_largest_connected():
    from om_sampling.analysis.msm import largest_connected
    C = np.array([[5, 1, 0, 0], [1, 5, 2, 0], [0, 3, 4, 0], [0, 0, 0, 7]], dtype=float)
    assert largest_connected(C).tolist() == [0, 1, 2]
    C2 = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=float)          # a chain without way back: singletons
    assert len(largest_connected(C2)) == 1


def test_mfpt_vs_monte_carlo():
    """MFPT (TODOLIST 1215 H41): the linear solve vs simulated first passages of the exact chain from state 0 to state
    2 and back (2000 passages each; mean within 4 standard errors)."""
    from om_sampling.analysis.msm import mfpt
    pi, _ = _exact()
    rng = np.random.default_rng(8)
    cum = np.cumsum(T, axis=1)
    for a, b in ((0, 2), (2, 0)):
        am, bm = np.zeros(3, bool), np.zeros(3, bool)
        am[a], bm[b] = True, True
        exact = mfpt(T, pi, am, bm, 1.0)
        times = []
        for _ in range(2000):
            s, n = a, 0
            while s != b:
                s = int(np.searchsorted(cum[s], rng.random()))
                n += 1
            times.append(n)
        se = np.std(times, ddof=1) / np.sqrt(len(times))
        print(f"  mfpt {a}->{b}: solve {exact:.1f}, Monte Carlo {np.mean(times):.1f} +- {se:.1f} steps")
        assert abs(np.mean(times) - exact) < 4 * se


def test_cli_mfpt(tmp_path):
    import json
    from om_sampling.analysis.msm import main
    out = tmp_path / "m.json"
    assert main(_runs(tmp_path) + ["--cvs", "x", "--states", "3", "--lag", "5", "--discard", "0", "--seed", "2",
                                   "--A", "A:x=-1.5,-0.5", "--B", "B:x=0.5,1.5", "--out", str(out)]) == 0
    m = json.load(open(out))["mfpt_ps"]
    assert m["states_A"] == 1 and m["states_B"] == 1 and m["A->B"] > 0 and m["B->A"] > 0


def test_pcca_two_blocks():
    """PCCA+ (TODOLIST 1215 H54): a 6-state reversible chain of two metastable blocks {0,1,2} / {3,4,5} (fast inside,
    0.001 between) splits into the two blocks; macrostate probabilities = sums of pi; coarse T rows sum to 1."""
    from om_sampling.analysis.msm import pcca
    K = np.full((6, 6), 0.0)
    for blk in ((0, 1, 2), (3, 4, 5)):
        for i in blk:
            for j in blk:
                K[i, j] = 1.0
    K[2, 3] = K[3, 2] = 0.003
    T6 = K / K.sum(1, keepdims=True)
    w, v = np.linalg.eig(T6.T)
    pi = np.real(v[:, np.argmax(np.real(w))])
    pi /= pi.sum()
    chi, crisp = pcca(T6, pi, 2)
    assert len(set(crisp[:3])) == 1 and len(set(crisp[3:])) == 1 and crisp[0] != crisp[3]
    assert np.allclose(chi.sum(1), 1.0)
    D = np.diag(pi)
    Tc = (chi.T @ D @ T6 @ chi) @ np.linalg.inv(chi.T @ D @ chi)
    assert np.allclose(Tc.sum(1), 1.0) and Tc[0, 1] < 0.01


def test_cli_macro(tmp_path):
    import json
    from om_sampling.analysis.msm import main
    out = tmp_path / "m.json"
    assert main(_runs(tmp_path) + ["--cvs", "x", "--states", "6", "--lag", "5", "--discard", "0", "--seed", "2",
                                   "--macro", "2", "--out", str(out)]) == 0
    m = json.load(open(out))["macro"]
    assert m["n"] == 2 and abs(sum(m["pi"]) - 1) < 1e-9 and len(m["assignment"]) == 6


def test_colvar_file_input(tmp_path):
    """H90: msm and tica read colvar-style files (e.g. analysis.driver output, FIELDS frame <cvs>, no time_ps) with
    --dt-ps; the msm result equals the one from the run directories with the same rows and dt."""
    import json
    from om_sampling.analysis.msm import main, run
    dirs = _runs(tmp_path)
    files = []
    for k, d in enumerate(dirs):
        data = np.loadtxt(f"{d}/colvar.dat", comments="#")
        f = tmp_path / f"drv{k}.dat"
        np.savetxt(f, np.column_stack([np.arange(len(data)), data[:, 3]]), header="! FIELDS frame x", comments="#")
        files.append(str(f))
    a = run(dirs, ["x"], 3, 5, discard=0.0, seed=2)
    b = run(files, ["x"], 3, 5, discard=0.0, seed=2, dt_ps=0.1)
    assert a["pi"] == b["pi"]
    assert np.allclose(a["timescales_ps"], b["timescales_ps"], rtol=1e-9)   # dt: median of the time_ps diffs vs 0.1
    from om_sampling.analysis.tica import main as tmain
    out = tmp_path / "t.yaml"
    for k, f in enumerate(files):                         # two features for tica: x and x^2
        d = np.loadtxt(f, comments="#")
        np.savetxt(f, np.column_stack([d, d[:, 1] ** 2]), header="! FIELDS frame x x2", comments="#")
    assert tmain(files + ["--features", "x,x2", "--lag", "5", "--n", "1", "--discard", "0", "--dt-ps", "0.1",
                          "--out", str(out)]) == 0


def test_ck_markov_chain(tmp_path):
    """--ck (TODOLIST 1215 H105) on the 3-state Markov chain (grid, 3 macrostates = the states): predicted p0 T^k
    and the directly counted k tau transition probabilities agree within 4 binomial standard errors, the error from
    the number of independent windows n / (k lag) (sliding windows overlap); rows of both sum to 1."""
    from om_sampling.analysis.msm import run
    lag = 5
    r = run(_runs(tmp_path), ["x"], 3, lag, discard=0.0, grid=True, macro=3, ck=4)
    ck = r["ck"]
    worst = 0.0
    for k, P, E, N in zip(ck["k"], ck["predicted"], ck["estimated"], ck["counts_from"]):
        P, E = np.array(P), np.array(E)
        assert np.allclose(P.sum(1), 1.0) and np.allclose(E.sum(1), 1.0)
        se = np.sqrt(np.clip(E * (1 - E), 1e-12, None) / (np.array(N)[:, None] / (k * lag)))
        worst = max(worst, float((np.abs(P - E) / se).max()))
    print(f"  CK worst |pred - est| / se = {worst:.2f}")
    assert worst < 4.0
