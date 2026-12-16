"""analysis.tica (2026-12-15, TODOLIST 1215 H6): TICA on colvar features -> combine CVs.

Synthetic runs: a slow AR(1) process (correlation time 200 rows) and two fast ones (2 rows) mixed into three features
by a fixed random matrix, two run directories of 4000 rows each (config.resolved.yaml with three distance CVs,
colvar.dat). The first TICA component must correlate with the slow process (|r| > 0.95; with 8000 rows the sampling
error of r is ~0.01) and the YAML must load together with the feature CVs as a config whose combine, evaluated with
spec semantics, has unit variance over the data (1e-9, a float64 identity).
"""
import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _ar(rng, n, tau):
    a = np.exp(-1.0 / tau)
    x = np.zeros(n)
    e = rng.standard_normal(n) * np.sqrt(1 - a * a)
    for t in range(1, n):
        x[t] = a * x[t - 1] + e[t]
    return x


def _runs(tmp_path):
    from om_sampling.spec import config_from_dict
    from om_sampling.spec.config import dump_config
    rng = np.random.default_rng(8)
    A = np.array([[1.0, 0.8, -0.5], [0.6, -1.0, 0.7], [-0.4, 0.5, 1.0]])
    cfg = config_from_dict({"cvs": [{"name": f"f{i}", "kind": "distance", "atoms": [0, i + 1]} for i in range(3)],
                            "biases": [], "run": {"temperature_K": 300.0}})
    dirs, slow = [], []
    for r in range(2):
        z = np.column_stack([_ar(rng, 4000, 200.0), _ar(rng, 4000, 2.0), _ar(rng, 4000, 2.0)])
        f = z @ A.T + 2.0
        d = tmp_path / f"r{r}"
        d.mkdir()
        dump_config(cfg, str(d / "config.resolved.yaml"))
        with open(d / "colvar.dat", "w") as fh:
            fh.write("#! FIELDS step time_ps bias_version f0 f1 f2\n")
            for t, row in enumerate(f):
                fh.write(f"{10 * t} {0.02 * t:.6f} 0 " + " ".join(f"{v:.12e}" for v in row) + "\n")
        dirs.append(str(d))
        slow.append(z[:, 0])
    return dirs, slow


def test_tica_recovers_slow_and_writes_combine(tmp_path):
    from om_sampling.analysis.tica import main
    from om_sampling.spec import config_from_dict
    dirs, slow = _runs(tmp_path)
    out = tmp_path / "tica.yaml"
    assert main(dirs + ["--features", "f0,f1,f2", "--lag", "10", "--n", "2", "--discard", "0", "--out", str(out)]) == 0
    res = yaml.safe_load(open(out))
    feats = np.vstack([np.loadtxt(f"{d}/colvar.dat", comments="#")[:, 3:] for d in dirs])
    c = res["cvs"][0]
    val = ((feats - np.array(c["offsets"])) * np.array(c["coefficients"])).sum(1)
    r = abs(np.corrcoef(val, np.concatenate(slow))[0, 1])
    lam = res["tica"]["eigenvalues"]
    print(f"  eigenvalues {[round(x, 3) for x in lam]}, timescales {res['tica']['implied_timescales_ps']}, |r| {r:.3f}")
    assert r > 0.95 and lam[0] > lam[1]
    assert abs(val.std() - 1.0) < 1e-9
    cfg = config_from_dict({"cvs": [{"name": f"f{i}", "kind": "distance", "atoms": [0, i + 1]} for i in range(3)]
                            + res["cvs"], "biases": []})
    assert [x.kind for x in cfg.cvs][-2:] == ["combine", "combine"]


def test_pca_method(tmp_path):
    """--method pca (2026-12-16): the first component is the direction of largest standardized variance."""
    from om_sampling.analysis.tica import main
    dirs, _ = _runs(tmp_path)
    out = tmp_path / "pca.yaml"
    assert main(dirs + ["--features", "f0,f1,f2", "--lag", "1", "--n", "2", "--method", "pca", "--discard", "0",
                        "--out", str(out)]) == 0
    res = yaml.safe_load(open(out))
    feats = np.vstack([np.loadtxt(f"{d}/colvar.dat", comments="#")[:, 3:] for d in dirs])
    Z = (feats - feats.mean(0)) / feats.std(0)
    ev = np.sort(np.linalg.eigvalsh(np.cov(Z.T, bias=True)))[::-1]
    assert res["cvs"][0]["name"] == "pca0" and abs(res["pca"]["eigenvalues"][0] / ev[0] - 1) < 1e-6
    assert res["pca"]["implied_timescales_ps"] == [None, None]


def test_timescales_vs_lag(tmp_path):
    """--lags (TODOLIST 1215 H80): the slow AR(1) component has the same implied timescale at every lag (200 rows x
    0.02 ps = 4 ps exactly for an AR(1) process); with 8000 rows (40 correlation times) the estimate scatters by
    ~1 / sqrt(40) ~ 16 %, so each lag's leading timescale must lie within 50 % (3 sd) of 4 ps."""
    from om_sampling.analysis.tica import main
    dirs, _ = _runs(tmp_path)
    out = tmp_path / "lags.yaml"
    assert main(dirs + ["--features", "f0,f1,f2", "--lag", "10", "--n", "2", "--discard", "0", "--lags", "5,10,20,40",
                        "--out", str(out)]) == 0
    tvl = yaml.safe_load(open(out))["timescales_vs_lag"]
    lead = {int(k): v[0] for k, v in tvl.items()}
    print(f"  TICA leading timescale vs lag: {lead}")
    assert set(lead) == {5, 10, 20, 40} and all(abs(t / 4.0 - 1) < 0.5 for t in lead.values())
