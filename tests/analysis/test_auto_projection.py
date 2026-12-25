"""analysis.auto_projection (2026-12-24, TODOLIST C) on a linear process with known answers: ten independent Ornstein-Uhlenbeck / telegraph coordinates mixed into 14 readouts of
very different scales.

two slow coordinates (relaxation 40 and 8 frames), eight fast ones (< 1 frame), one direction given as an event: rows = event, then the slow ones that the plan would leave
undersampled, in order; the rows' fast covariance C(0) - C(lag) is the identity; relaxation times within 10 % of the exact ones; the span contains the slow directions
(cos > 0.98); a longer plan drops first the faster of the two, then both; an event that repeats a mode gives no extra dimension."""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
TAU = np.array([40.0, 8.0] + [0.3] * 8)


def _data(n=60000, seed=1):
    rng = np.random.default_rng(seed)
    a = np.exp(-1 / TAU)
    y = np.empty((n, 10))
    y[0] = rng.standard_normal(10)
    e = rng.standard_normal((n, 10)) * np.sqrt(1 - a * a)
    for t in range(1, n):
        y[t] = a * y[t - 1] + e[t]
    M = rng.standard_normal((14, 10)) * np.exp(rng.uniform(-2, 2, 14))[:, None]
    return y, M


def _cos(A, M, k):
    q = np.linalg.qr((A @ M).T)[0]
    return float(np.linalg.norm(q[k]))


def test_rows_dimensions_and_units():
    from om_sampling.analysis.auto_projection import build, covariances
    y, M = _data()
    X = y @ M.T + 5.0
    G = np.linalg.pinv(M)
    event = G[7]                                                            # reads coordinate 7 alone
    r = build([X[:30000], X[30000:]], 1.0, 3, plan_ps=1000.0, event=event, ridge=1e-6)
    A = np.array(r["projection"])
    _, c0, ct = covariances([X[:30000], X[30000:]], 3)
    print("\n ", [(q["source"], round(q["relaxation_ps"], 2)) for q in r["rows"]], "cos", _cos(A, M, 0), _cos(A, M, 1), _cos(A, M, 7))
    assert [q["source"] for q in r["rows"]] == ["event", "mode0", "mode1"] and r["sigma"] == [1.0] * 3
    assert np.abs(A @ (c0 - ct) @ A.T - np.eye(3)).max() < 1e-8
    assert np.allclose((X @ A.T + r["projection_offset"]).mean(0), 0, atol=1e-8)
    assert abs(r["rows"][1]["relaxation_ps"] / 40 - 1) < 0.1 and abs(r["rows"][2]["relaxation_ps"] / 8 - 1) < 0.1
    assert min(_cos(A, M, k) for k in (0, 1, 7)) > 0.98
    n = {plan: [q["source"] for q in build([X], 1.0, 3, plan_ps=plan, ridge=1e-6)["rows"]] for plan in (1000.0, 4000.0, 20000.0)}
    assert n == {1000.0: ["mode0", "mode1"], 4000.0: ["mode0"], 20000.0: []}      # 100 independent samples: 1600 ps for 8 ps, 8000 ps for 40 ps
    same = build([X], 1.0, 3, plan_ps=1000.0, event=np.array(build([X], 1.0, 3, plan_ps=1000.0, ridge=1e-6)["projection"][0]), ridge=1e-6)
    assert [q["source"] for q in same["rows"]] == ["event", "mode1"]


def test_command_line(tmp_path):
    from om_sampling.analysis.auto_projection import main
    from om_sampling.spec.bias import BiasSpec
    import yaml
    y, M = _data(20000)
    X, names = y @ M.T, [f"r{i}" for i in range(14)]
    np.savetxt(tmp_path / "colvar.dat", np.column_stack([np.arange(len(X)), np.arange(len(X)) * 1.0, X]), header="! FIELDS step time_ps " + " ".join(names), comments="#")
    (tmp_path / "event.json").write_text(json.dumps({"direction": np.linalg.pinv(M)[7].tolist()}))
    base = [str(tmp_path / "colvar.dat"), "--readouts", ",".join(names), "--lag", "3"]
    assert main(base + ["--plan-ps", "1000", "--event", str(tmp_path / "event.json"), "--out", str(tmp_path / "b.yaml")]) == 0
    q = yaml.safe_load(open(tmp_path / "b.yaml"))
    b = BiasSpec("auto", "opes_kernels", tuple(q.pop("cvs")), dict(q, barrier=30.0, temperature=300.0, pace=500, capacity=1024))      # the bias takes the keys as they are
    assert len(b.parameters["projection"]) == 3
    assert main(base + ["--plan-ps", "1e6"]) == 3
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "colvar.dat").write_text((tmp_path / "colvar.dat").read_text())
    (tmp_path / "run" / "config.resolved.yaml").write_text(yaml.safe_dump({"cvs": [{"name": "r0", "kind": "distance", "atoms": [0, 1]}],
                                                                          "biases": [{"name": "h", "kind": "harmonic", "cvs": ["r0"], "kappa": 1.0, "at": 0.0}]}))
    with pytest.raises(ValueError, match="only unbiased"):
        main([str(tmp_path / "run"), *base[1:], "--plan-ps", "1000"])
