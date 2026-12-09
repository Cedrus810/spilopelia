"""Sidecar method lowrank_opes (docs/design_lowrank_opes.md V1, 2026-12-07): the same samples give the same state bit
for bit; state() -> load() mid-run continues bit for bit (incl. through a JSON round trip of the scalars / RNG state);
dV/ds matches finite differences."""
import json
import math

import numpy as np
import pytest

from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.cpu]

D = 6


def _method(**over):
    cvs = [{"name": f"c{i}", "kind": "distance", "atoms": [0, i + 1]} for i in range(D)]
    p = {"barrier": 30.0, "temperature": 300.0, "pace": 100, "scale": 1.0, "freeze_after": 6000, "frame_every": 10,
         "reservoir": 256, "seed": 7}
    p.update(over)
    b = dict({"name": "b", "kind": "lowrank_opes", "cvs": [c["name"] for c in cvs]}, **p)
    return LowRankOPESMethod(config_from_dict({"cvs": cvs, "biases": [b]}), {})


def _samples(n, seed=1):
    rng = np.random.default_rng(seed)
    x = np.zeros(D)
    out = []
    for k in range(n):
        x = 0.9 * x + rng.normal(0, 0.3, D)
        x[0] = math.copysign(1.0, math.sin(k / 37.0)) + 0.2 * rng.normal()
        out.append({"step": 100 * (k + 1), "sim_time_ps": 0.2 * (k + 1), "cv": [float(v) for v in x],
                    "update": True, "initial": False, "walker_id": 0})
    return out


def _flat(st):
    out = []
    for k in sorted(st):
        v = st[k]
        if k == "rng":
            out.append(json.dumps(v, sort_keys=True))
        elif isinstance(v, np.ndarray):
            out.append(v.tobytes())
        else:
            out.append(repr(v))
    return out


def test_replay_and_resume_bitwise():
    smp = _samples(150)
    a, b = _method(), _method()
    for s in smp:
        a.on_sample(s)
        b.on_sample(s)
    assert _flat(a.state()) == _flat(b.state())
    assert a.fitted and a.frozen
    # resume at sample 70 (before the freeze at step 6000), through JSON for the non-array parts
    c = _method()
    for s in smp[:70]:
        c.on_sample(s)
    st = c.state()
    st = {k: (v if isinstance(v, np.ndarray) else json.loads(json.dumps(v))) for k, v in st.items()}
    d = _method()
    d.load(st)
    for s in smp[70:]:
        d.on_sample(s)
    assert _flat(d.state()) == _flat(a.state())
    print(f"\n  150 samples: replay and resume at 70 bitwise equal; fitted {a.fitted}, frozen {a.frozen}, "
          f"Z {a.zed:.4g}")


def test_gradient_fd():
    m = _method(scale=[1.0, 0.5, 2.0, 1.0, 1.0, 0.7])
    for s in _samples(120):
        m.on_sample(s)
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.3, D)
    x[0] = 0.8
    v, dv = m.bias_and_derivatives(x)
    h = 1e-6
    fd = np.array([(m.bias_and_derivatives(x + h * e)[0] - m.bias_and_derivatives(x - h * e)[0]) / (2 * h)
                   for e in np.eye(D)])
    assert np.abs(fd - np.array(dv)).max() <= 1e-6 * max(1.0, np.abs(dv).max())


def test_periodic_cvs_gradient_and_wrap():
    """Two torsions (periodic basis, not rotated) + two distances: dV/ds vs finite differences next to the wrap, and
    V(phi) == V(phi + 2 pi)."""
    cvs = [{"name": "t0", "kind": "torsion", "atoms": [0, 1, 2, 3]}, {"name": "t1", "kind": "torsion", "atoms": [1, 2, 3, 4]},
           {"name": "x0", "kind": "distance", "atoms": [0, 4]}, {"name": "x1", "kind": "distance", "atoms": [1, 4]}]
    b = {"name": "b", "kind": "lowrank_opes", "cvs": ["t0", "t1", "x0", "x1"], "barrier": 30.0, "temperature": 300.0,
         "pace": 100, "scale": 0.3, "freeze_after": 6000, "frame_every": 10, "reservoir": 256, "seed": 5}
    m = LowRankOPESMethod(config_from_dict({"cvs": cvs, "biases": [b]}), {})
    rng = np.random.default_rng(2)
    for k in range(150):
        s = [math.remainder(math.pi + 0.4 * rng.normal(), 2 * math.pi), 0.3 * rng.normal(),
             0.5 + 0.1 * rng.normal(), 0.7 + 0.1 * rng.normal()]
        m.on_sample({"step": 100 * (k + 1), "sim_time_ps": 0.1 * k, "cv": s, "update": True, "initial": False})
    assert m.fitted
    x = np.array([math.pi - 1e-3, 0.1, 0.5, 0.7])
    v, dv = m.bias_and_derivatives(x)
    h = 1e-6
    fd = np.array([(m.bias_and_derivatives(x + h * e)[0] - m.bias_and_derivatives(x - h * e)[0]) / (2 * h)
                   for e in np.eye(4)])
    assert np.abs(fd - np.array(dv)).max() <= 1e-6 * max(1.0, np.abs(dv).max())
    assert abs(m.bias_and_derivatives(x - [2 * math.pi, 0, 0, 0])[0] - v) < 1e-9


@pytest.mark.parametrize("est", [None, "lda"])
def test_subspace_mode_replay_resume_gradient(est):
    """Subspace mode (design 子空间模式, 2026-12-09): 6 readouts, subspace 2 - replay and resume bitwise, dV/ds vs
    finite differences, Q is dn x dz; prints how much of the bimodal direction c0 the subspace spans. est: the
    optional subspace_estimator (None = cdiff, the 12-09 behaviour; "lda" 2026-12-10)."""
    kw = {"subspace": 2} if est is None else {"subspace": 2, "subspace_estimator": est}
    smp = _samples(150)
    a, b = _method(**kw), _method(**kw)
    for s in smp:
        a.on_sample(s)
        b.on_sample(s)
    assert _flat(a.state()) == _flat(b.state())
    assert a.fitted and a.frozen and a.Q.shape == (a.K, D, 2) and a.w.shape[1] == 2
    c = _method(**kw)
    for s in smp[:70]:
        c.on_sample(s)
    st = {k: (v if isinstance(v, np.ndarray) else json.loads(json.dumps(v))) for k, v in c.state().items()}
    d = _method(**kw)
    d.load(st)
    for s in smp[70:]:
        d.on_sample(s)
    assert _flat(d.state()) == _flat(a.state())
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.3, D)
    x[0] = 0.8
    v, dv = a.bias_and_derivatives(x)
    h = 1e-6
    fd = np.array([(a.bias_and_derivatives(x + h * e)[0] - a.bias_and_derivatives(x - h * e)[0]) / (2 * h)
                   for e in np.eye(D)])
    assert np.abs(fd - np.array(dv)).max() <= 1e-6 * max(1.0, np.abs(dv).max())
    span = [float(np.linalg.norm(np.linalg.qr(a.Q[k])[0].T @ np.eye(D)[0])) for k in range(a.K)]
    print(f"\n  subspace 2 of 6 ({est or 'cdiff'}): replay / resume bitwise, FD ok (|dV| max {np.abs(dv).max():.3g}); "
          f"c0 in span(Q_k): {[round(x, 3) for x in span]}")


def test_subspace_fixed_W():
    """subspace_W (2026-12-12, asked by IBS-OPES): a fixed W (dz x n) on u = s / scale is used at every frame and never
    refitted - every Q_k = W^T R_k lies in the row space of W; replay and resume stay bitwise."""
    W = np.random.default_rng(5).normal(size=(2, D))
    kw = {"subspace": 2, "subspace_W": W.tolist()}
    smp = _samples(150)
    a, b = _method(**kw), _method(**kw)
    for s in smp:
        a.on_sample(s)
        b.on_sample(s)
    assert _flat(a.state()) == _flat(b.state())
    assert a.fitted and a.frozen
    P = np.linalg.qr(W.T)[0]                                   # row space of W (D, 2)
    for k in range(a.K):
        assert np.abs(a.Q[k] - P @ (P.T @ a.Q[k])).max() < 1e-12
    c = _method(**kw)
    for s in smp[:70]:
        c.on_sample(s)
    d = _method(**kw)
    d.load({k: (v if isinstance(v, np.ndarray) else json.loads(json.dumps(v))) for k, v in c.state().items()})
    for s in smp[70:]:
        d.on_sample(s)
    assert _flat(d.state()) == _flat(a.state())
    with pytest.raises(ValueError, match="subspace_W must be"):
        _method(subspace=2, subspace_W=W[:, :3].tolist())
