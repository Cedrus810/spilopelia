"""subspace_estimator event (2026-12-22, T150 / T151 in the Sidecar): the streaming watcher equals analysis.events on the same samples;
the method replaces the last direction only in the frames that stay; replay, resume; an api run resumed."""
import json

import numpy as np
import pytest

from om_sampling.analysis import events as E
from om_sampling.sidecar.event_direction import EventDirection
from om_sampling.spec import config_from_dict

pytestmark = [pytest.mark.cpu]
D, N = 8, 1500
P = {"reference": [10, 300], "calibrate": 400, "ridge": 0.1, "width": 5, "factor": 1.3, "gap": 10, "background": 60}


def _x(seed, visits=((700, 760), (1100, 1400))):
    rng = np.random.default_rng(seed)
    x = np.zeros((N, D))
    for t in range(1, N):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal(D)
    x[:, 0] *= 3
    for a, b in visits:
        x[a:b, 2] += 6
        x[a:b, 5] -= 6
    x[:, 7] = 1.5                                                   # a constant readout
    return x


@pytest.mark.parametrize("n", [500, 730, 1200, N])
def test_streaming_equals_offline(n):
    x = _x(1)[:n]
    w = EventDirection(D, P)
    for k, row in enumerate(x):
        w.add(row)
        if k in (5, 350, 720):                                      # resume from a copy of the state
            v = EventDirection(D, P)
            v.load(w.state())
            w = v
    r = E.find(x, (10, 300), 400, ridge=0.1, width=5, factor=1.3, gap=10)
    assert w.limit == pytest.approx(r["limit"], rel=1e-9) and w.events == len(r["events"]) and len(w.hist) <= 65
    b = w.best()
    if not r["events"]:
        assert b is None and n == 500
        return
    e = max(r["events"], key=lambda q: q["peak"])
    assert (b["first"], b["last"]) == (e["first"], e["last"]) and b["peak"] == pytest.approx(e["peak"], rel=1e-9)
    d = E.direction(x, r["reference"], e["first"], e["last"], 5, 60)
    assert np.allclose(b["direction"], d, rtol=1e-8, atol=1e-10) and d[7] == 0
    lo = e["first"] - 4
    assert b["shift"] == pytest.approx((x[e["first"]:e["last"] + 1].mean(0) - x[lo - 60:lo].mean(0)) @ d, rel=1e-8)


def _cfg(**kw):
    b = {"name": "b", "kind": "lowrank_opes", "cvs": [f"r{i}" for i in range(D)], "barrier": 30.0, "temperature": 300.0, "pace": 10, "scale": 2.0,
         "freeze_after": 12050, "frame_every": 100, "reservoir": 256, "rank": 4, "clusters": 2, "seed": 5, "subspace": 2, "subspace_estimator": "event",
         "subspace_events": P}
    b.update(kw)
    return config_from_dict({"cvs": [{"name": f"r{i}", "kind": "distance", "atoms": [0, i + 1]} for i in range(D)], "biases": [b]})


def _run(m, x, a, b):
    for k in range(a, b):
        m.on_sample({"step": 10 * (k + 1), "sim_time_ps": 0.02 * k, "cv": x[k].tolist(), "update": True, "initial": False})


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def test_method_uses_the_event_only_in_the_frames_that_stay():
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    x = _x(2)
    m, c = LowRankOPESMethod(_cfg(), {}), LowRankOPESMethod(_cfg(subspace_estimator="cdiff", subspace_events=None), {})
    _run(m, x, 0, 1200)
    _run(c, x, 0, 1200)
    assert m.ev.events >= 1 and m.ev_used is None and np.array_equal(m.Q, c.Q)          # exploration: exactly cdiff
    st = m.state()
    _run(m, x, 1200, 1210)                                         # freeze_after 12050 is not a multiple of frame_every x pace
    assert m.frozen and m.ev_used is not None and m.ev_used[0] >= 400
    w = m.W_used[1] / np.linalg.norm(m.W_used[1])
    assert set(np.argsort(np.abs(w))[-2:]) == {2, 5} and w[2] * w[5] < 0
    P2 = np.linalg.qr(m.W_used.T)[0]
    assert all(np.abs(m.Q[k] - P2 @ (P2.T @ m.Q[k])).max() < 1e-12 for k in range(m.K))
    d = LowRankOPESMethod(_cfg(), {})
    d.load(st)
    _run(d, x, 1200, N)
    _run(m, x, 1210, N)
    assert _same(d.state(), m.state()) and m.summary({})["event_used"] == m.ev_used
    q = LowRankOPESMethod(_cfg(), {})                                # nothing happens: cdiff's two directions, frozen all the same
    _run(q, _x(3, ()), 0, 1210)
    assert q.frozen and (q.ev_used is None) == (q.ev.events == 0)


def test_a_short_visit_stays_inside_the_basis():
    from om_sampling.sidecar.methods.lowrank_opes import LowRankOPESMethod
    x = _x(4, ((900, 915),))
    m = LowRankOPESMethod(_cfg(reservoir=2048), {})
    _run(m, x, 0, 1210)
    a, b = m.ev_used[:2]
    u = x / 2.0 @ m.W_used[1]
    shift = u[a:b + 1].mean() - u[a - 64:a - 4].mean()
    print(f"  visit of 15 samples: shift {shift:.2f} basis units, sd over the run {u[:1210].std():.2f}")
    assert shift == pytest.approx(2.0, rel=1e-6) and u[:1210].std() < 1


def test_refusals():
    for kw, msg in (({"subspace_events": None}, "go together"), ({"subspace_estimator": "cdiff"}, "go together"),
                    ({"subspace_events": dict(P, calibrate=300)}, "calibrate"), ({"subspace_events": dict(P, windw=3)}, "unknown"),
                    ({"freeze_after": 4000}, "no event could be seen"), ({"subspace": None}, "needs subspace")):
        with pytest.raises(ValueError, match=msg):
            _cfg(**kw)


def test_api_run_and_resume(tmp_path):
    """through the Sidecar process and the checkpoints: stopped and rerun, the state holds the watcher and W, and the identity check
    accepts the same config"""
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    pairs = [(1, 8), (1, 14), (1, 18), (4, 14), (4, 16)]
    raw = {"system": {"loader": "ala2"}, "cvs": [{"name": f"r{a}x{b}", "kind": "distance", "atoms": [a, b]} for a, b in pairs],
           "biases": [{"name": "b", "kind": "lowrank_opes", "cvs": [f"r{a}x{b}" for a, b in pairs], "barrier": 20.0, "temperature": 300.0, "pace": 5,
                       "scale": 0.1, "freeze_after": 400, "frame_every": 20, "reservoir": 128, "rank": 4, "clusters": 2, "seed": 4, "subspace": 2,
                       "subspace_estimator": "event", "subspace_events": {"reference": [0, 20], "calibrate": 30, "width": 2, "factor": 1.0, "gap": 2, "background": 10}}],
           "sidecar": {"method": "lowrank_opes"},
           "run": {"steps": 300, "segment_steps": 5, "checkpoint_every": 10, "platform": "CPU", "temperature_K": 300.0, "friction_per_ps": 1.0,
                   "timestep_ps": 0.002, "seed": 3}}
    Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=str(tmp_path / "r")).run()
    Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=str(tmp_path / "r")).run(500)
    from molink.runtime.sidecar_runner import read_checkpoint_state
    st = read_checkpoint_state(str(tmp_path / "r" / "state.json"))["sidecar"]["state"]["lanes"]["method"]["method"]
    assert st["frozen"] and st["events"]["t"] == 80 and np.asarray(st["W_used"]).shape == (2, 5)
    print("  events", st["events"]["events"], "used", st["event_used"])

    # the next run takes the frozen subspace
    import yaml
    from om_sampling.analysis import subspace_export
    out = tmp_path / "W.yaml"
    assert subspace_export.main([str(tmp_path / "r"), "--out", str(out)]) == 0
    b = raw["biases"][0]
    for k in ("subspace_estimator", "subspace_events"):
        del b[k]
    b.update(yaml.safe_load(out.read_text()))
    assert np.array_equal(b["subspace_W"], st["W_used"])
    raw["run"]["steps"] = 450
    Job.from_config(config_from_dict(json.loads(json.dumps(raw))), outdir=str(tmp_path / "n")).run()
    r = subspace_export.export(str(tmp_path / "n"))                    # a run with a fixed W keeps no W_used: the same row space
    q = np.linalg.qr(np.array(st["W_used"]).T)[0]
    A = np.array(r["subspace_W"])
    assert r["event_used"] is None and np.abs(A - (A @ q) @ q.T).max() < 1e-9 * np.abs(A).max()
