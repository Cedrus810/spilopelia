"""runtime.event_driven (2026-12-24, TODOLIST A): search, trigger, bias, test on new runs, on one particle in a double well along x (y, z harmonic), Reference.

The event in the search equals the offline analysis.events on the same rows; the event row of subspace_W puts the event 2 units from its background; the direction
is x; the biased runs start in the left well with their own seeds and get to the right one; a rerun does no MD; without an event nothing is biased."""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
READ = ["x", "y", "z"]
RULE = {"reference": [0, 200], "calibrate": 300, "ridge": 0.1, "width": 5, "factor": 2.0, "gap": 20, "background": 100}


def _config(tmp_path, barrier, steps, trajectories, verify, **ed):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "barrier": barrier, "mass": 12.0},
           "cvs": [{"name": n, "kind": "position", "atoms": [0], "component": n, "pbc": False} for n in READ],
           "sidecar": {"method": "lowrank_opes", "update_stride": 5},
           "biases": [{"name": "lr", "kind": "lowrank_opes", "cvs": READ, "barrier": 20.0, "temperature": 300.0, "pace": 50, "scale": 0.2, "freeze_after": 6000,
                       "frame_every": 10, "reservoir": 256, "rank": 4, "clusters": 2, "subspace": 2, "seed": 3}],
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 10, "platform": "Reference", "temperature_K": 300.0, "friction_per_ps": 5.0, "timestep_ps": 0.004, "seed": 11},
           "event_driven": {"trajectories": trajectories, "steps": steps, "events": RULE, "chunk_steps": 5000, "look_back": False, "verify": verify,
                            "states": {"A": "x=-2,-0.3", "B": "x=0.3,2"}, **ed}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_search_bias_verify(tmp_path):
    from om_sampling.analysis import events as E
    from om_sampling.analysis.opes_dg import read_colvar
    from om_sampling.runtime.event_driven import run
    from om_sampling.spec.config import load_config
    out = tmp_path / "o"
    c = _config(tmp_path, 9.0, 60000, 3, {"runs": 2, "steps": 12000, "control": True})
    r = run(c, str(out))
    e, k = r["event"], r["explore"][-1]
    assert e is not None and [q["event"] is None for q in r["explore"]] == [True] * (len(r["explore"]) - 1) + [False]
    names, data = read_colvar(str(out / f"explore{e['trajectory']}" / "colvar.dat"))
    X = data[:k["frames"], [names.index(n) for n in READ]]
    f = E.find(X, RULE["reference"], RULE["calibrate"], ridge=0.1, width=5, factor=2.0, gap=20)
    top = max(f["events"], key=lambda q: q["peak"])
    d = E.direction(X, f["reference"], top["first"], top["last"], 5, 100)
    assert (top["first"], top["last"]) == (e["first"], e["last"]) and np.allclose(d, e["direction"], rtol=1e-9)
    W = np.array(load_config(str(out / "biased.yaml")).biases[0].parameters["subspace_W"])
    first = e["first"] - 4
    gap = (X[e["first"]:e["last"] + 1].mean(0) - X[max(0, first - 100):first].mean(0)) / 0.2 @ W[1]
    assert np.array_equal(W, e["subspace_W"]) and abs(gap - 2.0) < 1e-9
    share = abs(W[1][0]) * X[:200, 0].std() / np.linalg.norm(W[1] * X[:200].std(0))
    print(f"\n  event frames {e['first']}-{e['last']} of trajectory {e['trajectory']}, peak {e['peak_over_limit']:.1f} x limit, x share of the direction {share:.2f}, "
          f"highest x {data[e['first']:e['last'] + 1, names.index('x')].max():.2f} (an attempt at the barrier is an event too)")
    print("  cost", r["cost"])
    for q in r["verify"]:
        print("  ", q["arm"], q["run"], "passages", q["passages"], "A-B", q["transitions"], "first B", q["first_B_step"])
    assert share > 0.7
    ev = [q for q in r["verify"] if q["arm"] == "event"]
    assert len(ev) == 2 and all(q["first_B_step"] is not None for q in ev)
    assert [q["seed"] for q in r["verify"]] == [500011, 500011, 500012, 500012]
    assert r["cost"]["event_steps"] == r["cost"]["control_steps"] == 24000 and r["cost"]["explore_steps"] == sum(q["steps"] for q in r["explore"])
    assert run(c, str(out)) == r == json.load(open(out / "event_driven.json"))       # finished: read again, no MD (the seconds are the same)


def test_no_event_no_bias(tmp_path):
    from om_sampling.runtime.event_driven import run
    out = tmp_path / "o"
    r = run(_config(tmp_path, 60.0, 5000, 2, {"steps": 1000}), str(out))
    assert r["event"] is None and r["verify"] == [] and not (out / "biased.yaml").exists()
    assert r["cost"]["without_event"] == 2 and r["cost"]["explore_steps"] == 10000 and [q["seed"] for q in r["explore"]] == [11, 12]


def test_refusals(tmp_path):
    from om_sampling.runtime.event_driven import options
    from om_sampling.spec.config import load_config
    for bad, msg in (({"sample_every": 15}, "multiple"), ({"hold": 0}, ">= 1"), ({"states": {"A": "x=0,1"}}, "exactly A and B"), ({"typo": 1}, "known keys")):
        with pytest.raises(ValueError, match=msg):
            options(load_config(_config(tmp_path, 9.0, 60000, 1, {"steps": 100}, **bad)))
    raw = yaml.safe_load(open(_config(tmp_path, 9.0, 60000, 1, {"steps": 100})))
    raw["sidecar"]["update_stride"] = 1
    (tmp_path / "pace.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="pace"):
        options(load_config(str(tmp_path / "pace.yaml")))
    with pytest.raises(ValueError, match="calibrate"):
        options(load_config(_config(tmp_path, 9.0, 2000, 1, {"steps": 100})))


def _fake(d, X, every=10):
    """a finished unbiased trajectory in a run directory, no MD"""
    d.mkdir()
    n = np.arange(len(X)) * every
    np.savetxt(d / "colvar.dat", np.column_stack([n, n * 0.004, X]), header="! FIELDS step time_ps " + " ".join(READ), comments="#")
    (d / "state.json").write_text(json.dumps({"step": int(n[-1])}))


def test_visit_inside_the_reference(tmp_path):
    """white noise in three readouts and visits along (1, -1, 0): one inside the reference of the first pass (frames 120-149) and one later (2400-2429). The first pass alone takes the
    first visit for ordinary motion; with look_back it is found when the second calibration ends, in absolute frames, with the direction of the visits. Without any visit: nothing."""
    from om_sampling.runtime.event_driven import search
    rng = np.random.default_rng(4)
    X = rng.standard_normal((4001, 3)) * [1.0, 0.1, 5.0]
    quiet = X.copy()
    for s in (120, 2400):
        X[s:s + 30] += np.array([1.0, -0.1, 0.0]) * 5.0
    a = {"steps": 40000, "sample_every": 10, "hold": 100, "chunk_steps": 40000, "events": dict(RULE, reference=[0, 400], calibrate=800)}
    _fake(tmp_path / "v", X)
    _fake(tmp_path / "q", quiet)
    one, two = (search(None, str(tmp_path / "v"), READ, dict(a, look_back=q)) for q in (False, True))
    e = two["event"]
    print(f"\n  first pass alone: {one['event'] and (one['event']['first'], one['event']['last'])}; with look_back: {two['found_by']}, frames {e['first']}-{e['last']}, search over after {two['frames']} frames")
    assert two["found_by"] == "second reference, looking back" and two["frames"] == 1600 and two["reference"] == [800, 1200]
    assert 115 <= e["first"] <= 125 and 145 <= e["last"] <= 155
    d = np.asarray(e["direction"]) * [1.0, 0.1, 5.0]
    assert abs(d @ [1, -1, 0]) / np.linalg.norm(d) / 2 ** 0.5 > 0.95 and e["shift"] > 3
    assert one["event"] is None or one["event"]["first"] > 2390
    late = X.copy()
    late[120:150] = quiet[120:150]
    _fake(tmp_path / "l", late)
    r = [search(None, str(tmp_path / "l"), READ, dict(a, look_back=q)) for q in (False, True)]
    assert all(2390 < q["event"]["first"] < 2410 for q in r) and r[1]["event"]["first"] == r[0]["event"]["first"]
    assert search(None, str(tmp_path / "q"), READ, dict(a, look_back=True))["event"] is None
