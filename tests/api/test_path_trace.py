"""T148 (2026-12-22): run with a trajectory -> select_frames -> committor / aimless / tps -> path_trace: every shot leads back
to the trajectory frame, with its velocity seed, outcome and cut-off reason; tps also across an interruption."""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]
A, B = [("x", -2.0, -0.3)], [("x", 0.3, 2.0)]


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    """what select_frames writes, for the one-particle double well (its own test covers the trajectory reading)"""
    d = tmp_path_factory.mktemp("pt")
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}], "biases": [],
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference", "temperature_K": 300.0,
                   "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 100}}
    (d / "c.yaml").write_text(yaml.safe_dump(raw))
    np.save(d / "ts.npy", np.array([[[-0.02, 0, 0]], [[0.01, 0, 0]], [[0.03, 0, 0]]]))
    (d / "ts.json").write_text(json.dumps({"run_dir": str(d / "run"), "frames": [7, 19, 40], "steps": [70, 190, 400],
                                           "rows": [{"x": -0.02}, {"x": 0.01}, {"x": 0.03}]}))
    return d


def _start(t, d, i):
    s = t[-1]["start"]
    assert s["index"] == i and s["file"] == str(d / "ts.npy") and s["selected_from"]["trajectory_frame"] == [7, 19, 40][i]
    assert s["selected_from"]["step"] == [70, 190, 400][i]


def test_committor(frames):
    from om_sampling.analysis.path_trace import trace
    from om_sampling.runtime.committor import main
    o = frames / "com"
    main([str(frames / "c.yaml"), str(o), "--shots", "6", "--A", "A:x=-2,-0.3", "--B", "B:x=0.3,2", "--max-steps", "150", "--check-every",
          "50", "--frames-npy", str(frames / "ts.npy"), "--frame-list", "2"])
    d = json.load(open(o / "frame2" / "committor.json"))
    assert {s["stop"] for s in d["per_shot"]} <= {"A", "B", "max_steps"}
    assert all((s["stop"] == "max_steps") == (s["outcome"] is None) for s in d["per_shot"])
    t = trace(str(o / "frame2" / "committor.json"), 4)
    assert t[0]["shot"] == 4 and t[0]["velocity_seed"] == 1000104
    _start(t, frames, 2)


def test_aimless(frames):
    from om_sampling.analysis.path_trace import trace
    from om_sampling.runtime.aimless import run
    r = run(str(frames / "c.yaml"), str(frames / "aim"), A, B, shots=25, dt_steps=10, frames_npy=str(frames / "ts.npy"), frame=1)
    log = r["log"]
    last = None
    for e in log:                                        # the shooting point is the start's until the first accepted shot
        assert e["point_from"]["shot"] == last
        last = e["shot"] if e["accepted"] else last
    assert log[0]["shooting_point"]["x"] == pytest.approx(0.01) and last is not None
    t = trace(str(frames / "aim" / "aimless.json"), 24)
    assert all(e["accepted"] for e in t[1:-1])
    _start(t, frames, 1)


def test_tps_and_resume(frames):
    from om_sampling.analysis.path_trace import trace
    from om_sampling.runtime.tps import run
    kw = dict(frames_npy=str(frames / "ts.npy"), frame=0)
    run(str(frames / "c.yaml"), str(frames / "tps"), A, B, trials=8, **kw)
    r = run(str(frames / "c.yaml"), str(frames / "tps"), A, B, trials=16, **kw)
    last = -1
    for e in r["log"]:
        assert e["path_from"] == last
        last = e["trial"] if e["accepted"] else last
    assert last >= 0 and r["initial"]["shots"][-1]["stop"] in (["A", "B"], ["B", "A"])
    t = trace(str(frames / "tps" / "tps.json"), last)
    assert t[0]["trial"] == last and "initial_path" in t[-2]
    _start(t, frames, 0)
