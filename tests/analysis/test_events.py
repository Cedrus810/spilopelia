"""analysis.events (2026-12-22, T150): alarms merged into events, scored per trajectory, rule chosen on other trajectories."""
import json

import numpy as np
import pytest

from om_sampling.analysis import events as E

pytestmark = [pytest.mark.cpu]
N, D = 3000, 12
AXIS = np.zeros(D)
AXIS[[2, 7]] = 1.0, -1.0


def _traj(seed, visits=(), size=2.0):
    """correlated noise with one wide direction (a decoy: sd 3 along readout 0) and visits displaced along AXIS"""
    rng = np.random.default_rng(seed)
    x = np.zeros((N, D))
    for t in range(1, N):
        x[t] = 0.7 * x[t - 1] + rng.standard_normal(D)
    x[:, 0] *= 3.0
    lab = np.zeros(N, bool)
    for a, b in visits:
        lab[a:b] = True
    return x + size * 4 * lab[:, None] * AXIS, lab


def test_runs_and_match_by_hand():
    on = np.zeros(30, bool)
    on[[3, 4, 6, 12, 13, 25]] = True
    assert E.runs(on, 0) == [(3, 4), (6, 6), (12, 13), (25, 25)]
    assert E.runs(on, 1) == [(3, 6), (12, 13), (25, 25)] and E.runs(on, 5) == [(3, 13), (25, 25)] and E.runs(on[:3], 5) == []
    ev = [{"first": f, "last": l} for f, l in ((10, 12), (21, 22), (24, 25), (40, 41), (52, 53))]
    lab = np.zeros(80, bool)
    for a, b in ((2, 5), (20, 27), (50, 51), (70, 72)):
        lab[a:b] = True
    r = E.match(ev, lab, 8, 3, 2)                                 # visits 20-26 (events 1, 2), 50 (event 4 in its window), 70-71 (none)
    assert (r["visits"], r["missed"], r["false"], r["repeat"], r["visits_before_calibration_end"]) == (3, 1, 2, 1, 1)
    assert [d["latency"] for d in r["detected"]] == [1, 2]


def test_events_direction_and_no_labels_needed():
    x, lab = _traj(1, [(1500, 1540), (2200, 2230)])
    r = E.find(x, (0, 600), 1000, width=3, factor=1.2, gap=10)
    m = E.match(r["events"], lab, 1000, 3, 10)
    assert m["missed"] == 0 and m["false"] == 0 and all(0 <= d["latency"] <= 3 for d in m["detected"])
    e = r["events"][0]
    w = E.direction(x, r["reference"], e["first"], e["last"], 3)
    assert set(np.argsort(np.abs(w))[-2:]) == {2, 7} and w[2] > 0 > w[7]           # the visit's axis, not the wide readout 0
    assert (x[:600] @ w).std() == pytest.approx(1.0, rel=0.1)
    # causal: nothing after a frame changes the scores up to it
    q = E.scores(x[:1510], r["reference"], 3)
    assert np.allclose(q[2:], r["q"][2:1510], rtol=1e-9)


def test_rule_from_other_trajectories_and_cli(tmp_path):
    names = ["phi"] + [f"d{i}" for i in range(D)]
    paths = []
    for k, vis in enumerate([[(1500, 1530)], [], [(1200, 1230), (2500, 2520)], []]):
        x, lab = _traj(10 + k, vis)
        p = tmp_path / f"c{k}.dat"
        with open(p, "w") as fh:
            fh.write("#! FIELDS " + " ".join(names) + "\n")
            np.savetxt(fh, np.c_[lab.astype(float), x])
        paths.append(str(p))
    arg = ["--readouts", "d*", "--reference", "0,600", "--calibrate", "1000", "--label", "phi=0.5,1.5"]
    out = tmp_path / "e.json"
    assert E.main(["--develop", *paths[:2], "--evaluate", *paths[2:], *arg, "--width", "1,3", "--factor", "1,1.3", "--out", str(out)]) == 0
    r = json.load(open(out))
    v = r["evaluation"]
    print("  rule", v["rule"], "held out:", {k: v[k] for k in ("visits", "detected", "missed", "false", "latency_median")})
    assert len(r["development_table"]) == 4 and v["visits"] == 2 and v["missed"] == 0 and v["trajectories_without_visit"] == 1
    assert len(v["trajectories"]) == 2 and all(len(e["direction"]) == D for evs in r["events"].values() for e in evs)
    with pytest.raises(SystemExit):
        E.main(["--develop", paths[0], "--evaluate", paths[0], *arg])
    with pytest.raises(SystemExit):
        E.main(["--evaluate", paths[0], *arg, "--width", "1,3"])


def test_directions_as_combine_cvs_without_labels(tmp_path):
    import yaml

    from om_sampling.spec import config_from_dict
    x, lab = _traj(21, [(1500, 1540)])
    p = tmp_path / "c.dat"
    with open(p, "w") as fh:
        fh.write("#! FIELDS " + " ".join(f"d{i}" for i in range(D)) + "\n")
        np.savetxt(fh, x, fmt="%.17e")
    assert E.main(["--evaluate", str(p), "--readouts", "d*", "--reference", "0,600", "--calibrate", "1000", "--factor", "1.3", "--cvs", str(tmp_path / "cv.yaml"), "--out", str(tmp_path / "e.json")]) == 0
    c, = yaml.safe_load((tmp_path / "cv.yaml").read_text())["cvs"]
    cfg = config_from_dict({"cvs": [{"name": f"d{i}", "kind": "distance", "atoms": [0, i + 1]} for i in range(D)] + [c], "biases": []})
    q = cfg.cvs[-1].parameters
    v = (x - np.array(q["offsets"])) @ np.array(q["coefficients"])
    assert abs(v[:600].mean()) < 1e-9 and v[:600].std() == pytest.approx(1.0, rel=0.1) and v[lab].mean() > 5
