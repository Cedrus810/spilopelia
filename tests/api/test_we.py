"""runtime.we (2026-12-16, TODOLIST 1215 H22): in-process weighted ensemble.

Analytic double well (barrier 8 kJ/mol, minima +-0.5) from x = -0.5, bins along x with edges -0.3..0.3, 4 walkers
per bin, tau 200 steps, target x > 0.4 (recycled). Checks: weights sum to 1 (the module raises otherwise), every
iteration has 4 walkers per occupied bin, the walkers reach the barrier bins (the right half gets weight) and the
target (some flux), flux per iteration is a small probability (< 0.5); a run stopped after 8 iterations and rerun to
16 keeps the first 8 log entries unchanged and completes 16.
"""
import json

import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _cfg(tmp_path):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[-0.5, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [],
           "we": {"cv": "x", "edges": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3], "per_bin": 4, "tau": 200,
                  "iterations": 30, "target": "B:x=0.4,2", "seed": 5},
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / "we.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def test_we_runs_and_resumes(tmp_path):
    from om_sampling.runtime.we import WE
    cfg = _cfg(tmp_path)
    r = WE(cfg, str(tmp_path / "a")).run()
    log = r["log"]
    fl = [e["flux"] for e in log]
    right = max(sum(w for b, w in e["weight_per_bin"].items() if int(b) >= 4) for e in log)
    print(f"  WE: walkers {[e['walkers'] for e in log][-5:]}, flux > 0 in {sum(f > 0 for f in fl)} of {len(fl)} "
          f"iterations, max weight right of the barrier {right:.2e}, rate {r['rate_per_ps_mean']:.2e} / ps")
    assert all(e["walkers"] == 4 * len(e["weight_per_bin"]) for e in log)
    assert right > 0 and any(f > 0 for f in fl) and max(fl) < 0.5
    b = tmp_path / "b"
    WE(cfg, str(b)).run(8)
    r2 = WE(cfg, str(b)).run(16)
    first = json.load(open(tmp_path / "a" / "we.json"))["log"][:8]
    assert r2["iterations"] == 16 and r2["log"][:8] == first


def test_two_coordinates_genealogy_and_sources(tmp_path):
    """T146 / T147 (2026-12-22): product bins on x and y; the genealogy file reproduces every weight from its parents
    (split halves, merge sums), survives an interruption, and traces a walker to its start; roots and sources account
    for the whole flux; timing is recorded."""
    from om_sampling.analysis.we import analyse, trace
    from om_sampling.runtime.we import WE
    raw = yaml.safe_load(open(_cfg(tmp_path)))
    raw["cvs"].append({"name": "y", "kind": "position", "atoms": [0], "component": "y", "pbc": False})
    w = raw["we"]
    del w["cv"], w["edges"]
    w.update(bins=[{"cv": "x", "edges": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]}, {"cv": "y", "edges": [0.0]}], per_bin=2, iterations=20,
             sources=["A:x=-2,-0.3", "top:y=0.05,3"], target="B:x=0.3,2")
    p = tmp_path / "w2.yaml"
    p.write_text(yaml.safe_dump(raw))
    out = tmp_path / "c"
    WE(str(p), str(out)).run(12)
    with open(out / "walkers.jsonl", "a") as fh:                    # what an interrupted iteration may leave behind
        fh.write('{"iteration": 13, "parent": [0], "weight": [1.0]}\n{"iteration": 14, "par')
    r = WE(str(p), str(out)).run(20)
    rows = [json.loads(ln) for ln in open(out / "walkers.jsonl")]
    assert [q["iteration"] for q in rows] == list(range(21)) and all(k.count(",") == 1 for q in rows for k in q["bin"])
    for a, b in zip(rows, rows[1:]):
        assert sum(b["weight"]) == pytest.approx(1.0, abs=1e-12)
        fresh = {q["parent"] for q in b["arrived"]}
        for k, q in enumerate(b["parent"]):
            assert (b["root"][k] == a["root"][q]) != (q in fresh)     # recycled walkers, and only they, start a new root
    for q, e in zip(rows[1:], r["log"]):
        assert e["flux"] == pytest.approx(sum(v["weight"] for v in q["arrived"]), abs=1e-15)
        assert sum(e["flux_by_source"].values()) == pytest.approx(e["flux"], abs=1e-15) == pytest.approx(sum(e["flux_by_root"].values()), abs=1e-15)
    assert any(e["flux"] > 0 for e in r["log"])
    t = trace(str(out), 20, 0)
    assert t[-1]["iteration"] == 0 or t[-1]["recycled"]
    assert len({q["root"] for q in t}) == 1
    a = analyse(r, discard=0.0)
    print(f"  WE 2-D: {len(a['P_bin'])} bins, arrivals {sum(len(q['arrived']) for q in rows)}, roots {a['roots']} (effective {a['roots_effective']:.1f}), "
          f"rate by source {a['rate_by_source']}")
    assert 1 <= a["roots_effective"] <= a["roots"] and sum(a["rate_by_source"].values()) == pytest.approx(a["rate_per_ps"])
    assert set(r["timing_this_session"][0]) == {"load", "step", "read", "resample", "checkpoint", "iteration"}


def test_checkpoint_interval_and_interruption(tmp_path, monkeypatch):
    """a run killed while a checkpoint is being written (States file out, state.json not yet) resumes from the previous
    checkpoint with that checkpoint's States; clones are stored once"""
    import os
    from om_sampling.runtime.we import WE
    raw = yaml.safe_load(open(_cfg(tmp_path)))
    raw["we"]["checkpoint_every"] = 5
    p = tmp_path / "k.yaml"
    p.write_text(yaml.safe_dump(raw))
    out, real, seen = tmp_path / "k", os.replace, []

    def replace(a, b):
        if str(b).endswith("state.json"):
            seen.append(json.load(open(a))["iteration"])
            if len(seen) == 3:
                raise KeyboardInterrupt
        real(a, b)
    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        WE(str(p), str(out)).run(30)
    monkeypatch.setattr(os, "replace", real)
    assert seen == [5, 10, 15]
    st = json.load(open(out / "checkpoint" / "state.json"))
    assert st["iteration"] == 10 and st["states"] == "states_10.json" and (out / "checkpoint" / "states_15.json").exists()
    n = len(json.load(open(out / "checkpoint" / "states_10.json")))
    assert max(st["state_index"]) + 1 == n <= len(st["weights"])
    r = WE(str(p), str(out)).run(17)
    assert r["iterations"] == 17 and r["log"][:10] == st["log"]
    assert [json.loads(ln)["iteration"] for ln in open(out / "walkers.jsonl")] == list(range(18))
    assert sorted(f.name for f in (out / "checkpoint").iterdir()) == ["state.json", "states_17.json"]
