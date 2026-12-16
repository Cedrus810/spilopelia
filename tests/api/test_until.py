"""runtime.until (2026-12-16, TODOLIST 1215 H110): first-passage stopping on the analytic double well (unbiased,
barrier 8 kJ/mol, start at x = -0.5, target B x > 0.35; chunks of 500 steps, rows every 10).

The stop row is the first colvar row in B; the chunked run's colvar equals a single run of the same length row for row
(exact resume); the overshoot is below one chunk; a rerun returns the stored result; a run that cannot reach B within
--max-steps reports reached = false.
"""
import json

import numpy as np
import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _cfg(tmp_path, steps=200000):
    raw = {"system": {"loader": "analytic", "model": "doublewell"},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "run": {"steps": steps, "segment_steps": 10, "checkpoint_every": 10, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.004, "seed": 20261216}}
    p = tmp_path / f"u{steps}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


def _rows(d):
    return [l for l in open(d / "colvar.dat") if not l.startswith("#")]


def test_until_first_passage(tmp_path):
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.api import Job
    from om_sampling.runtime.until import run
    from om_sampling.spec.config import load_config
    B = parse_state("B:x=0.35,2")[1]
    cfg = _cfg(tmp_path)
    r = run(cfg, str(tmp_path / "u"), B, chunk_steps=500)
    assert r["reached"] and 0 <= r["overshoot_steps"] < 500
    from om_sampling.analysis.opes_dg import read_colvar
    names, rows = read_colvar(str(tmp_path / "u" / "colvar.dat"))
    x, st = rows[:, names.index("x")], rows[:, names.index("step")]
    first = int(np.argmax(x > 0.35))
    assert st[first] == r["step"] and np.all(x[:first] <= 0.35)
    total = int(st[-1])
    Job.from_config(load_config(cfg), outdir=str(tmp_path / "single")).run(total)
    assert _rows(tmp_path / "single") == _rows(tmp_path / "u")
    print(f"  first passage at step {r['step']} (x = {r['cvs']['x']:.3f}), ran to {total}")
    assert run(cfg, str(tmp_path / "u"), B, chunk_steps=500) == r
    never = run(_cfg(tmp_path, 1000), str(tmp_path / "n"), parse_state("C:x=5,6")[1], chunk_steps=400)
    assert never == {"reached": False, "steps": 1000}


def test_until_replicas(tmp_path):
    """--replicas (H111): 4 replicas with seeds seed + k; each replica's result equals a direct until run with that
    seed; the first-passage steps differ between replicas (different noise); a rerun returns the same summary."""
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.until import run, run_replicas
    B = parse_state("B:x=0.35,2")[1]
    cfg = _cfg(tmp_path)
    r = run_replicas(cfg, str(tmp_path / "reps"), B, 4, chunk_steps=500)
    assert r["replicas"] == 4 and r["reached"] == 4 and len(set(r["steps"])) > 1
    raw = yaml.safe_load(open(cfg))
    raw["run"]["seed"] += 2
    p2 = tmp_path / "seed2.yaml"
    p2.write_text(yaml.safe_dump(raw))
    assert run(str(p2), str(tmp_path / "direct2"), B, chunk_steps=500)["step"] == r["runs"][2]["step"]
    print(f"  replica first passages (steps): {r['steps']}")
    assert run_replicas(cfg, str(tmp_path / "reps"), B, 4, chunk_steps=500) == r
