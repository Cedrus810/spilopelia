"""runtime.committor (2026-12-16, TODOLIST 1215 H21): p_B shooting.

Analytic symmetric double well (barrier 8 kJ/mol, minima x = +-0.5), states A x < -0.35, B x > 0.35, 40 shots on
Reference. From the barrier top (x = 0) p_B must be within 4 binomial standard errors of 0.5; from x = -0.25
(inside the A basin side) p_B must be below 0.5 by more than 2 standard errors. Every shot decided within the limit.
"""
import json

import pytest
import yaml

pytestmark = [pytest.mark.cpu]


def _cfg(tmp_path, x0):
    raw = {"system": {"loader": "analytic", "model": "doublewell", "positions": [[x0, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False}],
           "biases": [],
           "run": {"steps": 1, "segment_steps": 10, "checkpoint_every": 1, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261216}}
    p = tmp_path / f"c{x0}.yaml"
    p.write_text(yaml.safe_dump(raw))
    return str(p)


@pytest.mark.parametrize("x0", [0.0, -0.25])
def test_committor(tmp_path, x0):
    from om_sampling.analysis.opes_dg import parse_state
    from om_sampling.runtime.committor import shoot
    r = shoot(_cfg(tmp_path, x0), str(tmp_path / f"o{x0}"), 40, parse_state("A:x=-2,-0.35")[1],
              parse_state("B:x=0.35,2")[1], max_steps=20000, check_every=20)
    print(f"  x0 {x0}: p_B {r['p_B']:.2f} +- {r['p_B_se']:.2f} (A {r['n_A']}, B {r['n_B']}, undecided {r['undecided']})")
    assert r["undecided"] == 0 and json.load(open(tmp_path / f"o{x0}" / "committor.json"))["shots"] == 40
    if x0 == 0.0:
        assert abs(r["p_B"] - 0.5) < 4 * max(r["p_B_se"], 0.079)      # 0.079 = sqrt(0.25 / 40)
    else:
        assert r["p_B"] < 0.5 - 2 * r["p_B_se"]


def test_frames_histogram(tmp_path):
    """Many frames (TODOLIST 1215 H64): frames at x = -0.25, 0, +0.25 of the same double well through the CLI with
    --frames-npy: p_B ordered with x beyond 2 binomial standard errors between the outer frames, the summary has the
    mean / sd / histogram / sd_binomial, one committor.json per frame."""
    import numpy as np
    from om_sampling.runtime.committor import main
    fr = np.array([[[-0.25, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [[0.25, 0.0, 0.0]]])
    np.save(tmp_path / "f.npy", fr)
    out = tmp_path / "fr"
    assert main([_cfg(tmp_path, 0.0), str(out), "--shots", "40", "--A", "A:x=-2,-0.35", "--B", "B:x=0.35,2",
                 "--check-every", "20", "--frames-npy", str(tmp_path / "f.npy")]) == 0
    h = json.load(open(out / "pb_histogram.json"))
    p = [f["p_B"] for f in h["frames"]]
    print(f"  frames p_B {p}, mean {h['p_B_mean']:.2f}, sd {h['p_B_sd']:.2f}, sd_binomial {h['sd_binomial']:.2f}")
    se = np.sqrt(0.25 / 40)                                                      # the largest binomial se at 40 shots
    assert p[0] < p[2] - 2 * se and sum(h["histogram"]) == 3 and (out / "frame1" / "committor.json").exists()
