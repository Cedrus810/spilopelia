"""analysis.rex_mixing (2026-12-16, TODOLIST 1215 H93) on hand-made replica histories.

Two replicas swapping every round between windows 0 and 1 (K = 2): each makes one end-to-end trip per round; swaps per
pair = rounds - 1; occupancy 0.5 / 0.5; flatness 1. Three replicas with replica 0 walking 0 -> 2 -> 0: one round trip
(2 trips) for it. The CLI reads a replica_windows.dat.
"""
import json

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def test_two_replicas():
    from om_sampling.analysis.rex_mixing import mixing
    W = np.array([[0, 1], [1, 0]] * 5)
    r = mixing(np.arange(10) * 100, W)
    assert r["end_to_end_trips"] == [9, 9] and r["swaps_per_pair"] == [9]
    assert np.allclose(r["occupancy"], 0.5) and r["flatness"] == 1.0
    assert abs(r["mean_round_trip_steps"] - 900 * 2 / 9) < 1e-9


def test_walk_and_cli(tmp_path):
    from om_sampling.analysis.rex_mixing import main, mixing
    W = np.array([[0, 1, 2], [1, 0, 2], [2, 0, 1], [2, 1, 0], [1, 2, 0], [0, 2, 1]])
    r = mixing(np.arange(6), W)
    assert r["end_to_end_trips"][0] == 2 and r["swaps_per_pair"] == [3, 2]          # counted by hand
    np.savetxt(tmp_path / "replica_windows.dat", np.column_stack([np.arange(6) * 50, W]), fmt="%d")
    assert main([str(tmp_path), "--out", str(tmp_path / "m.json")]) == 0
    assert json.load(open(tmp_path / "m.json"))["windows"] == 3


def test_st_colvar(tmp_path):
    """H94: a runtime.st colvar (slot column) as one replica."""
    from om_sampling.analysis.rex_mixing import main
    slots = [0, 0, 1, 2, 2, 1, 0, 1, 2]
    with open(tmp_path / "colvar.dat", "w") as fh:
        fh.write("#! FIELDS step time_ps slot epot_kJmol x\n")
        for k, s in enumerate(slots):
            fh.write(f"{10 * k} {0.02 * k} {s} 0.0 0.0\n")
    assert main([str(tmp_path), "--out", str(tmp_path / "m.json")]) == 0
    r = json.load(open(tmp_path / "m.json"))
    assert r["replicas"] == 1 and r["end_to_end_trips"] == [3] and r["windows"] == 3
