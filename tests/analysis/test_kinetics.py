"""analysis.kinetics (2026-12-16, TODOLIST 1215 H10).

Exact bookkeeping on a hand-made sequence (core-to-core assignment, transitions, round trips, dwell and first-passage
times); and a two-state Markov chain (switch probability p per row of dt 0.1 ps, 3 runs x 20,000 rows): mean dwell =
MFPT = dt / p = 2 ps; tolerance 4 standard errors of the pooled estimate (the module's own se).
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _write(d, x, dt=0.1):
    d.mkdir()
    with open(d / "colvar.dat", "w") as fh:
        fh.write("#! FIELDS step time_ps bias_version x\n")
        for i, v in enumerate(x):
            fh.write(f"{i} {i * dt:.6f} 0 {v:.6f}\n")
    return str(d)


def test_hand_made_sequence(tmp_path):
    from om_sampling.analysis.kinetics import run
    from om_sampling.analysis.opes_dg import parse_state
    # rows: 0 mid, 1 A, 2 mid, 3 A, 4 B, 5 mid, 6 B, 7 A, 8 B, 9 B
    x = [0.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 1.0, 1.0]
    d = _write(tmp_path / "h", x, dt=1.0)
    r = run([d], [parse_state("A:x=-2,-0.5"), parse_state("B:x=0.5,2")])
    assert r["transitions"] == [[0, 2], [1, 0]]          # A->B at 4 and 8, B->A at 7
    assert r["round_trips_01"] == 1                       # A(1) .. B(4) .. A(7)
    run0 = r["runs"][0]
    assert run0["dwell_ps"] == {0: [3.0, 1.0], 1: [3.0]}  # A 1->4, A 7->8; B 4->7 (last B unfinished)
    assert run0["fpt_ps"]["0->1"] == [3.0, 1.0] and run0["fpt_ps"]["1->0"] == [3.0]
    assert run0["assigned_frames"] == 9


def test_two_state_markov_rates(tmp_path):
    from om_sampling.analysis.kinetics import run
    from om_sampling.analysis.opes_dg import parse_state
    rng = np.random.default_rng(6)
    p, dirs = 0.05, []
    for k in range(3):
        s = np.zeros(20000, dtype=int)
        for i in range(1, len(s)):
            s[i] = 1 - s[i - 1] if rng.random() < p else s[i - 1]
        dirs.append(_write(tmp_path / f"m{k}", np.where(s == 0, -1.0, 1.0)))
    r = run(dirs, [parse_state("A:x=-2,0"), parse_state("B:x=0,2")])
    m = r["mfpt"]["A->B"]
    dw = r["dwell_ps_mean_se"]["A"]
    print(f"  MFPT A->B {m['mean_ps']:.3f} +- {m['se_ps']:.3f} ps (exact 2.0, n {m['n']}); dwell A {dw[0]:.3f} +- {dw[1]:.3f}")
    assert abs(m["mean_ps"] - 2.0) < 4 * m["se_ps"]
    assert abs(dw[0] - 2.0) < 4 * dw[1]
