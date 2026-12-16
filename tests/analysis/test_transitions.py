"""analysis.transitions (2026-12-16, TODOLIST 1215 H74).

Synthetic two-state jump process with known rates (k_AB 0.02, k_BA 0.05 per ps; exponential dwell times), sampled
every 0.1 ps as a CV that is -1 in A and +1 in B with a gap crossing (x = 0 for one row between states, which the
core-set rule must not count): the estimated rates lie within 4 Poisson standard errors of the truth, the mean dwell
times within 4 standard errors of 1 / k, and a recrossing into the gap without reaching the other core is not counted.
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]


def _series(seed, total_ps=40000.0, dt=0.1):
    rng = np.random.default_rng(seed)
    t, s, xs = 0.0, 0, []
    while t < total_ps:
        tau = rng.exponential(1 / (0.02 if s == 0 else 0.05))
        n = max(1, int(round(tau / dt)))
        xs += [-1.0 if s == 0 else 1.0] * n
        if rng.random() < 0.3:                       # a failed excursion into the gap
            xs += [0.0]
            xs += [-1.0 if s == 0 else 1.0]
        xs += [0.0]                                  # gap row on the way across
        s = 1 - s
        t += n * dt
    x = np.array(xs)
    tt = dt * np.arange(len(x))
    return ["step", "time_ps", "x"], np.c_[np.arange(len(x)), tt, x]


def test_rates_and_dwell():
    from om_sampling.analysis.transitions import analyse
    r = analyse([_series(1), _series(2)], [("x", -2.0, -0.5)], [("x", 0.5, 2.0)])
    print(f"  transitions: k_AB {r['k_AB_per_ps']:.4f} +- {r['k_AB_se']:.4f}, k_BA {r['k_BA_per_ps']:.4f} +- "
          f"{r['k_BA_se']:.4f}; dwell A {r['dwell_A_mean_ps']:.1f}, B {r['dwell_B_mean_ps']:.1f} ps")
    assert abs(r["k_AB_per_ps"] - 0.02) < 4 * r["k_AB_se"] and abs(r["k_BA_per_ps"] - 0.05) < 4 * r["k_BA_se"]
    assert abs(r["dwell_A_mean_ps"] - 50.0) < 4 * r["dwell_A_se_ps"] + 0.2      # + the 0.1-0.2 ps gap rows
    assert abs(r["dwell_B_mean_ps"] - 20.0) < 4 * r["dwell_B_se_ps"] + 0.2


def test_gap_excursion_not_counted():
    from om_sampling.analysis.transitions import analyse
    x = np.array([-1, -1, 0, -1, 0, 0, 1, 1, 0, 1, 0, -1.0])
    d = np.c_[np.arange(len(x)), 0.1 * np.arange(len(x)), x]
    r = analyse([(["step", "time_ps", "x"], d)], [("x", -2.0, -0.5)], [("x", 0.5, 2.0)])
    assert r["n_AB"] == 1 and r["n_BA"] == 1
