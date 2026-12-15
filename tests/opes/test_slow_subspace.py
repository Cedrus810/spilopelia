"""Slow-subspace bus (src/om_sampling/sidecar/slow_subspace.py, 2026-12-10)."""
import numpy as np

from om_sampling.sidecar.slow_subspace import SlowSubspace


def _data(rng, n=4000, dim=12):
    """two states 2 nm apart along a hidden direction, isotropic noise sd 0.22 elsewhere, random rotation."""
    q = rng.standard_normal((n, dim)) * 0.22
    q[:, 0] += np.where(rng.random(n) < 0.3, 1.0, -1.0)
    O = np.linalg.qr(rng.standard_normal((dim, dim)))[0]
    return q @ O.T, O[:, :1]


def test_finds_hidden_two_state_direction():
    F, x = _data(np.random.default_rng(1))
    ov = {}
    for est in ("cdiff", "lda"):
        b = SlowSubspace(F.shape[1], 1, reservoir=4000, refit_every=4000, seed=3, estimator=est)
        b.add(F)
        assert b.nfit == 1
        ov[est] = b.overlap(x)
        z = b.project(F)
        assert abs(z.std() - 1.0) < 1e-9 and abs(z.mean()) < 1e-9
    print("overlap with the hidden direction", ov)
    assert ov["lda"] > 0.9                    # 2 nm split vs 0.22 isotropic noise: Fisher direction = hidden one


def test_resume_bit_for_bit():
    F, _ = _data(np.random.default_rng(2), n=6000)
    a = SlowSubspace(F.shape[1], 2, reservoir=1500, refit_every=1000, freeze_after=5000, seed=7)
    a.add(F)
    b = SlowSubspace(F.shape[1], 2, reservoir=1500, refit_every=1000, freeze_after=5000, seed=7)
    b.add(F[:2500])
    c = SlowSubspace(F.shape[1], 2, reservoir=1500, refit_every=1000, freeze_after=5000, seed=7)
    c.load(b.state())
    c.add(F[2500:])
    assert a.frozen and c.frozen and a.nfit == c.nfit == 5
    assert np.array_equal(a.W, c.W) and np.array_equal(a.res, c.res)


def test_within_scale():
    """within_scale (2026-12-15): each projection has within-state sd = within_scale; span unchanged; off = as before."""
    F, x = _data(np.random.default_rng(1))
    a = SlowSubspace(F.shape[1], 2, reservoir=4000, refit_every=4000, seed=3, estimator="lda")
    b = SlowSubspace(F.shape[1], 2, reservoir=4000, refit_every=4000, seed=3, estimator="lda", within_scale=0.3)
    a.add(F)
    b.add(F)
    assert abs(a.overlap(b.W.T) - 1.0) < 1e-9                  # rows scaled only: same span
    z = b.project(F)
    state = F @ x[:, 0] > 0                                     # the two states of _data (2 nm split vs 0.22 noise)
    cen = np.where(state[:, None], z[state].mean(0), z[~state].mean(0))
    sw = np.sqrt(((z - cen) ** 2).mean(0))
    print("within-state sd per projection", sw, "overlap", b.overlap(x))
    assert np.allclose(sw, 0.3, rtol=0.05)
    assert b.overlap(x) > 0.9
