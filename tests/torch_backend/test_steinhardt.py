"""Steinhardt q4 / q6 (contract §1.5, docs/design_steinhardt.md) on the TorchForce leg (backends/torch/steinhardt.py)
vs the independent numpy reference (cv/reference.py: scipy.special.sph_harm_y, a different route from PLUMED's
derivative-polynomial form used in TorchScript and in the MOLINK module).

Value floor: 1e4 eps64 * max(1, |s|) (as the other backend tests). Gradient criterion: 10 * Richardson difference +
1e3 eps64 * max(1, |s|) / (h / 2), h = 1e-4 nm (test_pairs.py / test_hydration.py).
"""
import math

import numpy as np
import pytest
import torch

from conftest import EPS64
from om_sampling.backends.torch import CVSet
from om_sampling.backends.torch.steinhardt import ylm_tables
from om_sampling.cv import resolve
from om_sampling.cv.reference import evaluate, steinhardt_atoms
from om_sampling.spec import CVSpec

pytestmark = [pytest.mark.cpu]
BOX = np.array([[2.0, 0., 0.], [.2, 2.1, 0.], [-.1, .3, 2.2]])
N = 40
SW = {"r0": 0.30, "nn": 6, "cutoff_start": 0.40, "cutoff": 0.55}


def _rot(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def frame(seed):
    """A dense cluster (neighbours inside, across and beyond the switching window) plus atoms beyond every cutoff
    (isolated centres), then every atom shifted by random lattice vectors."""
    rng = np.random.default_rng(seed)
    x = np.empty((N, 3))
    x[:30] = np.array([1.0, 1.0, 1.0]) + rng.normal(0, 0.28, (30, 3))
    x[30:] = rng.uniform(0, 2.0, (N - 30, 3))
    return x, x + rng.integers(-1, 2, (N, 3)) @ BOX


def specs(kind, two_groups, pbc=True):
    atoms = (tuple(range(0, 36)), tuple(range(10, 40))) if two_groups else (tuple(range(N)),)
    return resolve([CVSpec("q", kind, atoms, pbc, dict(SW))], n_atoms=N)


@pytest.mark.parametrize("l", [4, 6])
def test_ylm_tables_vs_scipy(l):
    """The derivative-polynomial form with N_lm (PLUMED SphericalHarmonic.cpp) equals scipy's orthonormal Y_lm with the
    Condon-Shortley phase, m = 0..l, on random directions and the poles / equator."""
    from scipy.special import sph_harm_y
    D, Nm = ylm_tables(l)
    rng = np.random.default_rng(l)
    v = np.vstack([rng.normal(size=(50, 3)), [[0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 1, 0]]])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    theta, phi = np.arccos(np.clip(v[:, 2], -1, 1)), np.arctan2(v[:, 1], v[:, 0])
    worst = 0.0
    for m in range(l + 1):
        mine = Nm[m] * np.polyval(D[m][::-1], v[:, 2]) * (v[:, 0] + 1j * v[:, 1]) ** m
        worst = max(worst, np.abs(mine - sph_harm_y(l, m, theta, phi)).max())
    print(f"\n  l={l}: max |Y_mine - Y_scipy| {worst:.1e}")
    assert worst <= 1e3 * EPS64


@pytest.mark.parametrize("kind,two_groups", [("q4", False), ("q6", False), ("q6", True)])
def test_values_images_and_gradients(kind, two_groups):
    cvs = specs(kind, two_groups)
    box = torch.tensor(BOX)
    m1 = np.ones(N)
    models = [CVSet(cvs, m1, True), torch.jit.script(CVSet(cvs, m1, True)),
              torch.jit.freeze(torch.jit.script(CVSet(cvs, m1, True)).eval())]
    for seed in range(2):
        x, wrapped = frame(seed)
        norms, ns = steinhardt_atoms(cvs[0], x, BOX, True)
        assert (ns > 1).any() and ((ns == 0).any() or two_groups)   # one group: isolated centres are there too
        ref = evaluate(cvs, x, BOX, m1)["q"]
        assert ref == pytest.approx(evaluate(cvs, wrapped, BOX, m1)["q"], abs=1e4 * EPS64 * max(1, ref))
        fd = {}
        for h in (1e-4, 5e-5):
            out = np.empty_like(x)
            for a in range(N):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += h
                    xm[a, k] -= h
                    out[a, k] = (evaluate(cvs, xp, BOX, m1)["q"] - evaluate(cvs, xm, BOX, m1)["q"]) / (2 * h)
            fd[h] = out
        bound = 10 * abs(fd[1e-4] - fd[5e-5]) + 1e3 * EPS64 * max(1, abs(ref)) / 5e-5
        for m in models:
            t = torch.tensor(wrapped, requires_grad=True)
            s = m(t, box)
            assert abs(s.item() - ref) <= 1e4 * EPS64 * max(1, abs(ref))
            grad = torch.autograd.grad(s[0], t)[0].numpy()
            assert np.all(np.isfinite(grad)) and np.all(abs(grad - fd[5e-5]) <= bound)
        print(f"\n  {kind} two_groups={two_groups} seed {seed}: Q {ref:.6f}, isolated centres {(ns == 0).sum()}, "
              f"max |grad - fd| {abs(grad - fd[5e-5]).max():.1e}")


@pytest.mark.parametrize("kind", ["q4", "q6"])
def test_rotation_invariance(kind):
    cvs = specs(kind, False, pbc=False)
    x, _ = frame(3)
    m = CVSet(cvs, np.ones(N), False)
    s0 = m(torch.tensor(x), torch.zeros(3, 3, dtype=torch.float64)).item()
    for k in range(4):
        R = _rot(np.random.default_rng(k).normal(size=3), 0.3 + k)
        s = m(torch.tensor(x @ R.T + 0.7 * k), torch.zeros(3, 3, dtype=torch.float64)).item()
        assert abs(s - s0) <= 1e4 * EPS64 * max(1, abs(s0))


# standard Steinhardt values of the first shell (Steinhardt, Nelson, Ronchetti 1983; widely tabulated), which include
# the factor sqrt(4 pi / (2l+1)) that PLUMED (and contract §1.5) leaves out
LATTICE = {"fcc": (0.19094, 0.57452), "bcc": (0.50918, 0.62854), "sc": (0.76376, 0.35355)}


def _lattice(name, a, n):
    basis = {"fcc": [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]], "bcc": [[0, 0, 0], [.5, .5, .5]],
             "sc": [[0, 0, 0]]}[name]
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)], dtype=float)
    return a * (cells[:, None, :] + np.array(basis)[None]).reshape(-1, 3), np.diag([a * n] * 3)


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "sc"])
def test_ideal_lattices(lattice):
    """First shell only (cutoff between the first and second shells): every centre has the same neighbours, so the
    weighted mean equals PLUMED's MEAN and sqrt(4 pi / (2l+1)) Q matches the tabulated Q4 / Q6 (5 digits given)."""
    a = 0.4
    x, box = _lattice(lattice, a, 3)
    first = {"fcc": a / math.sqrt(2), "bcc": a * math.sqrt(3) / 2, "sc": a}[lattice]
    second = {"fcc": a, "bcc": a, "sc": a * math.sqrt(2)}[lattice]
    sw = {"r0": first, "nn": 6, "cutoff_start": first + 0.3 * (second - first), "cutoff": first + 0.6 * (second - first)}
    n = len(x)
    for l, std in zip((4, 6), LATTICE[lattice]):
        cvs = resolve([CVSpec("q", f"q{l}", (tuple(range(n)),), True, dict(sw))], n_atoms=n)
        s = CVSet(cvs, np.ones(n), True)(torch.tensor(x), torch.tensor(box)).item()
        val = s * math.sqrt(4 * math.pi / (2 * l + 1))
        print(f"\n  {lattice} Q{l}: {val:.6f} (tabulated {std})")
        assert abs(val - std) <= 6e-6


def test_all_isolated_is_zero():
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    cvs = resolve([CVSpec("q", "q6", (tuple(range(3)),), False, dict(SW))], n_atoms=3)
    t = torch.tensor(x, requires_grad=True)
    s = CVSet(cvs, np.ones(3), False)(t, torch.zeros(3, 3, dtype=torch.float64))
    g = torch.autograd.grad(s[0], t)[0]
    assert s.item() == 0.0 and torch.all(g == 0.0)


@pytest.mark.parametrize("bad,reason", [({"cutoff": None}, "needs cutoff_start and cutoff"),
                                        ({"nn": 5}, "even integer"), ({"extra": 1}, "unknown parameters")])
def test_spec_errors(bad, reason):
    p = dict(SW)
    for k, v in bad.items():
        if v is None:
            p.pop(k)
        else:
            p[k] = v
    with pytest.raises(ValueError, match=reason):
        resolve([CVSpec("q", "q6", (tuple(range(5)),), True, p)], n_atoms=5)


def test_no_pairs():
    with pytest.raises(ValueError, match="no non-self pairs"):
        resolve([CVSpec("q", "q6", ((3,), (3,)), True, dict(SW))], n_atoms=5)


# ---------------- local_q4 / local_q6 (docs/design_steinhardt.md §6, user decision S2 = (c), 2026-11-14)
# The LOCAL switch reaches farther than the q~ switch, so some centres with LOCAL neighbours have few or no q~
# neighbours (small or zero |q~|): the regime that (c) keeps continuous.
LSW = {"local_r0": 0.35, "local_nn": 8, "local_cutoff_start": 0.50, "local_cutoff": 0.70}


def local_specs(kind, two_groups, pbc=True):
    atoms = (tuple(range(0, 36)), tuple(range(10, 40))) if two_groups else (tuple(range(N)),)
    return resolve([CVSpec("q", kind, atoms, pbc, {**SW, **LSW})], n_atoms=N)


@pytest.mark.parametrize("kind,two_groups", [("local_q4", False), ("local_q6", False), ("local_q6", True)])
def test_local_values_images_and_gradients(kind, two_groups):
    cvs = local_specs(kind, two_groups)
    box = torch.tensor(BOX)
    m1 = np.ones(N)
    models = [CVSet(cvs, m1, True), torch.jit.script(CVSet(cvs, m1, True)),
              torch.jit.freeze(torch.jit.script(CVSet(cvs, m1, True)).eval())]
    for seed in range(2):
        x, wrapped = frame(seed)
        norms, ns = steinhardt_atoms(cvs[0], x, BOX, True)
        ref = evaluate(cvs, x, BOX, m1)["q"]
        assert -1.0 <= ref <= 1.0 and ref != 0.0
        assert ref == pytest.approx(evaluate(cvs, wrapped, BOX, m1)["q"], abs=1e4 * EPS64 * max(1, ref))
        fd = {}
        for h in (1e-4, 5e-5):
            out = np.empty_like(x)
            for a in range(N):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[a, k] += h
                    xm[a, k] -= h
                    out[a, k] = (evaluate(cvs, xp, BOX, m1)["q"] - evaluate(cvs, xm, BOX, m1)["q"]) / (2 * h)
            fd[h] = out
        bound = 10 * abs(fd[1e-4] - fd[5e-5]) + 1e3 * EPS64 * max(1, abs(ref)) / 5e-5
        for m in models:
            t = torch.tensor(wrapped, requires_grad=True)
            s = m(t, box)
            assert abs(s.item() - ref) <= 1e4 * EPS64 * max(1, abs(ref))
            grad = torch.autograd.grad(s[0], t)[0].numpy()
            assert np.all(np.isfinite(grad)) and np.all(abs(grad - fd[5e-5]) <= bound)
        print(f"\n  {kind} two_groups={two_groups} seed {seed}: Q_loc {ref:.6f}, centres with |q~| = 0: "
              f"{(norms == 0).sum()}, max |grad - fd| {abs(grad - fd[5e-5]).max():.1e}")


def test_local_q_differs_from_q():
    """Guard against the LOCAL branch silently computing q6: same atoms / switch, different numbers."""
    x, _ = frame(0)
    q = evaluate(resolve([CVSpec("q", "q6", (tuple(range(N)),), True, dict(SW))], n_atoms=N), x, BOX, np.ones(N))["q"]
    lq = evaluate(local_specs("local_q6", False), x, BOX, np.ones(N))["q"]
    assert abs(q - lq) > 1e-3


@pytest.mark.parametrize("kind", ["local_q4", "local_q6"])
def test_local_rotation_invariance(kind):
    cvs = local_specs(kind, False, pbc=False)
    x, _ = frame(3)
    m = CVSet(cvs, np.ones(N), False)
    s0 = m(torch.tensor(x), torch.zeros(3, 3, dtype=torch.float64)).item()
    for k in range(4):
        R = _rot(np.random.default_rng(k).normal(size=3), 0.3 + k)
        s = m(torch.tensor(x @ R.T + 0.7 * k), torch.zeros(3, 3, dtype=torch.float64)).item()
        assert abs(s - s0) <= 1e4 * EPS64 * max(1, abs(s0))


@pytest.mark.parametrize("lattice", ["fcc", "bcc", "sc"])
def test_local_ideal_lattices_is_one(lattice):
    """Perfect periodic lattice: every centre has the same q~ (same environment), so Re<q~_i, q~_j> = |q~_i| |q~_j|
    and Q_loc = 1 for any LOCAL switch."""
    a = 0.4
    x, box = _lattice(lattice, a, 3)
    first = {"fcc": a / math.sqrt(2), "bcc": a * math.sqrt(3) / 2, "sc": a}[lattice]
    second = {"fcc": a, "bcc": a, "sc": a * math.sqrt(2)}[lattice]
    sw = {"r0": first, "nn": 6, "cutoff_start": first + 0.3 * (second - first), "cutoff": first + 0.6 * (second - first),
          "local_r0": first, "local_cutoff_start": first, "local_cutoff": 1.4 * first}   # < half the box (1.2 nm)
    n = len(x)
    for l in (4, 6):
        cvs = resolve([CVSpec("q", f"local_q{l}", (tuple(range(n)),), True, dict(sw))], n_atoms=n)
        s = CVSet(cvs, np.ones(n), True)(torch.tensor(x), torch.tensor(box)).item()
        print(f"\n  {lattice} LOCAL_Q{l}: 1 - Q_loc = {1 - s:.1e}")
        assert abs(s - 1.0) <= 1e4 * EPS64


def test_local_all_isolated_is_zero():
    x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    cvs = resolve([CVSpec("q", "local_q6", (tuple(range(3)),), False, {**SW, **LSW})], n_atoms=3)
    t = torch.tensor(x, requires_grad=True)
    s = CVSet(cvs, np.ones(3), False)(t, torch.zeros(3, 3, dtype=torch.float64))
    g = torch.autograd.grad(s[0], t)[0]
    assert s.item() == 0.0 and torch.all(g == 0.0)


@pytest.mark.parametrize("bad,reason", [({"local_cutoff": None}, "needs local_cutoff_start and local_cutoff"),
                                        ({"local_nn": 5}, "local_nn must be a positive even"),
                                        ({"local_r0": None}, "local_r0 must be"),
                                        ({"local_extra": 1}, "unknown parameters")])
def test_local_spec_errors(bad, reason):
    p = {**SW, **LSW}
    for k, v in bad.items():
        if v is None:
            p.pop(k)
        else:
            p[k] = v
    with pytest.raises(ValueError, match=reason):
        resolve([CVSpec("q", "local_q6", (tuple(range(5)),), True, p)], n_atoms=5)


def test_local_needs_two_centres():
    with pytest.raises(ValueError, match="at least two centres"):
        resolve([CVSpec("q", "local_q6", ((3,), (1, 2, 4)), True, {**SW, **LSW})], n_atoms=5)
    with pytest.raises(ValueError, match="unknown parameters"):     # q6 does not take LOCAL keys
        resolve([CVSpec("q", "q6", (tuple(range(5)),), True, {**SW, **LSW})], n_atoms=5)
