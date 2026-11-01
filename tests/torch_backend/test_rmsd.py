"""RMSD / PATHMSD in TorchScript (docs/rmsd_path.md) vs the independent numpy reference (SVD Kabsch), CPU float64.

Value floor: 1e4 eps64 * max(1, |s|), as in the other backend tests.
Gradient criterion: 10 * Richardson difference + 1e3 eps64 * max(1, |s|)/(h/2), h = 1e-4 nm (test_pairs.py).
Jacobi: eigenvalues vs numpy within 1e3 eps64 * ||a||_F (a few hundred roundings of terms bounded by ||a||); residual
||a v - v w|| and ||v^T v - 1|| within the same scale.
"""


import os

import numpy as np
import pytest
import torch

from conftest import EPS64, OUT
from om_sampling.backends.torch import CVSet
from om_sampling.backends.torch.rmsd import JACOBI_SWEEPS, jacobi_eigh4
from om_sampling.cv import path_cv, resolve
from om_sampling.cv.reference import evaluate
from om_sampling.spec import CVSpec, config_from_dict

pytestmark = [pytest.mark.cpu]
BOX = np.array([[2.0, 0.0, 0.0], [0.2, 2.2, 0.0], [-0.1, 0.3, 2.4]])
NAT, N = 10, 14
ATOMS = list(range(2, 2 + NAT))
RNG = np.random.default_rng(2026)
REF = RNG.normal(0, 0.25, (NAT, 3))
FRAMES = [REF + RNG.normal(0, 0.08, (NAT, 3)) for _ in range(4)]
AL = RNG.uniform(0.5, 2.0, NAT)
DI = RNG.uniform(0.0, 2.0, NAT)


def specs(pbc=True):
    return resolve([
        CVSpec("ro", "rmsd", ATOMS, pbc, {"type": "optimal", "reference": REF}),
        CVSpec("rw", "rmsd", ATOMS, pbc, {"type": "optimal", "reference": REF, "align": AL, "displace": DI}),
        CVSpec("rs", "rmsd", ATOMS, pbc, {"type": "simple", "reference": REF, "align": AL, "displace": DI,
                                         "squared": True}),
        *path_cv("p", ATOMS, lam=40.0, frames=FRAMES, pbc=pbc),
        *path_cv("q", ATOMS, lam=40.0, frames=FRAMES, align=[AL] * 4, displace=[DI] * 4, pbc=pbc)], n_atoms=N)


def configuration(seed):
    """A compact molecule (spans < half a box), randomly rotated and moved, each atom shifted by lattice vectors."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    x = rng.uniform(0, 2, (N, 3))
    x[2:2 + NAT] = (REF + rng.normal(0, 0.1, REF.shape)) @ q.T + rng.uniform(0, 2, 3)
    wrapped = x + rng.integers(-1, 2, (N, 3)) @ BOX
    return x, wrapped


def fd_grad(cvs, name, x, h, box, pbc=True):
    out = np.empty_like(x)
    for a in range(len(x)):
        for k in range(3):
            xp, xm = x.copy(), x.copy()
            xp[a, k] += h
            xm[a, k] -= h
            out[a, k] = (evaluate(cvs, xp, box, np.ones(N), pbc)[name] - evaluate(cvs, xm, box, np.ones(N), pbc)[name]) / (2 * h)
    return out


def test_values_gradients_and_whole_molecules():
    cvs = specs()
    model = torch.jit.script(CVSet(cvs, np.ones(N), True))
    box = torch.tensor(BOX)
    for seed in range(3):
        whole, wrapped = configuration(seed)
        x = torch.tensor(wrapped, requires_grad=True)
        s = model(x, box)
        ref = np.array(list(evaluate(cvs, wrapped, BOX, np.ones(N)).values()))
        ref_whole = np.array(list(evaluate(cvs, whole, BOX, np.ones(N)).values()))
        atol = 1e4 * EPS64 * max(1.0, np.abs(ref).max())
        np.testing.assert_allclose(s.detach().numpy(), ref, rtol=0, atol=atol)
        np.testing.assert_allclose(ref, ref_whole, rtol=0, atol=atol)   # chaining undoes the lattice shifts
        print(f"\n  seed {seed}: " + ", ".join(f"{c.name} {v:.5f}" for c, v in zip(cvs, ref))
              + f"; torch - numpy {np.abs(s.detach().numpy() - ref).max():.1e}")
        for ci, c in enumerate(cvs):
            g = torch.autograd.grad(s[ci], x, retain_graph=True)[0].numpy()
            f1, f2 = fd_grad(cvs, c.name, wrapped, 1e-4, BOX), fd_grad(cvs, c.name, wrapped, 5e-5, BOX)
            bound = 10 * np.abs(f1 - f2) + 1e3 * EPS64 * max(1.0, abs(ref[ci])) / 5e-5
            err = np.abs(g - f2)
            assert np.all(err <= bound), f"{c.name}: max |grad - fd| {err.max():.1e}"
            assert np.all(g[[0, 1, 12, 13]] == 0)           # atoms outside the CV get no force


def test_frozen_module_same_gradient():
    """openmm-torch runs every TorchForce module through torch.jit.freeze, which strips .detach() (s1.log). The frozen
    module must give the same values and gradients as the plain one (the first version of rmsd.py used .detach() and
    produced NaN forces on CUDA / wrong gradients on CPU once frozen)."""
    cvs = specs()
    plain = torch.jit.script(CVSet(cvs, np.ones(N), True))
    frozen = torch.jit.freeze(torch.jit.script(CVSet(cvs, np.ones(N), True)).eval())
    _, wrapped = configuration(4)
    box = torch.tensor(BOX)
    for i, c in enumerate(cvs):
        out = []
        for m in (plain, frozen):
            x = torch.tensor(wrapped, requires_grad=True)
            s = m(x, box)
            out.append((s.detach().numpy(), torch.autograd.grad(s[i], x)[0].numpy()))
        dv, dg = np.abs(out[0][0] - out[1][0]).max(), np.abs(out[0][1] - out[1][1]).max()
        assert np.all(np.isfinite(out[1][1])) and dv <= 1e4 * EPS64 and dg <= 1e4 * EPS64 * max(1.0, np.abs(out[0][1]).max()), \
            f"{c.name}: frozen differs (values {dv:.1e}, gradient {dg:.1e})"


def test_rigid_motion():
    cvs = specs(pbc=False)
    model = torch.jit.script(CVSet(cvs, np.ones(N), False))
    x, _ = configuration(7)
    q, _ = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))                          # a proper rotation
    y = x @ q.T + np.array([0.3, -1.2, 0.7])
    zero = torch.zeros(3, 3, dtype=torch.float64)
    # Evaluated as the runtime readout does (under no_grad, openmm_torchforce.py evaluate_cvs): outside no_grad, after
    # earlier grad calls, the equal-weight branch returns requires_grad=True (known limitation, contract §1.2).
    # Gradients are covered by test_alternating_grad_modes and the difference checks.
    with torch.no_grad():
        sa, sb = model(torch.tensor(x), zero), model(torch.tensor(y), zero)
    assert not sa.requires_grad and sa.grad_fn is None and not sb.requires_grad and sb.grad_fn is None
    a, b = sa.numpy(), sb.numpy()
    names = [c.name for c in cvs]
    rot_inv = [names.index(n) for n in ("ro", "rw", "ps", "pz", "qs", "qz")]
    np.testing.assert_allclose(a[rot_inv], b[rot_inv], rtol=0, atol=1e4 * EPS64)
    assert abs(a[names.index("rs")] - b[names.index("rs")]) > 1e-3   # SIMPLE does not remove rotations


def test_alternating_grad_modes():
    """grad -> no_grad -> grad calls on eager, scripted and frozen modules (contract §1.2 known limitation: the scripted
    equal-weight branch keeps requires_grad on plain calls after grad calls). Per CV (equal-weight rmsd ro and pathmsd
    ps/pz; unequal-weight controls rw, qs/qz; simple rs), every call must give the eager grad-call values and gradients
    within the floors of test_frozen_module_same_gradient; no_grad calls must return tensors without history.
    The absolute check against differences stays in test_values_gradients_and_whole_molecules."""
    cvs = specs()
    models = {"eager": CVSet(cvs, np.ones(N), True), "scripted": torch.jit.script(CVSet(cvs, np.ones(N), True)),
              "frozen": torch.jit.freeze(torch.jit.script(CVSet(cvs, np.ones(N), True)).eval())}
    _, wrapped = configuration(5)
    box = torch.tensor(BOX)

    def with_grad(m):
        x = torch.tensor(wrapped, requires_grad=True)
        s = m(x, box)
        g = [torch.autograd.grad(s[i], x, retain_graph=i < len(cvs) - 1)[0].numpy() for i in range(len(cvs))]
        return s.detach().numpy(), np.array(g)

    def without_grad(m):
        with torch.no_grad():
            s = m(torch.tensor(wrapped), box)
        assert not s.requires_grad and s.grad_fn is None
        return s.numpy(), None

    ref_v, ref_g = with_grad(models["eager"])
    worst_v = worst_g = 0.0
    for label, m in models.items():
        for call, (v, g) in enumerate((with_grad(m), without_grad(m), with_grad(m))):
            for i, c in enumerate(cvs):
                dv = abs(v[i] - ref_v[i])
                assert dv <= 1e4 * EPS64 * max(1.0, abs(ref_v[i])), f"{label} call {call} {c.name}: value {dv:.1e}"
                worst_v = max(worst_v, dv)
                if g is not None:
                    dg = np.abs(g[i] - ref_g[i]).max()
                    assert np.all(np.isfinite(g[i])) and dg <= 1e4 * EPS64 * max(1.0, np.abs(ref_g[i]).max()), \
                        f"{label} call {call} {c.name}: gradient {dg:.1e}"
                    worst_g = max(worst_g, dg)
    print(f"alternating grad modes: max |value - eager| {worst_v:.1e}, max |gradient - eager| {worst_g:.1e}")


def test_jacobi_vs_numpy():
    rng = np.random.default_rng(3)
    mats = [rng.normal(size=(4, 4)) for _ in range(200)]
    mats += [np.diag([1.0, 1.0 + 1e-9, 2.0, 2.0]) + 1e-12 * rng.normal(size=(4, 4)) for _ in range(20)]  # near-degenerate
    mats += [np.diag([3.0, 3.0, 3.0, -1.0]), np.zeros((4, 4))]                                           # exact degeneracy
    a = np.array([0.5 * (m + m.T) for m in mats])
    w, v = jacobi_eigh4(torch.tensor(a), JACOBI_SWEEPS)
    w, v = w.numpy(), v.numpy()
    scale = np.linalg.norm(a, axis=(1, 2)) + 1.0
    dw = np.abs(w - np.linalg.eigvalsh(a)).max(1) / scale
    res = np.linalg.norm(a @ v - v * w[:, None, :], axis=(1, 2)) / scale
    orth = np.linalg.norm(np.swapaxes(v, 1, 2) @ v - np.eye(4), axis=(1, 2))
    print(f"\n  {len(a)} matrices, {JACOBI_SWEEPS} sweeps: max |dw|/||a|| {dw.max():.1e}, residual {res.max():.1e}, "
          f"orthogonality {orth.max():.1e} (bound {1e3 * EPS64:.1e})")
    assert dw.max() <= 1e3 * EPS64 and res.max() <= 1e3 * EPS64 and orth.max() <= 1e3 * EPS64
    for k in range(1, JACOBI_SWEEPS + 1):        # how many sweeps the random matrices need (for the record)
        wk, vk = jacobi_eigh4(torch.tensor(a[:200]), k)
        r = (np.linalg.norm(a[:200] @ vk.numpy() - vk.numpy() * wk.numpy()[:, None, :], axis=(1, 2)) / scale[:200]).max()
        print(f"    sweeps {k}: residual {r:.1e}")


def test_perturbation_term_is_needed():
    """Negative control: with align != displace weights, freezing the rotation (the w' = w shortcut) gives a wrong
    gradient that the finite-difference check rejects; with the perturbation term it passes (first test)."""
    cvs = [c for c in specs() if c.name == "rw"]
    model = CVSet(cvs, np.ones(N), True)
    for blk in model.msd_blocks:
        blk.any_neq = False
    _, wrapped = configuration(0)
    x = torch.tensor(wrapped, requires_grad=True)
    g = torch.autograd.grad(model(x, torch.tensor(BOX))[0], x)[0].numpy()
    f1, f2 = fd_grad(cvs, "rw", wrapped, 1e-4, BOX), fd_grad(cvs, "rw", wrapped, 5e-5, BOX)
    bound = 10 * np.abs(f1 - f2) + 1e3 * EPS64 / 5e-5
    print(f"\n  frozen rotation with w' != w: max |grad - fd| {np.abs(g - f2).max():.1e} (bound {bound.max():.1e})")
    assert np.any(np.abs(g - f2) > 100 * bound)


def test_spec_and_pdb(tmp_path=None):
    from om_sampling.spec.pdb import read_frames, write_frames
    d = os.path.join(OUT, "rmsd_spec")
    os.makedirs(d, exist_ok=True)
    pdb = os.path.join(d, "path.pdb")
    rf = [np.round(f * 10, 3) / 10 for f in FRAMES]
    write_frames(pdb, ATOMS, rf, [np.round(AL, 2)] * 4, [np.round(DI, 2)] * 4)
    fr = read_frames(pdb)
    assert len(fr) == 4 and fr[0]["atoms"] == ATOMS
    np.testing.assert_allclose(fr[2]["xyz"], rf[2], rtol=0, atol=1e-12)
    s, z = path_cv("p", lam=40.0, reference_pdb=pdb)
    assert s.atoms == tuple(ATOMS) and len(s.parameters["frames"]) == 4 and z.units == "nm^2"
    again = config_from_dict({"cvs": [z.to_dict()]}).cvs[0]           # dumped config round trip (inline arrays win)
    assert again.parameters == z.parameters and again.atoms == z.atoms
    with pytest.raises(ValueError, match="type must be given"):
        CVSpec("r", "rmsd", ATOMS, parameters={"reference": REF})
    with pytest.raises(ValueError, match="shape"):
        CVSpec("r", "rmsd", ATOMS[:-1], parameters={"type": "optimal", "reference": REF})
    with pytest.raises(ValueError, match="single atoms"):
        CVSpec("r", "rmsd", [(1, 2)] + ATOMS[1:], parameters={"type": "optimal", "reference": REF})
    with pytest.raises(ValueError, match="lambda"):
        CVSpec("r", "pathmsd", ATOMS, parameters={"component": "s", "frames": FRAMES, "lambda": -1})
