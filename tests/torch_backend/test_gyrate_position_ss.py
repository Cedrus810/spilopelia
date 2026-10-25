"""gyrate / position / alpharmsd / antibetarmsd through CVSet (docs/cv_gyrate_position_secondary.md): values vs
the independent numpy reference, TorchScript, float32 noise, and autograd vs central finite differences. The
gradient check normalises per CV (the CVs span very different scales)."""

import pytest

import numpy as np
import torch

import protein_case
from conftest import EPS64

pytestmark = [pytest.mark.cpu]

def _torch_frames(protein, frames, dtype=torch.float64):
    box = torch.tensor(protein.box, dtype=dtype)
    return [torch.tensor(f, dtype=dtype) for f in frames], box


def test_values_vs_numpy_reference(protein):
    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.cv.reference import evaluate

    cvs = protein_case.resolved(protein)
    setmod = CVSet(cvs, protein.masses, True)
    scripted = torch.jit.script(setmod)
    frames, box = _torch_frames(protein, protein.frames)
    worst = 0.0
    for f in frames:
        ref = np.array(list(evaluate(cvs, f.numpy(), protein.box, protein.masses).values()))
        for mod in (setmod, scripted):
            got = mod(f, box).detach().numpy()
            worst = max(worst, np.abs(got - ref).max() / max(1.0, np.abs(ref).max()))
    print(f"  eager+scripted vs numpy, worst relative {worst:.2e}")
    assert worst <= 50 * EPS64


def test_float32_noise(protein):
    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.cv.reference import evaluate

    cvs = protein_case.resolved(protein)
    setmod = CVSet(cvs, protein.masses, True)
    frames, box = _torch_frames(protein, protein.frames[-1:], dtype=torch.float32)
    f = frames[0]
    ref = np.array(list(evaluate(cvs, f.numpy().astype(np.float64), protein.box, protein.masses).values()))
    got = setmod(f, box).detach().numpy()
    # measured 2.1e-8 on this battery (2026-10-25); mixed platforms carry float32 input rounding on top
    print(f"  float32 vs numpy float64: max |diff| {np.abs(got - ref).max():.2e}")
    assert np.abs(got - ref).max() <= 1e-6


def test_autograd_vs_finite_differences(protein):
    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.cv.reference import evaluate

    cvs = protein_case.resolved(protein)
    setmod = CVSet(cvs, protein.masses, True)
    box64 = torch.tensor(protein.box, dtype=torch.float64)
    pos = protein.frames[1]
    jac = torch.autograd.functional.jacobian(lambda t: setmod(t, box64),
                                              torch.tensor(pos, dtype=torch.float64)).numpy()
    h = 1e-6
    worst = np.zeros(len(cvs))
    for i in range(0, protein.n_atoms, 5):
        for c in range(3):
            pp, pm = pos.copy(), pos.copy()
            pp[i, c] += h
            pm[i, c] -= h
            fd = np.array([(evaluate([cv], pp, protein.box, protein.masses)[cv.name]
                            - evaluate([cv], pm, protein.box, protein.masses)[cv.name]) / (2 * h)
                           for cv in cvs])
            scale = np.maximum(np.abs(fd), 1e-6)
            worst = np.maximum(worst, np.abs(fd - jac[:, i, c]) / scale)
    for cv, w in zip(cvs, worst):
        print(f"  {cv.name:4s} {cv.kind:13s} worst relative FD mismatch {w:.2e}")
    assert worst.max() <= 1e-5


def test_position_pbc_minimum_image_against_origin(protein):
    """PLUMED POSITION: pbc=True minimum-images the point against the origin, so shifting an atom by a box
    vector leaves the CV unchanged; with pbc=False it changes by the box component."""
    from om_sampling.cv.reference import evaluate
    from om_sampling.spec import CVSpec

    f = protein.frames[0]
    shifted = f.copy()
    shifted[3] += protein.box[0]
    pbc_on = resolve_one(CVSpec("px", "position", (3,), True, {"component": "x"}), protein)
    pbc_off = resolve_one(CVSpec("qx", "position", (3,), False, {"component": "x"}), protein)
    a = evaluate([pbc_on], shifted, protein.box, protein.masses)["px"]
    b = evaluate([pbc_on], f, protein.box, protein.masses)["px"]
    assert abs(a - b) <= 1e-12
    c = evaluate([pbc_off], shifted, protein.box, protein.masses)["qx"]
    d = evaluate([pbc_off], f, protein.box, protein.masses)["qx"]
    assert abs((c - d) - protein.box[0, 0]) <= 1e-12


def resolve_one(cv, protein):
    from om_sampling.cv.selection import resolve_cv
    return resolve_cv(cv, protein.topology, protein.n_atoms)


def test_ss_cvset_mixed_with_geometric(protein):
    """The new kinds coexist with distance/torsion/combine in one module (shared points, shared gathered atoms)."""
    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.cv import resolve
    from om_sampling.cv.reference import evaluate
    from om_sampling.spec import CVSpec

    specs = [
        CVSpec("d", "distance", (0, 40), True, {}),
        CVSpec("rg", "gyrate", tuple(range(2, 30)), True, {}),
        *protein_case.cvs()[2:5],
        CVSpec("c", "combine", (), True, {"args": ("d", "py"), "coefficients": (1.0, -0.5)}),
    ]
    cvs = resolve(specs, protein.topology, protein.n_atoms)
    setmod = CVSet(cvs, protein.masses, True)
    scripted = torch.jit.script(setmod)
    frames, box = _torch_frames(protein, protein.frames[:2])
    for f in frames:
        ref = np.array(list(evaluate(cvs, f.numpy(), protein.box, protein.masses).values()))
        got = scripted(f, box).detach().numpy()
        assert np.abs(got - ref).max() <= 50 * EPS64 * max(1.0, np.abs(ref).max())
