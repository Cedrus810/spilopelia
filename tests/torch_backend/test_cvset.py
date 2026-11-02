"""Torch backend (TorchScript, CPU float64) vs the numpy reference semantics, and PBC image invariance.

Tolerance (double, no float32 involved): floor 1e4 * eps64 * max|Q| per quantity, the G0 / path A double rule. A real
defect (wrong atom, sign, period, chain rule, missing minimum image) is O(|Q|), >= 1e10 x above it.
"""

import pytest

import numpy as np
import torch

from conftest import EPS64

pytestmark = [pytest.mark.cpu]

def _model(ala2):
    from om_sampling.backends.torch import BiasModel, BiasSet, CVSet
    cvset = torch.jit.script(CVSet(ala2.cvs, ala2.masses, True))
    biasset = BiasSet(ala2.biases, ala2.cvs)
    model = torch.jit.script(BiasModel(CVSet(ala2.cvs, ala2.masses, True), biasset))
    params = torch.tensor([b.global_parameters()[g] for b in ala2.biases for g in b.global_parameters()],
                          dtype=torch.float64)
    assert list(biasset.param_names) == [g for b in ala2.biases for g in b.global_parameters()]
    return cvset, model, params


def test_values_and_energy_vs_numpy(ala2):
    from om_sampling.bias.reference import energy
    from om_sampling.cv.reference import evaluate
    cvset, model, params = _model(ala2)
    box = torch.tensor(ala2.box)
    periods = {c.name: c.period for c in ala2.cvs}
    S_t, S_n, E_t, E_n = [], [], [], []
    for f in ala2.frames:
        x = torch.tensor(f)
        S_t.append(cvset(x, box).numpy())
        ref = evaluate(ala2.cvs, f, ala2.box, ala2.masses)
        S_n.append(list(ref.values()))
        E_t.append(float(model(x, box, params)))
        E_n.append(energy(ala2.biases, ref, periods))
    S_t, S_n, E_t, E_n = map(np.array, (S_t, S_n, E_t, E_n))
    for i, c in enumerate(ala2.cvs):
        tol = 1e4 * EPS64 * np.abs(S_n[:, i]).max()
        d = np.abs(S_t[:, i] - S_n[:, i]).max()
        print(f"  {c.name:7s} [{S_n[:, i].min():+.4f}, {S_n[:, i].max():+.4f}] {c.units:3s}  |torch-numpy| {d:.1e}  tol {tol:.1e}")
        assert d <= tol, c.name
    tolE = 1e4 * EPS64 * np.abs(E_n).max()
    dE = np.abs(E_t - E_n).max()
    print(f"  bias energy [{E_n.min():.3f}, {E_n.max():.3f}] kJ/mol  |torch-numpy| {dE:.1e}  tol {tolE:.1e}")
    assert dE <= tolE
    # every wall is active on some frames and inactive on others (otherwise the test would not exercise the switch)
    slot = {c.name: i for i, c in enumerate(ala2.cvs)}
    for b in ala2.biases:
        if b.kind != "harmonic":
            s = S_n[:, slot[b.cvs[0]]] - b.parameters["at"][0]
            act = (s + b.parameters["offset"][0] > 0) if b.kind == "upper_wall" else (s - b.parameters["offset"][0] < 0)
            print(f"  wall {b.name}: active on {act.sum()}/{len(act)} frames")
            assert 0 < act.sum() < len(act)


def test_image_invariance(ala2):
    """Shift whole molecules (peptide, each water used by a CV) by random lattice vectors: every CV must be unchanged.
    This is what the CUDA platform does to TorchForce inputs (smoke 4)."""
    cvset, _, _ = _model(ala2)
    box = torch.tensor(ala2.box)
    rng = np.random.default_rng(7)
    mols = [list(range(22))] + [[o, o + 1, o + 2] for o in sorted({1408, *ala2.water_group})]
    worst = np.zeros(len(ala2.cvs))
    for f in ala2.frames:
        g = f.copy()
        for m in mols:
            g[m] += rng.integers(-1, 2, size=3) @ ala2.box
        a, b = cvset(torch.tensor(f), box).numpy(), cvset(torch.tensor(g), box).numpy()
        worst = np.maximum(worst, np.abs(a - b))
    scale = np.abs(ala2.cv_values).max(0)
    for i, c in enumerate(ala2.cvs):
        tol = 1e4 * EPS64 * scale[i]
        print(f"  {c.name:7s} max change under lattice shifts {worst[i]:.1e}  tol {tol:.1e}")
        assert worst[i] <= tol, c.name


def test_group_extent_precondition(ala2):
    """Group unwrapping relative to the first atom is exact only if every group spans < half a box (spec.cv docstring);
    check it holds on the test frames so that the comparisons above are meaningful."""
    from om_sampling.cv.reference import mic
    for c in ala2.cvs:
        if c.kind == "combine":
            continue
        for e in c.atoms:
            if isinstance(e, tuple):
                ext = max(np.abs(mic(f[list(e)] - f[e[0]], ala2.box)).max() for f in ala2.frames)
                print(f"  {c.name}: group {e} max |offset from first atom| {ext:.3f} nm (half box {ala2.box[0, 0] / 2:.3f})")
                assert ext < ala2.box[0, 0] / 2
