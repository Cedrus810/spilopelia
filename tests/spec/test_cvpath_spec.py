"""kind cvpath (docs/design_ptp1b_base.md §2, B2; PLUMED FUNCPATHGENERAL): spec validation, the numpy reference
(cv.selection.cvpath_value) vs the formula written out with plain loops and no D_min shift, its gradient vs central
differences, a periodic argument, and the Torch CVSet (CPU, float64) vs the reference. CPU only."""
import math

import numpy as np
import pytest

pytestmark = [pytest.mark.cpu]
FR = [[0.10, -2.8], [0.25, -3.05], [0.40, 2.9], [0.55, 2.6]]   # frames in (a, t): t crosses +-pi between frames 2 and 3


def _cvs(extra):
    return [{"name": "a", "kind": "distance", "atoms": [0, 1], "pbc": False},
            {"name": "t", "kind": "torsion", "atoms": [0, 1, 2, 3], "pbc": False}] + extra


@pytest.mark.parametrize("cv, msg", [
    ({"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": [[0, 1]], "lambda": 5}, ">= 2 frames"),
    ({"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": [[0, 1], [1]], "lambda": 5}, "one value per argument"),
    ({"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": FR, "lambda": 0}, "lambda must be finite > 0"),
    ({"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": FR, "lambda": 5, "component": "q"}, "'s' or 'z'"),
    ({"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": FR, "lambda": 5, "coefficients": [1]}, "one entry"),
    ({"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": FR, "lambda": 5, "neigh": 3}, "unknown"),
])
def test_spec_errors(cv, msg):
    from om_sampling.spec import config_from_dict
    with pytest.raises(ValueError, match=msg):
        config_from_dict({"cvs": _cvs([cv])})


def _plain(x, frames, coef, per, lam, comp):
    """FUNCPATHGENERAL written out (PLUMED's single-shift wrap, no D_min shift)."""
    Ds = []
    for f in frames:
        D = 0.0
        for j, (xj, fj) in enumerate(zip(x, f)):
            d = xj - fj
            if per[j] > 0:
                if d > per[j] / 2:
                    d -= per[j]
                if d < -per[j] / 2:
                    d += per[j]
            D += (coef[j] * d) ** 2
        Ds.append(D)
    e = [math.exp(-lam * D) for D in Ds]
    if comp == "s":
        return sum((i + 1) * w for i, w in enumerate(e)) / sum(e)
    return -math.log(sum(e)) / lam


@pytest.mark.parametrize("comp", ["s", "z"])
def test_reference_value_and_gradient(comp):
    from om_sampling.cv.selection import cvpath_value
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict({"cvs": _cvs([{"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": FR,
                                          "lambda": 8.0, "component": comp, "coefficients": [3.0, 0.7]}])})
    c = cfg.cvs[-1]
    per = [0.0, 2 * math.pi]
    rng = np.random.default_rng(5)
    worst_v = worst_g = 0.0
    for _ in range(40):
        x = np.array([rng.uniform(0.0, 0.7), rng.uniform(-math.pi, math.pi)])
        v, g = cvpath_value(c, x, per)
        ref = _plain(x, FR, [3.0, 0.7], per, 8.0, comp)
        worst_v = max(worst_v, abs(v - ref) / max(1.0, abs(ref)))
        h = 1e-6
        for j in range(2):
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            fd = (cvpath_value(c, xp, per)[0] - cvpath_value(c, xm, per)[0]) / (2 * h)
            worst_g = max(worst_g, abs(fd - g[j]) / max(1.0, abs(g[j])))
    print(f"  {comp}: max rel |v - plain| {worst_v:.1e}, max rel |grad - FD| {worst_g:.1e}")
    assert worst_v <= 1e-12          # D_min shift and summation order only
    assert worst_g <= 1e-6           # central difference, h = 1e-6: truncation ~ h^2 |v'''| + rounding eps / h ~ 1e-10


def test_far_from_path_z_finite():
    """Far from every frame the unshifted sum underflows (PLUMED would floor the partition); the D_min form stays
    finite: z ~ D_min."""
    from om_sampling.cv.selection import cvpath_value
    from om_sampling.spec import config_from_dict
    cfg = config_from_dict({"cvs": _cvs([{"name": "p", "kind": "cvpath", "args": ["a", "t"], "frames": FR,
                                          "lambda": 500.0, "component": "z"}])})
    v, g = cvpath_value(cfg.cvs[-1], [5.0, 0.0], [0.0, 2 * math.pi])
    assert math.isfinite(v) and np.all(np.isfinite(g)) and abs(v - (5.0 - 0.55) ** 2 - (0.0 - 2.6) ** 2) < 1e-6


def test_torch_cvset_vs_reference():
    import torch
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve
    from om_sampling.spec import config_from_dict
    cvs = _cvs([{"name": "ps", "kind": "cvpath", "args": ["a", "t"], "frames": FR, "lambda": 8.0},
                {"name": "pz", "kind": "cvpath", "args": ["a", "t"], "frames": FR, "lambda": 8.0, "component": "z"},
                {"name": "c", "kind": "combine", "args": ["ps", "a"], "coefficients": [1.0, 2.0], "powers": [2, 1]},
                {"name": "pc", "kind": "cvpath", "args": ["c", "pz"], "frames": [[0.0, 0.0], [1.0, 0.2], [4.0, 0.5]],
                 "lambda": 2.0}])
    rc = resolve(config_from_dict({"cvs": cvs}).cvs, None, 4)
    cs = torch.jit.script(CVSet(rc, [1.0] * 4, False))
    rng = np.random.default_rng(9)
    worst = 0.0
    for _ in range(10):
        x = np.array([[0, 0, 0], [0.3, 0, 0], [0.35, 0.2, 0], [0.4, 0.25, 0.1]]) + rng.normal(0, 0.05, (4, 3))
        ref = evaluate(rc, x, None, np.ones(4), use_pbc=False)
        got = cs(torch.tensor(x, dtype=torch.float64), torch.zeros((3, 3), dtype=torch.float64)).numpy()
        worst = max(worst, max(abs(got[i] - ref[c.name]) / max(1.0, abs(ref[c.name])) for i, c in enumerate(rc)))
    print(f"  CVSet vs numpy (a cvpath of a combine of a cvpath): max rel diff {worst:.1e}")
    assert worst <= 1e-12
    # gradients exist and are finite through the nested paths
    xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    cs(xt, torch.zeros((3, 3), dtype=torch.float64))[-1].backward()
    assert torch.isfinite(xt.grad).all() and xt.grad.abs().sum() > 0
