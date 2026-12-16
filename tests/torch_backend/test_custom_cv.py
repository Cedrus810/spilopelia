"""custom CV (2026-12-16, TODOLIST 1215 H132): spec checks and the expression module. Values and forces against PLUMED
CUSTOM are in tests/plumed_driver/test_custom_plumed.py, CUDA Graphs in test_new_kinds_cuda.py.

Here: the TorchScript CVSet vs the numpy reference on random 4-atom configurations (all double: 1e4 * eps64 * |value|,
the G0 rule of test_cvset.py), autograd vs central finite differences of the reference (h 1e-6 nm; truncation ~h^2
|f'''| << 1e-6), Lepton export round trip (to_lepton re-parsed gives the same value bit for bit is not required:
1e4 * eps64), PLUMED's default VAR names, and the refusals (syntax, names, functions, arity, terminal structure)."""
import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps
FUNC = "exp(-x^2)*cos(y) + max(x,z) - step(y-1)*sqrt(abs(z)+0.1) + select(x-0.5, tanh(z), erf(z)) + 2**-y"


def _cvs(func=FUNC, var=None):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    p = {"args": ["d1", "a", "c"], "func": func}
    if var:
        p["var"] = var
    cvs = [CVSpec("d1", "distance", (0, 1), False), CVSpec("d2", "distance", (1, 2), False),
           CVSpec("a", "angle", (0, 1, 2), False),
           CVSpec("c", "combine", (), True, {"args": ["d1", "d2"], "coefficients": [1.0, -1.0]}),
           CVSpec("f", "custom", (), True, p)]
    return resolve(cvs, None, 4)


def test_values_and_forces_vs_reference():
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    cvs = _cvs()
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 4, False))
    rng = np.random.default_rng(11)
    worst_v, worst_f = 0.0, 0.0
    for _ in range(6):
        x = rng.normal(0, 0.4, (4, 3))
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.zeros(3, 3, dtype=torch.float64))
        ref = evaluate(cvs, x, None, [12.0] * 4, use_pbc=False)
        worst_v = max(worst_v, abs(float(s[4]) - ref["f"]) / max(1.0, abs(ref["f"])))
        g, = torch.autograd.grad(s[4], xt)
        fd = np.zeros_like(x)
        h = 1e-6
        for i in range(4):
            for k in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, k] += h
                xm[i, k] -= h
                fd[i, k] = (evaluate(cvs, xp, None, [12.0] * 4, False)["f"]
                            - evaluate(cvs, xm, None, [12.0] * 4, False)["f"]) / (2 * h)
        worst_f = max(worst_f, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  custom CV: |torch - numpy| rel {worst_v:.1e}; |autograd - FD| rel {worst_f:.1e}")
    assert worst_v <= 1e4 * EPS64
    assert worst_f <= 1e-6


def test_lepton_round_trip_and_default_var():
    from om_sampling.spec.expression import evaluate, to_lepton
    lep = to_lepton(FUNC, ["x", "y", "z"])
    assert "**" not in lep and " " not in lep
    for v in ([0.3, 1.2, -0.4], [0.9, 0.1, 0.7], [-1.1, 2.0, 0.05]):
        a, b = evaluate(FUNC, "xyz", v), evaluate(lep, "xyz", v)
        assert abs(a - b) <= 1e4 * EPS64 * max(1.0, abs(a))
    assert _cvs()[-1].parameters["var"] == ("x", "y", "z")
    assert evaluate("-x^2", "x", [3.0]) == -9.0 and evaluate("2^3^2", [], []) == 512.0   # Lepton precedence


@pytest.mark.parametrize("func,var,match", [
    ("x +", None, "custom func"), ("x + w", None, "unknown name"), ("floor(x)", None, "unsupported function"),
    ("atan2(x)", None, "takes 2"), ("x if y else z", None, "unsupported syntax"), ("x < y", None, "unsupported"),
    ("x", ["x", "y"], "2 names for 3"), ("x", ["x", "pi", "z"], "not constants"), ("x", ["x", "x", "z"], "distinct"),
])
def test_refused(func, var, match):
    with pytest.raises(ValueError, match=match):
        _cvs(func, var)


def test_structure_refused():
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    base = [CVSpec("d1", "distance", (0, 1), False),
            CVSpec("f", "custom", (), True, {"args": ["d1"], "func": "x^2"})]
    with pytest.raises(ValueError, match="terminal"):
        resolve(base + [CVSpec("g", "custom", (), True, {"args": ["f"], "func": "x"})], None, 2)
    with pytest.raises(ValueError, match="terminal"):
        resolve(base + [CVSpec("c", "combine", (), True, {"args": ["f"]})], None, 2)
    with pytest.raises(ValueError, match="not CVs"):
        resolve([CVSpec("f", "custom", (), True, {"args": ["zz"], "func": "x"})], None, 2)
    with pytest.raises(ValueError, match="more than 4"):
        CVSpec("f", "custom", (), True, {"args": ["a", "b", "c", "d", "e"], "func": "x"})
