"""custom CV (2026-12-16, TODOLIST 1215 H132): spec checks and the expression module. Values and forces against PLUMED
CUSTOM are in tests/plumed_driver/test_custom_plumed.py, CUDA Graphs in test_new_kinds_cuda.py.

Here: the TorchScript CVSet vs the numpy reference on random 4-atom configurations (all double: 1e4 * eps64 * |value|,
the G0 rule of test_cvset.py), autograd vs central finite differences of the reference (h 1e-6 nm; truncation ~h^2
|f'''| << 1e-6), Lepton export round trip (to_lepton re-parsed gives the same value bit for bit is not required:
1e4 * eps64), PLUMED's default VAR names, and the refusals (syntax, names, functions, arity, terminal structure).
select (2026-12-23): a branch that is not selected and has no finite value or derivative there leaves the value, the
gradient and the bias force alone; a domain error of the selected branch stays NaN."""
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


SELECT_CASES = [                                     # (func, x): the branch not selected is NaN / inf in value or slope
    ("select(step(x), x, sqrt(-x))", 1.0), ("select(step(x), x, sqrt((x-1)^2))", 1.0),
    ("select(step(x), sqrt(x), x^2)", -1.5), ("select(step(-x), sqrt(-x), x^2)", 1.5),
    ("select(step(x-1), log(x-1), 3*x)", 0.4), ("select(x, x^2, recip(x-2))", 2.0),
    ("select(step(x), x^3, acos(x) + asin(x)*(-x)^0.5/(x-2))", 2.0), ("select(step(x), sin(x), atan2(x-1, x-1))", 1.0),
    ("select(step(x), select(step(x-3), log(x-3), x^2), sqrt(-x))", 1.2),            # nested in the selected branch
    ("select(step(x), 2*x, select(step(x+1), sqrt(-x), log(-x)))", 0.7),             # nested in the other branch
    ("sqrt(x)*select(step(x), x, sqrt(-x)) + select(step(-x), log(-x), x)", 1.3),    # operators outside / after select
    ("select(select(step(x), 0, sqrt(-x)), log(-x), x^2)", 1.1),                     # select in the condition
]


def _block(func, mode):
    from om_sampling.backends.torch.custom_cv import CustomBlock
    m = CustomBlock(func, ["x"], [0], 0).eval()
    if mode != "eager":
        m = torch.jit.script(m)
    return torch.jit.freeze(m) if mode == "frozen" else m


@pytest.mark.parametrize("mode", ["eager", "script", "frozen"])
def test_select_ignores_other_branch(mode):
    from om_sampling.spec.expression import evaluate
    h = 1e-6
    for func, x0 in SELECT_CASES:
        block = _block(func, mode)
        fd = (evaluate(func, "x", [x0 + h]) - evaluate(func, "x", [x0 - h])) / (2 * h)
        for _ in range(3):                                # the profiling executor specialises on the first calls
            x = torch.tensor([x0], dtype=torch.float64, requires_grad=True)
            v = block(x)
            g, = torch.autograd.grad(v.sum(), x)
            ref = evaluate(func, "x", [x0])
            assert abs(float(v) - ref) <= 1e4 * EPS64 * max(1.0, abs(ref)), (func, float(v), ref)
            assert abs(float(g) - fd) <= 1e-6 * max(1.0, abs(fd)), (func, float(g), fd)
    # the selected branch keeps its own domain error
    x = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    v = _block("select(step(x), sqrt(-x), x)", mode)(x)
    assert torch.isnan(v).all() and torch.isnan(torch.autograd.grad(v.sum(), x)[0]).all()


@pytest.mark.parametrize("func", [SELECT_CASES[0][0], SELECT_CASES[1][0]])
def test_select_bias_force(func):
    """Harmonic bias on the custom CV through the TorchForce (Reference platform): f = d1 = 1 nm, so the force on
    atoms 0 / 1 is -kappa (1 - at) along the bond."""
    import openmm as mm
    import openmm.unit as u
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec.bias import BiasSpec
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec("d1", "distance", (0, 1), False), CVSpec("f", "custom", (), True, {"args": ["d1"], "func": func})]
    s = mm.System()
    for _ in range(2):
        s.addParticle(12.0)
    pa = PathABias(cvs, [BiasSpec("h", "harmonic", ("f",), {"kappa": 50.0, "at": 0.8})], s, None, cuda_graphs=False,
                   readout_device="cpu")
    assert pa.force_index is not None
    c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    c.setPositions(np.array([[0.0, 0, 0], [1.0, 0, 0]]) * u.nanometer)
    st = c.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    f = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    want = np.array([[10.0, 0, 0], [-10.0, 0, 0]])
    print(f"  {func}: E {e:.12f}, F {f[:, 0]}")
    assert abs(e - 1.0) <= 1e4 * EPS64 and np.abs(f - want).max() <= 1e4 * EPS64 * 10.0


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
