"""model CV (2026-12-15, TODOLIST 1215 H2): a frozen TorchScript model of other CVs.

Values: TorchScript CVSet (CPU, float64 positions) vs the numpy reference (cv.reference.model_value runs the same
module on the host) and vs the model applied by hand to the reference argument values. With dtype float64 the chain
is all double: tolerance 1e4 * eps64 * |value| (the G0 rule of test_cvset.py). Forces: autograd through the model vs
central finite differences of the reference value (h 1e-6 nm, double; truncation ~h^2 |f'''| << 1e-6). Structure:
nested models and a combine of a model are refused; an api run on the analytic harmonic model with a harmonic bias on
a model CV writes finite colvar rows whose model column equals the model of the recorded argument.
"""
import json

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.cpu]
EPS64 = np.finfo(np.float64).eps


class _Mlp(torch.nn.Module):
    def __init__(self, n, dtype):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.w1 = torch.nn.Parameter(torch.randn(n, 8, generator=g, dtype=dtype))
        self.b1 = torch.nn.Parameter(torch.randn(8, generator=g, dtype=dtype))
        self.w2 = torch.nn.Parameter(torch.randn(8, 2, generator=g, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x @ self.w1 + self.b1) @ self.w2


def _save(tmp_path, n, dtype=torch.float64, name="m.pt"):
    path = str(tmp_path / name)
    torch.jit.save(torch.jit.script(_Mlp(n, dtype)), path)
    return path


def _cvs(path, dtype="float64", output=1):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    cvs = [CVSpec("d1", "distance", (0, 1), False), CVSpec("d2", "distance", (1, 2), False),
           CVSpec("a", "angle", (0, 1, 2), False),
           CVSpec("c", "combine", (), True, {"args": ["d1", "d2"], "coefficients": [1.0, -1.0]}),
           CVSpec("m", "model", (), True, {"args": ["d1", "a", "c"], "file": path, "output": output, "dtype": dtype})]
    return resolve(cvs, None, 4)


def test_values_and_forces_vs_reference(tmp_path):
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    path = _save(tmp_path, 3)
    cvs = _cvs(path)
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 4, False))
    rng = np.random.default_rng(5)
    model = torch.jit.load(path)
    worst_v, worst_f = 0.0, 0.0
    for _ in range(5):
        x = rng.normal(0, 0.3, (4, 3))
        xt = torch.tensor(x, requires_grad=True)
        s = cvset(xt, torch.zeros(3, 3, dtype=torch.float64))
        ref = evaluate(cvs, x, None, [12.0] * 4, use_pbc=False)
        by_hand = float(model(torch.tensor([ref["d1"], ref["a"], ref["c"]], dtype=torch.float64)).reshape(-1)[1])
        assert abs(ref["m"] - by_hand) == 0.0
        worst_v = max(worst_v, abs(float(s[4]) - ref["m"]) / max(1.0, abs(ref["m"])))
        g, = torch.autograd.grad(s[4], xt)
        fd = np.zeros_like(x)
        h = 1e-6
        for i in range(4):
            for k in range(3):
                xp, xm = x.copy(), x.copy()
                xp[i, k] += h
                xm[i, k] -= h
                fd[i, k] = (evaluate(cvs, xp, None, [12.0] * 4, False)["m"]
                            - evaluate(cvs, xm, None, [12.0] * 4, False)["m"]) / (2 * h)
        worst_f = max(worst_f, float(np.abs(g.numpy() - fd).max()) / max(1.0, float(np.abs(fd).max())))
    print(f"  model CV: |torch - numpy| rel {worst_v:.1e}; |autograd - FD| rel {worst_f:.1e}")
    assert worst_v <= 1e4 * EPS64
    assert worst_f <= 1e-6


def test_float32_model(tmp_path):
    from om_sampling.backends.torch import CVSet
    from om_sampling.cv.reference import evaluate
    path = _save(tmp_path, 3, torch.float32, "m32.pt")
    cvs = _cvs(path, "float32", 0)
    cvset = torch.jit.script(CVSet(cvs, [12.0] * 4, False))
    x = np.random.default_rng(7).normal(0, 0.3, (4, 3))
    s = cvset(torch.tensor(x), torch.zeros(3, 3, dtype=torch.float64))
    ref = evaluate(cvs, x, None, [12.0] * 4, False)
    assert s.dtype == torch.float64
    assert abs(float(s[4]) - ref["m"]) <= 1e3 * np.finfo(np.float32).eps * max(1.0, abs(ref["m"]))


def test_structure_refused(tmp_path):
    from om_sampling.cv import resolve
    from om_sampling.spec.cv import CVSpec
    path = _save(tmp_path, 1)
    base = [CVSpec("d1", "distance", (0, 1), False),
            CVSpec("m", "model", (), True, {"args": ["d1"], "file": path})]
    with pytest.raises(ValueError, match="are models"):
        resolve(base + [CVSpec("m2", "model", (), True, {"args": ["m"], "file": path})], None, 2)
    with pytest.raises(ValueError, match="model CVs"):
        resolve(base + [CVSpec("c", "combine", (), True, {"args": ["m"]})], None, 2)
    with pytest.raises(ValueError, match="not CVs"):
        resolve([CVSpec("m", "model", (), True, {"args": ["zz"], "file": path})], None, 2)
    with pytest.raises(ValueError, match="file"):
        CVSpec("m", "model", (), True, {"args": ["d1"]})
    with pytest.raises(ValueError, match="dtype"):
        CVSpec("m", "model", (), True, {"args": ["d1"], "file": path, "dtype": "half"})


class _Lin(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x + torch.sin(x)


def test_api_run_with_model_cv(tmp_path):
    from om_sampling.runtime.api import Job
    from om_sampling.spec import config_from_dict
    path = str(tmp_path / "lin.pt")
    torch.jit.save(torch.jit.script(_Lin()), path)
    raw = {"system": {"loader": "analytic", "model": "harmonic", "positions": [[0.05, 0.0, 0.0]]},
           "cvs": [{"name": "x", "kind": "position", "atoms": [0], "component": "x", "pbc": False},
                   {"name": "m", "kind": "model", "args": ["x"], "file": path, "dtype": "float64"}],
           "biases": [{"name": "us", "kind": "harmonic", "cvs": ["m"], "kappa": 10.0, "at": 0.2}],
           "run": {"steps": 200, "segment_steps": 10, "checkpoint_every": 5, "platform": "Reference",
                   "temperature_K": 300.0, "friction_per_ps": 10.0, "timestep_ps": 0.002, "seed": 20261215}}
    d = tmp_path / "run"
    Job.from_config(config_from_dict(raw), outdir=str(d)).run()
    lines = open(d / "colvar.dat").read().splitlines()
    f = lines[0].split()[2:]
    rows = np.array([[float(v) for v in l.split()] for l in lines[1:]])
    x, m = rows[:, f.index("x")], rows[:, f.index("m")]
    assert len(rows) == 21 and np.all(np.isfinite(m))
    assert np.abs(m - (2 * x + np.sin(x))).max() < 1e-9
    assert json.load(open(d / "identity.json"))["cvs"]["m"]["kind"] == "model"
