"""S0 diagnosis of two failures in tests_candidates.log (CPU only, no fix applied).

B  test_hotpaths::test_uncut_pairs_values_and_forces[float64-shared]: |autograd . u - FD| = 3.9e-8 > 1e-8.
   Is it the central-difference truncation (error ~ h^2) or a gradient change by the candidate (before vs after)?
C  test_rmsd::test_rigid_motion: output requires grad although no input does. Fresh process, fixed call orders.

    PYTHONPATH=src:tests python experiments/2026-11-01_perf_S0/diag_failures.py
"""
import importlib.util
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests", "torch_backend"), os.path.join(ROOT, "tests")]

from om_sampling.backends.torch import CVSet
from om_sampling.cv import resolve
from om_sampling.cv.reference import evaluate
from om_sampling.spec import CVSpec


def part_b():
    spec = importlib.util.spec_from_file_location("om_sampling.backends.torch.perf_before",
                                                  os.path.join(ROOT, "experiments", "2026-11-01_perf_repair",
                                                               "cvset_before.py"))
    before = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = before
    spec.loader.exec_module(before)
    BOX = np.array([[2., 0., 0.], [.2, 2.2, 0.], [-.1, .3, 2.4]])
    X = np.array([[2.21, .18, .33], [2.35, .27, .41], [.67, -.44, .53], [.86, .82, .64]])
    MASS = np.array([12., 16., 14., 1.])
    specs = [CVSpec("a", "coordination", ((0, 1), (2, 3)), parameters={"r0": .4}),
             CVSpec("b", "contacts", ((0, 2), (1, 3)), parameters={"r0": .6, "weights": [-1., 2.]})]
    cvs = resolve(specs, n_atoms=4)
    u = np.random.default_rng(8).normal(size=X.shape)
    grads = {}
    for label, cls in (("after", CVSet), ("before", before.CVSet)):
        model = torch.jit.freeze(torch.jit.script(cls(cvs, MASS, True)).eval())
        x = torch.tensor(X, requires_grad=True)
        g, = torch.autograd.grad(model(x, torch.tensor(BOX)).sum(), x)
        grads[label] = g.numpy()
    print(f"B before vs after: max |dgrad| = {np.abs(grads['after'] - grads['before']).max():.3e}")
    da = (grads["after"] * u).sum()
    e = lambda y: sum(evaluate(cvs, y, BOX, MASS).values())
    for h in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6):
        fd = (e(X + h * u) - e(X - h * u)) / (2 * h)
        print(f"B h={h:.0e}: autograd.u - FD = {da - fd:+.3e}   (/h^2 = {(da - fd) / h**2:+.3e})")
    # 5-point stencil removes the h^2 term: if autograd is right, this residual drops to ~h^4 / roundoff
    for h in (1e-3, 3e-4, 1e-4):
        fd4 = (-e(X + 2*h*u) + 8*e(X + h*u) - 8*e(X - h*u) + e(X - 2*h*u)) / (12 * h)
        print(f"B 5-point h={h:.0e}: autograd.u - FD4 = {da - fd4:+.3e}")


def part_c():
    from test_rmsd import N, configuration, specs
    cvs = specs(pbc=False)
    names = [c.name for c in cvs]
    zero = torch.zeros(3, 3, dtype=torch.float64)
    x, _ = configuration(7)

    def rg(model, grad_input):
        t = torch.tensor(x, requires_grad=grad_input)
        return model(t, zero).requires_grad

    print("C names:", names)
    m = torch.jit.script(CVSet(cvs, np.ones(N), False))
    print("C fresh model, plain inputs, 3 calls:", [rg(m, False) for _ in range(3)])
    m = torch.jit.script(CVSet(cvs, np.ones(N), False))
    print("C fresh model, grad x 3 then plain x 3:", [rg(m, True) for _ in range(3)] + [rg(m, False) for _ in range(3)])
    # which CV kind leaks: one CV per model, after grad calls
    for c in cvs:
        sub = [c]
        mm = torch.jit.script(CVSet(sub, np.ones(N), False))
        seq = [rg(mm, True) for _ in range(3)] + [rg(mm, False) for _ in range(3)]
        print(f"C single CV {c.name} ({c.kind}, {c.parameters.get('type', '')}): grad x3 then plain x3 -> {seq}")
    # torch.no_grad around the plain call (what the runtime readout does?)
    m = torch.jit.script(CVSet(cvs, np.ones(N), False))
    [rg(m, True) for _ in range(3)]
    with torch.no_grad():
        print("C after grad calls, plain call under torch.no_grad:", m(torch.tensor(x), zero).requires_grad)
    # executor: profiling off
    torch._C._jit_set_profiling_executor(False)
    m = torch.jit.script(CVSet(cvs, np.ones(N), False))
    print("C profiling executor OFF, grad x3 then plain x3:",
          [rg(m, True) for _ in range(3)] + [rg(m, False) for _ in range(3)])


if __name__ == "__main__":
    pass
    part_c()
