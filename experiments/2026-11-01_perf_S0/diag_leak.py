"""S0 C: where does the plain-call output of a scripted equal-weight RMSD get its autograd history, and is the
grad-mode gradient still the frozen-rotation one? (CPU float64; tests/torch_backend/test_rmsd.py fixtures)."""
import os, sys
import numpy as np
import torch
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests", "torch_backend"), os.path.join(ROOT, "tests")]
from test_rmsd import N, configuration, specs
from om_sampling.backends.torch import CVSet

cv = [c for c in specs(pbc=False) if c.name == "ro"]
zero = torch.zeros(3, 3, dtype=torch.float64)
x, _ = configuration(7)
eager = CVSet(cv, np.ones(N), False)
model = torch.jit.script(CVSet(cv, np.ones(N), False))

def grad_of(m):
    t = torch.tensor(x, requires_grad=True)
    return torch.autograd.grad(m(t, zero).sum(), t)[0]

ge = grad_of(eager)
for k in range(4):
    gs = grad_of(model)
    print(f"grad call {k}: max |scripted - eager| gradient = {float((gs - ge).abs().max()):.3e} (|g|max {float(ge.abs().max()):.3e})")
out = model(torch.tensor(x), zero)
print("plain call after grad calls: requires_grad", out.requires_grad, "grad_fn", out.grad_fn)
seen, leaves, stack = set(), [], [out.grad_fn]
while stack:
    f = stack.pop()
    if f is None or id(f) in seen:
        continue
    seen.add(id(f))
    if hasattr(f, "variable"):
        v = f.variable
        leaves.append((tuple(v.shape), v.dtype, v.requires_grad))
    stack += [n for n, _ in f.next_functions]
print("autograd leaves reachable from the plain-call output:", leaves)
print("node types:", sorted({type(f).__name__ for f in []}) or "")
for name, b in model.named_buffers():
    print(f"buffer {name}: requires_grad={b.requires_grad}")
for name, p in model.named_parameters():
    print(f"parameter {name}: requires_grad={p.requires_grad}")
