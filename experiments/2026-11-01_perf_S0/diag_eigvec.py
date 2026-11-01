"""S0: does lowest_eigvec4 leak autograd history? Minimal repro on the scripted function (CPU, float64).
Prints requires_grad / grad_fn of v for grad-requiring and plain m in a fixed order, and whether a gradient actually
flows from v back to m (autograd.grad with allow_unused)."""
import torch
from om_sampling.backends.torch.rmsd import lowest_eigvec4, SQUARINGS

g = torch.Generator().manual_seed(1)
a = torch.randn(1, 4, 4, dtype=torch.float64, generator=g)
base = a + a.transpose(1, 2)
for k in range(6):
    m = base.clone().requires_grad_(True)
    v = lowest_eigvec4(m, SQUARINGS)
    flows = None
    if v.requires_grad:
        gr, = torch.autograd.grad(v.sum(), m, allow_unused=True)
        flows = None if gr is None else float(gr.abs().max())
    print(f"grad m call {k}: v.requires_grad={v.requires_grad} grad_fn={type(v.grad_fn).__name__ if v.grad_fn else None} |dv/dm|max={flows}")
for k in range(3):
    v = lowest_eigvec4(base.clone(), SQUARINGS)
    print(f"plain m call {k}: v.requires_grad={v.requires_grad} grad_fn={type(v.grad_fn).__name__ if v.grad_fn else None}")
print(torch.jit.last_executed_optimized_graph())
