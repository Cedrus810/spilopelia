"""Minimal reproduction of the known TorchScript limitation in docs/physics_contract.md §1.2 (2026-11-01).

A scripted CVSet holding an equal-weight OPTIMAL RMSD (align = displace; lowest_eigvec4 / repeated-squaring branch):
after calls with grad-requiring positions, a later call with plain positions OUTSIDE torch.no_grad() returns a tensor
with requires_grad=True (so .numpy() raises). Unequal weights (Jacobi branch) and calls under torch.no_grad() do not
show it. Executor dependence: repro_executor_modes.py.
Prints the environment versions and one line per case.

    PYTHONPATH=src python experiments/2026-11-01_perf_S0/repro_requires_grad_leak.py
"""
import platform

import numpy as np
import torch

from om_sampling.backends.torch import CVSet
from om_sampling.cv import resolve
from om_sampling.spec import CVSpec

rng = np.random.default_rng(2026)
ref = rng.normal(0, 0.25, (10, 3))
x = ref + rng.normal(0, 0.1, ref.shape)
box = torch.zeros(3, 3, dtype=torch.float64)
weights = {"equal": {}, "unequal": {"align": rng.uniform(0.5, 2.0, 10), "displace": rng.uniform(0.0, 2.0, 10)}}
default_executor = torch._C._jit_set_profiling_executor(True)   # returns the previous (default) setting
print(f"python {platform.python_version()}, torch {torch.__version__}, profiling executor default {default_executor}")


def run(kind, under_no_grad):
    cvs = resolve([CVSpec("r", "rmsd", tuple(range(10)), False,
                          {"type": "optimal", "reference": ref, **weights[kind]})], n_atoms=10)
    model = torch.jit.script(CVSet(cvs, np.ones(10), False))
    seq = []
    for _ in range(3):
        seq.append(model(torch.tensor(x, requires_grad=True), box).requires_grad)
    for _ in range(3):
        if under_no_grad:
            with torch.no_grad():
                out = model(torch.tensor(x), box)
        else:
            out = model(torch.tensor(x), box)
        seq.append(out.requires_grad)
    print(f"{kind:8s} plain calls {'under no_grad' if under_no_grad else 'outside no_grad'}: "
          f"requires_grad for 3 grad calls then 3 plain calls = {seq}")


for kind in ("equal", "unequal"):
    for under in (False, True):
        run(kind, under)
# The executor dependence is shown by repro_executor_modes.py (one process per setting, fixed before any scripted code
# runs). Toggling the executor in this process after the runs above does not change already-built executors, so a
# toggle here would show the leak again and prove nothing (observed 2026-11-01).
