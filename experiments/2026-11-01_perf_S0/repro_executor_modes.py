"""Discriminating check for repro_requires_grad_leak.py: the executor setting is fixed at process start (before any
scripted code runs), one process per mode. Mode: default | profiling_off | optimize_off.
    PYTHONPATH=src python experiments/2026-11-01_perf_S0/repro_executor_modes.py MODE"""
import sys
import torch
mode = sys.argv[1]
if mode == "profiling_off":
    torch._C._jit_set_profiling_executor(False)
elif mode == "optimize_off":
    torch._C._set_graph_executor_optimize(False)
import numpy as np
from om_sampling.backends.torch import CVSet
from om_sampling.cv import resolve
from om_sampling.spec import CVSpec
rng = np.random.default_rng(2026)
ref = rng.normal(0, 0.25, (10, 3))
x = ref + rng.normal(0, 0.1, ref.shape)
box = torch.zeros(3, 3, dtype=torch.float64)
cvs = resolve([CVSpec("r", "rmsd", tuple(range(10)), False, {"type": "optimal", "reference": ref})], n_atoms=10)
model = torch.jit.script(CVSet(cvs, np.ones(10), False))
seq = [model(torch.tensor(x, requires_grad=True), box).requires_grad for _ in range(3)]
seq += [model(torch.tensor(x), box).requires_grad for _ in range(3)]
print(f"{mode:14s} equal weights, 3 grad calls then 3 plain calls outside no_grad: {seq}")
