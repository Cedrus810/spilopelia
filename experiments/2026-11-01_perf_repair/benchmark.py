"""Paired fixed-frame CUDA graph timings, frozen CVSet forward + coordinate backward.

Uses the saved working-tree source before this repair, not git HEAD (other changes were already uncommitted).
This is a module microbenchmark; it excludes TorchForce's copies/synchronization and MD/Sidecar costs.
Run with PYTHONPATH=src and the unchanged openmm_dev Python. No environment installation is needed.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from om_sampling.backends.torch.cvset import CVSet
from om_sampling.cv import resolve
from om_sampling.spec import CVSpec

HERE = Path(__file__).resolve().parent


def before_class():
    name = "om_sampling.backends.torch.perf_before"
    spec = importlib.util.spec_from_file_location(name, HERE / "cvset_before.py")
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.CVSet


def measure(model, x, box):
    def call():
        v = model(x, box)
        g, = torch.autograd.grad(v.sum(), x)
        return v, g

    for _ in range(8):
        call()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    events = prof.events()
    counts = {"cuda_events": sum(ev.device_type.name == "CUDA" for ev in events),
              "scalar_readbacks": sum(ev.name == "aten::_local_scalar_dense" for ev in events)}
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            value, grad = call()
    except RuntimeError as err:
        return None, {**counts, "capture_error": str(err)}
    graph.replay()
    torch.cuda.synchronize()
    return graph, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--out", default="microbenchmark.json")
    a = ap.parse_args()
    before = before_class()
    n = 23558  # full coordinate gradient buffers, same atom count as DHFR; coordinates here are synthetic
    rng = np.random.default_rng(83)
    pos = rng.uniform(.1, 2.0, (n, 3))
    masses = np.ones(n)
    cases = {}
    for count in (30, 100):
        cases[f"coord_{count * count}"] = [CVSpec("cn", "coordination",
            (tuple(range(count)), tuple(range(count, 2 * count))), True, {"r0": .6})]
    for count in (1, 32):
        cases[f"position_{count}"] = [CVSpec(f"p{i}", "position", (i % 10,), i % 2 == 0,
            {"component": "xyz"[i % 3]}) for i in range(count)]
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "seed": 83,
              "n_atoms": n, "precision": "float32", "rounds": a.rounds, "calls": a.calls, "cases": {}}
    for name, specs in cases.items():
        cvs = resolve(specs, n_atoms=n)
        x = torch.tensor(pos, dtype=torch.float32, device="cuda", requires_grad=True)
        box = torch.eye(3, dtype=x.dtype, device="cuda") * 6
        models = {label: torch.jit.freeze(torch.jit.script(cls(cvs, masses, True).cuda()).eval())
                  for label, cls in (("before", before), ("after", CVSet))}
        values, gradients = {}, {}
        for label, model in models.items():
            values[label] = model(x, box)
            gradients[label], = torch.autograd.grad(values[label].sum(), x)
        torch.testing.assert_close(values["before"], values["after"], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gradients["before"], gradients["after"], rtol=2e-5, atol=1e-6)
        row = {"max_value_difference": (values["before"] - values["after"]).abs().max().item(),
               "max_gradient_difference": (gradients["before"] - gradients["after"]).abs().max().item()}
        graphs = {}
        # POSITION's old scalar readbacks may prevent capture. Keep the failure as evidence.
        for label in ("after", "before"):
            graphs[label], row[label] = measure(models[label], x, box)
        timings = {k: [] for k, g in graphs.items() if g is not None}
        order_rng = random.Random(62)
        for _ in range(a.rounds):
            order = list(timings)
            order_rng.shuffle(order)
            for label in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(a.calls):
                    graphs[label].replay()
                torch.cuda.synchronize()
                timings[label].append(1e6 * (time.perf_counter() - start) / a.calls)
        for label, values_us in timings.items():
            row[label]["us_per_call"] = values_us
            row[label]["median_us"] = float(np.median(values_us))
        if len(timings) == 2:
            saved = np.array(timings["before"]) - timings["after"]
            boot = np.random.default_rng(72).choice(saved, size=(2000, len(saved)), replace=True).mean(1)
            row["paired_saved_us_mean"] = float(saved.mean())
            row["paired_saved_us_ci95"] = np.quantile(boot, [.025, .975]).tolist()
        result["cases"][name] = row
        print(name, json.dumps(row), flush=True)
    (HERE / a.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
