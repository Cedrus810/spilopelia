"""Analysis of a runtime.we run (2026-12-16, TODOLIST 1215 H70): rate with block error, running rate, and the
steady-state bin probabilities as free energies. No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.we OUTDIR [--discard 0.3] [--blocks 4] [--temperature 300]
        [--out we_analysis.json]

From OUTDIR/we.json (per iteration: flux into the target, weight per bin after resampling): after dropping the first
--discard fraction of iterations,
  * rate k = mean flux / (tau dt) (ps^-1) and its standard error from --blocks contiguous blocks of iterations;
    also the running mean of the rate over all iterations (convergence curve);
  * P(bin) = mean weight in the bin; F(bin) = -kT ln P (min 0; empty bins null) - the steady-state (recycled, non-
    equilibrium) distribution, not the equilibrium one when the target is absorbing; reported as such.
Bins as runtime.we: index 0 = (-inf, e_1), ..., m = [e_m, inf). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

KB = 0.0083144626


def analyse(we: dict, discard=0.3, blocks=4, kt=None) -> dict:
    log = we["log"]
    if not log:
        raise ValueError("we.json has no iterations")
    tau_ps = we["tau_steps"] * we["timestep_ps"]
    rates = np.array([e["flux"] / tau_ps for e in log])
    k0 = int(math.floor(discard * len(log)))
    kept = rates[k0:]
    if len(kept) == 0:
        raise ValueError("no iterations after the discard")
    bl = [b.mean() for b in np.array_split(kept, blocks) if len(b)]
    se = float(np.std(bl, ddof=1) / np.sqrt(len(bl))) if len(bl) > 1 else None
    nb = len(we["edges"]) + 1
    P = np.zeros(nb)
    for e in log[k0:]:
        for b, w in e["weight_per_bin"].items():
            P[int(b)] += w
    P /= len(log) - k0
    out = {"iterations": len(log), "discarded": k0, "rate_per_ps": float(kept.mean()), "rate_se": se,
           "running_rate": (np.cumsum(rates) / np.arange(1, len(rates) + 1)).tolist(), "P_bin": P.tolist(),
           "edges": we["edges"]}
    if kt is not None:
        with np.errstate(divide="ignore"):
            F = -kt * np.log(P)
        F = F - np.min(F[np.isfinite(F)])
        out["F_bin_steady_state"] = [None if not np.isfinite(v) else float(v) for v in F]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--discard", type=float, default=0.3)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    we = json.load(open(os.path.join(a.outdir, "we.json")))
    res = analyse(we, a.discard, a.blocks, None if a.temperature is None else KB * a.temperature)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
