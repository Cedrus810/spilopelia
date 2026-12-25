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
  * (2026-12-22, plan 12-16 T146) after the discard, the flux split by source (last visited state) and by root (the
    independent start an arriving walker descends from): "rate_by_source", "roots" = number of roots that arrived, and
    "roots_effective" = (sum f)^2 / sum f^2 over the roots. Clones of one root are one event, so roots_effective, not the
    number of arrivals, says how many independent events the rate rests on.
--trace ITERATION,INDEX: the ancestors of that walker (walkers.jsonl) back to its start, one line each.
Several bin coordinates: P(bin) and F(bin) as {"i,j": value}.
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
    many = len(we.get("bins") or [0]) > 1
    keys = sorted({b for e in log[k0:] for b in e["weight_per_bin"]}, key=lambda s: [int(i) for i in s.split(",")]) if many \
        else [str(b) for b in range(len(we["edges"]) + 1)]
    P = np.array([sum(e["weight_per_bin"].get(b, 0.0) for e in log[k0:]) for b in keys]) / (len(log) - k0)
    named = (lambda v: dict(zip(keys, v))) if many else (lambda v: v)
    out = {"iterations": len(log), "discarded": k0, "rate_per_ps": float(kept.mean()), "rate_se": se,
           "running_rate": (np.cumsum(rates) / np.arange(1, len(rates) + 1)).tolist(), "P_bin": named(P.tolist()),
           **({"bins": we["bins"]} if many else {"edges": we["edges"]})}
    if "flux_by_root" in log[-1]:
        src, root = {}, {}
        for e in log[k0:]:
            for tot, part in ((src, e.get("flux_by_source", {})), (root, e.get("flux_by_root", {}))):
                for k, f in part.items():
                    tot[k] = tot.get(k, 0.0) + f
        r = np.array(list(root.values()))
        out["rate_by_source"] = {k: v / (len(kept) * tau_ps) for k, v in src.items()}
        out["roots"], out["roots_effective"] = len(r), float(r.sum() ** 2 / (r * r).sum()) if len(r) else 0.0
    if kt is not None:
        with np.errstate(divide="ignore"):
            F = -kt * np.log(P)
        F = F - np.min(F[np.isfinite(F)])
        out["F_bin_steady_state"] = named([None if not np.isfinite(v) else float(v) for v in F])
    return out


def trace(outdir: str, iteration: int, index: int) -> list:
    """[{iteration, index, weight, bin, root, source}] from the walker back to iteration 0. A walker recycled in the
    iteration before restarted from the initial positions: its record says "recycled" and the trace ends there."""
    rows = {r["iteration"]: r for r in (json.loads(ln) for ln in open(os.path.join(outdir, "walkers.jsonl")))}
    out = []
    while True:
        r = rows[iteration]
        rec = {"iteration": iteration, "index": index, **{k: r[k][index] for k in ("weight", "bin", "root", "source")}}
        p = r["parent"][index]
        out.append(rec)
        if p is None:
            return out
        if any(a["parent"] == p for a in r["arrived"]):
            rec["recycled"] = True
            return out
        iteration, index = iteration - 1, p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--discard", type=float, default=0.3)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--trace", default=None, metavar="ITERATION,INDEX")
    a = ap.parse_args(argv)
    if a.trace is not None:
        for r in trace(a.outdir, *(int(v) for v in a.trace.split(","))):
            print(json.dumps(r))
        return 0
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
