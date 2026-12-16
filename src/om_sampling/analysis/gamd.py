"""Reweighting of a runtime.gamd run (2026-12-16, TODOLIST 1215 H44; Miao et al., J. Chem. Theory Comput. 10, 2677
(2014) for the cumulant form). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.gamd RUN_DIR --cv x [--bins 50] [--range=lo,hi] [--discard 0.1]
        [--method exp|cumulant2] [--temperature T] [--out fes.json]

Rows of stage 2 (boost on) after dropping the first `discard` fraction of them. exp: weights exp(dV / kT),
F(bin) = -kT ln sum_bin w (exact, noisy when dV fluctuates by many kT); cumulant2: F(bin) = -kT ln N_bin - (<dV>_bin +
var(dV)_bin / (2 kT)) (second-order cumulant expansion of ln <exp(dV/kT)>_bin; bins with fewer than 10 rows null).
Both shifted to min 0, kJ/mol; n_eff = Kish effective sample size of the exp weights; kT from run.temperature_K of the run's config (or --temperature). No conclusions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .opes_dg import read_colvar
from .umbrella import KB, fes_1d, kish


def analyse(names, data, cv: str, kt: float, bins=50, rng=None, discard=0.1, method="exp") -> dict:
    for c in ("stage", "dV_kJmol", cv):
        if c not in names:
            raise ValueError(f"column {c!r} not in {names} (not a runtime.gamd colvar?)")
    d = data[data[:, names.index("stage")] == 2]
    d = d[int(round(discard * len(d))):]
    if len(d) == 0:
        raise ValueError("no stage-2 rows after the discard")
    x, dv = d[:, names.index(cv)], d[:, names.index("dV_kJmol")]
    lo, hi = (float(x.min()), float(x.max())) if rng is None else rng
    edges = np.linspace(lo, hi, bins + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    if method == "exp":
        F = fes_1d(x, dv / kt, edges, kt)
    elif method == "cumulant2":
        idx = np.digitize(x, edges) - 1
        F = np.full(bins, np.nan)
        for b in range(bins):
            m = idx == b
            if m.sum() >= 10:
                F[b] = -kt * np.log(m.sum()) - (dv[m].mean() + dv[m].var() / (2 * kt))
        F -= np.nanmin(F)
    else:
        raise ValueError(f"method {method!r}: exp | cumulant2")
    nan = lambda a: [None if not np.isfinite(v) else float(v) for v in a]   # noqa: E731
    return {"cv": cv, "method": method, "kT": kt, "rows": int(len(d)), "dV_mean": float(dv.mean()),
            "dV_std": float(dv.std()), "n_eff": kish(dv / kt), "bins": [float(v) for v in 0.5 * (edges[1:] + edges[:-1])], "F": nan(F)}


def main(argv=None) -> int:
    from ..spec.config import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--range", default=None)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--method", choices=("exp", "cumulant2"), default="exp")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t = a.temperature
    if t is None:
        t = (load_config(os.path.join(a.run_dir, "config.resolved.yaml")).extra.get("run") or {}).get(
            "temperature_K")
    names, data = read_colvar(os.path.join(a.run_dir, "colvar.dat"))
    rng = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    res = analyse(names, data, a.cv, KB * float(t), a.bins, rng, a.discard, a.method)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
