"""MBAR over the windows of a runtime.hrex run with `energies: true` (2026-12-16, TODOLIST 1215 H48). No OpenMM, no
torch.

    PYTHONPATH=src python -m om_sampling.analysis.hrex OUTDIR --cv x [--window 0] [--bins 50] [--range=lo,hi]
        [--discard 0.1] [--blocks 4] [--out fes.json]

Rows of every win<w>/colvar.dat after dropping the first `discard` fraction; each row carries the potential energy of
its configuration in every window (u<k>_kJmol), so u_kn = u_k(x_n) / kT exactly (any Hamiltonian ladder, e.g. force-field
parameters, not only biases); umbrella.mbar gives f_k; the weights in the target window t are
w_n ∝ exp(-u_t(x_n)) / sum_k N_k exp(f_k - u_k(x_n)); F(bin) = -kT ln sum_bin w, min 0, block errors as umbrella.
kT from win0's run.temperature_K. Output JSON: f_k (kT units), window, bins, F, F_err, n_frames, n_eff (Kish), f_k_err (block standard error of f_k, kT; 2026-12-16 H62).
No conclusions.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

from .opes_dg import read_colvar
from .umbrella import KB, _block_err, _lse, fes_1d, fes_2d, kish, mbar, state_dg


def load(outdir: str, discard: float):
    from ..spec.config import load_config
    dirs = sorted(glob.glob(os.path.join(outdir, "win[0-9]*")), key=lambda d: int(re.sub(r"\D", "", os.path.basename(d))))
    if len(dirs) < 2:
        raise ValueError(f"{outdir}: fewer than two win<w> directories")
    t = float(load_config(os.path.join(dirs[0], "config.resolved.yaml")).extra["run"]["temperature_K"])
    out = []
    for d in dirs:
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        if f"u{len(dirs) - 1}_kJmol" not in names:
            raise ValueError(f"{d}: no u<k>_kJmol columns (run hrex with energies: true)")
        out.append((names, data[int(round(discard * len(data))):]))
    return KB * t, out


def analyse(kt, wins, cv: str, window: int = 0, bins: int = 50, rng=None, blocks: int = 4, states=None,
            cv2=None) -> dict:
    names = wins[0][0]
    K = len(wins)
    if cv not in names:
        raise ValueError(f"CV {cv!r} not in colvar columns {names}")
    if not 0 <= window < K:
        raise ValueError(f"--window {window} not in 0..{K - 1}")
    ucols = [names.index(f"u{k}_kJmol") for k in range(K)]
    allx = np.concatenate([w[1][:, names.index(cv)] for w in wins])
    lo, hi = (float(allx.min()), float(allx.max())) if rng is None else rng
    edges = np.linspace(lo, hi, bins + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)

    def fes(sel):
        d = np.vstack([w[1][s] for w, s in zip(wins, sel)])
        u = d[:, ucols].T / kt
        n_k = np.array([len(s) for s in sel])
        f, _, it = mbar(u, n_k)
        lw = -u[window] - _lse(np.log(n_k)[:, None] + f[:, None] - u, axis=0)
        dg = None if states is None else state_dg(names, d, lw, states, kt)
        return f, fes_1d(d[:, names.index(cv)], lw - _lse(lw), edges, kt), it, kish(lw), dg, d, lw

    allsel = [np.arange(len(w[1])) for w in wins]
    f, F, it, n_eff, dg, dall, lwall = fes(allsel)
    kt2 = kt
    bl = [fes([np.array_split(a, blocks)[b] for a in allsel]) for b in range(blocks)]
    Fb = np.array([r[1] for r in bl])
    ok = np.all(np.isfinite(Fb), axis=0)
    err = np.where(ok, np.std(Fb, axis=0, ddof=1) / np.sqrt(blocks), np.nan) if blocks > 1 else np.full(bins, np.nan)
    nan = lambda a: [None if not np.isfinite(v) else float(v) for v in a]   # noqa: E731
    fes2 = None
    if cv2 is not None:                               # 2-D F(cv, cv2), same weights (TODOLIST 1215 H72)
        if cv2 not in names:
            raise ValueError(f"CV {cv2!r} not in colvar columns {names}")
        y = dall[:, names.index(cv2)]
        e2 = np.linspace(float(y.min()), float(np.nextafter(y.max(), np.inf)), bins + 1)
        F2 = fes_2d(dall[:, names.index(cv)], y, lwall - _lse(lwall), edges, e2, kt2)
        fes2 = {"cv2": cv2, "bins2": [float(v) for v in 0.5 * (e2[1:] + e2[:-1])], "F": [nan(r) for r in F2]}
    fk_err = (np.std([r[0] for r in bl], axis=0, ddof=1) / np.sqrt(blocks)).tolist() if blocks > 1 else None
    return {"f_k": [float(v) for v in f], "f_k_err": fk_err, "window": window, "kT": kt, "cv": cv,
            "bins": [float(v) for v in 0.5 * (edges[1:] + edges[:-1])], "F": nan(F), "F_err": nan(err),
            "n_frames": [int(len(w[1])) for w in wins], "iterations": int(it), "blocks": blocks, "n_eff": n_eff, "fes2": fes2,
            "dG": None if states is None else {"states": [st[0] for st in states], "dG": dg,
                                               "dG_err": _block_err([r[4] for r in bl])}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--range", default=None)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--state", action="append", default=None, help='"NAME:cv=lo,hi", twice: dG with block error')
    ap.add_argument("--cv2", default=None, help="second CV: also the 2-D F (same bin count)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rng = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    kt, wins = load(a.outdir, a.discard)
    states = None
    if a.state:
        from .opes_dg import parse_state
        states = [parse_state(x) for x in a.state]
        if len(states) != 2:
            raise SystemExit("--state: exactly two")
    res = analyse(kt, wins, a.cv, a.window, a.bins, rng, a.blocks, states, a.cv2)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
