"""Free energy at any temperature from a T-REMD run by MBAR over the temperature slots (2026-12-16, TODOLIST 1215 H36;
Shirts & Chodera 2008). No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.remd OUTDIR --cv x [--temperature T] [--bins 50] [--range=lo,hi]
        [--discard 0.1] [--blocks 4] [--out fes.json]

OUTDIR: a runtime.remd output directory (t<w>/colvar.dat with the epot_kJmol column, t<w>/config.resolved.yaml with
run.temperature_K = T_w). The first `discard` fraction of each slot is dropped. Reduced energies u_k(x_n) = U_n / (kB
T_k) of every kept frame in every slot (U = the whole potential energy the replica saw: force field + static biases);
umbrella.mbar gives f_k; the weights at the target temperature T (default the lowest slot) are
w_n ∝ exp(-U_n / kB T) / sum_k N_k exp(f_k - u_k(x_n)), so T need not be one of the slots (but should lie inside the
ladder). F(bin) = -kB T ln sum_{n in bin} w_n, min 0; block errors as umbrella (the slots cut into --blocks contiguous
blocks). The static biases stay in: the F is that of the biased ensemble at T. Output JSON: temperatures, f_k (kT
units), target T, bins, F, F_err, n_frames, n_eff (Kish effective sample size at T). No conclusions are written.

A runtime.st output directory (colvar.dat with a slot column, st.json with the temperatures; 2026-12-16, TODOLIST 1215
H39) is read the same way: its rows split by slot after the discard, N_k = the rows at each temperature (the usual
MBAR analysis of simulated tempering).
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
    if os.path.exists(os.path.join(outdir, "st.json")):       # runtime.st: one colvar, rows tagged with the slot
        temps = json.load(open(os.path.join(outdir, "st.json")))["temperatures"]
        names, data = read_colvar(os.path.join(outdir, "colvar.dat"))
        if "slot" not in names or "epot_kJmol" not in names:
            raise ValueError(f"{outdir}: colvar.dat lacks slot / epot_kJmol (not a runtime.st output)")
        data = data[int(round(discard * len(data))):]
        sl = data[:, names.index("slot")].astype(int)
        return [(float(t), names, data[sl == k]) for k, t in enumerate(temps) if (sl == k).any()]
    dirs = sorted(glob.glob(os.path.join(outdir, "t[0-9]*")), key=lambda d: int(re.sub(r"\D", "", os.path.basename(d))))
    if len(dirs) < 2:
        raise ValueError(f"{outdir}: fewer than two t<w> slot directories")
    out = []
    for d in dirs:
        T = float(load_config(os.path.join(d, "config.resolved.yaml")).extra["run"]["temperature_K"])
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        if "epot_kJmol" not in names:
            raise ValueError(f"{d}: no epot_kJmol column (not a runtime.remd output)")
        out.append((T, names, data[int(round(discard * len(data))):]))
    return out


def analyse(slots, cv: str, T: float | None = None, bins: int = 50, rng=None, blocks: int = 4, states=None,
            cv2=None) -> dict:
    names = slots[0][1]
    if cv not in names:
        raise ValueError(f"CV {cv!r} not in colvar columns {names}")
    temps = np.array([s[0] for s in slots])
    T = float(temps.min() if T is None else T)
    ie, ic = names.index("epot_kJmol"), names.index(cv)
    data = np.vstack([s[2] for s in slots])
    x = data[:, ic]
    lo, hi = (float(x.min()), float(x.max())) if rng is None else rng
    edges = np.linspace(lo, hi, bins + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)

    def fes(sel):
        d = np.vstack([s[2][i] for s, i in zip(slots, sel)])
        U = d[:, ie]
        n_k = np.array([len(i) for i in sel])
        f, _, it = mbar(U[None, :] / (KB * temps[:, None]), n_k)
        lw = -U / (KB * T) - _lse(np.log(n_k)[:, None] + f[:, None] - U[None, :] / (KB * temps[:, None]), axis=0)
        dg = None if states is None else state_dg(names, d, lw, states, KB * T)
        return f, fes_1d(d[:, ic], lw - _lse(lw), edges, KB * T), it, kish(lw), dg, d, lw

    allsel = [np.arange(len(s[2])) for s in slots]
    f, F, it, n_eff, dg, dall, lwall = fes(allsel)
    kt2 = KB * T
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
    return {"temperatures": temps.tolist(), "f_k": [float(v) for v in f], "f_k_err": fk_err, "T": T, "cv": cv,
            "bins": [float(v) for v in 0.5 * (edges[1:] + edges[:-1])], "F": nan(F), "F_err": nan(err),
            "n_frames": [int(len(s[2])) for s in slots], "iterations": int(it), "blocks": blocks, "n_eff": n_eff, "fes2": fes2,
            "dG": None if states is None else {"states": [st[0] for st in states], "dG": dg,
                                               "dG_err": _block_err([r[4] for r in bl])}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--range", default=None, help="lo,hi (use --range=lo,hi for a negative lo)")
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--state", action="append", default=None, help='"NAME:cv=lo,hi", twice: dG with block error')
    ap.add_argument("--cv2", default=None, help="second CV: also the 2-D F (same bin count)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rng = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    states = None
    if a.state:
        from .opes_dg import parse_state
        states = [parse_state(x) for x in a.state]
        if len(states) != 2:
            raise SystemExit("--state: exactly two")
    res = analyse(load(a.outdir, a.discard), a.cv, a.temperature, a.bins, rng, a.blocks, states, a.cv2)
    txt = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
