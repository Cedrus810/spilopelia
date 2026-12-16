"""Well-tempered MetaD reweighting with c(t) (Tiwary & Parrinello, J. Phys. Chem. B 119, 736 (2015)); 2026-12-15,
TODOLIST 1215 H4 (opes_dg refused MetaD: final-bias reweighting of MetaD needs c(t)). No OpenMM, no torch.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.metad_reweight RUN_DIR --cv x [--bins 50]
        [--range lo,hi] [--discard 0.2] [--state "A:x=lo,hi" --state "B:x=lo,hi"] [--out rw.json]

RUN_DIR: an api.Job / SidecarRunner output directory of a run with sidecar method metad (one bias of kind metad with
a biasfactor > 1): config.resolved.yaml, state.json (the hills, each with its deposition step), colvar.dat.
The bias at time t is rebuilt from the hills deposited before t, in deposition order, on the method's own grid
(MetaDMethod / PlumedGrid, so it is the bias the MD saw). A colvar frame at boundary step b was generated under the
hills of steps < b (the hill of b is deposited from that very frame). For each frame:
    c(t) = kT ln [ sum_g exp(gamma V(g,t) / ((gamma - 1) kT)) / sum_g exp(V(g,t) / ((gamma - 1) kT)) ]   (grid nodes g)
    log w_t = (V(s_t, t) - c(t)) / kT   (+ the static biases' energy on the colvar columns, as opes_dg)
After discarding the first `discard` fraction: F along --cv (histogram, min 0, null where empty), and with two
--state boxes ΔG = G_second - G_first with a 4-block standard error (opes_dg.analyse). Output JSON with the c(t) series
(step, c) too. kJ/mol; kT from the bias temperature. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from .opes_dg import analyse, in_state, parse_state, read_colvar, static_energy


def load(run_dir: str):
    from ..sidecar.methods import make_method
    from ..spec.config import load_config
    from molink.runtime.sidecar_runner import read_checkpoint_state
    cfg = load_config(os.path.join(run_dir, "config.resolved.yaml"))
    st = read_checkpoint_state(os.path.join(run_dir, "state.json"))
    sc = st["sidecar"]["state"]
    if sc["method_name"] != "metad":
        raise ValueError(f"{run_dir}: method {sc['method_name']!r}; metad_reweight takes sidecar method metad only")
    m = make_method("metad", cfg, {})
    if not m.welltemp or m.biasfactor <= 1.0:
        raise ValueError(f"{run_dir}: c(t) reweighting needs well-tempered MetaD (biasfactor > 1)")
    return m, cfg, sc["lanes"]["method"]["method"]["hills"]


def reweight(m, hills, steps: np.ndarray, S: np.ndarray):
    """(V(s_t, t), c(t)) per frame (frames in step order). m: a MetaDMethod (its grid is rebuilt here)."""
    from ..sidecar.methods.metad import PlumedGrid
    grid = PlumedGrid(*m.grid_args)
    order = sorted(range(len(hills)), key=lambda i: (int(hills[i][0]), i))
    kt, g = m.kbt, m.biasfactor
    V, C = np.zeros(len(steps)), np.zeros(len(steps))
    h, c = 0, 0.0
    for t, (b, s) in enumerate(zip(steps, S)):
        added = False
        while h < len(order) and int(hills[order[h]][0]) < b:
            rec = hills[order[h]]
            grid.add_hill(rec[2], m.sigma, rec[3], m.interval)
            h += 1
            added = True
        if added:
            v = np.asarray(grid.value, dtype=np.float64)
            a, bb = g * v / ((g - 1) * kt), v / ((g - 1) * kt)
            c = kt * (np.log(np.exp(a - a.max()).sum()) + a.max() - np.log(np.exp(bb - bb.max()).sum()) - bb.max())
        V[t] = grid.get_value([grid.bring_back(k, float(x)) for k, x in enumerate(s)])
        C[t] = c
    return V, C


def run(run_dir, cv, bins=50, rng=None, discard=0.2, states=None, blocks=4) -> dict:
    m, cfg, hills = load(run_dir)
    names, data = read_colvar(os.path.join(run_dir, "colvar.dat"))
    for c in list(m.bias.cvs) + [cv]:
        if c not in names:
            raise ValueError(f"CV {c!r} not in colvar columns {names}")
    steps = data[:, names.index("step")].astype(np.int64)
    if np.any(np.diff(steps) <= 0):
        raise ValueError("colvar steps must rise (a resumed run's colvar is cut back to the checkpoint)")
    S = data[:, [names.index(c) for c in m.bias.cvs]]
    V, C = reweight(m, hills, steps, S)
    U, _ = static_energy(cfg, names, data)
    logw = (V - C + U) / m.kbt
    k0 = int(round(discard * len(data)))
    x = data[k0:, names.index(cv)]
    lw = logw[k0:]
    lo, hi = (float(x.min()), float(x.max())) if rng is None else rng
    edges = np.linspace(lo, hi, bins + 1)
    edges[-1] = np.nextafter(edges[-1], np.inf)
    from .umbrella import fes_1d
    F = fes_1d(x, lw - lw.max(), edges, m.kbt)
    out = {"run_dir": run_dir, "cv": cv, "kT": m.kbt, "biasfactor": m.biasfactor, "hills": len(hills),
           "frames_kept": int(len(x)), "bins": [float(v) for v in 0.5 * (edges[1:] + edges[:-1])],
           "F": [None if not np.isfinite(v) else float(v) for v in F],
           "c_t": [[int(s), float(c)] for s, c in zip(steps, C)]}
    if states:
        if len(states) != 2:
            raise ValueError("give exactly two --state boxes")
        a = in_state(names, data[k0:], states[0][1])
        b = in_state(names, data[k0:], states[1][1])
        out["states"] = [s[0] for s in states]
        out["dG"] = analyse(lw, a, b, m.kbt, 0.0, blocks)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--cv", required=True)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--range", default=None)
    ap.add_argument("--discard", type=float, default=0.2)
    ap.add_argument("--state", action="append", default=[])
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rng = None if a.range is None else tuple(float(v) for v in a.range.split(","))
    res = run(a.run_dir, a.cv, a.bins, rng, a.discard, [parse_state(s) for s in a.state] or None, a.blocks)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
