"""Infrequent metadynamics rates (Tiwary & Parrinello, PRL 111, 230602 (2013); Poisson check of Salvalaglio, Tiwary &
Parrinello, JCTC 10, 1420 (2014)); 2026-12-16, TODOLIST 1215 H11. No OpenMM, no torch.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.analysis.imetad RUN_DIR [RUN_DIR ...] \
        --to "B:x=0.3,2" [--out imetad.json]

Each RUN_DIR is one metad run (sidecar method metad, analysis.metad_reweight.load) started outside the target box and
meant to stop (or be cut) at the first entry into it (--to, opes_dg.parse_state syntax). The bias V(s_t, t) the frame
saw is rebuilt from the hills (metad_reweight.reweight). Up to the first frame inside the box:
    tau_phys = sum_t dt_t exp(V(s_t, t)/kT),   alpha = tau_phys / t_md      (dt_t = the time to the next frame)
A run that never enters the box is right-censored at its last frame (its tau_phys counts as exposure, no event).
Rate estimate (exponential law with censoring, maximum likelihood): tau = sum of tau_phys over all runs / events.
Poisson check: KS statistic of the event times against 1 - exp(-t/tau) (scipy.stats.kstest; meaningful without
censoring and with >= ~10 events; the p-value is reported, no verdict). Times in ps. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from .opes_dg import in_state, parse_state, read_colvar


def rescaled_time(t_ps: np.ndarray, v_kt: np.ndarray, hit: np.ndarray):
    """(t_md, tau_phys, event) up to the first True of `hit` (that frame excluded from the sum); v_kt = V/kT per frame."""
    dt = np.diff(t_ps, append=t_ps[-1])
    idx = np.flatnonzero(hit)
    end = int(idx[0]) if len(idx) else len(t_ps)
    t_md = float(t_ps[end] - t_ps[0]) if len(idx) else float(t_ps[-1] - t_ps[0])
    tau = float(np.sum(dt[:end] * np.exp(v_kt[:end])))
    return t_md, tau, bool(len(idx))


def summarize(rows) -> dict:
    """rows: [(t_md, tau_phys, event)]."""
    from scipy.stats import kstest
    ev = [r[1] for r in rows if r[2]]
    expo = sum(r[1] for r in rows)
    tau = expo / len(ev) if ev else None
    out = {"runs": len(rows), "events": len(ev), "tau_ps": tau,
           "tau_se_ps": None if not ev else tau / np.sqrt(len(ev)),   # exponential MLE: se = tau / sqrt(events)
           "alpha_mean": float(np.mean([r[1] / r[0] for r in rows if r[0] > 0])) if rows else None}
    if tau and len(ev) >= 2:
        ks = kstest(ev, lambda t: 1.0 - np.exp(-np.asarray(t) / tau))
        out.update({"ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                    "censored_runs": len(rows) - len(ev)})
    return out


def run(run_dirs, target) -> dict:
    from .metad_reweight import load, reweight
    rows, per = [], []
    for d in run_dirs:
        m, cfg, hills = load(d)
        names, data = read_colvar(os.path.join(d, "colvar.dat"))
        steps = data[:, names.index("step")].astype(np.int64)
        S = data[:, [names.index(c) for c in m.bias.cvs]]
        V, _ = reweight(m, hills, steps, S)
        hit = in_state(names, data, target[1])
        t_md, tau, ev = rescaled_time(data[:, names.index("time_ps")], V / m.kbt, hit)
        rows.append((t_md, tau, ev))
        per.append({"run_dir": d, "t_md_ps": t_md, "tau_phys_ps": tau, "event": ev,
                    "alpha": tau / t_md if t_md > 0 else None, "hills": len(hills)})
    return {"target": target[0], "summary": summarize(rows), "per_run": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--to", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.run_dirs, parse_state(a.to))
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
