"""Mean first passage times from milestones along one CV (2026-12-23, TODOLIST 23; Faradjian and Elber 2004; Vanden-Eijnden and Venturoli 2009).
No OpenMM, no torch.

    PYTHONPATH=src python -m om_sampling.analysis.milestoning --milestones a,b,c,... (--cv s RUN_DIR [RUN_DIR ...] | --shots OUTDIR) [--from 0 --to -1]
        [--temperature T] [--dt-ps X] [--bootstrap 200] [--seed 1] [--out milestones.json]

Milestones M_0 < M_1 < ... are values of the CV. A passage starts when a trajectory reaches M_i coming from another milestone and ends when it first
reaches another one, M_j; crossing M_i again in between does not matter. K_ij = share of the passages from i that end at j, t_i = their mean duration. With the
memory of anything older lost at each milestone, m_i = t_i + sum_j K_ij m_j with m = 0 at the target gives the mean first passage time from every milestone.

Unbiased runs (--cv, run directories or colvar files): passages are read off the series; crossing times are interpolated linearly between rows. The
first passage of a run (its start is not an arrival) and the unfinished last one are left out and counted. "multi": row intervals that cross several milestones at once,
"back_and_forth" cannot be seen between rows: the rows must be dense compared with the time between milestones.
--shots: the passages of runtime.milestoning (weights included).

up_after_below_above: for every inner milestone the share of passages that go up, [value, error], for those that came from below and for those that came from
above. The two should agree; if they differ, the system still remembers where it came from (milestones too close for the friction, or a CV that leaves out a slow
motion) and the first passage times are off by more than the quoted error.

Error: --bootstrap resamples of the passages of every milestone (independent passages assumed), standard deviation. Errors multiply along an uphill path: with n passages per
milestone, of which a share p goes up, the relative error of the first passage time is about sqrt(sum (1 - p) / (p n)). "q" = stationary share of arrivals (q K = q),
"p" ~ q_i t_i = share of time with M_i as the last milestone, F_i = -kT ln p_i with --temperature. null where the target cannot be reached with the
passages at hand. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def hits(t, s, M) -> tuple:
    """([(time, milestone)] of all crossings in order, number of row intervals with more than one)"""
    t, s, M = np.asarray(t, float), np.asarray(s, float), np.asarray(M, float)
    n = np.searchsorted(M, s, side="right")                   # milestones at or below s
    out, multi = [], 0
    for k in np.flatnonzero(np.diff(n)):
        a, b = n[k], n[k + 1]
        ms = range(a, b) if b > a else range(a - 1, b - 1, -1)
        multi += abs(b - a) > 1
        out += [(t[k] + (t[k + 1] - t[k]) * (M[m] - s[k]) / (s[k + 1] - s[k]), m) for m in ms]
    return out, int(multi)


def passages(t, s, M) -> tuple:
    """([(at, to, duration, came from)], {"cut": left out at the ends, "multi": ...}) of one series"""
    h, multi = hits(t, s, M)
    ev, start, cur, prev = [], None, None, None
    cut = 0
    for time, m in h:
        if cur is None:
            cur, start = m, time
        elif m != cur:
            if prev is not None:
                ev.append((cur, m, time - start, prev))
            else:
                cut += 1
            prev, cur, start = cur, m, time
    return ev, {"cut": cut + (cur is not None), "multi": multi}


def rates(ev, n, w=None) -> tuple:
    """(K, t, number of passages per milestone); w = weight per passage"""
    ev = np.asarray(ev, dtype=np.float64)
    ev = ev.reshape(len(ev), -1) if len(ev) else np.zeros((0, 4))
    w = np.ones(len(ev)) if w is None else np.asarray(w, dtype=np.float64)
    i, j = ev[:, 0].astype(int), ev[:, 1].astype(int)
    K, tot, dur = np.zeros((n, n)), np.zeros(n), np.zeros(n)
    np.add.at(K, (i, j), w)
    np.add.at(tot, i, w)
    np.add.at(dur, i, w * ev[:, 2])
    ok = tot > 0
    K[ok] /= tot[ok, None]
    return K, np.where(ok, dur / np.where(ok, tot, 1.0), np.nan), np.bincount(i, minlength=n)


def mfpt(K, t, target) -> np.ndarray:
    """mean first passage time to `target` from every milestone (nan: cannot get there, or passes a milestone without data)"""
    n = len(K)
    m = np.full(n, np.nan)
    m[target] = 0.0
    reach = {target}                                          # milestones that can reach the target
    while True:
        new = {i for i in range(n) if i not in reach and any(K[i, j] > 0 for j in reach)}
        if not new:
            break
        reach |= new
    U = [i for i in reach if i != target and np.isfinite(t[i])]
    while True:                                               # all exits of a kept milestone must be kept
        bad = [i for i in U if any(K[i, j] > 0 and j != target and j not in U for j in range(n))]
        if not bad:
            break
        U = [i for i in U if i not in bad]
    if U:
        m[U] = np.linalg.solve(np.eye(len(U)) - K[np.ix_(U, U)], t[U])
    return m


def stationary(K, t):
    n = len(K)
    if not np.isfinite(t).all():
        return None, None
    A = np.vstack([K.T - np.eye(n), np.ones(n)])
    q, *_ = np.linalg.lstsq(A, np.r_[np.zeros(n), 1.0], rcond=None)
    if (q <= 0).any():
        return None, None
    p = q * t
    return q, p / p.sum()


def analyse(ev, M, w=None, start=0, target=-1, kt=None, bootstrap=200, seed=1) -> dict:
    n = len(M)
    ev = np.asarray(ev, dtype=np.float64)
    ev = ev.reshape(len(ev), -1) if len(ev) else np.zeros((0, 4))
    w = np.ones(len(ev)) if w is None else np.asarray(w, dtype=np.float64)
    start, target = start % n, target % n
    K, t, cnt = rates(ev, n, w)
    m = mfpt(K, t, target)
    rng, by, bs = np.random.default_rng(seed), [np.flatnonzero(ev[:, 0] == i) for i in range(n)], []
    for _ in range(bootstrap):
        ix = np.concatenate([rng.choice(b, len(b)) for b in by if len(b)]).astype(int) if len(ev) else np.zeros(0, int)
        k, u, _ = rates(ev[ix], n, w[ix])
        bs.append(mfpt(k, u, target))
    bs = np.array(bs)
    q, p = stationary(K, t)
    mem = []
    for i in range(n):                                        # does the way out depend on the way in?
        row = [None, None]
        for k, side in enumerate((-1, 1)):
            m_ = (ev[:, 0] == i) & (np.sign(ev[:, 3] - i) == side) if ev.shape[1] > 3 else np.zeros(len(ev), bool)
            if m_.any() and 0 < i < n - 1:
                u = float((w[m_] * (ev[m_, 1] > i)).sum() / w[m_].sum())
                row[k] = [u, float(np.sqrt((w[m_] ** 2 * ((ev[m_, 1] > i) - u) ** 2).sum()) / w[m_].sum())]
        mem.append(row)
    nn = lambda a: None if a is None else [None if not np.isfinite(v) else float(v) for v in a]      # noqa: E731
    ok = [np.isfinite(bs[:, i]) for i in range(n)] if len(bs) else []
    return {"milestones": [float(v) for v in M], "passages": cnt.tolist(), "K": K.tolist(), "t": nn(t), "target": target, "mfpt": nn(m),
            "mfpt_se": nn([np.std(bs[o, i], ddof=1) if o.sum() > 1 else np.nan for i, o in enumerate(ok)]) if len(bs) else None,
            "up_after_below_above": mem, "from": start, "mfpt_from": nn([m[start]])[0], "q": nn(q), "p": nn(p), "F": None if p is None or kt is None else nn(-kt * np.log(p / p.max()))}


def main(argv=None) -> int:
    from .opes_dg import read_colvar
    from .umbrella import KB
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--milestones", default=None, help="a,b,... (use --milestones=-1,0,1)")
    ap.add_argument("--cv", default=None)
    ap.add_argument("--shots", default=None)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--to", dest="target", type=int, default=-1)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--dt-ps", type=float, default=None)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    kt = None if a.temperature is None else KB * a.temperature
    if (a.shots is None) == (not a.runs):
        raise SystemExit("run directories with --cv, or --shots")
    if a.shots:
        d = json.load(open(os.path.join(a.shots, "passages.json")))
        r = analyse(d["passages"], d["milestones"], d["weights"], a.start, a.target, kt, a.bootstrap, a.seed)
        r["shots"] = d["shots"]
    else:
        if a.cv is None or a.milestones is None:
            raise SystemExit("run directories need --cv and --milestones")
        M = [float(v) for v in a.milestones.split(",")]
        if len(M) < 2 or any(y <= x for x, y in zip(M, M[1:])):
            raise SystemExit("--milestones: at least two values, rising")
        ev, cut, multi = [], 0, 0
        for src in a.runs:
            names, data = read_colvar(src if os.path.isfile(src) else os.path.join(src, "colvar.dat"))
            if "time_ps" not in names and a.dt_ps is None:
                raise SystemExit(f"{src}: no time_ps column, pass --dt-ps")
            t = data[:, names.index("time_ps")] if "time_ps" in names else np.arange(len(data)) * a.dt_ps
            e, c = passages(t, data[:, names.index(a.cv)], M)
            ev += e
            cut, multi = cut + c["cut"], multi + c["multi"]
        r = analyse(ev, M, None, a.start, a.target, kt, a.bootstrap, a.seed)
        r.update(cut=cut, multi=multi)
    txt = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
