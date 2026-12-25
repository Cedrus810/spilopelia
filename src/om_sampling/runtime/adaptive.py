"""Adaptive sampling: rounds of short unbiased trajectories, each started where the earlier ones have seen least (2026-12-23, TODOLIST 22).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.adaptive CONFIG OUTDIR

CONFIG is an api config (its biases are ignored) plus
    adaptive: {cvs: [phi, psi], rounds: 20, per_round: 8, steps: 5000, frame_every: 100, policy: counts, states: 50, lag: 5, seed: 1,
               coverage: {phi: [-3.1416, 3.1416, 30], psi: [-3.1416, 3.1416, 30]}}
The trajectories run one after another on one device. Round 0 starts from the config's positions; every later start is a frame saved before, with new
velocities. Starts, from k-means states (`states`) on `cvs` (periodic ones as cos / sin) over all frames so far:
  counts   a state with probability ~ 1 / (its number of frames), then any of its frames
  msm      a state with probability ~ its share in the variance of the slowest eigenvalue of the transition matrix at `lag` frames (Hinrichs and Pande 2007),
           counts if there is none yet
  random   any saved frame: the control with the same budget
coverage: bins per CV; after each round the share of bins visited is recorded.

OUTDIR/r<round>_<i>/: config.resolved.yaml and colvar.dat (row 0 = the start; analysis.msm / tpt read the directories), frames.npy (float32 nm, one per row),
boxes.npy, start.json (parent directory and row, seeds). OUTDIR/adaptive.json: starts and coverage per round. Running the same command again
goes on after the last finished trajectory.

The frames are NOT distributed as in equilibrium: starts were chosen on purpose. Populations come from a Markov model built on transitions inside the trajectories
(analysis.msm), never from counting frames. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

KEYS = {"cvs", "rounds", "per_round", "steps", "frame_every", "policy", "states", "lag", "seed", "coverage"}


def options(cfg) -> dict:
    a = dict(cfg.extra.get("adaptive") or {})
    if set(a) - KEYS or {"cvs", "rounds", "per_round", "steps", "frame_every"} - set(a):
        raise ValueError(f"adaptive: needs cvs, rounds, per_round, steps, frame_every; known keys {sorted(KEYS)}, got {sorted(a)}")
    a = {"policy": "counts", "states": 50, "lag": 1, "seed": 1, "coverage": {}, **a}
    names = [c.name for c in cfg.cvs]
    if set(a["cvs"]) - set(names) or set(a["coverage"]) - set(names):
        raise ValueError(f"adaptive: cvs and coverage must name CVs of the config {names}")
    if a["policy"] not in ("counts", "msm", "random"):
        raise ValueError("adaptive.policy must be counts, msm or random")
    if min(int(a[k]) for k in ("rounds", "per_round", "steps", "frame_every", "states", "lag")) < 1 or int(a["steps"]) % int(a["frame_every"]):
        raise ValueError("adaptive: numbers must be >= 1 and frame_every must divide steps")
    return a


def embed(X, periods):
    cols = []
    for j, p in enumerate(periods):
        cols += [np.cos(2 * np.pi * X[:, j] / p), np.sin(2 * np.pi * X[:, j] / p)] if p > 0 else [X[:, j]]
    return np.column_stack(cols)


def eigenvalue_shares(C) -> np.ndarray:
    """variance of the second eigenvalue of the row-normalised (C + 1/n) contributed by each row, as if one more sample were added there last
    (Hinrichs and Pande 2007): sum_j p_ij s_ij^2 - (sum_j p_ij s_ij)^2 over (w_i + 1), s_ij = d lambda / d p_ij"""
    n = len(C)
    a = C + 1.0 / n
    w = a.sum(1)
    P = a / w[:, None]
    val, R = np.linalg.eig(P)
    k = np.argsort(-np.real(val))[1]
    left = np.linalg.inv(R)[k]                                # left . right = 1
    s = np.real(np.outer(left, R[:, k]))
    v = np.maximum((P * s * s).sum(1) - (P * s).sum(1) ** 2, 0.0) / (w + 1.0)
    return v


def choose(trajs, periods, n, policy, states, lag, rng) -> list:
    """n starts [(trajectory, row, state, frames in that state)]; trajs = CV arrays (rows, d) whose row 0 is the start itself"""
    from ..analysis.msm import count_matrix, kmeans
    first = [0 if k == 0 else 1 for k in range(len(trajs))]   # row 0 of a later trajectory repeats its parent's frame
    where = [(t, r) for t, x in enumerate(trajs) for r in range(first[t], len(x))]
    if policy == "random":
        return [(*where[i], None, None) for i in rng.integers(len(where), size=n)]
    allx = embed(np.vstack(trajs), periods)
    lab, _ = kmeans((allx - allx.mean(0)) / (allx.std(0) + 1e-12), min(states, len(np.unique(allx, axis=0))), rng)
    at = np.cumsum([0] + [len(x) for x in trajs])
    d = [lab[a:b] for a, b in zip(at, at[1:])]
    flat = np.array([d[t][r] for t, r in where])
    cnt = np.bincount(flat, minlength=lab.max() + 1).astype(float)
    p = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1.0), 0.0)
    if policy == "msm" and len(cnt) > 1:
        v = eigenvalue_shares(count_matrix(d, len(cnt), lag)) * (cnt > 0)
        p = v if np.isfinite(v).all() and v.sum() > 0 else p
    out = []
    for s in rng.choice(len(p), size=n, p=p / p.sum()):
        out.append((*where[int(rng.choice(np.flatnonzero(flat == s)))], int(s), int(cnt[s])))
    return out


def covered(X, names, spec, periods) -> float | None:
    if not spec:
        return None
    ix, size = [], 1
    ok = np.ones(len(X), dtype=bool)
    for cv, (lo, hi, n) in spec.items():
        v = X[:, names.index(cv)]
        i = np.floor((v - lo) / (hi - lo) * n).astype(int)
        i = i % n if periods.get(cv, 0) > 0 and abs(hi - lo - periods[cv]) < 1e-3 * periods[cv] else i
        ok &= (i >= 0) & (i < n)
        ix.append(i)
        size *= int(n)
    return len(set(zip(*[i[ok].tolist() for i in ix]))) / size


def run(config_path, outdir) -> dict:
    from ..spec.config import dump_config, load_config
    from .shots import Shots
    cfg = load_config(config_path)
    a = options(cfg)
    s = Shots(cfg, outdir, drop=("adaptive",))
    names = s.names
    period = {c.name: c.period for c in s.job.config.cvs}
    use = [names.index(c) for c in a["cvs"]]
    n_per, seg = int(a["per_round"]), int(a["frame_every"])
    n_seg = int(a["steps"]) // seg
    dirs, cvs, rounds = [], [], []
    x0, box0 = s.initial()
    for r in range(int(a["rounds"])):
        rng = np.random.default_rng([int(a["seed"]), r])
        picks = [None] * n_per if r == 0 else choose([c[:, use] for c in cvs], [period[c] for c in a["cvs"]], n_per, a["policy"], int(a["states"]), int(a["lag"]), rng)
        starts = []
        for i, p in enumerate(picks):
            d = os.path.join(outdir, f"r{r}_{i}")
            k = r * n_per + i
            info = {"round": r, "index": k, "parent": None if p is None else os.path.basename(dirs[p[0]]), "parent_row": None if p is None else int(p[1]),
                    "state": None if p is None else p[2], "state_frames": None if p is None else p[3], "integrator_seed": s.seed + k, "velocity_seed": s.seed + 1000000 + k}
            starts.append(info)
            if not os.path.exists(os.path.join(d, "start.json")):       # written last: the trajectory is complete
                os.makedirs(d, exist_ok=True)
                if p is None:
                    x, box = x0, box0
                else:
                    x = np.load(os.path.join(dirs[p[0]], "frames.npy"), mmap_mode="r")[p[1]]
                    b = os.path.join(dirs[p[0]], "boxes.npy")
                    box = np.load(b)[p[1]] if os.path.exists(b) else box0
                s.new(info["integrator_seed"])
                s.set(x, box, velocity_seed=info["velocity_seed"])
                rows, xs, bs = [], [], []
                for q in range(n_seg + 1):
                    if q:
                        s.step(seg)
                    y, _, b = s.get()
                    rows.append([q * seg, q * seg * s.dt, *s.cvs()])
                    xs.append(np.asarray(y, dtype=np.float32))
                    bs.append(b)
                dump_config(s.cfg, os.path.join(d, "config.resolved.yaml"))
                np.savetxt(os.path.join(d, "colvar.dat"), rows, header="! FIELDS step time_ps " + " ".join(names), comments="#", fmt="%.12g")
                np.save(os.path.join(d, "frames.npy"), np.array(xs))
                if bs[0] is not None:
                    np.save(os.path.join(d, "boxes.npy"), np.array(bs, dtype=np.float32))
                with open(os.path.join(d, "start.json"), "w") as fh:
                    json.dump(info, fh)
            dirs.append(d)
            cvs.append(np.loadtxt(os.path.join(d, "colvar.dat"), comments="#", ndmin=2)[:, 2:])
        rounds.append({"round": r, "starts": starts, "steps_total": len(dirs) * int(a["steps"]), "coverage": covered(np.vstack(cvs), names, a["coverage"], period)})
        out = {"options": a, "cvs": names, "rounds": rounds, "note": "frames are not equilibrium-distributed (starts were chosen); use a Markov model"}
        with open(os.path.join(outdir, "adaptive.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir)
    print(json.dumps({"trajectories": sum(len(q["starts"]) for q in r["rounds"]), "steps": r["rounds"][-1]["steps_total"], "coverage": [q["coverage"] for q in r["rounds"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
