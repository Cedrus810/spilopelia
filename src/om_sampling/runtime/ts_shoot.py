"""Transition-state candidates from a Markov model, tested by committor shooting (2026-12-23, TODOLIST 21).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.ts_shoot CONFIG OUTDIR --runs RUN_DIR [...] --cvs x[,y] --lag 10
        --A "A:x=lo,hi" --B "B:x=lo,hi" --shots 32 [--points 20] [--window 0.1] [--states 50] [--grid] [--separate L] [--top PDB]
        [--max-steps 20000] [--check-every 50] [--threads 1] [--discard 0.1] [--seed 1] [--pick-only]

1. analysis.tpt on the unbiased runs gives q+ (probability to reach B before A) of every microstate and the net reactive flux through it.
2. Candidates: saved frames in microstates with |q+ - 0.5| <= --window; a microstate is drawn with probability ~ the flux through it, then one of its frames;
   frames of the same run closer than --separate rows (default --lag) to one already taken are skipped. Fewer than --points may come out. A frame is saved if the run
   directory has frames.npy (runtime.adaptive) or a trajectory.dcd with a frame at the row's step (all atoms).
3. runtime.committor shoots --shots unbiased runs with fresh velocities from each (CONFIG: system, CVs, run options), ending in A or B (the boxes above, in the CVs of
   CONFIG) or undecided after --max-steps. Candidate k uses the seeds run.seed + k * shots onwards.

OUTDIR/candidates.npy (nm), candidates.json, point<k>/committor.json, and ts_shoot.json with, per candidate: q_model, n_A, n_B, undecided share, p_B, its 95 % Wilson
interval, whether that reaches into 0.5 +- window ("transition_state"; null without a decided shot), z = (p_B - q_model) / sqrt(q (1 - q) / n). Candidates whose shooting
failed stay in with "error". Overall: chi2 = mean z^2 (about 1 if the model's q+ holds for the single structures and not only on average over a microstate). A rerun
keeps finished candidates. No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np


def wilson(k, n, z=1.959963984540054):
    """95 % interval of a share k / n"""
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


class Saved:
    """coordinates of the rows of one run directory"""

    def __init__(self, run_dir, top=None):
        from ..analysis.opes_dg import read_colvar
        self.dir, self.top = run_dir, top
        names, data = read_colvar(os.path.join(run_dir, "colvar.dat"))
        self.step = data[:, names.index("step")].astype(int) if "step" in names else np.arange(len(data))
        self.npy, self.dcd = os.path.join(run_dir, "frames.npy"), os.path.join(run_dir, "trajectory.dcd")
        if os.path.exists(self.npy):
            self.frame = np.arange(len(data))
        elif os.path.exists(self.dcd):
            import struct
            with open(self.dcd, "rb") as fh:
                n, first, every, _ = struct.unpack("<4i", fh.read(24)[8:24])
            k = (self.step - first) // max(every, 1)
            self.frame = np.where(((self.step - first) % max(every, 1) == 0) & (k >= 0) & (k < n), k, -1)
        else:
            self.frame = np.full(len(data), -1)

    def load(self, row):
        """(positions nm, box or None)"""
        if os.path.exists(self.npy):
            b = os.path.join(self.dir, "boxes.npy")
            return np.array(np.load(self.npy, mmap_mode="r")[row], dtype=np.float64), np.array(np.load(b)[row], dtype=np.float64) if os.path.exists(b) else None
        import mdtraj as md
        if self.top is None:
            raise ValueError(f"{self.dcd}: --top is needed to read it")
        t = md.load_frame(self.dcd, int(self.frame[row]), top=self.top)
        return t.xyz[0].astype(np.float64), None if t.unitcell_vectors is None else t.unitcell_vectors[0].astype(np.float64)


def pick(m, saved, points, window, separate, seed) -> list:
    """[{run, row, q_model, microstate, flux_share}] from tpt.model's dict (frames of m['dtrajs'][r] start at row m['first'][r])"""
    from ..analysis.tpt import committors, flux
    qp, qm = committors(m["T"], m["pi"], m["a"], m["b"])
    f = flux(m["T"], m["pi"], qp, qm)
    total, through = f[m["a"]].sum(), np.maximum(f.sum(0), f.sum(1))
    near = np.flatnonzero((np.abs(qp - 0.5) <= window) & ~m["a"] & ~m["b"])
    pool = {}
    for r, d in enumerate(m["dtrajs"]):
        ok = saved[r].frame[m["first"][r]:] >= 0
        for i in near:
            for j in np.flatnonzero((d == m["keep"][i]) & ok):
                pool.setdefault(int(i), []).append((r, int(j) + m["first"][r]))
    if not pool:
        mid = np.flatnonzero(~m["a"] & ~m["b"])
        close = sorted(float(q) for q in qp[mid[np.argsort(np.abs(qp[mid] - 0.5))[:3]]])
        raise ValueError(f"no saved frame in a microstate with q+ within {window} of 0.5; microstates in the window: {len(near)}, q+ closest to it: {close}")
    rng, out, taken = np.random.default_rng(seed), [], []
    pool = {i: [v[k] for k in rng.permutation(len(v))] for i, v in pool.items()}
    while pool and len(out) < points:
        ids = sorted(pool)
        p = through[ids] + 1e-300
        i = int(rng.choice(ids, p=p / p.sum()))
        r, row = pool[i].pop()
        if not pool[i]:
            del pool[i]
        if any(r == a and abs(row - b) < separate for a, b in taken):
            continue
        taken.append((r, row))
        out.append({"run": r, "row": row, "microstate": int(m["keep"][i]), "q_model": float(qp[i]), "flux_share": float(through[i] / total)})
    return out


def compare(c, r, window) -> dict:
    """one candidate + its committor.json"""
    n, q = r["n_A"] + r["n_B"], c["q_model"]
    ci = wilson(r["n_B"], n)
    return {**c, "n_A": r["n_A"], "n_B": r["n_B"], "undecided": r["undecided"] / r["shots"], "p_B": r["p_B"], "p_B_95": ci,
            "transition_state": None if ci is None else bool(ci[0] <= 0.5 + window and ci[1] >= 0.5 - window),
            "z": None if not n else (r["p_B"] - q) / math.sqrt(q * (1 - q) / n)}


def run(config, outdir, runs, cvs, lag, a_box, b_box, shots, points=20, window=0.1, states=50, grid=False, separate=None, top=None, max_steps=20000,
        check_every=50, threads=1, discard=0.1, seed=1, pick_only=False) -> dict:
    from ..analysis.tpt import biased, model
    os.makedirs(outdir, exist_ok=True)
    cj, cn = os.path.join(outdir, "candidates.json"), os.path.join(outdir, "candidates.npy")
    if not os.path.exists(cj):
        saved = [Saved(d, top) for d in runs]
        c = pick(model(runs, cvs, states, lag, a_box, b_box, discard, grid, seed), saved, points, window, lag if separate is None else separate, seed)
        xs, bs = zip(*[saved[q["run"]].load(q["row"]) for q in c])
        for q in c:
            q.update(step=int(saved[q["run"]].step[q["row"]]), run=str(runs[q["run"]]))
        np.save(cn, np.array(xs))
        if bs[0] is not None:
            np.save(os.path.join(outdir, "candidates.boxes.npy"), np.array(bs))
        with open(cj, "w") as fh:
            json.dump(c, fh, indent=1)
    c, x = json.load(open(cj)), np.load(cn)
    b = os.path.join(outdir, "candidates.boxes.npy")
    b = np.load(b) if os.path.exists(b) else None
    res = []
    if not pick_only:
        import dataclasses

        from ..spec.config import dump_config, load_config
        from .committor import shoot
        cfg = load_config(config)
        ro = dict(cfg.extra.get("run") or {})
        from .path_start import frame_record
        for k, q in enumerate(c):
            d = os.path.join(outdir, f"point{k}")
            f = os.path.join(d, "committor.json")
            try:
                own = os.path.join(d, "config.yaml")
                if not os.path.exists(f):                     # its own seeds: with the same noise, neighbouring candidates would all end alike
                    os.makedirs(d, exist_ok=True)
                    dump_config(dataclasses.replace(cfg, extra={**cfg.extra, "run": {**ro, "seed": int(ro.get("seed", 20261025)) + k * shots}}), own)
                r = json.load(open(f)) if os.path.exists(f) else shoot(own, d, shots, a_box, b_box, max_steps, check_every, threads, positions=x[k],
                                                                       box_nm=None if b is None else b[k], start=frame_record(cn, k))
                res.append(compare(q, r, window))
            except Exception as e:                            # e.g. NaN coordinates in a strained frame: the candidate stays in the list
                res.append({**q, "p_B": None, "transition_state": None, "z": None, "error": f"{type(e).__name__}: {e}"})
    z = [r["z"] for r in res if r["z"] is not None]
    out = {"A": a_box, "B": b_box, "window": window, "shots": shots, "candidates": res or c, "biased_runs": biased(runs), "decided": len(z),
           "failed": sum("error" in r for r in res), "transition_states": sum(r["transition_state"] is True for r in res) if res else None,
           "chi2": float(np.mean(np.square(z))) if z else None}
    with open(os.path.join(outdir, "ts_shoot.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    from ..analysis.opes_dg import parse_state
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cvs", required=True)
    ap.add_argument("--lag", type=int, required=True)
    ap.add_argument("--A", dest="a", required=True)
    ap.add_argument("--B", dest="b", required=True)
    ap.add_argument("--shots", type=int, default=32)
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--window", type=float, default=0.1)
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--separate", type=int, default=None)
    ap.add_argument("--top", default=None)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--check-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--discard", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pick-only", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.config, a.outdir, a.runs, [c.strip() for c in a.cvs.split(",")], a.lag, parse_state(a.a)[1], parse_state(a.b)[1], a.shots, a.points, a.window, a.states,
            a.grid, a.separate, a.top, a.max_steps, a.check_every, a.threads, a.discard, a.seed, a.pick_only)
    print(json.dumps({k: v for k, v in r.items() if k != "candidates"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
