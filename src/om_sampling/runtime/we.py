"""Weighted ensemble in one process (2026-12-16, TODOLIST 1215 H22; minimal in-process form of 2.0 plan Pillar 3:
clones are State copies between resident Contexts, no restart).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.we CONFIG OUTDIR [--iterations N]

CONFIG is an api config (system loader, cvs, run:; biases ignored: WE runs unbiased dynamics) plus a `we:` block:
    we: {cv: x, edges: [e_1, ..., e_m], per_bin: 4, tau: 500, iterations: 100, target: "B:x=0.4,2", seed: 1,
         threads: 1}
Bins: (-inf, e_1), [e_1, e_2), ..., [e_m, inf) along `cv`. Walkers start as per_bin copies of the loader's positions
with weight 1/per_bin each and Maxwell-Boltzmann velocities (seed run.seed + k). One iteration: every walker runs
`tau` steps (its own Context; integrator seeds run.seed + k for slot k; threads > 1 concurrent on CUDA / OpenCL only),
then
  1. recycling (steady state): a walker whose CV point is inside `target` (opes_dg.parse_state box) adds its weight to
     the iteration's flux and restarts from the initial positions (fresh velocities, same weight);
  2. resampling per occupied bin to per_bin walkers (Huber & Kim 1996): while fewer, split the heaviest walker in two
     halves (copy of its State); while more, merge the two lightest: the survivor is chosen with probability
     proportional to weight (seeded numpy RNG) and takes the summed weight.
Weights sum to 1 throughout (checked to 1e-12). Rate estimate: flux into the target per unit time = mean over
iterations (after --discard) of flux / (tau * timestep) (ps^-1); also the weight per bin per iteration.
Output OUTDIR: we.json (per iteration: flux, walkers, weight per bin; summary), checkpoint/ (after every iteration:
State XML per walker, weights, the resampling RNG state, iteration) - rerunning the command resumes from the last
completed iteration. The integrators' random streams start afresh in a resumed process (they live in the Contexts,
not in the States), so a resumed run is a valid continuation, not a bitwise copy of an uninterrupted one.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np


def _nm(v):
    import openmm.unit as u
    if isinstance(v, u.Quantity) or (len(v) and isinstance(v[0], u.Quantity)):
        return v
    return np.asarray(v, dtype=np.float64) * u.nanometer


class WE:
    def __init__(self, config_path: str, outdir: str):
        from ..analysis.opes_dg import parse_state
        from ..spec.config import load_config
        from .api import Job
        cfg = load_config(config_path)
        w = dict(cfg.extra.get("we") or {})
        unknown = set(w) - {"cv", "edges", "per_bin", "tau", "iterations", "target", "seed", "threads"}
        if unknown:
            raise ValueError(f"we: unknown keys {sorted(unknown)}")
        self.cv, self.edges = w["cv"], [float(e) for e in w["edges"]]
        if sorted(self.edges) != self.edges or len(set(self.edges)) != len(self.edges):
            raise ValueError("we.edges must be strictly increasing")
        self.per_bin, self.tau = int(w.get("per_bin", 4)), int(w["tau"])
        self.iterations, self.seed, self.threads = int(w.get("iterations", 100)), int(w.get("seed", 1)), int(w.get("threads", 1))
        self.target = parse_state(w["target"])[1]
        cfg = dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items() if k not in ("sidecar", "we")})
        self.job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
        self.ro, self.outdir = self.job.run_opts, outdir
        if self.threads > 1 and self.ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError("we.threads > 1 only on CUDA / OpenCL (Reference / CPU Langevin random numbers are shared)")

    def _bin(self, x: float) -> int:
        return int(np.searchsorted(self.edges, x, side="right"))

    def _setup(self):
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        ro, job = self.ro, self.job
        self.pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        if self.cv not in self.pa.cv_names:
            raise ValueError(f"we.cv {self.cv!r} not in the CVs {self.pa.cv_names}")
        for cv, _, _ in self.target:
            if cv not in self.pa.cv_names:
                raise ValueError(f"we.target CV {cv!r} not in the CVs {self.pa.cv_names}")
        self.plat = mm.Platform.getPlatformByName(ro["platform"])
        self.props = {"Precision": ro["precision"]} if self.plat.getName() in ("CUDA", "OpenCL") else {}
        self.pool_ctx = []                                   # Contexts grow on demand (one per walker slot)
        self.u, self.mm = u, mm

    def _ctx(self, k: int):
        while len(self.pool_ctx) <= k:
            ro, u, mm = self.ro, self.u, self.mm
            integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                                ro["timestep_ps"] * u.picoseconds)
            integ.setRandomNumberSeed(ro["seed"] + len(self.pool_ctx))
            c = mm.Context(self.job.system, integ, self.plat, self.props)
            if self.job.box is not None:
                c.setPeriodicBoxVectors(*_nm(self.job.box))
            c.setPositions(_nm(self.job.positions))
            self.pool_ctx.append(c)
        return self.pool_ctx[k]

    def _fresh(self, k: int, vseed: int):
        c = self._ctx(k)
        if self.job.box is not None:
            c.setPeriodicBoxVectors(*_nm(self.job.box))
        c.setPositions(_nm(self.job.positions))
        c.setVelocitiesToTemperature(self.ro["temperature_K"] * self.u.kelvin, vseed)
        return c.getState(getPositions=True, getVelocities=True)

    def _cvs(self, k: int) -> dict:
        return dict(zip(self.pa.cv_names, self.pa.cv_values(self._ctx(k))))

    def run(self, iterations: int | None = None) -> dict:
        n_it = int(iterations if iterations is not None else self.iterations)
        self._setup()
        mm = self.mm
        ck = os.path.join(self.outdir, "checkpoint")
        os.makedirs(ck, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        st_path = os.path.join(ck, "state.json")
        vcount = 0                                           # velocity seeds used for fresh starts
        if os.path.exists(st_path):
            st = json.load(open(st_path))
            it0, weights, log = st["iteration"], st["weights"], st["log"]
            rng.bit_generator.state = st["rng"]
            vcount = st["vcount"]
            states = [mm.XmlSerializer.deserialize(open(os.path.join(ck, f"w{k}.xml")).read())
                      for k in range(len(weights))]
        else:
            it0, log = 0, []
            weights = [1.0 / self.per_bin] * self.per_bin
            states = []
            for k in range(self.per_bin):
                states.append(self._fresh(k, self.ro["seed"] + 1000000 + vcount))
                vcount += 1
        dt = float(self.ro["timestep_ps"])
        pool = None
        if self.threads > 1:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(self.threads)
        for it in range(it0, n_it):
            for k, s in enumerate(states):                   # load walker k into slot k
                self._ctx(k).setState(s)
            ctxs = [self._ctx(k) for k in range(len(states))]
            if pool is None:
                for c in ctxs:
                    c.getIntegrator().step(self.tau)
            else:
                list(pool.map(lambda c: c.getIntegrator().step(self.tau), ctxs))
            states = [c.getState(getPositions=True, getVelocities=True) for c in ctxs]
            vals = [self._cvs(k) for k in range(len(states))]
            flux = 0.0
            for k, v in enumerate(vals):                     # recycling
                if all(lo <= v[cv] <= hi for cv, lo, hi in self.target):
                    flux += weights[k]
                    states[k] = self._fresh(k, self.ro["seed"] + 1000000 + vcount)
                    vcount += 1
                    vals[k] = self._cvs(k)
            bins = [self._bin(v[self.cv]) for v in vals]
            new_s, new_w, new_b = [], [], []
            for b in sorted(set(bins)):                      # Huber-Kim split / merge per occupied bin
                ids = [k for k in range(len(states)) if bins[k] == b]
                ws = [weights[k] for k in ids]
                ss = [states[k] for k in ids]
                while len(ss) < self.per_bin:
                    j = int(np.argmax(ws))
                    ws[j] *= 0.5
                    ws.append(ws[j])
                    ss.append(ss[j])
                while len(ss) > self.per_bin:
                    o = np.argsort(ws)[:2]
                    i, j = int(o[0]), int(o[1])
                    tot = ws[i] + ws[j]
                    keep, drop = (i, j) if rng.random() < ws[i] / tot else (j, i)
                    ws[keep] = tot
                    del ws[drop], ss[drop]
                new_s += ss
                new_w += ws
                new_b += [b] * len(ss)
            states, weights = new_s, new_w
            if abs(sum(weights) - 1.0) > 1e-12:
                raise RuntimeError(f"weights sum to {sum(weights)!r} after iteration {it}")
            per_bin_w = {}
            for b, wgt in zip(new_b, new_w):
                per_bin_w[str(b)] = per_bin_w.get(str(b), 0.0) + wgt
            log.append({"iteration": it + 1, "flux": flux, "walkers": len(states), "weight_per_bin": per_bin_w})
            for k, s in enumerate(states):                   # checkpoint (atomic per file, state.json last)
                p = os.path.join(ck, f"w{k}.xml")
                with open(p + ".tmp", "w") as fh:
                    fh.write(mm.XmlSerializer.serialize(s))
                os.replace(p + ".tmp", p)
            with open(st_path + ".tmp", "w") as fh:
                json.dump({"iteration": it + 1, "weights": weights, "rng": rng.bit_generator.state, "vcount": vcount,
                           "log": log}, fh)
            os.replace(st_path + ".tmp", st_path)
        if pool is not None:
            pool.shutdown()
        rates = [e["flux"] / (self.tau * dt) for e in log]
        out = {"iterations": len(log), "tau_steps": self.tau, "timestep_ps": dt, "edges": self.edges,
               "per_bin": self.per_bin, "rate_per_ps_mean": float(np.mean(rates)) if rates else None, "log": log}
        with open(os.path.join(self.outdir, "we.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--iterations", type=int, default=None)
    a = ap.parse_args(argv)
    r = WE(a.config, a.outdir).run(a.iterations)
    print(json.dumps({k: v for k, v in r.items() if k != "log"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
