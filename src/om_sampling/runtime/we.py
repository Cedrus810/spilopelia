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
Several bin coordinates (2026-12-22, plan 12-16 ticket T146): instead of cv / edges,
    bins: [{cv: x, edges: [...]}, {cv: y, edges: [...]}]      product bins, keys "i,j" (one entry = the 1-D form, key "i")
Genealogy: OUTDIR/walkers.jsonl, one line per iteration, for the walkers after resampling: parent (index in the previous
line; line 0 = the starting walkers), weight, bin, root, source, and "arrived": the walkers that reached the target in this
iteration (index in the previous line, weight, root, source). analysis.we --trace follows a walker back to its start.
  root    the independent start a walker descends from: one per initial copy, a new one for every recycled walker. Clones
          share it, so events of one root are not independent repeats.
  source  the state of `sources: ["A:x=-2,-0.4", "C:y=1,2"]` the walker's history visited last ("" = none yet; checked at
          the end of every iteration). The flux of an iteration is also given per source and per root.
Placement and timing (T147): devices: [0, 1] puts slot k on devices[k % n] (CUDA / OpenCL; default the platform's choice);
Contexts are built once and stay, clones are State copies through the host. "timing" per iteration, seconds: load (setState),
step (the slowest walker sets it), read (getState + CVs), resample, checkpoint.
Output OUTDIR: we.json (per iteration: flux, walkers, weight per bin; summary), checkpoint/ (every we.checkpoint_every
iterations, default 1, and at the end: state.json = weights, the resampling RNG state, iteration, and the name of the one file with
the States) - rerunning the command resumes from the last checkpoint. On NFS or with short tau, raise checkpoint_every: writing
the States can take longer than the MD (see "timing"). The integrators' random streams start afresh in a resumed process (they live in the Contexts,
not in the States), so a resumed run is a valid continuation, not a bitwise copy of an uninterrupted one.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time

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
        unknown = set(w) - {"cv", "edges", "per_bin", "tau", "iterations", "target", "seed", "threads", "bins",
                            "sources", "devices", "checkpoint_every"}
        if unknown:
            raise ValueError(f"we: unknown keys {sorted(unknown)}")
        if ("bins" in w) == ("cv" in w):
            raise ValueError("we: give either cv + edges or bins: [{cv, edges}, ...]")
        self.bins = [(b["cv"], [float(e) for e in b["edges"]]) for b in (w["bins"] if "bins" in w else [w])]
        if not self.bins or len({c for c, _ in self.bins}) != len(self.bins):
            raise ValueError("we.bins: one entry per CV, at least one")
        if any(sorted(e) != e or len(set(e)) != len(e) for _, e in self.bins):
            raise ValueError("we.edges must be strictly increasing")
        self.sources = [parse_state(s) for s in w.get("sources") or ()]
        self.devices = [int(d) for d in w.get("devices") or ()]
        self.per_bin, self.tau = int(w.get("per_bin", 4)), int(w["tau"])
        self.iterations, self.seed, self.threads = int(w.get("iterations", 100)), int(w.get("seed", 1)), int(w.get("threads", 1))
        self.ck_every = int(w.get("checkpoint_every", 1))
        if self.ck_every < 1:
            raise ValueError("we.checkpoint_every must be >= 1 (iterations)")
        self.target = parse_state(w["target"])[1]
        cfg = dataclasses.replace(cfg, biases=(), extra={k: v for k, v in cfg.extra.items() if k not in ("sidecar", "we")})
        self.job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
        self.ro, self.outdir = self.job.run_opts, outdir
        if self.devices and self.ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError("we.devices only on CUDA / OpenCL")
        if self.threads > 1 and self.ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError("we.threads > 1 only on CUDA / OpenCL (Reference / CPU Langevin random numbers are shared)")

    def _bin(self, v: dict) -> tuple:
        return tuple(int(np.searchsorted(e, v[cv], side="right")) for cv, e in self.bins)

    def _source(self, v: dict, old: str) -> str:
        """the last visited source state (the first match in the config's order)"""
        for name, box in self.sources:
            if all(lo <= v[cv] <= hi for cv, lo, hi in box):
                return name
        return old

    @staticmethod
    def _key(b: tuple) -> str:
        return ",".join(str(i) for i in b)

    def _setup(self):
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        ro, job = self.ro, self.job
        self.pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        for cv, _ in self.bins:
            if cv not in self.pa.cv_names:
                raise ValueError(f"we.cv {cv!r} not in the CVs {self.pa.cv_names}")
        for cv, _, _ in self.target + [t for _, box in self.sources for t in box]:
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
            props = dict(self.props)
            if self.devices:
                props["DeviceIndex"] = str(self.devices[len(self.pool_ctx) % len(self.devices)])
            c = mm.Context(self.job.system, integ, self.plat, props)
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

    def _checkpoint(self, ck: str, states: list, st: dict):
        """States of one iteration in a new file, then state.json, which names it, then the older States file goes: at any
        moment state.json and the States it names are of the same iteration. Clones (the same State) are stored once."""
        first, index = {}, []
        for s in states:
            index.append(first.setdefault(id(s), len(first)))
        uniq = {i: s for s, i in zip(states, index)}
        name = f"states_{st['iteration']}.json"
        for path, obj in ((os.path.join(ck, name), [self.mm.XmlSerializer.serialize(uniq[i]) for i in range(len(uniq))]),
                          (os.path.join(ck, "state.json"), dict(st, states=name, state_index=index))):
            with open(path + ".tmp", "w") as fh:
                json.dump(obj, fh)
            os.replace(path + ".tmp", path)
        for f in os.listdir(ck):
            if f.startswith("states_") and f != name:
                os.remove(os.path.join(ck, f))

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
            if "states" in st:
                uniq = [mm.XmlSerializer.deserialize(x) for x in json.load(open(os.path.join(ck, st["states"])))]
                states = [uniq[i] for i in st["state_index"]]
            else:                                                         # written before 2026-12-22: one file per walker
                states = [mm.XmlSerializer.deserialize(open(os.path.join(ck, f"w{k}.xml")).read())
                          for k in range(len(weights))]
            roots = st.get("roots") or list(range(len(weights)))          # a checkpoint from before T146 has neither
            srcs = st.get("sources") or [""] * len(weights)
            n_root = st.get("n_root", len(weights))
            gen = os.path.join(self.outdir, "walkers.jsonl")
            if os.path.exists(gen):                                       # lines after the checkpoint: done again
                keep = [ln for ln in open(gen) if ln.endswith("\n") and json.loads(ln)["iteration"] <= it0]
                with open(gen + ".tmp", "w") as fh:
                    fh.writelines(keep)
                os.replace(gen + ".tmp", gen)
        else:
            it0, log = 0, []
            weights = [1.0 / self.per_bin] * self.per_bin
            states = []
            for k in range(self.per_bin):
                states.append(self._fresh(k, self.ro["seed"] + 1000000 + vcount))
                vcount += 1
            v0 = self._cvs(0)
            roots, n_root, srcs = list(range(self.per_bin)), self.per_bin, [self._source(v0, "")] * self.per_bin
            with open(os.path.join(self.outdir, "walkers.jsonl"), "w") as fh:
                fh.write(json.dumps({"iteration": 0, "parent": [None] * self.per_bin, "weight": weights,
                                     "bin": [self._key(self._bin(v0))] * self.per_bin, "root": roots, "source": srcs,
                                     "arrived": []}) + "\n")
        dt = float(self.ro["timestep_ps"])
        pool, timing = None, []
        if self.threads > 1:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(self.threads)
        for it in range(it0, n_it):
            t = [time.perf_counter()]
            for k, s in enumerate(states):                   # load walker k into slot k
                self._ctx(k).setState(s)
            ctxs = [self._ctx(k) for k in range(len(states))]
            t.append(time.perf_counter())
            if pool is None:
                for c in ctxs:
                    c.getIntegrator().step(self.tau)
            else:
                list(pool.map(lambda c: c.getIntegrator().step(self.tau), ctxs))
            t.append(time.perf_counter())
            states = [c.getState(getPositions=True, getVelocities=True) for c in ctxs]
            vals = [self._cvs(k) for k in range(len(states))]
            t.append(time.perf_counter())
            flux, by_source, by_root, arrived = 0.0, {}, {}, []
            srcs = [self._source(v, s) for v, s in zip(vals, srcs)]
            for k, v in enumerate(vals):                     # recycling
                if all(lo <= v[cv] <= hi for cv, lo, hi in self.target):
                    flux += weights[k]
                    arrived.append({"parent": k, "weight": weights[k], "root": roots[k], "source": srcs[k]})
                    by_source[srcs[k]] = by_source.get(srcs[k], 0.0) + weights[k]
                    by_root[str(roots[k])] = by_root.get(str(roots[k]), 0.0) + weights[k]
                    roots[k], n_root = n_root, n_root + 1
                    states[k] = self._fresh(k, self.ro["seed"] + 1000000 + vcount)
                    vcount += 1
                    vals[k] = self._cvs(k)
                    srcs[k] = self._source(vals[k], "")
            bins = [self._bin(v) for v in vals]
            new_s, new_w, new_b, new_p = [], [], [], []
            for b in sorted(set(bins)):                      # Huber-Kim split / merge per occupied bin
                ids = [k for k in range(len(states)) if bins[k] == b]
                ws = [weights[k] for k in ids]
                ss = [states[k] for k in ids]
                ps = list(ids)                                # parent of each walker, carried through split and merge
                while len(ss) < self.per_bin:
                    j = int(np.argmax(ws))
                    ws[j] *= 0.5
                    ws.append(ws[j])
                    ss.append(ss[j])
                    ps.append(ps[j])
                while len(ss) > self.per_bin:
                    o = np.argsort(ws)[:2]
                    i, j = int(o[0]), int(o[1])
                    tot = ws[i] + ws[j]
                    keep, drop = (i, j) if rng.random() < ws[i] / tot else (j, i)
                    ws[keep] = tot
                    del ws[drop], ss[drop], ps[drop]
                new_s += ss
                new_w += ws
                new_b += [b] * len(ss)
                new_p += ps
            states, weights = new_s, new_w
            roots, srcs = [roots[p] for p in new_p], [srcs[p] for p in new_p]
            if abs(sum(weights) - 1.0) > 1e-12:
                raise RuntimeError(f"weights sum to {sum(weights)!r} after iteration {it}")
            per_bin_w = {}
            for b, wgt in zip(new_b, new_w):
                per_bin_w[self._key(b)] = per_bin_w.get(self._key(b), 0.0) + wgt
            log.append({"iteration": it + 1, "flux": flux, "walkers": len(states), "weight_per_bin": per_bin_w,
                        "flux_by_source": by_source, "flux_by_root": by_root})
            t.append(time.perf_counter())
            with open(os.path.join(self.outdir, "walkers.jsonl"), "a") as fh:
                fh.write(json.dumps({"iteration": it + 1, "parent": new_p, "weight": weights, "bin": [self._key(b) for b in new_b],
                                     "root": roots, "source": srcs, "arrived": arrived}) + "\n")
            if (it + 1) % self.ck_every == 0 or it + 1 == n_it:
                self._checkpoint(ck, states, {"iteration": it + 1, "weights": weights, "rng": rng.bit_generator.state, "vcount": vcount,
                                              "roots": roots, "sources": srcs, "n_root": n_root, "log": log})
            t.append(time.perf_counter())
            timing.append(dict(zip(("load", "step", "read", "resample", "checkpoint"), np.diff(t).round(6).tolist()),
                               iteration=it + 1))
        if pool is not None:
            pool.shutdown()
        rates = [e["flux"] / (self.tau * dt) for e in log]
        out = {"iterations": len(log), "tau_steps": self.tau, "timestep_ps": dt,
               **({"edges": self.bins[0][1]} if len(self.bins) == 1 else {}),
               "bins": [{"cv": c, "edges": e} for c, e in self.bins], "devices": self.devices,
               "timing_this_session": timing,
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
    print(json.dumps({k: v for k, v in r.items() if k not in ("log", "timing_this_session")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
