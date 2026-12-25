"""ADCG in one process: K replicas of one System that repel each other in a few CVs, while the replica at strength 0 stays unbiased and
the strengths are exchanged at no physical energy cost (ROADMAP v2 section 6; 12-18 design 5.1; 2026-12-22).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.adcg CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus
    adcg: {cvs: [z1, ...], length: 0.5 (or one per cv, in the CV's units), strengths: [0, 0.5, ...] (or {min: 0.5, max: 0.9, num: 8}: 0 and 7 even values, the 12-08 ladder),
           alpha: 16, exchange_every: 100, seed: 1, devices: [0, 1], threads: n (both as in runtime.reus)}
Joint potential: sum_i U(x_i) - alpha kT ln det M (bias/adcg.py), M_ij = c_i c_j k(z_i, z_j) off the diagonal. The kernel must see
the slow direction and little else: with ten extra fast dimensions in it the whole gain was lost (12-08 toy). A direction found in
readouts (analysis.events, analysis.tica) enters as a `combine` CV.

Dynamics: the repulsion depends on where all replicas are now, so it is never applied with old coordinates. Every integrator step the
CVs of all replicas are read at the same time, the gradient is set as the slope of a `linear` bias, and MiddleRESPA applies it as one
kick over the whole step. run.mts_slow_every k (default 1) puts k inner steps of timestep_ps / k below that kick, as in api.Job: steps,
segment_steps, exchange_every count outer steps. The config's other static biases sit in the same slow group and act on every replica.
With run.force_backend molink the repulsion and the static biases are one native force, and the adcg CVs are read each step as the
energies of native forces that no integrator group holds (one per CV); the coordinates stay on the GPU. The other CVs are evaluated
only when a row is written. With torch every CV is read from the coordinates every step.
Exchange: every exchange_every steps the replicas are paired at random and each pair swaps its strengths with probability
min(1, (det M' / det M)^alpha). Coordinates stay.

Output: slot<w>/colvar.dat (whichever replica holds strengths[w]; slot of strength 0 = an unbiased run in the config's static biases, its
config.resolved.yaml says so, and every analysis tool reads it), replica_slots.dat, adcg.json (acceptance, visits of each replica to
strength 0, mean ln det M), checkpoint/ (every run.checkpoint_every exchange rounds; rerunning the command resumes).
Slots with strength > 0 are NOT unbiased and their config says nothing about the repulsion: do not reweight them as if they were.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np

from ..bias.adcg import log_det, log_det_gradient
from ..spec.bias import STATIC_KINDS, BiasSpec
from ..spec.config import dump_config, load_config

KB = 0.0083144626
NAME = "adcgrepulsion"


def _options(cfg) -> dict:
    r = dict(cfg.extra.get("adcg") or {})
    unknown = set(r) - {"cvs", "length", "strengths", "alpha", "exchange_every", "seed", "devices", "threads"}
    missing = [k for k in ("cvs", "length", "strengths", "alpha", "exchange_every") if k not in r]
    if unknown or missing:
        raise ValueError(f"adcg: unknown keys {sorted(unknown)}, missing {missing}")
    names = {c.name for c in cfg.cvs}
    cvs = [str(c) for c in r["cvs"]]
    if not cvs or len(set(cvs)) != len(cvs) or set(cvs) - names:
        raise ValueError(f"adcg.cvs must name CVs of the config, each once; got {cvs}")
    l = [float(r["length"])] * len(cvs) if np.isscalar(r["length"]) else [float(v) for v in r["length"]]
    if len(l) != len(cvs) or not all(math.isfinite(v) and v > 0 for v in l):
        raise ValueError(f"adcg.length: one value > 0, or one per cv, got {r['length']!r}")
    s = r["strengths"]
    if isinstance(s, dict):
        if set(s) != {"min", "max", "num"} or int(s["num"]) < 2:
            raise ValueError("adcg.strengths as a mapping needs {min, max, num} (num >= 2): 0 and num - 1 values from min to max")
        s = [0.0] + np.linspace(float(s["min"]), float(s["max"]), int(s["num"]) - 1).tolist()
    s = [float(v) for v in s]
    if len(s) < 2 or s[0] != 0.0 or sorted(s) != s or not s[-1] < 1.0:
        raise ValueError(f"adcg.strengths: at least two, ascending, the first 0, all < 1, got {s}")
    dev = r.get("devices")
    if dev is not None and (not isinstance(dev, list) or not dev or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in dev)):
        raise ValueError(f"adcg.devices must be a non-empty list of GPU indices, got {dev!r}")
    out = {"cvs": cvs, "length": l, "strengths": s, "alpha": float(r["alpha"]), "exchange_every": int(r["exchange_every"]),
           "seed": int(r.get("seed", 1)), "devices": dev, "threads": int(r.get("threads", len(dev) if dev else 1))}
    if out["alpha"] < 0 or out["exchange_every"] < 1 or out["threads"] < 1:
        raise ValueError("adcg: alpha >= 0, exchange_every >= 1, threads >= 1")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd" or b.update_schedule]
    if bad:
        raise ValueError(f"adcg: only time-independent static biases next to the repulsion; {bad} are not")
    return out


class ADCG:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        self.o = o = _options(self.cfg)
        self.K, self.outdir = len(o["strengths"]), outdir
        plain = {k: v for k, v in self.cfg.extra.items() if k != "adcg"}
        self.plain = dataclasses.replace(self.cfg, extra=plain)
        run = dict(plain.get("run") or {})
        if run.get("mts_integrator", "middle") != "middle":
            raise ValueError("adcg: run.mts_integrator must be middle (the default here)")
        run.update(mts_slow_every=int(run.get("mts_slow_every") or 1), mts_integrator="middle")
        rep = BiasSpec(NAME, "linear", tuple(o["cvs"]), {"kappa": [0.0] * len(o["cvs"]), "at": [0.0] * len(o["cvs"])})
        self.job = Job.from_config(dataclasses.replace(self.plain, biases=(*self.cfg.biases, rep), extra=dict(plain, run=run)),
                                   outdir=os.path.join(outdir, "_job"))
        self.ro = ro = self.job.run_opts
        self.slopes = [rep.global_name("kappa", cv) for cv in o["cvs"]]
        if o["threads"] > 1 and ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError("adcg.threads > 1 only on CUDA / OpenCL (Reference / CPU Langevin random numbers are shared)")
        if ro["segment_steps"] < 1 or o["exchange_every"] % ro["segment_steps"]:
            raise ValueError(f"adcg: run.segment_steps {ro['segment_steps']} must divide exchange_every {o['exchange_every']}")
        self.kt = KB * float(ro["temperature_K"])

    def _contexts(self):
        import openmm as mm
        import openmm.unit as u

        from .openmm_torchforce import PathABias
        job, ro = self.job, self.ro
        n_user = job.system.getNumForces()
        # the CVs are read every step: on a CPU platform read them there too (the default would send them to a GPU if one is visible)
        native = ro["force_backend"] == "molink"
        if native:
            from .molink_force import PathAMolink, cv_value_force
            self.pa = PathAMolink.from_config(job.config, job.system, job.topology, readout_device="cpu",
                                              **{k: ro[k] for k in ("hydration_neighbor_list", "steinhardt_neighbor_list")})
        else:
            self.pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]),
                                            readout_device=None if ro["platform"] in ("CUDA", "OpenCL") else "cpu")
        self.col = [self.pa.cv_names.index(c) for c in self.o["cvs"]]
        per = {c.name: c.period for c in job.config.cvs}
        self.period = [per[c] for c in self.o["cvs"]]
        plat = mm.Platform.getPlatformByName(ro["platform"])
        gpu = plat.getName() in ("CUDA", "OpenCL")
        nm = lambda v: v if isinstance(v, u.Quantity) else np.asarray(v, dtype=np.float64) * u.nanometer          # noqa: E731
        integs = [job._mts_integrator(n_user) for _ in range(self.K)]
        self.value_groups = []
        if native:
            used = {f.getForceGroup() for f in job.system.getForces()}
            free = [g for g in range(32) if g not in used]
            if len(free) < len(self.o["cvs"]):
                raise ValueError(f"adcg: {len(self.o['cvs'])} CVs need a force group each, {len(free)} are free")
            byname = {c.name: c for c in job.config.cvs}
            for i, cv in enumerate(self.o["cvs"]):
                f = cv_value_force(self.pa, byname, cv, f"adcgv{i}")
                f.setForceGroup(free[i])
                job.system.addForce(f)
                self.value_groups.append(free[i])
            mask = sum(1 << g for g in used)
            for integ in integs:
                integ.setIntegrationForceGroups(mask)            # a barostat must not count the value forces' energies
        self.ctx = []
        for k, integ in enumerate(integs):
            integ.setRandomNumberSeed(ro["seed"] + k)
            props = {"Precision": ro["precision"]} if gpu else {}
            if gpu and self.o["devices"]:
                props["DeviceIndex"] = str(self.o["devices"][k % len(self.o["devices"])])
            c = mm.Context(job.system, integ, plat, props)
            if job.box is not None:
                c.setPeriodicBoxVectors(*nm(job.box))
            c.setPositions(nm(job.positions))
            c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1000000 + k)
            self.ctx.append(c)

    def _logdet(self, Z, slot):
        return log_det(Z, np.array(self.o["strengths"])[slot], self.o["length"], self.period)

    def run(self, steps: int | None = None) -> dict:
        o, ro = self.o, self.ro
        steps, ex, seg = int(steps if steps is not None else ro["steps"]), o["exchange_every"], ro["segment_steps"]
        dt, c, alpha = float(ro["timestep_ps"]), np.array(o["strengths"]), o["alpha"]
        ck = os.path.join(self.outdir, "checkpoint")
        os.makedirs(ck, exist_ok=True)
        self._contexts()
        rng = np.random.default_rng(o["seed"])
        slot, step, rnd, acc, att = list(range(self.K)), 0, 0, 0, 0
        at_zero, ld_sum, ld_n = [0] * self.K, 0.0, 0
        paths = [os.path.join(self.outdir, f"slot{w}", "colvar.dat") for w in range(self.K)] + [os.path.join(self.outdir, "replica_slots.dat")]
        head = "#! FIELDS step time_ps replica " + " ".join(self.pa.cv_names) + "\n"
        st_path = os.path.join(ck, "state.json")
        if os.path.exists(st_path):
            st = json.load(open(st_path))
            if st["options"] != json.loads(json.dumps(o)):
                raise ValueError(f"{self.outdir}: started with other adcg options: {st['options']}")
            slot, step, rnd, acc, att = st["slot"], st["step"], st["round"], st["acc"], st["att"]
            at_zero, ld_sum, ld_n = st["at_zero"], st["ld_sum"], st["ld_n"]
            rng.bit_generator.state = st["rng"]
            for k, x in enumerate(self.ctx):
                with open(os.path.join(ck, st["files"][k]), "rb") as fh:
                    x.loadCheckpoint(fh.read())
            for p, n in zip(paths, st["lines"]):                     # rows after the checkpoint are made again
                with open(p) as fh:
                    keep = fh.readlines()[:n]
                with open(p, "w") as fh:
                    fh.writelines(keep)
        else:
            for w, p in enumerate(paths[:-1]):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                dump_config(self.plain, os.path.join(os.path.dirname(p), "config.resolved.yaml"))
                with open(p, "w") as fh:
                    fh.write(head)
            open(paths[-1], "w").close()
        files = [open(p, "a") for p in paths]
        pool = None
        if o["threads"] > 1:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(o["threads"])
        every = (lambda f: list(pool.map(f, range(self.K)))) if pool else (lambda f: [f(k) for k in range(self.K)])

        def read():
            return np.array(every(lambda k: np.asarray(self.pa.cv_values(self.ctx[k]), dtype=np.float64)))

        def read_z():
            if not self.value_groups:
                return read()[:, self.col]
            return np.array(every(lambda k: [self.ctx[k].getState(getEnergy=True, groups={g}).getPotentialEnergy()._value for g in self.value_groups]))

        def rows(S):
            for k in range(self.K):
                files[slot[k]].write(f"{step} {step * dt:.6f} {k} " + " ".join(f"{v:.12e}" for v in S[k]) + "\n")

        def advance(k):
            for name, v in zip(self.slopes, g[k]):
                self.ctx[k].setParameter(name, float(v))
            self.ctx[k].getIntegrator().step(1)

        Z = read_z()
        if step == 0:
            rows(read())
        while step < steps:
            ld, dld = log_det_gradient(Z, c[slot], o["length"], self.period)
            g = -alpha * self.kt * dld                                # dU/dz of every replica, all at the same coordinates
            ld_sum, ld_n = ld_sum + ld, ld_n + 1
            every(advance)
            step += 1
            Z = read_z()
            if not np.isfinite(Z).all():
                raise RuntimeError(f"adcg: non-finite CV values at step {step} (replicas {np.flatnonzero(~np.isfinite(Z).all(1)).tolist()})")
            if step % seg == 0:
                rows(read())
            if step % ex:
                continue
            order = rng.permutation(self.K)
            for i, j in zip(order[::2], order[1::2]):
                new = list(slot)
                new[i], new[j] = slot[j], slot[i]
                att += 1
                if math.log(1.0 - rng.random()) < alpha * (self._logdet(Z, new) - self._logdet(Z, slot)):
                    slot, acc = new, acc + 1
            at_zero[slot.index(0)] += 1
            rnd += 1
            files[-1].write(f"{step} " + " ".join(map(str, slot)) + "\n")
            if rnd % int(ro["checkpoint_every"]) == 0 or step + ex > steps:
                for f in files:
                    f.flush()
                names = [f"rep{k}_{step}.chk" for k in range(self.K)]
                for x, n in zip(self.ctx, names):
                    with open(os.path.join(ck, n), "wb") as fh:
                        fh.write(x.createCheckpoint())
                lines = []
                for p in paths:
                    with open(p) as fh:
                        lines.append(sum(1 for _ in fh))
                with open(st_path + ".tmp", "w") as fh:
                    json.dump({"options": o, "step": step, "round": rnd, "slot": slot, "acc": acc, "att": att, "at_zero": at_zero, "ld_sum": ld_sum,
                               "ld_n": ld_n, "rng": rng.bit_generator.state, "files": names, "lines": lines}, fh)
                os.replace(st_path + ".tmp", st_path)               # names the new files; only then the old ones go
                for f in os.listdir(ck):
                    if f.startswith("rep") and f not in names:
                        os.remove(os.path.join(ck, f))
        for f in files:
            f.close()
        if pool:
            pool.shutdown()
        out = {"steps": step, "timestep_ps": dt, "inner_steps": int(ro["mts_slow_every"]), "options": o, "rounds": rnd, "acceptance": acc / att if att else None,
               "rounds_at_strength_0": at_zero, "mean_log_det": ld_sum / ld_n if ld_n else None}
        with open(os.path.join(self.outdir, "adcg.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(ADCG(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
