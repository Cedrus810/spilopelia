"""Temperature replica exchange (T-REMD) in one process (Sugita & Okamoto, Chem. Phys. Lett. 314, 141 (1999));
2026-12-16, TODOLIST 1215 H33. Same layout as runtime.reus (one Context per replica, neighbour swaps, checkpoints).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.remd CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus a `remd:` block:
    remd: {temperatures: [T_0, T_1, ...] (K, strictly increasing, >= 2; or {min, max, n}: the geometric ladder
           T_k = min (max / min)^(k / (n - 1)), 2026-12-16 H75), exchange_every: 500, seed: 1,
           devices / threads: as reus (threads > 1 only on CUDA / OpenCL)}
K temperatures -> K replicas on the same System; replica k starts at T_k (integrator seed run.seed + k, velocities
drawn at T_k with seed run.seed + 1000000 + k), all from run.positions; run.temperature_K is not used.

Every exchange_every steps the replicas' potential energies U (the whole System: force field + the path A biases) are
read and neighbouring temperature slots (w, w+1), even pairs on even rounds and odd pairs on odd rounds, swap with
probability min(1, exp((beta_w - beta_{w+1}) (U_i - U_j))) (i holds w, j holds w+1). On a swap the two replicas exchange
integrator temperatures and their velocities are scaled by sqrt(T_new / T_old) (Sugita & Okamoto), so the kinetic
energy needs no extra term. Coordinates stay with their replica.

Output (OUTDIR):
  t<w>/config.resolved.yaml  the config with run.temperature_K = T_w and no remd block
  t<w>/colvar.dat            rows of whichever replica holds T_w, every run.segment_steps steps
                             (FIELDS step time_ps replica epot_kJmol <cvs>; segment_steps must divide exchange_every)
  replica_temps.dat          step and the temperature slot of every replica after each exchange round
  remd.json                  acceptance per neighbour pair, rounds, temperatures
  checkpoint/                as reus: one OpenMM checkpoint per replica + state.json (step, slots, RNG state, counters,
                             colvar line counts); rerunning the same command resumes, and every integrator's
                             temperature is set again from its saved slot.
Table / extended biases are refused (static only). No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np

from ..spec.bias import STATIC_KINDS
from ..spec.config import dump_config, load_config
from .integrators import set_temperature

KB = 0.0083144626


def _ladder(cfg):
    r = dict(cfg.extra.get("remd") or {})
    unknown = set(r) - {"temperatures", "exchange_every", "seed", "devices", "threads"}
    if unknown:
        raise ValueError(f"remd: unknown keys {sorted(unknown)}")
    temps = r.get("temperatures") or []
    if isinstance(temps, dict):                       # {min, max, n}: geometric ladder (TODOLIST 1215 H75)
        if set(temps) != {"min", "max", "n"} or int(temps["n"]) < 2 or not 0 < float(temps["min"]) < float(temps["max"]):
            raise ValueError("remd.temperatures as a mapping needs {min, max, n} with 0 < min < max, n >= 2")
        n = int(temps["n"])
        temps = [float(temps["min"]) * (float(temps["max"]) / float(temps["min"])) ** (k / (n - 1)) for k in range(n)]
    T = [float(t) for t in temps]
    if len(T) < 2 or any(t <= 0 for t in T) or any(b <= a for a, b in zip(T, T[1:])):
        raise ValueError("remd.temperatures: at least two, > 0 and strictly increasing")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd" or b.update_schedule]
    if bad:
        raise ValueError(f"remd: only static biases (path A, no update_schedule) are supported; {bad} are not")
    ex = int(r.get("exchange_every", 0))
    if ex < 1:
        raise ValueError("remd.exchange_every must be >= 1")
    dev = r.get("devices")
    if dev is not None and (not isinstance(dev, list) or not dev or
                            not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in dev)):
        raise ValueError(f"remd.devices must be a non-empty list of GPU indices, got {dev!r}")
    thr = int(r.get("threads", len(dev) if dev else 1))
    if thr < 1:
        raise ValueError("remd.threads must be >= 1")
    return T, ex, int(r.get("seed", 1)), dev, thr


def _slot_config(cfg, T):
    extra = {k: v for k, v in cfg.extra.items() if k != "remd"}
    extra["run"] = dict(extra.get("run") or {}, temperature_K=T)
    return dataclasses.replace(cfg, extra=extra)


class REMD:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        self.T, self.ex, self.seed, self.devices, self.threads = _ladder(self.cfg)
        self.K = len(self.T)
        self.job = Job.from_config(_slot_config(self.cfg, self.T[0]), outdir=os.path.join(outdir, "_job"))
        ro = self.job.run_opts
        if self.threads > 1 and ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError(f"remd.threads {self.threads}: only on CUDA / OpenCL (the {ro['platform']} platform's "
                             "Langevin random numbers come from one process-wide generator)")
        if ro["segment_steps"] < 1 or self.ex % ro["segment_steps"]:
            raise ValueError(f"remd: run.segment_steps {ro['segment_steps']} must divide exchange_every {self.ex}")
        self.outdir, self.ro = outdir, ro
        self.scfg = [_slot_config(self.cfg, t) for t in self.T]

    def _contexts(self):
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        job, ro = self.job, self.ro
        n_user = job.system.getNumForces()
        self.pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        plat = mm.Platform.getPlatformByName(ro["platform"])
        props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
        self.ctx = []
        for k in range(self.K):
            if ro["mts_slow_every"] is None:
                integ = mm.LangevinMiddleIntegrator(self.T[k] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                                    ro["timestep_ps"] * u.picoseconds)
            else:
                integ = job._mts_integrator(n_user)
                set_temperature(integ, self.T[k])
            integ.setRandomNumberSeed(ro["seed"] + k)
            pk = dict(props)
            if self.devices and plat.getName() in ("CUDA", "OpenCL"):
                pk["DeviceIndex"] = str(self.devices[k % len(self.devices)])
            c = mm.Context(job.system, integ, plat, pk)
            if job.box is not None:
                c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                          else np.asarray(job.box, dtype=np.float64) * u.nanometer))
            c.setPositions(job.positions if isinstance(job.positions, u.Quantity)
                           else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
            c.setVelocitiesToTemperature(self.T[k] * u.kelvin, ro["seed"] + 1000000 + k)
            self.ctx.append(c)

    def _epot(self, c) -> float:
        import openmm.unit as u
        return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    def run(self, steps: int | None = None) -> dict:
        import openmm.unit as u
        steps = int(steps if steps is not None else self.ro["steps"])
        ck = os.path.join(self.outdir, "checkpoint")
        os.makedirs(ck, exist_ok=True)
        self._contexts()
        st_path = os.path.join(ck, "state.json")
        rng = np.random.default_rng(self.seed)
        assign = list(range(self.K))                       # assign[k] = temperature slot of replica k
        acc, att, step, rnd = np.zeros(self.K - 1), np.zeros(self.K - 1), 0, 0
        for w in range(self.K):
            d = os.path.join(self.outdir, f"t{w}")
            os.makedirs(d, exist_ok=True)
            dump_config(self.scfg[w], os.path.join(d, "config.resolved.yaml"))
        rt_path = os.path.join(self.outdir, "replica_temps.dat")
        if os.path.exists(st_path):                        # resume
            st = json.load(open(st_path))
            assign, step, rnd = st["assign"], st["step"], st["round"]
            acc, att = np.array(st["acc"]), np.array(st["att"])
            rng.bit_generator.state = st["rng"]
            for k, c in enumerate(self.ctx):
                c.loadCheckpoint(open(os.path.join(ck, f"rep{k}.chk"), "rb").read())
            for w, n in enumerate(st["colvar_lines"] + [st["rt_lines"]]):
                p = rt_path if w == self.K else os.path.join(self.outdir, f"t{w}", "colvar.dat")
                lines = open(p).readlines()[:n]
                open(p, "w").writelines(lines)
        for k, c in enumerate(self.ctx):                   # the slot's temperature (also after a resume)
            set_temperature(c.getIntegrator(), self.T[assign[k]])
        head = "#! FIELDS step time_ps replica epot_kJmol " + " ".join(self.pa.cv_names) + "\n"
        files = []
        for w in range(self.K):
            p = os.path.join(self.outdir, f"t{w}", "colvar.dat")
            fresh = not os.path.exists(p)
            files.append(open(p, "a"))
            if fresh:
                files[w].write(head)
        rt = open(rt_path, "a")
        dt, seg = float(self.ro["timestep_ps"]), self.ro["segment_steps"]
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None

        def write_rows():
            for k, c in enumerate(self.ctx):
                s = self.pa.cv_values(c)
                files[assign[k]].write(f"{step} {step * dt:.6f} {k} {self._epot(c):.12e} "
                                       + " ".join(f"{v:.12e}" for v in s) + "\n")

        if step == 0 and os.path.getsize(files[0].name) == len(head):
            write_rows()
        while step < steps:
            n = min(self.ex, steps - step)
            done = 0
            while done < n:
                m = min(seg, n - done)
                if pool is None:
                    for c in self.ctx:
                        c.getIntegrator().step(m)
                else:
                    list(pool.map(lambda c: c.getIntegrator().step(m), self.ctx))
                done += m
                step += m
                if step % seg == 0:
                    write_rows()
            if n < self.ex:
                break
            U = [self._epot(c) for c in self.ctx]
            holder = {assign[k]: k for k in range(self.K)}
            for w in range(rnd % 2, self.K - 1, 2):
                i, j = holder[w], holder[w + 1]
                arg = (1.0 / (KB * self.T[w]) - 1.0 / (KB * self.T[w + 1])) * (U[i] - U[j])
                att[w] += 1
                if arg >= 0 or rng.random() < np.exp(arg):
                    for r, a, b in ((i, w, w + 1), (j, w + 1, w)):
                        c = self.ctx[r]
                        v = c.getState(getVelocities=True).getVelocities(asNumpy=True)
                        c.setVelocities(v * np.sqrt(self.T[b] / self.T[a]))
                        set_temperature(c.getIntegrator(), self.T[b])
                    assign[i], assign[j] = w + 1, w
                    holder[w], holder[w + 1] = j, i
                    acc[w] += 1
            rnd += 1
            rt.write(f"{step} " + " ".join(str(a) for a in assign) + "\n")
            if rnd % int(self.ro["checkpoint_every"]) == 0 or step >= steps:
                for f in files + [rt]:
                    f.flush()
                for k, c in enumerate(self.ctx):
                    with open(os.path.join(ck, f"rep{k}.chk.tmp"), "wb") as fh:
                        fh.write(c.createCheckpoint())
                    os.replace(os.path.join(ck, f"rep{k}.chk.tmp"), os.path.join(ck, f"rep{k}.chk"))
                st = {"step": step, "round": rnd, "assign": assign, "acc": acc.tolist(), "att": att.tolist(),
                      "rng": rng.bit_generator.state, "colvar_lines": [sum(1 for _ in open(f.name)) for f in files],
                      "rt_lines": sum(1 for _ in open(rt_path))}
                with open(st_path + ".tmp", "w") as fh:
                    json.dump(st, fh)
                os.replace(st_path + ".tmp", st_path)
        for f in files + [rt]:
            f.close()
        if pool is not None:
            pool.shutdown()
        summary = {"temperatures": self.T, "exchange_every": self.ex, "rounds": rnd, "steps": step,
                   "acceptance": (acc / np.maximum(att, 1)).tolist(), "attempts": att.tolist()}
        with open(os.path.join(self.outdir, "remd.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    r = REMD(a.config, a.outdir).run(a.steps)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
