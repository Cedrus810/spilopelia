"""Replica-exchange umbrella sampling in one process (2026-12-15, TODOLIST 1215 H5; the cheapest form of ROADMAP §6
CYCLE-REX: a bias ladder, the reduced-potential matrix only needs every replica's bias energy in every window).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.reus CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, biases, run:) plus a `reus:` block:
    reus: {bias: us, at: [a_0, a_1, ...] (or {start, stop, num} for a one-CV bias, evenly spaced; 2026-12-16 H75),
           kappa: [k_0, ...] (optional), exchange_every: 500, seed: 1,
           devices: [0, 1] (optional, CUDA / OpenCL: replica k on devices[k % n]), threads: n (optional, default
           len(devices) or 1: replicas stepped concurrently by a thread pool; each replica has its own Context and
           seeds, so the trajectories are the same as stepping them one after another; CUDA / OpenCL only: the Reference /
           CPU Langevin random numbers come from a process-wide generator; 2026-12-16, TODOLIST 1215 H19),
           starts: F.npy (optional, (K, n_atoms, 3) nm, boxes from F.boxes.npy if there: replica k starts from frame k
           instead of run.positions; analysis.umbrella_windows writes it; 2026-12-23)}
`bias` names one harmonic bias of the config (other static biases stay on in every replica); window w sets its "at"
(and "kappa", default the bias's own) to the w-th entry: a number for a one-CV bias, else one value per CV. K windows
-> K replicas, each its own Context on the same System (path A TorchForce; the windows are the TorchForce's global
parameters), integrator seed run.seed + k, velocity seed run.seed + 1000000 + k, all from run.positions.

Every exchange_every steps the replicas' CVs are read (float64 readout) and neighbouring windows (w, w+1), even pairs
on even rounds and odd pairs on odd rounds, swap with the Metropolis probability min(1, exp(-Delta)),
Delta = [u_w(s_j) + u_{w+1}(s_i) - u_w(s_i) - u_{w+1}(s_j)] / kT (i holds w, j holds w+1; u = all static biases with
the window's parameters, om_sampling.bias.reference.energy). Windows move, coordinates stay (same temperature).

Output (OUTDIR):
  win<w>/config.resolved.yaml  the config with the window's parameters and no reus block (a plain umbrella window,
                               so `python -m om_sampling.analysis.umbrella OUTDIR/win*/ --cv ...` reads it directly)
  win<w>/colvar.dat            the CVs of whichever replica holds window w, at step 0 (the start; written since 2026-12-24)
                               and every run.segment_steps steps
                               (FIELDS step time_ps replica <cvs>; segment_steps must divide exchange_every)
  replica_windows.dat          step and the window of every replica after each exchange round
  reus.json                    acceptance per neighbour pair, rounds, the windows
  checkpoint/                  every run.checkpoint_every exchange rounds: one OpenMM checkpoint per replica and
                               state.json (step, assignment, RNG state, counters, colvar line counts). Rerunning the
                               same command resumes from it (colvar files cut back to the saved line counts; without
                               a checkpoint the run starts again and so do the files).
run.hydrogen_mass_amu and run.mts_slow_every apply as in api.Job. Table / extended biases are refused (static only).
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

KB = 0.0083144626


def _windows(cfg):
    r = dict(cfg.extra.get("reus") or {})
    unknown = set(r) - {"bias", "at", "kappa", "exchange_every", "seed", "devices", "threads", "starts"}
    if unknown:
        raise ValueError(f"reus: unknown keys {sorted(unknown)}")
    byname = {b.name: b for b in cfg.biases}
    if r.get("bias") not in byname or byname[r["bias"]].kind != "harmonic":
        raise ValueError(f"reus.bias must name a harmonic bias of the config, got {r.get('bias')!r}")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd"]
    if bad:
        raise ValueError(f"reus: only static biases (path A) are supported; {bad} are not")
    b = byname[r["bias"]]
    if b.update_schedule:
        raise ValueError(f"reus: bias {b.name} has an update_schedule")
    m = len(b.cvs)

    def per_window(v, name):
        out = []
        for x in v:
            x = [float(x)] if np.isscalar(x) else [float(y) for y in x]
            if len(x) != m:
                raise ValueError(f"reus.{name}: each window needs {m} value(s) (bias {b.name} has CVs {list(b.cvs)})")
            out.append(x)
        return out

    at_in = r.get("at") or []
    if isinstance(at_in, dict):                       # {start, stop, num}: evenly spaced windows (TODOLIST 1215 H75)
        if set(at_in) != {"start", "stop", "num"} or int(at_in["num"]) < 2 or m != 1:
            raise ValueError("reus.at as a mapping needs {start, stop, num} (num >= 2) and a one-CV bias")
        at_in = list(np.linspace(float(at_in["start"]), float(at_in["stop"]), int(at_in["num"])))
    at = per_window(at_in, "at")
    if len(at) < 2:
        raise ValueError("reus.at: at least two windows")
    kappa = per_window(r["kappa"], "kappa") if r.get("kappa") is not None else [list(b.parameters["kappa"])] * len(at)
    if len(kappa) != len(at):
        raise ValueError("reus.kappa: one entry per window")
    ex = int(r.get("exchange_every", 0))
    if ex < 1:
        raise ValueError("reus.exchange_every must be >= 1")
    dev = r.get("devices")
    if dev is not None and (not isinstance(dev, list) or not dev or
                            not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in dev)):
        raise ValueError(f"reus.devices must be a non-empty list of GPU indices, got {dev!r}")
    thr = int(r.get("threads", len(dev) if dev else 1))
    if thr < 1:
        raise ValueError("reus.threads must be >= 1")
    return b, at, kappa, ex, int(r.get("seed", 1)), dev, thr


def _window_config(cfg, b, at, kappa):
    nb = dataclasses.replace(b, parameters=dict(b.parameters, at=tuple(at), kappa=tuple(kappa)))
    extra = {k: v for k, v in cfg.extra.items() if k != "reus"}
    return dataclasses.replace(cfg, biases=tuple(nb if x.name == b.name else x for x in cfg.biases), extra=extra)


def _starts(cfg, K):
    """(positions (K, n, 3), boxes (K, 3, 3)) of reus.starts, or (None, None)"""
    p = (cfg.extra.get("reus") or {}).get("starts")
    if p is None:
        return None, None
    x = np.load(p)
    if x.ndim != 3 or len(x) != K or x.shape[2] != 3:
        raise ValueError(f"reus.starts {p}: shape {x.shape}, expected ({K}, n_atoms, 3)")
    b = os.path.splitext(p)[0] + ".boxes.npy"
    return x, np.load(b) if os.path.exists(b) else None


class REUS:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        self.bias, self.at, self.kappa, self.ex, self.seed, self.devices, self.threads = _windows(self.cfg)
        self.K = len(self.at)
        self.starts, self.boxes = _starts(self.cfg, self.K)
        base = _window_config(self.cfg, self.bias, self.at[0], self.kappa[0])
        self.job = Job.from_config(base, outdir=os.path.join(outdir, "_job"))
        ro = self.job.run_opts
        if self.threads > 1 and ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError(f"reus.threads {self.threads}: only on CUDA / OpenCL (the {ro['platform']} platform's "
                             "Langevin random numbers come from one process-wide generator, so concurrent replicas "
                             "would race on it and change the trajectories)")
        if ro["segment_steps"] < 1 or self.ex % ro["segment_steps"]:
            raise ValueError(f"reus: run.segment_steps {ro['segment_steps']} must divide exchange_every {self.ex}")
        self.outdir, self.ro = outdir, ro
        self.kt = KB * float(ro["temperature_K"])
        self.wcfg = [_window_config(self.cfg, self.bias, a, k) for a, k in zip(self.at, self.kappa)]

    # ---- energies
    def _params(self, w: int) -> dict:
        b = self.bias
        out = {}
        for i, cv in enumerate(b.cvs):
            out[b.global_name("at", cv)] = self.at[w][i]
            out[b.global_name("kappa", cv)] = self.kappa[w][i]
        return out

    def _u(self, w: int, s: np.ndarray) -> float:
        from ..bias.reference import energy
        vals = dict(zip(self.pa.cv_names, s))
        return energy(self.wcfg[w].biases, vals, self.periods) / self.kt

    # ---- setup
    def _contexts(self):
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        job, ro = self.job, self.ro
        n_user = job.system.getNumForces()
        self.pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        self.periods = {c.name: c.period for c in job.config.cvs}
        plat = mm.Platform.getPlatformByName(ro["platform"])
        props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
        self.ctx = []
        for k in range(self.K):
            if ro["mts_slow_every"] is None:
                integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                                    ro["timestep_ps"] * u.picoseconds)
            else:
                integ = job._mts_integrator(n_user)
            integ.setRandomNumberSeed(ro["seed"] + k)
            pk = dict(props)
            if self.devices and plat.getName() in ("CUDA", "OpenCL"):   # replica k on devices[k % len(devices)]
                pk["DeviceIndex"] = str(self.devices[k % len(self.devices)])
            c = mm.Context(job.system, integ, plat, pk)
            if self.boxes is not None:
                c.setPeriodicBoxVectors(*(np.asarray(self.boxes[k], dtype=np.float64) * u.nanometer))
            elif job.box is not None:
                c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                          else np.asarray(job.box, dtype=np.float64) * u.nanometer))
            c.setPositions(np.asarray(self.starts[k], dtype=np.float64) * u.nanometer if self.starts is not None
                           else job.positions if isinstance(job.positions, u.Quantity)
                           else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
            c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1000000 + k)
            self.ctx.append(c)

    def _fields(self):
        return "#! FIELDS step time_ps replica " + " ".join(self.pa.cv_names) + "\n"

    # ---- run
    def run(self, steps: int | None = None) -> dict:
        steps = int(steps if steps is not None else self.ro["steps"])
        os.makedirs(os.path.join(self.outdir, "checkpoint"), exist_ok=True)
        self._contexts()
        st_path = os.path.join(self.outdir, "checkpoint", "state.json")
        rng = np.random.default_rng(self.seed)
        assign = list(range(self.K))                       # assign[k] = window of replica k
        acc, att, step, rnd = np.zeros(self.K - 1), np.zeros(self.K - 1), 0, 0
        files = []
        for w in range(self.K):
            d = os.path.join(self.outdir, f"win{w}")
            os.makedirs(d, exist_ok=True)
            dump_config(self.wcfg[w], os.path.join(d, "config.resolved.yaml"))
        rw_path = os.path.join(self.outdir, "replica_windows.dat")
        resumed = os.path.exists(st_path)
        if resumed:
            st = json.load(open(st_path))
            assign, step, rnd = st["assign"], st["step"], st["round"]
            acc, att = np.array(st["acc"]), np.array(st["att"])
            rng.bit_generator.state = st["rng"]
            for k, c in enumerate(self.ctx):
                c.loadCheckpoint(open(os.path.join(self.outdir, "checkpoint", f"rep{k}.chk"), "rb").read())
            for w, n in enumerate(st["colvar_lines"] + [st["rw_lines"]]):
                p = rw_path if w == self.K else os.path.join(self.outdir, f"win{w}", "colvar.dat")
                lines = open(p).readlines()[:n]
                open(p, "w").writelines(lines)
        for w in range(self.K):
            p = os.path.join(self.outdir, f"win{w}", "colvar.dat")
            files.append(open(p, "a" if resumed else "w"))
            if not resumed:
                files[w].write(self._fields())
        rw = open(rw_path, "a" if resumed else "w")
        dt = float(self.ro["timestep_ps"])
        seg = self.ro["segment_steps"]
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        for k, c in enumerate(self.ctx):
            self.pa.set_parameters(c, self._params(assign[k]))

        def write_rows():
            for k, c in enumerate(self.ctx):
                s = self.pa.cv_values(c)
                files[assign[k]].write(f"{step} {step * dt:.6f} {k} " + " ".join(f"{v:.12e}" for v in s) + "\n")

        if not resumed:
            write_rows()
        while step < steps:
            n = min(self.ex, steps - step)
            done = 0
            while done < n:
                m = min(seg, n - done)
                if pool is None:
                    for c in self.ctx:
                        c.getIntegrator().step(m)
                else:                                      # OpenMM releases the GIL in step(): replicas overlap
                    list(pool.map(lambda c: c.getIntegrator().step(m), self.ctx))
                done += m
                step += m
                if step % seg == 0:
                    write_rows()
            if n < self.ex:
                break
            s = [self.pa.cv_values(c) for c in self.ctx]
            holder = {assign[k]: k for k in range(self.K)}
            for w in range(rnd % 2, self.K - 1, 2):
                i, j = holder[w], holder[w + 1]
                delta = self._u(w, s[j]) + self._u(w + 1, s[i]) - self._u(w, s[i]) - self._u(w + 1, s[j])
                att[w] += 1
                if delta <= 0 or rng.random() < np.exp(-delta):
                    assign[i], assign[j] = w + 1, w
                    holder[w], holder[w + 1] = j, i
                    acc[w] += 1
            for k, c in enumerate(self.ctx):
                self.pa.set_parameters(c, self._params(assign[k]))
            rnd += 1
            rw.write(f"{step} " + " ".join(str(a) for a in assign) + "\n")
            if rnd % int(self.ro["checkpoint_every"]) == 0 or step >= steps:
                for f in files + [rw]:
                    f.flush()
                for k, c in enumerate(self.ctx):
                    with open(os.path.join(self.outdir, "checkpoint", f"rep{k}.chk.tmp"), "wb") as fh:
                        fh.write(c.createCheckpoint())
                    os.replace(os.path.join(self.outdir, "checkpoint", f"rep{k}.chk.tmp"),
                               os.path.join(self.outdir, "checkpoint", f"rep{k}.chk"))
                lines = [sum(1 for _ in open(f.name)) for f in files]
                st = {"step": step, "round": rnd, "assign": assign, "acc": acc.tolist(), "att": att.tolist(),
                      "rng": rng.bit_generator.state, "colvar_lines": lines,
                      "rw_lines": sum(1 for _ in open(rw_path))}
                with open(st_path + ".tmp", "w") as fh:
                    json.dump(st, fh)
                os.replace(st_path + ".tmp", st_path)
        for f in files + [rw]:
            f.close()
        if pool is not None:
            pool.shutdown()
        summary = {"windows": {"at": self.at, "kappa": self.kappa}, "exchange_every": self.ex, "rounds": rnd,
                   "steps": step, "acceptance": (acc / np.maximum(att, 1)).tolist(), "attempts": att.tolist()}
        with open(os.path.join(self.outdir, "reus.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    r = REUS(a.config, a.outdir).run(a.steps)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
