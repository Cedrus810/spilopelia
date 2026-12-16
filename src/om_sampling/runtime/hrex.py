"""Generic Hamiltonian replica exchange over Context global parameters, one process (2026-12-16, TODOLIST 1215 H47).
Same layout as runtime.reus / remd / rest2; reus is the special case of one harmonic bias's at / kappa.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.hrex CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus an `hrex:` block:
    hrex: {windows: [{param: value, ...}, ...] (>= 2; every window sets the same parameter names: OpenMM global
           parameters of the System, e.g. the path A biases' "<bias>_<kappa|at>_<cv>"), exchange_every: 500, seed: 1,
           energies: false (true: every colvar row also holds the replica's potential energy in every window,
           columns u<k>_kJmol, for analysis.hrex's MBAR; K extra energy evaluations per row and replica)}
Replica k starts in window k (integrator seed run.seed + k, velocities seed run.seed + 1000000 + k, all from
run.positions). Every exchange_every steps neighbouring windows (w, w+1), even / odd pairs alternating, swap with
probability min(1, exp(-beta [U_w(x_j) + U_{w+1}(x_i) - U_w(x_i) - U_{w+1}(x_j)])) (i holds w, j holds w+1; U = the
whole potential energy, evaluated by setting the other window's parameters on the replica's Context and back).
Output (OUTDIR): win<w>/config.resolved.yaml (the config without the hrex block; static biases whose global parameters
the window sets get them as their kappa / at, so analysis.umbrella reads bias windows directly), win<w>/colvar.dat
(FIELDS step time_ps replica epot_kJmol <cvs>), replica_windows.dat, hrex.json, checkpoint/ (rerunning resumes).
Static biases only. No conclusions are written.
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


def _devices(r, block):
    """devices / threads as reus (2026-12-16, TODOLIST 1215 H60): replica k on devices[k % n]; threads > 1 steps the
    replicas concurrently (CUDA / OpenCL only, checked against the platform later)."""
    dev = r.get("devices")
    if dev is not None and (not isinstance(dev, list) or not dev or
                            not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in dev)):
        raise ValueError(f"{block}.devices must be a non-empty list of GPU indices, got {dev!r}")
    thr = int(r.get("threads", len(dev) if dev else 1))
    if thr < 1:
        raise ValueError(f"{block}.threads must be >= 1")
    return dev, thr


def _windows(cfg):
    r = dict(cfg.extra.get("hrex") or {})
    unknown = set(r) - {"windows", "exchange_every", "seed", "energies", "devices", "threads"}
    if unknown:
        raise ValueError(f"hrex: unknown keys {sorted(unknown)}")
    wins = [dict(w) for w in (r.get("windows") or [])]
    if len(wins) < 2 or any(set(w) != set(wins[0]) or not w for w in wins):
        raise ValueError("hrex.windows: at least two non-empty mappings with the same parameter names")
    wins = [{k: float(v) for k, v in w.items()} for w in wins]
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd" or b.update_schedule]
    if bad:
        raise ValueError(f"hrex: only static biases (path A, no update_schedule) are supported; {bad} are not")
    ex = int(r.get("exchange_every", 0))
    if ex < 1:
        raise ValueError("hrex.exchange_every must be >= 1")
    return wins, ex, int(r.get("seed", 1)), bool(r.get("energies", False)), _devices(r, "hrex")


def _window_config(cfg, win: dict):
    """The config with the window's values put into the static biases whose global parameters it sets."""
    out = []
    for b in cfg.biases:
        p = dict(b.parameters)
        changed = False
        for key in ("kappa", "at"):
            if key not in p or not isinstance(p[key], tuple):
                continue
            vals = list(p[key])
            for i, cv in enumerate(b.cvs):
                g = b.global_name(key, cv)
                if g in win:
                    vals[i] = win[g]
                    changed = True
            p[key] = tuple(vals)
        out.append(dataclasses.replace(b, parameters=p) if changed else b)
    extra = {k: v for k, v in cfg.extra.items() if k != "hrex"}
    return dataclasses.replace(cfg, biases=tuple(out), extra=extra)


class HREX:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        self.wins, self.ex, self.seed, self.all_e, (self.devices, self.threads) = _windows(self.cfg)
        self.K = len(self.wins)
        self.wcfg = [_window_config(self.cfg, w) for w in self.wins]
        self.job = Job.from_config(self.wcfg[0], outdir=os.path.join(outdir, "_job"))
        ro = self.job.run_opts
        if ro["segment_steps"] < 1 or self.ex % ro["segment_steps"]:
            raise ValueError(f"hrex: run.segment_steps {ro['segment_steps']} must divide exchange_every {self.ex}")
        self.outdir, self.ro = outdir, ro
        if self.threads > 1 and ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError(f"{type(self).__name__.lower()}.threads {self.threads}: only on CUDA / OpenCL "
                             f"(the {ro['platform']} platform's Langevin random numbers come from one process-wide "
                             "generator)")
        self.beta = 1.0 / (KB * float(ro["temperature_K"]))

    def _set(self, c, w):
        for g, v in self.wins[w].items():
            c.setParameter(g, v)

    def _epot(self, c) -> float:
        import openmm.unit as u
        return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    def run(self, steps: int | None = None) -> dict:
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        steps = int(steps if steps is not None else self.ro["steps"])
        job, ro = self.job, self.ro
        ck = os.path.join(self.outdir, "checkpoint")
        os.makedirs(ck, exist_ok=True)
        n_user = job.system.getNumForces()
        pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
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
            if self.devices and plat.getName() in ("CUDA", "OpenCL"):
                pk["DeviceIndex"] = str(self.devices[k % len(self.devices)])
            c = mm.Context(job.system, integ, plat, pk)
            if k == 0:
                known = set(c.getParameters().keys())
                missing = sorted(set(self.wins[0]) - known)
                if missing:
                    raise ValueError(f"hrex: {missing} are not global parameters of the System "
                                     f"(known: {sorted(known)})")
            if job.box is not None:
                c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                          else np.asarray(job.box, dtype=np.float64) * u.nanometer))
            c.setPositions(job.positions if isinstance(job.positions, u.Quantity)
                           else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
            c.setVelocitiesToTemperature(ro["temperature_K"] * u.kelvin, ro["seed"] + 1000000 + k)
            self.ctx.append(c)
        rng = np.random.default_rng(self.seed)
        assign = list(range(self.K))
        acc, att, step, rnd = np.zeros(self.K - 1), np.zeros(self.K - 1), 0, 0
        for w in range(self.K):
            d = os.path.join(self.outdir, f"win{w}")
            os.makedirs(d, exist_ok=True)
            dump_config(self.wcfg[w], os.path.join(d, "config.resolved.yaml"))
        rw_path = os.path.join(self.outdir, "replica_windows.dat")
        st_path = os.path.join(ck, "state.json")
        if os.path.exists(st_path):
            st = json.load(open(st_path))
            assign, step, rnd = st["assign"], st["step"], st["round"]
            acc, att = np.array(st["acc"]), np.array(st["att"])
            rng.bit_generator.state = st["rng"]
            for k, c in enumerate(self.ctx):
                c.loadCheckpoint(open(os.path.join(ck, f"rep{k}.chk"), "rb").read())
            for w, n in enumerate(st["colvar_lines"] + [st["rw_lines"]]):
                p = rw_path if w == self.K else os.path.join(self.outdir, f"win{w}", "colvar.dat")
                lines = open(p).readlines()[:n]
                open(p, "w").writelines(lines)
        for k, c in enumerate(self.ctx):
            self._set(c, assign[k])
        ecols = [f"u{k}_kJmol" for k in range(self.K)] if self.all_e else []
        head = "#! FIELDS step time_ps replica epot_kJmol " + " ".join(pa.cv_names + ecols) + "\n"
        files = []
        for w in range(self.K):
            p = os.path.join(self.outdir, f"win{w}", "colvar.dat")
            fresh = not os.path.exists(p)
            files.append(open(p, "a"))
            if fresh:
                files[w].write(head)
        rw = open(rw_path, "a")
        dt, seg = float(ro["timestep_ps"]), ro["segment_steps"]

        def all_energies(k, c):
            if not self.all_e:
                return []
            out = []
            for w in range(self.K):
                self._set(c, w)
                out.append(self._epot(c))
            self._set(c, assign[k])
            return out

        def write_rows():
            for k, c in enumerate(self.ctx):
                vals = list(pa.cv_values(c)) + all_energies(k, c)
                files[assign[k]].write(f"{step} {step * dt:.6f} {k} {self._epot(c):.12e} "
                                       + " ".join(f"{v:.12e}" for v in vals) + "\n")

        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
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
                else:                                  # OpenMM releases the GIL in step(): replicas overlap
                    list(pool.map(lambda c: c.getIntegrator().step(m), self.ctx))
                done += m
                step += m
                if step % seg == 0:
                    write_rows()
            if n < self.ex:
                break
            holder = {assign[k]: k for k in range(self.K)}
            for w in range(rnd % 2, self.K - 1, 2):
                i, j = holder[w], holder[w + 1]
                ci, cj = self.ctx[i], self.ctx[j]
                u_wi, u_w1j = self._epot(ci), self._epot(cj)
                self._set(ci, w + 1)
                u_w1i = self._epot(ci)
                self._set(cj, w)
                u_wj = self._epot(cj)
                delta = self.beta * (u_wj + u_w1i - u_wi - u_w1j)
                att[w] += 1
                if delta <= 0 or rng.random() < np.exp(-delta):
                    assign[i], assign[j] = w + 1, w
                    holder[w], holder[w + 1] = j, i
                    acc[w] += 1
                else:
                    self._set(ci, w)
                    self._set(cj, w + 1)
            rnd += 1
            rw.write(f"{step} " + " ".join(str(a) for a in assign) + "\n")
            if rnd % int(ro["checkpoint_every"]) == 0 or step >= steps:
                for f in files + [rw]:
                    f.flush()
                for k, c in enumerate(self.ctx):
                    with open(os.path.join(ck, f"rep{k}.chk.tmp"), "wb") as fh:
                        fh.write(c.createCheckpoint())
                    os.replace(os.path.join(ck, f"rep{k}.chk.tmp"), os.path.join(ck, f"rep{k}.chk"))
                st = {"step": step, "round": rnd, "assign": assign, "acc": acc.tolist(), "att": att.tolist(),
                      "rng": rng.bit_generator.state, "colvar_lines": [sum(1 for _ in open(f.name)) for f in files],
                      "rw_lines": sum(1 for _ in open(rw_path))}
                with open(st_path + ".tmp", "w") as fh:
                    json.dump(st, fh)
                os.replace(st_path + ".tmp", st_path)
        for f in files + [rw]:
            f.close()
        if pool is not None:
            pool.shutdown()
        out = {"windows": self.wins, "exchange_every": self.ex, "rounds": rnd, "steps": step,
               "acceptance": (acc / np.maximum(att, 1)).tolist(), "attempts": att.tolist()}
        with open(os.path.join(self.outdir, "hrex.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(HREX(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
