"""REST2 replica exchange (solute tempering, Wang, Friesner & Berne, J. Phys. Chem. B 115, 9431 (2011)) in one
process; 2026-12-16, TODOLIST 1215 H42. Same layout as runtime.remd / reus.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.rest2 CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus a `rest2:` block:
    rest2: {lambdas: [1.0, 0.8, ...] (first 1, strictly decreasing, > 0), solute_residues: [0, 1, 2] (0-based
            Residue.index) or solute_atoms: [...] (or a "sel:..." string, cv.selection), exchange_every: 500,
            seed: 1}
Scaling at lambda (all replicas at run.temperature_K; the solute's effective temperature is T / lambda):
  * NonbondedForce: solute charges q -> sqrt(lambda) q and LJ epsilons eps -> lambda eps (per-particle parameter
    offsets on global "rest2_sqm1" = sqrt(lambda) - 1 and "rest2_lm1" = lambda - 1), so solute-solute electrostatics
    and LJ scale by lambda and solute-solvent by sqrt(lambda), PME included; exceptions with both atoms in the solute
    scale chargeProd and epsilon by lambda, exceptions with one solute atom by sqrt(lambda) (exception offsets);
  * PeriodicTorsionForce: a torsion with all four atoms in the solute scales by lambda, with some by sqrt(lambda)
    (moved to a CustomTorsionForce with globals "rest2_l" / "rest2_sq"; its k set to 0 in the original force);
  * bonds, angles, CMAP and other forces are not scaled. Exactly one NonbondedForce is required.
  * LJ dispersion correction: with offsets OpenMM does not give the hand-scaled correction (0.88 kJ/mol apart at
    lambda 0.6 on ala2, tests/api/test_rest2.py); at a fixed box this is a constant per window and cancels in the swap
    acceptance, under a barostat it is a small volume-dependent error. Left as the loader set it.
Window w = lambda_w; replica k starts in window k (integrator seed run.seed + k, velocities seed run.seed + 1000000 + k).
Every exchange_every steps neighbouring windows (w, w+1), even / odd pairs alternating, swap with probability
min(1, exp(-beta [U_w(x_j) + U_{w+1}(x_i) - U_w(x_i) - U_{w+1}(x_j)])) (i holds w, j holds w+1; U = the whole
potential energy, each evaluated by setting the other window's globals on the replica's Context and back).
Window 0 (lambda = 1) is the unscaled ensemble.

Output (OUTDIR): win<w>/config.resolved.yaml (the config without the rest2 block: window 0 reads as a plain run),
win<w>/colvar.dat (FIELDS step time_ps replica epot_kJmol <cvs>), replica_windows.dat, rest2.json (acceptance per pair),
checkpoint/ (as reus; rerunning the same command resumes). Static biases only. No conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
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
GLOBALS = ("rest2_lm1", "rest2_sqm1", "rest2_l", "rest2_sq")


def lambda_globals(lam: float) -> dict:
    return {"rest2_lm1": lam - 1.0, "rest2_sqm1": math.sqrt(lam) - 1.0, "rest2_l": lam, "rest2_sq": math.sqrt(lam)}


def apply_rest2(system, solute) -> dict:
    """Modify `system` in place for REST2 on atom set `solute` (globals at lambda = 1). Returns counts."""
    import openmm as mm
    import openmm.unit as u
    E, Q = u.kilojoule_per_mole, u.elementary_charge
    solute = set(int(a) for a in solute)
    nbs = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nbs) != 1:
        raise ValueError(f"rest2: needs exactly one NonbondedForce, the System has {len(nbs)}")
    nb = nbs[0]
    nb.addGlobalParameter("rest2_lm1", 0.0)
    nb.addGlobalParameter("rest2_sqm1", 0.0)
    for a in sorted(solute):
        q, sig, eps = nb.getParticleParameters(a)
        q, eps = q.value_in_unit(Q), eps.value_in_unit(E)
        if q != 0:
            nb.addParticleParameterOffset("rest2_sqm1", a, q, 0.0, 0.0)
        if eps != 0:
            nb.addParticleParameterOffset("rest2_lm1", a, 0.0, 0.0, eps)
    n_ex = 0
    for e in range(nb.getNumExceptions()):
        i, j, qq, sig, eps = nb.getExceptionParameters(e)
        qq, eps = qq.value_in_unit(Q * Q), eps.value_in_unit(E)
        inside = (i in solute) + (j in solute)
        if inside == 0 or (qq == 0 and eps == 0):
            continue
        nb.addExceptionParameterOffset("rest2_lm1" if inside == 2 else "rest2_sqm1", e, qq, 0.0, eps)
        n_ex += 1
    n_t = 0
    for f in [f for f in system.getForces() if isinstance(f, mm.PeriodicTorsionForce)]:
        ct = mm.CustomTorsionForce("(w * rest2_l + (1 - w) * rest2_sq) * k * (1 + cos(n * theta - theta0))")
        ct.addGlobalParameter("rest2_l", 1.0)
        ct.addGlobalParameter("rest2_sq", 1.0)
        for p in ("w", "k", "n", "theta0"):
            ct.addPerTorsionParameter(p)
        for t in range(f.getNumTorsions()):
            a, b, c, d, per, phase, k = f.getTorsionParameters(t)
            inside = sum(x in solute for x in (a, b, c, d))
            if inside == 0:
                continue
            ct.addTorsion(a, b, c, d, [1.0 if inside == 4 else 0.0, k.value_in_unit(E), float(per),
                                       phase.value_in_unit(u.radian)])
            f.setTorsionParameters(t, a, b, c, d, per, phase, 0.0)
            n_t += 1
        if ct.getNumTorsions():
            ct.setForceGroup(f.getForceGroup())
            ct.setUsesPeriodicBoundaryConditions(f.usesPeriodicBoundaryConditions())
            system.addForce(ct)
    return {"solute_atoms": len(solute), "exceptions": n_ex, "torsions": n_t}


def _ladder(cfg, topology):
    r = dict(cfg.extra.get("rest2") or {})
    unknown = set(r) - {"lambdas", "solute_residues", "solute_atoms", "exchange_every", "seed", "devices", "threads"}
    if unknown:
        raise ValueError(f"rest2: unknown keys {sorted(unknown)}")
    lam = [float(x) for x in (r.get("lambdas") or [])]
    if len(lam) < 2 or lam[0] != 1.0 or any(x <= 0 for x in lam) or any(b >= a for a, b in zip(lam, lam[1:])):
        raise ValueError("rest2.lambdas: at least two, the first 1.0, > 0 and strictly decreasing")
    if ("solute_residues" in r) == ("solute_atoms" in r):
        raise ValueError("rest2: give exactly one of solute_residues / solute_atoms")
    if "solute_atoms" in r:
        if isinstance(r["solute_atoms"], str):           # "sel:..." (cv.selection, TODOLIST 1215 H85)
            from ..cv.selection import resolve_entry
            g = resolve_entry(r["solute_atoms"], topology)
            solute = list(g) if isinstance(g, tuple) else [g]
        else:
            solute = [int(a) for a in r["solute_atoms"]]
    else:
        if topology is None:
            raise ValueError("rest2.solute_residues needs a topology")
        want = {int(x) for x in r["solute_residues"]}
        solute = [a.index for res in topology.residues() if res.index in want for a in res.atoms()]
    if not solute:
        raise ValueError("rest2: empty solute")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd" or b.update_schedule]
    if bad:
        raise ValueError(f"rest2: only static biases (path A, no update_schedule) are supported; {bad} are not")
    ex = int(r.get("exchange_every", 0))
    if ex < 1:
        raise ValueError("rest2.exchange_every must be >= 1")
    return lam, solute, ex, int(r.get("seed", 1)), _devices(r, "rest2")


class REST2:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        base = dataclasses.replace(self.cfg, extra={k: v for k, v in self.cfg.extra.items() if k != "rest2"})
        self.base = base
        self.job = Job.from_config(base, outdir=os.path.join(outdir, "_job"))
        self.lam, self.solute, self.ex, self.seed, (self.devices, self.threads) = _ladder(self.cfg, self.job.topology)
        self.K = len(self.lam)
        ro = self.job.run_opts
        if ro["segment_steps"] < 1 or self.ex % ro["segment_steps"]:
            raise ValueError(f"rest2: run.segment_steps {ro['segment_steps']} must divide exchange_every {self.ex}")
        self.outdir, self.ro = outdir, ro
        if self.threads > 1 and ro["platform"] not in ("CUDA", "OpenCL"):
            raise ValueError(f"{type(self).__name__.lower()}.threads {self.threads}: only on CUDA / OpenCL "
                             f"(the {ro['platform']} platform's Langevin random numbers come from one process-wide "
                             "generator)")
        self.beta = 1.0 / (KB * float(ro["temperature_K"]))

    def _set(self, c, w):
        for g, v in lambda_globals(self.lam[w]).items():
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
        counts = apply_rest2(job.system, self.solute)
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
            dump_config(self.base, os.path.join(d, "config.resolved.yaml"))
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
        head = "#! FIELDS step time_ps replica epot_kJmol " + " ".join(pa.cv_names) + "\n"
        files = []
        for w in range(self.K):
            p = os.path.join(self.outdir, f"win{w}", "colvar.dat")
            fresh = not os.path.exists(p)
            files.append(open(p, "a"))
            if fresh:
                files[w].write(head)
        rw = open(rw_path, "a")
        dt, seg = float(ro["timestep_ps"]), ro["segment_steps"]

        def write_rows():
            for k, c in enumerate(self.ctx):
                files[assign[k]].write(f"{step} {step * dt:.6f} {k} {self._epot(c):.12e} "
                                       + " ".join(f"{v:.12e}" for v in pa.cv_values(c)) + "\n")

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
                u_wi, u_wj1 = self._epot(ci), self._epot(cj)          # own windows
                self._set(ci, w + 1)
                u_w1i = self._epot(ci)
                self._set(cj, w)
                u_wj = self._epot(cj)
                delta = self.beta * (u_wj + u_w1i - u_wi - u_wj1)
                att[w] += 1
                if delta <= 0 or rng.random() < np.exp(-delta):
                    assign[i], assign[j] = w + 1, w                    # globals already set to the new windows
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
        out = {"lambdas": self.lam, "exchange_every": self.ex, "rounds": rnd, "steps": step, **counts,
               "acceptance": (acc / np.maximum(att, 1)).tolist(), "attempts": att.tolist()}
        with open(os.path.join(self.outdir, "rest2.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(REST2(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
