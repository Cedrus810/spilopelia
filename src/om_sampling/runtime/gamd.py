"""Gaussian-accelerated MD (Miao, Feher & McCammon, J. Chem. Theory Comput. 11, 3584 (2015)), one Context with a
CustomIntegrator; 2026-12-16, TODOLIST 1215 H44.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.gamd CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus a `gamd:` block:
    gamd: {boost: total | dihedral (default total), sigma0: 25.104 (kJ/mol; 6 kcal/mol, the paper's default),
           threshold: lower | upper (default lower), cmd_steps: N (conventional MD for the statistics)}
Boosted energy V (total: the whole potential energy, path A biases included; dihedral: the PeriodicTorsionForce(s),
moved to their own force group). Stage 1 (steps 0 .. cmd_steps, no boost): V is read every run.segment_steps steps
for Vmax, Vmin, Vavg, sigma_V. Then E and k are fixed (the paper's eqs.: lower: E = Vmax, k0 = min(1, sigma0 /
sigma_V (Vmax - Vmin) / (Vmax - Vavg)); upper: k0 = (1 - sigma0 / sigma_V) (Vmax - Vmin) / (Vavg - Vmin), E = Vmin +
(Vmax - Vmin) / k0, used if 0 < k0 <= 1, else the lower bound; k = k0 / (Vmax - Vmin)) and stage 2 runs with
dV = 0.5 k (E - V)^2 for V < E, forces F (1 - k (E - V)) on the boosted part. The equilibration stage of the paper
(parameters updated while boosting) is not done: the statistics come from stage 1 only.
Integrator: Langevin middle scheme (as OpenMM's LangevinMiddleIntegrator, with constraints), seed run.seed.

Output (OUTDIR): config.resolved.yaml (the config without the gamd block), colvar.dat (FIELDS step time_ps stage epot_kJmol dV_kJmol <cvs>, every run.segment_steps steps;
reweight with exp(dV / kT) over stage 2 rows, analysis.gamd), gamd.json (E, k0, k, the statistics, boost),
checkpoint/ (OpenMM checkpoint + state.json; rerunning the same command resumes). No conclusions are written.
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


def _opts(cfg):
    r = dict(cfg.extra.get("gamd") or {})
    unknown = set(r) - {"boost", "sigma0", "threshold", "cmd_steps"}
    if unknown:
        raise ValueError(f"gamd: unknown keys {sorted(unknown)}")
    boost = r.get("boost", "total")
    thr = r.get("threshold", "lower")
    if boost not in ("total", "dihedral") or thr not in ("lower", "upper"):
        raise ValueError("gamd.boost must be total | dihedral and gamd.threshold lower | upper")
    s0 = float(r.get("sigma0", 25.104))
    cmd = int(r.get("cmd_steps", 0))
    if not s0 > 0 or cmd < 1:
        raise ValueError("gamd.sigma0 must be > 0 and gamd.cmd_steps >= 1")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd" or b.update_schedule]
    if bad:
        raise ValueError(f"gamd: only static biases (path A, no update_schedule) are supported; {bad} are not")
    return boost, s0, thr, cmd


def gamd_parameters(vmax, vmin, vavg, vstd, sigma0, threshold="lower") -> tuple:
    """(E, k0, k) of GaMD (Miao et al. 2015) from the conventional-MD statistics."""
    if not vmax > vmin:
        raise ValueError("GaMD: Vmax must exceed Vmin (stage 1 too short?)")
    if threshold == "upper":
        k0 = (1.0 - sigma0 / vstd) * (vmax - vmin) / (vavg - vmin) if vstd > 0 else 0.0
        if 0.0 < k0 <= 1.0:
            return vmin + (vmax - vmin) / k0, k0, k0 / (vmax - vmin)
    k0 = min(1.0, sigma0 / vstd * (vmax - vmin) / (vmax - vavg)) if vstd > 0 and vmax > vavg else 1.0
    return vmax, k0, k0 / (vmax - vmin)


def _integrator(T, fric, dt, group):
    import openmm as mm
    f, en = ("f", "energy") if group is None else (f"f{group}", f"energy{group}")
    ig = mm.CustomIntegrator(dt)
    ig.addGlobalVariable("a", math.exp(-fric * dt))
    ig.addGlobalVariable("b", math.sqrt(1 - math.exp(-2 * fric * dt)))
    ig.addGlobalVariable("kT", KB * T)
    ig.addGlobalVariable("E", 0.0)
    ig.addGlobalVariable("k", 0.0)
    ig.addGlobalVariable("boostOn", 0.0)
    ig.addGlobalVariable("dV", 0.0)
    ig.addGlobalVariable("Vb", 0.0)
    ig.addPerDofVariable("x1", 0)
    ig.addPerDofVariable("fb", 0)
    ig.addUpdateContextState()
    ig.addComputeGlobal("Vb", en)
    ig.addComputeGlobal("dV", "boostOn*step(E-Vb)*0.5*k*(E-Vb)^2")
    ig.addComputePerDof("fb", f)                       # the boosted part's force (own step: one group per step)
    ig.addComputePerDof("v", "v + dt*(f - boostOn*step(E-Vb)*k*(E-Vb)*fb)/m")
    ig.addConstrainVelocities()
    ig.addComputePerDof("x", "x + 0.5*dt*v")
    ig.addComputePerDof("v", "a*v + b*sqrt(kT/m)*gaussian")
    ig.addComputePerDof("x", "x + 0.5*dt*v")
    ig.addComputePerDof("x1", "x")
    ig.addConstrainPositions()
    ig.addComputePerDof("v", "v + (x-x1)/dt")
    return ig


class GaMD:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        cfg = load_config(config_path)
        self.boost, self.sigma0, self.threshold, self.cmd = _opts(cfg)
        base = dataclasses.replace(cfg, extra={k: v for k, v in cfg.extra.items() if k != "gamd"})
        self.job = Job.from_config(base, outdir=os.path.join(outdir, "_job"))
        self.ro, self.outdir, self.base = self.job.run_opts, outdir, base
        if self.ro["mts_slow_every"] is not None:
            raise ValueError("gamd: run.mts_slow_every is not supported (own integrator)")

    def run(self, steps: int | None = None) -> dict:
        import openmm as mm
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        job, ro = self.job, self.ro
        steps = int(steps if steps is not None else ro["steps"])
        ck = os.path.join(self.outdir, "checkpoint")
        os.makedirs(ck, exist_ok=True)
        dump_config(self.base, os.path.join(self.outdir, "config.resolved.yaml"))
        group = None
        if self.boost == "dihedral":
            tors = [f for f in job.system.getForces() if isinstance(f, mm.PeriodicTorsionForce)]
            if not tors:
                raise ValueError("gamd.boost dihedral: the System has no PeriodicTorsionForce")
            used = {f.getForceGroup() for f in job.system.getForces() if f not in tors}
            group = max(set(range(32)) - used)
            for f in tors:
                f.setForceGroup(group)
        pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        T = float(ro["temperature_K"])
        ig = _integrator(T, float(ro["friction_per_ps"]), float(ro["timestep_ps"]), group)
        ig.setRandomNumberSeed(ro["seed"])
        plat = mm.Platform.getPlatformByName(ro["platform"])
        props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
        c = mm.Context(job.system, ig, plat, props)
        if job.box is not None:
            c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                      else np.asarray(job.box, dtype=np.float64) * u.nanometer))
        c.setPositions(job.positions if isinstance(job.positions, u.Quantity)
                       else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
        c.setVelocitiesToTemperature(T * u.kelvin, ro["seed"] + 1000000)
        stats = {"n": 0, "sum": 0.0, "sum2": 0.0, "max": -math.inf, "min": math.inf}
        par, step = None, 0
        st_path, cv_path = os.path.join(ck, "state.json"), os.path.join(self.outdir, "colvar.dat")
        if os.path.exists(st_path):
            st = json.load(open(st_path))
            step, stats, par = st["step"], st["stats"], st["par"]
            c.loadCheckpoint(open(os.path.join(ck, "gamd.chk"), "rb").read())
            lines = open(cv_path).readlines()[:st["colvar_lines"]]
            open(cv_path, "w").writelines(lines)
        if par is not None:
            ig.setGlobalVariableByName("E", par["E"])
            ig.setGlobalVariableByName("k", par["k"])
            ig.setGlobalVariableByName("boostOn", 1.0)
        head = "#! FIELDS step time_ps stage epot_kJmol dV_kJmol " + " ".join(pa.cv_names) + "\n"
        fresh = not os.path.exists(cv_path)
        fh = open(cv_path, "a")
        if fresh:
            fh.write(head)
        dt, seg = float(ro["timestep_ps"]), int(ro["segment_steps"])
        groups = None if group is None else {group}

        def vb():
            sk = c.getState(getEnergy=True) if groups is None else c.getState(getEnergy=True, groups=groups)
            return sk.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

        def row():
            V = vb()
            dv = 0.0 if par is None or V >= par["E"] else 0.5 * par["k"] * (par["E"] - V) ** 2
            e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            fh.write(f"{step} {step * dt:.6f} {1 if par is None else 2} {e:.12e} {dv:.12e} "
                     + " ".join(f"{v:.12e}" for v in pa.cv_values(c)) + "\n")
            return V

        if step == 0 and os.path.getsize(cv_path) == len(head):
            row()
        n_seg = 0
        while step < steps:
            m = min(seg, steps - step, (self.cmd - step) if par is None and step < self.cmd else seg)
            ig.step(m)
            step += m
            n_seg += 1
            V = row() if step % seg == 0 else vb()
            if par is None:
                stats["n"] += 1
                stats["sum"] += V
                stats["sum2"] += V * V
                stats["max"], stats["min"] = max(stats["max"], V), min(stats["min"], V)
                if step >= self.cmd:
                    avg = stats["sum"] / stats["n"]
                    std = math.sqrt(max(stats["sum2"] / stats["n"] - avg * avg, 0.0))
                    E, k0, k = gamd_parameters(stats["max"], stats["min"], avg, std, self.sigma0, self.threshold)
                    par = {"E": E, "k0": k0, "k": k, "Vmax": stats["max"], "Vmin": stats["min"], "Vavg": avg,
                           "sigmaV": std}
                    ig.setGlobalVariableByName("E", E)
                    ig.setGlobalVariableByName("k", k)
                    ig.setGlobalVariableByName("boostOn", 1.0)
            if n_seg % int(ro["checkpoint_every"]) == 0 or step >= steps:
                fh.flush()
                with open(os.path.join(ck, "gamd.chk.tmp"), "wb") as f:
                    f.write(c.createCheckpoint())
                os.replace(os.path.join(ck, "gamd.chk.tmp"), os.path.join(ck, "gamd.chk"))
                with open(st_path + ".tmp", "w") as f:
                    json.dump({"step": step, "stats": stats, "par": par,
                               "colvar_lines": sum(1 for _ in open(cv_path))}, f)
                os.replace(st_path + ".tmp", st_path)
        fh.close()
        out = {"boost": self.boost, "threshold": self.threshold, "sigma0": self.sigma0, "cmd_steps": self.cmd,
               "steps": step, "parameters": par}
        with open(os.path.join(self.outdir, "gamd.json"), "w") as f:
            json.dump(out, f, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(GaMD(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
