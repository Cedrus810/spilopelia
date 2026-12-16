"""Simulated annealing: Langevin dynamics with a time-dependent bath temperature (2026-12-16, TODOLIST 1215 H103).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.anneal CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus an `anneal:` block:
    anneal: {points: [[0, 300], [50000, 600], [100000, 300]] (step, K; steps strictly increasing from 0, T > 0),
             cycles: 1, scale_velocities: false}
T(step) is piecewise linear between the points (GROMACS annealing-points style) and repeats every last-point step for
`cycles` cycles (held at the final point afterwards); default total steps = cycles x last-point step (run.steps or
--steps override). The integrator (LangevinMiddle, run.friction_per_ps / timestep_ps / seed) gets T(step) at the start
of every run.segment_steps block; with scale_velocities the velocities are also rescaled by sqrt(T_new / T_old) at each
change (instant re-thermalization; the thermostat alone relaxes on 1 / friction). Velocities start at T(0).

Output (OUTDIR): colvar.dat (FIELDS step time_ps T_K epot_kJmol <cvs>, every segment), final.pdb (last positions),
anneal.json (points, cycles, steps, lowest potential energy seen at a row and its step), lowest.pdb (positions at that
row), checkpoint/ (OpenMM checkpoint + state.json; rerunning the same command resumes). Static biases only. No
conclusions are written.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np

from ..spec.bias import STATIC_KINDS
from ..spec.config import load_config


def _schedule(cfg):
    r = dict(cfg.extra.get("anneal") or {})
    unknown = set(r) - {"points", "cycles", "scale_velocities"}
    if unknown:
        raise ValueError(f"anneal: unknown keys {sorted(unknown)}")
    pts = [(int(s), float(t)) for s, t in (r.get("points") or [])]
    if len(pts) < 2 or pts[0][0] != 0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])) or \
            any(not (np.isfinite(t) and t > 0) for _, t in pts):
        raise ValueError("anneal.points: >= 2 [step, K] pairs, steps strictly increasing from 0, T finite > 0")
    cyc = int(r.get("cycles", 1))
    if cyc < 1:
        raise ValueError("anneal.cycles must be >= 1")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.update_schedule]
    if bad:
        raise ValueError(f"anneal: only static biases (path A, no update_schedule) are supported; {bad} are not")
    return pts, cyc, bool(r.get("scale_velocities", False))


def temperature(step: int, pts, cycles: int) -> float:
    period = pts[-1][0]
    if step >= cycles * period:
        return pts[-1][1]
    s = step % period
    xs, ts = [p[0] for p in pts], [p[1] for p in pts]
    return float(np.interp(s, xs, ts))


class Anneal:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        self.pts, self.cycles, self.scale = _schedule(self.cfg)
        extra = {k: v for k, v in self.cfg.extra.items() if k != "anneal"}
        extra["run"] = dict(extra.get("run") or {}, temperature_K=self.pts[0][1])
        self.job = Job.from_config(dataclasses.replace(self.cfg, extra=extra), outdir=os.path.join(outdir, "_job"))
        self.outdir, self.ro = outdir, self.job.run_opts
        if self.ro["segment_steps"] < 1:
            raise ValueError("anneal: run.segment_steps must be >= 1")
        self.explicit_steps = "steps" in (self.cfg.extra.get("run") or {})

    def run(self, steps: int | None = None) -> dict:
        import openmm as mm
        import openmm.app as app
        import openmm.unit as u
        from .openmm_torchforce import PathABias
        if steps is None:
            steps = self.ro["steps"] if self.explicit_steps else self.cycles * self.pts[-1][0]
        steps = int(steps)
        job, ro = self.job, self.ro
        ck = os.path.join(self.outdir, "checkpoint")
        os.makedirs(ck, exist_ok=True)
        pa = PathABias.from_config(job.config, job.system, job.topology, cuda_graphs=bool(ro["cuda_graphs"]))
        plat = mm.Platform.getPlatformByName(ro["platform"])
        props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
        T0 = temperature(0, self.pts, self.cycles)
        integ = mm.LangevinMiddleIntegrator(T0 * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                            ro["timestep_ps"] * u.picoseconds)
        integ.setRandomNumberSeed(ro["seed"])
        c = mm.Context(job.system, integ, plat, props)
        if job.box is not None:
            c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                      else np.asarray(job.box, dtype=np.float64) * u.nanometer))
        c.setPositions(job.positions if isinstance(job.positions, u.Quantity)
                       else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
        c.setVelocitiesToTemperature(T0 * u.kelvin, ro["seed"] + 1000000)
        step, T, best = 0, T0, (float("inf"), -1)
        st_path = os.path.join(ck, "state.json")
        cv_path = os.path.join(self.outdir, "colvar.dat")
        if os.path.exists(st_path):                       # resume
            st = json.load(open(st_path))
            step, T, best = st["step"], st["T"], tuple(st["best"])
            c.loadCheckpoint(open(os.path.join(ck, "anneal.chk"), "rb").read())
            lines = open(cv_path).readlines()[:st["colvar_lines"]]
            open(cv_path, "w").writelines(lines)
        integ.setTemperature(T * u.kelvin)
        head = "#! FIELDS step time_ps T_K epot_kJmol " + " ".join(pa.cv_names) + "\n"
        fresh = not os.path.exists(cv_path)
        fh = open(cv_path, "a")
        if fresh:
            fh.write(head)
        dt, seg = float(ro["timestep_ps"]), ro["segment_steps"]
        top = job.topology

        def save_pdb(path):
            if top is None:
                return
            s_ = c.getState(getPositions=True)
            with open(path, "w") as f:
                app.PDBFile.writeFile(top, s_.getPositions(), f)

        def row():
            nonlocal best
            e = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            fh.write(f"{step} {step * dt:.6f} {T:.6f} {e:.12e} " + " ".join(f"{v:.12e}" for v in pa.cv_values(c)) + "\n")
            if e < best[0]:
                best = (e, step)
                save_pdb(os.path.join(self.outdir, "lowest.pdb"))

        if step == 0 and os.path.getsize(cv_path) == len(head):
            row()
        blocks = 0
        while step < steps:
            Tn = temperature(step, self.pts, self.cycles)
            if Tn != T:
                if self.scale:
                    v = c.getState(getVelocities=True).getVelocities(asNumpy=True)
                    c.setVelocities(v * np.sqrt(Tn / T))
                integ.setTemperature(Tn * u.kelvin)
                T = Tn
            m = min(seg, steps - step)
            integ.step(m)
            step += m
            row()
            blocks += 1
            if blocks % int(ro["checkpoint_every"]) == 0 or step >= steps:
                fh.flush()
                with open(os.path.join(ck, "anneal.chk.tmp"), "wb") as f:
                    f.write(c.createCheckpoint())
                os.replace(os.path.join(ck, "anneal.chk.tmp"), os.path.join(ck, "anneal.chk"))
                st = {"step": step, "T": T, "best": list(best), "colvar_lines": sum(1 for _ in open(cv_path))}
                with open(st_path + ".tmp", "w") as f:
                    json.dump(st, f)
                os.replace(st_path + ".tmp", st_path)
        fh.close()
        save_pdb(os.path.join(self.outdir, "final.pdb"))
        out = {"points": self.pts, "cycles": self.cycles, "scale_velocities": self.scale, "steps": step,
               "lowest_epot_kJmol": best[0], "lowest_step": best[1]}
        with open(os.path.join(self.outdir, "anneal.json"), "w") as f:
            json.dump(out, f, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(Anneal(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
