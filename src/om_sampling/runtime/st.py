"""Simulated tempering, one replica (Marinari & Parisi 1992; on-the-fly weights of Park & Pande, Phys. Rev. E 76,
016703 (2007)); 2026-12-16, TODOLIST 1215 H38.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.st CONFIG OUTDIR [--steps N]

CONFIG is an api config (system loader, cvs, static biases, run:) plus an `st:` block:
    st: {temperatures: [T_0, ...] (K, strictly increasing, >= 2), move_every: 500, seed: 1,
         weights: [g_0, ...] (optional, fixed dimensionless weights; default on the fly)}
One Context (integrator seed run.seed), starts at T_0 (velocities drawn at T_0). Every move_every steps a move from
slot i to a neighbour j = i +- 1 (chosen with probability 1/2 each; a move off the ladder is rejected) is accepted
with probability min(1, exp(-(beta_j - beta_i) U + g_j - g_i)), U = the whole potential energy (force field + path A
biases); on acceptance the integrator temperature becomes T_j and the velocities are scaled by sqrt(T_j / T_i).
Weights on the fly (Park & Pande eq. 6): g_0 = 0, g_{k+1} = g_k + (beta_{k+1} - beta_k) (E_k + E_{k+1}) / 2 with E_k
the running mean of U over the samples taken at T_k (a slot not yet visited takes the mean of the nearest visited
slot); recomputed at every move attempt. Changing weights make the run non-equilibrium until they settle; the
per-slot conditional distributions are canonical once they do (rows carry the slot, so the early part can be dropped).

Output (OUTDIR): colvar.dat (FIELDS step time_ps slot epot_kJmol <cvs>, every run.segment_steps steps; segment_steps
must divide move_every), st.json (visits and acceptance per slot, final weights), checkpoint/ (OpenMM checkpoint +
state.json: step, slot, RNG state, energy sums, counters, colvar line count; rerunning the same command resumes).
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
from ..spec.config import load_config
from .integrators import set_temperature

KB = 0.0083144626


def _ladder(cfg):
    r = dict(cfg.extra.get("st") or {})
    unknown = set(r) - {"temperatures", "move_every", "seed", "weights"}
    if unknown:
        raise ValueError(f"st: unknown keys {sorted(unknown)}")
    T = [float(t) for t in (r.get("temperatures") or [])]
    if len(T) < 2 or any(t <= 0 for t in T) or any(b <= a for a, b in zip(T, T[1:])):
        raise ValueError("st.temperatures: at least two, > 0 and strictly increasing")
    bad = [b.name for b in cfg.biases if b.kind not in STATIC_KINDS or b.kind == "abmd" or b.update_schedule]
    if bad:
        raise ValueError(f"st: only static biases (path A, no update_schedule) are supported; {bad} are not")
    ev = int(r.get("move_every", 0))
    if ev < 1:
        raise ValueError("st.move_every must be >= 1")
    w = r.get("weights")
    if w is not None:
        w = [float(v) for v in w]
        if len(w) != len(T) or not all(np.isfinite(w)):
            raise ValueError("st.weights: one finite value per temperature")
    return T, ev, int(r.get("seed", 1)), w


class ST:
    def __init__(self, config_path: str, outdir: str):
        from .api import Job
        self.cfg = load_config(config_path)
        self.T, self.every, self.seed, self.fixed = _ladder(self.cfg)
        self.K = len(self.T)
        extra = {k: v for k, v in self.cfg.extra.items() if k != "st"}
        extra["run"] = dict(extra.get("run") or {}, temperature_K=self.T[0])
        self.job = Job.from_config(dataclasses.replace(self.cfg, extra=extra), outdir=os.path.join(outdir, "_job"))
        ro = self.job.run_opts
        if ro["segment_steps"] < 1 or self.every % ro["segment_steps"]:
            raise ValueError(f"st: run.segment_steps {ro['segment_steps']} must divide move_every {self.every}")
        self.outdir, self.ro = outdir, ro
        self.beta = np.array([1.0 / (KB * t) for t in self.T])

    def weights(self, esum, ecount) -> np.ndarray:
        if self.fixed is not None:
            return np.array(self.fixed)
        seen = np.flatnonzero(ecount > 0)
        if len(seen) == 0:
            return np.zeros(self.K)
        E = np.array([esum[k] / ecount[k] if ecount[k] > 0 else
                      esum[seen[np.argmin(np.abs(seen - k))]] / ecount[seen[np.argmin(np.abs(seen - k))]]
                      for k in range(self.K)])
        g = np.zeros(self.K)
        for k in range(self.K - 1):
            g[k + 1] = g[k] + (self.beta[k + 1] - self.beta[k]) * 0.5 * (E[k] + E[k + 1])
        return g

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
        if ro["mts_slow_every"] is None:
            integ = mm.LangevinMiddleIntegrator(self.T[0] * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                                ro["timestep_ps"] * u.picoseconds)
        else:
            integ = job._mts_integrator(n_user)
        integ.setRandomNumberSeed(ro["seed"])
        c = mm.Context(job.system, integ, plat, props)
        if job.box is not None:
            c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                      else np.asarray(job.box, dtype=np.float64) * u.nanometer))
        c.setPositions(job.positions if isinstance(job.positions, u.Quantity)
                       else np.asarray(job.positions, dtype=np.float64) * u.nanometer)
        c.setVelocitiesToTemperature(self.T[0] * u.kelvin, ro["seed"] + 1000000)
        rng = np.random.default_rng(self.seed)
        slot, step = 0, 0
        esum, ecount = np.zeros(self.K), np.zeros(self.K)
        visits, acc, att = np.zeros(self.K), np.zeros(self.K), np.zeros(self.K)
        st_path = os.path.join(ck, "state.json")
        cv_path = os.path.join(self.outdir, "colvar.dat")
        if os.path.exists(st_path):                       # resume
            st = json.load(open(st_path))
            slot, step = st["slot"], st["step"]
            esum, ecount = np.array(st["esum"]), np.array(st["ecount"])
            visits, acc, att = np.array(st["visits"]), np.array(st["acc"]), np.array(st["att"])
            rng.bit_generator.state = st["rng"]
            c.loadCheckpoint(open(os.path.join(ck, "st.chk"), "rb").read())
            lines = open(cv_path).readlines()[:st["colvar_lines"]]
            open(cv_path, "w").writelines(lines)
        set_temperature(integ, self.T[slot])
        head = "#! FIELDS step time_ps slot epot_kJmol " + " ".join(pa.cv_names) + "\n"
        fresh = not os.path.exists(cv_path)
        fh = open(cv_path, "a")
        if fresh:
            fh.write(head)
        dt, seg = float(ro["timestep_ps"]), ro["segment_steps"]

        def epot():
            return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

        def row():
            e = epot()
            fh.write(f"{step} {step * dt:.6f} {slot} {e:.12e} " + " ".join(f"{v:.12e}" for v in pa.cv_values(c)) + "\n")

        if step == 0 and os.path.getsize(cv_path) == len(head):
            row()
        rounds = 0
        while step < steps:
            n = min(self.every, steps - step)
            done = 0
            while done < n:
                m = min(seg, n - done)
                integ.step(m)
                done += m
                step += m
                if step % seg == 0:
                    row()
            if n < self.every:
                break
            U = epot()
            esum[slot] += U
            ecount[slot] += 1
            visits[slot] += 1
            g = self.weights(esum, ecount)
            j = slot + (1 if rng.random() < 0.5 else -1)
            att[slot] += 1
            if 0 <= j < self.K:
                arg = -(self.beta[j] - self.beta[slot]) * U + g[j] - g[slot]
                if arg >= 0 or rng.random() < np.exp(arg):
                    v = c.getState(getVelocities=True).getVelocities(asNumpy=True)
                    c.setVelocities(v * np.sqrt(self.T[j] / self.T[slot]))
                    set_temperature(integ, self.T[j])
                    acc[slot] += 1
                    slot = j
            rounds += 1
            if rounds % int(ro["checkpoint_every"]) == 0 or step >= steps:
                fh.flush()
                with open(os.path.join(ck, "st.chk.tmp"), "wb") as f:
                    f.write(c.createCheckpoint())
                os.replace(os.path.join(ck, "st.chk.tmp"), os.path.join(ck, "st.chk"))
                st = {"step": step, "slot": slot, "esum": esum.tolist(), "ecount": ecount.tolist(),
                      "visits": visits.tolist(), "acc": acc.tolist(), "att": att.tolist(), "rng": rng.bit_generator.state,
                      "colvar_lines": sum(1 for _ in open(cv_path))}
                with open(st_path + ".tmp", "w") as f:
                    json.dump(st, f)
                os.replace(st_path + ".tmp", st_path)
        fh.close()
        out = {"temperatures": self.T, "move_every": self.every, "steps": step, "slot": slot,
               "visits": visits.tolist(), "acceptance": (acc / np.maximum(att, 1)).tolist(),
               "weights": self.weights(esum, ecount).tolist(), "weights_fixed": self.fixed is not None}
        with open(os.path.join(self.outdir, "st.json"), "w") as f:
            json.dump(out, f, indent=1)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    print(json.dumps(ST(a.config, a.outdir).run(a.steps)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
