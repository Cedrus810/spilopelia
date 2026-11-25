"""Replay a 1120-05 pilot-2 group-B job from its last checkpoint with per-step logging (NaN diagnosis, 2026-11-23).

The copied outdir is resumed through api.Job exactly as the production command would (same config, same Sidecar
path); only the runner's integrator is wrapped so every step is taken one at a time and logged:
  step, Epot, Ekin, E_molink (MOLINK forces moved to force group 31), max |F| total / MOLINK with atom index,
  all CV values (runner readout, float64), finite-position check.
The last --ring states (positions, velocities, CVs) are kept in memory and written to ring_<step>.npz when a
non-finite position / energy appears or OpenMM raises; the run then stops. No runtime code is modified.

  python replay.py CONFIG --outdir DIR --steps ABS_STEP [--ring 200]
"""
import argparse
import collections
import os
import sys
import time

import numpy as np

GROUP = 31


class _Logged:
    """Integrator stand-in: step(n) = n single steps with a log line each; everything else is delegated."""

    def __init__(self, integ, ctx, readout, cv_names, logf, ring):
        self._i, self._c, self._r = integ, ctx, readout
        self._log = logf
        self._ring = collections.deque(maxlen=ring)
        self._t0 = time.monotonic()
        self._n = 0
        cols = ["step", "Epot", "Ekin", "E_molink", "Fmax_all", "atom_all", "Fmax_molink", "atom_molink"] + list(cv_names)
        logf.write("# " + " ".join(cols) + "\n")

    def __getattr__(self, name):
        return getattr(self._i, name)

    def _dump(self, step, why):
        path = os.path.join(os.path.dirname(self._log.name), f"ring_{step}.npz")
        if self._ring:
            st, pos, vel, cv = zip(*self._ring)
            np.savez_compressed(path, step=np.array(st), pos=np.array(pos), vel=np.array(vel), cv=np.array(cv))
        self._log.write(f"# STOP at step {step}: {why}; ring of {len(self._ring)} states -> {path}\n")
        self._log.flush()

    def step(self, n):
        import openmm.unit as u
        for _ in range(int(n)):
            try:
                self._i.step(1)
            except Exception as e:  # OpenMM's NaN check
                step = self._c.getStepCount()
                self._dump(step, f"{type(e).__name__}: {e}")
                raise
            st = self._c.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True,
                                  enforcePeriodicBox=False)
            sm = self._c.getState(getEnergy=True, getForces=True, groups={GROUP})
            step = self._c.getStepCount()
            pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            vel = st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
            f = np.linalg.norm(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), axis=1)
            fm = np.linalg.norm(sm.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), axis=1)
            ep = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            ek = st.getKineticEnergy().value_in_unit(u.kilojoule_per_mole)
            em = sm.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            finite = bool(np.isfinite(pos).all() and np.isfinite(ep) and np.isfinite(f).all())
            cv = np.asarray(self._r.values_from_state(st), dtype=np.float64) if finite else np.full(1, np.nan)
            ia, im = int(np.argmax(f)), int(np.argmax(fm))
            self._log.write(f"{step} {ep:.6f} {ek:.6f} {em:.6f} {f[ia]:.3f} {ia} {fm[im]:.3f} {im} "
                            + " ".join(f"{x:.10g}" for x in cv) + "\n")
            self._ring.append((step, pos.astype(np.float64), vel.astype(np.float64), cv))
            self._n += 1
            if self._n % 1000 == 0:
                self._log.flush()
                el = time.monotonic() - self._t0
                print(f"[replay] step {step}  {self._n / el:.1f} logged steps/s", flush=True)
            if not finite:
                self._dump(step, "non-finite position / energy / force")
                raise RuntimeError(f"replay: non-finite state at step {step}")
            if self.fd_threshold is not None and fm[im] > self.fd_threshold and self._nfd < self.fd_max:
                self._fd(step, pos, im, sm, cv)

    fd_threshold = None
    fd_max = 200
    _nfd = 0

    def _fd(self, step, pos, atom, sm, cv):
        """Central finite difference of the MOLINK-group energy on the atom with the largest MOLINK force, h = 1e-4
        and 1e-5 nm, against the analytic MOLINK force; positions are restored exactly afterwards."""
        import openmm.unit as u
        fa = sm.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[atom]
        out = []
        for h in (1e-4, 1e-5):
            g = np.zeros(3)
            for d in range(3):
                e = []
                for sgn in (1.0, -1.0):
                    p = pos.copy()
                    p[atom, d] += sgn * h
                    self._c.setPositions(p * u.nanometer)
                    e.append(self._c.getState(getEnergy=True, groups={GROUP}).getPotentialEnergy()
                             .value_in_unit(u.kilojoule_per_mole))
                g[d] = -(e[0] - e[1]) / (2 * h)
            out.append(g)
        self._c.setPositions(pos * u.nanometer)
        rel = [float(np.linalg.norm(g - fa) / np.linalg.norm(fa)) for g in out]
        if self._nfd == 0:
            self._fdf.write("# step atom |F_an| F_an(xyz) F_fd_1e-4(xyz) F_fd_1e-5(xyz) rel_1e-4 rel_1e-5 s z\n")
        self._fdf.write(f"{step} {atom} {np.linalg.norm(fa):.3f} " + " ".join(f"{x:.4f}" for x in fa) + " "
                        + " ".join(f"{x:.4f}" for g in out for x in g) + f" {rel[0]:.3e} {rel[1]:.3e} "
                        + f"{cv[-2]:.6f} {cv[-1]:.6f}\n")
        self._fdf.flush()
        self._nfd += 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int, required=True, help="absolute target step")
    ap.add_argument("--ring", type=int, default=200)
    ap.add_argument("--fd-threshold", type=float, default=None,
                    help="finite-difference check of the MOLINK force when its max |F| exceeds this (kJ/mol/nm)")
    a = ap.parse_args(argv)
    from om_sampling.runtime import api

    job = api.Job.from_config(a.config, outdir=a.outdir)
    wired = job._wired

    def patched():
        n0 = job.system.getNumForces()  # forces added by _wired = the MOLINK forces (PathAMolink / PathBMolink)
        ctx, pa, metad, runner = wired()
        added = list(range(n0, job.system.getNumForces()))
        for k in added:
            job.system.getForce(k).setForceGroup(GROUP)
        n = len(added)
        print("[replay] added forces: " + ", ".join(f"{k}:{type(job.system.getForce(k)).__name__}" for k in added),
              flush=True)
        if n == 0:
            raise RuntimeError("replay: _wired added no force to the System")
        ctx.reinitialize()  # before runner.run: the resume path then loads the checkpoint and re-commits as usual
        logf = open(os.path.join(a.outdir, "replay_steps.dat"), "a")
        names = list(getattr(runner.readout, "cv_names", []) or [])
        runner.integrator = _Logged(runner.integrator, ctx, runner.readout, names, logf, a.ring)
        if a.fd_threshold is not None:
            runner.integrator.fd_threshold = a.fd_threshold
            runner.integrator._fdf = open(os.path.join(a.outdir, "fd_check.dat"), "a")
        print(f"[replay] {n} MOLINK force(s) -> group {GROUP}; readout {type(runner.readout).__name__}; "
              f"{len(names)} CV names", flush=True)
        return ctx, pa, metad, runner

    job._wired = patched
    return job.run(a.steps)


if __name__ == "__main__":
    sys.exit(main() or 0)
