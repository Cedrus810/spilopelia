"""One Context of a config's System for many short unbiased runs (runtime.adaptive, runtime.milestoning; 2026-12-23). The config's own biases and Sidecar
are left out, as in runtime.committor; one bias can be put in and switched off for the free runs by leaving its force group out of the integration
(then it is not evaluated at all)."""
from __future__ import annotations

import dataclasses
import os

import numpy as np


class Shots:
    def __init__(self, config, outdir, bias=None, drop=()):
        """config: path or Config; bias: BiasSpec or None; drop: names of extra blocks that belong to the calling tool"""
        from ..spec.config import Config, load_config
        from .api import Job
        from .openmm_torchforce import PathABias
        cfg = config if isinstance(config, Config) else load_config(config)
        self.cfg = dataclasses.replace(cfg, biases=[] if bias is None else [bias], extra={k: v for k, v in cfg.extra.items() if k not in ("sidecar", *drop)})
        self.job = Job.from_config(self.cfg, outdir=os.path.join(outdir, "_job"))
        self.ro = self.job.run_opts
        self.pa = PathABias.from_config(self.job.config, self.job.system, self.job.topology, cuda_graphs=bool(self.ro["cuda_graphs"]))
        self.names, self.dt = list(self.pa.cv_names), float(self.ro["timestep_ps"])
        self.seed, self.context = int(self.ro["seed"]), None
        self.group = None
        if bias is not None:
            used = {f.getForceGroup() for k, f in enumerate(self.job.system.getForces()) if k != self.pa.force_index}
            self.group = next(g for g in range(31, -1, -1) if g not in used)
            self.job.system.getForce(self.pa.force_index).setForceGroup(self.group)

    def bias(self, on: bool):
        """with or without the bias in the forces of the following steps"""
        self.context.getIntegrator().setIntegrationForceGroups(set(range(32)) - (set() if on else {self.group}))

    def new(self, seed):
        """a fresh Context whose Langevin noise starts from `seed`"""
        import openmm as mm
        import openmm.unit as u
        ro = self.ro
        integ = mm.LangevinMiddleIntegrator(ro["temperature_K"] * u.kelvin, ro["friction_per_ps"] / u.picosecond, self.dt * u.picoseconds)
        integ.setRandomNumberSeed(int(seed))
        plat = mm.Platform.getPlatformByName(ro["platform"])
        props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
        self.context = None                                   # free the old one first
        self.context = mm.Context(self.job.system, integ, plat, props)

    def initial(self):
        """(positions, box or None) of the config's loader, nm"""
        import openmm.unit as u

        def nm(v):
            if isinstance(v, u.Quantity):
                v = v.value_in_unit(u.nanometer)
            return np.array([[float(c.value_in_unit(u.nanometer)) if isinstance(c, u.Quantity) else float(c) for c in r] for r in v])
        return nm(self.job.positions), None if self.job.box is None else nm(self.job.box)

    def set(self, x, box=None, v=None, velocity_seed=None):
        import openmm.unit as u
        c = self.context
        if box is not None:
            c.setPeriodicBoxVectors(*(np.asarray(box, dtype=np.float64) * u.nanometer))
        c.setPositions(np.asarray(x, dtype=np.float64) * u.nanometer)
        if v is not None:
            c.setVelocities(np.asarray(v, dtype=np.float64) * u.nanometer / u.picosecond)
        elif velocity_seed is not None:
            c.setVelocitiesToTemperature(self.ro["temperature_K"] * u.kelvin, int(velocity_seed))

    def get(self):
        """(positions, velocities, box or None)"""
        import openmm.unit as u
        s = self.context.getState(getPositions=True, getVelocities=True)
        return s.getPositions(asNumpy=True).value_in_unit(u.nanometer), s.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond), \
            s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if self.pa.use_pbc else None

    def step(self, n):
        self.context.getIntegrator().step(int(n))

    def cvs(self) -> np.ndarray:
        return np.asarray(self.pa.cv_values(self.context), dtype=np.float64)
