"""Potential energy per Force of a config's System (path A bias force included) at the loader positions or at the
frames of a trajectory (2026-12-16, TODOLIST 1215 H95). Reference platform by default; nothing is stepped.

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.energy_decomp CONFIG [--traj TRAJ [--top PDB]]
        [--stride 1] [--platform Reference] [--out decomp.json]

Every Force of the System goes to its own force group (in System order; at most 32 Forces) and the path A TorchForce
of the config's static biases (PathABias) is added last; each frame's energies are read group by group. Output per
frame: {Force class name #index: kJ/mol} and the total, plus the sum over groups (must equal the total: a check of the
group bookkeeping, printed). Path B (table) biases are not included (they live in the Sidecar). No conclusions.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np


def run(config_path, traj=None, top=None, stride=1, platform="Reference") -> dict:
    import openmm as mm
    import openmm.unit as u
    from ..spec.bias import STATIC_KINDS
    from ..spec.config import load_config
    from .api import Job
    from .openmm_torchforce import PathABias
    cfg = load_config(config_path)
    static = tuple(b for b in cfg.biases if b.kind in STATIC_KINDS)
    base = dataclasses.replace(cfg, biases=static, extra={k: v for k, v in cfg.extra.items() if k != "sidecar"})
    job = Job.from_config(base, outdir=os.path.join(os.path.dirname(os.path.abspath(config_path)), "_decomp"))
    system = job.system
    if static:
        PathABias(job.config.cvs, list(static), system, job.topology, cuda_graphs=False, readout_device="cpu")
    if system.getNumForces() > 32:
        raise ValueError(f"energy_decomp: {system.getNumForces()} Forces, at most 32 force groups")
    labels = []
    for i, f in enumerate(system.getForces()):
        f.setForceGroup(i)
        name = f.getName() if hasattr(f, "getName") else type(f).__name__    # plugin forces (TorchForce) come back
        labels.append(f"{name}#{i}")                                         # as Force through SWIG; getName knows
    plat = mm.Platform.getPlatformByName(platform)
    c = mm.Context(system, mm.VerletIntegrator(0.001), plat)
    frames = []
    if traj is None:
        frames.append((job.positions, job.box))
    else:
        import mdtraj as md
        t = md.load(traj, top=top or md.Topology.from_openmm(job.topology), stride=stride)
        for k in range(t.n_frames):
            frames.append((t.xyz[k].astype(np.float64) * u.nanometer,
                           None if t.unitcell_vectors is None else t.unitcell_vectors[k].astype(np.float64) * u.nanometer))
    out = []
    for pos, box in frames:
        if box is not None:
            c.setPeriodicBoxVectors(*box)
        c.setPositions(pos)
        e = {lab: c.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
             for i, lab in enumerate(labels)}
        tot = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        out.append({"energies": e, "total": tot, "sum_of_groups": float(sum(e.values()))})
    return {"forces": labels, "frames": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--traj", default=None)
    ap.add_argument("--top", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--platform", default="Reference")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = run(a.config, a.traj, a.top, a.stride, a.platform)
    txt = json.dumps(r, indent=1)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
