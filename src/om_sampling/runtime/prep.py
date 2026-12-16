"""System preparation before a production run (2026-12-16, TODOLIST 1215 H52): minimize, heat, equilibrate with
restraints, release. One Context; plain OpenMM (no biases, no CVs).

    PYTHONPATH=src:/path/to/molink python -m om_sampling.runtime.prep CONFIG OUTDIR

CONFIG: an api config (system loader, run: temperature_K / friction_per_ps / timestep_ps / platform / precision /
seed / hydrogen_mass_amu) plus a `prep:` block (all optional):
    prep: {minimize_iterations: 0 (= until converged, OpenMM's default), minimize_tolerance: 10.0 (kJ/mol/nm),
           heat_steps: 10000, heat_from_K: 10.0, heat_stages: 10,
           restrain: heavy | backbone | none | "sel:..." (default heavy: non-hydrogen atoms of non-water, non-ion
           residues; a cv.selection string picks any atoms, 2026-12-16 H86),
           restraint_k: 1000.0 (kJ/mol/nm^2), npt_steps: 10000 (0 = skip NPT), pressure_bar: 1.0,
           release_steps: 10000 (restraint scaled to 0 linearly in release_stages, then held), release_stages: 5,
           final_steps: 0 (unrestrained, NPT if npt_steps > 0)}
Stages: (1) LocalEnergyMinimizer with the restraints on; (2) NVT heating, the integrator temperature raised from
heat_from_K to run.temperature_K in heat_stages equal steps (velocities drawn at heat_from_K), restraints on;
(3) NPT (MonteCarloBarostat every 25 steps) at temperature_K with restraints, skipped if npt_steps = 0 or the System
is not periodic; (4) restraint released in release_stages steps; (5) final_steps unrestrained.
Restraints: a CustomExternalForce k * periodicdistance(x, y, z, x0, y0, z0)^2 / 2 (positions after loading as
references, global "prep_k").

Output (OUTDIR): system.xml (the loader's System as loaded: no restraint, no barostat added by prep), final.pdb (last
positions and box; the `openmm_xml` loader reads system.xml + final.pdb), prep.json (energies after each stage,
box volume, steps), state.xml (OpenMM State with velocities, for reference). No conclusions are written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from ..spec.config import load_config

WATER = {"HOH", "WAT", "TIP3", "TIP4", "SOL", "T3P", "T4P", "SPC"}
IONS = {"NA", "CL", "K", "MG", "CA", "ZN", "NA+", "CL-", "K+", "Na+", "Cl-", "SOD", "CLA", "POT"}
BACKBONE = {"N", "CA", "C", "O"}


def _restrained(topology, mode: str) -> list:
    if mode == "none" or topology is None:
        return []
    if mode.startswith("sel:"):                          # any cv.selection "sel:" string (TODOLIST 1215 H86)
        from ..cv.selection import select
        return list(select(topology, mode[4:]))
    out = []
    for a in topology.atoms():
        if a.residue.name.strip().upper() in WATER or a.residue.name.strip() in IONS:
            continue
        if a.element is not None and a.element.symbol == "H":
            continue
        if mode == "backbone" and a.name not in BACKBONE:
            continue
        out.append(a.index)
    return out


def run(config_path: str, outdir: str) -> dict:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from .api import Job
    cfg = load_config(config_path)
    p = dict(cfg.extra.get("prep") or {})
    known = {"minimize_iterations", "minimize_tolerance", "heat_steps", "heat_from_K", "heat_stages", "restrain",
             "restraint_k", "npt_steps", "pressure_bar", "release_steps", "release_stages", "final_steps"}
    if set(p) - known:
        raise ValueError(f"prep: unknown keys {sorted(set(p) - known)}")
    mode = p.get("restrain", "heavy")
    if mode not in ("heavy", "backbone", "none") and not mode.startswith("sel:"):
        raise ValueError("prep.restrain must be heavy | backbone | none | a \"sel:...\" selection")
    job = Job.from_config(cfg, outdir=os.path.join(outdir, "_job"))
    ro = job.run_opts
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "system.xml"), "w") as fh:
        fh.write(mm.XmlSerializer.serialize(job.system))
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(job.system))
    T = float(ro["temperature_K"])
    pos = job.positions if isinstance(job.positions, u.Quantity) else np.asarray(job.positions) * u.nanometer
    idx = _restrained(job.topology, mode)
    if idx:
        rf = mm.CustomExternalForce("0.5*prep_k*periodicdistance(x, y, z, x0, y0, z0)^2")
        rf.addGlobalParameter("prep_k", float(p.get("restraint_k", 1000.0)))
        for par in ("x0", "y0", "z0"):
            rf.addPerParticleParameter(par)
        xyz = np.asarray(pos.value_in_unit(u.nanometer))
        for i in idx:
            rf.addParticle(i, [float(v) for v in xyz[i]])
        system.addForce(rf)
    periodic = system.usesPeriodicBoundaryConditions()
    npt = int(p.get("npt_steps", 10000))
    if npt > 0 and periodic:
        baro = mm.MonteCarloBarostat(float(p.get("pressure_bar", 1.0)) * u.bar, T * u.kelvin, 0)   # off until NPT
        baro.setRandomNumberSeed(int(ro["seed"]) + 7)
        system.addForce(baro)
        baro_index = system.getNumForces() - 1
    else:
        baro_index = None
    T0 = float(p.get("heat_from_K", 10.0))
    integ = mm.LangevinMiddleIntegrator(T0 * u.kelvin, ro["friction_per_ps"] / u.picosecond,
                                        ro["timestep_ps"] * u.picoseconds)
    integ.setRandomNumberSeed(int(ro["seed"]))
    plat = mm.Platform.getPlatformByName(ro["platform"])
    props = {"Precision": ro["precision"]} if plat.getName() in ("CUDA", "OpenCL") else {}
    c = mm.Context(system, integ, plat, props)
    if job.box is not None:
        c.setPeriodicBoxVectors(*(job.box if isinstance(job.box, u.Quantity)
                                  else np.asarray(job.box, dtype=np.float64) * u.nanometer))
    c.setPositions(pos)
    log = []

    def note(stage, steps):
        st = c.getState(getEnergy=True)
        bx = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer) if periodic else None
        log.append({"stage": stage, "steps": steps,
                    "epot_kJmol": st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                    "volume_nm3": None if bx is None else float(np.linalg.det(bx))})

    note("start", 0)
    mm.LocalEnergyMinimizer.minimize(c, float(p.get("minimize_tolerance", 10.0)),
                                     int(p.get("minimize_iterations", 0)))
    note("minimized", 0)
    c.setVelocitiesToTemperature(T0 * u.kelvin, int(ro["seed"]) + 1000000)
    hs, nst = int(p.get("heat_steps", 10000)), max(1, int(p.get("heat_stages", 10)))
    for k in range(nst):
        integ.setTemperature((T0 + (T - T0) * (k + 1) / nst) * u.kelvin)
        integ.step(hs // nst + (1 if k < hs % nst else 0))
    note("heated", hs)
    integ.setTemperature(T * u.kelvin)
    if baro_index is not None:
        system.getForce(baro_index).setFrequency(25)
        c.reinitialize(preserveState=True)
        integ.step(npt)
        note("npt_restrained", npt)
    rs, rst = int(p.get("release_steps", 10000)), max(1, int(p.get("release_stages", 5)))
    if idx:
        k0 = float(p.get("restraint_k", 1000.0))
        for k in range(rst):
            c.setParameter("prep_k", k0 * (1 - (k + 1) / rst))
            integ.step(rs // rst + (1 if k < rs % rst else 0))
        note("released", rs)
    fs = int(p.get("final_steps", 0))
    if fs:
        integ.step(fs)
        note("final", fs)
    st = c.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
    top = job.topology                                   # this Job's own copy (the loader built it for prep)
    if top is None:
        raise ValueError("prep: the loader gave no topology, cannot write final.pdb")
    if periodic:
        top.setPeriodicBoxVectors(st.getPeriodicBoxVectors())
    with open(os.path.join(outdir, "final.pdb"), "w") as fh:
        app.PDBFile.writeFile(top, st.getPositions(), fh, keepIds=True)
    with open(os.path.join(outdir, "state.xml"), "w") as fh:
        fh.write(mm.XmlSerializer.serialize(st))
    out = {"restrained_atoms": len(idx), "restrain": mode, "npt": baro_index is not None, "stages": log}
    with open(os.path.join(outdir, "prep.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    a = ap.parse_args(argv)
    print(json.dumps(run(a.config, a.outdir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
