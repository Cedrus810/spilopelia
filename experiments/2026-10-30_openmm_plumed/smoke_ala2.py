"""Smoke: the source-built openmm-plumed (build/, not installed) on ala2 explicit, CUDA.

Same phi/psi harmonic restraint (kappa 200/150 kJ/mol/rad^2 at -1.2/2.9) once as PLUMED RESTRAINT through PlumedForce
and once as a native CustomCVForce; on MD frames, compare the bias energy and forces of the bias force group.
Then ms/step for base / +native / +PLUMED (smoke timing only; the card is a 2080 Ti on 181).

    LD_LIBRARY_PATH=plumed4dev/lib PYTHONPATH=experiments/2026-10-30_openmm_plumed/build/python \
        python experiments/2026-10-30_openmm_plumed/smoke_ala2.py --out experiments/2026-10-30_openmm_plumed/smoke
"""
import argparse
import os
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
from openmmplumed import PlumedForce

ALA2 = "/home/ruigengji/miniforge3/envs/openmm_dev/lib/python3.12/site-packages/openmmtools/data/alanine-dipeptide-explicit"
KAPPA, AT = (200.0, 150.0), (-1.2, 2.9)


def torsion_atoms(top):
    a = {(at.residue.index, at.name): at.index for at in top.atoms()}
    phi = [a[(0, "C")], a[(1, "N")], a[(1, "CA")], a[(1, "C")]]
    psi = [a[(1, "N")], a[(1, "CA")], a[(1, "C")], a[(2, "N")]]
    return phi, psi


def native_force(phi, psi):
    f = mm.CustomCVForce(
        "0.5*k1*d1^2 + 0.5*k2*d2^2; d1 = t1 - a1 - 6.283185307179586*floor((t1 - a1 + 3.141592653589793)/6.283185307179586);"
        " d2 = t2 - a2 - 6.283185307179586*floor((t2 - a2 + 3.141592653589793)/6.283185307179586)")
    for name, at in (("t1", phi), ("t2", psi)):
        t = mm.CustomTorsionForce("theta")
        t.addTorsion(*at, [])
        f.addCollectiveVariable(name, t)
    for k, v in (("k1", KAPPA[0]), ("k2", KAPPA[1]), ("a1", AT[0]), ("a2", AT[1])):
        f.addGlobalParameter(k, v)
    return f


def plumed_force(phi, psi, out):
    p1 = ",".join(str(i + 1) for i in phi)
    p2 = ",".join(str(i + 1) for i in psi)
    script = (f"phi: TORSION ATOMS={p1}\npsi: TORSION ATOMS={p2}\n"
              f"r: RESTRAINT ARG=phi,psi AT={AT[0]},{AT[1]} KAPPA={KAPPA[0]},{KAPPA[1]}\n"
              f"PRINT ARG=phi,psi,r.bias STRIDE=100 FILE={os.path.join(out, 'COLVAR')}\n")
    return PlumedForce(script)


def make(prmtop, extra, group=1):
    system = prmtop.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    if extra is not None:
        extra.setForceGroup(group)
        system.addForce(extra)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(20261030)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    return ctx, integ


def ms_per_step(ctx, integ, n):
    ctx.getState(getVelocities=True)
    t0 = time.perf_counter()
    integ.step(n)
    ctx.getState(getVelocities=True)
    return (time.perf_counter() - t0) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prmtop = app.AmberPrmtopFile(os.path.join(ALA2, "alanine-dipeptide.prmtop"))
    crd = app.AmberInpcrdFile(os.path.join(ALA2, "alanine-dipeptide.crd"))
    phi, psi = torsion_atoms(prmtop.topology)
    print("phi atoms", phi, "psi atoms", psi, flush=True)

    ctxs = {"base": make(prmtop, None), "native": make(prmtop, native_force(phi, psi)),
            "plumed": make(prmtop, plumed_force(phi, psi, a.out))}
    for ctx, _ in ctxs.values():
        ctx.setPeriodicBoxVectors(*crd.boxVectors)
        ctx.setPositions(crd.positions)

    # Correctness: frames from the PLUMED-biased run, both bias forces evaluated on the same positions.
    cp, ip = ctxs["plumed"]
    cn, _ = ctxs["native"]
    worst_e, worst_f = 0.0, 0.0
    for k in range(a.frames):
        ip.step(100)
        st = cp.getState(getPositions=True, enforcePeriodicBox=False)
        cn.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
        cn.setPositions(st.getPositions())
        sp = cp.getState(getEnergy=True, getForces=True, groups={1})
        sn = cn.getState(getEnergy=True, getForces=True, groups={1})
        ep = sp.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        en = sn.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        fp = sp.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        fn = sn.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        de, df = abs(ep - en), float(np.max(np.abs(fp - fn)))
        rel = df / max(float(np.max(np.abs(fn))), 1e-30)
        worst_e, worst_f = max(worst_e, de), max(worst_f, rel)
        print(f"frame {k}: E_plumed {ep:.6f} E_native {en:.6f} |dE| {de:.2e}  max|dF| {df:.2e} (rel {rel:.2e})",
              flush=True)
    print(f"worst |dE| {worst_e:.2e} kJ/mol, worst rel max|dF| {worst_f:.2e}", flush=True)

    # Smoke timing: warm up, then one measurement per configuration.
    for ctx, integ in ctxs.values():
        integ.step(200)
    for name, (ctx, integ) in ctxs.items():
        print(f"{name}: {ms_per_step(ctx, integ, a.steps):.4f} ms/step ({a.steps} steps, 2080 Ti, mixed)", flush=True)


if __name__ == "__main__":
    main()
