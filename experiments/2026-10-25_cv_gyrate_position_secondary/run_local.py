"""Local (CPU, Reference platform) evidence for the gyrate / position / secondary-structure CV batch
(docs/cv_gyrate_position_secondary.md). The `plumed driver` oracle for these CVs runs only on 181 (plumed4dev
needs GLIBC >= 2.43); that part is `tests/plumed_driver/test_gyrate_position_ss_plumed.py`, to be run there.

Usage (project root, openmm_dev):
    PYTHONPATH=src:tests python experiments/2026-10-25_cv_gyrate_position_secondary/run_local.py \
        --outdir experiments/2026-10-25_cv_gyrate_position_secondary/out
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tests"))


def main(outdir):
    import openmm as mm
    import openmm.unit as u
    import torch

    import protein_case
    from om_sampling.backends.torch.cvset import CVSet
    from om_sampling.cv.reference import evaluate
    from om_sampling.runtime.openmm_torchforce import PathABias
    from om_sampling.spec import BiasSpec

    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, "run_local.log"), "w")

    def say(*a):
        print(*a)
        print(*a, file=log, flush=True)

    pc = protein_case.load(n_frames=6)
    cvs = protein_case.resolved(pc)
    say(f"topology: {pc.n_atoms} atoms, 2 chains (14 + 8 residues, GLY with HA2 in the CB slot); box 6 nm cube")
    say("segments: " + str({c.name: len(c.parameters["segments"]) for c in cvs
                            if c.kind in ("alpharmsd", "antibetarmsd")}))

    setmod = CVSet(cvs, pc.masses, True)
    scripted = torch.jit.script(setmod)
    frozen = torch.jit.freeze(scripted.eval())
    box = torch.tensor(pc.box, dtype=torch.float64)
    worst64 = worst32 = 0.0
    for f in pc.frames:
        ref = np.array(list(evaluate(cvs, f, pc.box, pc.masses).values()))
        t = torch.tensor(f, dtype=torch.float64)
        for m in (setmod, scripted, frozen):
            worst64 = max(worst64, np.abs(m(t, box).detach().numpy() - ref).max() / max(1.0, np.abs(ref).max()))
        t32 = torch.tensor(f, dtype=torch.float32)
        worst32 = max(worst32, np.abs(setmod(t32, box.to(torch.float32)).detach().numpy() - ref).max())
    say(f"eager + scripted + frozen vs numpy reference: worst relative {worst64:.2e} (float64)")
    say(f"float32 input vs numpy float64: max |diff| {worst32:.2e}")

    # autograd vs central finite differences, per CV
    jac = torch.autograd.functional.jacobian(lambda t: setmod(t, box),
                                              torch.tensor(pc.frames[1], dtype=torch.float64)).numpy()
    h, worst = 1e-6, np.zeros(len(cvs))
    for i in range(0, pc.n_atoms, 5):
        for c in range(3):
            pp, pm = pc.frames[1].copy(), pc.frames[1].copy()
            pp[i, c] += h
            pm[i, c] -= h
            fd = np.array([(evaluate([cv], pp, pc.box, pc.masses)[cv.name]
                            - evaluate([cv], pm, pc.box, pc.masses)[cv.name]) / (2 * h) for cv in cvs])
            worst = np.maximum(worst, np.abs(fd - jac[:, i, c]) / np.maximum(np.abs(fd), 1e-6))
    say("autograd vs central FD (h = 1e-6 nm), worst relative per CV: "
        + ", ".join(f"{cv.name}={w:.1e}" for cv, w in zip(cvs, worst)))

    # frozen TorchForce inside OpenMM: CV readout, forces, 50-step dynamics (Reference platform)
    sel = ["rg", "rgm", "px", "pg", "a", "ao", "ab", "abo"]
    byname = {c.name: c for c in cvs}
    sel_cvs = [byname[n] for n in sel]
    biases = [BiasSpec("b", "harmonic", sel, {"kappa": [200.0, 200.0, 50.0, 50.0, 30.0, 30.0, 10.0, 10.0],
                                               "at": [0.6, 0.6, 0.0, 0.0, 0.05, 0.05, 0.5, 0.5]})]
    system = mm.System()
    for m in pc.masses:
        system.addParticle(m)
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in pc.box])
    zero = mm.CustomNonbondedForce("0.0")          # periodicity switch, zero energy
    zero.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    zero.setCutoffDistance(2.9 * u.nanometer)
    for _ in pc.masses:
        zero.addParticle([])
    system.addForce(zero)
    bias = PathABias(sel_cvs, biases, system, pc.topology)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(u.Quantity(pc.frames[0], u.nanometer))
    readout = np.array(bias.cv_values(ctx))
    st = ctx.getState(getEnergy=True, getForces=True)
    f0 = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    say(f"PathABias (frozen TorchForce, Reference): readout {np.round(readout, 6)}")
    say(f"  bias energy {st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole):.6f} kJ/mol, "
        f"max|F| {np.abs(f0).max():.4f} kJ/mol/nm, finite {bool(np.isfinite(f0).all())}")
    ctx.setVelocitiesToTemperature(300.0, 1234)
    ctx.getIntegrator().step(50)
    e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    say(f"  after 50 x 1 fs steps: energy {e:.6f}, finite {bool(np.isfinite(e))}, "
        f"readout {np.round(np.array(bias.cv_values(ctx)), 6)}")

    # non-periodic system (no box passed): the antibeta strand translation must not touch a zero box
    np_cvs = [c for c in cvs if c.kind == "antibetarmsd"]
    npmod = CVSet(np_cvs, pc.masses, False)
    t = torch.tensor(pc.frames[0], dtype=torch.float64)
    v = npmod(t, torch.zeros((3, 3), dtype=torch.float64)).detach().numpy()
    ref = np.array(list(evaluate(np_cvs, pc.frames[0], None, pc.masses, use_pbc=False).values()))
    say(f"non-periodic (no box): antibeta {np.round(v, 6)} vs numpy {np.round(ref, 6)}, "
        f"max |diff| {np.abs(v - ref).max():.1e}, finite {bool(np.isfinite(v).all())}")
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    main(ap.parse_args().outdir)
