"""MOLINK vs `plumed driver` directly for gyrate / group points / secondary structure (STATUS item 4 closure, after the
2026-11-15 group-chaining fix; user 2026-11-15 "好的 然后 还有哪里 没做完 （ 等一起 做完了 跑回归"). Until now MOLINK was only
compared with the TorchForce leg, which was compared with PLUMED. Method of experiments/2026-11-14_molink_plumed_rmsd:
the module sees float32 positions and writes float32 forces, so the frames are rounded to float32 for both sides and
the force bound adds 2 eps32 max|F|.

Cases:
  protein: tests/plumed_driver/test_gyrate_position_ss_plumed.py (synthetic two-chain protein, 4 frames): gyrate
           geometric / mass, position of an atom / a group, alpharmsd / antibetarmsd drmsd and optimal;
  dhfr:    DHFR crd + 4 frames (+ N(0, 0.02 nm)): gyrate of the 159 CA / of the 1268 protein heavy atoms (mass; the
           molecule spans more than half the box), COM distance of the first / last 600 heavy atoms, angle of three
           and torsion of four residue-group COMs.
  python parity2.py plumed <case>   (181, CPU, plumed4dev) -> ref_<case>.npz
  python parity2.py molink <case>   (fulda, CUDA double)   -> parity_<case>.log
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "plumed_driver")]
EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)


def case(name):
    """(cvs, biases, frames, box, masses, topology, make_system)"""
    import openmm as mm
    from om_sampling.spec import BiasSpec
    if name == "protein":
        import protein_case
        from test_gyrate_position_ss_plumed import _biases, _selected
        p = protein_case.load()
        cvs = _selected(p)

        def make():
            s = mm.System()
            for m in p.masses:
                s.addParticle(m)
            s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in p.box])
            z = mm.CustomNonbondedForce("0.0")
            z.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
            z.setCutoffDistance(2.9 * mm.unit.nanometer)
            for _ in p.masses:
                z.addParticle([])
            s.addForce(z)
            return s
        return cvs, _biases(), np.asarray(p.frames), np.asarray(p.box), np.asarray(p.masses), p.topology, make
    import openmm.app as app, openmm.unit as u, openmmtools
    from om_sampling.cv import resolve
    from om_sampling.spec import CVSpec
    d = os.path.join(os.path.dirname(openmmtools.__file__), "data", "dhfr")
    prm = app.AmberPrmtopFile(os.path.join(d, "JAC.prmtop")); crd = app.AmberInpcrdFile(os.path.join(d, "JAC.inpcrd"))
    x0 = np.array(crd.positions.value_in_unit(u.nanometer))
    box = np.array([[v.x, v.y, v.z] for v in crd.boxVectors.value_in_unit(u.nanometer)])
    make = lambda: prm.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds)
    s0 = make()
    masses = np.array([s0.getParticleMass(i).value_in_unit(u.dalton) for i in range(s0.getNumParticles())])
    top = prm.topology
    prot = [r for r in top.residues() if any(a.name == "CA" for a in r.atoms())]
    ca = tuple(a.index for r in prot for a in r.atoms() if a.name == "CA")
    heavy = tuple(a.index for r in prot for a in r.atoms() if a.element is not None and a.element.symbol != "H")
    rh = lambda lo, hi: tuple(a.index for r in prot if lo <= r.index < hi for a in r.atoms() if a.element.symbol != "H")
    cvs = resolve([CVSpec("gca", "gyrate", ca, True, {}),
                   CVSpec("gh", "gyrate", heavy, True, {"center": "mass"}),
                   CVSpec("db", "distance", (heavy[:600], heavy[-600:]), True, {}),
                   CVSpec("ag", "angle", (rh(10, 20), rh(60, 70), rh(100, 110)), True, {}),
                   CVSpec("tg", "torsion", (rh(10, 20), rh(40, 50), rh(70, 80), rh(100, 110)), True, {})],
                  top, len(masses))
    biases = [BiasSpec("b", "harmonic", ("gca", "gh", "db", "ag", "tg"),
                       {"kappa": [100.0, 100.0, 100.0, 50.0, 50.0], "at": [1.6, 1.6, 1.0, 1.5, 0.5]})]
    rng = np.random.default_rng(20261115)
    frames = np.array([x0] + [x0 + rng.normal(0, 0.02, x0.shape) for _ in range(4)])
    return cvs, biases, frames, box, masses, top, make


def plumed(name):
    from om_sampling.diagnostics.plumed_driver import run_driver
    cvs, biases, frames, box, masses, top, _ = case(name)
    f32 = np.asarray(frames, dtype=np.float32).astype(np.float64)        # what the module sees (ABI float32)
    pl = run_driver(os.path.join(HERE, f"plumed_{name}"), f32, box, masses, cvs, biases, topology=top)
    assert np.array_equal(np.asarray(pl["frames"], dtype=np.float32).astype(np.float64), f32)
    np.savez(os.path.join(HERE, f"ref_{name}.npz"), frames=pl["frames"], cv=pl["cv"], bias=pl["bias"], forces=pl["forces"])
    print(f"plumed {name}: {len(f32)} frames, |F| <= {np.abs(pl['forces']).max():.2f}")


def molink(name):
    import openmm as mm, openmm.unit as u
    from om_sampling.runtime.molink_force import PathAMolink
    cvs, biases, frames, box, masses, top, make = case(name)
    ref = np.load(os.path.join(HERE, f"ref_{name}.npz"))
    system = make()
    nf = system.getNumForces()
    bias = PathAMolink(cvs, biases, system, top, force_group=1, readout_device="cpu")
    for i in range(nf, system.getNumForces()):
        system.getForce(i).setForceGroup(1)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"), {"Precision": "double"})
    S, E, F = [], [], []
    for f in ref["frames"]:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(f * u.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True, groups={1})
        E.append(st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        F.append(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        S.append(bias.cv_values(ctx))
    S, E, F = map(np.array, (S, E, F))
    out = [f"{name}: MOLINK modules {os.environ.get('OM_ES_MOLINK_MODULES', 'build/molink (default)')}; {len(S)} frames"]
    ok = True
    for i, c in enumerate(cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(ref["cv"][:, i]).max())
        dd = np.abs(S[:, i] - ref["cv"][:, i]).max()
        out.append(f"  {c.name:4s} {c.kind:13s} range {ref['cv'][:, i].min():.6f}..{ref['cv'][:, i].max():.6f}  readout-plumed {dd:.1e}  tol {tol:.1e}")
        ok &= dd <= tol
    tolE = 1e4 * EPS64 * max(1.0, np.abs(ref["bias"]).max())
    dE = np.abs(E - ref["bias"]).max()
    fmax = np.abs(ref["forces"]).max(axis=(1, 2))
    tolF = 1e4 * EPS64 * max(1.0, np.abs(ref["forces"]).max()) + 2.0 ** -31 + 2 * EPS32 * fmax
    dFk = np.abs(F - ref["forces"]).max(axis=(1, 2))
    out.append(f"  bias energy |E| <= {np.abs(ref['bias']).max():.3f}: dE {dE:.1e} tol {tolE:.1e}")
    out.append(f"  forces |F| <= {np.abs(ref['forces']).max():.3f}: dF <= {dFk.max():.1e} (bound <= {tolF.max():.1e}); "
               f"frames within bound {int((dFk <= tolF).sum())}/{len(dFk)}")
    ok &= dE <= tolE and bool(np.all(dFk <= tolF))
    out.append(f"RESULT {'PASS' if ok else 'FAIL'}")
    text = "\n".join(out)
    print(text)
    open(os.path.join(HERE, f"parity_{name}.log"), "w").write(text + "\n")


if __name__ == "__main__":
    {"plumed": plumed, "molink": molink}[sys.argv[1]](sys.argv[2])
