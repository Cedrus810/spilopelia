"""gyrate / position / alpharmsd / antibetarmsd vs `plumed driver` (GYRATION_FAST, POSITION, ALPHARMSD,
ANTIBETARMSD with a MOLINFO structure generated from the OpenMM Topology) on the synthetic two-chain protein:
CV values, restraint energy and per-atom forces through PathABias (TorchForce, Reference platform, double), and
the numpy reference. Also checks PLUMED's ALPHARMSD switching-function defaults (R_0=0.08, D_0=0, NN=8, MM=12;
tools/SwitchingFunction.cpp + the compulsory keyword defaults of SecondaryStructureRMSD) by running the same
action with all four keywords omitted.

Tolerance: double floor 1e4 * eps64 * max|Q| (G0 / path A rule, as test_plumed.py). POSITION note: PLUMED sets
box (virial) derivatives for x/y/z that we do not propagate (docs/cv_gyrate_position_secondary.md); the frames
keep a fixed box, so the atom-force comparison is unaffected. This test needs plumed4dev and therefore runs on
181 only (local project notes).
"""

import pytest

import os

import numpy as np

import protein_case
from conftest import EPS64, OUT

pytestmark = [pytest.mark.plumed]
SEL = ["rg", "rgm", "px", "pg", "a", "ao", "ab", "abo", "pb", "pbo", "pbi"]      # pb*: parabetarmsd 2026-12-16 (H98)
KAPPA = {"rg": 200.0, "rgm": 200.0, "px": 50.0, "pg": 50.0, "a": 30.0, "ao": 30.0, "ab": 10.0, "abo": 10.0, "pb": 10.0, "pbo": 10.0, "pbi": 10.0}
AT = {"rg": 0.6, "rgm": 0.6, "px": 0.0, "pg": 0.0, "a": 0.05, "ao": 0.05, "ab": 0.5, "abo": 0.5, "pb": 0.5, "pbo": 0.5, "pbi": 0.5}


def _selected(protein):
    byname = {c.name: c for c in protein_case.resolved(protein)}
    return [byname[n] for n in SEL]


def _biases():
    from om_sampling.spec import BiasSpec

    return [BiasSpec("b", "harmonic", SEL, {"kappa": [KAPPA[n] for n in SEL], "at": [AT[n] for n in SEL]})]


def test_gyrate_position_ss_vs_plumed(protein):
    import openmm as mm

    from om_sampling.cv.reference import evaluate
    from om_sampling.diagnostics.plumed_driver import run_driver
    from om_sampling.runtime.openmm_torchforce import PathABias

    sel_cvs = _selected(protein)
    pl = run_driver(os.path.join(OUT, "plumed_gyrate_position_ss"), protein.frames, protein.box,
                    protein.masses, sel_cvs, _biases(), topology=protein.topology)
    npref = np.array([list(evaluate(sel_cvs, f, protein.box, protein.masses).values()) for f in pl["frames"]])
    ok = True
    for i, cv in enumerate(sel_cvs):
        tol = 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][:, i]).max())
        d = np.abs(pl["cv"][:, i] - npref[:, i]).max()
        print(f"  {cv.name:4s} {cv.kind:13s} range {pl['cv'][:, i].min():.6f}..{pl['cv'][:, i].max():.6f}  "
              f"numpy-plumed {d:.2e}  tol {tol:.1e}")
        ok &= d <= tol
    assert ok

    # energies and per-atom forces through PathABias against the driver's --dump-forces (one Context, all frames).
    # The System must be periodic, otherwise the wrapper passes no box and the whole comparison is NOPBC-only
    # (a zero-energy CutoffPeriodic CustomNonbondedForce is the cheapest way to switch periodicity on).
    system = mm.System()
    for m in protein.masses:
        system.addParticle(m)
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in protein.box])
    zero = mm.CustomNonbondedForce("0.0")
    zero.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    zero.setCutoffDistance(2.9 * mm.unit.nanometer)
    for _ in protein.masses:
        zero.addParticle([])
    system.addForce(zero)
    bias = PathABias(sel_cvs, _biases(), system, protein.topology)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    worst_e = worst_f = 0.0
    for j, f in enumerate(pl["frames"]):
        ctx.setPositions(mm.unit.Quantity(f, mm.unit.nanometer))
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in protein.box])
        state = ctx.getState(getEnergy=True, getForces=True)
        e = state.getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)
        forc = state.getForces(asNumpy=True).value_in_unit(mm.unit.kilojoule_per_mole / mm.unit.nanometer)
        s = np.array(bias.cv_values(ctx))
        assert np.abs(s - pl["cv"][j]).max() <= 1e4 * EPS64 * max(1.0, np.abs(pl["cv"][j]).max())
        worst_e = max(worst_e, abs(e - pl["bias"][j]))
        worst_f = max(worst_f, np.abs(forc - pl["forces"][j]).max())
    print(f"  bias energy |E| <= {np.abs(pl['bias']).max():.3f}: dE {worst_e:.2e}; "
          f"forces |F| <= {np.abs(pl['forces']).max():.3f}: dF {worst_f:.2e}")
    assert worst_e <= 1e4 * EPS64 * max(1.0, np.abs(pl["bias"]).max())
    assert worst_f <= 1e4 * EPS64 * max(1.0, np.abs(pl["forces"]).max())


def test_plumed_alpharmsd_default_switch(protein):
    """The PLUMED expansion of ALPHARMSD without R_0/D_0/NN/MM must equal our defaults (readShortcutWords +
    Action::parse compulsory defaults: R_0=0.08, D_0=0.0, NN=8, MM=12)."""
    import subprocess

    from om_sampling.cv.reference import evaluate
    from om_sampling.cv.selection import resolve_cv
    from om_sampling.diagnostics.plumed_driver import PLUMED_ROOT, _topology_pdb, write_xyz
    from om_sampling.spec import CVSpec

    workdir = os.path.join(OUT, "plumed_ss_defaults")
    os.makedirs(workdir, exist_ok=True)
    frames = write_xyz(os.path.join(workdir, "frames.xyz"), protein.frames, protein.box)
    with open(os.path.join(workdir, "struct.pdb"), "w") as fh:
        fh.write(_topology_pdb(protein.topology))
    with open(os.path.join(workdir, "plumed.dat"), "w") as fh:
        fh.write("MOLINFO STRUCTURE=struct.pdb\n"
                 "a: ALPHARMSD RESIDUES=all\n"
                 "PRINT ARG=a FILE=COLVAR FMT=%.15e\n")
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(PLUMED_ROOT, "lib"))
    r = subprocess.run([os.path.join(PLUMED_ROOT, "bin", "plumed"), "driver", "--ixyz", "frames.xyz",
                        "--plumed", "plumed.dat"], cwd=workdir, env=env, capture_output=True, text=True)
    with open(os.path.join(workdir, "driver.log"), "w") as fh:
        fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"plumed driver rc={r.returncode}, see {workdir}/driver.log")
    cv = resolve_cv(CVSpec("a", "alpharmsd", (), True, {"type": "drmsd", "residues": "all"}),
                    protein.topology, protein.n_atoms)
    ref = np.array([evaluate([cv], f, protein.box, protein.masses)["a"] for f in frames])
    got = np.atleast_2d(np.loadtxt(os.path.join(workdir, "COLVAR"), comments="#"))[:, 1]
    print(f"  default-switch run: plumed {got} vs our nn=8/mm=12/r0=0.08/d0=0 {ref}")
    assert np.abs(got - ref).max() <= 1e4 * EPS64 * max(1.0, np.abs(ref).max())
